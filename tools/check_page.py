#!/usr/bin/env python3
"""章节自检（规范第 3 节）：用 Playwright 打开页面并检查

  1. 控制台无报错（console.error / pageerror / 资源加载失败）
  2. .katex-error 数量为 0，且正文中没有未渲染的 $...$
  3. 所有 .sc-chart（Plotly）都成功渲染
  4. 数值验证块（SC.verifyResults）全部通过
  5. 交互：逐个拖动滑块，确认图表 / 读数发生更新；点击「重新采样」确认图表变化
  6. 链接：本地文件与锚点都存在
  7. 结构：10 个固定小节齐全；每个 .viz 都有「试试看」「你应该看到」
  8. 截图：亮 / 暗色首屏 + 每个可视化的元素截图 → screenshots/<章节>/

用法：.venv/bin/python tools/check_page.py course/P1-template.html [更多页面...]
退出码非 0 表示有硬性检查未通过。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

from playwright.sync_api import TimeoutError as PWTimeout, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "screenshots"
REQUIRED_SECTIONS = ["overview", "intuition", "formal", "properties", "when", "relations",
                     "code", "pitfalls", "exercises", "reading"]

# 页面内执行：收集各种信息
JS_SCAN = r"""
() => {
  const out = {};
  out.ready = !!(window.SC && window.SC.READY);
  out.katexErrors = Array.from(document.querySelectorAll('.katex-error')).map(e => e.getAttribute('title') || e.textContent).slice(0, 20);
  // 未渲染的 TeX：正文文本节点里残留 $ 或 \command
  const bad = [];
  const walker = document.createTreeWalker(document.querySelector('main') || document.body, NodeFilter.SHOW_TEXT, {
    acceptNode(n) {
      const p = n.parentElement;
      if (!p || p.closest('.katex, pre, code, script, style, textarea, .js-plotly-plot, svg')) return NodeFilter.FILTER_REJECT;
      return NodeFilter.FILTER_ACCEPT;
    }
  });
  let n;
  while ((n = walker.nextNode())) {
    const t = n.textContent;
    if (/\$|\\(frac|mathbb|sum|int|mu|sigma|theta|alpha|beta|lambda|hat|bar|text|left|right|begin)\b/.test(t)) bad.push(t.trim().slice(0, 80));
  }
  out.rawTex = bad.slice(0, 20);
  const charts = Array.from(document.querySelectorAll('.sc-chart'));
  out.charts = charts.map(c => ({ id: c.id, ok: !!c.querySelector('.main-svg') && c.offsetHeight > 50,
    traces: (c.data || []).length }));
  out.verify = (window.SC && window.SC.verifyResults) || [];
  out.verifyBlocks = document.querySelectorAll('details.verify').length;
  out.sections = Array.from(document.querySelectorAll('main h2[id]')).map(h => h.id);
  out.viz = Array.from(document.querySelectorAll('.viz')).map((v, i) => ({
    i, id: v.id, title: (v.querySelector('.viz-title') || {}).textContent || '',
    hasTry: !!v.querySelector('.try'), hasSee: !!v.querySelector('.see'),
    interactive: !!v.querySelector('input, button, select, .sc-chart, svg[data-interactive], canvas[data-interactive]'),
  }));
  out.links = Array.from(document.querySelectorAll('a[href]')).map(a => a.getAttribute('href'));
  out.ids = Array.from(document.querySelectorAll('[id]')).map(e => e.id);
  // 正文汉字数（不含代码、公式、导航）
  const main = document.querySelector('main');
  let text = '';
  if (main) {
    const w2 = document.createTreeWalker(main, NodeFilter.SHOW_TEXT, { acceptNode(n) {
      const p = n.parentElement; if (!p || p.closest('pre, code, script, style, .katex, .js-plotly-plot, .bottomnav, .toc')) return NodeFilter.FILTER_REJECT; return NodeFilter.FILTER_ACCEPT; } });
    let m; while ((m = w2.nextNode())) text += m.textContent;
  }
  out.hanzi = (text.match(/[一-鿿]/g) || []).length;
  out.exercises = document.querySelectorAll('.exercise').length;
  out.sliders = document.querySelectorAll('main input[type=range]').length;
  return out;
}
"""

# 对所有图表 / 读数 / D3 svg 取指纹
JS_FINGERPRINT = r"""
() => {
  const parts = [];
  document.querySelectorAll('.sc-chart').forEach(c => {
    try { parts.push(JSON.stringify((c.data || []).map(t => [t.x, t.y, t.z, t.text, t.marker && t.marker.color, t.line && t.line.color]))); } catch (e) { parts.push('?'); }
  });
  document.querySelectorAll('.readout, svg.d3-canvas, canvas.d3-canvas').forEach(e => {
    parts.push(e.tagName === 'CANVAS' ? e.toDataURL().slice(-200) : e.innerHTML);
  });
  return parts;
}
"""


def check(page_path: Path, browser) -> tuple[bool, list[str]]:
    page_path = page_path.resolve()
    chap = page_path.stem.split("-")[0]
    is_chapter = page_path.name != "index.html"
    shots = SHOTS / chap
    shots.mkdir(parents=True, exist_ok=True)
    fails: list[str] = []
    warns: list[str] = []
    infos: list[str] = []

    ctx = browser.new_context(viewport={"width": 1400, "height": 900}, color_scheme="light", device_scale_factor=1)
    page = ctx.new_page()
    page.set_default_timeout(120_000)      # 机器繁忙时截图、点击会很慢；只放宽等待，不放宽检查
    errors: list[str] = []
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("requestfailed", lambda r: errors.append(f"requestfailed: {r.url} {r.failure}"))

    page.goto(page_path.as_uri(), wait_until="networkidle", timeout=180_000)
    page.wait_for_function("window.SC && window.SC.READY", timeout=120_000)
    page.wait_for_timeout(1500)
    info = page.evaluate(JS_SCAN)

    # 1. 控制台
    if errors:
        fails += [f"控制台报错：{e}" for e in errors[:10]]
    # 2. KaTeX
    if info["katexErrors"]:
        fails += [f"KaTeX 渲染错误：{e}" for e in info["katexErrors"]]
    if info["rawTex"]:
        fails += [f"疑似未渲染的 TeX：{t!r}" for t in info["rawTex"]]
    # 3. 图表
    bad_charts = [c for c in info["charts"] if not c["ok"]]
    if bad_charts:
        fails += [f"图表未渲染：#{c['id']}" for c in bad_charts]
    infos.append(f"Plotly 图表 {len(info['charts'])} 个，全部渲染：{not bad_charts}")
    # 4. 验证
    if is_chapter:
        if not info["verify"]:
            fails.append("没有任何数值验证项（SC.verify）")
        for v in info["verify"]:
            if not v["pass"]:
                fails.append(f"数值验证未通过：[{v['block']}] {v['name']} 解析={v['analytic']} 数值={v['numeric']}")
        infos.append(f"数值验证 {len(info['verify'])} 项 / {info['verifyBlocks']} 个验证块，"
                     f"通过 {sum(v['pass'] for v in info['verify'])}")
    # 7. 结构
    if is_chapter:
        missing = [s for s in REQUIRED_SECTIONS if s not in info["sections"]]
        if missing:
            fails.append(f"缺少固定小节：{missing}")
        order = [s for s in info["sections"] if s in REQUIRED_SECTIONS]
        if order != [s for s in REQUIRED_SECTIONS if s in order]:
            fails.append(f"小节顺序不对：{order}")
        for v in info["viz"]:
            if not (v["hasTry"] and v["hasSee"]):
                fails.append(f"可视化缺少「试试看 / 你应该看到」：#{v['id']} {v['title']}")
            if not v["interactive"]:
                fails.append(f"可视化不可交互：#{v['id']} {v['title']}")
        infos.append(f"可视化 {len(info['viz'])} 个；滑块 {info['sliders']} 个；习题 {info['exercises']} 道；正文汉字 {info['hanzi']}")
        if page_path.name.startswith(("A", "B")):
            if not 6 <= len(info["viz"]) <= 14:
                warns.append(f"可视化数量 {len(info['viz'])}，规范要求 6–12")
            if info["hanzi"] < 4000:
                warns.append(f"正文汉字 {info['hanzi']}，规范要求约 4000–8000")
            if not 5 <= info["exercises"] <= 8:
                warns.append(f"习题 {info['exercises']} 道，规范要求 5–8")
    # 6. 链接
    ids = set(info["ids"])
    for href in info["links"]:
        u = urlparse(href)
        if u.scheme in ("http", "https", "mailto"):
            continue
        if href.startswith("#"):
            if unquote(href[1:]) not in ids:
                fails.append(f"锚点不存在：{href}")
            continue
        target = (page_path.parent / unquote(u.path)).resolve()
        if not target.exists():
            fails.append(f"本地链接失效：{href}")
        elif u.fragment and target.suffix == ".html":
            if f'id="{unquote(u.fragment)}"' not in target.read_text(encoding="utf-8"):
                fails.append(f"跨页锚点不存在：{href}")
    infos.append(f"链接 {len(info['links'])} 个已检查")

    # 截图只用来留档；机器太忙时元素迟迟「不稳定」，超时就跳过这一张，不影响检查结论
    skipped = []

    def snap(el, path):
        try:
            el.screenshot(path=str(path), timeout=20_000, animations="disabled")
        except PWTimeout:
            skipped.append(path.name)

    # 截图（亮色）
    page.screenshot(path=str(shots / "light-top.png"))
    viz_els = page.query_selector_all(".viz")
    for i, el in enumerate(viz_els, 1):
        el.scroll_into_view_if_needed()
        page.wait_for_timeout(150)
        snap(el, shots / f"viz-{i:02d}-light.png")

    # 5. 交互：滑块
    sliders = page.query_selector_all("main input[type=range]")
    changed, unchanged = 0, []
    for i, s in enumerate(sliders):
        before = page.evaluate(JS_FINGERPRINT)
        s.scroll_into_view_if_needed()
        page.evaluate("""(el) => {
            const lo = +el.min, hi = +el.max, cur = +el.value;
            let v = lo + (hi - lo) * 0.73; if (Math.abs(v - cur) < (hi - lo) * 0.05) v = lo + (hi - lo) * 0.21;
            el.value = v; if (+el.value === cur) el.value = lo + (hi - lo) * 0.21;  // 取整后可能回到原值
            el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true}));
        }""", s)
        page.wait_for_timeout(250)
        after = page.evaluate(JS_FINGERPRINT)
        if before != after:
            changed += 1
        else:
            label = page.evaluate("(el) => (el.closest('.ctl')||{}).textContent || el.id", s)
            unchanged.append(label.strip()[:40])
    if sliders:
        infos.append(f"滑块交互：{changed}/{len(sliders)} 个拖动后图表或读数更新")
        if changed == 0:
            fails.append("拖动滑块后没有任何图表更新")
        for u in unchanged:
            warns.append(f"滑块拖动后无可见变化：{u}")
    elif is_chapter:
        warns.append("页面没有滑块")
    # 重新采样：逐个点击，至少一个要让图表变化
    rbtns = page.query_selector_all(".resample-btn")
    if rbtns:
        ok_n = 0
        for i, rbtn in enumerate(rbtns):
            before = page.evaluate(JS_FINGERPRINT)
            rbtn.scroll_into_view_if_needed()
            rbtn.click()
            page.wait_for_timeout(400)
            if before != page.evaluate(JS_FINGERPRINT):
                ok_n += 1
            else:
                warns.append(f"第 {i+1} 个「重新采样」按钮点击后无可见变化（可能启用了固定种子）")
        infos.append(f"「重新采样」按钮：{ok_n}/{len(rbtns)} 个点击后图表更新")
        if ok_n == 0:
            fails.append("所有「重新采样」按钮点击后图表都没有变化")
    if errors and not any("控制台报错" in f for f in fails):
        fails += [f"交互过程中控制台报错：{e}" for e in errors[:10]]

    # 暗色截图：通过主题按钮切换，顺便验证主题切换不报错
    page.evaluate("window.scrollTo(0,0)")
    n_err = len(errors)
    page.click(".theme-btn")
    page.wait_for_timeout(600)
    mode = page.evaluate("SC.themeMode()")
    if mode != "dark":
        fails.append(f"主题切换失败（当前 {mode}）")
    page.screenshot(path=str(shots / "dark-top.png"))
    for i, el in enumerate(page.query_selector_all(".viz"), 1):
        el.scroll_into_view_if_needed()
        page.wait_for_timeout(120)
        snap(el, shots / f"viz-{i:02d}-dark.png")
    if len(errors) > n_err:
        fails += [f"切换暗色后报错：{e}" for e in errors[n_err:n_err + 5]]
    page.evaluate("SC.setTheme('light')")
    ctx.close()
    if skipped:
        warns.append(f"机器繁忙，{len(skipped)} 张留档截图超时未存：{skipped[:3]}")

    print(f"\n=== {page_path.name} ===")
    for s in infos:
        print("  ·", s)
    for s in warns:
        print("  ⚠", s)
    for s in fails:
        print("  ✗", s)
    print("  结果：", "通过 ✓" if not fails else f"未通过（{len(fails)} 项）")
    print("  截图：", shots.relative_to(ROOT))
    return not fails, fails


def main() -> int:
    pages = [Path(p) for p in sys.argv[1:]] or [ROOT / "course" / "index.html"]
    ok_all = True
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for pg in pages:
            ok, _ = check(pg, browser)
            ok_all &= ok
        browser.close()
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
