#!/usr/bin/env python3
"""手机宽度检查：页面有没有被太宽的公式、表格、控件撑出屏幕。

用法：python tools/check_mobile.py                         全部页面，宽 390 和 360 像素
      python tools/check_mobile.py course/A11-*.html       只查这几页
「溢出 0」才算通过；有溢出时列出是哪些元素、超出多少像素。改了 common.js 或 style.css 以后要跑一遍全部页面。
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
WIDTHS = (390, 360)
# 缩放后 common.js 过 200 毫秒才重排公式；在页面里计时，机器忙时顺序也不会乱
SETTLE = "() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 500))))"
JS = """() => {
  const w = document.documentElement.clientWidth, out = [];
  document.querySelectorAll('main *').forEach((e) => {
    const r = e.getBoundingClientRect();
    if (r.right <= w + 2 || !r.width) return;
    for (let p = e.parentElement; p && p.tagName !== 'BODY'; p = p.parentElement)
      if (getComputedStyle(p).overflowX !== 'visible') return;
    out.push([(e.closest('.katex') ? '公式' : e.tagName + '.' + (e.className.baseVal ?? e.className)).slice(0, 60), Math.round(r.right - w)]);
  });
  return [document.documentElement.scrollWidth - w, out];
}"""


def check(files):
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        for f in files:
            pg = b.new_page(viewport={"width": WIDTHS[0], "height": 844})
            pg.goto(Path(f).as_uri())
            pg.wait_for_function("window.SC && SC.READY", timeout=90000)
            for w in WIDTHS:                                    # 每页只加载一次，换宽度直接缩放
                pg.set_viewport_size({"width": w, "height": 844})
                pg.evaluate(SETTLE)
                over, items = pg.evaluate(JS)
                rows.append((Path(f).name, w, over, Counter(k for k, _ in items).most_common(3)))
            pg.close()
        b.close()
    return rows


def main():
    files = [str(Path(a).resolve()) for a in sys.argv[1:]] or [str(ROOT / "index.html"), *map(str, sorted((ROOT / "course").glob("*.html")))]
    n = min(4, len(files))
    with ProcessPoolExecutor(n) as ex:
        rows = [r for part in ex.map(check, [files[i::n] for i in range(n)]) for r in part]
    bad = [r for r in rows if r[2] > 0]
    for name, w, over, items in sorted(bad):
        print(f"  ✗ {name} 宽 {w}：溢出 {over}  {items}")
    print(f"检查 {len(files)} 页 × {len(WIDTHS)} 种宽度，溢出 {len(bad)} 处")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
