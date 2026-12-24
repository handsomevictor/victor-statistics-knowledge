#!/usr/bin/env python3
"""易懂改写的工作台：拆分章节 → 改文字 → 拼回 → 检查「只动了文字」。

用法（<ID> 是章节号，如 A11；可以一次给多个）：
  python tools/lang_tool.py split <ID>            拆成 tmp/lang/<ID>/old/*.html；脚本、代码、输出、图表容器换成 <!--KEEP nnn …--> 占位
  python tools/lang_tool.py viz   <ID>            打开原页面，记下每个图的控件、图例、坐标轴、读数 → tmp/lang/<ID>/viz.txt
  python tools/lang_tool.py build <ID>            用 new/（没有的用 old/）拼回 course/<章>.html，然后自动跑 guard
  python tools/lang_tool.py guard <ID>            静态检查：受保护内容逐字未变、公式和数字没丢、标签配对、易读性指标前后对比
  python tools/lang_tool.py page  <ID>            浏览器快速检查：控制台、KaTeX、图表、验证项、链接（自动排队，最多 4 个同时跑）
  python tools/lang_tool.py text  <ID> [--old]    打印去掉标签的正文，每行带「文件:行号」
  python tools/lang_tool.py diff  <ID> [--since r1]  新旧逐段对照；--since 只看某次快照之后的改动
  python tools/lang_tool.py snap  <ID> r1         给 new/ 拍一个快照（供 diff --since 使用）

基线是 tmp/lang/BASE 里记录的 commit（改写开始前的版本）。
确实需要去掉的公式或数字，写进 tmp/lang/<ID>/allow.txt，每行：<公式或数字> ||| <理由>。
"""
from __future__ import annotations

import difflib
import fcntl
import html
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COURSE = ROOT / "course"
WORK = ROOT / "tmp" / "lang"
SOFT_HANZI = 20000   # 只提醒，不拦截：易懂优先于简洁
SLOTS = 4

js = (COURSE / "assets" / "common.js").read_text(encoding="utf-8")
FILES = {m.group(1): m.group(2) for m in re.finditer(r"\{ id: '([A-Z]\d+)', part: '[A-Z]', file: '([^']+)'", js)}
FILES["IX"] = "index.html"

KEEP_RE = re.compile(
    r'(?P<script><script\b.*?</script>)|(?P<pre><pre\b.*?</pre>)|'
    r'(?P<verify><details class="verify".*?</details>)|(?P<codeout><div class="code-out".*?</div>)', re.S)
MARK_RE = re.compile(r"<!--KEEP (\d{3})[^>]*-->")
JS_TEXT = {"Z1", "Z2", "Z3", "IX"}      # 这些页面的说明文字有一部分写在脚本里，允许改脚本中的中文字符串
HANZI = re.compile(r"[一-鿿]")


LIT_RE = re.compile(r"'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"|`(?:[^`\\]|\\.)*`", re.S)


def skeleton(code):
    """把脚本里含中文的字符串换成占位，只留下代码结构、${…} 表达式和字符串里的标签 / 链接。"""
    def f(m):
        t = m.group(0)
        if not HANZI.search(t):
            return t
        keep = re.findall(r"\$\{[^}]*\}|<[^>]+>", t)
        return t[0] + "§" + "".join(sorted(keep)) + t[0]
    return LIT_RE.sub(f, code)


def base_commit(cid):
    own = WORK / cid / "BASE"
    return (own if own.exists() else WORK / "BASE").read_text().strip()


def base_doc(cid):
    r = subprocess.run(["git", "show", f"{base_commit(cid)}:course/{FILES[cid]}"], cwd=ROOT, capture_output=True, check=True)
    return r.stdout.decode("utf-8")


# ------------------------------------------------------------------ split / build
def split_doc(doc):
    """返回 (前缀, main 内的各部分 [(名字, html)], 后缀, 占位表)。"""
    a, b = doc.index("<main"), doc.index("</main>")
    a = doc.index(">", a) + 1
    head, main, tail = doc[:a], doc[a:b], doc[b:]
    keep = []

    def put(text, label):
        keep.append(text)
        return f"<!--KEEP {len(keep) - 1:03d} {label}-->"

    main = KEEP_RE.sub(lambda m: put(m.group(0), m.lastgroup), main)

    def viz(m):
        body = m.group(2)
        if HANZI.search(MARK_RE.sub("", body)):
            return m.group(0)
        ids = ", ".join(re.findall(r'id="([^"]+)"', body))
        core = body.strip()
        lead, trail = body[: body.index(core[:20])] if core else body, body[len(body.rstrip()):] if core else ""
        return m.group(1) + lead + put(core, f"图表容器 {ids}") + trail + m.group(3)

    main = re.sub(r'(<p class="viz-desc">.*?</p>)(.*?)(<div class="guide">)', viz, main, flags=re.S)
    # 按 h2 切大节，按 h3 切小节，小块合并到约 9000 字符
    cuts = [m.start() for m in re.finditer(r'<h2 id="', main)]
    secs = [("00_top", main[: cuts[0]] if cuts else main)]
    for k, st in enumerate(cuts):
        en = cuts[k + 1] if k + 1 < len(cuts) else len(main)
        sec = main[st:en]
        sid = re.match(r'<h2 id="([^"]+)"', sec).group(1)
        h3 = [0] + [m.start() for m in re.finditer(r"<h3\b", sec)] + [len(sec)]
        chunks, cur = [], ""
        for i, j in zip(h3, h3[1:]):
            piece = sec[i:j]
            if cur and len(cur) + len(piece) > 9000:
                chunks.append(cur)
                cur = ""
            cur += piece
        chunks.append(cur)
        if len(chunks) == 1:
            secs.append((f"{k + 1:02d}_{sid}", chunks[0]))
        else:
            secs += [(f"{k + 1:02d}_{sid}_{chr(97 + n)}", c) for n, c in enumerate(chunks)]
    return head, secs, tail, keep


def restore(text, keep):
    for _ in range(5):
        if not MARK_RE.search(text):
            break
        text = MARK_RE.sub(lambda m: keep[int(m.group(1))], text)
    return text


def cmd_split(cid):
    d = WORK / cid
    (d / "old").mkdir(parents=True, exist_ok=True)
    (d / "new").mkdir(exist_ok=True)
    doc = base_doc(cid)
    head, secs, tail, keep = split_doc(doc)
    assert restore(head + "".join(s for _, s in secs) + tail, keep) == doc, "拆分后拼不回原文"
    if cid in JS_TEXT:
        secs = secs + [("99_tail", tail)]
    index = []
    for f in (d / "old").glob("*.html"):
        f.unlink()
    for name, s in secs:
        (d / "old" / f"{name}.html").write_text(s, encoding="utf-8")
        hs = [re.sub(r"<[^>]+>", "", h) for h in re.findall(r"<h[23][^>]*>(.*?)</h[23]>", s, re.S)]
        index.append(f"{name}.html  {len(s)} 字符  {' / '.join(hs)}")
    (d / "index.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    outs = re.findall(r'<div class="code-out"[^>]*>(.*?)</div>', doc, re.S)
    (d / "codeout.txt").write_text("\n\n".join(html.unescape(o) for o in outs) + "\n", encoding="utf-8")
    print(f"{cid}: {len(secs)} 个文件、{len(keep)} 个占位 → {d.relative_to(ROOT)}/old/")


def read_parts(cid, src=None):
    """按顺序返回 [(名字, 文本)]；src=None 时 new/ 优先，其次 old/。"""
    d = WORK / cid
    out = []
    for f in sorted((d / "old").glob("*.html")):
        p = f
        if src is None and (d / "new" / f.name).exists():
            p = d / "new" / f.name
        elif src and (d / src / f.name).exists():
            p = d / src / f.name
        out.append((f.stem, p.read_text(encoding="utf-8")))
    return out


def cmd_build(cid):
    d = WORK / cid
    head, secs, tail, keep = split_doc(base_doc(cid))
    if cid in JS_TEXT:
        secs = secs + [("99_tail", tail)]
    names = {n for n, _ in secs}
    extra = [f.name for f in (d / "new").glob("*") if f.stem not in names or f.suffix != ".html"]
    if extra:
        print("  ✗ new/ 里有不认识的文件（文件名必须和 old/ 相同）：", extra)
        return False
    parts = read_parts(cid)
    if cid in JS_TEXT:
        tail = dict(parts)["99_tail"]
        parts, secs = [x for x in parts if x[0] != "99_tail"], secs[:-1]
    body = "".join(s if s.endswith("\n") or not s else s + "\n" for _, s in parts)
    marks = [int(x) for x in MARK_RE.findall(body)]
    # 图表容器里可能嵌着别的占位；只要求顶层占位逐个出现一次、顺序不变
    want = [int(x) for x in MARK_RE.findall("".join(s for _, s in secs))]
    if marks != want:
        miss = [f"{k:03d}" for k in want if k not in marks]
        dup = [f"{k:03d}" for k, n in Counter(marks).items() if n > 1]
        print(f"  ✗ KEEP 占位不对：缺 {miss}，重复 {dup}，顺序{'不同' if not miss and not dup else '未比较'}")
        return False
    out = restore(head + body + tail, keep)
    (COURSE / FILES[cid]).write_text(out, encoding="utf-8")
    print(f"{cid}: 已写入 course/{FILES[cid]}（改动 {len(list((d / 'new').glob('*.html')))} / {len(parts)} 个文件）")
    return cmd_guard(cid)


# ------------------------------------------------------------------ guard
def main_of(doc):
    return doc[doc.index("<main"): doc.index("</main>")]


def prose(doc):
    return KEEP_RE.sub(" ", main_of(doc))


FML_RE = re.compile(r"\$\$(.+?)\$\$|(?<![\\$])\$([^$]+?)(?<!\\)\$", re.S)


def norm_f(s):
    s = html.unescape(s)
    s = s.replace("\\lt", "<").replace("\\gt", ">").replace("\\,", "").replace("\\;", "").replace("\\ ", "").replace("\\quad", "").replace("\\qquad", "")
    s = re.sub(r"\\(?:big|Big|bigg|Bigg)[lrm]?|\\left|\\right|\\displaystyle|\\textstyle|\\dfrac|\\tfrac", lambda m: "\\frac" if "frac" in m.group(0) else "", s)
    return re.sub(r"\s+", "", s).rstrip("，。；,.;")


def split_rows(f):
    """把 aligned / 多行推导拆成「每行的数学部分」，右栏注释（&& 之后）不参与比较。"""
    m = re.search(r"\\begin\{(aligned|gathered|array|cases)\}", f)
    if not m or m.group(1) in ("array", "cases"):
        return [f]
    inner = re.sub(r"\\begin\{[a-z]+\}(?:\{[^}]*\})?|\\end\{[a-z]+\}", "", f)
    rows = re.split(r"\\\\(?:\[[^\]]*\])?", inner)
    out = []
    for r in rows:
        r = r.split("&&")[0].replace("&", "").strip()
        if r:
            out.append(r)
    return out


def formulas(text):
    out = []
    for m in FML_RE.finditer(text):
        for r in split_rows(m.group(1) or m.group(2)):
            n = norm_f(r)
            if n:
                out.append(n)
    return out


def visible(text):
    return html.unescape(re.sub(r"<[^>]+>", " ", text))


NUM_RE = re.compile(r"(?<![\w.\\])\d+(?:[ ,]\d{3})*(?:\.\d+)?")


def numbers(text):
    return {re.sub(r"[ ,]", "", x) for x in NUM_RE.findall(visible(text))}


class Balance(HTMLParser):
    VOID = {"br", "img", "hr", "input", "meta", "link", "wbr", "col", "source"}
    BLOCK = {"p", "ul", "ol", "div", "table", "h1", "h2", "h3", "h4", "details", "pre", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.st, self.err = [], []

    def handle_starttag(self, t, attrs):
        if t in self.VOID:
            return
        if t in self.BLOCK and "p" in [x for x, _ in self.st]:
            self.err.append(f"第 {self.getpos()[0]} 行：<{t}> 放在了没关闭的 <p> 里（<p> 开在第 {[l for x, l in self.st if x == 'p'][-1]} 行）")
        self.st.append((t, self.getpos()[0]))

    def handle_endtag(self, t):
        if t in self.VOID:
            return
        if self.st and self.st[-1][0] == t:
            self.st.pop()
        else:
            self.err.append(f"第 {self.getpos()[0]} 行：</{t}> 与 <{self.st[-1][0] if self.st else '无'}>（第 {self.st[-1][1] if self.st else '-'} 行）不配对")
            for i in range(len(self.st) - 1, -1, -1):
                if self.st[i][0] == t:
                    del self.st[i:]
                    break


def balance(cid, src):
    errs = []
    if src == "old":
        text = [("全文", main_of(base_doc(cid)) + "</main>")]
    else:
        text = [("全文", main_of((COURSE / FILES[cid]).read_text(encoding="utf-8")) + "</main>")]
    for name, t in text:
        t = re.sub(r"<script\b.*?</script>", lambda m: "\n" * m.group(0).count("\n"), t, flags=re.S)
        # 公式里的 < 不是标签
        t = FML_RE.sub(lambda m: re.sub(r"<(?=[^/a-zA-Z!])", "&lt;", m.group(0)), t)
        p = Balance()
        p.feed(t)
        errs += p.err + [f"未关闭：<{x}>（第 {l} 行）" for x, l in p.st]
    return errs


ACR = re.compile(r"(?<![A-Za-z])[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)?(?![a-z])")
ACR_OK = {"BTC", "ETH", "USD", "USDT", "USDC", "API", "CPU", "GPU", "AI", "ID", "OK", "II", "III", "IV", "VI", "VII", "PML", "ISLR", "ESL", "JASA", "IEEE",
          "SIAM", "JMLR", "ICML", "ICLR", "ACM", "KDD", "NBER", "PNAS", "AER", "JRSS-B", "JRSS", "MIT", "AAAI", "SOL", "BNB", "UTC", "CDF", "PDF"}


def flat(text):
    t = re.sub(r"\$\$.*?\$\$", "\nⒹ\n", text, flags=re.S)
    t = re.sub(r"(?<![\\$])\$[^$]+?(?<!\\)\$", "Ⓕ", t, flags=re.S)
    t = re.sub(r"<code.*?</code>", "Ⓒ", t, flags=re.S)
    t = re.sub(r"</?(p|li|tr|h\d|div|br|td|th|summary|details|ul|ol|table)\b[^>]*>", "\n", t)
    return html.unescape(re.sub(r"<[^>]+>", "", t))


def sentences(text):
    out = []
    for s in re.split(r"[。！？；\n]+", flat(text)):
        s = s.strip()
        n = len(HANZI.findall(s)) + 3 * s.count("Ⓕ") + len(re.findall(r"[A-Za-z]+|\d[\d.,]*", s))
        if n >= 6:
            out.append((n, s))
    return out


def metrics(doc):
    p = prose(doc)
    p = p[: p.find('<h2 id="reading"')] if '<h2 id="reading"' in p else p
    t = flat(p)
    hz = len(HANZI.findall(t))
    k = max(hz, 1) / 1000
    ss = sentences(p)
    gl = " ".join(re.findall(r'<table class="std glossary".*?</table>', p, re.S))
    glt = flat(gl)
    tb = flat(re.sub(r'<table class="std glossary".*?</table>', " ", p, flags=re.S))
    unexpl = []
    for a in dict.fromkeys(ACR.findall(tb)):
        if a in ACR_OK or re.fullmatch(r"[A-G]\d{2}|[A-Z]\d|Z\d", a):
            continue
        i = tb.find(a)
        ctx = tb[max(0, i - 30): i + len(a) + 40]
        if a in glt or re.search(r"[一-鿿]{2,}[^，。；]{0,6}[（(][^）)]*" + re.escape(a), ctx) or re.search(re.escape(a) + r"[^，。；]{0,4}[（(：，][^）)]*[一-鿿]", ctx):
            continue
        unexpl.append(a)
    # check_page 口径：含代码输出，不含 pre / code / 公式
    m = re.sub(r"<script\b.*?</script>|<pre\b.*?</pre>|<code\b.*?</code>", " ", main_of(doc), flags=re.S)
    full = len(HANZI.findall(html.unescape(re.sub(r"<[^>]+>", "", FML_RE.sub(" ", m)))))
    return dict(hanzi=full, sent=sum(n for n, _ in ss) / max(len(ss), 1), long=100 * sum(n > 70 for n, _ in ss) / max(len(ss), 1),
                paren=len(re.findall(r"（[^（）]{1,120}）", t)) / k, acr=len(ACR.findall(t)) / k, unexpl=unexpl, sents=ss)


def allow_list(cid):
    f = WORK / cid / "allow.txt"
    out = set()
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "|||" in line:
                a, why = line.split("|||", 1)
                if why.strip():
                    a = a.strip().strip("$")
                    out |= {norm_f(a), re.sub(r"[ ,]", "", a)}
    return out


def cmd_guard(cid, quiet=False):
    old, new = base_doc(cid), (COURSE / FILES[cid]).read_text(encoding="utf-8")
    fails, warns, infos = [], [], []
    mo, mn = main_of(old), main_of(new)
    tail_o, tail_n = old[old.index("</main>"):], new[new.index("</main>"):]
    if cid in JS_TEXT:
        so, sn = skeleton(tail_o), skeleton(tail_n)
        if so != sn:
            d = [x for x in difflib.unified_diff(so.split("\n"), sn.split("\n"), lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
            fails.append("脚本的代码部分变了（只能改中文字符串里的文字；${…} 与标签要保留）：")
            fails += ["    " + x[:200] for x in d[:12]]
        tail_o = tail_n
    if old[: old.index("<main")] != new[: new.index("<main")] or tail_o != tail_n:
        fails.append("main 之外的内容（<head> 或页尾脚本）被改动")
    if [m.group(0) for m in KEEP_RE.finditer(mo)] != [m.group(0) for m in KEEP_RE.finditer(mn)]:
        fails.append("脚本 / 代码 / 输出 / 验证块被改动")
    for name, pat in [("id 属性", r'id="([^"]+)"'), ("图表容器", r'<div class="(?:controls|sc-chart|chart-row)[^>]*>'),
                      ("h2 / h3 标题", r"<h[23][^>]*>.*?</h[23]>"), ("图题编号", r'<span class="viz-no">.*?</span>')]:
        x, y = re.findall(pat, KEEP_RE.sub(" ", mo), re.S), re.findall(pat, KEEP_RE.sub(" ", mn), re.S)
        if x != y:
            if name.startswith("h2"):   # 允许新增「前置回顾」「术语表」两个小标题
                y2 = [t for t in y if t in x or re.sub(r"<[^>]+>", "", t) not in ("前置回顾", "术语表")]
                if y2 == x:
                    continue
            if name == "id 属性" and [t for t in y if t != "glossary" or t in x] == x:
                continue
            gone, more = list((Counter(x) - Counter(y)).keys())[:6], list((Counter(y) - Counter(x)).keys())[:6]
            fails.append(f"{name}变了：少了 {gone}，多了 {more}" + ("" if gone or more else "（顺序不同）"))
    ho, hn = Counter(re.findall(r'href="([^"]+)"', mo)), Counter(re.findall(r'href="([^"]+)"', mn))
    lost = [h for h in ho if h not in hn]
    if lost:
        warns.append(f"原有链接消失：{lost[:8]}")
    allow = allow_list(cid)
    po, pn = prose(old), prose(new)
    fo, fn = Counter(formulas(po)), Counter(formulas(pn))
    joined = "\x00".join(fn)
    miss = [f for f in fo if f not in fn and f not in allow and not (len(f) >= 3 and f in joined)]
    if miss:
        fails.append(f"{len(miss)} 个原有公式在新文中找不到（改了写法就恢复原样；确实要去掉的写进 allow.txt 并说明理由）：")
        fails += [f"    {f[:160]}" for f in miss[:25]]
    seen = lambda m: numbers(re.sub(r"<script\b.*?</script>|<pre\b.*?</pre>", " ", m, flags=re.S))
    everywhere = seen(mn)
    nmiss = sorted(x for x in numbers(po) if x not in everywhere and x not in allow and len(x) > 1)
    if nmiss:
        fails.append(f"原文里的这些数字在新页面（含代码输出）中完全消失：{nmiss[:30]}（确实不需要的写进 allow.txt）")
    on = seen(mo)
    nnew = sorted((x for x in numbers(pn) if x not in on), key=lambda s: float(s))
    odd = lambda t: [ln for ln, s in enumerate(FML_RE.sub("", t).split("\n"), 1) if re.search(r"(?<!\\)\$", s)]
    dollar = odd(pn)
    if len(dollar) > len(odd(po)):      # 原文里就有的（例如 <code>$</code>）不算
        fails.append(f"有不成对的 $（正文第 {dollar[:5]} 行附近）")
    bo, bn = balance(cid, "old"), balance(cid, "new")
    if len(bn) > len(bo):
        fails.append("HTML 标签问题：" + "；".join(bn[:6]))
    if re.search(r"\*\*[^*\n]+\*\*", re.sub(FML_RE, "", pn)):
        fails.append("正文里有 Markdown 的 **粗体**，请改用 <strong>")
    if pn.count("“") > po.count("“"):
        warns.append("用了 “ ” 引号；本课程统一用「 」")
    a, b = metrics(old), metrics(new)
    if b["hanzi"] > SOFT_HANZI:
        warns.append(f"正文 {b['hanzi']} 字，超过 {SOFT_HANZI}：检查有没有重复、绕圈的话；确实要这么长才讲得清楚就保留")
    infos.append(f"汉字 {a['hanzi']} → {b['hanzi']}   平均句长 {a['sent']:.1f} → {b['sent']:.1f}   长句(>70)占比 {a['long']:.1f}% → {b['long']:.1f}%   "
                 f"括号/千字 {a['paren']:.1f} → {b['paren']:.1f}   缩写/千字 {a['acr']:.1f} → {b['acr']:.1f}   未解释缩写 {len(a['unexpl'])} → {len(b['unexpl'])}")
    if b["unexpl"]:
        warns.append("这些缩写第一次出现时附近没有中文解释、术语表里也没有：" + "、".join(b["unexpl"][:25]))
    if b["paren"] > max(a["paren"], 17):
        warns.append("括号密度比原来高：把解释写成独立的句子，不要塞进括号")
    hedge = re.findall(r"显然|易见|不难看出|不难证明|容易验证|易知|值得注意的是|众所周知|总而言之|综上所述", flat(pn))
    if hedge:
        warns.append(f"套话 / 省步词：{Counter(hedge).most_common()}")
    if nnew:
        infos.append(f"新出现的数字 {len(nnew)} 个（每个都要能算出来或查到出处）：{nnew[:60]}")
    if allow:
        infos.append(f"allow.txt 放行 {len((WORK / cid / 'allow.txt').read_text(encoding='utf-8').strip().splitlines())} 项")
    longest = sorted(b["sents"], reverse=True)[:8]
    print(f"--- guard {cid} ---")
    for s in infos:
        print("  ·", s)
    for s in warns:
        print("  ⚠", s)
    for s in fails:
        print("  ✗", s)
    if not quiet:
        print("  最长的 8 句（考虑拆开）：")
        for n, s in longest:
            print(f"    [{n}] {s[:110]}")
    print("  guard 结果：", "通过 ✓" if not fails else "未通过")
    return not fails


# ------------------------------------------------------------------ text / diff
def line_text(s):
    s = re.sub(r"<h2[^>]*>", "\n## ", s)
    s = re.sub(r"<h3[^>]*>", "\n### ", s)
    s = re.sub(r"<h4[^>]*>", "#### ", s)
    s = re.sub(r'<div class="box (\w+)"[^>]*>', r"[框 \1]", s)
    s = re.sub(r'<div class="box-title">', "[框标题] ", s)
    s = re.sub(r'<p class="viz-title">', "[图题] ", s)
    s = re.sub(r'<p class="viz-desc">', "[图注] ", s)
    s = re.sub(r"<li[^>]*>", "- ", s)
    s = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", s)
    s = re.sub(r"<!--(?!KEEP).*?-->", "", s, flags=re.S)
    s = re.sub(r"<(?!!--)[^>]+>", "", FML_RE.sub(lambda m: m.group(0).replace("<", "\x01"), s)).replace("\x01", "<")
    return html.unescape(s).rstrip()


def cmd_text(cid, old=False):
    for name, s in read_parts(cid, "old" if old else None):
        print(f"\n════ {name}.html")
        if name == "99_tail":        # 脚本：只列出含中文的字符串
            for m in LIT_RE.finditer(s):
                if HANZI.search(m.group(0)):
                    print(f"{s.count(chr(10), 0, m.start()) + 1:4d}| {m.group(0)}")
            continue
        for i, line in enumerate(s.split("\n"), 1):
            t = line_text(line).strip("\n")
            if t.strip():
                print(f"{i:4d}| {t.strip()}")


BLOCK_RE = re.compile(r'<(p|li|tr|h[1-4]|summary)\b[^>]*>.*?</\1>|<div class="(?:box-title|derive)">.*?</div>|\$\$.*?\$\$', re.S)


def blocks(cid, src):
    out = []
    for name, s in read_parts(cid, src):
        if name == "99_tail":
            out += [(name, s.count("\n", 0, m.start()) + 1, m.group(0)) for m in LIT_RE.finditer(s) if HANZI.search(m.group(0))]
            continue
        for m in BLOCK_RE.finditer(s):
            t = re.sub(r"\s+", " ", line_text(m.group(0))).strip()
            if t:
                out.append((name, s.count("\n", 0, m.start()) + 1, t))
    return out


def cmd_diff(cid, since=None):
    a, b = blocks(cid, since or "old"), blocks(cid, None)
    sm = difflib.SequenceMatcher(None, [x[2] for x in a], [x[2] for x in b], autojunk=False)
    n = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        n += 1
        where = b[j1] if j1 < len(b) else (a[i1] if i1 < len(a) else ("末尾", 0, ""))
        print(f"\n@@ {n}  {where[0]}.html 第 {where[1]} 行")
        for x in a[i1:i2]:
            print("- " + x[2])
        for x in b[j1:j2]:
            print("+ " + x[2])
    print(f"\n共 {n} 处不同")


def cmd_snap(cid, tag):
    d = WORK / cid
    if (d / tag).exists():
        shutil.rmtree(d / tag)
    (d / tag).mkdir()
    for name, s in read_parts(cid):
        (d / tag / f"{name}.html").write_text(s, encoding="utf-8")
    print(f"{cid}: 快照 {tag}")


# ------------------------------------------------------------------ browser
class Slot:
    """同时最多 SLOTS 个浏览器：抢不到就等。"""

    def __enter__(self):
        d = WORK / ".slots"
        d.mkdir(parents=True, exist_ok=True)
        while True:
            for i in range(SLOTS):
                f = open(d / f"slot{i}.lock", "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.f = f
                    return self
                except OSError:
                    f.close()
            time.sleep(1)

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


JS_WIDE = r"""() => Array.from(document.querySelectorAll('main p, main li, main td, main .step')).filter(e => {
  if (e.closest('.table-wrap, .derive, .viz .controls, details:not([open])')) return false;
  const r = e.getBoundingClientRect(); if (!r.width) return false;
  return Array.from(e.querySelectorAll('.katex-html .base')).some(k => k.getBoundingClientRect().right > r.right + 6);
}).map(e => e.textContent.trim().slice(0, 60)).slice(0, 8)"""

JS_VIZ = r"""() => Array.from(document.querySelectorAll('main .viz')).map(v => {
  const T = e => { if (!e) return ''; const c = e.cloneNode(true);
    c.querySelectorAll('.katex').forEach(k => { const a = k.querySelector('annotation'); k.replaceWith(a ? ' $' + a.textContent + '$ ' : ''); });
    return c.textContent.replace(/\s+/g, ' ').trim(); };
  const o = { title: T(v.querySelector('.viz-title')), ctl: [], charts: [], ro: [] };
  v.querySelectorAll('.controls input, .controls select, .controls button').forEach(e => {
    const lab = T(e.closest('.ctl') || e.closest('label') || e.parentElement);
    if (e.tagName === 'BUTTON') o.ctl.push('按钮「' + T(e) + '」');
    else if (e.tagName === 'SELECT') o.ctl.push('下拉「' + lab.slice(0, 60) + '」选项：' + Array.from(e.options).map(x => x.text).join(' / '));
    else if (e.type === 'range') o.ctl.push('滑块「' + lab.slice(0, 80) + '」范围 ' + e.min + '–' + e.max + '，步长 ' + e.step);
    else o.ctl.push(e.type + '「' + lab.slice(0, 80) + '」');
  });
  v.querySelectorAll('.sc-chart').forEach(c => {
    const L = c.layout || {}, ax = k => (L[k] && L[k].title && typeof (L[k].title.text || L[k].title) === 'string') ? (L[k].title.text || L[k].title) : '';
    o.charts.push({ id: c.id, x: ax('xaxis'), y: ax('yaxis'), names: (c.data || []).filter(t => t.name && t.showlegend !== false).map(t => t.name).slice(0, 14),
      ann: (L.annotations || []).map(a => a.text).filter(Boolean).slice(0, 8) });
  });
  v.querySelectorAll('.readout, [id^="ro-"]').forEach(e => { const t = T(e); if (t && !o.ro.includes(t)) o.ro.push(t.slice(0, 700)); });
  return o;
})"""


def with_page(cid, fn, doc_path=None):
    from playwright.sync_api import sync_playwright
    with Slot(), sync_playwright() as p:
        br = p.chromium.launch()
        ctx = br.new_context(viewport={"width": 1400, "height": 900}, color_scheme="light")
        pg = ctx.new_page()
        errors = []
        pg.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("requestfailed", lambda r: errors.append(f"requestfailed: {r.url}"))
        pg.goto((doc_path or COURSE / FILES[cid]).as_uri(), wait_until="load", timeout=120_000)
        pg.wait_for_function("window.SC && window.SC.READY", timeout=90_000)
        pg.wait_for_timeout(1500)
        out = fn(pg)
        br.close()
        return out, errors


def cmd_page(cid):
    sys.path.insert(0, str(ROOT / "tools"))
    import check_page as cp
    from urllib.parse import unquote, urlparse
    fails, warns = [], []

    def scan(pg):
        return pg.evaluate(cp.JS_SCAN), pg.evaluate(JS_WIDE)
    (info, wide), errors = with_page(cid, scan)
    fails += [f"控制台：{e}" for e in errors[:8]]
    fails += [f"KaTeX 错误：{e}" for e in info["katexErrors"]]
    fails += [f"没渲染的 TeX：{t!r}" for t in info["rawTex"]]
    fails += [f"图表没渲染：#{c['id']}" for c in info["charts"] if not c["ok"]]
    bad = [v["name"] for v in info["verify"] if not v["pass"]]
    if bad or not info["verify"]:
        fails.append(f"数值验证：{bad or '没有验证项'}")
    for v in info["viz"]:
        if not (v["hasTry"] and v["hasSee"]):
            fails.append(f"图缺少「试试看 / 你应该看到」：{v['title']}")
    ids = set(info["ids"])
    for href in info["links"]:
        u = urlparse(href)
        if u.scheme in ("http", "https", "mailto"):
            continue
        if href.startswith("#"):
            if unquote(href[1:]) not in ids:
                fails.append(f"锚点不存在：{href}")
            continue
        tgt = (COURSE / unquote(u.path)).resolve()
        if not tgt.exists():
            fails.append(f"链接失效：{href}")
        elif u.fragment and tgt.suffix == ".html" and f'id="{unquote(u.fragment)}"' not in tgt.read_text(encoding="utf-8"):
            fails.append(f"跨页锚点不存在：{href}")
    if wide:
        warns.append("公式超出所在段落的右边界（考虑改成独立公式或拆开）：" + "；".join(wide))
    print(f"--- page {cid} ---")
    print(f"  · 图表 {len(info['charts'])}，验证 {sum(v['pass'] for v in info['verify'])}/{len(info['verify'])}，正文汉字 {info['hanzi']}")
    for s in warns:
        print("  ⚠", s)
    for s in fails:
        print("  ✗", s)
    print("  page 结果：", "通过 ✓" if not fails else "未通过")
    return not fails


def cmd_viz(cid):
    (WORK / cid).mkdir(parents=True, exist_ok=True)
    data, _ = with_page(cid, lambda pg: pg.evaluate(JS_VIZ))
    out = []
    for v in data:
        out.append(f"## {v['title']}")
        out += [f"  控件  {c}" for c in v["ctl"]] or ["  控件  （无；图上直接拖动 / 悬停）"]
        for c in v["charts"]:
            s = f"  图表 #{c['id']}  横轴「{c['x']}」 纵轴「{c['y']}」"
            if c["names"]:
                s += "  图例：" + " / ".join(c["names"])
            if c["ann"]:
                s += "  图中文字：" + " / ".join(c["ann"])
            out.append(s)
        out += [f"  读数（默认设置下）  {r}" for r in v["ro"]]
        out.append("")
    (WORK / cid / "viz.txt").write_text("\n".join(out), encoding="utf-8")
    print(f"{cid}: {len(data)} 个图 → viz.txt")


# ------------------------------------------------------------------ main
def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "snap":
        cmd_snap(args[0], args[1])
        return 0
    if cmd == "diff":
        since = args[args.index("--since") + 1] if "--since" in args else None
        cmd_diff(args[0], since)
        return 0
    if cmd == "text":
        cmd_text(args[0], "--old" in args)
        return 0
    fn = {"split": cmd_split, "build": cmd_build, "guard": cmd_guard, "page": cmd_page, "viz": cmd_viz}[cmd]
    ok = True
    for cid in args:
        try:
            ok &= fn(cid) is not False
        except Exception as e:  # noqa: BLE001
            print(f"{cid}: 出错 {type(e).__name__}: {e}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
