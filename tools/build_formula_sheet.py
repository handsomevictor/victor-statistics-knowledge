"""从各章抽取含公式的定义 / 定理 / 性质框，生成 Z2 公式速查表的数据。

用法：python tools/build_formula_sheet.py
1. 为每章中尚无 id 的 <div class="box def|thm|prop"> 补上稳定的 id（fx-1, fx-2, …，按出现顺序），便于从速查表跳回原文；
2. 抽取框的标题、正文 HTML、所在小节，写入 course/code/Z2_formulas.json；
3. 把数据嵌入 course/Z2-formula-sheet.html 中 /*BEGIN-FORMULAS*/ … /*END-FORMULAS*/ 之间。
脚本是幂等的：重复运行不会改变已有的 id。
"""
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "course"
OPEN_RE = re.compile(r'<div class="box (def|thm|prop)"( id="([^"]+)")?>')
TAG_RE = re.compile(r"<div\b|</div>")


def chapters():
    js = (ROOT / "assets" / "common.js").read_text(encoding="utf-8")
    block = js[js.index("SC.CHAPTERS = ["):js.index("];", js.index("SC.CHAPTERS = ["))]
    for m in re.finditer(r"\{ id: '([A-Z]\d+)', part: '([A-Z])', file: '([^']+)', title: '([^']+)'", block):
        cid, part, file, title = m.groups()
        if part in "ABCDEFG" and (ROOT / file).exists():
            yield cid, part, file, title


def match_end(doc, start):
    """从 start（一个 <div 的位置）找到与之配对的 </div> 的结束位置。"""
    depth = 0
    for m in TAG_RE.finditer(doc, start):
        depth += 1 if m.group(0) == "<div" else -1
        if depth == 0:
            return m.end()
    raise ValueError("div 不配对")


def plain(s):
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def main():
    items, counts = [], {}
    for cid, part, file, ctitle in chapters():
        path = ROOT / file
        doc = path.read_text(encoding="utf-8")
        # 1. 补 id（只给没有 id 的框）
        used = set(re.findall(r'id="(fx-\d+)"', doc))
        k = 0
        def add_id(m):
            nonlocal k
            if m.group(2):
                return m.group(0)
            k += 1
            while f"fx-{k}" in used:
                k += 1
            used.add(f"fx-{k}")
            return f'<div class="box {m.group(1)}" id="fx-{k}">'
        new = OPEN_RE.sub(add_id, doc)
        if new != doc:
            path.write_text(new, encoding="utf-8")
            doc = new
        # 2. 抽取
        heads = [(m.start(), plain(m.group(1))) for m in re.finditer(r"<h[23][^>]*>(.*?)</h[23]>", doc, re.S)]
        h2s = [(m.start(), m.group(1)) for m in re.finditer(r'<h2 id="([^"]+)"', doc)]
        n_all = n_math = 0
        for m in OPEN_RE.finditer(doc):
            n_all += 1
            end = match_end(doc, m.start())
            inner = doc[m.end():end - len("</div>")]
            tm = re.search(r'<div class="box-title">(.*?)</div>', inner, re.S)
            title = tm.group(1).strip() if tm else ""
            body = (inner[:tm.start()] + inner[tm.end():]).strip() if tm else inner.strip()
            if "$" not in body and "$" not in title:
                continue
            n_math += 1
            sec = [t for p, t in heads if p < m.start()]
            h2 = [i for p, i in h2s if p < m.start()]
            items.append({"ch": cid, "part": part, "file": file, "ctitle": ctitle, "type": m.group(1), "id": m.group(3) or "",
                          "title": title, "html": body, "sec": sec[-1] if sec else "", "h2": h2[-1] if h2 else "",
                          "text": plain(title + " " + body)})
        counts[cid] = [n_all, n_math]
    # id 在补齐之后再读一次（第一次运行时 m.group(3) 为空）
    for it in items:
        if not it["id"]:
            sys.exit("内部错误：框没有 id，请再运行一次")
    data = {"items": items, "counts": counts}
    (ROOT / "code" / "Z2_formulas.json").write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
    page = ROOT / "Z2-formula-sheet.html"
    if page.exists():
        doc = page.read_text(encoding="utf-8")
        payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
        doc2, n = re.subn(r"/\*BEGIN-FORMULAS\*/.*?/\*END-FORMULAS\*/", lambda _: "/*BEGIN-FORMULAS*/" + payload + "/*END-FORMULAS*/", doc, flags=re.S)
        assert n == 1, "Z2 页面中找不到 /*BEGIN-FORMULAS*/ 标记"
        page.write_text(doc2, encoding="utf-8")
    print(f"{len(items)} 个含公式的框（共 {sum(v[0] for v in counts.values())} 个定义 / 定理 / 性质框），来自 {len(counts)} 章")


if __name__ == "__main__":
    main()
