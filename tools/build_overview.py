"""从各章「与其他方法的关系」图（SC.relmap）中抽取章节间的有向边，嵌入 index.html 的课程地图。

边的含义：relmap 中 from → to，且两端都是具体章节（self 节点换成本章 id）。
多章重复声明的同一条边只保留一次，并记录由哪些章节声明（weight）。
用法：python tools/build_overview.py   幂等；数据写在 index.html 的 /*BEGIN-GRAPH*/…/*END-GRAPH*/ 之间。
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "course"
js = (ROOT / "assets" / "common.js").read_text(encoding="utf-8")
IDS = re.findall(r"\{ id: '([A-Z]\d+)', part: '[A-Z]'", js)
ORDER = {c: i for i, c in enumerate(IDS)}

edges = {}
for path in sorted(ROOT.glob("[ABCDEFG]*.html")) + sorted(ROOT.glob("Z*.html")):
    cid = path.name.split("-")[0]
    doc = path.read_text(encoding="utf-8")
    for m in re.finditer(r"SC\.relmap\('[^']+', \[(.*?)\], \[(.*?)\]", doc, re.S):
        nodes, es = m.group(1), m.group(2)
        nmap = {}
        for nm in re.finditer(r"\{ id: '([^']+)'[^}]*?\}", nodes):
            nid, body = nm.group(1), nm.group(0)
            if "self: true" in body:
                nmap[nid] = cid
            else:
                ch = re.search(r"chapter: '([A-Z]\d+)'", body)
                if ch and ch.group(1) in ORDER:
                    nmap[nid] = ch.group(1)
        for em in re.finditer(r"\{ from: '([^']+)', to: '([^']+)'(?:, label: '([^']*)')?", es):
            a, b = nmap.get(em.group(1)), nmap.get(em.group(2))
            if not a or not b or a == b or "P1" in (a, b):
                continue
            # 统一成「先修 → 后续」：按课程顺序，靠前的章节在前
            if ORDER[a] > ORDER[b]:
                a, b = b, a
            e = edges.setdefault((a, b), {"from": a, "to": b, "by": []})
            if cid not in e["by"]:
                e["by"].append(cid)

data = sorted(edges.values(), key=lambda e: (ORDER[e["from"]], ORDER[e["to"]]))
idx = ROOT / "index.html"
s = idx.read_text(encoding="utf-8")
blob = "/*BEGIN-GRAPH*/" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "/*END-GRAPH*/"
s2, n = re.subn(r"/\*BEGIN-GRAPH\*/.*?/\*END-GRAPH\*/", lambda _: blob, s, flags=re.S)
assert n == 1, "index.html 中没有 /*BEGIN-GRAPH*/ 占位"
idx.write_text(s2, encoding="utf-8")
deg = {}
for e in data:
    deg[e["from"]] = deg.get(e["from"], 0) + 1
    deg[e["to"]] = deg.get(e["to"], 0) + 1
print(f"{len(data)} 条边，覆盖 {len(deg)} 章；度数最高：",
      sorted(deg.items(), key=lambda kv: -kv[1])[:6])
