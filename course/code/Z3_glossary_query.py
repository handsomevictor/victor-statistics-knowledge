"""Z3 术语表与索引 —— 在 Python 里查询 Z3_glossary.json（由 tools/build_glossary.py 生成）：
[1] 各 Part 的条目数与来源；[2] 跨章最多的「枢纽术语」；[3] 一义多名（归并后的别名）；
[4] 同名异义（中文相同、英文不同、没有归并）；[5] 中文 / 英文 / 拼音首字母搜索。
运行：python Z3_glossary_query.py   （Python 3.10+，只用标准库）
"""
import json
import re
from collections import defaultdict
from pathlib import Path

DATA = json.loads((Path(__file__).with_name("Z3_glossary.json")).read_text(encoding="utf-8"))
ITEMS, CH = DATA["items"], DATA["chapters"]
plain = lambda s: re.sub(r"<[^>]+>", "", s).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")

# [1] 条目数：按首次出现的 Part 计数，再看定义性出现来自术语表还是 A/B 正文
print("[1] 条目数")
st = DATA["stats"]
print(f"    共 {st['total']} 条，来自 {st['occurrences']} 次定义性出现（术语表 {st['from_glossary']}，A/B 正文 {st['from_text']}）")
print("    按首次出现：" + "  ".join(f"{p} {n}" for p, n in st["by_part"].items()))
print(f"    有一句话解释 {st['with_def']} 条（{st['with_def'] / st['total']:.0%}），其余显示「见原文」")

# [2] 枢纽术语：定义性出现的章数 + 正文提及的章数
print("[2] 跨章最多的术语（定义章数 + 提及章数）")
hub = sorted(ITEMS, key=lambda it: -(len(it["defs"]) + it["nment"]))[:8]
for it in hub:
    print(f"    {plain(it['zh'])}（{plain(it['en'])}）：首次 {it['first']}，定义 {len(it['defs'])} 章，另有 {it['nment']} 章提及")

# [3] 一义多名：归并时带进来的不同中文名
print("[3] 一义多名（同一英文，不同中文译名）")
syn = [it for it in ITEMS if any(re.search(r"[一-鿿]", plain(a)) for a in it["alias"])]
print(f"    {len(syn)} 条术语有中文别名，例如：")
for it in syn[:6]:
    zh_alias = [plain(a) for a in it["alias"] if re.search(r"[一-鿿]", plain(a))]
    print(f"    {plain(it['zh'])} = {' = '.join(zh_alias)}（{plain(it['en'])}；{'、'.join(it['defs'])}）")

# [4] 同名异义：中文名（含中文别名）相同，但因英文不兼容而没有归并
print("[4] 同名异义（中文相同，英文不同）")
is_zh = lambda s: re.search(r"[\u4e00-\u9fff]", plain(s))
by_zh, name = defaultdict(list), {}
for it in ITEMS:
    for z in [it["zh"], *filter(is_zh, it["alias"])]:
        k = re.sub(r"\s|\$", "", plain(z)).lower()
        name.setdefault(k, plain(z))
        if it not in by_zh[k]:
            by_zh[k].append(it)
for k, v in by_zh.items():
    if len(v) > 1:
        print(f"    {name[k]}：" + "；".join(f"{plain(it['en'])}（{it['first']}）" for it in v))


# [5] 搜索：所有空格分隔的词都要出现在「中文 + 英文 + 别名 + 拼音首字母」里
def search(q, with_def=False):
    terms = q.lower().split()
    out = []
    for it in ITEMS:
        hay = " ".join([plain(it["zh"]), plain(it["en"]), *map(plain, it["alias"]), it["pyi"], it["py"].replace(" ", "")])
        if with_def:
            hay += " " + plain(it["d"])
        if all(t in hay.lower() for t in terms):
            out.append(it)
    return out


print("[5] 搜索")
for q in ["似然", "likelihood", "kalman", "zxqj", "bootstrap"]:
    r = search(q)
    print(f"    「{q}」→ {len(r)} 条：" + "、".join(plain(it["zh"]) for it in r[:6]) + ("……" if len(r) > 6 else ""))
print(f"    「似然」在解释里也搜：{len(search('似然', with_def=True))} 条")
