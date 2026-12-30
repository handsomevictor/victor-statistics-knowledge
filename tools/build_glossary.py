"""从各章汇总术语，生成 Z3「术语表与索引」的数据。

用法：python tools/build_glossary.py [--skip-write G08,G11] [--dry-run] [--samples N]
  --samples N 随机打印 N 条 A/B 抽取结果，便于抽查质量；--dry-run 不改任何章节文件。

数据来源
  · Part C–G：各章第 1 节的 <table class="std glossary">（列：术语 / 英文 / 一句话解释），逐行抽取；
    术语与解释中的 KaTeX `$...$` 原样保留，交给页面渲染。
  · Part A、B：各章第 1 节的术语表（同上），再加正文中术语首次出现时附英文的写法，只取几类可靠位置：
      1. <strong>中文</strong>（English）或 <strong>中文（English）</strong>（<b> 同理）；
      2. 定义 / 定理 / 性质框的标题「中文（English）」；
      3. 「称为 / 叫做 / 简称」紧跟的「中文（English）」；
      4. 小节标题「3.4 矩母函数（MGF）」。
    英文必须以字母开头、不含汉字与公式；含年份或作者（如「Breiman 2001」「et al.」）的片段会被去掉。
    一句话解释取术语所在的句子：只有当术语后面紧跟「是 / 指 / 定义为 / 衡量 / 即 / ：」等定义性措辞，
    或句子是「……称为 X」时才采用（截短到约 80 字），否则留空，页面显示「见原文」。

归并（去重）
  · 中文键：去掉空白与 `$`，转小写；英文键：去掉括号内容与末尾的缩写（「…, ATE」「… (ATE)」），
    转小写，去掉空格、连字符、撇号，末词去复数 s。中文键相同或英文键相同即视为同一条（并查集）。
  · 例外靠人工列出：SENSE 是同形不同义、必须分开的词，SAME 是写法不同、必须合并的词。
  · 首次出现章节：按 SC.CHAPTERS 顺序，取第一个「定义性出现」（术语表行或 A/B 正文的上述三类位置）。
  · 解释：按章节顺序取第一个非空解释（通常就是首次出现处的解释），并记录它来自哪一章。
  · 相关章节：其他定义性出现的章节（术语表优先），再加正文中提到该术语的章节（按提及次数），
    合计最多 8 个；中文少于 3 个字的术语不做正文匹配（「偏差」「有效」之类会匹配到大量无关文字）。

锚点（幂等）
  · 给每章的术语表加 id="glossary"（已有则不变）；
  · A/B 正文中被采用的 <strong>/<b>，若不在已有 id 的公式框里，补上 id="gl-N"（按出现顺序，跳过已用编号）；
    在公式框里的（框已由 build_formula_sheet.py 加了 fx-N）直接链接到框。
  · --skip-write 列出的章节本次不改文件，链接退回到 #overview。

输出 course/code/Z3_glossary.json，并嵌入 course/Z3-glossary.html 的 /*BEGIN-GLOSSARY*/ … /*END-GLOSSARY*/ 之间；
随后用 tools/embed_code.py 把 course/code/Z3_glossary_query.py 及其运行输出嵌入页面第 7 节。
脚本是幂等的：重复运行不会改变已有的 id。
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "course"
QUERY = ROOT / "code" / "Z3_glossary_query.py"
TAG_RE = re.compile(r"<div\b|</div>")
CJK = r"㐀-鿿"
HAS_CJK = re.compile(f"[{CJK}]")

try:  # 拼音：用于搜索（首字母）与排序；没有安装 pypinyin 时页面退回到浏览器的 localeCompare
    from pypinyin import Style, lazy_pinyin, load_phrases_dict
    load_phrases_dict({"似然": [["sì"], ["rán"]], "对数似然": [["duì"], ["shù"], ["sì"], ["rán"]],
                       "重要性": [["zhòng"], ["yào"], ["xìng"]], "重尾": [["zhòng"], ["wěi"]],
                       "长期": [["cháng"], ["qī"]], "长记忆": [["cháng"], ["jì"], ["yì"]]})
except ImportError:  # pragma: no cover
    lazy_pinyin = None


# ---------------------------------------------------------------- 基础工具
def chapters():
    js = (ROOT / "assets" / "common.js").read_text(encoding="utf-8")
    block = js[js.index("SC.CHAPTERS = ["):js.index("];", js.index("SC.CHAPTERS = ["))]
    out = []
    for m in re.finditer(r"\{ id: '([A-Z]\d+)', part: '([A-Z])', file: '([^']+)', title: '([^']+)'", block):
        cid, part, file, title = m.groups()
        if part in "ABCDEFG" and (ROOT / file).exists():
            out.append((cid, part, file, title))
    return out


def match_end(doc, start):
    depth = 0
    for m in TAG_RE.finditer(doc, start):
        depth += 1 if m.group(0) == "<div" else -1
        if depth == 0:
            return m.end()
    return len(doc)


def plain(s):
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def esc(s):
    return html.escape(s, quote=False)


def zh_key(zh):
    return re.sub(r"[\s$]", "", plain(zh)).lower()


ABBR_TAIL = re.compile(r"\s*[,，]\s*([A-Za-z][A-Za-z0-9\-/. ]{0,14})$")


def en_main(en):
    """去掉括号内容与末尾缩写，得到英文全称（用于归并与正文匹配）。"""
    s = plain(en)
    s = re.sub(r"\$[^$]*\$", "", s)
    s = re.sub(r"\s*[（(][^）)]*[）)]", "", s)
    m = ABBR_TAIL.search(s)
    if m and sum(c.isupper() for c in m.group(1)) >= 2 and " " not in m.group(1).strip():
        s = s[:m.start()]
    return s.strip(" ,;")


def en_key(en):
    s = en_main(en).lower()
    s = s.replace("’", "'")
    words = re.split(r"[\s\-–—']+", s)
    words = [w for w in words if w]
    if not words:
        return ""
    w = words[-1]
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is", "ics")):
        words[-1] = w[:-1]
    k = "".join(words)
    return k if len(k) >= 2 else ""


def en_words(en):
    out = set()
    for w in re.split(r"[\s\-–—/',]+", en_main(en).lower()):
        if w and w not in GENERIC_EN:
            out.add(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def en_compatible(a, b, strict=False):
    """同一中文名下的两个英文是否指同一概念：一方为空、键相同、一方包含另一方，
    或共享一个非泛用词（前 7 个字母相同也算，如 conjugate / conjugacy；reserve / reservation 不算）。"""
    ka, kb = en_key(a), en_key(b)
    if not ka or not kb or ka == kb:
        return True
    if strict:
        return False
    pa, pb = plain(a).lower(), plain(b).lower()
    if pa in pb or pb in pa:
        return True
    wa, wb = en_words(a), en_words(b)
    return any(x == y or (len(x) >= 7 and len(y) >= 7 and x[:7] == y[:7]) for x in wa for y in wb)


def pinyin_of(zh):
    t = re.sub(r"\$[^$]*\$", " ", plain(zh))
    if lazy_pinyin is None:
        return "", ""
    full = []
    for tok in re.findall(rf"[{CJK}]+|[A-Za-z0-9]+", t):   # 拉丁词整体算一个「字」（Vasicek → v）
        full += lazy_pinyin(tok) if HAS_CJK.match(tok) else [tok.lower()]
    py = " ".join(full)
    ini = "".join(p[0] for p in full if p[0].isalnum())
    return py, ini


# ---------------------------------------------------------------- 英文片段清洗
EN_OK = re.compile(r"^[A-Za-z][A-Za-z0-9À-ɏ\s,\-–—'’./()&;:+]*$")
YEAR = re.compile(r"\b1[6-9]\d\d\b|\b20\d\d\b")


def clean_en(raw):
    """A/B 正文括号里的英文：去掉作者 / 年份片段，判断是否像术语。返回 None 表示放弃。"""
    s = plain(raw)
    s = re.split(r"[；;，]", s)[0].strip()            # 中文逗号 / 分号之后通常是补充说明
    if "&" in s:                                      # 「Adam's law & Eve's law」「Engle & Granger」
        return None
    parts = [p.strip() for p in s.split(",")]
    parts = [p for p in parts if p and not YEAR.search(p) and "et al" not in p]
    s = ", ".join(parts)
    if not s or not s[0].isalpha() or HAS_CJK.search(s) or "$" in s or not EN_OK.match(s):
        return None
    if len(re.sub(r"[^A-Za-z]", "", s)) < 2:
        return None
    words = s.split()
    # 只有人名：每个词都大写开头、不是全大写缩写、不超过两个词（Lindeberg–Lévy、Le Cam、Fisher）；
    # 「泊松分布（Poisson）」这类由调用方按中文后缀放行
    if len(words) <= 2 and all(w[0].isupper() for w in words) and not s.isupper() and (
            all(sum(c.isupper() for c in w) == 1 for w in words) or re.search(r"[A-Z][a-zà-ÿ]+[–-][A-Z]", s)):
        return "NAME:" + s
    if re.fullmatch(r"(e\.g\.|i\.e\.|cf\.|vs\.?|etc\.?)", s, re.I):
        return None
    return s


def clean_zh(raw):
    s = raw.strip()
    t = plain(re.sub(r"\$[^$]*\$", "x", s))
    if not HAS_CJK.search(t):
        return None
    if len(t) > 16 or re.search(r"[，。；：！？、“”「」]", t):
        return None
    s = re.sub(r"^的+", "", plain(s)).strip()
    return s or None


# ---------------------------------------------------------------- 一句话解释（A/B）
# 人工排除：正文中用比喻引出的英文术语（「委员会（bagging）」「接力赛（boosting）」）与过于含糊的单字术语
STOP_TEXT = {("B07", "委员会"), ("B07", "接力赛"), ("B13", "因果")}
# 中文后缀 → 英文补全（「泊松分布（Poisson）」→ Poisson distribution）
SUFFIX_EN = {"分布": "distribution", "错误": "error"}
# 这些中文名在不同章节指不同概念，只在英文也一致时才归并
STRICT_ZH = {"价差"}
# 人工抽查后放弃的自动解释（句子不是定义，或截断后读不通）：页面显示「见原文」
DEF_DROP = {("A01", "自然频数"), ("A02", "离散参数"), ("A08", "显著性水平"), ("B16", "变分自编码器"),
            ("A02", "超几何分布"), ("B15", "缩放点积注意力"), ("B07", "梯度提升")}
DANGLING = re.compile(r"(?:为|是|如下|满足|定义为|记作|记为)$")
# 英文（或中英文都）相同、意思却不同的词：键是（章节, 中文键），值是另起一组的名字
SENSE = {("B12", "偏置"): "神经网络的偏置", ("A12", "离散参数"): "GLM 的离散参数", ("G04", "簇（级联）"): "Hawkes 的簇",
         ("F08", r"分裂\hatr"): "分裂 R-hat", ("B16", "得分"): "对数据求导的得分", ("E07", "值函数"): "动态规划的值函数",
         ("C13", "秩"): "矩阵的秩", ("A00", "秩"): "矩阵的秩", ("D11", "标定"): "模型标定", ("E13", "基线"): "预测的基线",
         ("G13", "i^2"): "异质性 I²"}
# 写法差得太远、其实是同一个词：后一个并入前一个
SAME = [(("A16", "marchenko–pastur分布"), ("D05", "marchenko–pastur分布")), (("A02", "最大似然估计/对数似然"), ("A07", "最大似然估计")),
        (("A07", "偏差/无偏"), ("A07", "偏差")),
        (("B14", "har模型"), ("D12", "har"))]
GENERIC_EN = {"function", "model", "rate", "test", "time", "price", "value", "process", "distribution", "estimator",
              "estimate", "effect", "error", "standard", "of", "the", "a", "an", "and", "in", "on", "for", "to", "method"}


CUE_AFTER = re.compile(r"^\s*(?:是|指|就是|即|定义为|衡量|刻画|表示|描述|度量|用来|用于|：|:|——|=)")
SENT_END = "。；！？"


def sentence_def(doc, s, e, lo, hi):
    """doc[s:e] 是「术语（English）」本身；[lo, hi) 是所在块。返回 (解释HTML, 是否可用)。"""
    a = s
    while a > lo and doc[a - 1] not in SENT_END:
        a -= 1
    b = e
    while b < hi and doc[b] not in SENT_END:
        b += 1
    before, after = plain(doc[a:s]), plain(doc[e:b])
    if re.search(r"(称为|叫做|叫作|简称)\s*$", before) and len(before) >= 6:
        txt = re.sub(r"[，,]?\s*(?:我们)?(?:把它|将其|它)?\s*(称为|叫做|叫作|简称)\s*$", "", before).strip()
        txt = re.sub(r"^(?:若|如果|当|设|令|这里|此时)\s*", "", txt)
    elif CUE_AFTER.match(after):
        txt = after.lstrip("：:—= ").strip()
        txt = re.sub(r"^(?:是|指|就是|即|定义为)\s*", "", txt).strip()
    else:
        return "", False
    txt = txt.lstrip("）)」』”，,、 ")
    if re.match(r"^(?:它们|这|该|此|其)", txt) or txt.count("{") != txt.count("}"):
        return "", False                       # 指代上文、或截到了公式内部：不如留空
    txt = shorten(txt)
    if len(re.sub(r"\$[^$]*\$", "x", txt).rstrip("…")) < 6:
        return "", False
    return esc(txt), True


def shorten(t, n=80):
    t = t.strip(" ，,：:")
    if len(t) <= n:
        return t
    cut = t[:n]
    k = max(cut.rfind("，"), cut.rfind("、"), cut.rfind(","))
    if k >= n // 2:
        cut = cut[:k]
    if cut.count("$") % 2:
        cut = cut[:cut.rfind("$")].rstrip()
    return cut.rstrip(" ，,：:") + "…"


# ---------------------------------------------------------------- 抽取
def main_region(doc):
    """正文范围：<main> 中去掉第 7 节（代码）与第 10 节（延伸阅读）。返回若干 (start, end)。"""
    m0, m1 = doc.find("<main>"), doc.find("</main>")
    m0 = 0 if m0 < 0 else m0
    m1 = len(doc) if m1 < 0 else m1
    cuts = []
    for sec in ("code", "reading"):
        p = doc.find(f'<h2 id="{sec}"')
        if p >= 0:
            q = doc.find("<h2 ", p + 5)
            cuts.append((p, q if 0 <= q < m1 else m1))
    spans, cur = [], m0
    for p, q in sorted(cuts):
        spans.append((cur, p))
        cur = q
    spans.append((cur, m1))
    return [(a, b) for a, b in spans if b > a]


def fx_boxes(doc):
    """已有 id 的公式框：[(start, end, id)]"""
    out = []
    for m in re.finditer(r'<div class="box (?:def|thm|prop|note|warn)[^"]*" id="([^"]+)">', doc):
        out.append((m.start(), match_end(doc, m.start()), m.group(1)))
    return out


def enclosing(boxes, pos):
    for a, b, i in boxes:
        if a <= pos < b:
            return i
    return None


def prev_anchor(doc, pos):
    ids = [(m.start(), m.group(1)) for m in re.finditer(r'<(?:h2|h3|div)[^>]* id="([^"]+)"', doc[:pos])]
    return ids[-1][1] if ids else ""


def block_bounds(doc, pos, lo, hi):
    a = max(doc.rfind(t, lo, pos) for t in ("<p", "<li", "<td", "<div", "<dd"))
    a = lo if a < 0 else doc.find(">", a) + 1
    ends = [doc.find(t, pos, hi) for t in ("</p>", "</li>", "</td>", "</div>", "</dd>")]
    ends = [x for x in ends if x >= 0]
    return a, (min(ends) if ends else hi)


STRONG_A = re.compile(r'<(strong|b)( id="gl-\d+")?>((?:(?!</?\1\b).){1,80}?)</\1>（([^）<]{1,90})）', re.S)
STRONG_B = re.compile(r'<(strong|b)( id="gl-\d+")?>((?:(?!</?\1\b|（).){1,60}?)（([^）<]{1,90})）</\1>', re.S)
CUE = re.compile(rf"(?:称为|叫做|叫作|简称)\s*([{CJK}][{CJK}A-Za-z0-9 \-]{{1,11}})（([A-Za-z][^）<]{{1,80}})）")
BOX_TITLE = re.compile(r'<div class="box (def|thm|prop)"(?: id="([^"]+)")?>\s*<div class="box-title">(.*?)</div>', re.S)
HEADING = re.compile(rf"<h3>\d+\.\d+ ([{CJK}][{CJK}A-Za-z0-9 ]{{1,12}})（([A-Za-z][^）<]{{1,40}})）")
TITLE_PAIR = re.compile(rf"(?:^|与|和|、|及|；)\s*([^\s（）与和、；][^（）与和、；]{{0,15}}?)（([^）]+)）")


def finish_pair(cid, zh, en):
    """校验并补全一对（中文, 英文）；不合格返回 None。"""
    if not zh or not en or (cid, zh) in STOP_TEXT:
        return None
    suf = next((k for k in SUFFIX_EN if zh.endswith(k)), None)
    if en.startswith("NAME:"):
        en = en[5:]
        if suf != "分布":      # 只有人名的括号：只在「XX 分布（Poisson）」中当作术语
            return None
    if suf and SUFFIX_EN[suf] not in en.lower() and len(en.split()) <= 2 and "/" not in en:
        en = f"{en} {SUFFIX_EN[suf]}"
    return zh, en


def extract_text_terms(cid, doc):
    """A/B 章：返回 [dict(pos, end, kind, zh, en, def, anchor)]，kind ∈ strong / title / cue。"""
    spans = main_region(doc)
    inside = lambda p: any(a <= p < b for a, b in spans)
    boxes = fx_boxes(doc)
    found = []
    for rx in (STRONG_A, STRONG_B):
        for m in rx.finditer(doc):
            if not inside(m.start()):
                continue
            pair = finish_pair(cid, clean_zh(m.group(3)), clean_en(m.group(4)))
            if pair:
                found.append(dict(pos=m.start(), end=m.end(), kind="strong", zh=pair[0], en=pair[1], tag=m.group(1),
                                  has_id=bool(m.group(2)), id=(m.group(2) or "")[5:-1]))
    maths = [(x.start(), x.end()) for x in re.finditer(r"\$\$.*?\$\$|\$[^$]+\$", doc, re.S)]
    for m in CUE.finditer(doc):
        if not inside(m.start()) or any(a <= m.start() < b for a, b in maths):
            continue
        pair = finish_pair(cid, clean_zh(m.group(1)), clean_en(m.group(2)))
        if pair:
            found.append(dict(pos=m.start(1), end=m.end(), kind="cue", zh=pair[0], en=pair[1]))
    for m in BOX_TITLE.finditer(doc):
        if not inside(m.start()):
            continue
        pairs = [finish_pair(cid, clean_zh(p.group(1)), clean_en(p.group(2))) for p in TITLE_PAIR.finditer(plain(m.group(3)))]
        n_raw = len(TITLE_PAIR.findall(plain(m.group(3))))
        for pair in filter(None, pairs):
            found.append(dict(pos=m.start(), end=m.end(), kind="title", zh=pair[0], en=pair[1], box=m.group(2) or "", single=n_raw == 1))
    for m in HEADING.finditer(doc):          # 「3.4 矩母函数（MGF）」这类小节标题
        if not inside(m.start()):
            continue
        pair = finish_pair(cid, clean_zh(m.group(1)), clean_en(m.group(2)))
        if pair:
            found.append(dict(pos=m.start(), end=m.end(), kind="heading", zh=pair[0], en=pair[1]))
    found.sort(key=lambda d: d["pos"])
    # 解释：标题来源取框正文第一句（标题里只有一个术语时）；其余取所在句子
    for d in found:
        if d["kind"] == "title":
            body = doc[d["end"]:match_end(doc, d["pos"]) - len("</div>")]
            txt = plain(re.sub(r"\$\$.*?\$\$", " ", body, flags=re.S))
            first = re.split(r"[。；]", txt)[0].strip()
            first = re.sub(r"[（(]$", "", first.rstrip("…")).strip().rstrip("：:").strip()
            # 定理框的第一句通常是条件（「X 独立同分布，E X = μ」），不是解释
            ok = (d["single"] and m_type(doc, d["pos"]) != "thm" and len(first) >= 8
                  and first.count("{") == first.count("}") and not DANGLING.search(first))
            short = shorten(first) if ok else ""
            d["def"] = esc(short) if len(re.sub(r"\$[^$]*\$", "x", short).rstrip("…")) >= 6 else ""
            d["anchor"] = d["box"]
        elif d["kind"] == "heading":
            d["def"], d["anchor"] = "", ""
        else:
            lo, hi = block_bounds(doc, d["pos"], 0, len(doc))
            d["def"], _ = sentence_def(doc, d["pos"], d["end"], lo, hi)
            d["anchor"] = enclosing(boxes, d["pos"]) or ""
        if (cid, d["zh"]) in DEF_DROP:
            d["def"] = ""
    return found


def m_type(doc, pos):
    m = re.match(r'<div class="box (\w+)', doc[pos:pos + 40])
    return m.group(1) if m else ""


def extract_glossary(doc):
    m = re.search(r'<table class="std glossary"[^>]*>(.*?)</table>', doc, re.S)
    if not m:
        return None, []
    tb = re.search(r"<tbody>(.*?)</tbody>", m.group(1), re.S)
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", tb.group(1) if tb else "", re.S):
        tds = [t.strip() for t in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if len(tds) >= 3 and plain(tds[0]):
            rows.append((tds[0], tds[1], tds[2]))
    return m.start(), rows


def body_text(doc):
    spans = main_region(doc)
    t = " ".join(doc[a:b] for a, b in spans)
    t = re.sub(r"<script\b.*?</script>|<pre\b.*?</pre>|<table class=\"std glossary\".*?</table>", " ", t, flags=re.S)
    return plain(t).lower()


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-write", default="", help="逗号分隔的章节 id：本次不改这些章节的文件")
    ap.add_argument("--samples", type=int, default=0, help="打印 A/B 抽取样例的条数（质量抽查用）")
    ap.add_argument("--dry-run", action="store_true", help="不改任何章节文件（只输出 JSON 与 Z3 页面）")
    args = ap.parse_args()
    skip = {s.strip() for s in args.skip_write.split(",") if s.strip()}

    chs = chapters()
    order = {c[0]: i for i, c in enumerate(chs)}
    info = {c[0]: dict(part=c[1], file=c[2], title=c[3]) for c in chs}
    occ = []          # 每个定义性出现
    texts = {}
    per_ch = {}
    has_gl = {}
    for cid, part, file, title in chs:
        path = ROOT / file
        doc = path.read_text(encoding="utf-8")
        orig = doc
        writable = cid not in skip and not args.dry_run
        if part in "AB":
            terms = extract_text_terms(cid, doc)
            seen = set()
            keep = []
            for d in terms:          # 同一章同一术语只取第一次
                k = zh_key(d["zh"])
                if k in seen:
                    continue
                seen.add(k)
                keep.append(d)
            # 给框外的 <strong>/<b> 补 id（从后往前替换，位置不失效）
            used = set(int(x) for x in re.findall(r'id="gl-(\d+)"', doc))
            need = [d for d in keep if d["kind"] == "strong" and not d["anchor"]]
            nxt = 0
            assign = {}
            for d in need:            # 按出现顺序分配编号
                if d["has_id"]:
                    d["anchor"] = d["id"]
                    continue
                if not writable:
                    d["anchor"] = prev_anchor(doc, d["pos"]) or "overview"
                    continue
                nxt += 1
                while nxt in used:
                    nxt += 1
                used.add(nxt)
                assign[d["pos"]] = f"gl-{nxt}"
                d["anchor"] = f"gl-{nxt}"
            for pos in sorted(assign, reverse=True):
                tag = "strong" if doc.startswith("<strong>", pos) else "b"
                assert doc.startswith(f"<{tag}>", pos)
                doc = doc[:pos] + f'<{tag} id="{assign[pos]}">' + doc[pos + len(tag) + 2:]
            # 术语表（A、B 各章后来也补上了）：解释以术语表为准，链接仍指向正文里最早出现的位置
            rows = extract_glossary(doc)[1]
            has_gl[cid] = bool(rows)
            in_table = {zh_key(zh) for zh, _, _ in rows}
            where = {}
            for d in keep:
                if not d["anchor"]:
                    d["anchor"] = prev_anchor(doc, d["pos"]) or "overview"
                where[zh_key(d["zh"])] = d["anchor"]
            for zh, en, d in rows:
                occ.append(dict(ch=cid, src="glossary", zh=zh, en=en, d=d, anchor=where.get(zh_key(zh), "glossary")))
            rest = [d for d in keep if zh_key(d["zh"]) not in in_table]
            for d in rest:
                occ.append(dict(ch=cid, src=d["kind"], zh=esc(d["zh"]), en=esc(d["en"]), d=d["def"], anchor=d["anchor"]))
            per_ch[cid] = len(rows) + len(rest)
        else:
            pos, rows = extract_glossary(doc)
            if pos is not None and writable:
                doc = re.sub(r'<table class="std glossary">', '<table class="std glossary" id="glossary">', doc, count=1)
            anchor = "glossary" if 'class="std glossary" id="glossary"' in doc else "overview"
            has_gl[cid] = anchor == "glossary"
            for zh, en, d in rows:
                occ.append(dict(ch=cid, src="glossary", zh=zh, en=en, d=d, anchor=anchor))
            per_ch[cid] = len(rows)
        if doc != orig:
            path.write_text(doc, encoding="utf-8")
        texts[cid] = body_text(doc)

    # ---------- 归并（并查集）
    parent = list(range(len(occ)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    sense = [SENSE.get((o["ch"], zh_key(o["zh"])), "") for o in occ]
    unused = set(SENSE) - {(o["ch"], zh_key(o["zh"])) for o in occ}
    if unused:
        print("⚠ SENSE 里这些条目没有对上，请检查：", unused)

    def union(i, j):
        ra, rb = find(i), find(j)
        if ra != rb and sense[i] == sense[j]:
            parent[max(ra, rb)] = min(ra, rb)
    by_zh, by_en = defaultdict(list), defaultdict(list)
    for i, o in enumerate(occ):
        if zh_key(o["zh"]):
            by_zh[zh_key(o["zh"])].append(i)
        if en_key(o["en"]):
            by_en[en_key(o["en"])].append(i)
    for idx in by_en.values():                 # 英文全称相同：直接归并
        for j in idx[1:]:
            union(idx[0], j)
    for z, idx in by_zh.items():               # 中文相同：英文兼容才归并（「偏差」bias / deviance 不归并）
        for x in range(len(idx)):
            for y in range(x):
                if en_compatible(occ[idx[x]]["en"], occ[idx[y]]["en"], strict=z in STRICT_ZH):
                    union(idx[x], idx[y])
    at = {(o["ch"], zh_key(o["zh"])): i for i, o in enumerate(occ)}
    for a, b in SAME:
        if a in at and b in at:
            union(at[a], at[b])
        else:
            print("⚠ SAME 里这一对没有对上：", a, b)
    groups = defaultdict(list)
    for i in range(len(occ)):
        groups[find(i)].append(i)

    items = []
    for idx in groups.values():
        os_ = sorted((occ[i] for i in idx), key=lambda o: (order[o["ch"]], o["src"] != "glossary"))
        first = os_[0]
        zhs, ens = [], []
        for o in os_:
            if zh_key(o["zh"]) not in [zh_key(z) for z in zhs]:
                zhs.append(o["zh"])
            if o["en"] and en_key(o["en"]) not in [en_key(e) for e in ens] and plain(o["en"]).lower() not in [plain(e).lower() for e in ens]:
                ens.append(o["en"])
        dsrc = next((o for o in os_ if plain(o["d"])), None)
        def_chs = []
        for o in os_:
            if o["ch"] not in def_chs:
                def_chs.append(o["ch"])
        gloss = [c for c in def_chs if any(o["ch"] == c and o["src"] == "glossary" for o in os_)]
        # 正文提及
        needles = set()
        for z in zhs:
            t = re.sub(r"\s+", " ", plain(re.sub(r"\$([^$]*)\$", r"\1", z))).lower()
            if len(re.sub(r"[^㐀-鿿]", "", t)) >= 3 or (HAS_CJK.search(t) and len(t.replace(" ", "")) >= 3 and re.search(r"[a-z]", t)):
                needles.add(t)
        for e in ens:
            m = en_main(e).lower()
            if len(m) >= 8:
                needles.add(m)
        mention = {}
        for cid, txt in texts.items():
            if cid in def_chs:
                continue
            n = sum(txt.count(nd) for nd in needles)
            if n:
                mention[cid] = n
        others = [c for c in def_chs[1:]]
        others = sorted(others, key=lambda c: (c not in gloss, order[c]))
        more = sorted(mention, key=lambda c: (-mention[c], order[c]))
        related = (others + more)[:8]
        related.sort(key=lambda c: order[c])
        py, ini = pinyin_of(first["zh"])
        items.append(dict(
            zh=first["zh"], en=ens[0] if ens else "", alias=zhs[1:] + ens[1:],
            d=dsrc["d"] if dsrc else "", dch=dsrc["ch"] if dsrc else "",
            first=first["ch"], part=info[first["ch"]]["part"], src=first["src"],
            href=f'{info[first["ch"]]["file"]}#{first["anchor"]}',
            defs=def_chs, gloss=gloss, rel=related, nment=len(mention),
            py=py, pyi=ini,
        ))
    items.sort(key=lambda it: (order[it["first"]], it["py"] or plain(it["zh"])))
    by_part = defaultdict(int)
    for it in items:
        by_part[it["part"]] += 1
    n_src = defaultdict(int)
    for o in occ:
        n_src["glossary" if o["src"] == "glossary" else "text"] += 1
    data = dict(
        items=items,
        chapters={c: dict(part=v["part"], file=v["file"], title=v["title"], n=per_ch.get(c, 0), gl=has_gl.get(c, False))
                  for c, v in info.items()},
        stats=dict(total=len(items), by_part=dict(sorted(by_part.items())), occurrences=len(occ),
                   from_glossary=n_src["glossary"], from_text=n_src["text"],
                   with_def=sum(1 for it in items if plain(it["d"])), pinyin=lazy_pinyin is not None),
    )
    (ROOT / "code" / "Z3_glossary.json").write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
    page = ROOT / "Z3-glossary.html"
    if page.exists():
        doc = page.read_text(encoding="utf-8")
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        doc2, n = re.subn(r"/\*BEGIN-GLOSSARY\*/.*?/\*END-GLOSSARY\*/", lambda _: "/*BEGIN-GLOSSARY*/" + payload + "/*END-GLOSSARY*/", doc, flags=re.S)
        assert n == 1, "Z3 页面中找不到 /*BEGIN-GLOSSARY*/ 标记"
        if doc2 != doc:
            page.write_text(doc2, encoding="utf-8")
        # 代码实验：把查询脚本与它的真实输出嵌入页面（与各章相同的 tools/embed_code.py）
        if 'id="code-z3"' in doc2 and QUERY.exists():
            subprocess.run([sys.executable, str(Path(__file__).with_name("embed_code.py")), str(page), str(QUERY), "code-z3", "out-z3"],
                           check=True, capture_output=True)
    print(f"{len(items)} 条术语（{len(occ)} 次定义性出现：术语表 {n_src['glossary']}、A/B 正文 {n_src['text']}），"
          f"按首次出现 Part：" + "、".join(f"{p} {n}" for p, n in sorted(by_part.items())) +
          f"；有一句话解释的 {data['stats']['with_def']} 条" + ("" if lazy_pinyin else "；未安装 pypinyin，拼音字段为空"))
    if args.samples:
        import random
        rnd = random.Random(3)
        ab = [o for o in occ if o["src"] != "glossary"]
        for o in rnd.sample(ab, min(args.samples, len(ab))):
            print(f"  [{o['ch']} {o['src']:6}] {plain(o['zh'])} | {plain(o['en'])} | {plain(o['d']) or '（见原文）'}")


if __name__ == "__main__":
    main()
