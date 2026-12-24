"""全站静态一致性审计（Z3）：不打开浏览器，只读 HTML 源码。

检查：
  1. <head>：lang、charset、viewport、CDN 库与版本一致；<title> 格式为「<ID> <标题> · 统计 &amp; ML 交互教程」
  2. data-chapter 与文件名一致、在 SC.CHAPTERS 中；h1 以章节 id 开头；有 subtitle 与 #toc
  3. 10 个小节的编号 1–10 连续；「图 N」编号从 1 连续；习题编号从 1 连续
  4. 交叉引用：正文中「A07 点估计」这类「章节 id + 名称」与 SC.CHAPTERS 的标题 / 主题是否吻合；
     relmap 节点 chapter 与 label 前缀一致
  5. 代码实验：引用的 code/*.py 存在；代码块与输出块非空
  6. 跨页链接与锚点存在
用法：python tools/audit_site.py   退出码非 0 表示有问题。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "course"
js = (ROOT / "assets" / "common.js").read_text(encoding="utf-8")
CH = {m.group(1): {"file": m.group(2), "title": m.group(3), "topics": m.group(4)}
      for m in re.finditer(r"\{ id: '([A-Z]\d+)', part: '[A-Z]', file: '([^']+)', title: '([^']+)', topics: '([^']+)'", js)}
CDN = {}
problems, notes = [], []
# 概念 → 主要讲授它的章节（交叉引用应指向其中之一）
CONCEPTS = [(k, v.split()) for k, v in {
    r"贝叶斯定理": "A01", r"全方差公式|全期望公式": "A01", r"条件概率": "A01",
    r"二项分布|泊松分布": "A02 A04", r"厚尾|t 分布|柯西": "A03 A06", r"特征函数|MGF|矩母函数|累积量": "A05", r"变量变换": "A05",
    r"大数定律|中心极限定理|CLT|Delta 方法": "A06", r"最大似然|MLE|Fisher 信息|Cramér–Rao|得分函数": "A07 A12", r"矩估计": "A07",
    r"置信区间|假设检验|p 值|功效|似然比检验": "A08", r"多重检验|Bonferroni|FDR|p-hacking|辛普森": "A09",
    r"Bootstrap|自助法|自助样本|置换检验|Jackknife|重抽样": "A10", r"协方差|方差的运算": "A01 A05 A16 A14", r"最小二乘|OLS|高斯-马尔可夫|杠杆值|帽子矩阵|多重共线性": "A11",
    r"广义线性模型|GLM|连接函数|泊松回归|指数族": "A12", r"共轭先验|MCMC|Metropolis|Gibbs|层次模型|后验预测": "A13",
    r"ACF|PACF|ARIMA|单位根|平稳性": "A14", r"GARCH|ARCH|协整|VAR\b": "A15",
    r"马氏距离|Copula|因子模型|多元正态": "A16", r"偏差[-–]方差|经验风险最小化|ERM": "B01",
    r"交叉验证|ROC|AUC|混淆矩阵|校准曲线|PR 曲线": "B02 B18", r"岭回归|Lasso|ElasticNet|正则化路径": "B03",
    r"逻辑回归": "A12 B04", r"朴素贝叶斯|LDA|QDA|k 近邻|KNN": "B04", r"支持向量机|SVM|核技巧": "B05", r"决策树|基尼|信息增益|剪枝": "B06",
    r"随机森林|梯度提升|AdaBoost|Bagging|XGBoost": "B07", r"k-means|GMM|EM 算法|DBSCAN|层次聚类": "B08",
    r"t-SNE|UMAP|核 PCA": "B09", r"高斯过程|贝叶斯优化": "B10", r"梯度下降|SGD|Adam|动量|学习率": "B11",
    r"反向传播|BatchNorm|Dropout|感知机|MLP": "B12", r"卷积|池化|感受野|CNN": "B13", r"RNN|LSTM|GRU|梯度消失": "B14",
    r"Transformer|注意力|位置编码": "B15", r"VAE|GAN|扩散模型": "B16", r"SHAP|LIME|PDP|ICE|置换重要性": "B17",
    r"前推验证|清洗|禁区|回测过拟合|Deflated Sharpe": "B18",
    r"潜在结果|后门准则|因果图|d-分离|对撞偏倚": "C01", r"倾向得分|双重差分|工具变量|断点回归|合成控制": "C02",
    r"CUPED|序贯检验|SPRT": "C03", r"卡尔曼滤波|Kalman": "C04 A15", r"隐马尔可夫|Viterbi|Baum–Welch|体制切换": "C05",
    r"极值理论|GEV|GPD|Hill 估计": "C06", r"共形预测": "C07", r"Kaplan|生存函数|Cox 模型|删失": "C08",
    r"多重插补|MCAR|MNAR": "C09", r"核密度估计|Wilcoxon|Mann–Whitney|KS 检验": "C10",
    r"老虎机|bandit|UCB|Thompson": "C11", r"Q-learning|贝尔曼方程|策略梯度|PPO": "C12",
    r"BPE|LoRA|SFT": "C13", r"RLHF|DPO|奖励模型": "C14", r"InfoNCE|对比学习|RAG|向量检索": "C15", r"GCN|图神经网络|消息传递": "C16",
}.items()]


def strip_tags(s):
    return re.sub(r"<[^>]+>", " ", s)


def norm(s):
    return re.sub(r"[\s/、，,·（）()]", "", s)


for path in sorted(ROOT.glob("*.html")):
    doc = path.read_text(encoding="utf-8")
    name = path.name
    P = lambda msg: problems.append(f"{name}: {msg}")
    # 1. head
    for need in ['<html lang="zh-CN">', '<meta charset="utf-8">', 'name="viewport"', 'assets/style.css', 'assets/common.js']:
        if need not in doc:
            P(f"缺少 {need}")
    for src in re.findall(r'<(?:script src|link rel="stylesheet" href)="(https://[^"]+)"', doc):
        lib = re.sub(r"@[\d.]+|/[\d.]+/", "@*", src)
        ver = re.findall(r"@([\d.]+)|/ajax/libs/[^/]+/([\d.]+)/", src)
        CDN.setdefault(lib, {}).setdefault(str(ver), []).append(name)
    if name == "index.html":
        continue
    cid = name.split("-")[0]
    m = re.search(r"<title>(.*?)</title>", doc)
    if cid not in CH:
        P("章节 id 不在 SC.CHAPTERS 中"); continue
    if CH[cid]["file"] != name:
        P(f"文件名与 SC.CHAPTERS 不一致（{CH[cid]['file']}）")
    if not m or not re.fullmatch(rf"{cid} .+ · 统计 &amp; ML 交互教程", m.group(1)):
        P(f"<title> 格式不一致：{m.group(1) if m else None}")
    if f'data-chapter="{cid}"' not in doc:
        P("data-chapter 与文件名不一致")
    h1 = re.search(r"<h1>(.*?)</h1>", doc, re.S)
    if not h1 or not strip_tags(h1.group(1)).startswith(cid + " "):
        P(f"h1 不以章节 id 开头：{h1.group(1)[:40] if h1 else None}")
    if 'class="subtitle"' not in doc:
        P("缺少 subtitle")
    if '<div id="toc"></div>' not in doc:
        P("缺少 #toc")
    # 3. 编号
    nos = [int(x) for x in re.findall(r'<h2 id="[^"]+"><span class="sec-no">(\d+)</span>', doc)]
    if nos != list(range(1, 11)):
        P(f"小节编号不连续：{nos}")
    figs = [int(x) for x in re.findall(r'<span class="viz-no">图 (\d+)</span>', doc)]
    if figs != list(range(1, len(figs) + 1)):
        P(f"图号不连续：{figs}")
    body = re.sub(r"<script>.*?</script>", "", doc, flags=re.S)
    refs = [int(x) for x in re.findall(r"图 ?(\d+)", strip_tags(re.sub(r'<span class="viz-no">图 \d+</span>', "", body)))]
    if figs and any(r > len(figs) for r in refs):
        P(f"正文引用了不存在的图：{sorted(set(r for r in refs if r > len(figs)))}（共 {len(figs)} 个图）")
    exs = [int(x) for x in re.findall(r'<div class="ex-head">.*?习题 (\d+)</div>', doc)]
    if exs != list(range(1, len(exs) + 1)):
        P(f"习题编号不连续：{exs}")
    exrefs = [int(x) for x in re.findall(r"习题 ?(\d+)", strip_tags(re.sub(r'<div class="ex-head">.*?</div>', "", body)))]
    if exs and any(r > len(exs) for r in exrefs):
        P(f"引用了不存在的习题：{sorted(set(r for r in exrefs if r > len(exs)))}（共 {len(exs)} 道）")
    # 4. 交叉引用：「A07 的最大似然」「Fisher 信息（A07）」——概念应指向讲授它的章节
    text = strip_tags(body)
    for ref in set(re.findall(r"\b([ABCDEFG]\d\d)\b", text)):
        if ref not in CH:
            P(f"引用了不存在的章节 {ref}")
    for kw, homes in CONCEPTS:
        for rm in re.finditer(rf"\b([ABCDEFG]\d\d)(?:[ ]?的|[ ]?中的|[ ]?里的|[ ]?中|[ ]?讲的|[ ]?)[ ]?({kw})", text):
            if rm.group(1) not in homes and rm.group(1) != cid:
                notes.append(f"{name}: 「{rm.group(0)}」：{rm.group(2)} 在 {'/'.join(homes)}")
        for rm in re.finditer(rf"({kw})[^（。；，]{{0,6}}（((?:[ABCDEFG]\d\d[、，/ ]*)+)）", text):
            ids = re.findall(r"[ABCDEFG]\d\d", rm.group(2))
            if ids and not any(i in homes or i == cid for i in ids):
                notes.append(f"{name}: 「{rm.group(0)}」：{rm.group(1)} 在 {'/'.join(homes)}")
    for nm in re.finditer(r"label: '([ABCDEFG]\d\d)[^']*', [^}]*chapter: '([ABCDEFG]\d\d)'", doc):
        if nm.group(1) != nm.group(2):
            P(f"relmap 节点 label {nm.group(1)} 与 chapter {nm.group(2)} 不一致")
    # 5. 代码
    for py in set(re.findall(r'href="(code/[^"]+\.py)"', doc)):
        if not (ROOT / py).exists():
            P(f"代码文件不存在：{py}")
    for cm in re.finditer(r'<code class="language-python" id="([^"]+)">(.*?)</code>', doc, re.S):
        if len(cm.group(2).strip()) < 50:
            P(f"代码块 #{cm.group(1)} 为空")
    for om in re.finditer(r'<div class="code-out" id="([^"]+)">(.*?)</div>', doc, re.S):
        if len(om.group(2).strip()) < 20:
            P(f"输出块 #{om.group(1)} 为空")
    # 6. 跨页锚点
    for href in re.findall(r'href="([A-Z]\d+-[^"#]+\.html)#([^"]+)"', doc):
        tgt = ROOT / href[0]
        if not tgt.exists():
            P(f"链接目标不存在：{href[0]}")
        elif f'id="{href[1]}"' not in tgt.read_text(encoding="utf-8"):
            P(f"跨页锚点不存在：{href[0]}#{href[1]}")

for lib, vers in CDN.items():
    if len(vers) > 1:
        problems.append(f"CDN 版本不一致：{lib} → " + "；".join(f"{v}: {len(f)} 页" for v, f in vers.items()))

print(f"审计 {len(list(ROOT.glob('*.html')))} 个页面")
print(f"问题 {len(problems)} 个：")
for p in problems:
    print("  ✗", p)
print(f"交叉引用待人工核对 {len(notes)} 处：")
for n in notes:
    print("  ?", n)
sys.exit(1 if problems else 0)
