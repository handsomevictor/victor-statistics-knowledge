"""C13 大语言模型训练 I：BPE 分词、交叉熵与困惑度、n-gram 与 softmax 语言模型、温度、
数据缩放律（含不可约损失）、Chinchilla 计算最优分配、SFT 的损失掩码、LoRA 的低秩更新。

只用 numpy / scipy / scikit-learn（没有 torch）。语料由一个小型随机文法生成，
随机数发生器与网页 common.js 中的 mulberry32 逐位相同，因此网页与本脚本得到同一份语料、同一串 BPE 合并。
"""
import math
from collections import Counter, defaultdict

import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import LinearRegression

np.set_printoptions(precision=4, suppress=True)
MASK = 0xFFFFFFFF


class Mulberry32:
    """与 SC.rng(seed) 相同的 32 位伪随机数发生器。"""
    def __init__(self, seed):
        self.a = (seed & MASK) or 1

    def random(self):
        self.a = (self.a + 0x6D2B79F5) & MASK
        a = self.a
        t = ((a ^ (a >> 15)) * (1 | a)) & MASK
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & MASK)) & MASK) ^ t
        return ((t ^ (t >> 14)) & MASK) / 4294967296

    def int(self, n):
        return int(self.random() * n)

    def choice(self, xs):
        return xs[self.int(len(xs))]


# ---------------- 小型随机文法：英文（有词形变化）+ 中文（无空格） ----------------
SUBJ = ["the trader", "a trader", "traders", "the buyer", "buyers", "the seller", "sellers", "the market maker",
        "market makers", "the fund", "funds", "the analyst", "analysts", "the miner", "miners"]
VPAST = ["bought", "sold", "traded", "hedged", "priced", "watched", "tracked", "shorted", "rebalanced", "liquidated"]
VING = ["buying", "selling", "trading", "hedging", "pricing", "watching", "tracking", "shorting", "rebalancing", "liquidating"]
OBJ = ["bitcoin", "ether", "tokens", "stablecoins", "futures", "options", "the newest tokens", "the riskiest options",
       "cheaper futures", "the lowest bids", "the highest offers", "liquid pairs", "volatile pairs"]
TIME = ["after the rally", "before the crash", "during the selloff", "when prices were lower",
        "when volatility was higher", "as liquidity was thinning", "while the market was falling",
        "while the market was rising", "at the open", "near the close"]
ADJ = ["cheaper", "riskier", "safer", "higher", "lower", "faster", "slower", "more volatile", "less liquid"]
ZS = ["交易员", "做市商", "基金", "分析师", "矿工", "散户", "机构", "量化基金"]
ZT = ["在上涨之后", "在暴跌之前", "在抛售期间", "在价格较低时", "在波动率较高时", "在流动性变差时", "在开盘时", "在收盘前"]
ZV = ["买入了", "卖出了", "对冲了", "减持了", "增持了", "观察了", "做空了", "清算了"]
ZO = ["比特币", "以太坊", "稳定币", "期货", "期权", "现货", "永续合约", "新代币"]


def sentence(R):
    if R.random() < 0.4:
        return R.choice(ZS) + R.choice(ZT) + R.choice(ZV) + R.choice(ZO)
    k = R.int(4)
    if k == 0:
        return f"{R.choice(SUBJ)} {R.choice(VPAST)} {R.choice(OBJ)} {R.choice(TIME)}"
    if k == 1:
        return f"{R.choice(SUBJ)} started {R.choice(VING)} {R.choice(OBJ)} {R.choice(TIME)}"
    if k == 2:
        return f"{R.choice(SUBJ)} kept {R.choice(VING)} {R.choice(OBJ)}"
    return f"{R.choice(OBJ)} looked {R.choice(ADJ)} {R.choice(TIME)}"


def corpus(seed, n):
    R = Mulberry32(seed)
    return [sentence(R) for _ in range(n)]


# ---------------- BPE（Sennrich et al. 2016）：从字符开始，反复合并最频繁的相邻对 ----------------
EOW = "_"   # 词尾标记（论文中写作 </w>）


def word_freqs(sents):
    return Counter(w for s in sents for w in s.split(" "))


def bpe_train(freqs, n_merges, verbose=0):
    words = {tuple(w) + (EOW,): f for w, f in freqs.items()}
    merges = []
    for step in range(n_merges):
        pairs = Counter()
        for sym, f in words.items():
            for a, b in zip(sym, sym[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))      # 频数最大；并列时取字典序最小的对
        if pairs[best] < 2:
            break
        if step < verbose:
            top = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
            print(f"    #{step + 1}: {best[0]}+{best[1]} → {best[0] + best[1]} ({pairs[best]})；"
                  f"top-4 {[(a + '·' + b, c) for (a, b), c in top]}")
        merges.append(best)
        words = {merge_word(sym, best): f for sym, f in words.items()}
    return merges, words


def merge_word(sym, pair):
    out, i = [], 0
    while i < len(sym):
        if i < len(sym) - 1 and sym[i] == pair[0] and sym[i + 1] == pair[1]:
            out.append(sym[i] + sym[i + 1]); i += 2
        else:
            out.append(sym[i]); i += 1
    return tuple(out)


def bpe_encode(word, merges):
    sym = tuple(word) + (EOW,)
    for p in merges:
        sym = merge_word(sym, p)
    return sym


print("[1] 手算 BPE：Sennrich 等（2016）的玩具语料 low×5, lower×2, newest×6, widest×3（_ 为词尾标记）")
toy = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
merges_toy, words_toy = bpe_train(toy, 10, verbose=10)
print("    10 次合并后的切分：", {"".join(k): " ".join(k) for k in words_toy})
print("    未见过的词：lowest →", " ".join(bpe_encode("lowest", merges_toy)), "；  newer →", " ".join(bpe_encode("newer", merges_toy)))

# ---------------------------------------------------------------
print("\n[2] 在文法语料上训练 BPE（2 000 句，约 40% 为中文；按空格预切分，中文整句是一个「词」）")
train_s = corpus(13, 2000)
test_s = corpus(14, 400)
fr = word_freqs(train_s)
base = sorted({c for w in fr for c in w} | {EOW})
print(f"    训练句子示例：{train_s[0]!r}；{train_s[3]!r}")
print(f"    不同的「词」{len(fr)} 个，词出现总次数 {sum(fr.values())}，基础字符表 {len(base)} 个（含 _）")
merges_all, _ = bpe_train(fr, 400)
print(f"    前 12 次合并：{[a + b for a, b in merges_all[:12]]}")
test_fr = word_freqs(test_s)
n_chars = sum(f * (len(w) + 1) for w, f in test_fr.items())
for m in [0, 25, 50, 100, 200, 400]:
    mg = merges_all[:m]
    ntok = sum(f * len(bpe_encode(w, mg)) for w, f in test_fr.items())
    en = [(w, f) for w, f in test_fr.items() if w.isascii()]
    zh = [(w, f) for w, f in test_fr.items() if not w.isascii()]
    tpe = sum(f * len(bpe_encode(w, mg)) for w, f in en) / sum(f for _, f in en)
    tpz = sum(f * len(bpe_encode(w, mg)) for w, f in zh) / sum(f for _, f in zh)
    print(f"    merges={m:>3}  vocab={len(base) + m:>3}  test tokens={ntok:>5}  chars/token={n_chars / ntok:.2f}  "
          f"EN tokens/word={tpe:.2f}  ZH tokens/sent={tpz:.2f}")
for w in ["rebalancing", "hedgers", "交易员在暴跌之前买入了比特币"]:
    print(f"    {w} → {' | '.join(bpe_encode(w, merges_all[:200]))}")
print(f"    UTF-8：一个汉字 {len('币'.encode())} 字节，一个英文字母 {len('a'.encode())} 字节")

# ---------------------------------------------------------------
print("\n[3] 交叉熵 = 熵 + KL；困惑度的手算")
p = np.array([0.5, 0.25, 0.15, 0.10]); q = np.array([0.4, 0.3, 0.2, 0.1])
H = -(p * np.log(p)).sum(); KL = (p * np.log(p / q)).sum(); CE = -(p * np.log(q)).sum()
print(f"    p = {p}，q = {q}")
print(f"    H(p) = {H:.4f}，KL(p‖q) = {KL:.4f}，H(p,q) = {CE:.4f}，H + KL = {H + KL:.4f}（nats）")
rng = np.random.default_rng(13)
for n in [100, 10_000, 1_000_000]:
    x = rng.choice(4, size=n, p=p)
    print(f"    n = {n:>7}：样本平均 −log q = {-np.log(q[x]).mean():.4f}（→ {CE:.4f}）")
probs = np.array([0.20, 0.50, 0.10, 0.40])
nll = -np.log(probs)
print(f"    4-token 句子「比特币 | 价格 | 再次 | 上涨」，模型给出的条件概率 {probs}")
print(f"    每个 token 的 −log p：{nll}，平均 {nll.mean():.4f} nats = {nll.mean() / np.log(2):.4f} bits")
print(f"    PPL = exp(平均 NLL) = {np.exp(nll.mean()):.4f} = (∏p)^(-1/4) = {np.prod(probs) ** -0.25:.4f}")

# ---------------------------------------------------------------
print("\n[4] 字符级 n-gram 语言模型（加 k 平滑），训练 2 000 句 / 测试 400 句")
BOS = "\n"
chars = sorted({c for s in train_s + test_s for c in s} | {BOS})
V = len(chars)


def ngram_ppl(order, k, train, test):
    cnt, ctx = Counter(), Counter()
    for s in train:
        t = BOS * (order - 1) + s + BOS
        for i in range(order - 1, len(t)):
            h = t[i - order + 1:i]
            cnt[(h, t[i])] += 1; ctx[h] += 1

    def ce(data):
        tot, n = 0.0, 0
        for s in data:
            t = BOS * (order - 1) + s + BOS
            for i in range(order - 1, len(t)):
                h = t[i - order + 1:i]
                tot -= math.log((cnt[(h, t[i])] + k) / (ctx[h] + k * V)); n += 1
        return tot / n
    return math.exp(ce(train)), math.exp(ce(test)), len(ctx)


print(f"    字符表 V = {V}（均匀模型的困惑度 = {V}）")
for k in [1.0, 0.01]:
    row = []
    for order in range(1, 8):
        tr, te, nc = ngram_ppl(order, k, train_s, test_s)
        row.append(f"n={order}: {tr:.2f}/{te:.2f}")
    print(f"    k = {k}（train/test PPL）：" + "  ".join(row))
small = train_s[:200]
row = []
for order in range(1, 8):
    tr, te, _ = ngram_ppl(order, 0.01, small, test_s)
    row.append(f"n={order}: {tr:.2f}/{te:.2f}")
print("    200 句，k = 0.01：" + "  ".join(row))

# softmax 二元模型：梯度下降最小化交叉熵，收敛到计数的 MLE
idx = {c: i for i, c in enumerate(chars)}
C2 = np.zeros((V, V))
for s in train_s:
    t = BOS + s + BOS
    for a, b in zip(t, t[1:]):
        C2[idx[a], idx[b]] += 1
Wl = np.zeros((V, V)); N2 = C2.sum()
row_n = C2.sum(1, keepdims=True)
for it in range(3000):
    Pm = np.exp(Wl - Wl.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
    Wl -= 40.0 * (row_n * Pm - C2) / N2                       # ∂CE/∂logits = (q − 经验频率) × 行权重
loss_gd = -(C2 * np.log(Pm + 1e-300)).sum() / N2
Pmle = np.where(row_n > 0, C2 / np.maximum(row_n, 1), 1 / V)
H_cond = -(C2[C2 > 0] * np.log(Pmle[C2 > 0])).sum() / N2
print(f"    softmax 二元模型（logits 矩阵 {V}×{V}，梯度下降 3000 步）训练交叉熵 {loss_gd:.4f}；计数 MLE 的条件经验熵 {H_cond:.4f}"
      f"（下界，差 {loss_gd - H_cond:.4f}）")

# ---------------------------------------------------------------
print("\n[5] 温度：p_T ∝ exp(z/T)。一个下一 token 的 logits 例子")
z = np.array([3.0, 2.2, 1.5, 1.0, 0.4, 0.0, -0.5, -1.0, -1.5, -2.0])
for T in [0.1, 0.5, 1.0, 1.5, 3.0]:
    pT = np.exp(z / T - (z / T).max()); pT /= pT.sum()
    Hn = -(pT * np.log(pT)).sum()
    cs = np.cumsum(np.sort(pT)[::-1]); k90 = int(np.searchsorted(cs, 0.9) + 1)
    print(f"    T = {T:<4}：max p = {pT.max():.3f}，H = {Hn:.3f} nats，e^H = {np.exp(Hn):.2f}，top-p=0.9 保留 {k90} 个")

# ---------------------------------------------------------------
print("\n[6] 数据缩放：Zipf 分布的上下文 + 有噪声的下一 token；加 k 计数模型的期望测试损失 L(D)")
K, Vz, eps, kz = 3000, 8, 0.2, 0.5
H_true = -(1 - eps) * np.log(1 - eps) - eps * np.log(eps / (Vz - 1))


def loss_given_n(n):
    qc = (n * (1 - eps) + kz) / (n + Vz * kz)
    qo = (n * eps / (Vz - 1) + kz) / (n + Vz * kz)
    return -(1 - eps) * np.log(qc) - eps * np.log(qo)


def expected_loss(D, s):
    pi = np.arange(1, K + 1) ** (-s); pi /= pi.sum()
    lam = D * pi; out = np.empty(K)
    for c in range(K):
        if lam[c] < 40:
            ns = np.arange(0, int(lam[c] + 12 * math.sqrt(lam[c]) + 15))
            w = stats.poisson.pmf(ns, lam[c]); out[c] = (w * loss_given_n(ns)).sum()
        else:
            out[c] = loss_given_n(lam[c])
    return (pi * out).sum()


Ds = np.logspace(2, 6.5, 14)
print(f"    K = {K} 个上下文（频率 ∝ 秩^(−s)），V = {Vz}，噪声 ε = {eps}：不可约损失 = 条件熵 H = {H_true:.4f} nats")
for s in [1.3, 2.0]:
    Ls = np.array([expected_loss(D, s) for D in Ds])
    f = lambda D, E, B, b: E + B * D ** (-b)
    (E_, B_, b_), _ = optimize.curve_fit(f, Ds, Ls, p0=[1, 10, 0.5], maxfev=20000)
    lr = LinearRegression().fit(np.log(Ds)[:, None], np.log(Ls))
    print(f"    s = {s}：L(D) 在 D = 1e2, 1e4, 1e6 处 = {Ls[0]:.4f}, {expected_loss(1e4, s):.4f}, {expected_loss(1e6, s):.4f}")
    print(f"           拟合 E + B·D^(−β)：E = {E_:.4f}（真值 {H_true:.4f}），β = {b_:.3f}（未见上下文的理论指数 1 − 1/s = {1 - 1 / s:.3f}）")
    print(f"           忽略 E 的对数直线：斜率 {lr.coef_[0]:.3f}，外推 L(1e9) = "
          f"{np.exp(lr.predict([[np.log(1e9)]]))[0]:.4f}（< H = {H_true:.4f}）")

# ---------------------------------------------------------------
print("\n[7] Chinchilla：L(N, D) = E + A/N^α + B/D^β，约束 C = 6ND（Hoffmann et al. 2022 的参数化拟合）")
E0, A0, B0, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
Lnd = lambda N, D: E0 + A0 / N ** al + B0 / D ** be
G = (al * A0 / (be * B0)) ** (1 / (al + be))
a_exp, b_exp = be / (al + be), al / (al + be)
print(f"    闭式解：N* = G·(C/6)^{a_exp:.3f}，D* = G⁻¹·(C/6)^{b_exp:.3f}，G = (αA/(βB))^(1/(α+β)) = {G:.4f}")
for C in [1e20, 1e22, 5.88e23, 1e25]:
    Nst = G * (C / 6) ** a_exp; Dst = (C / 6) ** b_exp / G
    res = optimize.minimize_scalar(lambda lN: Lnd(np.exp(lN), C / (6 * np.exp(lN))), bounds=(10, 35), method="bounded")
    print(f"    C = {C:.2e}：N* = {Nst:.3e}（数值最小化 {np.exp(res.x):.3e}），D* = {Dst:.3e}，D*/N* = {Dst / Nst:.1f}，L* = {Lnd(Nst, Dst):.4f}")
print(f"    Chinchilla（N = 70e9, D = 1.4e12）：C = 6ND = {6 * 70e9 * 1.4e12:.3e}，D/N = {1.4e12 / 70e9:.0f}，L = {Lnd(70e9, 1.4e12):.4f}")
print(f"    Gopher    （N = 280e9, D = 300e9）：C = 6ND = {6 * 280e9 * 300e9:.3e}，D/N = {300e9 / 280e9:.2f}，L = {Lnd(280e9, 300e9):.4f}")
C = 5.88e23; Nst = G * (C / 6) ** a_exp
for f_ in [0.5, 2.0]:
    Nn = Nst * f_; print(f"    N = {f_}·N*：损失增加 {Lnd(Nn, C / (6 * Nn)) - Lnd(Nst, C / (6 * Nst)):.4f}")

# ---------------------------------------------------------------
print("\n[8] SFT 的损失掩码：只在回答 token 上计算交叉熵")
exA = dict(prompt=[4.1, 3.6, 2.9, 3.3, 2.2, 0.3], resp=[1.2, 0.8, 0.4, 0.9, 1.1, 0.2, 0.1])
exB = dict(prompt=[3.8, 2.5, 0.3], resp=[0.9, 1.5, 0.7, 0.3, 0.5, 0.6, 0.8, 1.0, 0.4, 0.6, 0.5, 0.1])
for nm, ex in [("A", exA), ("B", exB)]:
    print(f"    样本 {nm}：提示 {len(ex['prompt'])} 个 token（NLL 和 {sum(ex['prompt']):.1f}），回答 {len(ex['resp'])} 个 token（NLL 和 {sum(ex['resp']):.1f}）")
allp = exA["prompt"] + exB["prompt"]; allr = exA["resp"] + exB["resp"]
print(f"    不掩码（所有 token 平均）：{(sum(allp) + sum(allr)) / (len(allp) + len(allr)):.4f}；提示 token 占梯度权重 {len(allp) / (len(allp) + len(allr)):.3f}，"
      f"占损失 {sum(allp) / (sum(allp) + sum(allr)):.3f}")
print(f"    掩码、按 token 平均：{sum(allr) / len(allr):.4f}；"
      f"掩码、先按样本平均再平均：{(np.mean(exA['resp']) + np.mean(exB['resp'])) / 2:.4f}"
      f"（样本 A 每个回答 token 的权重 {1 / (2 * len(exA['resp'])):.4f}，B 为 {1 / (2 * len(exB['resp'])):.4f}）")

# ---------------------------------------------------------------
print("\n[9] LoRA：W = W₀ + (α/r)·B·A，B ∈ R^{d×r} 初始化为 0，A ∈ R^{r×k} 随机")
for d, k in [(4096, 4096), (4096, 11008)]:
    for r in [8, 64]:
        print(f"    d×k = {d}×{k}，r = {r}：全量 {d * k:,}，LoRA {r * (d + k):,}（{r * (d + k) / (d * k):.4%}）")
rng = np.random.default_rng(1313)
dd = 40
U, _ = np.linalg.qr(rng.standard_normal((dd, dd))); Vq, _ = np.linalg.qr(rng.standard_normal((dd, dd)))
sv = 3.0 * 0.6 ** np.arange(dd)                      # 奇异值几何衰减
dW = U @ np.diag(sv) @ Vq.T + 0.02 * rng.standard_normal((dd, dd))
Us, ss, Vts = np.linalg.svd(dW)
print(f"    40×40 的 ΔW（奇异值 3·0.6^i + 噪声）：前 6 个奇异值 {ss[:6]}")
for r in [1, 2, 4, 8, 16]:
    approx = Us[:, :r] @ np.diag(ss[:r]) @ Vts[:r]
    err = np.linalg.norm(dW - approx) ** 2 / np.linalg.norm(dW) ** 2
    print(f"    r = {r:>2}：‖ΔW − ΔW_r‖²/‖ΔW‖² = {err:.5f}，Σ_(i>r) σᵢ²/Σσᵢ² = {(ss[r:] ** 2).sum() / (ss ** 2).sum():.5f}，参数 {r * 2 * dd}/{dd * dd}")

# 降秩回归 = 无正则 LoRA 目标的全局最优；样本少时全量微调过拟合
din, dout, rstar = 30, 30, 3


def rrr(X, R, r):
    Bols = np.linalg.lstsq(X, R, rcond=None)[0]                # din×dout
    Fv = X @ Bols
    _, _, Vt = np.linalg.svd(Fv, full_matrices=False)
    return Bols @ Vt[:r].T @ Vt[:r]


def lora_task(n, seed):
    g = np.random.default_rng(seed)
    dW = g.standard_normal((din, rstar)) @ g.standard_normal((rstar, dout)) / math.sqrt(rstar)
    dW += 0.05 * g.standard_normal((din, dout))
    X = g.standard_normal((n, din)); Xt = g.standard_normal((2000, din))
    return X, X @ dW + 1.0 * g.standard_normal((n, dout)), Xt, Xt @ dW, dW


print(f"    降秩回归：d_in = d_out = {din}，真实 ΔW = 秩 {rstar} + 小的满秩扰动，噪声 σ = 1；测试 MSE（每个输出维度，不含噪声）")
for n in [40, 100, 1000]:
    errs = {r: [] for r in [1, 2, 3, 5, 10, 30]}
    for rep in range(20):
        X, R, Xt, Ft, _ = lora_task(n, 100 * n + rep)
        for r in errs:
            errs[r].append(np.mean((Xt @ rrr(X, R, r) - Ft) ** 2))
    print(f"      n = {n:>4}：" + "  ".join(f"r={r}: {np.mean(v):.3f}" for r, v in errs.items()))

# 梯度下降训练 LoRA（B = 0 初始化）能否到达降秩回归的最优值？
X, R, Xt, Ft, _ = lora_task(200, 7)
r = 3; g = np.random.default_rng(0)
A = g.standard_normal((din, r)) * 0.1; Bm = np.zeros((r, dout)); n = len(X)
mA, vA, mB, vB = 0 * A, 0 * A, 0 * Bm, 0 * Bm
for t in range(1, 4001):
    E_ = X @ A @ Bm - R
    gA = X.T @ E_ @ Bm.T * 2 / n; gB = A.T @ X.T @ E_ * 2 / n
    for P_, G_, m_, v_ in [(A, gA, mA, vA), (Bm, gB, mB, vB)]:
        m_ *= 0.9; m_ += 0.1 * G_; v_ *= 0.999; v_ += 0.001 * G_ ** 2
        P_ -= 0.01 * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    if t == 1:
        print(f"    Adam 训练 LoRA（r = 3，n = 200，B 初始为 0）")
tr_gd = np.mean((X @ A @ Bm - R) ** 2); tr_rrr = np.mean((X @ rrr(X, R, r) - R) ** 2)
print(f"    4000 步后训练 MSE {tr_gd:.4f}，降秩回归 {tr_rrr:.4f}；测试 MSE {np.mean((Xt @ A @ Bm - Ft) ** 2):.4f} vs {np.mean((Xt @ rrr(X, R, r) - Ft) ** 2):.4f}")
