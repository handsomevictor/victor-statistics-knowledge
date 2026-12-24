"""C15 表示学习与检索：InfoNCE（手算、梯度、互信息下界、温度）、对比学习训练线性编码器、
alignment / uniformity、距离集中、近似最近邻（IVF、LSH、PQ）、检索指标与一个玩具 RAG。

只用 numpy / scipy / sklearn。
"""
import re
import time
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

rng = np.random.default_rng(15)
np.set_printoptions(precision=4, suppress=True)
T0 = time.time()


def info_nce(Za, Zb, tau):
    """InfoNCE（单向）：第 i 行的正样本是 Zb[i]，其余 Zb[j] 为负样本。返回平均损失与概率矩阵。"""
    S = Za @ Zb.T / tau
    lse = logsumexp(S, axis=1)
    P = np.exp(S - lse[:, None])
    return np.mean(lse - np.diag(S)), P


# ---------------------------------------------------------------
print("[1] 手算：一个 batch 的 3 对样本，τ = 0.5")
U = np.array([[1, 0], [0.6, 0.8], [-0.8, 0.6]])         # 锚点 u_i（已是单位向量）
V = np.array([[0.8, 0.6], [0, 1], [-0.6, 0.8]])         # 正样本 v_i（已是单位向量）
S = U @ V.T
print("    相似度矩阵 s_ij = u_i·v_j：\n" + "\n".join("      " + "  ".join(f"{v:+.2f}" for v in row) for row in S))
L, P = info_nce(U, V, 0.5)
for i in range(3):
    li = -np.log(P[i, i])
    print(f"    第 {i + 1} 行 logits = {S[i] / 0.5}，softmax = {P[i]}，ℓ_{i + 1} = {li:.4f}")
print(f"    平均损失 L = {L:.4f}；log N = log 3 = {np.log(3):.4f}；互信息下界 log N − L = {np.log(3) - L:.4f} nats")
print("    梯度 ∂ℓ_i/∂s_ij = (p_ij − 1[i=j])/τ，第 2 行：", (P[1] - np.eye(3)[1]) / 0.5)
for tau in [0.05, 0.5, 5, 50]:
    print(f"    τ = {tau:>5}：L = {info_nce(U, V, tau)[0]:.4f}", end="")
    print(f"；τ→0 近似 mean(max(0, max_负 s − s_正))/τ = {np.mean([max(0, max(np.delete(S[i], i)) - S[i, i]) for i in range(3)]) / tau:.4f}" if tau < 0.1 else
          f"；τ→∞ 近似 log N − mean(s_正 − s̄)/τ = {np.log(3) - np.mean(np.diag(S) - S.mean(1)) / tau:.4f}" if tau > 1 else "")

print("\n    手算 2：余弦相似度与检索指标。查询 q 与 5 篇文档（相关文档为 d1、d5）")
q = np.array([3.0, 4.0, 0.0])
D = np.array([[4, 3, 0], [1, 2, 2], [8, 4, 4], [0, 0, 1], [2, 1, 2]], float)
cos = D @ q / (np.linalg.norm(D, axis=1) * np.linalg.norm(q)); dot = D @ q
order = np.argsort(-cos); order_dot = np.argsort(-dot); rel = {0, 4}
print(f"    余弦 = {cos.round(4)}；点积 = {dot}")
print(f"    按余弦的排序：{['d' + str(i + 1) for i in order]}；按点积的排序：{['d' + str(i + 1) for i in order_dot]}（d3 很长，点积把它排到第一）")


def metrics(ranked, rel, k):
    hits = [1 if d in rel else 0 for d in ranked]
    rec = sum(hits[:k]) / len(rel)
    rr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits[:k]))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(rel))))
    return rec, rr, dcg / idcg


for nm, od in [("余弦", order), ("点积", order_dot)]:
    for k in [1, 3, 5]:
        r_, m_, n_ = metrics(list(od), rel, k)
        print(f"    {nm}排序 k = {k}：recall@{k} = {r_:.3f}，RR = {m_:.3f}，nDCG@{k} = {n_:.4f}")

# ---------------------------------------------------------------
print("\n[2] InfoNCE 是互信息的下界：相关高斯对，最优评分函数 f = log p(y|x)/p(y)")


def gauss_bound(rho, d, N, reps, rng):
    Ls = []
    for _ in range(reps):
        x = rng.standard_normal((N, d)); y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal((N, d))
        # f(x_i, y_j) = Σ_k [−½log(1−ρ²) − (y_jk − ρx_ik)²/(2(1−ρ²)) + y_jk²/2]
        F = (-0.5 * d * np.log(1 - rho ** 2)
             - ((y[None, :, :] - rho * x[:, None, :]) ** 2).sum(-1) / (2 * (1 - rho ** 2))
             + 0.5 * (y ** 2).sum(-1)[None, :])
        Ls.append(np.mean(logsumexp(F, axis=1) - np.diag(F)))
    return np.mean(Ls), np.std(Ls) / np.sqrt(reps)


for rho, d in [(0.5, 2), (0.9, 4)]:
    I = -0.5 * d * np.log(1 - rho ** 2)
    row = []
    for N in [2, 8, 32, 128, 512]:
        L, se = gauss_bound(rho, d, N, max(16, 16384 // N), rng)
        row.append(f"N={N}: {np.log(N) - L:.3f}±{se:.3f}")
    print(f"    ρ = {rho}，d = {d}：真实 I = {I:.3f} nats；log N − L：" + "，".join(row))
print("    下界（期望意义下）≤ min(I, log N)；± 为蒙特卡洛标准误")

# ---------------------------------------------------------------
print("\n[3] 用 InfoNCE 训练线性编码器（numpy 手写梯度 + Adam）")
K, dc, dn, dx = 6, 3, 4, 12
Q, _ = np.linalg.qr(rng.standard_normal((dx, dc + dn)))
A, Bn = Q[:, :dc], Q[:, dc:]                              # 内容方向 A、无关（风格）方向 B
mu = rng.standard_normal((K, dc)); mu = 1.5 * mu / np.linalg.norm(mu, axis=1, keepdims=True)


def sample(n, rng):
    y = rng.integers(0, K, n)
    c = mu[y] + 0.35 * rng.standard_normal((n, dc))
    return y, c


def view(c, rng):
    """一次「数据增强」：重新抽取风格噪声（方差 4，比内容大），并轻微扰动内容。"""
    n = len(c)
    return (c + 0.15 * rng.standard_normal(c.shape)) @ A.T + 2.0 * rng.standard_normal((n, dn)) @ Bn.T + 0.1 * rng.standard_normal((n, dx))


def encode(W, X):
    H = X @ W.T
    return H / np.linalg.norm(H, axis=1, keepdims=True), H


def loss_grad(W, Xa, Xb, tau):
    Za, Ha = encode(W, Xa); Zb, Hb = encode(W, Xb)
    L, P = info_nce(Za, Zb, tau)
    G = (P - np.eye(len(Xa))) / (len(Xa) * tau)            # ∂L/∂s_ij（s 为余弦）
    gZa, gZb = G @ Zb, G.T @ Za
    proj = lambda g, Z, H: (g - (g * Z).sum(1, keepdims=True) * Z) / np.linalg.norm(H, axis=1, keepdims=True)
    gW = proj(gZa, Za, Ha).T @ Xa + proj(gZb, Zb, Hb).T @ Xb
    return L, gW


# 梯度检验
W0 = rng.standard_normal((3, dx)); _, c0 = sample(16, rng); Xa0, Xb0 = view(c0, rng), view(c0, rng)
L0, g0 = loss_grad(W0, Xa0, Xb0, 0.3); E = np.zeros_like(W0); E[1, 4] = 1e-6
fd = (loss_grad(W0 + E, Xa0, Xb0, 0.3)[0] - loss_grad(W0 - E, Xa0, Xb0, 0.3)[0]) / 2e-6
print(f"    梯度检验 ∂L/∂W[1,4]：解析 {g0[1, 4]:.6f}，有限差分 {fd:.6f}")


def train(tau, B, steps, rng, lr=0.05):
    W = 0.3 * rng.standard_normal((3, dx)); m = np.zeros_like(W); v = np.zeros_like(W)
    for t in range(1, steps + 1):
        _, c = sample(B, rng); L, g = loss_grad(W, view(c, rng), view(c, rng), tau)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2
        W -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W


ytr, ctr = sample(2000, rng); yte, cte = sample(1000, rng)                 # 所有方法共用同一份评估数据
Xtr_, Xte_, Xte2_ = view(ctr, rng), view(cte, rng), view(cte, rng)


def evaluate(f):
    Ztr, Zte, Zte2 = f(Xtr_), f(Xte_), f(Xte2_)
    idx = NearestNeighbors(n_neighbors=10).fit(Ztr).kneighbors(Zte, return_distance=False)
    acc = np.mean([np.bincount(ytr[i], minlength=K).argmax() == y for i, y in zip(idx, yte)])
    probe = LogisticRegression(max_iter=2000).fit(Ztr, ytr).score(Zte, yte)
    align = np.mean(((Zte - Zte2) ** 2).sum(1))                            # E‖f(x)−f(x⁺)‖²
    D2 = ((Zte[:500, None, :] - Zte[None, :500, :]) ** 2).sum(-1); iu = np.triu_indices(500, 1)
    unif = np.log(np.mean(np.exp(-2 * D2[iu])))                            # log E exp(−2‖f(x)−f(y)‖²)
    return np.array([acc, probe, align, unif])


nrm = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True)
_, cp = sample(3000, rng); pca = PCA(3).fit(view(cp, rng))
print("    方法（InfoNCE 行为 3 个种子的平均）  kNN 准确率  线性探针  alignment  uniformity")
for nm, f in [("原始 12 维（归一化）", nrm), ("PCA 3 维（归一化）", lambda X: nrm(pca.transform(X)))]:
    a, p, al, un = evaluate(f)
    print(f"    {nm:<28}  {a:.3f}      {p:.3f}     {al:.3f}      {un:.3f}")
for tau, B in [(t, 128) for t in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0]] + [(0.2, b) for b in [2, 4, 16, 64, 256]]:
    a, p, al, un = np.mean([evaluate(lambda X: encode(train(tau, B, 400, np.random.default_rng(sd)), X)[0]) for sd in range(3)], axis=0)
    print(f"    InfoNCE τ={tau:<4} B={B:<4}                 {a:.3f}      {p:.3f}     {al:.3f}      {un:.3f}")
print(f"    （球面 S² 上均匀分布的 uniformity 理论值 = log E e^(−2‖u−v‖²) = {np.log((1 - np.exp(-8)) / 8):.3f}）")

# ---------------------------------------------------------------
print("\n[4] 距离集中：2000 个标准正态点到随机查询点的距离；CV = 变异系数")
for d in [2, 10, 100, 1000]:
    X = rng.standard_normal((2000, d)); qv = rng.standard_normal(d)
    dist = np.linalg.norm(X - qv, axis=1)
    Xn = nrm(X); cs = Xn @ nrm(qv[None])[0]
    print(f"    d={d:>4}：(max−min)/min = {(dist.max() - dist.min()) / dist.min():7.3f}，CV = {dist.std() / dist.mean():.4f}"
          f"（√(3/(8d)) = {np.sqrt(3 / (8 * d)):.4f}），余弦 sd = {cs.std():.4f}（1/√d = {1 / np.sqrt(d):.4f}）")

# ---------------------------------------------------------------
print("\n[5] 近似最近邻：n = 20000 个 32 维单位向量（50 个簇），200 个查询，目标 top-10")
n, d, nq = 20000, 32, 200
cent = rng.standard_normal((50, d))
Xb = nrm(cent[rng.integers(0, 50, n)] + 0.35 * rng.standard_normal((n, d)))
Xq = nrm(cent[rng.integers(0, 50, nq)] + 0.35 * rng.standard_normal((nq, d)))
Xu = nrm(rng.standard_normal((n, d))); Xuq = nrm(rng.standard_normal((nq, d)))      # 无结构对照组
gt = np.argsort(-(Xq @ Xb.T), axis=1)[:, :10]
gt_sk = NearestNeighbors(n_neighbors=10).fit(Xb).kneighbors(Xq, return_distance=False)
print(f"    精确检索（内积排序）与 sklearn NearestNeighbors（欧氏距离）的 top-10 一致率：{np.mean([len(set(a) & set(b)) / 10 for a, b in zip(gt, gt_sk)]):.3f}"
      f"（单位向量上 ‖x−q‖² = 2 − 2x·q）")


def kmeans(X, k, iters, rng):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmin(((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]), axis=1)
        for j in range(k):
            if np.any(a == j): C[j] = X[a == j].mean(0)
    a = np.argmin(((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]), axis=1)
    return C, a


def ivf_eval(Xb, Xq, gt, nlist, nprobes, rng):
    C, a = kmeans(Xb, nlist, 15, rng)
    lists = [np.where(a == j)[0] for j in range(nlist)]
    out = []
    for npb in nprobes:
        rec, cost = 0, 0
        for i, qv in enumerate(Xq):
            cells = np.argsort(-(C @ qv))[:npb]
            cand = np.concatenate([lists[j] for j in cells])
            top = cand[np.argsort(-(Xb[cand] @ qv))[:10]]
            rec += len(set(top) & set(gt[i])) / 10; cost += nlist + len(cand)
        out.append((npb, rec / len(Xq), cost / len(Xq) / len(Xb)))
    return out, C


res, C = ivf_eval(Xb, Xq, gt, 100, [1, 2, 4, 8, 16, 32], rng)
km = KMeans(100, n_init=1, random_state=0).fit(Xb)
a_own = np.argmin((Xb ** 2).sum(1)[:, None] - 2 * Xb @ C.T + (C ** 2).sum(1)[None], axis=1)
print(f"    k-means 粗量化器（nlist=100）：手写 Lloyd 的组内平方和 {np.sum((Xb - C[a_own]) ** 2):.1f}，sklearn KMeans {km.inertia_:.1f}")
print("    IVF（有簇；括号内为 recall@10 / 距离计算占比）：" + "，".join(f"nprobe={p} ({r:.3f}/{c:.3f})" for p, r, c in res))
gtu = np.argsort(-(Xuq @ Xu.T), axis=1)[:, :10]
resu, _ = ivf_eval(Xu, Xuq, gtu, 100, [1, 8, 32], rng)
print("    IVF（无结构的均匀球面数据）：" + "，".join(f"nprobe={p} ({r:.3f}/{c:.3f})" for p, r, c in resu))

print("    随机超平面 LSH（每张表 b=10 位，命中任一张表的桶即为候选）：")
for L in [1, 4, 16, 32]:
    rec, cost = 0, 0
    Hs = [rng.standard_normal((10, d)) for _ in range(L)]
    pw = 1 << np.arange(10)
    codes_b = [((Xb @ H.T) > 0) @ pw for H in Hs]
    for i, qv in enumerate(Xq):
        m = np.zeros(n, bool)
        for H, cb in zip(Hs, codes_b): m |= cb == ((H @ qv) > 0) @ pw
        cand = np.where(m)[0]
        top = cand[np.argsort(-(Xb[cand] @ qv))[:10]] if len(cand) else cand
        rec += len(set(top) & set(gt[i])) / 10; cost += len(cand)
    print(f"      L={L:>2}：recall@10={rec / nq:.3f}，候选占比={cost / nq / n:.3f}")
# 单个超平面上碰撞概率 = 1 − θ/π
xa = nrm(rng.standard_normal((1, d)))[0]; e2 = rng.standard_normal(d); e2 = nrm((e2 - (e2 @ xa) * xa)[None])[0]
th = np.pi / 3; xb2 = np.cos(th) * xa + np.sin(th) * e2              # 与 xa 夹角 60° 的单位向量
Hh = rng.standard_normal((200000, d))
print(f"    单个随机超平面把夹角 60° 的两个向量分到同侧的概率：模拟 {np.mean(np.sign(Hh @ xa) == np.sign(Hh @ xb2)):.4f}，理论 1 − θ/π = {1 - 1 / 3:.4f}")

print("    乘积量化 PQ（M 个子空间 × 256 个码字，非对称距离 ADC）：")
for M in [4, 8, 16]:
    ds = d // M; cbs = []; codes = np.zeros((n, M), np.int64)
    for m_ in range(M):
        kmq = KMeans(256, n_init=1, max_iter=25, random_state=m_).fit(Xb[:, m_ * ds:(m_ + 1) * ds])
        cbs.append(kmq.cluster_centers_); codes[:, m_] = kmq.labels_
    rec, rec_rr, errs = 0, 0, []
    for i, qv in enumerate(Xq):
        T = np.stack([((cbs[m_] - qv[m_ * ds:(m_ + 1) * ds]) ** 2).sum(1) for m_ in range(M)])   # M × 256 查表
        dapx = T[np.arange(M), codes].sum(1)
        dtrue = ((Xb - qv) ** 2).sum(1)
        top = np.argsort(dapx)[:10]; rec += len(set(top) & set(gt[i])) / 10
        top100 = np.argsort(dapx)[:100]; rr = top100[np.argsort(dtrue[top100])[:10]]; rec_rr += len(set(rr) & set(gt[i])) / 10
        if i < 20: errs.append(np.corrcoef(dapx, dtrue)[0, 1])
    print(f"      M={M:>2}：{M} 字节/向量（原始 {4 * d}），ADC 与真实距离的相关 {np.mean(errs):.3f}，"
          f"recall@10 = {rec / nq:.3f}，前 100 精排后 = {rec_rr / nq:.3f}")

# ---------------------------------------------------------------
print("\n[6] 玩具 RAG：24 篇金融 / 加密短文，38 个问题；检索器 × 块大小 × top-k")
DOCS = [
    "比特币的区块奖励大约每 210000 个区块减半一次，按约 10 分钟一个区块计算约为四年。2024 年 4 月的第四次减半后，每个区块的奖励降为 3.125 枚比特币。比特币的总量上限为 2100 万枚。减半降低了新币的发行速度，但它对价格的影响在学术上仍有争议。",
    "以太坊在 2022 年 9 月完成了合并，共识机制从工作量证明切换为权益证明。合并后验证者需要质押 32 枚 ETH 才能独立运行一个验证节点。官方估计合并使以太坊的能耗下降了约 99.95%。",
    "2021 年 8 月的伦敦升级引入了 EIP-1559。每笔交易的手续费分为基础费用和小费两部分，其中基础费用被销毁而不是支付给出块者。基础费用根据上一个区块的拥堵程度自动调整，每个区块最多变化 12.5%。",
    "2022 年 5 月，算法稳定币 UST 失去了与美元的锚定，其姊妹代币 LUNA 在几天内几乎归零。UST 依靠与 LUNA 之间的套利铸造和销毁机制维持价格，没有足额的美元储备。这次崩盘被认为是死亡螺旋的典型案例。",
    "USDC 由 Circle 公司发行，属于法币抵押型稳定币，储备主要是现金和短期美国国债。2023 年 3 月硅谷银行倒闭时，Circle 披露约 33 亿美元储备存放在该行。消息传出后 USDC 的价格一度明显低于 1 美元。",
    "Uniswap V2 采用恒定乘积做市，池中两种代币数量的乘积在交易前后保持不变。每笔兑换收取 0.3% 的手续费，手续费留在池中归流动性提供者所有。当价格偏离初始比例时，流动性提供者相对于单纯持币会产生无常损失。",
    "永续合约没有到期日，交易所通过资金费率让合约价格贴近现货价格。当合约价格高于现货时资金费率为正，多头向空头支付费用。很多交易所每 8 小时结算一次资金费率。",
    "使用杠杆的仓位在保证金率跌到维持保证金率以下时会被强制平仓。10 倍杠杆的多头仓位在价格下跌约 10% 时保证金基本耗尽。连环清算会放大价格波动，形成瀑布行情。",
    "夏普比率等于投资组合的超额收益除以收益的标准差，用来衡量单位风险的回报。年化时，日度夏普比率通常乘以根号 252。夏普比率隐含地假设收益近似正态，对厚尾和偏度不敏感。",
    "风险价值 VaR 是在给定置信水平下一段时间内的最大预期损失，例如 99% 的一日 VaR。巴塞尔协议的市场风险资本曾长期基于 99% 置信水平、10 天持有期的 VaR。VaR 不满足次可加性，因此后来的监管框架转向预期短缺 ES。",
    "VIX 指数由芝加哥期权交易所编制，用标普 500 指数期权价格计算未来 30 天的隐含波动率。VIX 常被称为恐慌指数，在市场急跌时通常飙升。2020 年 3 月新冠冲击期间，VIX 收盘价曾超过 80。",
    "Black–Scholes 期权定价公式发表于 1973 年。公式假设标的价格服从几何布朗运动且波动率为常数。实际市场中不同行权价的隐含波动率并不相同，形成波动率微笑。",
    "债券的修正久期衡量价格对收益率变化的敏感度。修正久期为 7 的债券，在收益率上升 1 个百分点时价格约下跌 7%。久期越长，利率风险越大。",
    "美联储通过调整联邦基金利率的目标区间实施货币政策。2022 年 3 月起美联储开始加息，到 2023 年 7 月把目标区间提高到 5.25% 至 5.5%。加息提高了无风险收益率，通常会压低高估值资产和加密资产的价格。",
    "FTX 交易所在 2022 年 11 月申请破产保护。事件的导火索是外界发现其关联公司 Alameda 的资产负债表中大量持有 FTX 自己发行的 FTT 代币。用户挤兑后交易所无法兑付提款。",
    "交易所通常把大部分用户资产存放在离线的冷钱包中，只在热钱包里保留满足日常提款的少量资金。冷钱包的私钥不接触互联网，降低了被黑客窃取的风险。多重签名要求若干把私钥共同签名才能转出资金。",
    "智能合约无法直接读取链外数据，需要预言机把价格等信息写到链上。Chainlink 等去中心化预言机汇总多个数据源的报价，以降低被操纵的风险。预言机价格被操纵曾导致借贷协议出现恶意清算。",
    "闪电贷允许用户在同一笔交易内无抵押借入资金，只要在交易结束前归还，否则整笔交易回滚。闪电贷常被用于套利和清算，也被用来放大预言机操纵攻击。",
    "最大可提取价值 MEV 指出块者通过对交易排序、插入或剔除所能获得的额外收益。三明治攻击在受害者的大额兑换前后各插入一笔交易，从滑点中获利。",
    "滑点是预期成交价与实际成交价之间的差。订单簿越薄、订单越大，滑点越大。做市商同时挂出买单和卖单，赚取买卖价差并承担存货风险。",
    "2024 年 1 月，美国证券交易委员会批准了首批现货比特币 ETF。ETF 通过授权参与者的申购和赎回机制，使份额价格贴近基金净值。与期货 ETF 不同，现货 ETF 直接持有比特币。",
    "加密资产与美股的相关性在 2020 年之后明显上升。危机期间资产之间的相关性往往同时升高，使分散化在最需要的时候失效。滚动窗口估计的相关系数本身噪声很大，窗口越短越不稳定。",
    "凯利公式给出使长期对数财富增长率最大的下注比例。对胜率为 p、赔率为 b 的赌局，最优比例为 p 减去 (1−p)/b。实践中常用半凯利以降低回撤。",
    "市值加权指数按成分股的市值分配权重，标普 500 是典型例子。等权指数给每个成分相同的权重，需要定期再平衡。市值加权指数天然地追涨，权重会集中到大市值公司。",
]
QA = [  # (问题, 金标准文档, 答案字符串)
    ("第四次减半之后矿工每出一个块能拿到多少 BTC？", 0, "3.125"), ("比特币最多会有多少枚？", 0, "2100 万"),
    ("以太坊什么时候从 PoW 换成了 PoS？", 1, "2022 年 9 月"), ("独立当一个以太坊验证者要锁定多少币？", 1, "32 枚"),
    ("以太坊交易费里哪一部分会被烧掉？", 2, "基础费用被销毁"), ("相邻两个区块之间 base fee 最多能变动多少？", 2, "12.5%"),
    ("UST 是在哪个月脱钩的？", 3, "2022 年 5 月"), ("UST 靠什么维持与美元挂钩？", 3, "套利铸造和销毁"),
    ("USDC 背后的发行方是谁？", 4, "Circle 公司发行"), ("硅谷银行出事时 USDC 有多少储备被困？", 4, "33 亿美元"),
    ("Uniswap 第二版每笔兑换扣多少手续费？", 5, "0.3%"), ("给 AMM 提供流动性、价格变化后相对拿着不动的亏损叫什么？", 5, "无常损失"),
    ("永续合约价格高于现货的时候谁付钱给谁？", 6, "多头向空头支付"), ("资金费率一般多久结算一次？", 6, "每 8 小时"),
    ("开十倍多单，币价大概跌多少就爆仓？", 7, "约 10%"), ("日频的夏普要年化应该乘以什么？", 8, "根号 252"),
    ("巴塞尔框架下计算 VaR 用的持有期是几天？", 9, "10 天"), ("监管后来用什么风险指标替代了 VaR？", 9, "预期短缺"),
    ("恐慌指数衡量的是未来多少天的波动？", 10, "30 天"), ("疫情暴跌时 VIX 收盘最高到了多少？", 10, "超过 80"),
    ("BS 期权模型是哪一年提出的？", 11, "1973"), ("不同行权价隐含波动率不一样形成的形状叫什么？", 11, "波动率微笑"),
    ("修正久期 7 年的债券，利率涨一个点价格大概跌多少？", 12, "约下跌 7%"),
    ("这一轮紧缩周期里联邦基金利率最高加到多少？", 13, "5.25% 至 5.5%"), ("美联储这一轮加息从什么时候开始？", 13, "2022 年 3 月"),
    ("FTX 哪个月申请破产？", 14, "2022 年 11 月"), ("和 FTX 关系密切、持有大量 FTT 的公司叫什么？", 14, "Alameda"),
    ("需要好几把钥匙一起签名才能转账的机制叫什么？", 15, "多重签名"),
    ("链上合约怎样拿到外部的价格？", 16, "预言机把价格"), ("不用抵押就能借钱、但必须同一笔交易里还上的是什么？", 17, "闪电贷允许"),
    ("在别人大单前后各夹一笔交易赚滑点的做法叫什么？", 18, "三明治攻击"), ("做市商主要靠什么赚钱？", 19, "买卖价差"),
    ("美国现货比特币 ETF 何时获批？", 20, "2024 年 1 月"), ("为什么分散投资会在危机时失灵？", 21, "相关性往往同时升高"),
    ("想让对数财富长期增长最快，下注比例用什么公式？", 22, "凯利公式"), ("实际中为减少回撤常用凯利的几分之几？", 22, "半凯利"),
    ("标普 500 是怎么给成分股分配权重的？", 23, "按成分股的市值分配权重"), ("币价被预言机操纵后借贷协议会出现什么？", 16, "恶意清算"),
]
for qq, di, ans in QA:
    assert ans in DOCS[di] and sum(ans in d_ for d_ in DOCS) == 1, ans


def clean(s): return "".join(re.findall(r"[一-鿿A-Za-z0-9.%]", s.lower()))
def analyzer(s): c = clean(s); return list(c) + [c[i:i + 2] for i in range(len(c) - 1)]
def sents(doc): return [x + "。" for x in doc.split("。") if x]


def chunks_of(size):
    out = []
    for di, doc in enumerate(DOCS):
        ss = sents(doc)
        for j in range(0, len(ss), size): out.append((di, "".join(ss[j:j + size])))
    return out


def generate(question, retrieved):
    """「生成器」：在检索到的块中，选与问题共享字二元组最多的一句（并列取排名靠前者）。"""
    qb = set(b for b in analyzer(question) if len(b) == 2); best, bs = "", -1
    for ch in retrieved:
        for s_ in sents(ch):
            sc = len(qb & set(b for b in analyzer(s_) if len(b) == 2))
            if sc > bs: best, bs = s_, sc
    return best


def run_rag(size, kind, ks, r=16):
    CH = chunks_of(size); texts = [t for _, t in CH]
    vec = TfidfVectorizer(analyzer=analyzer); X = vec.fit_transform(texts); Qm = vec.transform([q_ for q_, _, _ in QA])
    St = (Qm @ X.T).toarray()
    if kind != "tfidf":
        Uu, Ss, Vt = np.linalg.svd(X.toarray(), full_matrices=False)
        Dr = nrm(Uu[:, :r] * Ss[:r]); Qr = Qm.toarray() @ Vt[:r].T; Qr = Qr / np.maximum(np.linalg.norm(Qr, axis=1, keepdims=True), 1e-12)
        Sd = Qr @ Dr.T
        St = Sd if kind == "lsa" else 0.5 * St + 0.5 * Sd
    out = {}
    for k in ks:
        rec = acc = 0
        for qi, (qq, di, ans) in enumerate(QA):
            top = np.argsort(-St[qi], kind="stable")[:k]
            hit = any(CH[j][0] == di and ans in CH[j][1] for j in top)
            a_ = ans in generate(qq, [CH[j][1] for j in top])
            assert not (a_ and not hit)
            rec += hit; acc += a_
        out[k] = (rec / len(QA), acc / len(QA))
    return out, len(CH)


print(f"    块大小 = 1 句时共 {len(chunks_of(1))} 块；2 句 {len(chunks_of(2))} 块；整篇 {len(chunks_of(99))} 块")
CH1 = [t for _, t in chunks_of(99)]; Xs = TfidfVectorizer(analyzer=analyzer).fit_transform(CH1)
tsvd = TruncatedSVD(16, algorithm="arpack").fit(Xs); Uu, Ss, Vt = np.linalg.svd(Xs.toarray(), full_matrices=False)
print(f"    LSA 校验：手写 SVD 的前 16 个奇异值与 sklearn TruncatedSVD 的最大差 {np.max(np.abs(np.sort(tsvd.singular_values_)[::-1] - Ss[:16])):.2e}")
ks = [1, 2, 3, 5, 8]
print("    检索器  块大小   " + "  ".join(f"k={k}: 召回/答对" for k in ks))
for kind in ["tfidf", "lsa", "hybrid"]:
    for size, nm in [(1, "1 句"), (2, "2 句"), (99, "整篇")]:
        o, _ = run_rag(size, kind, ks)
        print(f"    {kind:<7} {nm:<5}  " + "   ".join(f"{o[k][0]:.3f}/{o[k][1]:.3f}" for k in ks))
for r in [4, 8, 16, 23]:
    o, _ = run_rag(99, "lsa", [1, 3], r=r)
    print(f"    LSA 维数 r={r:>2}（整篇）：recall@1 = {o[1][0]:.3f}，recall@3 = {o[3][0]:.3f}")
print("    每一行都满足 答对率 ≤ 召回率")
print(f"\n总耗时 {time.time() - T0:.1f} 秒")
