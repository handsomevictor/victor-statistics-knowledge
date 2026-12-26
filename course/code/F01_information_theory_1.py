"""F01 信息论 I：熵、交叉熵、KL、互信息、编码与压缩、最大熵、熵与互信息的估计。

只用 numpy / scipy / scikit-learn（以及标准库 heapq、zlib）。单位：除特别说明外，熵以比特（bit，log2）计；
KSG 估计量与 sklearn 的互信息以奈特（nat，ln）给出，再换算成比特（1 nat = 1/ln2 ≈ 1.4427 bit）。
"""
import heapq
import zlib
import numpy as np
from scipy import stats, optimize, special, integrate
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.feature_selection import mutual_info_regression

rng = np.random.default_rng(1)
np.set_printoptions(precision=4, suppress=True)
LN2 = np.log(2)

def H(p):
    """离散分布的熵（比特），0·log0 = 0。"""
    p = np.asarray(p, float); p = p[p > 0]
    return -np.sum(p * np.log2(p))

def h2(p):
    return H([p, 1 - p])

def huffman(p):
    """返回每个符号的码长与码字（反复合并概率最小的两个节点）。"""
    heap = [(pi, i, (i,)) for i, pi in enumerate(p)]
    heapq.heapify(heap); code = {i: "" for i in range(len(p))}; cnt = len(p)
    while len(heap) > 1:
        p1, _, s1 = heapq.heappop(heap); p2, _, s2 = heapq.heappop(heap)
        for i in s1: code[i] = "0" + code[i]
        for i in s2: code[i] = "1" + code[i]
        heapq.heappush(heap, (p1 + p2, cnt, s1 + s2)); cnt += 1
    return [code[i] for i in range(len(p))]

# ---------------------------------------------------------------
print("[1] 熵与 Huffman 编码：交易所消息流中的 5 类事件")
names = ["撤单", "限价挂单", "改单", "市价买", "市价卖"]
p5 = np.array([0.40, 0.25, 0.15, 0.12, 0.08])
codes = huffman(p5)
L = np.array([len(c) for c in codes])
for nm, pi, c in zip(names, p5, codes):
    print(f"    {nm:<5} p={pi:.2f}  自信息 -log2 p = {-np.log2(pi):.3f} bit  Huffman 码字 {c:<4}（长 {len(c)}）")
print(f"    熵 H = {H(p5):.4f} bit；Huffman 平均码长 = {np.sum(p5 * L):.4f}；定长编码 = {int(np.ceil(np.log2(5)))} bit")
print(f"    Kraft 和 Σ2^(-l) = {np.sum(2.0 ** -L):.4f}；Shannon 码长 ⌈-log2 p⌉ = {np.ceil(-np.log2(p5)).astype(int)}，平均 {np.sum(p5 * np.ceil(-np.log2(p5))):.4f}")
p4 = np.array([0.5, 0.25, 0.125, 0.125])
print(f"    二进分布 (1/2,1/4,1/8,1/8)：H = {H(p4):.4f}，Huffman 码长 {[len(c) for c in huffman(p4)]}，恰好达到熵")
# 用错误的分布 q 设计编码，数据来自 p：理想码长 −log2 q 的平均 = 交叉熵 = H(p) + KL(p‖q)
q5 = np.array([0.10, 0.15, 0.15, 0.30, 0.30])                  # 一个「过时」的模型：以为市价单占多数
kl = np.sum(p5 * np.log2(p5 / q5)); ce5 = -np.sum(p5 * np.log2(q5))
Lq = np.array([len(c) for c in huffman(q5)])
print(f"    按过时模型 q = {q5} 设计：理想码长平均 = 交叉熵 {ce5:.4f} = H(p) {H(p5):.4f} + KL(p‖q) {kl:.4f}")
print(f"    按 q 做的 Huffman 码长 {Lq}，在真实数据上平均 {np.sum(p5 * Lq):.4f} bit（比按 p 设计多 {np.sum(p5 * Lq) - np.sum(p5 * L):.4f}）")

# ---------------------------------------------------------------
print("\n[2] 订单方向序列的熵率：一阶马尔可夫链，保持同向的概率 a = 0.8")
a, n = 0.8, 200_000
flip = rng.random(n) > a
x = (np.cumsum(flip) % 2).astype(np.int8)                    # 0 = 卖，1 = 买；每步以 1-a 的概率翻转
print(f"    买单比例 {x.mean():.4f}；边际熵 H(X_t) = {H([x.mean(), 1 - x.mean()]):.4f} bit；理论熵率 h(a) = {h2(a):.4f} bit/笔")
def block_entropy(x, k):
    w = np.zeros(len(x) - k + 1, dtype=np.int64)
    for j in range(k): w = 2 * w + x[j:len(x) - k + 1 + j]
    c = np.bincount(w, minlength=2 ** k); return H(c / c.sum())
Hk = [0.0] + [block_entropy(x, k) for k in range(1, 9)]
print("    k   H(X_1..X_k)   H_k/k    H_k − H_{k−1}（条件熵）")
for k in range(1, 9):
    print(f"    {k}   {Hk[k]:.4f}       {Hk[k] / k:.4f}   {Hk[k] - Hk[k - 1]:.4f}")
xs = x[:5000]
for k in [8, 12]:
    hk, hk1 = block_entropy(xs, k), block_entropy(xs, k - 1)
    print(f"    只有 n = 5000 笔时 k = {k}：条件熵估计 {hk - hk1:.4f}（低估：{2 ** k} 种块，样本太少）")
# 压缩 = 预测：自适应马尔可夫模型（KT 估计）的码长，对比 zlib
cnt = np.ones((2, 2)) * 0.5; bits = 1.0
for t in range(1, n):
    pr = cnt[x[t - 1], x[t]] / cnt[x[t - 1]].sum(); bits -= np.log2(pr); cnt[x[t - 1], x[t]] += 1
packed = np.packbits(x).tobytes()
print(f"    自适应马尔可夫模型 + 算术编码的码长：{bits / n:.4f} bit/笔（熵率 {h2(a):.4f}）")
print(f"    zlib（level 9）压缩：{8 * len(zlib.compress(packed, 9)) / n:.4f} bit/笔；不建模（按 1 bit 存）：1.0000")

# ---------------------------------------------------------------
print("\n[3] 交叉熵 = 对数损失：日收益符号的可预测性有多少比特")
p_up, q0 = 0.53, 0.5
print(f"    若 P(涨) = {p_up}：H(p) = {h2(p_up):.5f} bit，相对抛硬币每天省 {1 - h2(p_up):.5f} bit = KL(p‖1/2)")
print(f"    算例：KL(Bern(0.55)‖Bern(0.5)) = {0.55 * np.log2(1.1) + 0.45 * np.log2(0.9):.5f} bit")
n_tr = n_te = 3000
z = rng.standard_normal(n_tr + n_te)                          # 一个标准化的信号（如资金费率或订单失衡）
pt = special.expit(0.2 * z)                                   # 真实上涨概率
y = (rng.random(n_tr + n_te) < pt).astype(int)
clf = LogisticRegression().fit(z[:n_tr, None], y[:n_tr])
qh = clf.predict_proba(z[n_tr:, None])[:, 1]; yt, ptt = y[n_tr:], pt[n_tr:]
ce = -np.mean(yt * np.log2(qh) + (1 - yt) * np.log2(1 - qh))
print(f"    逻辑回归 β̂ = {clf.coef_[0, 0]:.3f}（真值 0.2）；测试集交叉熵 手算 {ce:.5f} bit = sklearn log_loss {log_loss(yt, qh) / LN2:.5f} bit")
base = np.full(n_te, y[:n_tr].mean())
d_bits = (-(yt * np.log2(base) + (1 - yt) * np.log2(1 - base))) - (-(yt * np.log2(qh) + (1 - yt) * np.log2(1 - qh)))
print(f"    相对「常数基准率」每天节省 {d_bits.mean():.5f} bit（标准误 {d_bits.std(ddof=1) / np.sqrt(n_te):.5f}）；用真实概率能省 "
      f"{np.mean(-(yt * np.log2(base) + (1 - yt) * np.log2(1 - base)) + (yt * np.log2(ptt) + (1 - yt) * np.log2(1 - ptt))):.5f}")
pz_ = special.expit(0.2 * rng.standard_normal(400_000))
info = h2(pz_.mean()) - np.mean(-(pz_ * np.log2(pz_) + (1 - pz_) * np.log2(1 - pz_)))
print(f"    理论上信号含有的信息 I(Z;Y) = H(Y) − E[h(p(Z))] ≈ {info:.5f} bit/天")
print(f"    按「节省 / 标准差」估计：要在 2σ 上确认这点优势约需 {int(4 * d_bits.var(ddof=1) / d_bits.mean() ** 2)} 天")

# ---------------------------------------------------------------
print("\n[4] KL 散度：非负、非对称，以及前向 / 反向 KL 拟合双峰分布")
def kl_norm(m1, s1, m2, s2):                                  # KL(N(m1,s1²) ‖ N(m2,s2²))，奈特
    return np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5
xs_ = rng.normal(1, 2, 400_000)
mc = np.mean(stats.norm.logpdf(xs_, 1, 2) - stats.norm.logpdf(xs_, 0, 1))
print(f"    KL(N(1,2²)‖N(0,1)) 闭式 {kl_norm(1, 2, 0, 1):.4f} nat，蒙特卡洛 {mc:.4f}；反方向 KL(N(0,1)‖N(1,2²)) = {kl_norm(0, 1, 1, 2):.4f}")
lt = lambda u: stats.t.logpdf(u, 3); ln_ = lambda u: stats.norm.logpdf(u, 0, np.sqrt(3))   # 方差相同（t3 方差为 3）
cuts = [0, 10, 100, 1e3, 1e4, 1e5, 1e7]                       # 对称，分段积分到很远：t3 的尾部贡献 ∝ 1/x² 衰减很慢，不能截断
kl_tn = 2 * sum(integrate.quad(lambda u: np.exp(lt(u)) * (lt(u) - ln_(u)), a_, b_, limit=400)[0] for a_, b_ in zip(cuts[:-1], cuts[1:]))
kl_nt = 2 * integrate.quad(lambda u: np.exp(ln_(u)) * (ln_(u) - lt(u)), 0, 40, limit=400)[0]
print(f"    厚尾 vs 正态（同方差 3）：KL(t3‖N) = {kl_tn:.4f} nat，KL(N‖t3) = {kl_nt:.4f} nat")
w, mu, sd = 0.5, 2.0, 0.6                                     # 混合：0.5 N(-2, 0.6²) + 0.5 N(2, 0.6²)
pmix = lambda u: w * stats.norm.pdf(u, -mu, sd) + (1 - w) * stats.norm.pdf(u, mu, sd)
grid = np.linspace(-14, 14, 14001); dx = grid[1] - grid[0]; pg = pmix(grid)
m_f = np.sum(grid * pg) * dx; s_f = np.sqrt(np.sum((grid - m_f) ** 2 * pg) * dx)
def rev_kl(th):
    m, ls = th; q = stats.norm.pdf(grid, m, np.exp(ls))
    return np.sum(q * (np.log(q + 1e-300) - np.log(pg + 1e-300))) * dx
r1 = optimize.minimize(rev_kl, [0.5, 0.0], method="Nelder-Mead")
def fwd_kl(m, s): q = stats.norm.pdf(grid, m, s); return np.sum(pg * (np.log(pg) - np.log(q))) * dx
print(f"    前向 KL(p‖q) 的最优 q = 矩匹配：均值 {m_f:.4f}，标准差 {s_f:.4f}（= √(μ²+σ²) = {np.sqrt(mu ** 2 + sd ** 2):.4f}），KL = {fwd_kl(m_f, s_f):.4f} nat")
print(f"    反向 KL(q‖p) 从 m=0.5 出发：均值 {r1.x[0]:.4f}，标准差 {np.exp(r1.x[1]):.4f}，KL = {r1.fun:.4f} nat（≈ ln2 = {LN2:.4f}：只覆盖一个峰）")
print(f"    反向 KL 在矩匹配解处 = {rev_kl([m_f, np.log(s_f)]):.4f}；前向 KL 在单峰解处 = {fwd_kl(r1.x[0], np.exp(r1.x[1])):.4f}")

# ---------------------------------------------------------------
print("\n[5] 互信息：2×2 表、二元正态、数据处理不等式")
J = np.array([[0.30, 0.10], [0.20, 0.40]])                    # 行 X：大额净流入 是 / 否；列 Y：次日 涨 / 跌
HX, HY, HXY = H(J.sum(1)), H(J.sum(0)), H(J.ravel())
print(f"    H(X) = {HX:.4f}，H(Y) = {HY:.4f}，H(X,Y) = {HXY:.4f}，I(X;Y) = {HX + HY - HXY:.4f} bit；H(Y|X) = {HXY - HX:.4f}")
def ksg(x, y, k=5):
    """Kraskov–Stögbauer–Grassberger 估计量（算法 1），返回奈特。"""
    x = (x - x.mean()) / x.std(); y = (y - y.mean()) / y.std(); n = len(x)
    xy = np.c_[x, y]; d, _ = cKDTree(xy).query(xy, k + 1, p=np.inf); eps = d[:, -1]
    nx = cKDTree(x[:, None]).query_ball_point(x[:, None], eps - 1e-12, p=np.inf, return_length=True) - 1
    ny = cKDTree(y[:, None]).query_ball_point(y[:, None], eps - 1e-12, p=np.inf, return_length=True) - 1
    return special.digamma(k) + special.digamma(n) - np.mean(special.digamma(nx + 1) + special.digamma(ny + 1))
for rho in [0.3, 0.6, 0.9]:
    est = []
    for r in range(20):
        xg = rng.standard_normal(2000); yg = rho * xg + np.sqrt(1 - rho ** 2) * rng.standard_normal(2000); est.append(ksg(xg, yg))
    mi_sk = mutual_info_regression(xg[:, None], yg, n_neighbors=5, random_state=0)[0]
    print(f"    ρ = {rho}：真值 −½ln(1−ρ²) = {-0.5 * np.log(1 - rho ** 2):.4f} nat；手写 KSG 20 次均值 {np.mean(est):.4f}（标准差 {np.std(est):.4f}）；"
          f"最后一次 手写 {est[-1]:.4f} / sklearn {mi_sk:.4f}")
def mi_quantized(rho, k):                                     # I(X; Q_k(Y))，Q_k 把 Y 按等概率切成 k 箱（数值积分）
    edges = stats.norm.ppf(np.linspace(0, 1, k + 1)); xg_ = np.linspace(-7, 7, 4001); wx = stats.norm.pdf(xg_) * (xg_[1] - xg_[0])
    s = np.sqrt(1 - rho ** 2); P = np.diff(stats.norm.cdf((edges[None, :] - rho * xg_[:, None]) / s), axis=1)
    Hc = -np.sum(np.where(P > 0, P * np.log2(np.where(P > 0, P, 1)), 0), axis=1)
    return np.log2(k) - np.sum(wx * Hc)
rho = 0.8
print(f"    数据处理：ρ = {rho}，I(X;Y) = {-0.5 * np.log2(1 - rho ** 2):.4f} bit；把 Y 等概率切成 k 箱后 I(X;Q(Y)) = "
      + "，".join(f"k={k}: {mi_quantized(rho, k):.4f}" for k in [2, 4, 8, 32]))

# ---------------------------------------------------------------
print("\n[6] 最大熵：给定均值的骰子（Jaynes）与给定方差的连续分布")
kk = np.arange(1, 7)
def dice(lam): w_ = np.exp(lam * kk); return w_ / w_.sum()
lam = optimize.brentq(lambda l: dice(l) @ kk - 4.5, -5, 5)
pd = dice(lam)
print(f"    均值约束 4.5：λ = {lam:.4f}，p = {pd}，H = {H(pd):.4f} bit（均匀骰子 log2 6 = {np.log2(6):.4f}）")
print(f"    同样均值 4.5 的其他分布：{{3,4,5,6}} 上均匀 H = {H(np.full(4, .25)):.4f}；{{4,5}} 各半 H = {H([.5, .5]):.4f}")
print(f"    方差 1 的微分熵（bit）：正态 {0.5 * np.log2(2 * np.pi * np.e):.4f}，拉普拉斯 {np.log2(2 * np.e / np.sqrt(2)):.4f}，"
      f"均匀 {np.log2(np.sqrt(12)):.4f}，t5（缩放到方差 1）{stats.t(5, scale=np.sqrt(3 / 5)).entropy() / LN2:.4f}")
print(f"    scipy 校验：norm.entropy() = {stats.norm.entropy() / LN2:.4f} bit；expon(scale=2).entropy() = {stats.expon(scale=2).entropy():.4f} nat = 1 + ln 2")

# ---------------------------------------------------------------
print("\n[7] 熵与互信息的估计：插值估计的偏差、Miller–Madow 修正、MI 与相关系数")
K = 20; pz = 1 / np.arange(1, K + 1); pz /= pz.sum(); Hz = H(pz)
print(f"    K = {K} 类的 Zipf 分布，真熵 {Hz:.4f} bit")
for nn in [20, 50, 200, 1000]:
    pl, mm = [], []
    for r in range(2000):
        c = np.bincount(rng.choice(K, nn, p=pz), minlength=K); ph = c / nn
        pl.append(H(ph)); mm.append(H(ph) + (np.sum(c > 0) - 1) / (2 * nn * LN2))
    print(f"    n = {nn:<5}：插值均值 {np.mean(pl):.4f}（偏差 {np.mean(pl) - Hz:+.4f}，一阶理论 −(K−1)/(2n ln2) = {-(K - 1) / (2 * nn * LN2):+.4f}），Miller–Madow {np.mean(mm):.4f}（偏差 {np.mean(mm) - Hz:+.4f}）")
nn = 1000; xu = rng.uniform(-2, 2, nn); noise = rng.standard_normal(nn)
rels = {"线性 y = x": xu + 0.5 * noise, "二次 y = x²": xu ** 2 + 0.5 * noise, "正弦 y = sin(2x)": np.sin(2 * xu) + 0.3 * noise,
        "只影响方差 y = |x|·ε": np.abs(xu) * noise, "独立": noise}
print("    关系               Pearson ρ    Spearman    高斯公式 −½ln(1−ρ²)   KSG（nat）   KSG 置换 95% 分位")
for nm, yy in rels.items():
    r_, s_ = stats.pearsonr(xu, yy)[0], stats.spearmanr(xu, yy)[0]
    perm = [ksg(xu, rng.permutation(yy)) for _ in range(30)]
    print(f"    {nm:<18} {r_:+.3f}       {s_:+.3f}       {-0.5 * np.log(1 - r_ ** 2):.4f}                {ksg(xu, yy):.4f}       {np.quantile(perm, 0.95):.4f}")
# 特征选择：10 个候选特征，按 |相关| 与按互信息排序
nf, nn = 10, 3000
Xf = rng.standard_normal((nf, nn))
target = 0.5 * Xf[0] + 0.8 * (Xf[1] ** 2 - 1) + 1.5 * np.abs(Xf[2]) * rng.standard_normal(nn) + 0.6 * np.sin(2 * Xf[3]) + rng.standard_normal(nn)
corr = np.array([abs(np.corrcoef(f, target)[0, 1]) for f in Xf])
mi = mutual_info_regression(Xf.T, target, n_neighbors=5, random_state=0)
print("    特征选择（真相：f0 线性，f1 二次，f2 只影响方差，f3 正弦，f4–f9 无关）")
print(f"    |相关|：{corr}\n    按 |相关| 排序前 4：{np.argsort(-corr)[:4]}")
print(f"    互信息（nat）：{mi}\n    按互信息排序前 4：{np.argsort(-mi)[:4]}")
