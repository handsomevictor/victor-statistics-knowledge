"""F09 分布距离、最优传输与双样本检验：f 散度与 IPM、Wasserstein（线性规划、一维分位数公式、KR 对偶）、
Sinkhorn、MMD（U 统计量、置换检验、中位数启发式）、能量距离、双样本检验的功效、自相关下的失效、漂移监控。

只用 numpy / scipy / scikit-learn。收益单位：日对数收益（%）。
"""
import numpy as np
from scipy import stats, optimize, integrate
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(9)
np.set_printoptions(precision=4, suppress=True)


def w_sorted(x, y, p=1):
    """等样本量的一维 W_p：排序后逐对配对（分位数耦合）。"""
    return np.mean(np.abs(np.sort(x) - np.sort(y)) ** p) ** (1 / p)


def mmd2_u(x, y, s):
    """高斯核 k(a,b)=exp(-(a-b)^2/(2 s^2)) 的无偏 MMD²（U 统计量）。x, y 形状 (n, d)。"""
    x = np.atleast_2d(x.T).T; y = np.atleast_2d(y.T).T
    def K(a, b): return np.exp(-((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / (2 * s * s))
    m, n = len(x), len(y)
    kxx, kyy, kxy = K(x, x), K(y, y), K(x, y)
    return (kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean()


def mmd2_from_gram(Kz, idx_x, idx_y):
    m, n = len(idx_x), len(idx_y)
    kxx = Kz[np.ix_(idx_x, idx_x)]; kyy = Kz[np.ix_(idx_y, idx_y)]; kxy = Kz[np.ix_(idx_x, idx_y)]
    return (kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean()


def energy1d(x, y):
    """一维能量距离 2E|X-Y| - E|X-X'| - E|Y-Y'|（V 统计量，= 2∫(F̂-Ĝ)²）。"""
    z = np.sort(np.r_[x, y]); Fx = np.searchsorted(np.sort(x), z[:-1], side="right") / len(x)
    Gy = np.searchsorted(np.sort(y), z[:-1], side="right") / len(y)
    return 2 * np.sum((Fx - Gy) ** 2 * np.diff(z))


def median_bw(z):
    z = np.asarray(z).reshape(len(z), -1)
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    return np.median(d[np.triu_indices(len(z), 1)])


def gram_stats(K, A, unbiased):
    """一次算出多组标签下的 MMD²。K: N×N Gram 矩阵；A: N×B 的 0/1 矩阵（1 = 属于第一组）。"""
    Bm = 1 - A; m = A.sum(0); n = Bm.sum(0); dg = np.diag(K)
    KA, KB = K @ A, K @ Bm
    sxx, syy, sxy = (A * KA).sum(0), (Bm * KB).sum(0), (A * KB).sum(0)
    if unbiased:
        return (sxx - dg @ A) / (m * (m - 1)) + (syy - dg @ Bm) / (n * (n - 1)) - 2 * sxy / (m * n)
    return sxx / m ** 2 + syy / n ** 2 - 2 * sxy / (m * n)


def gram_perm(K, m, B=199, unbiased=True, perms=None, rng=rng):
    """基于 Gram 矩阵的置换检验：第一列是观测分组，其余 B 列是随机置换（或给定的分组）。"""
    N = len(K)
    if perms is None:
        perms = np.argsort(rng.random((B, N)), axis=1)
    A = np.zeros((N, len(perms) + 1)); A[:m, 0] = 1
    for b, p in enumerate(perms): A[p[:m], b + 1] = 1
    T = gram_stats(K, A, unbiased)
    return T[0], (1 + np.sum(T[1:] >= T[0] - 1e-12)) / (1 + len(perms))


def mmd_perm(x, y, s, B=199):
    z = np.r_[x, y]; return gram_perm(np.exp(-(z[:, None] - z[None]) ** 2 / (2 * s * s)), len(x), B)


def energy_perm(x, y, B=199, perms=None):
    """能量距离 = 核 −|x−y| 的 V 统计量 MMD²（|x|+|y| 项在 V 统计量中抵消）。"""
    z = np.r_[x, y]; return gram_perm(-np.abs(z[:, None] - z[None]), len(x), B, unbiased=False, perms=perms)


# ---------------------------------------------------------------
print("[1] 牛熊体制的日收益：均值接近、波动与尾部不同")
nb = 500
bull = 0.15 + 2.6 * rng.standard_t(5, nb) / np.sqrt(5 / 3)     # 年化波动约 50%，t5 厚尾
bear = -0.10 + 4.0 * rng.standard_t(5, nb) / np.sqrt(5 / 3)    # 年化波动约 76%
print(f"    样本均值 牛 {bull.mean():+.3f}%，熊 {bear.mean():+.3f}%；标准差 {bull.std(ddof=1):.3f}%，{bear.std(ddof=1):.3f}%")
print(f"    Welch t 检验 p = {stats.ttest_ind(bull, bear, equal_var=False).pvalue:.3f}（只看均值）")
ks = stats.ks_2samp(bull, bear)
print(f"    KS 统计量 {ks.statistic:.4f}，p = {ks.pvalue:.2e}")
print(f"    W1 = {w_sorted(bull, bear):.4f}%（scipy: {stats.wasserstein_distance(bull, bear):.4f}%），W2 = {w_sorted(bull, bear, 2):.4f}%")
print(f"    能量距离 2∫(F−G)² = {energy1d(bull, bear):.4f}（scipy.energy_distance 返回 √(2∫(F−G)²)，平方后：{stats.energy_distance(bull, bear) ** 2:.4f}）")

# ---------------------------------------------------------------
print("\n[2] 算例：{0,1,2} 上的 P=(0.5,0.3,0.2) 与 Q=(0.2,0.3,0.5)")
P = np.array([0.5, 0.3, 0.2]); Q = np.array([0.2, 0.3, 0.5]); xs = np.array([0, 1, 2])
kl_pq = np.sum(P * np.log(P / Q)); kl_qp = np.sum(Q * np.log(Q / P))
tv = 0.5 * np.abs(P - Q).sum(); h2 = 0.5 * np.sum((np.sqrt(P) - np.sqrt(Q)) ** 2); chi2 = np.sum((P - Q) ** 2 / Q)
Mx = (P + Q) / 2; js = 0.5 * np.sum(P * np.log(P / Mx)) + 0.5 * np.sum(Q * np.log(Q / Mx))
print(f"    KL(P‖Q) = {kl_pq:.4f}，KL(Q‖P) = {kl_qp:.4f}（scipy.stats.entropy: {stats.entropy(P, Q):.4f}）")
print(f"    TV = {tv:.4f}，Hellinger² = {h2:.4f}，χ²(P‖Q) = {chi2:.4f}，JS = {js:.4f}")
print(f"    Pinsker：TV = {tv:.3f} ≤ √(KL/2) = {np.sqrt(kl_pq / 2):.3f}；H² ≤ TV ≤ √2·H：{h2:.3f} ≤ {tv:.3f} ≤ {np.sqrt(2 * h2):.3f}；KL ≤ log(1+χ²) = {np.log(1 + chi2):.4f}")
FP, FQ = np.cumsum(P), np.cumsum(Q)
print(f"    W1 = Σ|F−G| = {np.sum(np.abs(FP - FQ)[:-1]):.4f}（scipy: {stats.wasserstein_distance(xs, xs, P, Q):.4f}）；能量距离 2Σ(F−G)² = {2 * np.sum((FP - FQ)[:-1] ** 2):.4f}")

# ---------------------------------------------------------------
print("\n[3] Kantorovich 线性规划（scipy.optimize.linprog）与对偶")
def ot_lp(a, b, C):
    m, n = C.shape
    Aeq = np.vstack([np.kron(np.eye(m), np.ones(n)), np.kron(np.ones(m), np.eye(n))])
    res = optimize.linprog(C.ravel(), A_eq=Aeq, b_eq=np.r_[a, b], bounds=(0, None), method="highs")
    return res.fun, res.x.reshape(m, n), res.eqlin.marginals
for p in (1, 2):
    C = np.abs(xs[:, None] - xs[None, :]) ** p
    cost, plan, dual = ot_lp(P, Q, C)
    print(f"    p={p}：最优成本 {cost:.4f}，方案（行=P 的点，列=Q 的点）\n{plan}")
    f, g = dual[:3], dual[3:]
    print(f"      对偶变量 f={f}，g={g}；Σa f + Σb g = {P @ f + Q @ g:.4f}；约束 f_i+g_j ≤ C_ij 最大违反 {np.max(f[:, None] + g[None, :] - C):.1e}")
# 二维小点云：均匀权重时 LP 的解是一个置换 → 与匈牙利算法对照
X2 = rng.normal(size=(8, 2)); Y2 = rng.normal(size=(8, 2)) + [2.0, 0.5]
C2 = ((X2[:, None] - Y2[None]) ** 2).sum(-1)
cost_lp, plan2, _ = ot_lp(np.full(8, 1 / 8), np.full(8, 1 / 8), C2)
r, c = optimize.linear_sum_assignment(C2)
print(f"    8 对 8 点（平方欧氏成本）：LP 成本 {cost_lp:.4f}，匈牙利算法 {C2[r, c].mean():.4f}；LP 方案非零元素 {np.sum(plan2 > 1e-9)} 个（= 一个置换）")

# ---------------------------------------------------------------
print("\n[4] 一维闭式：W_p^p = ∫₀¹ |F⁻¹(u) − G⁻¹(u)|^p du")
m1, s1, m2, s2 = 0.15, 2.6, -0.10, 4.0
w2_closed = np.sqrt((m1 - m2) ** 2 + (s1 - s2) ** 2)
w2_int = np.sqrt(integrate.quad(lambda u: (stats.norm.ppf(u, m1, s1) - stats.norm.ppf(u, m2, s2)) ** 2, 0, 1, limit=200)[0])
a, b = m1 - m2, abs(s1 - s2)
w1_closed = b * np.sqrt(2 / np.pi) * np.exp(-a * a / (2 * b * b)) + a * (1 - 2 * stats.norm.cdf(-a / b))
w1_cdf = integrate.quad(lambda x: abs(stats.norm.cdf(x, m1, s1) - stats.norm.cdf(x, m2, s2)), -60, 60, limit=400)[0]
print(f"    正态 N({m1},{s1}²) vs N({m2},{s2}²)：W2 闭式 √(Δμ²+Δσ²) = {w2_closed:.4f}，分位数积分 {w2_int:.4f}")
print(f"    W1 闭式（折叠正态均值）= {w1_closed:.4f}，∫|F−G|dx = {w1_cdf:.4f}")
for n in (100, 1000, 10000, 100000):
    xx = rng.normal(m1, s1, n); yy = rng.normal(m2, s2, n)
    print(f"    n={n:>6}：排序配对的经验 W1 = {w_sorted(xx, yy):.4f}，W2 = {w_sorted(xx, yy, 2):.4f}")

# ---------------------------------------------------------------
print("\n[5] 熵正则 OT：Sinkhorn（对数域）随 ε 的变化")
def sinkhorn_log(a, b, C, eps, tol=1e-9, it_max=200000):
    f = np.zeros(len(a)); g = np.zeros(len(b)); la, lb = np.log(a), np.log(b)
    from scipy.special import logsumexp
    for it in range(1, it_max + 1):
        f = -eps * logsumexp((g[None, :] - C) / eps + lb[None, :], axis=1)
        g = -eps * logsumexp((f[:, None] - C) / eps + la[:, None], axis=0)
        if it % 10 == 0:
            Pl = np.exp((f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :])
            if np.abs(Pl.sum(1) - a).sum() < tol: break
    Pl = np.exp((f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :])
    return Pl, it
n5 = 40
X5 = rng.normal(0, 1, (n5, 2)); Y5 = rng.normal(0, 1, (n5, 2)) * [1.5, 0.5] + [3, 0]
C5 = ((X5[:, None] - Y5[None]) ** 2).sum(-1); C5n = C5 / C5.max()
a5 = np.full(n5, 1 / n5)
ex, _, _ = ot_lp(a5, a5, C5n)
print(f"    40 对 40 点，成本归一化到 [0,1]；精确 OT 成本 {ex:.5f}")
for eps in (1.0, 0.3, 0.1, 0.03, 0.01, 0.003):
    Pl, it = sinkhorn_log(a5, a5, C5n, eps)
    H = -np.sum(Pl[Pl > 0] * np.log(Pl[Pl > 0]))
    print(f"    ε={eps:<6}：⟨C,π_ε⟩ = {np.sum(Pl * C5n):.5f}，迭代 ≤{it:>6} 次（每 10 步检查一次），方案熵 {H:.3f}（独立耦合 {np.log(n5 * n5):.3f}，置换 {np.log(n5):.3f}）")

# ---------------------------------------------------------------
print("\n[6] MMD：手算算例、无偏估计、置换检验、带宽")
xh, yh = np.array([0.0, 1.0]), np.array([2.0, 3.0])
v = mmd2_u(xh, yh, 1.0)
zz = np.r_[xh, yh]; Kh = np.exp(-(zz[:, None] - zz[None]) ** 2 / 2)
import itertools
allv = [mmd2_from_gram(Kh, list(s), [i for i in range(4) if i not in s]) for s in itertools.combinations(range(4), 2)]
print(f"    x={{0,1}}，y={{2,3}}，σ=1：MMD²_u = {v:.4f}；6 种分组的 MMD²_u = {np.round(sorted(allv, reverse=True), 4)}，精确置换 p = {np.mean(np.array(allv) >= v - 1e-12):.4f}")
def mmd2_normal(m1, s1, m2, s2, s):
    E = lambda ma, sa, mb, sb: s / np.sqrt(s * s + sa * sa + sb * sb) * np.exp(-(ma - mb) ** 2 / (2 * (s * s + sa * sa + sb * sb)))
    return E(m1, s1, m1, s1) + E(m2, s2, m2, s2) - 2 * E(m1, s1, m2, s2)
x6 = rng.normal(0, 1, 3000); y6 = rng.normal(0.3, 1.3, 3000)
print(f"    N(0,1) vs N(0.3,1.3²)，σ=1：总体 MMD² 闭式 {mmd2_normal(0, 1, 0.3, 1.3, 1):.5f}，n=3000 的 U 统计量 {mmd2_u(x6, y6, 1.0):.5f}")
xs6 = rng.normal(0, 1, 50); ys6 = rng.normal(0, 1, 50)
print(f"    同分布、n=50：MMD²_u = {mmd2_u(xs6, ys6, 1.0):+.5f}（无偏估计可以为负）")
x7 = bull[:150]; y7 = bear[:150]; bw = median_bw(np.r_[x7, y7])
for s in (bw / 20, bw / 4, bw, 4 * bw, 20 * bw):
    t0, pv = mmd_perm(x7, y7, s)
    print(f"    牛熊各 150 天，σ = {s:7.3f}{'（中位数启发式）' if s == bw else ''}：MMD²_u = {t0:.5f}，置换 p = {pv:.3f}")
print(f"    大 σ 极限：MMD² ≈ Δμ²/σ²；σ=50 时 闭式 {mmd2_normal(0, 1, 0.5, 1, 50):.3e}，Δμ²/σ² = {0.25 / 2500:.3e}；纯尺度差异 N(0,1) vs N(0,2²)：{mmd2_normal(0, 1, 0, 2, 50):.3e}")

# ---------------------------------------------------------------
print("\n[7] 能量距离 = 距离诱导核的 MMD；一维 = 2∫(F−G)²")
xe = rng.normal(0, 1, 400); ye = rng.normal(0.5, 1.5, 300)
dxy = np.abs(xe[:, None] - ye[None]).mean(); dxx = np.abs(xe[:, None] - xe[None]).mean(); dyy = np.abs(ye[:, None] - ye[None]).mean()
Ev = 2 * dxy - dxx - dyy
kd = lambda a, b: np.abs(a)[:, None] + np.abs(b)[None] - np.abs(a[:, None] - b[None])
Mv = kd(xe, xe).mean() + kd(ye, ye).mean() - 2 * kd(xe, ye).mean()
print(f"    2E|X−Y|−E|X−X'|−E|Y−Y'| = {Ev:.6f}；核 k=|x|+|y|−|x−y| 的 MMD²（V 统计量）= {Mv:.6f}；2∫(F̂−Ĝ)² = {energy1d(xe, ye):.6f}")

# ---------------------------------------------------------------
print("\n[8] 双样本检验的功效（每组 n=100，α=0.05，置换 B=199，每格 400 次重复）")
def c2st(x, y, rng=rng):
    """分类器双样本检验：一半训练逻辑回归（特征 x, x², |x|），另一半测准确率，零分布 Binomial(n_te, 1/2)。"""
    z = np.r_[x, y]; lab = np.r_[np.zeros(len(x)), np.ones(len(y))]
    p = rng.permutation(len(z)); tr, te = p[: len(z) // 2], p[len(z) // 2:]
    F = np.c_[z, z ** 2, np.abs(z)]; mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-12; F = (F - mu) / sd
    clf = LogisticRegression(C=10.0).fit(F[tr], lab[tr])
    k = int(np.sum(clf.predict(F[te]) == lab[te]))
    return stats.binom.sf(k - 1, len(te), 0.5)
def power(gen, R=400, n=100):
    hits = np.zeros(5)
    for _ in range(R):
        x, y = gen(n)
        s = median_bw(np.r_[x, y])
        pv = [stats.ttest_ind(x, y, equal_var=False).pvalue, stats.ks_2samp(x, y).pvalue,
              mmd_perm(x, y, s)[1], energy_perm(x, y)[1], c2st(x, y)]
        hits += np.array(pv) < 0.05
    return hits / R
scen = {"零假设（同分布 t5）": lambda n: (rng.standard_t(5, n), rng.standard_t(5, n)),
        "均值平移 0.4σ": lambda n: (rng.normal(0, 1, n), rng.normal(0.4, 1, n)),
        "波动率 ×1.5": lambda n: (rng.normal(0, 1, n), rng.normal(0, 1.5, n)),
        "同方差、厚尾 t3 vs 正态": lambda n: (rng.normal(0, 1, n), rng.standard_t(3, n) / np.sqrt(3)),
        "双峰 vs 单峰（同均值同方差）": lambda n: (rng.normal(0, 1, n), rng.choice([-0.9, 0.9], n) + rng.normal(0, np.sqrt(1 - 0.81), n))}
print("    情形                          Welch t   KS     MMD    能量   分类器")
for k, g in scen.items():
    pw = power(g)
    print(f"    {k:<28}" + "  ".join(f"{v:.3f}" for v in pw))

# ---------------------------------------------------------------
print("\n[9] 条件不满足：序列相关让置换检验失去水平（零假设为真：前后两段来自同一平稳过程）")
def ar1(n, phi, rng=rng):
    e = rng.normal(0, 1, n + 200); x = np.zeros(n + 200)
    for t in range(1, n + 200): x[t] = phi * x[t - 1] + e[t]
    return x[200:]
def block_perm_p(x, y, L, B=199, rng=rng):
    """块置换：把序列切成长度 L 的块，只在块之间打乱，块内的相关结构保留。"""
    N = len(x) + len(y); nb_ = N // L
    perms = [(rng.permutation(nb_)[:, None] * L + np.arange(L)).ravel() for _ in range(B)]
    return energy_perm(x, y, perms=perms)[1]
for phi in (0.0, 0.5, 0.9):
    rej_n = rej_b = rej_c = 0; R = 400
    for _ in range(R):
        s = ar1(400, phi); x, y = s[:200], s[200:]
        rej_n += energy_perm(x, y)[1] < 0.05
        rej_b += block_perm_p(x, y, 20) < 0.05
        rej_c += block_perm_p(x, y, 50) < 0.05
    print(f"    AR(1) φ={phi}：普通置换的第一类错误 {rej_n / R:.3f}，块置换 块长 20：{rej_b / R:.3f}，块长 50：{rej_c / R:.3f}")

# ---------------------------------------------------------------
print("\n[10] 维数的代价：同一分布 N(0, I_d) 的两份样本，经验距离应趋于 0")
print("     d    n     经验 W2（精确指派）   MMD²_u（中位数带宽）")
for d in (1, 2, 10):
    for n in (100, 400, 1600):
        xa = rng.normal(size=(n, d)); ya = rng.normal(size=(n, d))
        Cd = ((xa[:, None] - ya[None]) ** 2).sum(-1); r, c = optimize.linear_sum_assignment(Cd)
        sub = np.r_[xa[:200], ya[:200]]; s = median_bw(sub)
        print(f"     {d:<4} {n:<5} {np.sqrt(Cd[r, c].mean()):.4f}                {mmd2_u(xa[:800], ya[:800], s):+.6f}")

# ---------------------------------------------------------------
print("\n[11] 特征漂移：PSI（参考样本的 10 个分位数分箱）= KL(p‖q)+KL(q‖p)，及其零分布")
def psi(ref, cur, k=10):
    edges = np.quantile(ref, np.linspace(0, 1, k + 1)); edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref); q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, 1e-6, None), np.clip(q, 1e-6, None)
    return np.sum((q - p) * np.log(q / p))
print("    n（参考 = 当前）  平移    PSI      PSI·n/2 的 χ²₉ p 值   KS p      W1")
for n in (200, 5000, 200000):
    for shift in (0.0, 0.05, 0.3):
        ref = rng.normal(0, 1, n); cur = rng.normal(shift, 1, n); v = psi(ref, cur)
        print(f"    {n:<16} {shift:<6} {v:.4f}   {stats.chi2.sf(v * n / 2, 9):<20.3g} {stats.ks_2samp(ref, cur).pvalue:<9.3g} {stats.wasserstein_distance(ref, cur):.4f}")
sims = np.array([psi(rng.normal(size=500), rng.normal(size=500)) for _ in range(2000)])
print(f"    零假设下（n=m=500，2000 次）：E[PSI] = {sims.mean():.4f}，近似 (k−1)(1/n+1/m) = {9 * (2 / 500):.4f}；P(PSI·n/2 > χ²₉ 的 95% 分位) = {np.mean(sims * 250 > stats.chi2.ppf(0.95, 9)):.3f}")
