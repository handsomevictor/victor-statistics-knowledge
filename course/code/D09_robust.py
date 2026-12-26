"""D09 稳健统计与分位数回归：坏 tick 的影响、影响函数、崩溃点、效率、MAD、M 估计（IRLS）、
稳健回归（Huber / LTS / RANSAC）、MCD 稳健协方差、分位数回归（LP、推断、交叉）、条件 VaR 回测。

只用 numpy / scipy / scikit-learn。所有数据都是模拟的；参数量级：
  BTC 年化波动率约 50–80%（按 365 天年化，日波动约 2.6–4.2%），ETH 略高；BTC–ETH 日收益相关约 0.7–0.9；
  永续合约资金费率常见 ±1 bp / 8h 量级，牛市拥挤时可到 +10~+30 bp。
"""
import warnings
import numpy as np
from scipy import stats, optimize, integrate, sparse
from sklearn.linear_model import HuberRegressor, RANSACRegressor, LinearRegression, QuantileRegressor
from sklearn.covariance import MinCovDet

warnings.filterwarnings("ignore")
rng = np.random.default_rng(9)
np.set_printoptions(precision=4, suppress=True)
K_HUB, C_TUK = 1.345, 4.685
MADC = 1 / stats.norm.ppf(0.75)          # 1.4826


def mad(x):
    x = np.asarray(x, float)
    return MADC * np.median(np.abs(x - np.median(x)))


def huber_loc(x, k=K_HUB, s=None, iters=100, path=False):
    """Huber 位置 M 估计：尺度固定为 MAD，从中位数出发做 IRLS。"""
    x = np.asarray(x, float); m = np.median(x); s = mad(x) if s is None else s; out = [m]
    for _ in range(iters):
        r = (x - m) / s
        w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
        m_new = np.sum(w * x) / np.sum(w); out.append(m_new)
        if abs(m_new - m) < 1e-12 * s: m = m_new; break
        m = m_new
    return (m, out) if path else m


def tukey_loc(x, c=C_TUK, iters=200):
    x = np.asarray(x, float); m = np.median(x); s = mad(x)
    for _ in range(iters):
        u = (x - m) / (c * s); w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
        m_new = np.sum(w * x) / np.sum(w)
        if abs(m_new - m) < 1e-12 * s: break
        m = m_new
    return m


def trim_mean(x, a=0.1): return stats.trim_mean(x, a)


# ---------------------------------------------------------------
print("[1] 一个坏 tick 能做什么：500 分钟的 BTC / ETH 1 分钟收益（bp）")
n = 500
sb, se_, rho = 8.3, 10.3, 0.8          # 60% / 75% 年化 → 每分钟 0.6/sqrt(525600) ≈ 8.3 bp
L = np.linalg.cholesky([[sb ** 2, rho * sb * se_], [rho * sb * se_, se_ ** 2]])
Z = rng.standard_normal((n, 2)) @ L.T
btc, eth = Z[:, 0].copy(), Z[:, 1]
bad = btc.copy(); bad[250] += 500; bad[251] -= 500   # 某一分钟的成交价错印 +5%，下一分钟回到正常：一对 ±500 bp 的收益


def summary(b, e):
    beta = np.polyfit(b, e, 1)[0]
    return [np.mean(b), np.std(b, ddof=1), np.median(b), mad(b), huber_loc(b), np.corrcoef(b, e)[0, 1],
            stats.spearmanr(b, e)[0], beta]


names = ["均值", "标准差", "中位数", "MAD·1.4826", "Huber", "Pearson 相关", "Spearman 相关", "OLS β(ETH~BTC)"]
c0, c1 = summary(btc, eth), summary(bad, eth)
for nm, a, b in zip(names, c0, c1):
    print(f"    {nm:<16} 干净 {a:+9.4f}    含坏 tick {b:+9.4f}")
print("    注意：±500 的一对收益互相抵消，均值几乎不变；但标准差、相关、β 被这两个点主导。")

# ---------------------------------------------------------------
print("\n[2] 手算算例：7 个 1 分钟收益（bp），最后一个是坏 tick")
x7 = np.array([-4, -2, 0, 1, 3, 7, 40.0])
print(f"    均值 {x7.mean():.4f}，标准差 {x7.std(ddof=1):.4f}，中位数 {np.median(x7):.1f}")
dev = np.abs(x7 - np.median(x7))
print(f"    |x − 中位数| = {dev}，MAD = {np.median(dev):.1f}，s = 1.4826 × MAD = {mad(x7):.4f}")
m_h, p_h = huber_loc(x7, path=True)
print(f"    Huber（k = 1.345，阈值 k·s = {K_HUB * mad(x7):.4f}）IRLS 路径：{np.round(p_h[:6], 4)}，收敛到 {m_h:.4f}")
s7 = mad(x7)
for it in range(3):
    m = p_h[it]; r = x7 - m; w = np.minimum(1, K_HUB * s7 / np.abs(np.where(r == 0, 1e-12, r)))
    print(f"      第 {it + 1} 步：μ = {m:.4f}，权重 {np.round(w, 4)} → μ = Σwx/Σw = {np.sum(w * x7):.4f}/{np.sum(w):.4f} = {np.sum(w * x7) / np.sum(w):.4f}")
print(f"    1/7 截尾均值（两端各去 1 个）{x7[1:-1].mean():.4f}；Tukey biweight {tukey_loc(x7):.4f}（坏 tick 权重为 0）")

# ---------------------------------------------------------------
print("\n[3] 影响函数与敏感度曲线（F = N(0,1)）")
phi0 = stats.norm.pdf(0)
print(f"    中位数 IF(3) = sign(3)/(2φ(0)) = {1 / (2 * phi0):.4f}；均值 IF(3) = 3")
q05 = stats.norm.ppf(0.05)
print(f"    5% 分位数 IF(−3) = (0.05 − 1)/φ(q₀.₀₅) = {(0.05 - 1) / stats.norm.pdf(q05):.4f}；IF(+3) = 0.05/φ(q) = {0.05 / stats.norm.pdf(q05):.4f}")
z = stats.norm.ppf((np.arange(1, 2001) - 0.5) / 2000)   # 「理想」样本：分位点
for nm, T in [("均值", np.mean), ("中位数", np.median), ("Huber", huber_loc)]:
    sc = [(2001) * (T(np.r_[z, x0]) - T(z)) for x0 in [-3, 1, 3, 10]]
    print(f"    敏感度曲线 SC(x) = n[T(x₁..x_(n−1), x) − T(x₁..x_(n−1))]，n = 2001，{nm}：x = −3, 1, 3, 10 → {np.round(sc, 3)}")
avar_med = integrate.quad(lambda x: (1 / (2 * phi0)) ** 2 * stats.norm.pdf(x), -np.inf, np.inf)[0]
meds = np.median(rng.standard_normal((20000, 201)), axis=1)
print(f"    渐近方差 = ∫IF² dF：中位数 π/2 = {avar_med:.4f}；蒙特卡洛 n·Var(中位数)（n = 201）= {201 * meds.var():.4f}")

# ---------------------------------------------------------------
print("\n[4] 效率：Var(均值)/Var(估计量)，n = 100，各 4000 次（Var(均值) 用真值 σ²/n，厚尾下蒙特卡洛的样本方差太不稳定）")
def huber_avar(F_pdf, k, s, lo=-np.inf, hi=np.inf):
    """对称分布、尺度固定为 s 时 Huber 的渐近方差 s²E[ψ²]/(E[ψ'])²。"""
    Eps2 = integrate.quad(lambda x: np.clip(x / s, -k, k) ** 2 * F_pdf(x), lo, hi, limit=200)[0]
    Edps = integrate.quad(lambda x: F_pdf(x), -k * s, k * s)[0]
    return s ** 2 * Eps2 / Edps ** 2
dists = {
    "正态": (lambda r, sz: r.standard_normal(sz), 1.0, stats.norm.pdf),
    "t3": (lambda r, sz: r.standard_t(3, sz), 3.0, lambda x: stats.t.pdf(x, 3)),
    "污染正态 10%×N(0,10²)": (lambda r, sz: np.where(r.random(sz) < 0.1, 10, 1) * r.standard_normal(sz), 0.9 + 0.1 * 100,
                         lambda x: 0.9 * stats.norm.pdf(x) + 0.1 * stats.norm.pdf(x, scale=10)),
}
for dn, (gen, var_mean, pdf) in dists.items():
    X = gen(rng, (4000, 100))
    vm = var_mean / 100
    est = {"中位数": np.median(X, 1), "10% 截尾": stats.trim_mean(X, 0.1, axis=1),
           "Huber": np.array([huber_loc(r) for r in X]), "Tukey": np.array([tukey_loc(r) for r in X])}
    s_inf = MADC * optimize.brentq(lambda m: integrate.quad(pdf, -m, m)[0] - 0.5, 1e-6, 50)
    a_med = var_mean * 4 * pdf(0) ** 2
    a_hub = var_mean / huber_avar(pdf, K_HUB, s_inf)
    print(f"    {dn:<22} " + "  ".join(f"{k} {vm / v.var():.3f}" for k, v in est.items())
          + f"   ｜解析：中位数 {a_med:.3f}，Huber {a_hub:.3f}")

# ---------------------------------------------------------------
print("\n[5] 崩溃点：n = 200 个 N(0,1)，把比例 ε 的点替换为 50（坏 tick）")
base = rng.standard_normal(200)
print("     ε     均值    10%截尾   中位数    Huber    Tukey     SD     MAD")
for eps in [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.45]:
    x = base.copy(); m_ = int(round(eps * 200)); x[:m_] = 50 + 0.1 * rng.standard_normal(m_)
    print(f"    {eps:4.2f}  {x.mean():7.3f}  {trim_mean(x):7.3f}  {np.median(x):7.3f}  {huber_loc(x):7.3f}  {tukey_loc(x):7.3f}  {x.std(ddof=1):6.2f}  {mad(x):6.3f}")

# ---------------------------------------------------------------
print("\n[6] 尺度的稳健估计")
print(f"    MAD 一致性常数 1/Φ⁻¹(0.75) = 1/{stats.norm.ppf(0.75):.6f} = {MADC:.6f}；IQR 常数 2Φ⁻¹(0.75) = {2 * stats.norm.ppf(0.75):.5f}")
def qn(x):
    x = np.asarray(x); n_ = len(x); d = np.abs(x[:, None] - x[None, :])[np.triu_indices(n_, 1)]
    h = n_ // 2 + 1; kk = h * (h - 1) // 2
    return 2.2219 * np.partition(d, kk - 1)[kk - 1]
X = rng.standard_normal((3000, 100))
sd_v = X.std(1, ddof=1).var()
mad_v = np.array([mad(r) for r in X]).var(); iqr_v = (stats.iqr(X, axis=1) / 1.34898).var(); qn_v = np.array([qn(r) for r in X]).var()
print(f"    正态下相对 SD 的效率（n = 100）：MAD {sd_v / mad_v:.3f}（渐近 0.368），IQR {sd_v / iqr_v:.3f}，Qn {sd_v / qn_v:.3f}（渐近 0.82）")
print("    污染：比例 ε 的分钟收益来自 10 倍波动（交易所宕机后的异常报价），真实 σ = 1")
for eps in [0, 0.02, 0.05, 0.1, 0.2]:
    Xc = np.where(rng.random((500, 200)) < eps, 10, 1) * rng.standard_normal((500, 200))
    print(f"      ε = {eps:4.2f}：SD 中位 {np.median(Xc.std(1, ddof=1)):.3f}，MAD {np.median([mad(r) for r in Xc]):.3f}，"
          f"IQR/1.349 {np.median(stats.iqr(Xc, axis=1)) / 1.34898:.3f}，Qn {np.median([qn(r) for r in Xc[:200]]):.3f}")

# ---------------------------------------------------------------
print("\n[7] M 估计：ψ 函数、正态效率、Huber 是哪个分布的 MLE")
def eff_huber(k):
    Edps = 2 * stats.norm.cdf(k) - 1
    Eps2 = Edps - 2 * k * stats.norm.pdf(k) + 2 * k ** 2 * stats.norm.sf(k)
    return Edps ** 2 / Eps2
def eff_tukey(c):
    psi = lambda u: u * (1 - (u / c) ** 2) ** 2
    dpsi = lambda u: (1 - (u / c) ** 2) * (1 - 5 * (u / c) ** 2)
    Eps2 = integrate.quad(lambda u: psi(u) ** 2 * stats.norm.pdf(u), -c, c)[0]
    Ed = integrate.quad(lambda u: dpsi(u) * stats.norm.pdf(u), -c, c)[0]
    return Ed ** 2 / Eps2
for k in [0.5, 1.0, 1.345, 2.0]:
    print(f"    Huber k = {k:<5}：正态效率 (Eψ')²/Eψ² = {eff_huber(k):.4f}")
print(f"    解 eff_huber(k) = 0.95 → k = {optimize.brentq(lambda k: eff_huber(k) - 0.95, 0.5, 3):.4f}；Tukey c = 4.685 效率 {eff_tukey(4.685):.4f}"
      f"（解 0.95 → c = {optimize.brentq(lambda c: eff_tukey(c) - 0.95, 3, 7):.4f}）")
eps_lf = 1 - 1 / (1 + 2 * stats.norm.pdf(K_HUB) / K_HUB - 2 * stats.norm.sf(K_HUB))
print(f"    最不利分布 f(x) = (1−ε)φ(x) 在 |x| ≤ k、拉普拉斯尾在 |x| > k：k = 1.345 对应 ε = {eps_lf:.4f}")
f_lf = lambda x: (1 - eps_lf) / np.sqrt(2 * np.pi) * np.exp(-np.where(np.abs(x) <= K_HUB, x ** 2 / 2, K_HUB * np.abs(x) - K_HUB ** 2 / 2))
print(f"    它的积分 = {integrate.quad(f_lf, -np.inf, np.inf)[0]:.6f}（= 1，确是密度）；−log f = ρ_Huber + 常数，所以 Huber 估计 = 该分布的 MLE")

# ---------------------------------------------------------------
print("\n[8] 稳健回归：ETH 日收益 ~ BTC 日收益（%），真实 β = 1.2，n = 100")
def huber_reg(X, y, k=K_HUB, iters=200):
    Xd = np.c_[np.ones(len(y)), X]; b = np.linalg.lstsq(Xd, y, rcond=None)[0]
    r = y - Xd @ b; s = MADC * np.median(np.abs(r - np.median(r)))
    for _ in range(iters):
        r = y - Xd @ b; w = np.minimum(1, k * s / np.maximum(np.abs(r), 1e-12))
        b_new = np.linalg.solve(Xd.T @ (w[:, None] * Xd), Xd.T @ (w * y))
        s = MADC * np.median(np.abs(r))          # 尺度同步更新：残差的 MAD（中心取 0）
        if np.max(np.abs(b_new - b)) < 1e-10: b = b_new; break
        b = b_new
    return b
def lts(X, y, h=None, starts=300, r_=None):
    """FAST-LTS：随机 p 点子集 → C 步（取残差平方最小的 h 个点重拟合）直到不变。"""
    r_ = r_ or np.random.default_rng(0); n_ = len(y); Xd = np.c_[np.ones(n_), X]; p = Xd.shape[1]
    h = h or (n_ + p + 1) // 2; best = (np.inf, None)
    for _ in range(starts):
        idx = r_.choice(n_, p, replace=False)
        try: b = np.linalg.solve(Xd[idx], y[idx])
        except np.linalg.LinAlgError: continue
        for _ in range(50):
            H = np.argsort((y - Xd @ b) ** 2)[:h]; b_new = np.linalg.lstsq(Xd[H], y[H], rcond=None)[0]
            if np.allclose(b_new, b): break
            b = b_new
        obj = np.sort((y - Xd @ b) ** 2)[:h].sum()
        if obj < best[0]: best = (obj, b)
    return best[1]
xb = 3.2 * rng.standard_normal(100); ye = 1.2 * xb + 1.8 * rng.standard_normal(100)
scen = {}
y1 = ye.copy(); y1[:10] = 25 + rng.standard_normal(10); scen["10 个 y 方向离群（ETH 错误报价 +25%）"] = (xb, y1)
x2 = xb.copy(); y2 = ye.copy(); x2[:10] = 20 + rng.standard_normal(10); y2[:10] = rng.standard_normal(10)
scen["10 个坏杠杆点（BTC 错印 +20%，ETH 不动）"] = (x2, y2)
for sn, (X_, y_) in scen.items():
    ols = np.polyfit(X_, y_, 1)[::-1]; hb = huber_reg(X_, y_)
    skm = HuberRegressor(epsilon=1.35, alpha=0).fit(X_[:, None], y_); sk = [skm.intercept_, skm.coef_[0]]
    rsm = RANSACRegressor(LinearRegression(), random_state=0).fit(X_[:, None], y_).estimator_; rs = [rsm.intercept_, rsm.coef_[0]]
    lt = lts(X_, y_)
    print(f"    {sn}（截距, 斜率）：")
    print("      " + "，".join(f"{k} ({v[0]:+.2f}, {v[1]:.3f})" for k, v in [("OLS", ols), ("Huber 手写", hb), ("sklearn Huber", sk), ("RANSAC", rs), ("LTS", lt)]))
print("    干净数据 OLS（截距, 斜率）= (%+.2f, %.3f)" % tuple(np.polyfit(xb, ye, 1)[::-1]))

# ---------------------------------------------------------------
print("\n[9] 稳健协方差：MCD（手写 FAST-MCD C 步 vs sklearn MinCovDet）")
def c_step(X, H, h):
    mu = X[H].mean(0); S = np.cov(X[H].T, bias=True)
    d = np.einsum("ij,jk,ik->i", X - mu, np.linalg.inv(S), X - mu)
    return np.argsort(d)[:h], np.linalg.det(S), mu, S
def fast_mcd(X, starts=200, r_=None):
    r_ = r_ or np.random.default_rng(1); n_, p = X.shape; h = (n_ + p + 1) // 2; cands = []
    for _ in range(starts):
        H = r_.choice(n_, p + 1, replace=False)
        for _ in range(2): H, det, mu, S = c_step(X, H, h)
        cands.append((det, H))
    best = (np.inf,)
    for det, H in sorted(cands, key=lambda c: c[0])[:10]:
        dets = []
        for _ in range(100):
            H_new, det, mu, S = c_step(X, H, h); dets.append(det)
            if set(H_new) == set(H): break
            H = H_new
        if det < best[0]: best = (det, mu, S, dets)
    det, mu, S, dets = best
    d = np.einsum("ij,jk,ik->i", X - mu, np.linalg.inv(S), X - mu)
    S = S * np.median(d) / stats.chi2.ppf(0.5, p)                    # 一致性修正：让距离的中位数 = χ²_p 的中位数
    return mu, S, dets
n9, eps9 = 500, 0.10
sig = np.array([[3.2 ** 2, 0.8 * 3.2 * 4.0], [0.8 * 3.2 * 4.0, 4.0 ** 2]])   # BTC 3.2%、ETH 4.0% 日波动，相关 0.8
R9 = rng.multivariate_normal([0, 0], sig, n9)
m9 = int(eps9 * n9); R9[:m9] = rng.multivariate_normal([5, -5], 0.5 * np.eye(2), m9)   # 同一故障数据源的一簇异常观测：BTC ≈ +5%、ETH ≈ −5%
mu_r, S_r, dets = fast_mcd(R9)
mcd = MinCovDet(random_state=0).fit(R9)
cor = lambda S: S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])
print(f"    真实相关 0.800；经典样本相关 {np.corrcoef(R9.T)[0, 1]:.3f}；手写 FAST-MCD {cor(S_r):.3f}；sklearn MinCovDet（含重加权）{cor(mcd.covariance_):.3f}")
print(f"    最优起点上 C 步的协方差行列式（单调不增，{len(dets)} 步收敛）：{np.round(dets[:4], 3)} … {dets[-1]:.3f}")
d_cl = np.einsum("ij,jk,ik->i", R9 - R9.mean(0), np.linalg.inv(np.cov(R9.T)), R9 - R9.mean(0))
d_rb = mcd.mahalanobis(R9); cut = stats.chi2.ppf(0.975, 2)
print(f"    χ²₂ 的 97.5% 分位 {cut:.3f}：经典马氏距离标记 {np.sum(d_cl > cut)} 个（其中真异常 {np.sum(d_cl[:m9] > cut)} / {m9}），稳健距离标记 {np.sum(d_rb > cut)} 个（真异常 {np.sum(d_rb[:m9] > cut)} / {m9}）")
def w_minvar(S): return (S[1, 1] - S[0, 1]) / (S[0, 0] + S[1, 1] - 2 * S[0, 1])
print(f"    两资产最小方差组合中 BTC 的权重：真实 {w_minvar(sig):.3f}，经典 {w_minvar(np.cov(R9.T)):.3f}，MCD {w_minvar(mcd.covariance_):.3f}")

# ---------------------------------------------------------------
print("\n[10] 分位数回归")
def qr_lp(X, y, tau):
    """线性规划：min τ·1'u⁺ + (1−τ)·1'u⁻，s.t. Xβ + u⁺ − u⁻ = y，u± ≥ 0，β 自由。"""
    n_, p = X.shape
    c = np.r_[np.zeros(p), tau * np.ones(n_), (1 - tau) * np.ones(n_)]
    A = sparse.hstack([sparse.csr_matrix(X), sparse.eye(n_), -sparse.eye(n_)]).tocsr()
    res = optimize.linprog(c, A_eq=A, b_eq=y, bounds=[(None, None)] * p + [(0, None)] * (2 * n_), method="highs")
    return res.x[:p], res.fun
check = lambda u, t: np.sum(u * (t - (u < 0)))
x5 = np.arange(1, 6.0); y5 = np.array([3, 0, 1, 4, 12.0]); X5 = np.c_[np.ones(5), x5]
b5, f5 = qr_lp(X5, y5, 0.5)
print(f"    5 点算例 τ = 0.5：LP 解 β̂ = {b5}，检查损失 {f5:.4f}；sklearn QuantileRegressor {QuantileRegressor(quantile=0.5, alpha=0, solver='highs').fit(x5[:, None], y5).intercept_:.4f}, "
      f"{QuantileRegressor(quantile=0.5, alpha=0, solver='highs').fit(x5[:, None], y5).coef_[0]:.4f}")
ols5 = np.polyfit(x5, y5, 1)
print(f"    残差 {y5 - X5 @ b5}；OLS 线 截距 {ols5[1]:.2f} 斜率 {ols5[0]:.2f}，其检查损失 {check(y5 - X5 @ ols5[::-1], 0.5):.4f}")
# 资金费率 → 次日收益：位置–尺度模型
def sim_funding(r_, n_):
    f = np.clip(r_.gamma(1.2, 6.0, n_) - 3.0, -5, 40)         # bp / 8h：多数在 0–10，偶尔拥挤到 20+
    eps = r_.standard_t(5, n_) * np.sqrt(3 / 5)               # 标准化 t5
    return f, 0.02 * f + (2.5 + 0.10 * f) * eps
f10, r10 = sim_funding(rng, 1500); Xf = np.c_[np.ones(len(f10)), f10]
taus = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
qt = lambda t: stats.t.ppf(t, 5) * np.sqrt(3 / 5)
print(f"    资金费率（bp/8h）→ 次日收益（%），n = 1500；真实 Q_τ = (2.5 q_τ) + (0.02 + 0.10 q_τ)·f")
print("      τ      β̂₀     真值    β̂₁      真值    SE_iid   SE_核    SE_boot(B=100)")
Bb = 100; bidx = rng.integers(0, len(f10), (Bb, len(f10)))
for t in taus:
    b, _ = qr_lp(Xf, r10, t); u = r10 - Xf @ b; n_ = len(u)
    line = f"    {t:5.2f}  {b[0]:+7.3f}  {2.5 * qt(t):+7.3f}  {b[1]:+7.4f}  {0.02 + 0.10 * qt(t):+7.4f}"
    if t in (0.05, 0.25, 0.5, 0.75, 0.95):
        # Hall–Sheather 带宽 + Siddiqui 差商估计稀疏度 s(τ) = 1/f(F⁻¹(τ))
        hs = n_ ** (-1 / 3) * stats.norm.ppf(0.975) ** (2 / 3) * ((1.5 * stats.norm.pdf(stats.norm.ppf(t)) ** 2) / (2 * stats.norm.ppf(t) ** 2 + 1)) ** (1 / 3)
        spars = (np.quantile(u, t + hs) - np.quantile(u, t - hs)) / (2 * hs)
        se_iid = np.sqrt(t * (1 - t) * spars ** 2 * np.diag(np.linalg.inv(Xf.T @ Xf)))
        # Powell 核三明治：D1 = (1/n) Σ 1{|u_i| < h}/(2h) x_i x_iᵀ
        hn = (stats.norm.ppf(t + hs) - stats.norm.ppf(t - hs)) * min(u.std(), stats.iqr(u) / 1.34)
        D1 = (Xf * ((np.abs(u) < hn) / (2 * hn))[:, None]).T @ Xf / n_; D0 = Xf.T @ Xf / n_
        se_k = np.sqrt(t * (1 - t) * np.diag(np.linalg.inv(D1) @ D0 @ np.linalg.inv(D1)) / n_)
        bs = np.array([qr_lp(Xf[ii], r10[ii], t)[0] for ii in bidx])        # 配对 bootstrap：整行 (f, r) 有放回抽样
        line += f"   {se_iid[1]:.4f}   {se_k[1]:.4f}   {bs[:, 1].std(ddof=1):.4f}"
    print(line)
mc = np.array([[qr_lp(np.c_[np.ones(1500), ff], rr, t)[0][1] for t in (0.05, 0.5)] for ff, rr in (sim_funding(rng, 1500) for _ in range(100))])
print(f"    蒙特卡洛真值（100 个独立样本）：斜率的标准差 τ=0.05 {mc[:, 0].std(ddof=1):.4f}，τ=0.50 {mc[:, 1].std(ddof=1):.4f}")
print("    （iid 公式假设残差密度不随 f 变化；这里尺度随 f 增大，它忽略了高 f 处密度更低、估计更不准。）")
qrs = QuantileRegressor(quantile=0.05, alpha=0, solver="highs").fit(f10[:, None], r10)
print(f"    sklearn QuantileRegressor(τ=0.05)：截距 {qrs.intercept_:+.4f}，斜率 {qrs.coef_[0]:+.4f}（与 LP 一致）")
# 分位数交叉：小样本分别拟合
cross = 0; Rr = 200; grid = np.linspace(-3, 30, 50)
for _ in range(Rr):
    fs, rs_ = sim_funding(rng, 60); Xs = np.c_[np.ones(60), fs]
    b1, _ = qr_lp(Xs, rs_, 0.25); b2, _ = qr_lp(Xs, rs_, 0.30)
    cross += np.any(np.c_[np.ones(50), grid] @ b1 > np.c_[np.ones(50), grid] @ b2)
print(f"    分位数交叉：n = 60，τ = 0.25 与 0.30 分别拟合，在 f ∈ [−3, 30] 上出现交叉的比例 {cross / Rr:.3f}")

# ---------------------------------------------------------------
print("\n[11] 条件 VaR：GARCH(1,1)-t5 模拟的 BTC 日收益，滚动 500 天窗口，每 20 天重估")
def garch_t(r_, T, omega, a, b, nu=5):
    s2 = omega / (1 - a - b); r = np.empty(T); sig = np.empty(T)
    for t in range(T):
        sig[t] = np.sqrt(s2); r[t] = sig[t] * r_.standard_t(nu) * np.sqrt((nu - 2) / nu); s2 = omega + a * r[t] ** 2 + b * s2
    return r, sig
sd_d = 0.60 / np.sqrt(365) * 100                          # 年化 60%（365 天）→ 日 3.14%
def ewma(r, lam=0.94):
    v = np.empty(len(r)); v[0] = r[:50].var()
    for t in range(1, len(r)): v[t] = lam * v[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(v)                                      # v[t] 只用到 t−1 为止的信息
def kupiec(x, n_, p):
    pi = x / n_; l0 = (n_ - x) * np.log(1 - p) + x * np.log(p)
    l1 = (n_ - x) * np.log(1 - pi) + (x * np.log(pi) if x > 0 else 0)
    return stats.chi2.sf(-2 * (l0 - l1), 1)
def backtest(r_, tau, T=3000, W=500):
    r, sig = garch_t(r_, T, sd_d ** 2 * 0.02, 0.08, 0.90); s = ewma(r)
    q = {k: np.full(T, np.nan) for k in ["历史模拟", "正态+EWMA", "分位数回归(EWMA)", "清洗后历史模拟"]}
    for t0 in range(W, T, 20):
        win = slice(t0 - W, t0); rw, sw = r[win], s[win]
        bq, _ = qr_lp(np.c_[np.ones(W), sw], rw, tau)
        for t in range(t0, min(t0 + 20, T)):
            q["历史模拟"][t] = np.quantile(r[t - 250:t], tau)
            q["正态+EWMA"][t] = stats.norm.ppf(tau) * s[t]
            q["分位数回归(EWMA)"][t] = bq[0] + bq[1] * s[t]
            w250 = r[t - 250:t]; med, md = np.median(w250), mad(w250)      # 「清洗」：缩尾到中位数 ± 3·MAD（把极端日当成坏数据）
            q["清洗后历史模拟"][t] = np.quantile(np.clip(w250, med - 3 * md, med + 3 * md), tau)
    return r[W:], {k: v[W:] for k, v in q.items()}
for tau in [0.01, 0.05]:
    r_out, Q = backtest(rng, tau); n_ = len(r_out)
    print(f"    τ = {tau:.2f}（{n_} 个样本外日）：")
    for k, qq in Q.items():
        h = r_out < qq
        print(f"      {k:<16} 突破率 {100 * h.mean():5.2f}%（目标 {100 * tau:.0f}%），Kupiec p = {kupiec(h.sum(), n_, tau):.3f}，平均 VaR {-np.mean(qq):.2f}%")
Rb = 8; hit = np.zeros((Rb, 4))
for i in range(Rb):
    r_out, Q = backtest(rng, 0.01)
    hit[i] = [np.mean(r_out < qq) for qq in Q.values()]
print(f"    τ = 0.01 重复 {Rb} 条路径的平均突破率：" + "，".join(f"{k} {100 * v:.2f}%" for k, v in zip(Q.keys(), hit.mean(0))))
