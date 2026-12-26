"""A16 多元统计 —— 多元正态、条件分布、马氏距离、PCA、随机矩阵（Marchenko–Pastur）、因子模型与收缩、Copula 与尾部依赖。
运行：python A16_multivariate.py   （Python 3.13+，numpy、scipy；scikit-learn 用于 PCA 与 Ledoit–Wolf 对照）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf

rng = np.random.default_rng(16)

# ---------- 1. 多元正态：Cholesky 抽样与条件分布 ----------
s1, s2, rho = 0.01, 0.02, 0.5
Sigma = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
L = np.linalg.cholesky(Sigma)
X = rng.standard_normal((500_000, 2)) @ L.T
x1 = -0.03
cm = rho * s2 / s1 * x1
csd = s2 * np.sqrt(1 - rho**2)
near = X[np.abs(X[:, 0] - x1) < 0.0005, 1]
print(f"[1] Cholesky 抽样的样本协方差与 Σ 的最大差 {np.abs(np.cov(X.T) - Sigma).max():.1e}   "
      f"条件分布 X₂ | X₁ = −3%：理论均值 {cm:.4f}、sd {csd:.5f}；模拟（X₁ 落在 ±0.05% 内的 {len(near)} 个点）均值 {near.mean():.4f}、sd {near.std():.5f}")

# ---------- 2. 马氏距离：正态下 d² ~ χ²_p；厚尾时超出更多 ----------
p, n = 5, 100_000
C = 0.5 * np.ones((p, p)) + 0.5 * np.eye(p)
Ci = np.linalg.inv(C)
Z = rng.standard_normal((n, p)) @ np.linalg.cholesky(C).T
nu = 4
T = Z / np.sqrt(rng.chisquare(nu, (n, 1)) / nu) * np.sqrt((nu - 2) / nu)     # 多元 t，协方差同为 C
q99 = stats.chi2.ppf(0.99, p)
for name, Y in [("多元正态", Z), ("多元 t(4)", T)]:
    d2 = np.einsum("ij,jk,ik->i", Y, Ci, Y)
    print(f"[2] {name}（p = {p}）：d² 均值 {d2.mean():.3f}（χ²_p 均值 {p}）   超过 χ²_(p,0.99) = {q99:.2f} 的比例 {np.mean(d2 > q99):.4f}")

# ---------- 3. PCA：一个市场因子 + 两个行业因子 ----------
N, Tn = 10, 1000
B = np.c_[np.full(N, 1.0), np.r_[np.ones(5), np.zeros(5)], np.r_[np.zeros(5), np.ones(5)]] * np.array([0.01, 0.006, 0.006])
F = rng.standard_normal((Tn, 3))
R = F @ B.T + 0.008 * rng.standard_normal((Tn, N))
S = np.cov(R.T)
w, V = np.linalg.eigh(S)
w, V = w[::-1], V[:, ::-1]
pca = PCA().fit(R)
print(f"[3] 10 只资产的 PCA：解释方差比例 " + " ".join(f"{v:.3f}" for v in w[:4] / w.sum()) +
      f" …   与 sklearn 的差 {np.abs(pca.explained_variance_ - w).max():.1e}   PC1 载荷（符号统一）" +
      " ".join(f"{v:.2f}" for v in V[:, 0] * np.sign(V[:, 0].sum())))
print(f"    PC2 载荷 " + " ".join(f"{v:+.2f}" for v in V[:, 1]) + "   —— 前 5 只与后 5 只符号相反：「行业 A 对行业 B」")

# ---------- 4. 随机矩阵：纯噪声的样本相关矩阵特征值 vs Marchenko–Pastur ----------
N, Tn = 100, 250
q = N / Tn
E = rng.standard_normal((Tn, N))
ev = np.linalg.eigvalsh(np.corrcoef(E.T))
lo, hi = (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2
Rm = rng.standard_normal((Tn, 1)) * 0.6 + rng.standard_normal((Tn, N))           # 加入一个共同因子
ev2 = np.linalg.eigvalsh(np.corrcoef(Rm.T))
print(f"[4] N = {N}，T = {Tn}：纯噪声特征值范围 [{ev.min():.3f}, {ev.max():.3f}]   MP 理论 [{lo:.3f}, {hi:.3f}]   "
      f"（真实相关矩阵是单位阵，所有特征值应为 1）   加入一个因子后最大特征值 {ev2.max():.2f}，第二大 {np.sort(ev2)[-2]:.2f}")

# ---------- 5. 协方差估计与最小方差组合：样本 vs 因子模型 vs Ledoit–Wolf ----------
N = 50
beta = 0.8 + 0.4 * rng.random(N)
sig_e = 0.01 + 0.01 * rng.random(N)
Sig_true = np.outer(beta, beta) * 0.01**2 + np.diag(sig_e**2)
def minvar(S):
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()
w_opt = minvar(Sig_true)
v_opt = w_opt @ Sig_true @ w_opt
for Tn in [60, 120, 500]:
    res = {"样本协方差": [], "单因子模型": [], "Ledoit–Wolf": []}
    for _ in range(200):
        Rt = rng.standard_normal((Tn, N)) @ np.linalg.cholesky(Sig_true).T
        S = np.cov(Rt.T)
        mk = Rt.mean(axis=1)                                                       # 等权组合作为市场代理
        b_hat = (Rt - Rt.mean(0)).T @ (mk - mk.mean()) / np.sum((mk - mk.mean()) ** 2)
        e = Rt - Rt.mean(0) - np.outer(mk - mk.mean(), b_hat)
        S_f = np.outer(b_hat, b_hat) * mk.var(ddof=1) + np.diag(e.var(axis=0, ddof=1))
        S_lw = LedoitWolf().fit(Rt).covariance_
        for k, Sk in [("样本协方差", S), ("单因子模型", S_f), ("Ledoit–Wolf", S_lw)]:
            wk = minvar(Sk)
            res[k].append(np.sqrt(wk @ Sig_true @ wk / v_opt))
    print(f"[5] N = {N}，T = {Tn:>3}：最小方差组合的真实波动 / 最优波动（200 次平均）  " + "   ".join(f"{k} {np.mean(v):.3f}" for k, v in res.items()))

# ---------- 6. Copula 与尾部依赖 ----------
n = 2_000_000
rho, nu = 0.5, 4
Zc = rng.standard_normal((n, 2)) @ np.linalg.cholesky([[1, rho], [rho, 1]]).T
U_g = stats.norm.cdf(Zc)
W = np.sqrt(rng.chisquare(nu, (n, 1)) / nu)
U_t = stats.t.cdf(Zc / W, nu)
theta = 2 * (2 / np.pi * np.arcsin(rho)) / (1 - 2 / np.pi * np.arcsin(rho))         # 与相同 Kendall τ 匹配的 Clayton θ
Vg = rng.gamma(1 / theta, 1, (n, 1))
U_c = (1 + rng.exponential(1, (n, 2)) / Vg) ** (-1 / theta)
lam_t = 2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)
print(f"[6] 相同 Kendall τ = {2 / np.pi * np.arcsin(rho):.3f}：P(V < q | U < q)，q = 5% / 1% / 0.1%")
for name, U, lam in [("高斯", U_g, 0.0), (f"t(ν={nu})", U_t, lam_t), (f"Clayton(θ={theta:.2f})", U_c, 2 ** (-1 / theta))]:
    cond = [np.mean(U[U[:, 0] < qq, 1] < qq) for qq in [0.05, 0.01, 0.001]]
    tau_hat = stats.kendalltau(U[:3000, 0], U[:3000, 1]).statistic
    print(f"    {name:<16} " + "  ".join(f"{c:.3f}" for c in cond) + f"   理论下尾依赖 λ_L = {lam:.3f}   样本 Kendall τ ≈ {tau_hat:.3f}")
