"""Z2 公式速查表 —— 贯穿全课的六类公式结构的数值验证（numpy 手写 vs scipy / sklearn）：
收缩（精度加权平均）、得分 = 残差 × 特征、二次型（马氏距离）、偏差–方差（集成的方差）、
N 个正态的最大值、序列相关下的有效样本量。
运行：python Z2_formula_check.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟。
"""
import numpy as np
from scipy import integrate, optimize, stats
from scipy.spatial.distance import mahalanobis
from sklearn.linear_model import LogisticRegression, Ridge

rng = np.random.default_rng(202)

# ---------- 1. 收缩：岭回归 = 高斯先验下的后验均值 = 精度加权平均 ----------
print("[1] 收缩：岭回归、贝叶斯后验均值与精度加权平均")
n, p, sig, tau = 40, 5, 1.0, 0.5
X = rng.normal(size=(n, p)); beta = rng.normal(0, tau, p); y = X @ beta + sig * rng.normal(size=n)
lam = sig**2 / tau**2                                                             # λ = σ²/τ²
b_ridge = np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)                     # 闭式解
b_sk = Ridge(alpha=lam, fit_intercept=False).fit(X, y).coef_
S_post = np.linalg.inv(X.T @ X / sig**2 + np.eye(p) / tau**2); b_bayes = S_post @ X.T @ y / sig**2   # 后验均值
print(f"    岭回归闭式解 vs sklearn Ridge 最大差 {np.max(np.abs(b_ridge - b_sk)):.1e}；vs 后验均值 {np.max(np.abs(b_ridge - b_bayes)):.1e}")
xbar, m = 1.3, 10                                                                 # 一维：m 个观测的均值，先验 N(0, τ²)
w = (m / sig**2) / (m / sig**2 + 1 / tau**2)
post = integrate.quad(lambda t: t * stats.norm.pdf(t, 0, tau) * stats.norm.pdf(xbar, t, sig / np.sqrt(m)), -10, 10)[0] / \
       integrate.quad(lambda t: stats.norm.pdf(t, 0, tau) * stats.norm.pdf(xbar, t, sig / np.sqrt(m)), -10, 10)[0]
print(f"    一维：精度加权 w·x̄ = {w * xbar:.6f}（w = {w:.4f}），数值积分的后验均值 {post:.6f}")

# ---------- 2. 得分 = 残差 × 特征（典则连接的 GLM、逻辑回归、softmax） ----------
print("[2] 对数似然的梯度：Σ (y − μ) x")
X = np.c_[np.ones(200), rng.normal(size=(200, 2))]; b0 = np.array([0.3, -1.0, 0.8])
yb = rng.binomial(1, 1 / (1 + np.exp(-X @ b0))); yp = rng.poisson(np.exp(0.5 * X @ b0))
ll_b = lambda b: np.sum(yb * (X @ b) - np.logaddexp(0, X @ b)); ll_p = lambda b: np.sum(yp * (X @ b) - np.exp(X @ b))
b = np.array([0.1, -0.5, 0.4])
for name, ll, g in [("伯努利（逻辑回归）", ll_b, X.T @ (yb - 1 / (1 + np.exp(-X @ b)))), ("泊松", ll_p, X.T @ (yp - np.exp(X @ b)))]:
    print(f"    {name}：解析梯度 {np.round(g, 4)}，有限差分 {np.round(optimize.approx_fprime(b, ll, 1e-6), 4)}")
lr = LogisticRegression(C=1e6, max_iter=5000, tol=1e-10).fit(X[:, 1:], yb); bh = np.r_[lr.intercept_, lr.coef_[0]]
print(f"    sklearn 逻辑回归的解处梯度的最大绝对值：{np.max(np.abs(X.T @ (yb - 1 / (1 + np.exp(-X @ bh))))):.1e}（得分方程 = 0）")
z = rng.normal(size=4); yk = np.eye(4)[2]; sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print(f"    softmax 交叉熵对 logits 的梯度 p − y：{np.round(sm(z) - yk, 4)}，有限差分 {np.round(optimize.approx_fprime(z, lambda z: -np.log(sm(z)[2]), 1e-7), 4)}")

# ---------- 3. 二次型：马氏距离与多元正态对数密度 ----------
print("[3] 二次型 (x − μ)ᵀ Σ⁻¹ (x − μ)")
A = rng.normal(size=(3, 3)); Sig = A @ A.T + np.eye(3); mu = rng.normal(size=3); x = rng.normal(size=3)
d2 = (x - mu) @ np.linalg.solve(Sig, x - mu)
lp = -0.5 * (d2 + np.linalg.slogdet(Sig)[1] + 3 * np.log(2 * np.pi))
print(f"    马氏距离²：手写 {d2:.6f}，scipy {mahalanobis(x, mu, np.linalg.inv(Sig))**2:.6f}；对数密度：手写 {lp:.6f}，scipy {stats.multivariate_normal(mu, Sig).logpdf(x):.6f}")
Z = rng.multivariate_normal(mu, Sig, 200000); D2 = np.einsum("ij,ij->i", Z - mu, np.linalg.solve(Sig, (Z - mu).T).T)
print(f"    马氏距离² 服从 χ²₃：模拟均值 {D2.mean():.3f}（理论 3），P(D² > 7.815) = {np.mean(D2 > 7.815):.4f}（理论 0.05）")

# ---------- 4. 偏差–方差：B 个相关系数为 ρ 的模型平均 ----------
print("[4] 集成的方差 ρσ² + (1 − ρ)σ²/B")
sig2, rho = 1.0, 0.3
for B in [1, 5, 50]:
    C = sig2 * (rho * np.ones((B, B)) + (1 - rho) * np.eye(B)); P = rng.multivariate_normal(np.zeros(B), C, 100000).mean(1)
    print(f"    B = {B:2d}：模拟 {P.var():.4f}，公式 {rho * sig2 + (1 - rho) * sig2 / B:.4f}")

# ---------- 5. N 个独立标准正态的最大值的期望 ----------
print("[5] E[max Z₁..Z_N]：精确积分、近似 (1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(Ne))、上界 √(2 ln N)、模拟")
g = 0.5772156649
for N in [10, 100, 1000]:
    ex = integrate.quad(lambda t: t * N * stats.norm.pdf(t) * stats.norm.cdf(t) ** (N - 1), -10, 10)[0]
    ap = (1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * np.e))
    mc = rng.normal(size=(20000, N)).max(1).mean()
    print(f"    N = {N:4d}：精确 {ex:.4f}，近似 {ap:.4f}，√(2 ln N) {np.sqrt(2 * np.log(N)):.4f}，模拟 {mc:.4f}")

# ---------- 6. 序列相关下样本均值的方差：AR(1) ----------
print("[6] AR(1) 的样本均值方差 ≈ (σ²/n)·(1 + ρ)/(1 − ρ)（σ² 为边际方差）")
n = 500
for rho in [0.0, 0.5, 0.9]:
    e = rng.normal(size=(4000, n + 200)); x = np.zeros_like(e)
    for t in range(1, n + 200):
        x[:, t] = rho * x[:, t - 1] + np.sqrt(1 - rho**2) * e[:, t]                # 边际方差为 1
    print(f"    ρ = {rho}：n·Var(x̄) 模拟 {n * x[:, 200:].mean(1).var():.3f}，公式 {(1 + rho) / (1 - rho):.3f}；有效样本量 ≈ {n * (1 - rho) / (1 + rho):.0f}")
