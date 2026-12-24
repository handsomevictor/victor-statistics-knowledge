"""B03 正则化线性模型 —— Ridge（闭式解、SVD 收缩、有效自由度、偏差–方差）、Lasso（坐标下降、软阈值）、ElasticNet、
用交叉验证选 λ、共线性下的稳定性、稠密 vs 稀疏信号。
运行：python B03_regularization.py   （Python 3.13+，numpy、scikit-learn）
数据均为模拟，非真实数据。
"""
import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LassoCV, LinearRegression, Ridge, RidgeCV

rng = np.random.default_rng(103)


def standardize(X):
    return (X - X.mean(0)) / X.std(0)


# ---------- 1. Ridge：闭式解 vs sklearn；SVD 收缩因子与有效自由度 ----------
n, p = 100, 8
C = 0.7 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))       # AR(1) 型相关
X = standardize(rng.standard_normal((n, p)) @ np.linalg.cholesky(C).T)
beta = np.array([1.5, -1.0, 0, 0, 0.8, 0, 0, 0])
y = X @ beta + rng.standard_normal(n); y = y - y.mean()
lam = 10.0
b_ridge = np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)
b_sk = Ridge(alpha=lam, fit_intercept=False).fit(X, y).coef_
U, d, Vt = np.linalg.svd(X, full_matrices=False)
b_svd = Vt.T @ (d / (d**2 + lam) * (U.T @ y))
df = np.sum(d**2 / (d**2 + lam))
H = X @ np.linalg.solve(X.T @ X + lam * np.eye(p), X.T)
print(f"[1] Ridge λ = {lam}：闭式解与 sklearn 的最大差 {np.abs(b_ridge - b_sk).max():.1e}   与 SVD 形式的差 {np.abs(b_ridge - b_svd).max():.1e}")
print(f"    收缩因子 d²/(d²+λ)：" + " ".join(f"{v:.3f}" for v in d**2 / (d**2 + lam)) + f"   有效自由度 df = {df:.3f} = tr(H) = {np.trace(H):.3f}")

# ---------- 2. Lasso：手写坐标下降（软阈值） vs sklearn ----------
def soft(z, g):
    return np.sign(z) * np.maximum(np.abs(z) - g, 0)
def enet_cd(X, y, lam, alpha=1.0, iters=2000, tol=1e-12):
    """min (1/2n)‖y − Xβ‖² + λ[α‖β‖₁ + (1−α)/2 ‖β‖²]，X 已标准化（每列 (1/n)Σx² = 1）"""
    n, p = X.shape; b = np.zeros(p); r = y.copy()
    for _ in range(iters):
        bmax = 0
        for j in range(p):
            z = X[:, j] @ r / n + b[j]
            bj = soft(z, lam * alpha) / (1 + lam * (1 - alpha))
            r += X[:, j] * (b[j] - bj); bmax = max(bmax, abs(bj - b[j])); b[j] = bj
        if bmax < tol:
            break
    return b
lam = 0.1
b_cd = enet_cd(X, y, lam)
b_sk = Lasso(alpha=lam, fit_intercept=False, tol=1e-12, max_iter=100_000).fit(X, y).coef_
print(f"[2] Lasso λ = {lam}：手写坐标下降 " + " ".join(f"{v:+.3f}" for v in b_cd) + f"   与 sklearn 的最大差 {np.abs(b_cd - b_sk).max():.1e}")
b_en = enet_cd(X, y, lam, alpha=0.5)
b_en_sk = ElasticNet(alpha=lam, l1_ratio=0.5, fit_intercept=False, tol=1e-12, max_iter=100_000).fit(X, y).coef_
print(f"    ElasticNet α = 0.5：与 sklearn 的最大差 {np.abs(b_en - b_en_sk).max():.1e}   非零个数 Lasso {np.sum(b_cd != 0)}，EN {np.sum(b_en != 0)}")
# KKT 条件：非零系数 (1/n)x_jᵀr = λ sign(β_j)，零系数 |(1/n)x_jᵀr| ≤ λ
g = X.T @ (y - X @ b_cd) / n
print(f"    KKT：非零系数处 |(1/n)xⱼᵀr| = " + " ".join(f"{abs(v):.4f}" for v in g[b_cd != 0]) + f"（应等于 λ = {lam}）；零系数处最大 {np.abs(g[b_cd == 0]).max():.4f} ≤ λ")
lam_max = np.abs(X.T @ y).max() / n
print(f"    使全部系数为 0 的最小 λ：λ_max = max|xⱼᵀy|/n = {lam_max:.4f}   λ_max 处 Lasso 非零个数 {np.sum(enet_cd(X, y, lam_max * 1.0001) != 0)}")

# ---------- 3. 正交设计下的收缩函数 ----------
z = np.array([-3, -1, -0.3, 0.3, 1, 3.0])
print(f"[3] 正交设计，λ = 1：OLS {z}  Ridge(z/(1+λ)) {z / 2}  Lasso(软阈值) {soft(z, 1)}  最优子集(硬阈值 √2λ) {np.where(np.abs(z) > np.sqrt(2), z, 0)}")

# ---------- 4. Ridge 的偏差–方差（固定设计）：公式 vs 蒙特卡洛 ----------
sig = 1.0
for lam in [0.0, 10.0, 100.0]:
    A = np.linalg.inv(X.T @ X + lam * np.eye(p))
    bias = A @ X.T @ X @ beta - beta
    cov = sig**2 * A @ X.T @ X @ A
    bias2_th = np.mean((X @ bias) ** 2); var_th = np.trace(X @ cov @ X.T) / n
    B = np.array([A @ X.T @ (X @ beta + sig * rng.standard_normal(n)) for _ in range(20_000)])
    bias2_mc = np.mean((X @ (B.mean(0) - beta)) ** 2); var_mc = np.mean(np.var(B @ X.T, axis=0))
    print(f"[4] λ = {lam:>5}：拟合值的偏差² 理论 {bias2_th:.4f} 模拟 {bias2_mc:.4f}   方差 理论 {var_th:.4f}（= σ²·tr(H²)/n） 模拟 {var_mc:.4f}")

# ---------- 5. 交叉验证选 λ ----------
Xb = standardize(rng.standard_normal((200, 30)) @ np.linalg.cholesky(0.5 * np.eye(30) + 0.5).T)
bb = np.r_[np.array([2, -1.5, 1, 0.8, -0.6]), np.zeros(25)]
yb = Xb @ bb + 2 * rng.standard_normal(200)
cv = LassoCV(cv=10, random_state=0).fit(Xb, yb)
mse = cv.mse_path_.mean(1); se = cv.mse_path_.std(1) / np.sqrt(10)
k = np.argmin(mse); lam_1se = cv.alphas_[np.where(mse <= mse[k] + se[k])[0][0]]
rc = RidgeCV(alphas=np.logspace(-2, 4, 60)).fit(Xb, yb)
print(f"[5] n = 200, p = 30（5 个真非零，等相关 0.5）：LassoCV λ_min = {cv.alpha_:.4f}（非零 {np.sum(cv.coef_ != 0)} 个）   "
      f"1-SE λ = {lam_1se:.4f}（非零 {np.sum(Lasso(alpha=lam_1se).fit(Xb, yb).coef_ != 0)} 个）   RidgeCV（留一误差）λ = {rc.alpha_:.2f}")

# ---------- 6. 共线性：OLS vs Ridge 的系数稳定性；Lasso vs EN 的分组效应 ----------
rho = 0.95
est = {"OLS": [], "Ridge(λ=20)": [], "Lasso(λ=0.5)": [], "EN(λ=0.5, α=0.5)": []}
for _ in range(2000):
    z1 = rng.standard_normal(100); z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(100)
    Xc = standardize(np.c_[z1, z2]); yc = Xc @ np.array([1.0, 1.0]) + 2 * rng.standard_normal(100); yc -= yc.mean()
    est["OLS"].append(np.linalg.lstsq(Xc, yc, rcond=None)[0])
    est["Ridge(λ=20)"].append(np.linalg.solve(Xc.T @ Xc + 20 * np.eye(2), Xc.T @ yc))
    est["Lasso(λ=0.5)"].append(enet_cd(Xc, yc, 0.5))
    est["EN(λ=0.5, α=0.5)"].append(enet_cd(Xc, yc, 0.5, 0.5))
print(f"[6] 两个高度相关（ρ = {rho}）的预测变量，真系数 (1, 1)，2000 次模拟：")
for k_, v in est.items():
    v = np.array(v)
    print(f"    {k_:<17} 均值 ({v[:, 0].mean():.3f}, {v[:, 1].mean():.3f})   标准差 ({v[:, 0].std():.3f}, {v[:, 1].std():.3f})   "
          f"β₁ + β₂ 标准差 {v.sum(1).std():.3f}   有一个系数恰为 0 的比例 {np.mean(np.any(v == 0, axis=1)):.3f}")

# ---------- 7. 稠密 vs 稀疏信号：OLS、Ridge、Lasso 的样本外 R² ----------
n7, p7 = 100, 80
for kind in ["稀疏（5 个大系数）", "稠密（80 个小系数）"]:
    r2 = {"OLS": [], "Ridge": [], "Lasso": []}
    for _ in range(30):
        b7 = np.r_[np.full(5, 1.0), np.zeros(p7 - 5)] if kind.startswith("稀疏") else rng.standard_normal(p7) * np.sqrt(5 / p7)
        Xtr, Xte = rng.standard_normal((n7, p7)), rng.standard_normal((2000, p7))
        ytr = Xtr @ b7 + 2 * rng.standard_normal(n7); yte = Xte @ b7 + 2 * rng.standard_normal(2000)
        for name, m in [("OLS", LinearRegression()), ("Ridge", RidgeCV(alphas=np.logspace(-2, 4, 40))), ("Lasso", LassoCV(cv=5, alphas=40))]:
            pred = m.fit(Xtr, ytr).predict(Xte)
            r2[name].append(1 - np.mean((yte - pred) ** 2) / np.var(yte))
    print(f"[7] {kind}，n = {n7}，p = {p7}，信噪比 5/4：样本外 R² " + "   ".join(f"{k_} {np.mean(v):+.3f}" for k_, v in r2.items()) + f"   （理论上限 {5 / 9:.3f}）")
