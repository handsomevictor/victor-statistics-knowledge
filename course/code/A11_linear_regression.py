"""A11 线性回归 —— OLS、投影几何、高斯–马尔可夫、推断、诊断、多重共线性、异方差稳健标准误。
运行：python A11_linear_regression.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(11)


def ols(X, y):
    """返回系数、经典标准误、残差、帽子矩阵对角线。X 需已包含常数列。"""
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    s2 = e @ e / (n - p)
    se = np.sqrt(np.diag(s2 * XtX_inv))
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    return beta, se, e, h, s2, XtX_inv


# ---------- 1. CAPM 回归：r_i = α + β r_m + ε ----------
n = 250
rm = 0.012 * rng.standard_normal(n)
ri = 0.0002 + 1.2 * rm + 0.015 * rng.standard_normal(n)
X = np.c_[np.ones(n), rm]
beta, se, e, h, s2, _ = ols(X, ri)
tval = beta / se
r2 = 1 - e @ e / np.sum((ri - ri.mean()) ** 2)
lst = np.linalg.lstsq(X, ri, rcond=None)[0]
print(f"[1] CAPM：α̂ = {beta[0] * 1e4:.2f} bp（SE {se[0] * 1e4:.2f}，t = {tval[0]:.2f}）   β̂ = {beta[1]:.4f}（SE {se[1]:.4f}，t = {tval[1]:.1f}）"
      f"   R² = {r2:.3f}   与 lstsq 差 {np.max(np.abs(lst - beta)):.1e}")

# ---------- 2. 帽子矩阵：对称、幂等、迹 = p，残差与 X 正交 ----------
H = X @ np.linalg.inv(X.T @ X) @ X.T
print(f"[2] ‖H − Hᵀ‖ = {np.abs(H - H.T).max():.1e}   ‖H² − H‖ = {np.abs(H @ H - H).max():.1e}   tr(H) = {np.trace(H):.6f}   "
      f"‖Xᵀe‖ = {np.abs(X.T @ e).max():.1e}   平均杠杆 {h.mean():.4f} = p/n = {2 / n:.4f}")

# ---------- 3. 高斯–马尔可夫：OLS vs 另一个线性无偏估计（两端点斜率） ----------
x = np.linspace(-1, 1, 20)
Xg = np.c_[np.ones(20), x]
b_ols, b_end = [], []
for _ in range(50_000):
    y = 0.5 + 2.0 * x + rng.standard_normal(20)
    b_ols.append(np.linalg.lstsq(Xg, y, rcond=None)[0][1])
    b_end.append((y[-1] - y[0]) / (x[-1] - x[0]))
print(f"[3] 斜率估计（真值 2）：OLS 均值 {np.mean(b_ols):.4f} 方差 {np.var(b_ols):.5f}（理论 σ²/Σ(x−x̄)² = {1 / np.sum((x - x.mean()) ** 2):.5f}）   "
      f"端点法 均值 {np.mean(b_end):.4f} 方差 {np.var(b_end):.5f}（理论 2/2² = 0.5）")

# ---------- 4. 多重共线性：VIF 与标准误膨胀 ----------
n = 200
for rho in [0.0, 0.9, 0.99]:
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    y = 1.0 * z1 + 1.0 * z2 + rng.standard_normal(n)
    Xc = np.c_[np.ones(n), z1, z2]
    b, s, *_ = ols(Xc, y)
    r2_12 = np.corrcoef(z1, z2)[0, 1] ** 2
    print(f"[4] ρ = {rho:<4}：β̂ = ({b[1]:+.3f}, {b[2]:+.3f})   SE = ({s[1]:.3f}, {s[2]:.3f})   VIF = 1/(1 − r²) = {1 / (1 - r2_12):.1f}   "
          f"β̂₁ + β̂₂ = {b[1] + b[2]:.3f}")

# ---------- 5. 异方差：经典 / HC0 / HC3 标准误的区间覆盖率 ----------
n, reps = 100, 5000
hit = {"经典": 0, "HC0": 0, "HC3": 0}
for _ in range(reps):
    x = rng.standard_normal(n)
    y = 1.0 + 0.5 * x + np.exp(0.8 * x) * rng.standard_normal(n) * 0.5   # 波动随 x 增大
    Xh = np.c_[np.ones(n), x]
    b, s, e, h, _, XtX_inv = ols(Xh, y)
    meat0 = (Xh * e[:, None] ** 2).T @ Xh
    meat3 = (Xh * (e / (1 - h))[:, None] ** 2).T @ Xh
    se0 = np.sqrt(np.diag(XtX_inv @ meat0 @ XtX_inv))[1]
    se3 = np.sqrt(np.diag(XtX_inv @ meat3 @ XtX_inv))[1]
    tq = stats.t.ppf(0.975, n - 2)
    for k, sd in [("经典", s[1]), ("HC0", se0), ("HC3", se3)]:
        hit[k] += abs(b[1] - 0.5) <= tq * sd
print("[5] 异方差（σ ∝ e^{0.8x}），斜率 95% 区间覆盖率：" + "   ".join(f"{k} {v / reps:.3f}" for k, v in hit.items()))

# ---------- 6. Frisch–Waugh–Lovell：多元回归系数 = 剔除其他变量后的简单回归 ----------
n = 300
mkt = rng.standard_normal(n)
smb = 0.3 * mkt + rng.standard_normal(n)
y = 0.8 * mkt + 0.4 * smb + rng.standard_normal(n)
Xf = np.c_[np.ones(n), mkt, smb]
b_full = ols(Xf, y)[0]
Z = np.c_[np.ones(n), mkt]
res_smb = smb - Z @ np.linalg.lstsq(Z, smb, rcond=None)[0]
res_y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
print(f"[6] FWL：多元回归中 SMB 的系数 {b_full[2]:.6f}   残差对残差回归 {res_smb @ res_y / (res_smb @ res_smb):.6f}")

# ---------- 7. R² 随无关变量增加而上升；调整 R² 与样本外 R² ----------
n = 100
x_true = rng.standard_normal(n)
y = 0.3 * x_true + rng.standard_normal(n)
x_te = rng.standard_normal(1000)
y_te = 0.3 * x_te + rng.standard_normal(1000)
junk = rng.standard_normal((n, 60))
junk_te = rng.standard_normal((1000, 60))
for k in [0, 10, 30, 60]:
    Xk = np.c_[np.ones(n), x_true, junk[:, :k]]
    b, _, e, *_ = ols(Xk, y)
    p = Xk.shape[1]
    r2 = 1 - e @ e / np.sum((y - y.mean()) ** 2)
    adj = 1 - (1 - r2) * (n - 1) / (n - p)
    pred = np.c_[np.ones(1000), x_te, junk_te[:, :k]] @ b
    oos = 1 - np.sum((y_te - pred) ** 2) / np.sum((y_te - y_te.mean()) ** 2)
    print(f"[7] 无关变量 {k:>2} 个：R² = {r2:.3f}   调整 R² = {adj:+.3f}   样本外 R² = {oos:+.3f}")

# ---------- 8. 杠杆与 Cook 距离：一个远离中心的异常点 ----------
n = 30
x = rng.standard_normal(n)
y = 1 + 0.5 * x + 0.5 * rng.standard_normal(n)
x[-1], y[-1] = 4.0, -1.0                                # 高杠杆且偏离趋势
Xo = np.c_[np.ones(n), x]
b, _, e, h, s2, _ = ols(Xo, y)
cook = e**2 / (2 * s2) * h / (1 - h) ** 2
b_wo = ols(Xo[:-1], y[:-1])[0]
print(f"[8] 异常点：杠杆 h = {h[-1]:.3f}（平均 {2 / n:.3f}）   Cook 距离 = {cook[-1]:.2f}（其余最大 {cook[:-1].max():.2f}）   "
      f"斜率 含 {b[1]:.3f} / 去掉 {b_wo[1]:.3f}")
