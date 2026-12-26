"""A14 时间序列 I —— 平稳性、ACF/PACF、AR/MA/ARMA、模型选择、Ljung–Box、单位根检验、伪回归、预测。
运行：python A14_time_series_1.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(14)


def acf(x, K):
    x = np.asarray(x) - np.mean(x)
    g0 = x @ x
    return np.array([x[: len(x) - k] @ x[k:] / g0 for k in range(K + 1)])


def pacf_from_acf(r, K):
    """Durbin–Levinson 递推：由自相关得到偏自相关 φ_kk。"""
    phi = np.zeros((K + 1, K + 1)); out = [1.0]
    for k in range(1, K + 1):
        num = r[k] - sum(phi[k - 1, j] * r[k - j] for j in range(1, k))
        den = 1 - sum(phi[k - 1, j] * r[j] for j in range(1, k))
        phi[k, k] = num / den
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out.append(phi[k, k])
    return np.array(out)


def simulate_arma(phi, theta, n, burn=500, sigma=1.0):
    p, q = len(phi), len(theta)
    e = sigma * rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    for t in range(n + burn):
        x[t] = e[t] + sum(phi[i] * x[t - 1 - i] for i in range(p) if t - 1 - i >= 0) \
                    + sum(theta[j] * e[t - 1 - j] for j in range(q) if t - 1 - j >= 0)
    return x[burn:]


def fit_ar_ols(x, p):
    """AR(p) 带常数的 OLS；返回系数、残差、AIC、BIC（用同一有效样本 n − pmax 以便比较时另行处理）。"""
    y = x[p:]
    X = np.column_stack([np.ones(len(y))] + [x[p - i - 1: len(x) - i - 1] for i in range(p)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    return b, e


# ---------- 1. 平稳 vs 非平稳：方差随时间 ----------
paths_ar = np.array([simulate_arma([0.9], [], 400, burn=0) for _ in range(2000)])
paths_rw = np.cumsum(rng.standard_normal((2000, 400)), axis=1)
print(f"[1] 2000 条路径在 t = 50/400 的横截面方差：AR(1) φ=0.9：{paths_ar[:, 49].var():.2f} / {paths_ar[:, 399].var():.2f}"
      f"（平稳方差 1/(1−0.81) = {1 / (1 - 0.81):.2f}）   随机游走：{paths_rw[:, 49].var():.1f} / {paths_rw[:, 399].var():.1f}（理论 t·σ²）")

# ---------- 2. ACF / PACF：AR(2) 与 MA(1) ----------
n = 2000
x_ar2 = simulate_arma([0.5, 0.3], [], n)
x_ma1 = simulate_arma([], [0.6], n)
r_ar2, r_ma1 = acf(x_ar2, 5), acf(x_ma1, 5)
# AR(2) 理论 ACF：Yule–Walker 递推 ρ1 = φ1/(1−φ2)，ρk = φ1 ρ_{k−1} + φ2 ρ_{k−2}
rho = [1, 0.5 / (1 - 0.3)]
for k in range(2, 6):
    rho.append(0.5 * rho[-1] + 0.3 * rho[-2])
print("[2] AR(2) φ = (0.5, 0.3)：样本 ACF " + " ".join(f"{v:.3f}" for v in r_ar2[1:]) + "   理论 " + " ".join(f"{v:.3f}" for v in rho[1:]))
print("    AR(2) 样本 PACF " + " ".join(f"{v:+.3f}" for v in pacf_from_acf(r_ar2, 5)[1:]) + f"   （第 2 阶后截尾；±1.96/√n = ±{1.96 / np.sqrt(n):.3f}）")
print(f"    MA(1) θ = 0.6：样本 ACF " + " ".join(f"{v:+.3f}" for v in r_ma1[1:]) + f"   理论 ρ1 = θ/(1+θ²) = {0.6 / 1.36:.3f}，k ≥ 2 为 0")

# ---------- 3. 阶数选择：AIC / BIC ----------
n = 500
x = simulate_arma([0.5, 0.3], [], n)
pmax = 8
res = []
for p in range(pmax + 1):
    xx = x[pmax - p:]                                   # 所有模型使用同一组因变量 x[pmax:]
    b, e = fit_ar_ols(xx, p)
    m = len(e); s2 = e @ e / m
    ll = -0.5 * m * (np.log(2 * np.pi * s2) + 1)
    res.append((p, -2 * ll + 2 * (p + 2), -2 * ll + np.log(m) * (p + 2), b))
best_aic = min(res, key=lambda r: r[1]); best_bic = min(res, key=lambda r: r[2])
print(f"[3] 真实 AR(2)，n = {n}：AIC 选 p = {best_aic[0]}，BIC 选 p = {best_bic[0]}   AR(2) 的 OLS 系数 " +
      ", ".join(f"{v:.3f}" for v in res[2][3][1:]) + f"   AIC: " + " ".join(f"{r[1]:.1f}" for r in res))

# ---------- 4. MA(1) 的条件平方和估计；可逆性 ----------
x = simulate_arma([], [0.6], 1000)
def css(theta):
    e = np.zeros_like(x)
    for t in range(len(x)):
        e[t] = x[t] - theta * (e[t - 1] if t > 0 else 0)
    return e @ e
th_hat = optimize.minimize_scalar(css, bounds=(-0.99, 0.99), method="bounded").x
print(f"[4] MA(1) θ = 0.6 的 CSS 估计 θ̂ = {th_hat:.4f}   θ 与 1/θ 给出相同的 ACF：θ/(1+θ²) = {0.6 / 1.36:.4f} = {(1 / 0.6) / (1 + 1 / 0.36):.4f}（只有 |θ| < 1 的那个可逆）")

# ---------- 5. Ljung–Box 检验 ----------
def ljung_box(e, m):
    n = len(e); r = acf(e, m)
    Q = n * (n + 2) * np.sum(r[1:] ** 2 / (n - np.arange(1, m + 1)))
    return Q, stats.chi2.sf(Q, m)
x = simulate_arma([0.5, 0.3], [], 500)
_, e1 = fit_ar_ols(x, 1)
_, e2 = fit_ar_ols(x, 2)
for name, e, dof in [("AR(1) 残差", e1, 10 - 1), ("AR(2) 残差", e2, 10 - 2)]:
    Q, _ = ljung_box(e, 10)
    print(f"[5] Ljung–Box（m = 10）{name}：Q = {Q:.2f}   p = {stats.chi2.sf(Q, dof):.4f}（自由度 m − p = {dof}）")

# ---------- 6. Dickey–Fuller 分布：单位根下 t 统计量不是正态 ----------
def df_t(y):
    dy, ylag = np.diff(y), y[:-1]
    X = np.c_[np.ones(len(dy)), ylag]
    b, *_ = np.linalg.lstsq(X, dy, rcond=None)
    e = dy - X @ b
    s2 = e @ e / (len(dy) - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return b[1] / se
n, reps = 250, 20_000
tdf = np.array([df_t(np.cumsum(rng.standard_normal(n))) for _ in range(reps)])
q = np.quantile(tdf, [0.01, 0.05, 0.10])
print(f"[6] 单位根下 DF t 统计量（带常数，n = {n}）：分位数 1%/5%/10% = {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}"
      f"（渐近 −3.43 / −2.86 / −2.57）   均值 {tdf.mean():.3f}   用正态临界值 −1.645 的拒绝率 {np.mean(tdf < -1.645):.3f}")

# ---------- 7. DF 检验的功效：近单位根很难与单位根区分 ----------
for phi in [0.99, 0.95, 0.9, 0.8]:
    rej = np.mean([df_t(simulate_arma([phi], [], 250)) < -2.86 for _ in range(2000)])
    print(f"[7] φ = {phi}，n = 250：DF 检验在 5% 水平拒绝单位根的比例（功效）{rej:.3f}   半衰期 ln 0.5/ln φ = {np.log(0.5) / np.log(phi):.1f} 期")

# ---------- 8. 伪回归：两个独立随机游走 ----------
rej_lvl, rej_dif, r2s = 0, 0, []
for _ in range(5000):
    a, b = np.cumsum(rng.standard_normal((2, 250)), axis=1)
    for yy, xx, key in [(a, b, "lvl"), (np.diff(a), np.diff(b), "dif")]:
        X = np.c_[np.ones(len(xx)), xx]
        beta = np.linalg.lstsq(X, yy, rcond=None)[0]
        e = yy - X @ beta
        se = np.sqrt(e @ e / (len(yy) - 2) * np.linalg.inv(X.T @ X)[1, 1])
        if abs(beta[1] / se) > 1.96:
            if key == "lvl": rej_lvl += 1
            else: rej_dif += 1
        if key == "lvl": r2s.append(1 - e @ e / np.sum((yy - yy.mean()) ** 2))
print(f"[8] 两个独立随机游走（n = 250）：水平回归 |t| > 1.96 的比例 {rej_lvl / 5000:.3f}，R² 中位数 {np.median(r2s):.3f}   差分后回归 {rej_dif / 5000:.3f}")

# ---------- 9. 预测：AR(1) 与随机游走的预测区间 ----------
phi, s = 0.9, 1.0
for h in [1, 5, 20, 100]:
    v_ar = s**2 * (1 - phi ** (2 * h)) / (1 - phi**2)
    print(f"[9] h = {h:>3}：AR(1) φ = 0.9 预测误差方差 {v_ar:.3f}（→ 平稳方差 {1 / (1 - phi**2):.3f}）   随机游走 {h * s**2:.0f}")
