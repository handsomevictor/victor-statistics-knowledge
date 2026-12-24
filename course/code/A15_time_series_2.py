"""A15 时间序列 II —— 波动率聚集、ARCH/GARCH（MLE、预测、VaR 回测）、协整（Engle–Granger、误差修正）、VAR。
运行：python A15_time_series_2.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(15)


def acf(x, K):
    x = np.asarray(x) - np.mean(x)
    return np.array([x[: len(x) - k] @ x[k:] / (x @ x) for k in range(K + 1)])


def garch_sim(n, omega, alpha, beta, burn=1000, dist="normal"):
    z = rng.standard_normal(n + burn) if dist == "normal" else rng.standard_t(6, n + burn) / np.sqrt(6 / 4)
    s2 = np.empty(n + burn); r = np.empty(n + burn)
    s2[0] = omega / (1 - alpha - beta)
    for t in range(n + burn):
        if t > 0:
            s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * z[t]
    return r[burn:], np.sqrt(s2[burn:])


def garch_filter(r, omega, alpha, beta):
    s2 = np.empty_like(r); s2[0] = r.var()
    for t in range(1, len(r)):
        s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
    return s2


def garch_nll(params, r):
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
        return 1e10
    s2 = garch_filter(r, omega, alpha, beta)
    return 0.5 * np.sum(np.log(2 * np.pi * s2) + r**2 / s2)


# ---------- 1. 典型事实：收益几乎不相关，平方收益高度相关，厚尾 ----------
om, al, be = 2e-6, 0.08, 0.90                                  # 无条件日方差 ω/(1−α−β) = 1e-4（日波动 1%）
r, sig = garch_sim(20_000, om, al, be)
k_th = 3 * (1 - (al + be) ** 2) / (1 - (al + be) ** 2 - 2 * al**2)
iid = 0.01 * rng.standard_normal(20_000)
print(f"[1] GARCH(1,1) ω={om}, α={al}, β={be}：收益 ACF(1..3) " + " ".join(f"{v:+.3f}" for v in acf(r, 3)[1:]) +
      "   r² 的 ACF(1..3) " + " ".join(f"{v:.3f}" for v in acf(r**2, 3)[1:]) +
      f"   峰度 {stats.kurtosis(r, fisher=False):.2f}（理论 {k_th:.2f}）   日波动 {r.std():.4f}（理论 {np.sqrt(om / (1 - al - be)):.4f}）")
print(f"    同方差 iid 对照：r² 的 ACF(1) {acf(iid**2, 1)[1]:+.3f}   峰度 {stats.kurtosis(iid, fisher=False):.2f}")

# ---------- 2. ARCH–LM 检验（Engle 1982） ----------
def arch_lm(x, q=5):
    y = x[q:] ** 2
    X = np.column_stack([np.ones(len(y))] + [x[q - i - 1: len(x) - i - 1] ** 2 for i in range(q)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    r2 = 1 - e @ e / np.sum((y - y.mean()) ** 2)
    return len(y) * r2, stats.chi2.sf(len(y) * r2, q)
for name, x in [("GARCH 收益", r[:2000]), ("iid 正态", iid[:2000])]:
    LM, p = arch_lm(x)
    print(f"[2] ARCH-LM（q = 5，n = 2000）{name}：LM = nR² = {LM:.1f}   p = {p:.2e}")

# ---------- 3. GARCH 的最大似然估计 ----------
x = r[:3000]
res = optimize.minimize(garch_nll, x0=[x.var() * 0.05, 0.05, 0.9], args=(x,), method="Nelder-Mead",
                        options={"xatol": 1e-10, "fatol": 1e-8, "maxiter": 20_000})
o_h, a_h, b_h = res.x
print(f"[3] MLE（n = 3000）：ω̂ = {o_h:.2e}  α̂ = {a_h:.4f}  β̂ = {b_h:.4f}   持续性 α̂+β̂ = {a_h + b_h:.4f}（真值 {al + be}）   "
      f"半衰期 ln0.5/ln(α+β) = {np.log(0.5) / np.log(a_h + b_h):.1f} 天（真值 {np.log(0.5) / np.log(al + be):.1f}）")

# ---------- 4. 波动率预测：均值回归到长期水平 ----------
s2_bar = om / (1 - al - be)
s2_next = 4e-4                                                   # 当前预测日方差：2% 日波动（高波动期）
fc = {h: np.sqrt(s2_bar + (al + be) ** (h - 1) * (s2_next - s2_bar)) for h in [1, 10, 50, 250]}
print("[4] 当前日波动 2%、长期 1%，σ_(T+h) 预测：" + "   ".join(f"h={h}: {v:.4f}" for h, v in fc.items()))
print(f"    未来 21 天累计方差 → 月波动 {np.sqrt(sum(s2_bar + (al + be) ** (h - 1) * (s2_next - s2_bar) for h in range(1, 22))):.4f}"
      f"（若用 √21 × 当前 2%：{np.sqrt(21) * 0.02:.4f}；若用长期 1%：{np.sqrt(21) * 0.01:.4f}）")

# ---------- 5. VaR 回测：恒定波动 vs GARCH ----------
x = r[3000:8000]
s2_f = garch_filter(np.r_[r[:3000], x], om, al, be)[3000:]       # 用真实参数的一步预测方差
z99 = stats.norm.ppf(0.01)
viol_c = x < z99 * x.std()
viol_g = x < z99 * np.sqrt(s2_f)
def cluster(v):                                                  # 违约之后第二天又违约的条件频率
    return np.mean(v[1:][v[:-1]]) if v[:-1].sum() else np.nan
print(f"[5] 99% VaR 回测（5000 天）：恒定波动 违约率 {viol_c.mean():.4f}，违约后次日再违约 {cluster(viol_c):.3f}   "
      f"GARCH 违约率 {viol_g.mean():.4f}，次日再违约 {cluster(viol_g):.3f}（独立时应 ≈ 0.01）")

# ---------- 6. EWMA（RiskMetrics，λ = 0.94）= ω = 0 的 IGARCH ----------
lam = 0.94
s2_e = np.empty_like(x); s2_e[0] = x[:50].var()
for t in range(1, len(x)):
    s2_e[t] = lam * s2_e[t - 1] + (1 - lam) * x[t - 1] ** 2
print(f"[6] EWMA λ = 0.94：99% VaR 违约率 {np.mean(x < z99 * np.sqrt(s2_e)):.4f}   与 GARCH 方差预测的相关 {np.corrcoef(s2_e, s2_f)[0, 1]:.3f}")

# ---------- 7. 协整：Engle–Granger 两步法 ----------
def adf_t(e):
    de, el = np.diff(e), e[:-1]
    X = np.c_[np.ones(len(de)), el]
    b = np.linalg.lstsq(X, de, rcond=None)[0]
    u = de - X @ b
    se = np.sqrt(u @ u / (len(de) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    return b[1] / se
def eg_stat(y, x):
    X = np.c_[np.ones(len(x)), x]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return adf_t(y - X @ b), b
n = 500
px = np.cumsum(rng.standard_normal(n))
spread = np.zeros(n)
for t in range(1, n):
    spread[t] = 0.9 * spread[t - 1] + rng.standard_normal()
py = 2.0 + 1.5 * px + spread
t_eg, b_eg = eg_stat(py, px)
null = np.array([eg_stat(np.cumsum(rng.standard_normal(n)), np.cumsum(rng.standard_normal(n)))[0] for _ in range(5000)])
print(f"[7] 协整对（β = 1.5，价差 AR(1) φ = 0.9）：β̂ = {b_eg[1]:.4f}   EG 统计量 {t_eg:.2f}   "
      f"零分布（两个独立随机游走）5% 分位数 {np.quantile(null, 0.05):.2f}（DF 单变量为 −2.86，EG 渐近约 −3.34）")
print(f"    若误用 DF 临界值 −2.86：独立随机游走被判为协整的比例 {np.mean(null < -2.86):.3f}")

# ---------- 8. 误差修正模型 ----------
dy, dx = np.diff(py), np.diff(px)
ect = (py - b_eg[0] - b_eg[1] * px)[:-1]
X = np.c_[np.ones(n - 1), ect, dx]
g = np.linalg.lstsq(X, dy, rcond=None)[0]
print(f"[8] ECM：Δy_t = c + γ·(y − β̂x)_(t−1) + δ·Δx_t：γ̂ = {g[1]:.4f}（真值 φ − 1 = −0.1）   δ̂ = {g[2]:.4f}（真值 1.5）   "
      f"价差半衰期 ln0.5/ln(1+γ̂) = {np.log(0.5) / np.log(1 + g[1]):.1f} 期")

# ---------- 9. VAR(1)：OLS、平稳性、脉冲响应、Granger 因果 ----------
A = np.array([[0.5, 0.2], [0.0, 0.4]])                          # 变量 2 → 变量 1，反之没有
n = 1000
Y = np.zeros((n, 2))
for t in range(1, n):
    Y[t] = A @ Y[t - 1] + rng.standard_normal(2)
X = np.c_[np.ones(n - 1), Y[:-1]]
B = np.linalg.lstsq(X, Y[1:], rcond=None)[0]                    # 每个方程分别 OLS
A_hat = B[1:].T
eig = np.linalg.eigvals(A_hat)
irf = [np.linalg.matrix_power(A_hat, h)[:, 1] for h in range(6)]
print(f"[9] VAR(1) Â = [[{A_hat[0, 0]:.3f}, {A_hat[0, 1]:.3f}], [{A_hat[1, 0]:.3f}, {A_hat[1, 1]:.3f}]]   特征值模 " +
      ", ".join(f"{abs(v):.3f}" for v in eig) + "   变量 2 的单位冲击对变量 1 的响应 h=0..5：" + " ".join(f"{v[0]:.3f}" for v in irf))
def granger_F(y, x, p=1):                                        # x 是否 Granger 导致 y
    T = len(y)
    Xu = np.c_[np.ones(T - p), y[:-p], x[:-p]]
    Xr = np.c_[np.ones(T - p), y[:-p]]
    rss = lambda X: np.sum((y[p:] - X @ np.linalg.lstsq(X, y[p:], rcond=None)[0]) ** 2)
    F = (rss(Xr) - rss(Xu)) / p / (rss(Xu) / (T - p - Xu.shape[1]))
    return F, stats.f.sf(F, p, T - p - Xu.shape[1])
Fst21, p21 = granger_F(Y[:, 0], Y[:, 1]); Fst12, p12 = granger_F(Y[:, 1], Y[:, 0])
print(f"    Granger：变量 2 → 变量 1  F = {Fst21:.1f}, p = {p21:.1e}   变量 1 → 变量 2  F = {Fst12:.2f}, p = {p12:.3f}")
