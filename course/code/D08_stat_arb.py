"""D08 统计套利与配对交易：相关 vs 协整、对冲比率（OLS 两个方向与总最小二乘）、伪回归、
Engle–Granger 检验与模拟临界值、价差的 OU 拟合与半衰期、κ 的小样本偏差与 bootstrap 区间、
OU 首达时间与最优开仓阈值（含交易成本与持仓成本）、止损与结构断裂、卡尔曼动态对冲比率、
多重检验与样本外衰减、PCA 残差统计套利。

只用 numpy / scipy（ADF 回归手写）。数据全部为模拟：时间单位为「天」，加密市场全天交易，年化按 365 天。
运行：python D08_stat_arb.py
"""
import numpy as np
from scipy import integrate, optimize, special, stats

rng = np.random.default_rng(808)
np.set_printoptions(precision=4, suppress=True)


# ------------------------------------------------------------------ 工具函数
def ols(y, X):
    """OLS：返回系数、残差、系数标准误（经典公式）。"""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = e @ e / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, e, se


def adf_t(u, lags=0, const=True):
    """手写 ADF：Δu_t = [c] + γ u_{t-1} + Σ δ_j Δu_{t-j} + e_t，返回 γ 的 t 统计量。"""
    du = np.diff(u)
    Y = du[lags:]
    cols = [u[lags:-1]]
    for j in range(1, lags + 1):
        cols.append(du[lags - j:len(du) - j])
    if const:
        cols.append(np.ones(len(Y)))
    X = np.column_stack(cols)
    b, _, se = ols(Y, X)
    return b[0] / se[0]


def df_t_batch(U, const):
    """对矩阵 U 的每一行做无滞后 DF 回归（向量化），返回 t 统计量。"""
    ylag, dy = U[:, :-1], np.diff(U, axis=1)
    if const:
        ylag = ylag - ylag.mean(1, keepdims=True)
        dy = dy - dy.mean(1, keepdims=True)
    g = np.sum(ylag * dy, 1) / np.sum(ylag ** 2, 1)
    e = dy - g[:, None] * ylag
    s2 = np.sum(e ** 2, 1) / (dy.shape[1] - 1 - const)
    return g / np.sqrt(s2 / np.sum(ylag ** 2, 1))


def eg_batch(Y, X):
    """Engle–Granger 第一步（带常数的 OLS）+ 第二步（残差的无常数 DF），对每一行向量化。"""
    xc, yc = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
    beta = np.sum(xc * yc, 1) / np.sum(xc ** 2, 1)
    U = yc - beta[:, None] * xc
    return df_t_batch(U, const=False), beta, U


def ar1_fit(s):
    """价差的 AR(1)：s_t = a + b s_{t-1} + ε_t。返回 a, b, 残差标准差。"""
    X = np.column_stack([np.ones(len(s) - 1), s[:-1]])
    (a, b), e, _ = ols(s[1:], X)
    return a, b, np.sqrt(e @ e / (len(e) - 2))


def ou_from_ar1(a, b, sig_e, dt):
    """精确离散化反推 OU 参数：b = e^{-κΔ}，a = θ(1-b)，σ_ε² = σ²(1-b²)/(2κ)。"""
    kappa = -np.log(b) / dt
    theta = a / (1 - b)
    sig_eq = sig_e / np.sqrt(1 - b * b)          # 平稳标准差 σ/√(2κ)
    sigma = sig_eq * np.sqrt(2 * kappa)
    return kappa, theta, sigma, sig_eq, np.log(2) / kappa


def ou_paths(R, n, kappa, sig_eq, dt, rng, s0=None):
    """R 条精确离散化 OU 路径（θ = 0），每条 n 个点；默认从平稳分布出发。"""
    b = np.exp(-kappa * dt)
    se = sig_eq * np.sqrt(1 - b * b)
    S = np.empty((R, n))
    S[:, 0] = sig_eq * rng.standard_normal(R) if s0 is None else s0
    Z = rng.standard_normal((R, n - 1)) * se
    for t in range(1, n):
        S[:, t] = b * S[:, t - 1] + Z[:, t - 1]
    return S


mills = lambda x: special.erfcx(x / np.sqrt(2)) * np.sqrt(np.pi / 2)        # (1-Φ(x))/φ(x)
def E_hold(a, kappa):
    """标准化 OU（平稳方差 1）从 a 首次到达 0 的期望时间：(1/κ)∫₀ᵃ (1-Φ)/φ。"""
    return integrate.quad(mills, 0, a)[0] / kappa
def E_wait(a, kappa):
    """从 0 出发首次到达 ±a 的期望时间：(1/κ)∫₀ᵃ (Φ-1/2)/φ。"""
    return integrate.quad(lambda x: (stats.norm.cdf(x) - 0.5) / stats.norm.pdf(x), 0, a)[0] / kappa
def E_cycle(a, kappa):
    """一个完整周期 0 → ±a → 0 的期望时间 = (π/2κ)·erfi(a/√2)。"""
    return np.pi / (2 * kappa) * special.erfi(a / np.sqrt(2))


# ================================================================== [1]
print("[1] 相关 ≠ 协整：两对模拟的代币，730 天，日波动率 4%（年化约 76%）")
n, sd = 730, 0.04
R = 2000
# 对 A：收益高度相关（ρ = 0.95）但各自是随机游走 → 价差 y - x 也是随机游走
dx = sd * rng.standard_normal((R, n))
dyA = 0.95 * dx + np.sqrt(1 - 0.95 ** 2) * sd * rng.standard_normal((R, n))
spA = np.cumsum(dyA - dx, 1)
# 对 B：y = x + u，u 为 OU（半衰期 10 天，平稳标准差 5%）
kB = np.log(2) / 10
uB = ou_paths(R, n + 1, kB, 0.05, 1.0, rng)
dyB = dx + np.diff(uB, axis=1)
cA = np.mean([np.corrcoef(dx[i], dyA[i])[0, 1] for i in range(200)])
cB = np.mean([np.corrcoef(dx[i], dyB[i])[0, 1] for i in range(200)])
print(f"    日收益相关系数：A = {cA:.3f}，B = {cB:.3f}（B 反而更低）")
print(f"    第 730 天价差的标准差：A = {spA[:, -1].std():.3f}（理论 √(2(1-ρ))·σ·√t = {np.sqrt(2 * 0.05) * sd * np.sqrt(n):.3f}），"
      f"B = {uB[:, -1].std():.3f}（理论 0.05，不随时间增长）")
tA = df_t_batch(spA, True); tB = df_t_batch(uB, True)
print(f"    价差的 DF 检验（5% 临界值 -2.86）拒绝单位根的比例：A = {np.mean(tA < -2.86):.3f}，B = {np.mean(tB < -2.86):.3f}")

# ================================================================== [2]
print("\n[2] 算例 1：6 个点的对冲比率（x、y 为两个代币自第 0 天起的累计对数收益，单位 %）")
x6 = np.array([0, 2, 1, 4, 5, 6.]); y6 = np.array([0, 2, 3, 4, 6, 9.])
xc, yc = x6 - x6.mean(), y6 - y6.mean()
Sxx, Sxy, Syy = xc @ xc, xc @ yc, yc @ yc
b_yx, b_xy = Sxy / Sxx, Sxy / Syy
alpha = y6.mean() - b_yx * x6.mean()
print(f"    均值 x̄ = {x6.mean():.0f}，ȳ = {y6.mean():.0f}；Sxx = {Sxx:.0f}，Sxy = {Sxy:.0f}，Syy = {Syy:.0f}")
print(f"    y 对 x：β̂ = Sxy/Sxx = {b_yx:.4f}，α̂ = {alpha:.4f}；x 对 y：β̂' = Sxy/Syy = {b_xy:.4f}，1/β̂' = {1 / b_xy:.4f}")
print(f"    β̂·β̂' = {b_yx * b_xy:.4f} = r² = {np.corrcoef(x6, y6)[0, 1] ** 2:.4f}")
b_tls = ((Syy - Sxx) + np.sqrt((Syy - Sxx) ** 2 + 4 * Sxy ** 2)) / (2 * Sxy)
ev = np.linalg.eigh(np.cov(np.vstack([x6, y6])))[1][:, -1]
print(f"    总最小二乘（正交回归）斜率 = {b_tls:.4f}（第一主成分方向 {ev[1] / ev[0]:.4f}）")
print(f"    价差 s = y - α̂ - β̂x：{y6 - alpha - b_yx * x6}，和 = {np.sum(y6 - alpha - b_yx * x6):.1e}")

# ================================================================== [3]
print("\n[3] 伪回归（Granger–Newbold）：两个独立随机游走做回归，|t| > 1.96 的比例")
print("       n  水平:拒绝率  |t|中位数  R²中位数  差分:拒绝率")
for nn in [50, 250, 1000]:
    X = np.cumsum(rng.standard_normal((4000, nn)), 1); Y = np.cumsum(rng.standard_normal((4000, nn)), 1)
    xc, yc = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
    bb = np.sum(xc * yc, 1) / np.sum(xc ** 2, 1)
    e = yc - bb[:, None] * xc
    tt = bb / np.sqrt(np.sum(e ** 2, 1) / (nn - 2) / np.sum(xc ** 2, 1))
    r2 = 1 - np.sum(e ** 2, 1) / np.sum(yc ** 2, 1)
    dX, dY = np.diff(X, axis=1), np.diff(Y, axis=1)
    dxc, dyc = dX - dX.mean(1, keepdims=True), dY - dY.mean(1, keepdims=True)
    bd = np.sum(dxc * dyc, 1) / np.sum(dxc ** 2, 1); ed = dyc - bd[:, None] * dxc
    td = bd / np.sqrt(np.sum(ed ** 2, 1) / (nn - 3) / np.sum(dxc ** 2, 1))
    print(f"    {nn:4d}       {np.mean(np.abs(tt) > 1.96):.3f}    {np.median(np.abs(tt)):6.2f}     {np.median(r2):.3f}        {np.mean(np.abs(td) > 1.96):.3f}")

# ================================================================== [4]
print("\n[4] Engle–Granger 残差 DF 的零分布：模拟临界值 vs 普通 DF vs MacKinnon")
mk = {"DF（带常数）": ([-3.43035, -2.86154, -2.56677], [-6.5393, -2.8903, -1.5384], [-16.786, -4.234, -2.809]),
      "EG（2 个变量，带常数）": ([-3.89644, -3.33613, -3.04445], [-10.9519, -6.1101, -4.2412], [-22.527, -6.823, -2.720])}
for nn in [100, 500]:
    R = 20000
    X = np.cumsum(rng.standard_normal((R, nn)), 1); Y = np.cumsum(rng.standard_normal((R, nn)), 1)
    t_eg, _, _ = eg_batch(Y, X)
    t_df = df_t_batch(Y, True)
    for name, tt in [("DF（带常数）", t_df), ("EG（2 个变量，带常数）", t_eg)]:
        q = np.quantile(tt, [0.01, 0.05, 0.10])
        b0, b1, b2 = (np.array(v) for v in mk[name])
        mac = b0 + b1 / nn + b2 / nn ** 2
        print(f"    n = {nn}，{name}：模拟 1%/5%/10% = {q}，MacKinnon = {mac}")
    print(f"      误用 -2.86 检验 EG 残差：独立随机游走被判「协整」的比例 {np.mean(t_eg < -2.86):.3f}")

# ================================================================== [5]
print("\n[5] 算例 2：AR(1) 系数 → OU 参数（日数据，Δ = 1 天）")
a_, b_, s_ = 0.0013, 0.87, 0.01
kap, th, sig, seq, hl = ou_from_ar1(a_, b_, s_, 1.0)
print(f"    â = {a_}，b̂ = {b_}，σ̂_ε = {s_}")
print(f"    κ = -ln b̂ = {kap:.4f}/天，半衰期 ln2/κ = {hl:.3f} 天，θ = â/(1-b̂) = {th:.5f}")
print(f"    平稳标准差 σ_ε/√(1-b̂²) = {seq:.5f}，OU 波动率 σ = σ_eq·√(2κ) = {sig:.5f}（每 √天）")
print(f"    若误用近似 κ ≈ 1-b̂ = {1 - b_:.4f}，半衰期 {np.log(2) / (1 - b_):.3f} 天")
S = ou_paths(1, 200000, kap, seq, 1.0, rng)[0] + th
aa, bb, ss = ar1_fit(S)
print(f"    模拟 20 万天再拟合：b̂ = {bb:.4f}，κ̂ = {-np.log(bb):.4f}，θ̂ = {aa / (1 - bb):.5f}，σ̂_eq = {ss / np.sqrt(1 - bb * bb):.5f}")

# ================================================================== [6]
print("\n[6] κ 的小样本偏差：真实半衰期 10 天（κ = 0.0693/天），平稳标准差 2%")
k_true = np.log(2) / 10
print("       T   Δ     E[b̂]   Kendall   E[κ̂]    偏差    4/T  半衰期中位数  P(b̂≥1)")
for T, dt in [(60, 1), (120, 1), (250, 1), (500, 1), (1000, 1), (120, 1 / 24)]:
    nn = int(T / dt) + 1; R = 4000 if dt == 1 else 600
    Sx = ou_paths(R, nn, k_true, 0.02, dt, rng)
    ylag, yy = Sx[:, :-1], Sx[:, 1:]
    yl, yd = ylag - ylag.mean(1, keepdims=True), yy - yy.mean(1, keepdims=True)
    bh = np.sum(yl * yd, 1) / np.sum(yl ** 2, 1)
    kh = -np.log(np.clip(bh, 1e-12, None)) / dt
    kh[bh >= 1] = 0.0
    btrue = np.exp(-k_true * dt)
    hlh = np.where(bh < 1, np.log(2) / np.maximum(kh, 1e-12), np.inf)
    print(f"    {T:5d} {'1天' if dt == 1 else '1时'} {bh.mean():.5f} {btrue - (1 + 3 * btrue) / (nn - 1):.5f} {kh.mean():.4f} {kh.mean() - k_true:+.4f} {4 / T:.4f}    {np.median(hlh):6.2f}      {np.mean(bh >= 1):.3f}")
# 一个样本上的残差 bootstrap 区间
T = 250
s1 = ou_paths(1, T + 1, k_true, 0.02, 1.0, rng)[0]
a1, b1, e1s = ar1_fit(s1)
res1 = s1[1:] - a1 - b1 * s1[:-1]
B = 2000
Sb = np.empty((B, T + 1)); Sb[:, 0] = s1[0]
E = rng.choice(res1, size=(B, T))
for t in range(1, T + 1):
    Sb[:, t] = a1 + b1 * Sb[:, t - 1] + E[:, t - 1]
yl, yd = Sb[:, :-1] - Sb[:, :-1].mean(1, keepdims=True), Sb[:, 1:] - Sb[:, 1:].mean(1, keepdims=True)
bstar = np.sum(yl * yd, 1) / np.sum(yl ** 2, 1)
hl_star = np.where(bstar < 1, -np.log(2) / np.log(np.clip(bstar, 1e-12, 0.999999999)), np.inf)
lo, hi = np.quantile(hl_star, [0.025, 0.975])
bias_b = bstar.mean() - b1
b_bc = b1 - bias_b
print(f"    一个 250 天样本：b̂ = {b1:.4f}，半衰期 {np.log(2) / -np.log(b1):.2f} 天；残差 bootstrap（B = {B}）95% 百分位区间 [{lo:.2f}, {hi:.2f}] 天")
print(f"    bootstrap 偏差校正：b̂ - (mean b* - b̂) = {b_bc:.4f}，校正后半衰期 {np.log(2) / -np.log(b_bc):.2f} 天（真值 10；单个样本的校正方向取决于 b̂ 本身）")
# 覆盖率：200 个 250 天样本，各做 500 次残差 bootstrap
cover, kap_raw, kap_bc = 0, [], []
for rep in range(200):
    s1 = ou_paths(1, T + 1, k_true, 0.02, 1.0, rng)[0]
    a1, b1, _ = ar1_fit(s1); res1 = s1[1:] - a1 - b1 * s1[:-1]
    Sb = np.empty((500, T + 1)); Sb[:, 0] = s1[0]; E = rng.choice(res1, size=(500, T))
    for t in range(1, T + 1):
        Sb[:, t] = a1 + b1 * Sb[:, t - 1] + E[:, t - 1]
    yl, yd = Sb[:, :-1] - Sb[:, :-1].mean(1, keepdims=True), Sb[:, 1:] - Sb[:, 1:].mean(1, keepdims=True)
    bstar = np.sum(yl * yd, 1) / np.sum(yl ** 2, 1)
    hl_star = np.where(bstar < 1, -np.log(2) / np.log(np.clip(bstar, 1e-12, 0.999999999)), np.inf)
    lo, hi = np.quantile(hl_star, [0.025, 0.975]); cover += lo <= 10 <= hi
    kap_raw.append(-np.log(b1)); kap_bc.append(-np.log(min(2 * b1 - bstar.mean(), 0.9999)))
print(f"    200 个样本：半衰期百分位区间覆盖真值 10 天的比例 {cover / 200:.3f}；κ̂ 均值 {np.mean(kap_raw):.4f} → 偏差校正后 {np.mean(kap_bc):.4f}（真值 {k_true:.4f}）")

# ================================================================== [7]
print("\n[7] OU 首达时间与最优阈值（标准化价差 z，开仓 |z| ≥ a，z 回到 0 平仓）")
hl0, seq0 = 5.0, 0.02
k0 = np.log(2) / hl0
print(f"    半衰期 {hl0} 天（κ = {k0:.4f}/天），价差平稳标准差 {seq0:.0%}")
for a in [1.0, 2.0]:
    print(f"    a = {a}：E[持有] = {E_hold(a, k0):.3f} 天，E[等待] = {E_wait(a, k0):.3f} 天，"
          f"E[周期] = {E_cycle(a, k0):.3f} 天（两者之和 {E_hold(a, k0) + E_wait(a, k0):.3f}）")
# 蒙特卡洛：1 小时步长、精确离散化，检验持有时间公式
dt = 1 / 48
for a in [1.0, 2.0]:
    R = 4000; z = np.full(R, a); tau = np.zeros(R); alive = np.ones(R, bool)
    b = np.exp(-k0 * dt); se = np.sqrt(1 - b * b)
    while alive.any():
        z[alive] = b * z[alive] + se * rng.standard_normal(alive.sum()); tau[alive] += dt
        alive &= z > 0
    print(f"    MC（半小时步长，{R} 次）a = {a}：平均持有 {tau.mean():.3f} 天，中位数 {np.median(tau):.3f}，90% 分位 {np.quantile(tau, 0.9):.3f}")


def mu_per_day(a, k, seq, c, h):
    """每天期望收益（价差单位）：(aσ_eq - c - h·E[持有]) / E[周期]。"""
    return (a * seq - c - h * E_hold(a, k)) / E_cycle(a, k)


print("    往返成本(bp) 持仓成本(/年)   a*   每年期望收益  每年交易")
for c_bp in [0, 10, 22, 50, 100]:
    for h_yr in [0.0, 0.10]:
        c, h = c_bp / 1e4, h_yr / 365
        r = optimize.minimize_scalar(lambda a: -mu_per_day(a, k0, seq0, c, h), bounds=(0.01, 4), method="bounded")
        a_opt = r.x
        print(f"        {c_bp:3d}         {h_yr:4.0%}      {a_opt:.3f}    {365 * mu_per_day(a_opt, k0, seq0, c, h):.4f}    {365 / E_cycle(a_opt, k0):7.1f}")
# 蒙特卡洛检验：一条 40 年、步长 1 小时的路径上执行阈值策略
dt = 1 / 24; N = int(40 * 365 / dt)
b = np.exp(-k0 * dt); se = np.sqrt(1 - b * b)
zp = np.empty(N); zp[0] = 0.0; eps = rng.standard_normal(N) * se
for t in range(1, N):
    zp[t] = b * zp[t - 1] + eps[t]


def backtest(z, a, seq, c, h, dt, exit_z=0.0, stop=np.inf):
    """在标准化价差路径上执行：|z| ≥ a 开仓（z>0 做空价差），穿过 exit_z 平仓，|z| ≥ stop 止损。
    止损后本期不再开仓；期末未平仓头寸按市价计入。返回总收益（价差单位）、完成的交易次数、持仓时间列表。"""
    pos, entry, t0, pnl, holds, dead = 0, 0.0, 0, 0.0, [], False
    for t in range(len(z)):
        zt = z[t]
        if pos == 0:
            if not dead and abs(zt) >= a and abs(zt) < stop:
                pos = -1 if zt > 0 else 1; entry = zt; t0 = t; pnl -= c
        else:
            if (pos == -1 and zt <= exit_z) or (pos == 1 and zt >= -exit_z) or abs(zt) >= stop:
                pnl += pos * (zt - entry) * seq - h * (t - t0) * dt
                holds.append((t - t0) * dt); pos = 0
                if abs(zt) >= stop:
                    dead = True                      # 止损后视为关系断裂，本期不再交易这一对
    if pos != 0:                                     # 期末按市价计算未平仓头寸
        pnl += pos * (z[-1] - entry) * seq - h * (len(z) - 1 - t0) * dt
    return pnl, len(holds), holds


print("    MC（40 年，1 小时步长，c = 22 bp，持仓 10%/年），括号内为理论值")
for a in [0.5, 1.0, 1.5, 2.0, 2.5]:
    pnl, ntr, holds = backtest(zp, a, seq0, 0.0022, 0.10 / 365, dt)
    th_n = 365 / E_cycle(a, k0); th_mu = 365 * mu_per_day(a, k0, seq0, 0.0022, 0.10 / 365)
    print(f"    a = {a}：每年交易 {ntr / 40:.1f}（{th_n:.1f}），每年收益 {pnl / 40:.4f}（{th_mu:.4f}），平均持有 {np.mean(holds):.2f} 天（{E_hold(a, k0):.2f}）")

# ================================================================== [8]
print("\n[8] 算例 3：一次开仓到平仓的 P&L（每 1 美元 y 名义本金，β = 1.2）")
a, beta = 2.0, 1.2
fee = 0.0005                                        # 每条腿每次成交 5 bp
c = 2 * fee * (1 + beta)
hold = E_hold(a, k0); h = 0.10 / 365
gross = a * seq0
print(f"    开仓 z = +{a} → 价差高于均值 {gross:.4f}；做空价差 = 卖出 1 美元 y、买入 {beta} 美元 x")
print(f"    往返手续费 c = 2 × 5bp × (1 + {beta}) = {c:.4f}")
print(f"    期望持有 E[τ] = {hold:.3f} 天；借币（做空 y）成本 10%/年 → {h * hold:.5f}")
net = gross - c - h * hold
print(f"    净收益 = {gross:.4f} - {c:.4f} - {h * hold:.5f} = {net:.5f}（毛名义本金 {1 + beta} 美元上的收益率 {net / (1 + beta):.4%}）")
cyc = E_cycle(a, k0)
print(f"    期望周期 {cyc:.3f} 天 → 每年约 {365 / cyc:.2f} 次，每年期望收益 {365 * net / cyc:.4f}")

# ================================================================== [9]
print("\n[9] 止损与结构断裂：1 年、1 小时步长，a = 2，z 回 0 平仓；30% 的路径在随机时刻均值跳变 +4σ_eq")
R, days = 600, 365
dt = 1 / 24; nn = int(days / dt)
b = np.exp(-k0 * dt); se = np.sqrt(1 - b * b)
paths = ou_paths(R, nn, k0, 1.0, dt, rng)
brk = rng.random(R) < 0.3
tb = rng.integers(int(nn * 0.1), int(nn * 0.9), R)
for i in np.where(brk)[0]:
    paths[i, tb[i]:] += 4.0                          # 断裂后真实均值上移 4 个标准差，交易者仍以 0 为均值
print("                  无断裂:平均  断裂:平均  断裂:5%分位  全部:5%分位")
for stop in [np.inf, 4.0, 3.0]:
    res = np.array([backtest(paths[i], 2.0, seq0, 0.0022, 0.10 / 365, dt, stop=stop)[0] for i in range(R)])
    lab = "不止损     " if np.isinf(stop) else f"|z|≥{stop:.0f} 止损"
    print(f"    {lab}    {res[~brk].mean():+.4f}    {res[brk].mean():+.4f}     {np.quantile(res[brk], 0.05):+.4f}      {np.quantile(res, 0.05):+.4f}")

# ================================================================== [10]
print("\n[10] 动态对冲比率：x 日波动 3%，β 随机游走（每年标准差 0.2），价差 OU（半衰期 5 天，σ_eq = 3%），730 天；统计第 240 天之后（200 次模拟）")


def kalman_ab(y, x, qa, qb, r, m0=None, P0=1.0):
    """状态 [α_t, β_t] 随机游走，y_t = α_t + β_t x_t + v_t。返回预测（只用 t 之前数据）的状态、新息及其方差。"""
    n = len(y); m = np.zeros(2) if m0 is None else m0.copy(); P = np.eye(2) * P0; Q = np.diag([qa, qb])
    mp = np.empty((n, 2)); innov = np.empty(n); Sv = np.empty(n)
    for t in range(n):
        P = P + Q                                     # 预测：状态随机游走
        H = np.array([1.0, x[t]])
        mp[t] = m
        S = H @ P @ H + r; K = P @ H / S              # 新息方差与增益
        innov[t] = y[t] - H @ m; Sv[t] = S
        m = m + K * innov[t]; P = P - np.outer(K, H) @ P
    return mp, innov, Sv


def positions(z, a=2.0):
    """|z| ≥ a 开仓（z 高做空价差），z 穿过 0 平仓。"""
    pos = np.zeros(len(z)); p = 0
    for t in range(len(z)):
        if p == 0 and z[t] >= a: p = -1
        elif p == 0 and z[t] <= -a: p = 1
        elif (p == -1 and z[t] <= 0) or (p == 1 and z[t] >= 0): p = 0
        pos[t] = p
    return pos


sharpe = lambda r: 0.0 if r.std() == 0 else r.mean() / r.std() * np.sqrt(365)
R = 200; n = 730; bsd = 0.2; seq_u = 0.03
names = ["固定 β（前180天）", "滚动 60 天", "滚动 180 天", "卡尔曼 q_β 真值", "卡尔曼 q_β×25"]
rows = {k: [] for k in names}
for r_ in range(R):
    x = np.cumsum(0.03 * rng.standard_normal(n))
    bt = 1.0 + np.cumsum(bsd / np.sqrt(365) * rng.standard_normal(n))
    u = ou_paths(1, n, k0, seq_u, 1.0, rng)[0]
    y = 0.1 + bt * x + u
    b0_, _, _ = ols(y[:180], np.column_stack([np.ones(180), x[:180]]))
    est = {names[0]: (np.full(n, b0_[0]), np.full(n, b0_[1]))}
    for W, nm in [(60, names[1]), (180, names[2])]:
        aw, bw = np.full(n, np.nan), np.full(n, np.nan)
        for t in range(W, n):                         # 只用 t 之前的 W 天
            xs, ys = x[t - W:t], y[t - W:t]; xs_c = xs - xs.mean()
            bw[t] = xs_c @ (ys - ys.mean()) / (xs_c @ xs_c); aw[t] = ys.mean() - bw[t] * xs.mean()
        est[nm] = (aw, bw)
    for nm, mult in [(names[3], 1), (names[4], 25)]:
        mp, innov, Sv = kalman_ab(y, x, 1e-6, mult * bsd ** 2 / 365, seq_u ** 2, m0=np.array([0.0, 1.0]), P0=1.0)
        est[nm] = (mp[:, 0], mp[:, 1])
    idx = np.arange(240, n)                          # 评估期：第 240 天之后
    for k, (av, bv) in est.items():
        sp = y - av - bv * x                          # 用 t 之前的估计构造的价差
        res = [np.sqrt(np.mean((bv[idx] - bt[idx]) ** 2)), adf_t(sp[idx], 0, True), np.corrcoef(sp[idx], u[idx])[0, 1]]
        ref = sp[180:240]                             # 标准化方式 1：第 180–240 天的均值与标准差，之后固定
        mu60 = np.array([sp[t - 60:t].mean() for t in idx]); sd60 = np.array([sp[t - 60:t].std() for t in idx])
        for z in [(sp[idx] - ref.mean()) / ref.std(), (sp[idx] - mu60) / sd60]:   # 方式 2：过去 60 天滚动
            pnl = positions(z)[:-1] * (np.diff(y[idx]) - bv[idx[:-1]] * np.diff(x[idx]))   # 实际持仓 y − β̂x 的收益
            res.append(sharpe(pnl))
        rows[k].append(res)
print("    方法                 β 的 RMSE  ADF t 中位数  与 u 的相关  Sharpe（固定 / 滚动标准化）")
for k, v in rows.items():
    v = np.array(v)
    print(f"    {k:<14s}   {v[:, 0].mean():.3f}     {np.median(v[:, 1]):6.2f}       {np.mean(v[:, 2]):.2f}       {np.mean(v[:, 3]):+.2f} / {np.mean(v[:, 4]):+.2f}")

# ================================================================== [11]
print("\n[11] 多重检验与样本外衰减：N 个候选对（全部不协整：独立随机游走），样本内 365 天挑最好的一个，样本外 365 天")


def trade_pnl(s, theta, sd, a=2.0):
    """按 z = (s-θ)/sd 交易，返回日收益序列。"""
    return positions((s - theta) / sd, a)[:-1] * np.diff(s)


n_is, n_oos = 365, 365
print("    选择标准             N   EG t   样本内 Sharpe  样本外 Sharpe  样本外年收益（± 标准误）")
for crit in ["EG t 最小", "样本内 Sharpe 最大"]:
    for N in [1, 10, 50, 200]:
        out = []
        for rep in range(200 if N < 200 else 60):
            X = np.cumsum(0.03 * rng.standard_normal((N, n_is + n_oos)), 1)
            Y = np.cumsum(0.03 * rng.standard_normal((N, n_is + n_oos)), 1)
            t_eg, beta_, _ = eg_batch(Y[:, :n_is], X[:, :n_is])
            S = Y - beta_[:, None] * X
            th_, sd_ = S[:, :n_is].mean(1), S[:, :n_is].std(1)
            if crit.startswith("EG"):
                i = np.argmin(t_eg)
            else:
                i = np.argmax([sharpe(trade_pnl(S[j, :n_is], th_[j], sd_[j])) for j in range(N)])
            r_is, r_oos = trade_pnl(S[i, :n_is], th_[i], sd_[i]), trade_pnl(S[i, n_is:], th_[i], sd_[i])
            out.append((t_eg[i], sharpe(r_is), sharpe(r_oos), r_oos.sum()))
        out = np.array(out)
        print(f"    {crit:<12s} {N:3d}  {out[:, 0].mean():.2f}     {out[:, 1].mean():.2f}          {out[:, 2].mean():+.2f}        {out[:, 3].mean():+.3f} ± {out[:, 3].std() / np.sqrt(len(out)):.3f}")
ez = lambda N: integrate.quad(lambda z: z * N * stats.norm.pdf(z) * stats.norm.cdf(z) ** (N - 1), -10, 10)[0]
print(f"    参照（A09）：N 个独立标准正态的最大值期望 E[max] = {ez(10):.3f}（N=10），{ez(50):.3f}（N=50），{ez(200):.3f}（N=200）")

# ================================================================== [12]
print("\n[12] PCA 残差统计套利：20 个代币，2 个共同因子；特质部分 = OU（半衰期 10 天，σ_eq 4%）+ 不回复的噪声（日 1%）；20 次模拟")


def rolling_s(Xc, W):
    """对每一天 t，用 Xc[t-W+1..t] 拟合 AR(1)，返回 s 分数 (X_t − θ̂)/σ̂_eq（向量化）。"""
    win = np.lib.stride_tricks.sliding_window_view(Xc, W)          # (T-W+1, W)
    x0, x1 = win[:, :-1], win[:, 1:]
    x0c, x1c = x0 - x0.mean(1, keepdims=True), x1 - x1.mean(1, keepdims=True)
    b = np.minimum(np.sum(x0c * x1c, 1) / np.sum(x0c ** 2, 1), 0.99)
    a = x1.mean(1) - b * x0.mean(1)
    e = x1 - a[:, None] - b[:, None] * x0
    se = np.sqrt(np.sum(e ** 2, 1) / (W - 3))
    return (win[:, -1] - a / (1 - b)) / (se / np.sqrt(1 - b * b))


def s_positions(s, a_in=1.25, a_out=0.5):
    pos = np.zeros(len(s)); p = 0
    for t in range(len(s)):
        if p == 0 and s[t] > a_in: p = -1
        elif p == 0 and s[t] < -a_in: p = 1
        elif (p == -1 and s[t] < a_out) or (p == 1 and s[t] > -a_out): p = 0
        pos[t] = p
    return pos


nA, n, n_is, W = 20, 730, 365, 60
res = {k: [] for k in range(4)}; share = {k: [] for k in range(4)}
for rep in range(20):
    F = rng.standard_normal((n, 2)) * np.array([0.035, 0.02])      # 市场因子、板块因子的日收益
    L = np.column_stack([rng.uniform(0.7, 1.3, nA), rng.choice([-1, 1], nA) * rng.uniform(0.3, 1.0, nA)])
    Xid = ou_paths(nA, n + 1, np.log(2) / 10, 0.04, 1.0, rng).T
    Rt = F @ L.T + np.diff(Xid, axis=0) + 0.01 * rng.standard_normal((n, nA))
    w, V = np.linalg.eigh(np.cov((Rt[:n_is] - Rt[:n_is].mean(0)).T)); w, V = w[::-1], V[:, ::-1]
    for k in range(4):
        Vk = V[:, :k]
        resid = Rt - (Rt @ Vk) @ Vk.T                                # 去掉前 k 个主成分方向（k = 0 时就是原始收益）
        Xc = np.cumsum(resid, 0)
        pnl = np.zeros(n - n_is - 1)
        for j in range(nA):
            s = rolling_s(Xc[:, j], W)[n_is - W + 1:]                # 第 t 天的 s 分数只用最近 60 天
            pos = s_positions(s)
            pnl += (pos[:-1] * np.diff(Xc[n_is:, j]) - 0.001 * np.abs(np.diff(pos))) / nA   # 每次开或平收 10 bp
        res[k].append(sharpe(pnl)); share[k].append(w[:k].sum() / w.sum())
print("    去掉主成分数  解释样本内方差  样本外 Sharpe 均值（标准差）")
for k in range(4):
    print(f"         {k}            {np.mean(share[k]):5.1%}          {np.mean(res[k]):+.2f}（{np.std(res[k]):.2f}）")
