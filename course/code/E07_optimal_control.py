"""E07 动态规划、最优停止与随机控制：有限期 DP（限期卖出问题）、秘书问题、Snell 包络与美式看跌的提前行权边界、
OU 价差的最优退出（解析阈值 / 值迭代 / 策略迭代 / 有限差分）、Merton 组合问题（离散再平衡 → 连续极限）、
随机 LQR（对冲库存）与 Almgren–Chriss 的 Riccati 递推。

只用 numpy / scipy。所有数据都是模拟的；BTC 的超额收益、波动率、价差半衰期等都是假设参数，只取量级。
"""
import numpy as np
from scipy import stats, integrate, optimize, linalg

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- [1] 限期卖出：逆向归纳
print("[1] 限期卖出（报价 ~ U(0,1)，不能回头）")
def thresholds(T, c=0.0):
    W = [0.5]                      # W[k-1] = 还剩 k 个报价时的价值；W_1 = E X
    for _ in range(T - 1):
        v = min(max(W[-1] - c, 0.0), 1.0)
        W.append((1 + v * v) / 2)  # E max(X, v) = v·v + (1 - v²)/2
    return W
W = thresholds(3)
print("    W1, W2, W3 =", np.round(W, 6))
T, n = 3, 200_000
X = rng.random((n, T))
sold = np.where(X[:, 0] >= W[1], X[:, 0], np.where(X[:, 1] >= W[0], X[:, 1], X[:, 2]))
print(f"    MC 最优策略均价 {sold.mean():.4f}（理论 {W[2]:.4f}）；只接受第一个 {X[:, 0].mean():.4f}")
print("    T = 10 的接受门槛（第 1..10 期）:", np.round(thresholds(10)[::-1][1:] + [0.0], 3))

# ---------------------------------------------------------------- [2] 秘书问题
print("\n[2] 秘书问题")
def p_succ(n, r):
    return 1 / n if r == 1 else (r - 1) / n * sum(1 / (i - 1) for i in range(r, n + 1))
print("    n=4:", [round(p_succ(4, r), 4) for r in range(1, 5)], " 11/24 =", round(11 / 24, 4))
for N in [10, 100, 1000]:
    ps = [p_succ(N, r) for r in range(1, N + 1)]
    r = int(np.argmax(ps)) + 1
    print(f"    n={N:5d}: 最优 r = {r}（r/n = {r / N:.3f}），P = {ps[r - 1]:.4f}")
print(f"    1/e = {1 / np.e:.4f}")
N, r, m = 20, 8, 100_000
vals = rng.random((m, N))
best_pre = vals[:, :r - 1].max(axis=1)
pick = np.full(m, N - 1)
cand = vals[:, r - 1:] > best_pre[:, None]
has = cand.any(axis=1)
pick[has] = (r - 1) + cand[has].argmax(axis=1)
succ = vals[np.arange(m), pick] == vals.max(axis=1)
print(f"    n=20, r=8: 公式 {p_succ(N, r):.4f}，MC {succ.mean():.4f}")

# ---------------------------------------------------------------- [3] Snell 包络与美式看跌
print("\n[3] Snell 包络：美式看跌")
def tree_put(S0, u, d, R, K, N, american=True):
    q = (R - d) / (u - d)
    S = S0 * u ** np.arange(N, -1, -1) * d ** np.arange(0, N + 1)
    V = np.maximum(K - S, 0)
    bnd = np.full(N + 1, np.nan); bnd[N] = K
    for k in range(N - 1, -1, -1):
        S = S0 * u ** np.arange(k, -1, -1) * d ** np.arange(0, k + 1)
        V = (q * V[:-1] + (1 - q) * V[1:]) / R
        if american:
            ex = K - S
            stop = ex > V + 1e-12                # 行权严格优于继续
            V = np.maximum(V, ex)
            if stop.any():
                bnd[k] = S[stop].max()
    return V[0], bnd
a, _ = tree_put(4, 2, 0.5, 1.25, 5, 2)
e, _ = tree_put(4, 2, 0.5, 1.25, 5, 2, american=False)
print(f"    算例 3：美式 {a:.4f}，欧式 {e:.4f}，提前行权溢价 {a - e:.4f}")
def crr(S0, K, T, r, sig, N, american=True):
    dt = T / N; u = np.exp(sig * np.sqrt(dt))
    return tree_put(S0, u, 1 / u, np.exp(r * dt), K, N, american)
K, Tm, r_, sig = 100.0, 1.0, 0.05, 0.6
A, b = crr(100, K, Tm, r_, sig, 2000)
E, _ = crr(100, K, Tm, r_, sig, 2000, False)
d1 = (np.log(100 / K) + (r_ + sig ** 2 / 2) * Tm) / (sig * np.sqrt(Tm)); d2 = d1 - sig * np.sqrt(Tm)
bs_put = K * np.exp(-r_ * Tm) * stats.norm.cdf(-d2) - 100 * stats.norm.cdf(-d1)
print(f"    S0=K=100, σ=60%, r=5%, T=1：美式 {A:.4f}，欧式树 {E:.4f}，BS 欧式 {bs_put:.4f}")
for t in [0.05, 0.5, 0.9, 0.99]:
    print(f"      t = {t:4.2f}：行权边界 S* ≈ {b[int(t * 2000)]:.2f}")   # 最开始几十步树还没长到边界处，b 为 nan
print(f"    永续美式看跌边界 2rK/(2r+σ²) = {2 * r_ * K / (2 * r_ + sig ** 2):.2f}")
_, b50 = crr(100, K, 50.0, r_, sig, 5000)
k50 = np.argmax(~np.isnan(b50))
print(f"    T = 50 年：t = {k50 * 50 / 5000:.2f} 年处的边界 {b50[k50]:.2f}")

# ---------------------------------------------------------------- [4] OU 价差的最优退出
print("\n[4] OU 价差的最优退出（单位：天、价差 %）")
kap = np.log(2) / 5; seq = 2.0; sig_ou = seq * np.sqrt(2 * kap)   # 半衰期 5 天，平稳标准差 2%
x0, cost, rA = -4.0, 0.2, 0.5                                     # 在 z=-2 开多，平仓成本 0.2%，年化贴现 50%
rd = rA / 365
def F(x, d=0):
    a_, s = rd / kap, np.sqrt(2 * kap) / sig_ou
    g = lambda u: np.exp(s * x * u - u * u / 2)
    if d:
        return s * integrate.quad(lambda u: u ** a_ * g(u), 0, np.inf, limit=200)[0]
    I1 = integrate.quad(lambda u: u ** (a_ - 1) * (g(u) - 1), 0, 1, limit=200)[0]
    I2 = integrate.quad(lambda u: u ** (a_ - 1) * g(u), 1, np.inf, limit=200)[0]
    return 1 / a_ + I1 + I2
cp = x0 + cost                                                    # 平仓 P&L = X - x0 - c
val = lambda bb: (bb - cp) * F(x0) / F(bb)
bstar = optimize.brentq(lambda bb: F(bb) - (bb - cp) * F(bb, 1), 0.0, 15.0)
print(f"    b* = {bstar:.4f}%（{bstar / seq:.3f} σ_eq）；规则价值 V(x0): b*→{val(bstar):.4f}，b=0→{val(0.0):.4f}，b=2→{val(2.0):.4f}")
for ra in [0.1, 1.0, 3.0]:
    rd_save = rd; rd = ra / 365
    bb = optimize.brentq(lambda z: F(z) - (z - cp) * F(z, 1), 0.0, 15.0)
    print(f"      年化贴现 {ra:.0%}: b* = {bb:.3f}%"); rd = rd_save
# Leung–Li 的约定：价差当作有价资产，开仓价不进入平仓时的贴现收益 → c' = c/σ_eq（与开仓位置无关）
for ra in [0.05, 0.5, 3.0]:
    rd_save = rd; rd = ra / 365
    bL = optimize.brentq(lambda z: F(z) - (z - cost) * F(z, 1), cost + 1e-9, 15.0)
    bO = optimize.brentq(lambda z: F(z) - (z - cp) * F(z, 1), 0.0, 15.0)
    print(f"      r = {ra:4.0%}: Leung–Li 约定 b* = {bL:.2f}%，本节（开仓价计入 P&L）b* = {bO:.2f}%"); rd = rd_save
# 加性（速率型）机会成本：max E[σ(z_τ - z0) - c - ρ τ]，一阶条件 σ_eq = ρ·√(2π) e^{b²/2} Φ(b) / κ
for ann in [0.5, 0.626]:
    rho = ann * 100 / 365                                          # 每天每 1 美元名义本金的 %
    bz = optimize.brentq(lambda b: seq - rho * np.sqrt(2 * np.pi) * np.exp(b * b / 2) * stats.norm.cdf(b) / kap, -3, 3)
    print(f"    加性机会成本 ρ* = {ann:.1%}/年：b* = {bz:.3f} σ_eq = {bz * seq:.2f}%")
# MC 检验 E[e^{-r τ_b}] = F(x0)/F(b)，b = 0（精确离散化，步长 0.02 天；离散监控把障碍下移 0.5826·步长标准差）
dt, npath, b0 = 0.02, 4000, 0.0
phi = np.exp(-kap * dt); sd = seq * np.sqrt(1 - phi ** 2)
x = np.full(npath, x0); tau = np.full(npath, np.nan); t = 0.0
alive = np.ones(npath, bool)
while alive.any() and t < 400:
    x[alive] = phi * x[alive] + sd * rng.standard_normal(alive.sum()); t += dt
    hit = alive & (x >= b0 - 0.5826 * sd); tau[hit] = t; alive &= ~hit
print(f"    E[e^(-rτ)]（b=0）：解析 {F(x0) / F(b0):.4f}，MC {np.nanmean(np.exp(-rd * tau)):.4f}（Broadie–Glasserman–Kou 修正）")

# ---------------------------------------------------------------- [5] 值迭代 vs 策略迭代（离散时间，Δ = 1 天）
print("\n[5] 值迭代 vs 策略迭代")
z = np.arange(-5, 6.0001, 0.1); xs = seq * z                # 网格间距 0.1 σ_eq
Dl = 1.0; ph = np.exp(-kap * Dl); s1 = seq * np.sqrt(1 - ph ** 2); gam = np.exp(-rd * Dl)
edges = np.concatenate([[-np.inf], (xs[1:] + xs[:-1]) / 2, [np.inf]])
P = np.diff(stats.norm.cdf((edges[None, :] - ph * xs[:, None]) / s1), axis=1)
g = xs - cp
def policy_iter():
    stop = g > 0; it = 0
    while True:
        it += 1
        A_ = np.eye(len(xs)) - gam * P * (~stop)[:, None]
        V = linalg.solve(A_, np.where(stop, g, 0.0))
        new = g >= gam * P @ V
        if (new == stop).all(): return V, it
        stop = new
Vs, pit = policy_iter()
V = np.zeros_like(g); k = 0
while True:
    k += 1; V = np.maximum(g, gam * P @ V)
    if np.abs(V - Vs).max() < 1e-8: break
print(f"    策略迭代 {pit} 次收敛；值迭代 {k} 次误差 < 1e-8；γ = e^(-rΔ) = {gam:.6f}，γ^k 界需 {np.log(1e-8 / np.abs(Vs).max()) / np.log(gam):.0f} 次")
C_ = ~(g >= gam * P @ Vs - 1e-12)                                  # 继续区域
rho_sp = np.abs(np.linalg.eigvals(gam * P[np.ix_(C_, C_)])).max()
print(f"    γP 限制在继续区域上的谱半径 {rho_sp:.5f}：误差每步约乘此数，{np.log(1e-8 / np.abs(Vs).max()) / np.log(rho_sp):.0f} 次到 1e-8")
bd = xs[np.argmax(g >= gam * P @ Vs - 1e-12)]
print(f"    离散监控（每天看一次）的退出阈值 {bd:.2f}%，连续时间 b* = {bstar:.2f}%；V(x0) 离散 {np.interp(x0, xs, Vs):.4f}")

# ---------------------------------------------------------------- [6] 有限差分解 HJB 变分不等式
print("\n[6] 有限差分：min(rV - LV, V - g) = 0")
def fd(n, b_init=None):
    zz = np.linspace(-6, 6, n); hh = zz[1] - zz[0]; xx = seq * zz; gg = xx - cp
    # 标准化变量 z：L V = κ V'' - κ z V' - r V，漂移用迎风差分；AV = -LV 是三对角矩阵
    lo = kap / hh ** 2 + np.maximum(kap * zz, 0) / hh    # 系数乘 V_{i-1}
    up = kap / hh ** 2 + np.maximum(-kap * zz, 0) / hh   # 系数乘 V_{i+1}
    dg = lo + up + rd                                   # AV_i = dg V_i - lo V_{i-1} - up V_{i+1}
    dg[0] = up[0] + rd; lo[0] = 0                       # 左端反射（V'=0）
    stop = np.zeros(n, bool); stop[-1] = True              # 初始策略：只在右端点停止
    if b_init is not None: stop = xx >= b_init             # 嵌套网格：用粗网格的边界作初值
    for it in range(100):                               # Howard 策略迭代：每行取 min(AV, V-g) 中较小者
        ab = np.zeros((3, n))
        ab[0, 1:] = np.where(stop[:-1], 0, -up[:-1]); ab[1] = np.where(stop, 1, dg); ab[2, :-1] = np.where(stop[1:], 0, -lo[1:])
        V = linalg.solve_banded((1, 1), ab, np.where(stop, gg, 0.0))
        AV = dg * V; AV[1:] -= lo[1:] * V[:-1]; AV[:-1] -= up[:-1] * V[1:]
        new = (V - gg) < AV; new[-1] = True
        if (new == stop).all(): break
        stop = new
    return xx, V, xx[np.argmax(stop)], it + 1

bprev = None
for n in [61, 121, 241, 481, 961]:
    xx, Vf, bf, nit = fd(n, bprev); bprev = bf
    sel = xx < bstar - 0.5
    Va = np.array([(bstar - cp) * F(v) / F(bstar) for v in xx[sel][::max(1, n // 60)]])
    err = np.abs(Vf[sel][::max(1, n // 60)] - Va).max()
    print(f"    n = {n:4d}: 停止边界 {bf:.4f}%，|V_FD - V| ≤ {err:.2e}，Howard {nit} 次")
print(f"    不用嵌套初值、直接解 n = 481：Howard {fd(481)[3]} 次（边界每次只移动一格）")

# ---------------------------------------------------------------- [7] Merton 组合问题
print("\n[7] Merton：BTC 超额收益 20%/年、σ = 60%、r = 4%（假设）")
ex, sg, rf = 0.20, 0.60, 0.04
for gma in [1, 2, 5]:
    pi = ex / (gma * sg ** 2)
    print(f"    γ = {gma}: π* = {pi:.4f}，确定性等价收益率 {rf + ex ** 2 / (2 * gma * sg ** 2):.4%}")
gK = lambda p: rf + p * ex - p * p * sg ** 2 / 2
print(f"    对数增长率 g(π)：π_K {gK(ex / sg ** 2):.4f}，2π_K {gK(2 * ex / sg ** 2):.4f}（= r）")
def pi_discrete(gma, D):
    mu_l = (rf + ex - sg ** 2 / 2) * D; sl = sg * np.sqrt(D); R = np.exp(rf * D) - 1
    def negEU(p):
        f = lambda zq: ((1 + R + p * (np.exp(mu_l + sl * zq) - 1 - R)) ** (1 - gma)) * stats.norm.pdf(zq)
        v = integrate.quad(f, -12, 12, limit=200)[0]
        return -v / (1 - gma) if gma != 1 else None
    if gma == 1:
        negEU = lambda p: -integrate.quad(lambda zq: np.log(1 + R + p * (np.exp(mu_l + sl * zq) - 1 - R)) * stats.norm.pdf(zq), -12, 12)[0]
    return optimize.minimize_scalar(negEU, bounds=(0, 0.999), method="bounded", options={"xatol": 1e-9}).x
for D in [1.0, 1 / 12, 1 / 365]:
    print(f"    再平衡间隔 Δ = {D:.4f} 年：γ=2 时 π_Δ = {pi_discrete(2, D):.4f}")
# MC：π* 下 E[W_T^{1-γ}] 与 HJB 值函数
gma, Tm2, steps, npth = 2, 1.0, 252, 20000
pi = ex / (gma * sg ** 2); dtm = Tm2 / steps
lw = np.zeros(npth)
for _ in range(steps):
    lw += (rf + pi * ex - pi ** 2 * sg ** 2 / 2) * dtm + pi * sg * np.sqrt(dtm) * rng.standard_normal(npth)
rho = rf + ex ** 2 / (2 * gma * sg ** 2)
print(f"    E[W_T^(1-γ)]：HJB exp((1-γ)ρT) = {np.exp((1 - gma) * rho * Tm2):.4f}，MC {np.exp((1 - gma) * lw).mean():.4f}")

# ---------------------------------------------------------------- [8] 随机 LQR：对冲客户流带来的库存
print("\n[8] 随机 LQR：x' = x - u + ε，成本 q x² + η u²")
q, eta, s = 1.0, 2.0, 1.0
Pq = (q + np.sqrt(q * q + 4 * q * eta)) / 2; kq = Pq / (eta + Pq)
cost = lambda kk: (q + eta * kk * kk) * s * s / (kk * (2 - kk))
print(f"    Riccati P = {Pq:.4f}，对冲比例 k* = {kq:.4f}，每步平均成本 P s² = {Pq * s * s:.4f} = cost(k*) {cost(kq):.4f}")
print(f"    全部对冲 k=1：{cost(1.0):.4f}；k=0.25：{cost(0.25):.4f}")
Tn = 200_000; eps = rng.standard_normal(Tn) * s
for kk in [kq, 1.0]:
    xk, tot = 0.0, 0.0
    for t in range(Tn):
        u = kk * xk; tot += q * xk * xk + eta * u * u; xk = xk - u + eps[t]
    print(f"    MC k = {kk:.2f}: 平均成本 {tot / Tn:.4f}")
print(f"    数值最小化 cost(k)：k = {optimize.minimize_scalar(cost, bounds=(0.01, 1.99), method='bounded').x:.4f}")

# ---------------------------------------------------------------- [9] Almgren–Chriss = 有终端约束的 LQR
print("\n[9] Almgren–Chriss 的 Riccati 递推")
def ac_dp(X, N, T, lam, sig_p=500.0, et=2.5):
    tau = T / N; e_ = et / tau; Q = lam * sig_p ** 2 * tau
    a = np.zeros(N + 1); a[N - 1] = e_
    for k in range(N - 2, -1, -1):
        a[k] = e_ * (Q + a[k + 1]) / (e_ + Q + a[k + 1])
    x = [X]
    for k in range(N - 1):
        x.append(e_ * x[-1] / (e_ + Q + a[k + 1]))
    return np.array(x + [0.0])
print("    N=2, T=2h, λ=1e-5：x =", np.round(ac_dp(100, 2, 2.0, 1e-5), 4))
N, T, lam = 20, 5.0, 1e-5
tau = T / N; kt2 = lam * 500 ** 2 / 2.5; kap_ac = np.arccosh(1 + kt2 * tau ** 2 / 2) / tau
tk = np.arange(N + 1) * tau
closed = 100 * np.sinh(kap_ac * (T - tk)) / np.sinh(kap_ac * T)
print(f"    N=20, T=5h：DP 与 sinh 闭式的最大差 {np.abs(ac_dp(100, N, T, lam) - closed).max():.2e}，κ = {kap_ac:.4f}/小时")
