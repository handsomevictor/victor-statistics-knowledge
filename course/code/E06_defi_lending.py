"""E06 DeFi 借贷、清算级联与稳定币：健康因子与清算、利用率利率曲线、清算拍卖、清算级联的不动点与放大倍数、
预言机延迟与操纵成本、稳定币脱锚（OU + 跳跃）、挤兑的全局博弈阈值、Merton 结构化违约模型与违约距离、
健康因子分布的风险度量。

只用 numpy / scipy。所有数据都是模拟的；协议参数（清算阈值、清算奖励、利率曲线拐点等）都是假设值，
只取与主流借贷协议同一量级，不对应任何协议某个版本的真实配置。价格 3 000 等是便于手算的假设数字。
"""
import numpy as np
from scipy import stats, optimize, signal

np.set_printoptions(precision=4, suppress=True)
Phi, Phinv = stats.norm.cdf, stats.norm.ppf
rng = np.random.default_rng(6)

# ---------------------------------------------------------------- [1] 健康因子与一次清算
print("[1] 健康因子与一次清算（算例 1）")
C, P0, D = 10.0, 3000.0, 18000.0          # 抵押 10 ETH，价格 3000 USD，借 18000 USDC
LT, LTV, phi, bonus = 0.825, 0.80, 0.5, 0.05
HF = lambda c, p, d: c * p * LT / d
print(f"    最大可借 {C * P0 * LTV:.0f}；HF = {C * P0 * LT:.0f}/{D:.0f} = {HF(C, P0, D):.4f}")
P_liq = D / (C * LT)
print(f"    P_liq = D/(C·LT) = {P_liq:.2f}，距离 {1 - P_liq / P0:.4%} = 1 − 1/HF")
P1 = 2100.0
print(f"    P = {P1:.0f}：HF = {HF(C, P1, D):.4f} < 1")
R = phi * D; seize = R * (1 + bonus) / P1
C2, D2 = C - seize, D - R
print(f"    偿还 {R:.0f}，拿走 {seize:.4f} ETH，毛利 {seize * P1 - R:.1f}")
print(f"    清算后 C = {C2:.4f}，D = {D2:.0f}，HF = {HF(C2, P1, D2):.4f}，新清算价 {D2 / (C2 * LT):.2f}")
print(f"    死亡线 (1+b)LT = {(1 + bonus) * LT:.5f}，资不抵债线 LT = {LT}")
ratio = (1 - phi) / (1 - phi * (1 + bonus) * LT)
print(f"    再次清算价 / P_liq = (1−φ)/(1−φ(1+b)LT) = {ratio:.4f} → {P_liq * ratio:.2f}")
for h in [0.95, 0.90, 0.85, 0.80]:   # 在 HF = h 处清算一次后的 HF
    x = h * D                         # x = C·P·LT
    print(f"      HF {h:.2f} → HF' = {(x - R * (1 + bonus) * LT) / (D - R):.4f}")

# ---------------------------------------------------------------- [2] 利率曲线
print("\n[2] 利率曲线（算例 2）与提款冲击")
U_opt, r0, s1, s2, RF = 0.8, 0.0, 0.04, 0.60, 0.10
def r_borrow(U):
    U = np.asarray(U, float)
    return np.where(U <= U_opt, r0 + s1 * U / U_opt, r0 + s1 + s2 * (U - U_opt) / (1 - U_opt))
r_supply = lambda U: r_borrow(U) * U * (1 - RF)
for U in [0.6, 0.8, 0.9, 0.95]:
    print(f"    U = {U:.2f}：r_b = {float(r_borrow(U)):.4f}，r_s = {float(r_supply(U)):.4f}")
S, B = 100.0, 80.0
paid = float(r_borrow(B / S)) * B; got = float(r_supply(B / S)) * S
print(f"    守恒：付息 {paid:.4f} = 存款人 {got:.4f} + 储备 {paid * RF:.4f}")
print(f"    APR 0.34 → APY e^0.34 − 1 = {np.expm1(0.34):.4f}")
W, eps = 10.0, 0.5                    # 大户提走 10（百万），借款需求弹性 0.5
demand = lambda r: B * (r / float(r_borrow(B / S))) ** (-eps)
S2 = S - W
U_imm = B / S2
print(f"    提款 {W:.0f}：瞬时 U = {U_imm:.4f}，r_b = {float(r_borrow(U_imm)):.4f}")
U_eq = optimize.brentq(lambda U: U * S2 - demand(float(r_borrow(U))), 0.5, 0.999)
print(f"    新均衡（ε = 0.5）：U* = {U_eq:.4f}，r_b = {float(r_borrow(U_eq)):.4f}，借款 {U_eq * S2:.3f}")

# ---------------------------------------------------------------- [3] 清算拍卖
print("\n[3] 固定奖励 vs 荷兰式拍卖（成本 ~ U(0.5%, 4%)）")
c_lo, c_hi, b_fix, n_mc = 0.005, 0.04, 0.05, 200000
for N in [1, 2, 5, 10]:
    c = rng.uniform(c_lo, c_hi, size=(n_mc, N))
    c1 = c.min(1)
    dutch = c1 + (c_hi - c1) / N                  # 一价（荷兰式）对称均衡：β(c) = c + (c_hi − c)/N
    c2 = np.sort(c, 1)[:, 1] if N > 1 else np.full(n_mc, c_hi)
    print(f"    N = {N:>2}：荷兰式 {dutch.mean():.5f}，E[c_(2)] = {c_lo + 2 * (c_hi - c_lo) / (N + 1):.5f}，"
          f"二价 {c2.mean():.5f}；固定 {b_fix}，可争夺租金 {b_fix - c1.mean():.5f}")
c_hi_s = 0.08
c = rng.uniform(c_lo, c_hi_s, size=(n_mc, 5))
print(f"    c_hi = {c_hi_s}、N = 5：无人清算 {np.mean(c.min(1) > b_fix):.4f}"
      f"（理论 {((c_hi_s - b_fix) / (c_hi_s - c_lo)) ** 5:.4f}）")

# ---------------------------------------------------------------- [4] 清算级联
print("\n[4] 清算级联 x = δ0 + λS(x)（算例 3）")
V, Depth, dmax = 200.0, 2000.0, 0.40       # 可被清算抛售的抵押品 2 亿美元；线性冲击：卖出 Q 使价格下跌 Q/Depth
def fixed_point(f, x0, tol=1e-12, it=100000):
    x = x0; path = [x]
    for _ in range(it):
        xn = f(x); path.append(xn)
        if abs(xn - x) < tol: break
        x = xn
    return xn, path
def S_mix(x, w, dc=0.10, sc=0.01):        # 抵押集中度 w：比例 w 的清算距离集中在 dc 附近
    return V * ((1 - w) * np.clip(x / dmax, 0, 1) + w * Phi((x - dc) / sc))
d0 = 0.06
xs, path = fixed_point(lambda x: d0 + S_mix(x, 0.0) / Depth, d0)
print(f"    d ~ U(0, 0.4)：λs = {V / (Depth * dmax):.3f}，δ0/(1 − λs) = {d0 / (1 - V / (Depth * dmax)):.4f}")
print(f"    迭代 {len(path) - 1} 步 x* = {xs:.6f}，M = {xs / d0:.4f}；前 5 步 {np.array(path[:5])}")
print(f"    抛售 {S_mix(xs, 0):.2f}，冲击 {S_mix(xs, 0) / Depth:.4f}")
for w in [0.0, 0.2, 0.3, 0.5]:
    out = [fixed_point(lambda x: dd + S_mix(x, w) / Depth, dd)[0] for dd in [0.04, 0.06, 0.08]]
    print(f"    w = {w:.1f}（簇斜率 {0.1 * w / (0.01 * np.sqrt(2 * np.pi)):.2f}）：δ0 = 4/6/8% → x* = "
          + " / ".join(f"{x:.4f}" for x in out) + "；M = " + " / ".join(f"{x / dd:.2f}" for x, dd in zip(out, [0.04, 0.06, 0.08])))
# 离散头寸的模拟：3000 个头寸，规模对数正态
Np = 3000
size = rng.lognormal(0, 1, Np); size *= V / size.sum()
dist = rng.uniform(0, dmax, Np)
x, rounds = d0, 0
while True:
    xn = d0 + size[dist <= x].sum() / Depth
    if xn - x < 1e-12: break
    x, rounds = xn, rounds + 1
print(f"    3000 个离散头寸：{rounds} 轮后 x = {x:.4f}")
# 平方根冲击：I(Q) = a√Q，a 使 I(40) = 2%
a = 0.02 / np.sqrt(40.0)
xq, _ = fixed_point(lambda x: d0 + a * np.sqrt(S_mix(x, 0.0)), d0)
print(f"    平方根冲击 {a:.5f}√Q：x* = {xq:.4f}，M = {xq / d0:.3f}")

# ---------------------------------------------------------------- [5] 预言机
print("\n[5] 预言机滞后与操纵成本")
sig_a, minutes, theta = 0.8, 1440, 0.005
dt = 1 / (365 * 1440)
n_path = 2000
z = rng.standard_normal((n_path, minutes)) * sig_a * np.sqrt(dt)
logp = np.cumsum(z, 1)
err = np.empty(n_path)
for i in range(n_path):
    o = 0.0; m = 0.0
    for t in range(minutes):
        if abs(logp[i, t] - o) > np.log1p(theta): o = logp[i, t]
        m = max(m, abs(logp[i, t] - o))
    err[i] = m
print(f"    θ = {theta:.1%}：日内最大 |log(P/P_o)| 均值 {err.mean():.5f}，最大 {err.max():.5f}，界 {np.log1p(theta):.5f}")
y_pool = 10.0                       # 池子 USDC 一侧 1000 万美元
for r in [1.1, 1.5, 2.0]:
    x0_, y0_ = y_pool / 1.0, y_pool # 价格 1
    x1_, y1_ = x0_ / np.sqrt(r), y0_ * np.sqrt(r)
    cost_direct = (y1_ - y0_) - (x0_ - x1_) * 1.0
    print(f"    r = {r}：付出 {y1_ - y0_:.4f}，得到 {x0_ - x1_:.4f}，成本 {cost_direct:.4f}"
          f"，闭式 {y_pool * (r ** 0.25 - r ** -0.25) ** 2:.4f}")
C0, ltv_m = 5.0, 0.75
r_ = 2.0
profit = ltv_m * C0 * r_ - C0 - y_pool * (r_ ** 0.25 - r_ ** -0.25) ** 2
print(f"    C0 = {C0}、LTV {ltv_m}、r = 2：借出 {ltv_m * C0 * r_:.2f}，利润 {profit:.4f}")

# ---------------------------------------------------------------- [6] 稳定币脱锚
print("\n[6] OU + 跳跃（bp，天）")
hl, sd_stat, lam_y, mJ = 0.25, 10.0, 6.0, 80.0
kappa = np.log(2) / hl
sigma = sd_stat * np.sqrt(2 * kappa)
lam = lam_y / 365
mean_th = -lam * mJ / kappa
var_th = (sigma ** 2 + lam * 2 * mJ ** 2) / (2 * kappa)
print(f"    κ = {kappa:.4f}，σ = {sigma:.3f}，λ = {lam_y}/年，m = {mJ}")
h, n_steps = 1 / 96, 96 * 365 * 400         # 15 分钟一步，400 年（跳跃稀少，需要长路径）
phi_ = np.exp(-kappa * h); sd_eps = sigma * np.sqrt((1 - phi_ ** 2) / (2 * kappa))
eps_ = rng.standard_normal(n_steps) * sd_eps
jumps = (rng.random(n_steps) < lam * h) * -rng.exponential(mJ, n_steps)
X = signal.lfilter([1.0], [1.0, -phi_], eps_ + jumps)   # X_t = φ X_{t−1} + ε_t + J_t（精确 AR(1) 离散化 + 跳跃）
print(f"    {n_steps:,} 步，跳跃 {int((jumps < 0).sum())} 次")
print(f"    均值：理论 {mean_th:.4f}，模拟 {X.mean():.4f}")
print(f"    方差：理论 {var_th:.3f}（无跳跃 {sd_stat ** 2:.1f}），模拟 {X.var():.3f}")
for thr in [-30, -50, -100]:
    print(f"    P(X < {thr})：模拟 {np.mean(X < thr):.2e}，正态 {Phi((thr - mean_th) / np.sqrt(var_th)):.2e}")

# ---------------------------------------------------------------- [7] 全局博弈
print("\n[7] 全局博弈阈值")
def thresholds(c, sig, y, tau, grid=200001):
    th = np.linspace(1e-6, 1 - 1e-6, grid)
    xs_ = th + sig * Phinv(th)                                 # 临界量条件
    prec = 1 / tau ** 2 + 1 / sig ** 2
    m = (y / tau ** 2 + xs_ / sig ** 2) / prec
    G = (th - m) * np.sqrt(prec) - Phinv(1 - c)                # 边际持有者无差异
    idx = np.where(np.sign(G[:-1]) != np.sign(G[1:]))[0]
    return [optimize.brentq(lambda t: (t - (y / tau ** 2 + (t + sig * Phinv(t)) / sig ** 2) / prec) * np.sqrt(prec) - Phinv(1 - c),
                            th[i], th[i + 1]) for i in idx]
c_run = 0.3
print(f"    均匀先验：θ* = c = {c_run}，σ = 0.05 时 x* = {c_run + 0.05 * Phinv(c_run):.4f}")
print(f"    数值求根 θ* = {[round(v, 4) for v in thresholds(c_run, 0.05, 0.6, 1e6)]}")
y_pub, tau_ = 0.3, 0.2
print(f"    y = {y_pub}、τ = {tau_}；√(2π)τ² = {np.sqrt(2 * np.pi) * tau_ ** 2:.4f}")
for sig_ in [0.01, 0.05, 0.1, 0.2]:
    print(f"      σ = {sig_:<5}：θ* = {[round(v, 4) for v in thresholds(c_run, sig_, y_pub, tau_)]}")
th_true, sig_s, Nh = 0.28, 0.05, 5000
xstar = c_run + sig_s * Phinv(c_run)
xi = th_true + sig_s * rng.standard_normal(Nh)
print(f"    θ = {th_true}：退出比例 {np.mean(xi < xstar):.4f}，理论 {Phi((xstar - th_true) / sig_s):.4f}"
      f"，{'崩溃' if np.mean(xi < xstar) > th_true else '存活'}")

# ---------------------------------------------------------------- [8] Merton
print("\n[8] Merton（算例 4）")
def bs_call(V0, K, T, r, s):
    d1 = (np.log(V0 / K) + (r + s ** 2 / 2) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    return V0 * Phi(d1) - K * np.exp(-r * T) * Phi(d2), d1, d2
V0, K, T, r, sV, mu = 120.0, 100.0, 1.0, 0.04, 0.25, 0.10
E0, d1, d2 = bs_call(V0, K, T, r, sV)
D0 = V0 - E0
put = K * np.exp(-r * T) * Phi(-d2) - V0 * Phi(-d1)
DD = (np.log(V0 / K) + (mu - sV ** 2 / 2) * T) / (sV * np.sqrt(T))
print(f"    d1 = {d1:.4f}，d2 = {d2:.4f}；E = {E0:.4f}，D = {D0:.4f}")
print(f"    Ke^(−rT) − P = {K * np.exp(-r * T):.4f} − {put:.4f} = {K * np.exp(-r * T) - put:.4f}")
print(f"    利差 = {-np.log(D0 / K) / T - r:.5f}")
print(f"    DD = {DD:.4f}，N(−DD) = {Phi(-DD):.4f}，N(−d2) = {Phi(-d2):.4f}")
VT = V0 * np.exp((mu - sV ** 2 / 2) * T + sV * np.sqrt(T) * rng.standard_normal(400000))
print(f"    MC P(V_T < K) = {np.mean(VT < K):.4f}")
sE = Phi(d1) * sV * V0 / E0
print(f"    σ_E = {sE:.4f}（{sE / sV:.3f} 倍）")
def kmv(E_obs, sE_obs):
    f = lambda v: [bs_call(v[0], K, T, r, v[1])[0] - E_obs, Phi(bs_call(v[0], K, T, r, v[1])[1]) * v[1] * v[0] / E_obs - sE_obs]
    return optimize.fsolve(f, [E_obs + K, sE_obs * E_obs / (E_obs + K)])
v_hat = kmv(E0, sE)
print(f"    KMV 反解：V = {v_hat[0]:.4f}，σ_V = {v_hat[1]:.4f}")
# 借贷头寸：连续监控的清算障碍（首达概率，回顾 D02）
hf0, s_eth, Td = 1.3, 0.8, 30 / 365
b_ = np.log(1 / hf0); nu = -s_eth ** 2 / 2
pfp = Phi((b_ - nu * Td) / (s_eth * np.sqrt(Td))) + np.exp(2 * nu * b_ / s_eth ** 2) * Phi((b_ + nu * Td) / (s_eth * np.sqrt(Td)))
print(f"    HF {hf0}、σ 80%、30 天首达概率 {pfp:.4f}（终点 {Phi((b_ - nu * Td) / (s_eth * np.sqrt(Td))):.4f}）")

# ---------------------------------------------------------------- [9] 风险度量
print("\n[9] 一天的清算量与坏账")
Nb = 2000
hf_b = 1 + rng.lognormal(np.log(0.35), 0.7, Nb)        # HF − 1 对数正态，中位数 1.35
debt_b = rng.lognormal(0, 1.2, Nb); debt_b *= 1000 / debt_b.sum()   # 总债务 10 亿美元
coll_b = hf_b * debt_b / LT                             # 价格归一化为 1 时的抵押价值
dist_b = 1 - 1 / hf_b
sell_b = debt_b * phi * (1 + bonus)                     # 一次清算抛售的抵押品价值
print(f"    HF 中位数 {np.median(hf_b):.3f}，HF < 1.1 占比 {debt_b[hf_b < 1.1].sum() / 1000:.4f}")
for x in [0.05, 0.10, 0.20]:
    print(f"    跌 {x:.0%}：可清算债务 {debt_b[dist_b <= x].sum():.2f}，抛售 {sell_b[dist_b <= x].sum():.2f}")
order = np.argsort(dist_b)
d_sorted, sell_cum = dist_b[order], np.cumsum(sell_b[order])
S_book = lambda x: np.where(x < d_sorted[0], 0.0, sell_cum[np.clip(np.searchsorted(d_sorted, x, side="right") - 1, 0, None)])
def one_day(R_, sig_d=0.8, lam_j=12.0, mu_j=-0.18, sd_j=0.06, depth=5000.0, n=20000):
    h_ = 1 / 365
    diff = R_.standard_normal(n) * sig_d * np.sqrt(h_) - sig_d ** 2 * h_ / 2
    jump = np.where(R_.random(n) < 1 - np.exp(-lam_j * h_), R_.normal(mu_j, sd_j, n), 0.0)
    p1 = np.exp(np.minimum(diff, 0.0))          # 连续下跌部分：头寸在越过清算价时被及时清算
    p2 = p1 * np.exp(np.minimum(jump, 0.0))     # 跳跃（缺口）：越过的头寸只能按跳后价格处理
    x = 1 - p2
    for _ in range(500):                        # 级联：x = (1 − p2) + S(x)/depth 的最小不动点
        x = 1 - p2 + S_book(x) / depth
    bad = np.array([np.maximum(debt_b[g] - coll_b[g] * q, 0).sum()
                    for g, q in zip([(dist_b > 1 - a_) & (dist_b <= 1 - b2) for a_, b2 in zip(p1, p2)], p2)])
    return bad, S_book(x), x
def es(z_, q=0.99):
    k = int(np.ceil((1 - q) * len(z_))); return np.sort(z_)[-k:].mean()
bad, liq, xdrop = one_day(rng)
print(f"    有坏账的情景占比 {np.mean(bad > 0):.4f}")
for nm, z_ in [("坏账", bad), ("清算抛售", liq), ("跌幅%", 100 * xdrop)]:
    print(f"    {nm}：均值 {z_.mean():.3f}，VaR99 {np.quantile(z_, 0.99):.3f}，ES99 {es(z_):.3f}")
bad0, _, _ = one_day(rng, lam_j=0.0, n=5000)
print(f"    无跳跃时坏账最大值 {bad0.max():.3f}")
