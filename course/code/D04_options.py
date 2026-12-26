"""D04 期权定价与波动率：看涨看跌平价、二叉树与风险中性定价、Black–Scholes、希腊字母、
delta 对冲的统计学、隐含波动率反解、跳扩散导致的微笑、方差风险溢价、已实现波动率估计量。

只用 numpy / scipy。场景：BTC 期权（以 USD 计价），一年按 365 天（加密市场 7×24 交易）。
所有价格路径都是模拟的，参数只取量级（BTC 年化波动率约 40–80%，随时期变化很大），不对应任何真实行情。
"""
import numpy as np
from scipy import stats, optimize, integrate
from scipy.stats import norm

rng = np.random.default_rng(4)
np.set_printoptions(precision=4, suppress=True)
Y = 365.0


def bs(S, K, T, sig, r=0.0, kind="call"):
    """Black–Scholes 价格（无股息；加密现货无股息，r 取 USD 利率）。"""
    S, K, T, sig = map(np.asarray, (S, K, T, sig))
    sT = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / sT
    d2 = d1 - sT
    if kind == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def greeks(S, K, T, sig, r=0.0):
    sT = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / sT
    d2 = d1 - sT
    pdf = norm.pdf(d1)
    return dict(delta=norm.cdf(d1), gamma=pdf / (S * sT), vega=S * pdf * np.sqrt(T),
                theta=-S * pdf * sig / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2),
                rho=K * T * np.exp(-r * T) * norm.cdf(d2), d1=d1, d2=d2)


# ---------------------------------------------------------------
print("[1] 看涨看跌平价 C − P = S − K·e^{−rT}（与波动率无关）")
S0, K0, T0 = 60000.0, 60000.0, 30 / Y
for r, sig in [(0.0, 0.6), (0.05, 0.6), (0.05, 1.2)]:
    c, p = bs(S0, 55000, T0, sig, r), bs(S0, 55000, T0, sig, r, "put")
    print(f"    r={r:.2f}, σ={sig}: C={c:9.2f}, P={p:9.2f}, C−P={c - p:9.2f}, S−Ke^(−rT)={S0 - 55000 * np.exp(-r * T0):9.2f}")
# 币本位（反向）期权：BTC 计价的权利金 = USD 价格 / 现货
c_usd = bs(S0, K0, T0, 0.6)
print(f"    币本位看涨：收益 (S_T−K)^+/S_T BTC，今日价值 = C_USD/S0 = {c_usd:.2f}/{S0:.0f} = {c_usd / S0:.5f} BTC")
# 以 BTC 为计价物的测度下 ln S_T 的漂移是 +σ²/2（测度变换），直接对 BTC 收益求期望
ST = S0 * np.exp(+0.5 * 0.36 * T0 + 0.6 * np.sqrt(T0) * rng.standard_normal(400000))
inv_mc = np.mean(np.maximum(ST - K0, 0) / ST)
print(f"    蒙特卡洛（BTC 计价物测度下 E[(S_T−K)^+/S_T]，40 万条）：{inv_mc:.5f} ± {1.96 * np.std(np.maximum(ST - K0, 0) / ST) / np.sqrt(len(ST)):.5f} BTC")

# ---------------------------------------------------------------
print("\n[2] 单期二叉树：S=100，u=1.2，d=0.9，r=0，K=100 的看涨期权")
S, u, d, r, K = 100.0, 1.2, 0.9, 0.0, 100.0
Cu, Cd = max(S * u - K, 0), max(S * d - K, 0)
Delta = (Cu - Cd) / (S * u - S * d)
B = (Cu - Delta * S * u) * np.exp(-r)
q = (np.exp(r) - d) / (u - d)
print(f"    Cu={Cu:.1f}, Cd={Cd:.1f}；复制：Δ=(Cu−Cd)/(Su−Sd)={Delta:.4f} 股，借款 B={B:.2f}")
print(f"    复制成本 ΔS+B = {Delta * S + B:.4f}；风险中性 q=(e^r−d)/(u−d)={q:.4f}，e^(−r)[q·Cu+(1−q)·Cd]={np.exp(-r) * (q * Cu + (1 - q) * Cd):.4f}")
for p in [0.3, 0.5, 0.8]:
    print(f"    真实概率 p={p}：期望收益贴现 {p * Cu + (1 - p) * Cd:.2f} ≠ 价格 {Delta * S + B:.4f}；股票期望收益 {p * u + (1 - p) * d - 1:+.3f}")

# ---------------------------------------------------------------
print("\n[3] 多期二叉树（CRR）：收敛到 Black–Scholes；美式看跌的提前行权")


def crr(S, K, T, sig, r, N, kind="call", american=False):
    dt = T / N
    u = np.exp(sig * np.sqrt(dt)); d = 1 / u
    q = (np.exp(r * dt) - d) / (u - d); disc = np.exp(-r * dt)
    j = np.arange(N + 1)
    ST = S * u ** (N - j) * d ** j
    V = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)
    for n in range(N - 1, -1, -1):
        V = disc * (q * V[:-1] + (1 - q) * V[1:])
        if american:
            Sn = S * u ** (n - np.arange(n + 1)) * d ** np.arange(n + 1)
            V = np.maximum(V, (Sn - K) if kind == "call" else (K - Sn))
    return V[0]


ref = bs(S0, K0, T0, 0.6)
print(f"    BS 参考价（S=K=60000，σ=0.6，T=30 天，r=0）：{ref:.4f}")
for N in [1, 2, 10, 11, 50, 51, 200, 201, 1000]:
    v = crr(S0, K0, T0, 0.6, 0.0, N)
    print(f"    N={N:>4}：CRR={v:10.4f}，误差={v - ref:+9.4f}，N×误差={N * (v - ref):+10.2f}")
Tp, rp, Kp = 180 / Y, 0.05, 66000.0
eu = bs(S0, Kp, Tp, 0.6, rp, "put")
am = crr(S0, Kp, Tp, 0.6, rp, 2000, "put", True)
am_r0 = crr(S0, Kp, Tp, 0.6, 0.0, 2000, "put", True)
eu_crr = crr(S0, Kp, Tp, 0.6, rp, 2000, "put", False)
print(f"    看跌 K=66000，T=180 天，r=5%：欧式 BS {eu:.2f}，美式 CRR(2000) {am:.2f}，提前行权溢价 {am - eu:.2f}（与同为 2000 步的欧式二叉树 {eu_crr:.2f} 相比：{am - eu_crr:.2f}）")
print(f"    同样的美式看跌但 r=0：{am_r0:.2f}，欧式 {bs(S0, Kp, Tp, 0.6, 0.0, 'put'):.2f}（r=0 时提前行权没有价值）")
print(f"    美式看涨（无股息，r=5%）：{crr(S0, K0, Tp, 0.6, rp, 2000, 'call', True):.2f} vs 欧式 BS {bs(S0, K0, Tp, 0.6, rp):.2f}（相等：永远不提前行权）")

# ---------------------------------------------------------------
print("\n[4] Black–Scholes 算例：S=K=60000，σ=0.6，T=30/365，r=0")
g = greeks(S0, K0, T0, 0.6)
print(f"    σ√T = {0.6 * np.sqrt(T0):.5f}；d1 = {g['d1']:.5f}，d2 = {g['d2']:.5f}")
print(f"    N(d1) = {norm.cdf(g['d1']):.5f}，N(d2) = {norm.cdf(g['d2']):.5f}；C = {ref:.2f} USD = {ref / S0 * 100:.3f}% 现货")
print(f"    平值近似 C ≈ S·σ√T/√(2π) = {S0 * 0.6 * np.sqrt(T0) / np.sqrt(2 * np.pi):.2f}")
# 风险中性期望的直接数值积分
m, s = np.log(S0) - 0.5 * 0.36 * T0, 0.6 * np.sqrt(T0)
f = lambda x: (x - K0) * stats.lognorm.pdf(x, s, scale=np.exp(m))
val, _ = integrate.quad(f, K0, S0 * 20, limit=200)
pitm, _ = integrate.quad(lambda x: stats.lognorm.pdf(x, s, scale=np.exp(m)), K0, S0 * 20)
print(f"    数值积分 E_Q[(S_T−K)^+] = {val:.2f}；Q(S_T>K) = {pitm:.5f}（= N(d2)）")
Z = rng.standard_normal(1_000_000)
STq = S0 * np.exp(-0.5 * 0.36 * T0 + 0.6 * np.sqrt(T0) * Z)
pay = np.maximum(STq - K0, 0)
print(f"    蒙特卡洛（10^6 条，Q 测度）：{pay.mean():.2f} ± {1.96 * pay.std() / 1e3:.2f}")
mu = 0.5
STp = S0 * np.exp((mu - 0.5 * 0.36) * T0 + 0.6 * np.sqrt(T0) * Z)
print(f"    若用真实漂移 μ=50%/年 求期望（错误做法）：蒙特卡洛 {np.maximum(STp - K0, 0).mean():.2f}，解析 e^(μT)·BS(r=μ) = {np.exp(mu * T0) * bs(S0, K0, T0, 0.6, mu):.2f}；P(S_T>K) = {np.mean(STp > K0):.4f}")

# ---------------------------------------------------------------
print("\n[5] 希腊字母：解析式 vs 有限差分；BS 偏微分方程 Θ + ½σ²S²Γ + rSΔ − rC = 0")
S1, K1, T1, sg, r1 = 62000.0, 60000.0, 45 / Y, 0.65, 0.04
G = greeks(S1, K1, T1, sg, r1)
h = 1.0
fd = dict(delta=(bs(S1 + h, K1, T1, sg, r1) - bs(S1 - h, K1, T1, sg, r1)) / (2 * h),
          gamma=(bs(S1 + 50, K1, T1, sg, r1) - 2 * bs(S1, K1, T1, sg, r1) + bs(S1 - 50, K1, T1, sg, r1)) / 2500,
          vega=(bs(S1, K1, T1, sg + 1e-5, r1) - bs(S1, K1, T1, sg - 1e-5, r1)) / 2e-5,
          theta=-(bs(S1, K1, T1 + 1e-6, sg, r1) - bs(S1, K1, T1 - 1e-6, sg, r1)) / 2e-6,
          rho=(bs(S1, K1, T1, sg, r1 + 1e-6) - bs(S1, K1, T1, sg, r1 - 1e-6)) / 2e-6)
for k in ["delta", "gamma", "vega", "theta", "rho"]:
    print(f"    {k:<5}：解析 {G[k]: .6g}   差分 {fd[k]: .6g}")
C1 = bs(S1, K1, T1, sg, r1)
print(f"    PDE 残差：{G['theta'] + 0.5 * sg ** 2 * S1 ** 2 * G['gamma'] + r1 * S1 * G['delta'] - r1 * C1:.2e}")
print(f"    交易员单位：vega {G['vega'] / 100:.2f} USD/波动率点，theta {G['theta'] / Y:.2f} USD/天，rho {G['rho'] / 100:.2f} USD/1% 利率")

# ---------------------------------------------------------------
print("\n[6] 一次 delta 对冲调整：卖出 1 张平值看涨（同 [4]），一天后 BTC 涨到 61500")
g0 = greeks(S0, K0, T0, 0.6)
C_new = bs(61500.0, K0, 29 / Y, 0.6)
opt_pnl = ref - C_new
hed_pnl = g0["delta"] * 1500
theta_day = g0["theta"] / Y
print(f"    初始：卖出收 {ref:.2f}，买入 Δ = {g0['delta']:.4f} BTC")
print(f"    一天后看涨价 {C_new:.2f}：期权空头 P&L {opt_pnl:+.2f}，现货对冲 P&L {hed_pnl:+.2f}，合计 {opt_pnl + hed_pnl:+.2f}")
print(f"    Γ–Θ 近似：−½Γ(ΔS)² − Θ·Δt = −½×{g0['gamma']:.4e}×1500² + {-theta_day:.2f} = {-0.5 * g0['gamma'] * 1500 ** 2 - theta_day:+.2f}")
print(f"    盈亏平衡的单日波动 σS√Δt = {0.6 * S0 * np.sqrt(1 / Y):.1f} USD（{0.6 * np.sqrt(1 / Y) * 100:.2f}%）")
g1 = greeks(61500.0, K0, 29 / Y, 0.6)
print(f"    再平衡：新 Δ = {g1['delta']:.4f}，需再买入 {g1['delta'] - g0['delta']:.4f} BTC（{(g1['delta'] - g0['delta']) * 61500:.0f} USD）")

# ---------------------------------------------------------------
print("\n[7] 离散 delta 对冲的误差分布（卖出平值看涨，30 天，σ_实现 = σ_隐含 = 60%）")


def hedge_sim(N, sig_r, sig_i, n_paths, rng, hedge_sig=None, cost=0.0, S=S0, K=K0, T=T0):
    """卖出 1 张看涨、按 hedge_sig 计算 delta 离散对冲到期；r=0。返回到期 P&L（USD）。"""
    hs = sig_i if hedge_sig is None else hedge_sig
    dt = T / N
    St = np.full(n_paths, S)
    cash = bs(S, K, T, sig_i) * np.ones(n_paths)          # 按隐含波动率收到的权利金
    pos = np.zeros(n_paths)
    for k in range(N):
        tau = T - k * dt
        dlt = norm.cdf((np.log(St / K) + 0.5 * hs ** 2 * tau) / (hs * np.sqrt(tau)))
        cash -= (dlt - pos) * St + cost * np.abs(dlt - pos) * St
        pos = dlt
        St = St * np.exp(-0.5 * sig_r ** 2 * dt + sig_r * np.sqrt(dt) * rng.standard_normal(n_paths))
    return cash + pos * St - np.maximum(St - K, 0)


vega0 = g0["vega"]
sds = {}
for N in [7, 30, 120, 480]:
    pnl = hedge_sim(N, 0.6, 0.6, 20000, rng)
    sds[N] = pnl.std()
    dk = np.sqrt(np.pi / 4) * vega0 * 0.6 / np.sqrt(N)
    print(f"    N={N:>4}：均值 {pnl.mean():+7.2f}，标准差 {pnl.std():7.2f}，√N×标准差 {np.sqrt(N) * pnl.std():8.0f}，"
          f"近似 √(π/4)·vega·σ/√N = {dk:7.2f}，偏度 {stats.skew(pnl):+.2f}")
print(f"    标准差之比 N=30 / N=120：{sds[30] / sds[120]:.3f}（理论 2）")
print("    已实现 ≠ 隐含：卖出时 σ_隐含 = 60%，N = 720（每小时）")
for sr in [0.45, 0.6, 0.75]:
    a = hedge_sim(720, sr, 0.6, 6000, rng)
    b = hedge_sim(720, sr, 0.6, 6000, rng, hedge_sig=sr)
    print(f"    σ_实现={sr:.2f}：按隐含 σ 对冲 均值 {a.mean():+8.1f}，sd {a.std():6.1f}；按实现 σ 对冲 均值 {b.mean():+8.1f}，sd {b.std():6.1f}；"
          f"BS(σ_i)−BS(σ_r) = {ref - bs(S0, K0, T0, sr):+8.1f}")
print("    交易成本（单边比例 k/2）：Leland 调整 σ_L² = σ²[1 + √(2/π)·k/(σ√Δt)]，k 为来回成本")
for N, kk in [(30, 0.001), (120, 0.001), (120, 0.004)]:
    pnl = hedge_sim(N, 0.6, 0.6, 20000, rng, cost=kk / 2)
    sL = 0.6 * np.sqrt(1 + np.sqrt(2 / np.pi) * kk / (0.6 * np.sqrt(T0 / N)))
    init = kk / 2 * g0["delta"] * S0
    print(f"    N={N:>4}，来回成本 k={kk * 1e4:.0f} bp：平均成本 {-pnl.mean():7.2f} USD（其中建仓 {init:.2f}，再平衡 {-pnl.mean() - init:.2f}）；Leland 价差 BS(σ_L)−BS(σ) = {bs(S0, K0, T0, sL) - ref:7.2f}（σ_L={sL:.4f}）")

# ---------------------------------------------------------------
print("\n[8] 隐含波动率反解：牛顿法、二分法与 scipy brentq")


def iv_newton(C, S, K, T, r=0.0, s0=None, tol=1e-10, it=50):
    """牛顿法。默认起点为 C(σ) 的拐点 σ* = √(2|ln(S/K)+rT|/T)（Manaster–Koehler），从那里出发单调收敛。"""
    s = max(np.sqrt(2 * abs(np.log(S / K) + r * T) / T), 0.05) if s0 is None else s0
    path = [s]
    for _ in range(it):
        g = greeks(S, K, T, s, r)
        step = (bs(S, K, T, s, r) - C) / g["vega"] if g["vega"] > 0 else np.inf
        s -= step; path.append(s)
        if not np.isfinite(s) or s <= 0: break
        if abs(step) < tol: break
    return s, path


def iv_bisect(C, S, K, T, r=0.0, lo=1e-4, hi=5.0, tol=1e-10):
    n = 0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi); n += 1
        if bs(S, K, T, mid, r) > C: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi), n


for K, T, true in [(60000, 30 / Y, 0.6), (75000, 30 / Y, 0.7), (90000, 7 / Y, 0.8)]:
    C = bs(S0, K, T, true)
    sn, path = iv_newton(C, S0, K, T)
    s_bs, p_bs = iv_newton(C, S0, K, T, s0=np.sqrt(2 * np.pi / T) * C / S0, it=8)
    sb, nb = iv_bisect(C, S0, K, T)
    sr = optimize.brentq(lambda s: bs(S0, K, T, s) - C, 1e-4, 5)
    print(f"    K={K}，T={T * Y:.0f} 天，价格 {C:.4f}：牛顿（拐点起点 {path[0]:.3f}）{sn:.8f}，{len(path) - 1} 步；二分 {sb:.8f}，{nb} 步；brentq {sr:.8f}")
    print(f"        对照：牛顿从平值近似 √(2π/T)·C/S = {p_bs[0]:.3f} 出发 → {s_bs:.4g}（{len(p_bs) - 1} 步{'，失败' if not (np.isfinite(s_bs) and abs(s_bs - true) < 1e-6) else ''}）")
print(f"    平值 Brenner–Subrahmanyam 近似 σ ≈ √(2π/T)·C/S：{np.sqrt(2 * np.pi / T0) * ref / S0:.5f}（真值 0.6）")

print("\n[9] 跳扩散（Merton）的价格反推出的隐含波动率：微笑与偏斜")


def merton(S, K, T, sig, lam, muJ, dJ, r=0.0, nmax=80):
    k = np.exp(muJ + 0.5 * dJ ** 2) - 1
    lp = lam * (1 + k)
    tot = 0.0
    for n in range(nmax):
        w = stats.poisson.pmf(n, lp * T)
        sn = np.sqrt(sig ** 2 + n * dJ ** 2 / T)
        rn = r - lam * k + n * np.log(1 + k) / T
        tot = tot + w * bs(S, K, T, sn, rn)
    return tot


def iv(C, S, K, T, r=0.0):
    f = lambda s: bs(S, K, T, s, r) - C
    return optimize.brentq(f, 1e-4, 8.0)


sig_d, lam, dJ = 0.45, 5.0, 0.12
Ks = S0 * np.exp(np.array([-0.3, -0.15, 0.0, 0.15, 0.3]))
for muJ in [0.0, -0.06]:
    prices = merton(S0, Ks, T0, sig_d, lam, muJ, dJ)
    ivs = [iv(p_, S0, k_, T0) for p_, k_ in zip(prices, Ks)]
    print(f"    λ={lam:.0f}/年，μ_J={muJ:+.2f}，δ={dJ}：总波动 {np.sqrt(sig_d ** 2 + lam * (muJ ** 2 + dJ ** 2)):.4f}；"
          f"ln(K/S)=[-0.3,-0.15,0,0.15,0.3] 的 IV = {np.array(ivs)}")
# 蒙特卡洛核对（风险中性：漂移补偿 −λk）
muJ = -0.06; k = np.exp(muJ + 0.5 * dJ ** 2) - 1
n_mc = 400000
Nj = rng.poisson(lam * T0, n_mc)
X = (-lam * k - 0.5 * sig_d ** 2) * T0 + sig_d * np.sqrt(T0) * rng.standard_normal(n_mc) + muJ * Nj + dJ * np.sqrt(Nj) * rng.standard_normal(n_mc)
STj = S0 * np.exp(X)
for K in [S0 * np.exp(-0.15), S0, S0 * np.exp(0.15)]:
    pay = np.maximum(STj - K, 0)
    print(f"    K={K:8.0f}：Merton 级数 {merton(S0, K, T0, sig_d, lam, muJ, dJ):9.2f}，蒙特卡洛 {pay.mean():9.2f} ± {1.96 * pay.std() / np.sqrt(n_mc):.2f}")
print(f"    E_Q[S_T] / S0 = {STj.mean() / S0:.5f}（鞅性检验，应为 1）")
print("    期限结构：同一跳参数下，微笑随期限变平（IV 对 ln(K/S) 的曲率）")
for Td in [7, 30, 90, 180]:
    T_ = Td / Y
    kk = np.array([-0.2, 0.0, 0.2]) * np.sqrt(Td / 30)        # 按 √T 缩放的行权价，使不同期限可比
    pr = merton(S0, S0 * np.exp(kk), T_, sig_d, lam, 0.0, dJ)
    v = [iv(p_, S0, S0 * np.exp(k_), T_) for p_, k_ in zip(pr, kk)]
    print(f"    T={Td:>3} 天：ATM IV {v[1]:.4f}，两翼平均减 ATM = {0.5 * (v[0] + v[2]) - v[1]:+.4f}")
print("    t 分布的对数收益没有矩母函数：E[e^X] = ∞，不能作为风险中性分布（价格会无穷大）")
nu = 4; xs = np.linspace(0, 200, 5)
print(f"    t4 密度 × e^x 在 x={xs} 处：{stats.t.pdf(xs, nu) * np.exp(xs)}（发散）")

# ---------------------------------------------------------------
print("\n[10] 方差风险溢价：卖出 30 天平值跨式（随机波动 + 跳跃，P 测度）")


def vrp_sim(n, rng, prem=0.05, xi=1.0, lam=2.0, muJ=-0.08, dJ=0.06, hedge=False, kappa=4.0, theta=0.36, steps=30):
    """CIR 方差 v（年化），日步长；隐含波动率 = sqrt(期望已实现方差) + prem（假设）。返回 P&L / S0。"""
    T = steps / Y; dt = T / steps
    v = rng.gamma(2 * kappa * theta / xi ** 2, xi ** 2 / (2 * kappa), n)        # 平稳分布
    ev = theta + (v - theta) * (1 - np.exp(-kappa * T)) / (kappa * T)          # 期望平均扩散方差
    fair = np.sqrt(ev + lam * (muJ ** 2 + dJ ** 2))
    siv = fair + prem
    prem_usd = bs(1.0, 1.0, T, siv) + bs(1.0, 1.0, T, siv, kind="put")
    S = np.ones(n); cash = prem_usd.copy(); pos = np.zeros(n); rv = np.zeros(n)
    for k in range(steps):
        if hedge:
            tau = T - k * dt
            d1 = (np.log(S) + 0.5 * siv ** 2 * tau) / (siv * np.sqrt(tau))
            dl = 2 * norm.cdf(d1) - 1                                          # 跨式 delta = 2N(d1) − 1
            cash -= (dl - pos) * S; pos = dl                                    # 卖出跨式的 delta 为 −dl，买入 dl 单位现货对冲
        z = rng.standard_normal(n); nj = rng.poisson(lam * dt, n)
        jump = muJ * nj + dJ * np.sqrt(nj) * rng.standard_normal(n)
        ret = -0.5 * v * dt + np.sqrt(v * dt) * z + jump
        rv += ret ** 2
        S = S * np.exp(ret)
        v = np.maximum(v + kappa * (theta - v) * dt + xi * np.sqrt(np.maximum(v, 0) * dt) * rng.standard_normal(n), 1e-6)
    pnl = cash + pos * S - np.abs(S - 1.0)
    return pnl, siv, np.sqrt(rv / T)


for hedge in [False, True]:
    for prem in [0.0, 0.05]:
        pnl, siv, rvol = vrp_sim(40000, rng, prem=prem, hedge=hedge)
        q01 = np.quantile(pnl, 0.01)
        print(f"    {'delta 对冲' if hedge else '不对冲    '}，溢价 {prem * 100:.0f} 个波动率点：均值 {pnl.mean() * 100:+.3f}%，中位数 {np.median(pnl) * 100:+.3f}%，"
              f"sd {pnl.std() * 100:.3f}%，偏度 {stats.skew(pnl):+.2f}，胜率 {np.mean(pnl > 0):.3f}，1% 分位 {q01 * 100:+.2f}%，"
              f"ES1% {pnl[pnl <= q01].mean() * 100:+.2f}%")
pnl, siv, rvol = vrp_sim(40000, rng, prem=0.05)
print(f"    隐含 − 已实现（波动率点）均值 {np.mean(siv - rvol) * 100:+.2f}；隐含方差 − 已实现方差 均值 {np.mean(siv ** 2 - rvol ** 2):+.4f}")

# ---------------------------------------------------------------
print("\n[11] 已实现波动率估计量：收盘价 vs Parkinson（高低价）vs Garman–Klass")
print(f"    布朗运动在 [0,1] 上的极差 R：E[R²] = 4ln2 = {4 * np.log(2):.4f}，E[R⁴] = 9ζ(3) = {9 * 1.2020569:.4f}")
vr_p = (9 * 1.2020569 - 16 * np.log(2) ** 2) / (4 * np.log(2)) ** 2
print(f"    单日方差估计的方差（σ=1）：收盘价 r² → 2；Parkinson R²/(4ln2) → {vr_p:.4f}；效率比 {2 / vr_p:.3f}")
sig_a = 0.6
for M in [24, 288, 1440]:
    days = int(min(20000, 6e6 // M))
    inc = sig_a * np.sqrt(1 / Y / M) * rng.standard_normal((days, M))
    path = np.concatenate([np.zeros((days, 1)), np.cumsum(inc - 0.5 * sig_a ** 2 / Y / M, axis=1)], axis=1)
    c = path[:, -1]; hi = path.max(axis=1); lo = path.min(axis=1)
    v_cc = c ** 2 * Y
    v_pk = (hi - lo) ** 2 / (4 * np.log(2)) * Y
    v_gk = (0.5 * (hi - lo) ** 2 - (2 * np.log(2) - 1) * c ** 2) * Y
    print(f"    每日 {M:>4} 个观测：均值 σ²（真值 {sig_a ** 2}）收盘 {v_cc.mean():.4f}，Parkinson {v_pk.mean():.4f}，GK {v_gk.mean():.4f}；"
          f"方差比 收盘/Parkinson {v_cc.var() / v_pk.var():.2f}，收盘/GK {v_cc.var() / v_gk.var():.2f}")
print("    EWMA（λ=0.94）预测 vs 未来 30 天已实现：GARCH(1,1) 模拟日收益（年化长期波动 60%）")
n = 4000; w_, a_, b_ = (0.36 / Y) * (1 - 0.10 - 0.88), 0.10, 0.88
h_ = np.empty(n); rr = np.empty(n); h_[0] = 0.36 / Y
for t in range(n):
    rr[t] = np.sqrt(h_[t]) * rng.standard_normal()
    if t + 1 < n: h_[t + 1] = w_ + a_ * rr[t] ** 2 + b_ * h_[t]
ew = np.empty(n); ew[0] = 0.36 / Y
for t in range(1, n): ew[t] = 0.94 * ew[t - 1] + 0.06 * rr[t - 1] ** 2
fut = np.array([np.sqrt(np.mean(rr[t:t + 30] ** 2) * Y) for t in range(100, n - 30)])
fe = np.sqrt(ew[100:n - 30] * Y)
gf = np.array([np.sqrt(Y * np.mean([0.36 / Y + (a_ + b_) ** j * (h_[t] - 0.36 / Y) for j in range(30)])) for t in range(100, n - 30)])
print(f"    corr(EWMA 预测, 未来实现) = {np.corrcoef(fe, fut)[0, 1]:.3f}；corr(GARCH 真条件方差预测, 未来实现) = {np.corrcoef(gf, fut)[0, 1]:.3f}")
print(f"    RMSE（波动率点）：EWMA {np.sqrt(np.mean((fe - fut) ** 2)) * 100:.2f}，GARCH {np.sqrt(np.mean((gf - fut) ** 2)) * 100:.2f}，常数 60% {np.sqrt(np.mean((0.6 - fut) ** 2)) * 100:.2f}")
