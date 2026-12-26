"""E11 仓位管理：Kelly、回撤与风险预算。离散赌局与连续 GBM 的 Kelly、分数 Kelly、参数不确定性下的最优分数、
回撤（首达、等待时间、平稳分布、最大回撤）、波动率目标、风险预算、止损规则、永续合约的资金费率与跳跃。

只用 numpy / scipy。所有数据都是模拟的；「BTC 超额收益 30%、波动率 60%」等都是假设参数（波动率取 BTC
常见的 50–80% 区间，期望收益没有可靠估计，只是为了演示），不对应任何历史时期。时间单位：年，一年 365 天
（加密市场 7×24 交易）。
"""
import numpy as np
from scipy import stats, optimize

np.set_printoptions(precision=4, suppress=True)
Phi = stats.norm.cdf
rng = np.random.default_rng(11)
DAY = 365


def first_passage(b, nu, s, T):
    """X_t = nu t + s W_t 在 [0, T] 内触及 b < 0 的概率（D02 的首达公式）。"""
    return Phi((b - nu * T) / (s * np.sqrt(T))) + np.exp(2 * nu * b / s**2) * Phi((b + nu * T) / (s * np.sqrt(T)))


def log_paths(m, s, T, n, rng, steps=DAY):
    """对数财富 X 的离散路径（含起点 0），漂移 m、波动 s，按日步长。"""
    k = int(round(T * steps)); dt = 1 / steps
    X = np.cumsum(m * dt + s * np.sqrt(dt) * rng.standard_normal((n, k)), axis=1)
    return np.hstack([np.zeros((n, 1)), X])


# ---------------------------------------------------------------- [1] 离散赌局
print("[1] 二元赌局的 Kelly（算例 1：p = 0.55，赔率 b = 1）")
p, b = 0.55, 1.0; q = 1 - p
G = lambda f: p * np.log1p(b * f) + q * np.log1p(-f)
f_star = (b * p - q) / b
res = optimize.minimize_scalar(lambda f: -G(f), bounds=(0, 0.99), method="bounded")
print(f"    f* = (bp − q)/b = {f_star:.4f}；数值最大化 {res.x:.4f}")
print(f"    G(f*) = {G(f_star):.6f}；G(0.2) = {G(0.2):.6f}；G(0.05) = {G(0.05):.6f}")
n = 1000
for f in [0.05, 0.10, 0.20, 0.30]:
    wins = rng.binomial(n, p, size=20000)
    lw = wins * np.log1p(b * f) + (n - wins) * np.log1p(-f)
    print(f"    f = {f:.2f}：中位数 ln W = {np.median(lw):7.3f}（n·G = {n * G(f):7.3f}），"
          f"ln E[W] = {n * np.log1p(f * (b * p - q)):6.2f}，P(W<1) = {np.mean(lw < 0):.3f}")
print(f"    全押 f = 1：E[W] = 1.1^{n} = e^{n * np.log(1.1):.1f}，但 P(W>0) = 0.55^{n} = e^{n * np.log(p):.0f}")

# ---------------------------------------------------------------- [2] 连续时间 Kelly 与分数 Kelly
print("\n[2] 连续 Kelly（算例 2：超额收益 30%、σ = 60%）")
mu, sig = 0.30, 0.60; SR = mu / sig
L_star = mu / sig**2; g = lambda L: L * mu - L**2 * sig**2 / 2
print(f"    L* = μ/σ² = {L_star:.4f}，g* = SR²/2 = {g(L_star):.4f}，SR = {SR:.2f}")
for c in [0.25, 0.5, 1.0, 1.5, 2.0]:
    print(f"    c = {c:4.2f}：L = {c * L_star:.4f}，g = {g(c * L_star):.4f} = g*·(2c − c²) = {SR**2 / 2 * (2 * c - c * c):.4f}，波动 {c * SR:.3f}")
R = np.expm1(rng.normal((mu - sig**2 / 2) / DAY, sig / np.sqrt(DAY), size=(4000, 10 * DAY)))
for c in [0.5, 1.0, 2.0]:
    lw = np.log1p(c * L_star * R).sum(1) / 10
    print(f"    每日再平衡模拟（4000 条 × 10 年）c = {c}：平均年化 ln 增长 {lw.mean():.4f}（理论 {g(c * L_star):.4f}）")
# Merton：CRRA 期望效用的数值最大化 = (μ − r)/(γσ²)
for gam in [2.0, 4.0]:
    def neg_eu(pi, T=1.0):
        m_ = pi * mu - pi**2 * sig**2 / 2; v_ = pi**2 * sig**2 * T
        return -np.exp((1 - gam) * m_ * T + (1 - gam) ** 2 * v_ / 2) / (1 - gam)
    r_ = optimize.minimize_scalar(neg_eu, bounds=(0, 3), method="bounded")
    print(f"    Merton γ = {gam}：数值最优 π = {r_.x:.4f}，公式 μ/(γσ²) = {mu / (gam * sig**2):.4f} = Kelly × {1 / gam}")

# ---------------------------------------------------------------- [3] 分数 Kelly 的路径
print("\n[3] 分数 Kelly 的路径：P(W_T < 1) = Φ(−(1 − c/2) SR √T)，P(途中跌到一半)")
for c in [0.5, 1.0, 1.5]:
    m, s = SR**2 * (c - c * c / 2), c * SR
    X = log_paths(m, s, 5, 4000, rng)
    print(f"    c = {c}：P(W_5<1) 模拟 {np.mean(X[:, -1] < 0):.4f} / 公式 {Phi(-(1 - c / 2) * SR * np.sqrt(5)):.4f}；"
          f"P(5 年内触及 0.5) 模拟 {np.mean(X.min(1) <= np.log(0.5)):.4f} / 首达公式 {first_passage(np.log(0.5), m, s, 5):.4f}；"
          f"中位数 W_5 = {np.exp(np.median(X[:, -1])):.3f}")

# ---------------------------------------------------------------- [4] 参数不确定性
print("\n[4] 算例 3：μ 用 T 年数据估计（σ 已知）：E[g(c·μ̂/σ²)] = SR²[c − c²(1 + 1/(T·SR²))/2]")
for Test in [1, 4, 16]:
    k = Test * SR**2; c_opt = k / (1 + k)
    mu_hat = rng.normal(mu, sig / np.sqrt(Test), 200000)
    cs = np.array([0.25, 0.5, 1.0])
    sim = [np.mean(g(c * mu_hat / sig**2)) for c in cs]
    th = [SR**2 * (c - c * c * (1 + 1 / k) / 2) for c in cs]
    print(f"    T = {Test:2d} 年：c* = T·SR²/(1+T·SR²) = {c_opt:.3f}；E[g] 在 c = 0.25/0.5/1："
          f"模拟 {np.round(sim, 4)}，理论 {np.round(th, 4)}；P(μ̂<0) = {Phi(-SR * np.sqrt(Test)):.3f}")
gr = optimize.minimize_scalar(lambda c: -np.mean(g(c * mu_hat / sig**2)), bounds=(0, 2), method="bounded")
print(f"    T = 16 年时数值最优 c = {gr.x:.4f}")

# ---------------------------------------------------------------- [5] 回撤
print("\n[5] 回撤（SR = 0.5，算例 4）")
for c in [0.5, 1.0]:
    m, s = SR**2 * (c - c * c / 2), c * SR; a = 2 * m / s**2
    d = np.log(2)                       # 回撤 50% = 对数回撤 ln 2
    Etau = (s**2 / (2 * m) * (np.exp(a * d) - 1) - d) / m
    print(f"    c = {c}：a = 2m/s² = 2/c − 1 = {a:.3f}；P(曾跌到初值一半) = 0.5^a = {0.5**a:.4f}；"
          f"E[首次 50% 回撤的等待时间] = {Etau:.3f} 年")
    X = log_paths(m, s, 60, 1000, rng)
    M = np.maximum.accumulate(X, 1)
    hit = (M - X) >= d
    t_hit = np.where(hit.any(1), hit.argmax(1) / DAY, np.inf)
    print(f"        60 年模拟：P(60 年内曾跌到初值一半) {np.mean(X.min(1) <= -d):.4f}（首达公式 {first_passage(-d, m, s, 60):.4f}）；"
          f"首次 50% 回撤时间中位数 {np.median(t_hit):.2f} 年，"
          f"均值（截尾于 60 年）{np.mean(np.minimum(t_hit, 60)):.2f}；"
          f"后 30 年处于「低于峰值一半」的时间比例 {np.mean(hit[:, 30 * DAY:]):.4f}（平稳 {0.5**a:.4f}）")
X = log_paths(0, 0.6, 4, 4000, rng)
mdd = (np.maximum.accumulate(X, 1) - X).max(1)
print(f"    零漂移：E[最大对数回撤] 模拟 {mdd.mean():.4f}，√(π/2)·σ√T = {np.sqrt(np.pi / 2) * 0.6 * 2:.4f}")
for c in [0.25, 0.5, 1.0]:
    m, s = SR**2 * (c - c * c / 2), c * SR
    for T in [1, 5]:
        X = log_paths(m, s, T, 3000, rng)
        dd = 1 - np.exp(-(np.maximum.accumulate(X, 1) - X).max(1))
        print(f"    c = {c:4.2f}，T = {T}：最大回撤中位数 {np.median(dd):.3f}，P(MDD ≥ 50%) = {np.mean(dd >= 0.5):.3f}")

# ---------------------------------------------------------------- [6] 波动率目标
print("\n[6] 波动率目标 vs 恒定杠杆（随机波动率：ln σ_t 为 AR(1)，E[σ²] = 60%²；μ_t ∝ σ_t^θ）")
def sv_paths(n_years, theta, rng, phi=0.98, sd_logv=0.4, sbar=0.6, srbar=0.5):
    k = n_years * DAY; eta = sd_logv * np.sqrt(1 - phi**2)
    lv = np.empty(k); lv[0] = rng.normal(0, sd_logv)
    e = rng.standard_normal(k)
    for t in range(1, k):
        lv[t] = phi * lv[t - 1] + eta * e[t]
    s_t = sbar * np.exp(lv - sd_logv**2)        # 使 E[σ²] = sbar²
    mu_t = srbar * sbar * np.exp(theta * lv - theta**2 * sd_logv**2 / 2)   # μ_t ∝ σ_t^θ，且 E[μ_t] = 30%
    r = mu_t / DAY + s_t / np.sqrt(DAY) * rng.standard_normal(k)
    return r, s_t
def ewma_vol(r, hl):
    lam = 0.5 ** (1 / hl); v = np.empty_like(r); v[0] = 0.6**2 / DAY
    for t in range(1, len(r)):
        v[t] = lam * v[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(v * DAY)
for theta in [0, 1, 2]:
    r, s_t = sv_paths(200, theta, rng)
    sh = ewma_vol(r, 10)
    for name, L in [("恒定杠杆", np.full_like(r, 0.5 / 0.6)), ("波动率目标", np.minimum(0.5 / sh, 3)), ("真实波动率目标", 0.5 / s_t)]:
        pr = L * r
        lw = np.log1p(pr)
        print(f"    θ = {theta}，{name:6s}：年化 ln 增长 {lw.mean() * DAY:.4f}，年化波动 {pr.std() * np.sqrt(DAY):.3f}")
print("    两体制解析（π_高 = 0.25，σ = 45%/100%，E[μ] = 30%）：g*（恒定 / 波动率目标 / 体制 Kelly）")
pi_ = np.array([0.75, 0.25]); sv = np.array([0.45, 1.0])
for theta in [0, 1, 1.5, 2]:
    mu_i = sv**theta; mu_i *= 0.3 / (pi_ @ mu_i)
    gc = (pi_ @ mu_i) ** 2 / (2 * pi_ @ sv**2); gv = (pi_ @ (mu_i / sv)) ** 2 / 2; gi = pi_ @ (mu_i**2 / sv**2) / 2
    print(f"    θ = {theta}：{gc:.4f} / {gv:.4f} / {gi:.4f}")

# ---------------------------------------------------------------- [7] 风险预算
print("\n[7] 多资产 Kelly 与风险预算（BTC / ETH / 基差策略）")
vol = np.array([0.6, 0.8, 0.1]); Cr = np.array([[1, 0.8, 0.1], [0.8, 1, 0.1], [0.1, 0.1, 1]])
S = Cr * np.outer(vol, vol); mu3 = np.array([0.5, 0.5, 1.0]) * vol      # 假设 Sharpe 0.5 / 0.5 / 1.0
wK = np.linalg.solve(S, mu3)
print(f"    Kelly w* = Σ⁻¹μ = {wK}，总杠杆 {wK.sum():.3f}，g* = μᵀΣ⁻¹μ/2 = {mu3 @ wK / 2:.4f}")
print(f"    方差贡献 w_i(Σw)_i = {wK * (S @ wK)}，收益贡献 w_i μ_i = {wK * mu3}（相等）")
y = 1 / vol
for _ in range(50):                    # Spinu 凸表述 + 牛顿法（D05）
    grad = S @ y - (1 / 3) / y; H = S + np.diag((1 / 3) / y**2); y = y - np.linalg.solve(H, grad)
wE = y / y.sum(); kE = (wE @ mu3) / (wE @ S @ wE)
print(f"    ERC 权重 {wE}，风险贡献占比 {wE * (S @ wE) / (wE @ S @ wE)}")
print(f"    ERC 放大到最优杠杆 k = wᵀμ/wᵀΣw = {kE:.3f}：仓位 {kE * wE}，g = {(kE * wE) @ mu3 / 2:.4f}（Kelly 的 {((kE * wE) @ mu3 / 2) / (mu3 @ wK / 2):.1%}）")
cons = optimize.minimize(lambda w: -(w @ mu3 - w @ S @ w / 2), np.zeros(3), method="BFGS")
print(f"    数值最大化 wᵀμ − wᵀΣw/2：{cons.x}")

# ---------------------------------------------------------------- [8] 止损
print("\n[8] 止损：10 日累计收益 < −γ 时离场，10 日累计收益 > 0 时重新入场（2000 条 × 5 年）")
def stop_sim(model, gam, rng, n=2000, years=5, J=10, sig=0.6):
    k = years * DAY
    if model == "iid":
        drift = np.full((n, k), 0.3)
    else:                              # 牛市 / 熊市（漂移 +0.8 / −1.2），平均持续 180 / 60 天，平稳均值 0.3
        st = np.empty((n, k), bool); st[:, 0] = rng.random(n) < 0.75
        u = rng.random((n, k))
        for t in range(1, k):
            st[:, t] = np.where(st[:, t - 1], u[:, t] > 1 / 180, u[:, t] < 1 / 60)
        drift = np.where(st, 0.8, -1.2)
    r = drift / DAY - sig**2 / (2 * DAY) + sig / np.sqrt(DAY) * rng.standard_normal((n, k))   # 对数收益
    cs = np.cumsum(r, 1); win = cs - np.hstack([np.zeros((n, J)), cs[:, :-J]])
    inside = np.ones(n, bool); lw = np.zeros(n); peak = np.zeros(n); mdd = np.zeros(n); frac = 0
    for t in range(k):
        lw += np.where(inside, r[:, t], 0.0)
        peak = np.maximum(peak, lw); mdd = np.maximum(mdd, peak - lw); frac += inside.mean()
        inside = np.where(inside, win[:, t] > -gam, win[:, t] > 0)
    bh = cs[:, -1]; bmdd = (np.maximum.accumulate(np.hstack([np.zeros((n, 1)), cs]), 1) - np.hstack([np.zeros((n, 1)), cs])).max(1)
    return bh / years, lw / years, 1 - np.exp(-bmdd), 1 - np.exp(-mdd), frac / k
for model in ["iid", "regime"]:
    for gam in [0.05, 0.10, 0.20]:
        g1, g2, d1, d2, fr = stop_sim(model, gam, rng)
        print(f"    {model:6s} γ = {gam:.2f}：年化 ln 增长 持有 {g1.mean():.4f} / 止损 {g2.mean():.4f}；"
              f"MDD 均值 {d1.mean():.3f} / {d2.mean():.3f}；在场比例 {fr:.3f}")

# ---------------------------------------------------------------- [9] 永续合约：资金费率、跳跃与强平
print("\n[9] 永续多头的 Kelly：资金费率 f、跳跃 −j（强度 λ）、强平（算例 5）")
mu_tot, sd, f_fund, lam, j, mmr = 0.30, 0.60, 0.1095, 1.0, 0.25, 0.005
def g_perp(L):
    if L * j + L * mmr >= 1: return -np.inf                 # 一次跳跃就会被强平
    return L * (mu_tot + lam * j - f_fund) - L**2 * sd**2 / 2 + lam * np.log1p(-L * j)
L0 = mu_tot / sd**2; L1 = (mu_tot - f_fund) / sd**2; Lnaive = (mu_tot - f_fund) / (sd**2 + lam * j**2)
L2 = optimize.brentq(lambda L: mu_tot + lam * j - f_fund - L * sd**2 - lam * j / (1 - L * j), 0, 1 / j - 1e-9)
print(f"    无资金费、无跳跃 L = μ/σ² = {L0:.4f}；计入资金费 (μ−f)/σ² = {L1:.4f}；方差匹配 (μ−f)/(σ²+λj²) = {Lnaive:.4f}")
print(f"    计入跳跃的 Kelly L* = {L2:.4f}，g(L*) = {g_perp(L2):.4f}；强平墙 1/(j+mmr) = {1 / (j + mmr):.3f}")
print(f"    资金费率 0.01%/8h 折年化 = {0.0001 * 3 * 365:.4f}；g(1) = {g_perp(1):.4f}，g(2) = {g_perp(2):.4f}，g(3) = {g_perp(3):.4f}")
for L in [L2, 2.0, 3.0]:
    n, k = 4000, DAY * 5
    z = rng.standard_normal((n, k)); jumps = rng.random((n, k)) < lam / DAY
    rr = (mu_tot + lam * j - f_fund) / DAY + sd / np.sqrt(DAY) * z   # 日内扩散（算术）
    wealth = np.log1p(L * rr) + np.where(jumps, np.log(np.maximum(1 - L * j, 1e-300)), 0)
    lw = wealth.sum(1) / 5
    print(f"    L = {L:.3f}：模拟年化 ln 增长均值 {lw.mean():.4f}（理论 {g_perp(L):.4f}），P(5 年后亏损) {np.mean(lw < 0):.3f}")
