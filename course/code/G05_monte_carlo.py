"""G05 蒙特卡洛方法：方差缩减与稀有事件。

各节对应正文 3.1–3.10。
只用 numpy / scipy。场景参数：BTC 年化波动率取 60%（量级 50–80%），期限 30 天，利率取 0。
"""
import numpy as np
from scipy import stats, special, optimize
from scipy.stats import qmc

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(5)
E = np.e


def mean_se(y):
    y = np.asarray(y, float)
    return y.mean(), y.std(ddof=1) / np.sqrt(len(y))


def bs_call(S, K, sig, T, r=0.0):
    """Black–Scholes 看涨期权价格（D04）。"""
    s = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / s
    return S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d1 - s)


# ---------------------------------------------------------------
print("[1] 蒙特卡洛误差：1/√N、相对误差、方差无穷时 CLT 失效")
mu, var = E - 1, (E ** 2 - 1) / 2 - (E - 1) ** 2
print(f"    θ = E[e^U] = e − 1 = {mu:.5f}，σ² = Var(e^U) = (e²−1)/2 − (e−1)² = {var:.5f}")
for N in [100, 10_000, 1_000_000]:
    y = np.exp(rng.random(N)); m, se = mean_se(y)
    print(f"    N = {N:>9,}：估计 {m:.5f}，SE {se:.5f}（σ/√N = {np.sqrt(var / N):.5f}），误差 {m - mu:+.5f}")
p = stats.norm.sf(3.09)
N_need = (1 - p) / (p * 0.1 ** 2)
print(f"    稀有事件 p = P(Z > 3.09) = {p:.4e}：RE = √((1−p)/(pN))；RE = 10% 需 N = {N_need:,.0f}")
N = 100_000; hits = np.sum(rng.standard_normal(N) > 3.09)
print(f"    N = {N:,}：命中 {hits}，估计 {hits / N:.4e}，理论 RE = {np.sqrt((1 - p) / (p * N)):.4f}")
for alpha in [3.0, 1.5]:
    true = alpha / (alpha - 1)                       # Pareto(x_m = 1) 的均值
    reps, N = 2000, 1000
    x = (1 - rng.random((reps, N))) ** (-1 / alpha)
    m = x.mean(1); se = x.std(1, ddof=1) / np.sqrt(N)
    cov = np.mean(np.abs(m - true) <= 1.96 * se)
    print(f"    Pareto α = {alpha}（均值 {true:.2f}，方差{'有限' if alpha > 2 else '无穷'}）：N = {N}，{reps} 次重复覆盖率 {cov:.3f}，中位数 {np.median(m):.4f}")

# ---------------------------------------------------------------
print("\n[2] 对偶变量：Var[(f(U)+f(1−U))/2] = (σ²/2)(1+ρ)")
cov_a = E - (E - 1) ** 2
rho_a = cov_a / var
print(f"    f = e^U：Cov(e^U, e^(1−U)) = e − (e−1)² = {cov_a:.5f}，ρ = {rho_a:.4f}")
print(f"    每对方差 (σ² + Cov)/2 = {(var + cov_a) / 2:.6f}；普通 MC（2 次求值）σ²/2 = {var / 2:.5f}；效率比 1/(1+ρ) = {1 / (1 + rho_a):.2f}")
u = rng.random(50_000); pa = (np.exp(u) + np.exp(1 - u)) / 2
print(f"    模拟（5 万对）：每对方差 {pa.var(ddof=1):.6f}")
S0, sig, T = 1.0, 0.6, 30 / 365
z = rng.standard_normal(400_000)
ST = lambda zz, s=sig: S0 * np.exp(-0.5 * s * s * T + s * np.sqrt(T) * zz)
print("    BTC 期权（σ = 60%，30 天，S0 = 1）：ρ = Corr(f(Z), f(−Z))")
for name, f in [("看涨 K=0.9", lambda x: np.maximum(ST(x) - 0.9, 0)), ("看涨 K=1.0", lambda x: np.maximum(ST(x) - 1.0, 0)),
                ("看涨 K=1.3", lambda x: np.maximum(ST(x) - 1.3, 0)), ("看跌 K=1.0", lambda x: np.maximum(1.0 - ST(x), 0)),
                ("跨式 K=1.0", lambda x: np.abs(ST(x) - 1.0)), ("Z²", lambda x: x ** 2)]:
    a, b = f(z), f(-z); r = np.corrcoef(a, b)[0, 1]
    print(f"      {name:<10} ρ = {r:+.4f}，效率比 {1 / (1 + r):6.2f}")

# ---------------------------------------------------------------
print("\n[3] 控制变量：θ̂_c = Ȳ − b(X̄ − μ_X)，b* = Cov(Y,X)/Var(X)，方差 × (1 − ρ²)")
cxy = (3 - E) / 2; bstar = cxy / (1 / 12); rho2 = cxy ** 2 / (var / 12)
print(f"    f = e^U，控制 X = U：Cov = (3−e)/2 = {cxy:.5f}，b* = {bstar:.4f}，ρ² = {rho2:.5f}，残差方差 {var * (1 - rho2):.6f}，方差比 {1 / (1 - rho2):.1f}")
u = rng.random(10_000); y = np.exp(u)
bh = np.cov(y, u)[0, 1] / np.var(u, ddof=1)
yc = y - bh * (u - 0.5)
X = np.c_[np.ones_like(u), u - 0.5]; coef, *_ = np.linalg.lstsq(X, y, rcond=None)
print(f"    模拟 N = 10 000：b̂ = {bh:.4f}，CV 估计 {yc.mean():.6f}（真值 {mu:.6f}），回归 y ~ 1 + (u − ½) 的截距 {coef[0]:.6f}")


def asian_paths(Z, sig=0.6, T=30 / 365, S0=1.0):
    """Z: (N, n)，随机游走构造日度路径；返回 (算术平均, 几何平均, S_T)。"""
    n = Z.shape[1]; dt = T / n
    logS = np.log(S0) + np.cumsum((-0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * Z, axis=1)
    S = np.exp(logS)
    return S.mean(1), np.exp(logS.mean(1)), S[:, -1]


def geo_asian_call(K, sig=0.6, T=30 / 365, n=30, S0=1.0, r=0.0):
    """离散几何平均亚式看涨的闭式解：ln G ~ N(μ_G, σ_G²)。"""
    muG = np.log(S0) + (r - 0.5 * sig ** 2) * T * (n + 1) / (2 * n)
    sG = sig * np.sqrt(T * (n + 1) * (2 * n + 1) / (6 * n ** 2))
    d1 = (muG - np.log(K) + sG ** 2) / sG
    return np.exp(-r * T) * (np.exp(muG + 0.5 * sG ** 2) * stats.norm.cdf(d1) - K * stats.norm.cdf(d1 - sG))


K = 1.0; n_fix = 30
A, G, STa = asian_paths(rng.standard_normal((20_000, n_fix)))
Y = np.maximum(A - K, 0); Xg = np.maximum(G - K, 0); gmu = geo_asian_call(K)
print(f"    算术亚式看涨（30 个日度定盘，K = 1）：几何亚式闭式价 {gmu:.6f}")
m0, s0 = mean_se(Y)
print(f"      普通 MC：{m0:.6f} ± {s0:.6f}")
for nm, Xc, muX in [("S_T", STa, 1.0), ("几何亚式", Xg, gmu)]:
    b = np.cov(Y, Xc)[0, 1] / np.var(Xc, ddof=1); r = np.corrcoef(Y, Xc)[0, 1]
    mc_, sc_ = mean_se(Y - b * (Xc - muX))
    print(f"      控制 = {nm:<6}：b̂ = {b:.4f}，ρ = {r:.4f}，估计 {mc_:.6f} ± {sc_:.6f}，方差比 {(s0 / sc_) ** 2:.1f}（1/(1−ρ²) = {1 / (1 - r * r):.1f}）")
XX = np.c_[np.ones(len(Y)), STa - 1.0, Xg - gmu]; cf, *_ = np.linalg.lstsq(XX, Y, rcond=None)
res = Y - XX @ cf; se_ols = np.sqrt(res.var(ddof=3) / len(Y))
print(f"      两个控制（多元回归截距）：{cf[0]:.6f} ± {se_ols:.6f}，系数 {cf[1:]}")
# b 用同一样本估计带来的 O(1/N) 偏差：小样本重复
ref = cf[0]; est = []
for _ in range(4000):
    A_, G_, S_ = asian_paths(rng.standard_normal((20, n_fix)))
    y_ = np.maximum(A_ - K, 0); x_ = np.maximum(G_ - K, 0)
    b_ = np.cov(y_, x_)[0, 1] / max(np.var(x_, ddof=1), 1e-12)
    est.append(np.mean(y_ - b_ * (x_ - gmu)))
est = np.array(est)
print(f"      N = 20，4000 次重复：均值 {est.mean():.6f}，偏差 {est.mean() - ref:+.6f}（标准误 {est.std(ddof=1) / np.sqrt(len(est)):.6f}）")

# ---------------------------------------------------------------
print("\n[4] 分层抽样：比例分配 Σp_kσ_k² 与 Neyman 分配 (Σp_kσ_k)²")


def strat_moments(f, K, ngrid=4000):
    """把 [0,1] 等分成 K 层，返回各层的 (均值, 方差)，用中点网格积分。"""
    out = []
    for k in range(K):
        uu = (k + (np.arange(ngrid) + 0.5) / ngrid) / K; v = f(uu)
        out.append((v.mean(), v.var()))
    return np.array(out)


mk = strat_moments(np.exp, 2)
print(f"    e^U，2 层：均值 {mk[:, 0]}，方差 {mk[:, 1]}")
prop = 0.5 * mk[:, 1].sum(); ney = (0.5 * np.sqrt(mk[:, 1]).sum()) ** 2
print(f"    比例 N·Var = {prop:.5f}；Neyman {ney:.6f}；普通 σ² = {var:.5f}（方差比 {var / prop:.2f} 与 {var / ney:.2f}）")
for K_ in [10, 100]:
    mk_ = strat_moments(np.exp, K_, 400)
    print(f"    e^U，{K_} 层比例分配：N·Var = {mk_[:, 1].mean():.3e}")
callU = lambda uu: np.maximum(ST(stats.norm.ppf(uu)) - 1.2, 0)
tot = strat_moments(callU, 1, 200_000)[0, 1]
print(f"    虚值看涨 K = 1.2（按 U = Φ(Z) 分层）：σ² = {tot:.3e}")
for K_ in [4, 20]:
    mk_ = strat_moments(callU, K_, 20_000)
    pr = mk_[:, 1].mean(); ny = (np.sqrt(mk_[:, 1]).mean()) ** 2
    print(f"      {K_:>2} 层：比例 {pr:.3e}（方差比 {tot / pr:.1f}），Neyman {ny:.3e}（方差比 {tot / ny:.1f}），最高层份额 {np.sqrt(mk_[-1, 1]) / np.sqrt(mk_[:, 1]).sum():.3f}")
# 模拟核对 Neyman：200 个样本、4 层
K_ = 4; mk_ = strat_moments(callU, K_, 20_000); Nt = 200
alloc = np.maximum(1, np.round(Nt * np.sqrt(mk_[:, 1]) / np.sqrt(mk_[:, 1]).sum())).astype(int)
ests = []
for _ in range(3000):
    e = 0
    for k in range(K_):
        uu = (k + rng.random(alloc[k])) / K_; e += callU(uu).mean() / K_
    ests.append(e)
print(f"      4 层 Neyman 分配 {alloc.tolist()}（总 {alloc.sum()}），3000 次重复：N·Var = {np.var(ests) * alloc.sum():.3e}（理论 {(np.sqrt(mk_[:, 1]).mean()) ** 2:.3e}）")

# ---------------------------------------------------------------
print("\n[5] 条件蒙特卡洛：随机波动率下的看涨期权（Hull–White 混合公式）")
K = 1.3; N = 20_000; eta = 0.35
for rho in [0.0, -0.5]:
    zv = rng.standard_normal(N); zp = rng.standard_normal(N)
    s_eff = sig * np.exp(eta * zv - 0.5 * eta ** 2)                  # 有效波动率（对数正态）
    y_ = rho * zv + np.sqrt(1 - rho ** 2) * zp
    STs = np.exp(-0.5 * s_eff ** 2 * T + s_eff * np.sqrt(T) * y_)
    crude = np.maximum(STs - K, 0)
    naive = bs_call(1.0, K, s_eff, T)                                  # 假设 Z_v 与价格冲击独立
    Fp = np.exp(rho * s_eff * np.sqrt(T) * zv - 0.5 * rho ** 2 * s_eff ** 2 * T)   # 给定 Z_v 后的条件远期
    s2 = s_eff * np.sqrt(1 - rho ** 2)
    d1 = (np.log(Fp / K) + 0.5 * s2 ** 2 * T) / (s2 * np.sqrt(T))
    cond = Fp * stats.norm.cdf(d1) - K * stats.norm.cdf(d1 - s2 * np.sqrt(T))
    (mc_, sc_), (mn, sn), (mq, sq) = mean_se(crude), mean_se(naive), mean_se(cond)
    print(f"    ρ = {rho:+.1f}：普通 {mc_:.6f} ± {sc_:.6f}；朴素 {mn:.6f} ± {sn:.6f}；正确条件 {mq:.6f} ± {sq:.6f}；方差比 {(sc_ / sq) ** 2:.1f}")
    if rho != 0:                                                       # 玩具模型 E[S_T] ≠ 1：归一化后再比
        cF = Fp.mean(); Fn = Fp / cF
        d1n = (np.log(Fn / K) + 0.5 * s2 ** 2 * T) / (s2 * np.sqrt(T))
        cn = np.mean(Fn * stats.norm.cdf(d1n) - K * stats.norm.cdf(d1n - s2 * np.sqrt(T)))
        print(f"      E[S_T] = {cF:.4f}；归一化后正确条件 {cn:.6f}，朴素 / 正确 = {mn / cn:.2f}（原 {mn / mq:.2f}）")

# ---------------------------------------------------------------
print("\n[6] 重要性抽样：P(Z > c) 用 N(θ, 1) 提议；方差爆炸")
c = 4.0; p = stats.norm.sf(c)
m2 = lambda th: np.exp(th ** 2) * stats.norm.sf(c + th)
th_opt = optimize.minimize_scalar(lambda t: m2(t), bounds=(0, 8), method="bounded").x
print(f"    p = P(Z > 4) = {p:.4e}；普通 MC 方差 p(1−p) = {p * (1 - p):.4e}")
print(f"    θ = 4：二阶矩 e^(θ²)Φ̄(c+θ) = {m2(4):.4e}，方差 {m2(4) - p * p:.4e}，每样本 RE = {np.sqrt(m2(4) - p * p) / p:.3f}；最优 θ* = {th_opt:.3f}，方差 {m2(th_opt) - p * p:.4e}")
print(f"    方差缩减（θ = 4）：{p * (1 - p) / (m2(4) - p * p):,.0f}")
N = 10_000
zc = rng.standard_normal(N); print(f"    普通 MC N = 10 000：命中 {np.sum(zc > c)}，估计 {np.mean(zc > c):.3e}")
zq = rng.standard_normal(N) + 4.0; w = np.exp(-4.0 * zq + 8.0); h = (zq > c) * w
m_, s_ = mean_se(h); ess = w.sum() ** 2 / np.sum(w ** 2)
print(f"    IS N = 10 000：估计 {m_:.4e} ± {s_:.2e}（RE {s_ / m_:.4f}，理论 {np.sqrt((m2(4) - p * p) / N) / p:.4f}），命中 {np.mean(zq > c):.3f}，ESS = {ess:.0f}")
# 方差爆炸：t_3 尾部，半正态 vs Pareto 提议
nu, c = 3, 10.0; pt = stats.t.sf(c, nu)
print(f"    目标 P(T_3 > 10) = {pt:.4e}")
for rep in range(3):
    x = c + np.abs(rng.standard_normal(N))                 # 提议 A：半正态贴在 c 右侧（尾部比 t 轻）
    wA = stats.t.pdf(x, nu) / (2 * stats.norm.pdf(x - c))
    x2 = c * (1 - rng.random(N)) ** (-1 / 3)               # 提议 B：Pareto(α = 3) 尾，与 t_3 尾同阶
    wB = stats.t.pdf(x2, nu) / (3 * c ** 3 / x2 ** 4)
    (ma, sa), (mb, sb) = mean_se(wA), mean_se(wB)
    print(f"      重复 {rep + 1}：半正态 {ma:.4e} ± {sa:.1e}（ESS/N = {wA.sum() ** 2 / np.sum(wA ** 2) / N:.3f}，最大权重占比 {wA.max() / wA.sum():.4f}）；Pareto {mb:.4e} ± {sb:.1e}（ESS/N = {wB.sum() ** 2 / np.sum(wB ** 2) / N:.3f}）")
print("      半正态：w ~ x^(-4)·e^((x−c)²/2) → ∞，E_q[w²] = ∞")

# ---------------------------------------------------------------
print("\n[7] 指数倾斜与大偏差：n 个独立 Exp(1) 损失之和超过 n·a")
n, a = 20, 2.0; th = 1 - 1 / a
pe = special.gammaincc(n, n * a); Ia = a - 1 - np.log(a)
cher = np.exp(-n * Ia); br = cher / (th * a * np.sqrt(2 * np.pi * n))
print(f"    n = {n}，a = {a}：精确 P = Γ̄(n, na) = {pe:.4e}；Chernoff {cher:.4e}（I(a) = {Ia:.5f}）；Bahadur–Rao {br:.4e}")
m2t = lambda t, n_, a_: (1 - t * t) ** (-n_) * special.gammaincc(n_, (1 + t) * n_ * a_)
print(f"    倾斜 θ = 1 − 1/a = {th}：提议 Exp(均值 a)；二阶矩 (1−θ²)^(−n) Γ̄(n,(1+θ)na) = {m2t(th, n, a):.4e}")
x = rng.exponential(a, (10_000, n)); S = x.sum(1); w = (1 - th) ** (-n) * np.exp(-th * S); h = (S > n * a) * w
m_, s_ = mean_se(h)
print(f"    IS N = 10 000：{m_:.4e} ± {s_:.1e}（RE {s_ / m_:.4f}）；普通 MC 理论 RE {np.sqrt((1 - pe) / (pe * 10_000)):.3f}")
print("    a = 2，每样本 RE 随 n：")
for n_ in [10, 20, 40, 80, 160]:
    pe_ = special.gammaincc(n_, n_ * a)
    print(f"      n = {n_:>3}：p = {pe_:.3e}，普通 {np.sqrt((1 - pe_) / pe_):.3e}，倾斜 {np.sqrt(m2t(th, n_, a) - pe_ ** 2) / pe_:.3f}")

# ---------------------------------------------------------------
print("\n[8] 拟蒙特卡洛：Halton、Sobol 与随机化 QMC")
s = qmc.Sobol(4, scramble=False).random(8)
print(f"    Sobol 前 8 个点（前两维）：{s[:, :2].ravel().tolist()}")
g = lambda U: np.prod(1 + (3 * U ** 2 - 1) / np.arange(1, U.shape[1] + 1), axis=1)   # 光滑乘积函数，第 j 维权重 1/j，精确积分 = 1
for d in [2, 10]:
    print(f"    f(u) = Π_j [1 + (3u_j² − 1)/j]（d = {d}，积分 = 1），20 次随机化的 RMSE：")
    for m in [8, 12, 16]:
        Nn = 2 ** m; e_mc, e_h, e_s = [], [], []
        for rep in range(20):
            e_mc.append(g(rng.random((Nn, d))).mean() - 1)
            e_h.append(g(qmc.Halton(d, scramble=True, seed=rng).random(Nn)).mean() - 1)
            e_s.append(g(qmc.Sobol(d, scramble=True, seed=rng).random_base2(m)).mean() - 1)
        r = lambda e: np.sqrt(np.mean(np.square(e)))
        print(f"      N = 2^{m:<2}：MC {r(e_mc):.2e}，扰动 Halton {r(e_h):.2e}，扰动 Sobol {r(e_s):.2e}")
# 未扰动 Halton 第 29、30 维（底 109、113）高度相关
hh = qmc.Halton(30, scramble=False).random(101)[1:]
print(f"    未扰动 Halton 第 29、30 维前 100 点的相关 {np.corrcoef(hh[:, 28], hh[:, 29])[0, 1]:.4f}（扰动后 {np.corrcoef(*qmc.Halton(30, scramble=True, seed=1).random(100)[:, 28:30].T)[0, 1]:.4f}）")

# ---------------------------------------------------------------
print("\n[9] 稀有事件：交叉熵方法与多层分裂")
n, a = 20, 2.0; gam = n * a; v = 1.0; rho_ce = 0.1; Nce = 2000
for it in range(1, 20):
    x = rng.exponential(v, (Nce, n)); S = x.sum(1)
    g_t = min(gam, np.quantile(S, 1 - rho_ce))
    W = v ** n * np.exp(-S * (1 - 1 / v))                     # p(x)/q(x)：Exp(1) 对 Exp(均值 v)
    I = S >= g_t
    v = np.sum(W * I * S / n) / np.sum(W * I)
    print(f"    CE 第 {it} 轮：γ_t = {g_t:.2f}，v = {v:.4f}")
    if g_t >= gam: break
x = rng.exponential(v, (10_000, n)); S = x.sum(1); w = v ** n * np.exp(-S * (1 - 1 / v)); m_, s_ = mean_se((S >= gam) * w)
print(f"    CE 提议的估计：{m_:.4e} ± {s_:.1e}（精确 {special.gammaincc(n, gam):.4e}）；最优倾斜均值 a = {a}")
# 多层分裂：BTC 7 天内（每小时监测）下跌 30% 触发强平
sig_y = 0.6; Tday = 7; steps = Tday * 24; dt = Tday / 365 / steps; mu_dt = -0.5 * sig_y ** 2 * dt; sd_dt = sig_y * np.sqrt(dt)
b = np.log(0.7)
print(f"    强平问题：σ = 60%，7 天每小时监测，跌破 S0 × 0.7（对数 {b:.4f}）")
T7 = Tday / 365; mu_c = -0.5 * sig_y ** 2
refl = lambda bb: stats.norm.cdf((bb - mu_c * T7) / (sig_y * np.sqrt(T7))) + np.exp(2 * mu_c * bb / sig_y ** 2) * stats.norm.cdf((bb + mu_c * T7) / (sig_y * np.sqrt(T7)))
bg = b - 0.5826 * sd_dt
print(f"    反射原理（连续监测）{refl(b):.4e}；Broadie–Glasserman 修正 {refl(bg):.4e}")
Ncr = 400_000; xs = np.zeros(Ncr); hit = np.zeros(Ncr, bool)
for k in range(steps):
    xs += mu_dt + sd_dt * rng.standard_normal(Ncr); hit |= xs <= b
print(f"    普通 MC（40 万条路径）：{hit.mean():.4e}（命中 {hit.sum()}）")
levels = np.linspace(b / 5, b, 5)


def split_run(Nl):
    """固定工作量分裂：每层从上一层的命中状态有放回地重抽 Nl 个粒子。"""
    x = np.zeros(Nl); k = np.zeros(Nl, int); pr = []
    for L in levels:
        xs, ks = x.copy(), k.copy(); hit = xs <= L; alive = ~hit       # 起点已在本层以下：直接命中
        for _ in range(steps):
            act = alive & (ks < steps)
            if not act.any(): break
            xs[act] += mu_dt + sd_dt * rng.standard_normal(act.sum()); ks[act] += 1
            nh = act & (xs <= L); hit |= nh; alive &= ~nh
        pr.append(hit.mean())
        if not hit.any(): break
        idx = rng.choice(np.flatnonzero(hit), Nl); x, k = xs[idx], ks[idx]
    return pr


pr = split_run(4000)
print(f"    分裂（5 层 × 4000 粒子）：各层条件概率 {np.round(pr, 4).tolist()}，乘积 {np.prod(pr):.4e}")
sp_est = np.array([np.prod(split_run(4000)) for _ in range(30)])
print(f"    30 次独立重复：均值 {sp_est.mean():.4e} ± {sp_est.std(ddof=1) / np.sqrt(30):.1e}，单次 RE {sp_est.std(ddof=1) / sp_est.mean():.3f}")
# 漂移倾斜 IS：每步漂移改为 b/steps，首达即停止累计似然比
Nis = 20_000; mq = b / steps; ests = np.zeros(Nis); x = np.zeros(Nis); llr = np.zeros(Nis); alive = np.ones(Nis, bool)
for k in range(steps):
    dx = mq + sd_dt * rng.standard_normal(Nis)
    llr += np.where(alive, (-(dx - mu_dt) ** 2 + (dx - mq) ** 2) / (2 * sd_dt ** 2), 0)
    x += np.where(alive, dx, 0); newhit = alive & (x <= b)
    ests[newhit] = np.exp(llr[newhit]); alive &= ~newhit
m_, s_ = mean_se(ests)
print(f"    漂移倾斜 IS（2 万条，首达即停）：{m_:.4e} ± {s_:.1e}（RE {s_ / m_:.4f}）")

# ---------------------------------------------------------------
print("\n[10] 组合 1：期权定价（D04）+ 控制变量 + QMC")
n_fix, Kc = 30, 1.0; gmu = geo_asian_call(Kc)


def bridge(Z, T=30 / 365):
    """布朗桥构造：第一列定终点，再依次填中点。"""
    N_, n_ = Z.shape; t = np.arange(1, n_ + 1) * T / n_; W = np.zeros((N_, n_)); filled = {}
    W[:, -1] = np.sqrt(t[-1]) * Z[:, 0]; filled[n_ - 1] = True; col = 1
    order = []; stack = [(-1, n_ - 1)]
    while stack:
        lo, hi = stack.pop(0)
        if hi - lo < 2: continue
        mid = (lo + hi) // 2; order.append((lo, mid, hi)); stack += [(lo, mid), (mid, hi)]
    for lo, mid, hi in order:
        tl = 0.0 if lo < 0 else t[lo]; wl = 0.0 if lo < 0 else W[:, lo]
        a_ = (t[hi] - t[mid]) / (t[hi] - tl); m_ = a_ * wl + (1 - a_) * W[:, hi]
        sd_ = np.sqrt((t[mid] - tl) * (t[hi] - t[mid]) / (t[hi] - tl))
        W[:, mid] = m_ + sd_ * Z[:, col]; col += 1
    return W


def asian_from_W(W, T=30 / 365, sig=0.6):
    t = np.arange(1, W.shape[1] + 1) * T / W.shape[1]
    logS = -0.5 * sig ** 2 * t + sig * W; S = np.exp(logS)
    return np.maximum(S.mean(1) - Kc, 0), np.maximum(np.exp(logS.mean(1)) - Kc, 0)


def rw_W(Z, T=30 / 365):
    return np.cumsum(np.sqrt(T / Z.shape[1]) * Z, axis=1)


Ntot, R = 2 ** 15, 16; m = 11                             # 16 次随机化 × 2048 点 = 32 768
res = {}
Z = rng.standard_normal((Ntot, n_fix)); y, xg = asian_from_W(rw_W(Z))
res["普通 MC"] = np.var(y, ddof=1) / Ntot
b = np.cov(y, xg)[0, 1] / np.var(xg, ddof=1); res["控制变量（几何亚式）"] = np.var(y - b * (xg - gmu), ddof=1) / Ntot
Zh = Z[: Ntot // 2]; ya, _ = asian_from_W(rw_W(Zh)); yb, _ = asian_from_W(rw_W(-Zh)); res["对偶变量"] = np.var((ya + yb) / 2, ddof=1) / (Ntot // 2)
for nm, build, use_cv in [("RQMC（随机游走）", rw_W, False), ("RQMC（布朗桥）", bridge, False), ("RQMC（布朗桥）+ 控制变量", bridge, True)]:
    ms = []
    for r_ in range(R):
        U = qmc.Sobol(n_fix, scramble=True, seed=rng).random_base2(m)
        yy, xx = asian_from_W(build(stats.norm.ppf(U)))
        ms.append(np.mean(yy - b * (xx - gmu)) if use_cv else yy.mean())
    res[nm] = np.var(ms, ddof=1) / R
    res[nm + "_est"] = np.mean(ms)
print(f"    平值算术亚式，32 768 条路径预算：")
for k_ in ["普通 MC", "对偶变量", "控制变量（几何亚式）", "RQMC（随机游走）", "RQMC（布朗桥）", "RQMC（布朗桥）+ 控制变量"]:
    print(f"      {k_:<22} SE {np.sqrt(res[k_]):.2e}，缩减 {res['普通 MC'] / res[k_]:8.1f} 倍")
print(f"    RQMC+布朗桥+CV 估计 {res['RQMC（布朗桥）+ 控制变量_est']:.6f}")
# 16 次随机化的方差估计误差约 37%：另用 128 次（独立随机数流）估计
rq = np.random.default_rng(10); Rv = 128
print(f"    {Rv} 次随机化估计的缩减（同样 16 × 2048 预算）：")
for nm, build, use_cv in [("RQMC（随机游走）", rw_W, False), ("RQMC（布朗桥）", bridge, False), ("RQMC（布朗桥）+ 控制变量", bridge, True)]:
    ms = []
    for r_ in range(Rv):
        U = qmc.Sobol(n_fix, scramble=True, seed=rq).random_base2(m)
        yy, xx = asian_from_W(build(stats.norm.ppf(U)))
        ms.append(np.mean(yy - b * (xx - gmu)) if use_cv else yy.mean())
    print(f"      {nm:<22} 缩减 {res['普通 MC'] / (np.var(ms, ddof=1) / R):8.0f} 倍")
# 深度虚值看涨 + 重要性抽样
sig7, Kd = 0.7, 1.5; sT = sig7 * np.sqrt(T); price = bs_call(1.0, Kd, sig7, T); d2 = (np.log(1 / Kd) - 0.5 * sT ** 2) / sT
print(f"    深度虚值看涨（σ = 70%，K = 1.5，30 天）：BS 价 {price:.4e}，d2 = {d2:.4f}，P(S_T > K) = N(d2) = {stats.norm.cdf(d2):.4e}")
N = 100_000; z = rng.standard_normal(N); pay = np.maximum(np.exp(-0.5 * sT ** 2 + sT * z) - Kd, 0)
m_, s_ = mean_se(pay); r_st = np.corrcoef(pay, np.exp(-0.5 * sT ** 2 + sT * z))[0, 1]
print(f"      普通 MC N = 100 000：{m_:.4e} ± {s_:.1e}（RE {s_ / m_:.3f}）；与 S_T 的 ρ = {r_st:.3f}，CV 最多 {1 / (1 - r_st ** 2):.2f} 倍")
for thv in [-d2, -d2 + sT / 2, -d2 + sT]:
    zq = rng.standard_normal(N) + thv; wq = np.exp(-thv * zq + 0.5 * thv ** 2)
    pq = np.maximum(np.exp(-0.5 * sT ** 2 + sT * zq) - Kd, 0) * wq; m_, s_ = mean_se(pq)
    print(f"      IS 平移 θ = {thv:.3f}：{m_:.4e} ± {s_:.1e}（RE {s_ / m_:.4f}），缩减约 {(np.std(pay) / np.std(pq)) ** 2:.0f} 倍")

# ---------------------------------------------------------------
print("\n[11] 组合 2：组合尾部概率（C06）+ 条件 MC + 重要性抽样，多元 t 收益")
nu = 4; vol = np.array([0.035, 0.045, 0.06]); C = np.array([[1, .8, .7], [.8, 1, .75], [.7, .75, 1]])
wts = np.array([0.5, 0.3, 0.2]); Sig = np.outer(vol, vol) * C * (nu - 2) / nu     # 尺度矩阵：使日波动率为 vol
sp = np.sqrt(wts @ Sig @ wts); Lc = np.linalg.cholesky(Sig)
print(f"    组合日收益 = w·R，R = √W·A Z，W = ν/χ²_ν（ν = {nu}）；L = s·T_ν，s = {sp:.5f}；日波动率 {sp * np.sqrt(nu / (nu - 2)):.4f}")
for ptarget in [1e-4, 1e-5]:
    ell = sp * stats.t.isf(ptarget, nu)
    print(f"    目标 p = {ptarget:.0e}：ℓ = {ell:.4f}；精确 P(L > ℓ) = {stats.t.sf(ell / sp, nu):.4e}")
    N, reps = 50_000, 200; out = {k: [] for k in ["普通 MC", "GPD 外推（C06）", "正态式 IS（平移 Z）", "条件 MC（对 W）", "条件 MC + IS（倾斜 χ²）"]}
    rep_se = {k: [] for k in out}
    thz = ell / sp / np.sqrt(nu / (nu - 2))                                  # 按「正态世界」设计的平移量
    lam = 0.25 if ptarget > 5e-5 else 0.15
    for r_ in range(reps):
        Z = rng.standard_normal(N); V = rng.chisquare(nu, N); L = -sp * Z * np.sqrt(nu / V)
        I = (L > ell).astype(float); out["普通 MC"].append(I.mean()); rep_se["普通 MC"].append(I.std(ddof=1) / np.sqrt(N))
        if r_ < 40:
            u0 = np.quantile(L, 0.99); ex = L[L > u0] - u0
            xi, _, be = stats.genpareto.fit(ex, floc=0)
            out["GPD 外推（C06）"].append(0.01 * stats.genpareto.sf(ell - u0, xi, 0, be))
        Zq = Z + thz; wz = np.exp(-thz * Zq + 0.5 * thz ** 2); Lq = sp * Zq * np.sqrt(nu / V)
        h = (Lq > ell) * wz; out["正态式 IS（平移 Z）"].append(h.mean()); rep_se["正态式 IS（平移 Z）"].append(h.std(ddof=1) / np.sqrt(N))
        cm = stats.norm.sf(ell / (sp * np.sqrt(nu / V))); out["条件 MC（对 W）"].append(cm.mean()); rep_se["条件 MC（对 W）"].append(cm.std(ddof=1) / np.sqrt(N))
        Vq = lam * V                                                          # χ²_ν 的尺度缩小 λ 倍 = 指数倾斜
        wv = lam ** (nu / 2) * np.exp(-Vq / 2 + Vq / (2 * lam))
        ci = stats.norm.sf(ell / (sp * np.sqrt(nu / Vq))) * wv
        out["条件 MC + IS（倾斜 χ²）"].append(ci.mean()); rep_se["条件 MC + IS（倾斜 χ²）"].append(ci.std(ddof=1) / np.sqrt(N))
    print(f"      方法（N = {N:,}，{reps} 次；GPD 40 次）     中位数      相对 RMSE    报告的相对 SE")
    for k_, v_ in out.items():
        v_ = np.array(v_); rr = np.sqrt(np.mean((v_ - ptarget) ** 2)) / ptarget
        rs = f"{np.mean(rep_se[k_]) / ptarget:9.4f}" if rep_se[k_] else "        —"
        print(f"      {k_:<24} {np.median(v_):.3e}     {rr:9.4f}       {rs}")
