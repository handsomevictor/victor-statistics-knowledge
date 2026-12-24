"""E09 市场数据质量与参考价格：坏报价与稳健 z 分数、阈值与误报、时钟偏差、缺口与停机、刷量交易的统计指纹
（量价关系、成交规模、Benford 首位数字、自成交节奏与成交量镜像）、加权中位数与崩溃点、陈旧价格的衰减权重、
TWAP 窗口的偏差–延迟权衡、完整参考价格流水线。

只用 numpy / scipy。所有数据都是模拟的；交易所用 A–F 匿名，参数（成交频率、价差、规模分布、刷量比例）
只取加密现货市场的量级，不对应任何真实交易所。价格单位多用 bp（万分之一）。
"""
import numpy as np
from scipy import stats

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(9)
Phi, Phinv = stats.norm.cdf, stats.norm.ppf
K_MAD = 1 / Phinv(0.75)                       # 1.4826


def robust_z(x, floor=0.0):
    med = np.median(x)
    s = max(K_MAD * np.median(np.abs(x - med)), floor)
    return (x - med) / s, med, s


def wmedian(x, w):
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return x[np.searchsorted(c, 0.5)]           # 累计权重首次 ≥ 1/2 的点（下加权中位数）


# ---------------------------------------------------------------- [1] 稳健 z 与经典 z（算例 1）
print("[1] 五家交易所的最新成交价（算例 1）")
p = np.array([60010, 60000, 59990, 60025, 60600.0]); v = np.array([40, 30, 15, 10, 5.0])
z, med, s = robust_z(p)
print(f"    中位数 {med:.0f}，MAD {np.median(np.abs(p - med)):.0f}，σ̂ = 1.4826·MAD = {s:.2f}")
print("    稳健 z：", np.round(z, 2))
zc = (p - p.mean()) / p.std(ddof=1)
print(f"    经典 z：均值 {p.mean():.0f}，SD {p.std(ddof=1):.2f}，z =", np.round(zc, 3))
print(f"    Samuelson 上界 (n−1)/√n = {(5 - 1) / np.sqrt(5):.4f}")

# ---------------------------------------------------------------- [2] 阈值与误报
print("\n[2] 阈值：每天 86 400 个观测、目标每天 1 次误报")
N, F = 86400, 1.0
k_norm = Phinv(1 - F / (2 * N))
print(f"    正态：k = Φ⁻¹(1 − F/2N) = {k_norm:.3f}")
for nu in [3, 5, 10]:
    sc = K_MAD * stats.t.ppf(0.75, nu)          # t_ν 的 1.4826·MAD
    fa = 2 * stats.t.sf(k_norm * sc, nu) * N
    k_need = stats.t.ppf(1 - F / (2 * N), nu) / sc
    print(f"    t_{nu}：用 k = {k_norm:.2f} 每天误报 {fa:8.1f} 次；要 1 次需 k = {k_need:.2f}")
# 经典 z 的掩盖：5 家交易所、1 家坏报价（+20σ）
n_rep = 20000
X = rng.standard_normal((n_rep, 5)); X[:, 4] += 20
zc = (X[:, 4] - X.mean(1)) / X.std(1, ddof=1)
med5 = np.median(X, 1); mad5 = K_MAD * np.median(np.abs(X - med5[:, None]), 1)
zr = (X[:, 4] - med5) / mad5
print(f"    5 家、坏报价 +20σ：经典 |z|>3 检出率 {np.mean(np.abs(zc) > 3):.3f}，最大 |z| {np.abs(zc).max():.3f}；稳健 |z|>3 检出率 {np.mean(np.abs(zr) > 3):.3f}")
# 干净数据的稳健 z 误报率（5 家，正态）
X0 = rng.standard_normal((n_rep, 5)); m0 = np.median(X0, 1); s0 = K_MAD * np.median(np.abs(X0 - m0[:, None]), 1)
print(f"    干净 5 家：稳健 |z|>3 误报率（每家每次）{np.mean(np.abs((X0 - m0[:, None]) / s0[:, None]) > 3):.4f}（正态理论 {2 * (1 - Phi(3)):.4f}）")
# MAD 内爆：价格离散到 tick
Xt = np.round(rng.normal(0, 0.6, (n_rep, 5)))
mt = np.median(Xt, 1); madt = np.median(np.abs(Xt - mt[:, None]), 1)
print(f"    价格按 1 个 tick 离散、离散度 0.6 tick：MAD = 0 的快照占 {np.mean(madt == 0):.3f}")

# ---------------------------------------------------------------- [3] 时钟偏差：互相关估计时滞
print("\n[3] 时钟偏差：1 秒收益的互相关")
T = 4 * 3600
x = np.cumsum(rng.normal(0, 1.0, T + 20))      # bp
def prev_tick(series, lam, R_):
    """强度 lam 的泊松成交，每秒取最近一笔成交价（previous tick）"""
    has = R_.random(len(series)) < 1 - np.exp(-lam)
    idx = np.where(has, np.arange(len(series)), 0); idx = np.maximum.accumulate(idx)
    return series[idx]
ref = x[20:] + rng.normal(0, 0.3, T)
for lam in [5.0, 1.0, 0.2]:
    d = prev_tick(x[20 - 3:T + 20 - 3] + rng.normal(0, 0.3, T), lam, rng)   # 真实时滞 3 秒，噪声随成交
    ra, rd = np.diff(ref), np.diff(d)
    lags = np.arange(-8, 9)
    cc = [np.corrcoef(ra[max(0, -L):len(ra) - max(0, L)], rd[max(0, L):len(rd) - max(0, -L)])[0, 1] for L in lags]
    cc = np.array(cc); w = np.clip(cc, 0, None)
    print(f"    λ = {lam:3.1f}/秒：峰值滞后 {lags[cc.argmax()]} 秒（相关 {cc.max():.3f}），正相关部分的重心 {np.sum(lags * w) / w.sum():.2f} 秒")

# ---------------------------------------------------------------- [4] 缺口与停机（算例 2）
print("\n[4] 成交缺口阈值（算例 2）")
for lam in [0.5, 2.0]:
    Nd = lam * 86400
    for Fd in [1.0, 0.1]:
        print(f"    λ = {lam}/秒，每天 {Nd:.0f} 个间隔，目标误报 {Fd}/天：τ* = ln(N/F)/λ = {np.log(Nd / Fd) / lam:.2f} 秒")
lam = 0.5; tau = np.log(lam * 86400) / lam
cnt = [np.sum(rng.exponential(1 / lam, int(lam * 86400)) > tau) for _ in range(300)]
print(f"    蒙特卡洛 300 天：平均误报 {np.mean(cnt):.3f} 次/天（理论 1）")
# 日内季节性：λ(t) = λ0 (1 + a cos 2πt/86400)
def day_gaps(R_, lam0=0.5, a=0.6, outage=(50000, 50300)):
    t, ts = 0.0, []
    lmax = lam0 * (1 + a)
    while t < 86400:                          # 稀疏化（thinning）生成非齐次泊松
        t += R_.exponential(1 / lmax)
        if R_.random() < (1 + a * np.cos(2 * np.pi * t / 86400)) / (1 + a) and not (outage[0] < t < outage[1]):
            ts.append(t)
    ts = np.array(ts); g = np.diff(ts); mid = ts[:-1]
    return g, mid
g, mid = day_gaps(rng)
lam_loc = 0.5 * (1 + 0.6 * np.cos(2 * np.pi * mid / 86400))
tau_g = np.log(len(g)) / (len(g) / 86400)
tau_l = np.log(len(g)) / lam_loc
print(f"    季节性 a = 0.6：全局 τ* = {tau_g:.1f} 秒标记 {np.sum(g > tau_g)} 个缺口；局部 λ(t) 标记 {np.sum(g > tau_l)} 个；最长缺口 {g.max():.0f} 秒（含 300 秒停机）")

# ---------------------------------------------------------------- [5] 量价关系：刷量交易所的成交量不随波动变化
print("\n[5] 分钟成交量 vs 分钟波动（1 天，1 440 根 K 线）")
nb = 1440
h = np.zeros(nb); e = rng.normal(0, 0.25, nb)
for i in range(1, nb): h[i] = 0.97 * h[i - 1] + e[i]            # 对数波动率的 AR(1)
sig = 8.0 * np.exp(h - h.var() / 2)                              # 分钟波动 ≈ 8 bp
base = dict(A=400, B=250, C=120, D=80, E=60, F=40)             # 真实成交量（BTC/天 ÷ 1000 的量级，只看相对大小）
vols = {}
for k, b0 in base.items():
    vols[k] = b0 / nb * (sig / 8.0) ** 1.2 * np.exp(rng.normal(0, 0.35, nb))
wash = 1500 / nb * np.exp(rng.normal(0, 0.15, nb))              # F 的刷量：每分钟大致恒定
vols["F"] = vols["F"] + wash
depth = {k: b0 / 10 for k, b0 in base.items()}                   # 深度 ∝ 真实成交量
ls = np.log(sig)
for k in base:
    lv = np.log(vols[k]); bslope = np.polyfit(ls, lv, 1)[0]
    print(f"    {k}：日成交量 {vols[k].sum():7.1f}，ln V 对 ln σ 的斜率 {bslope:5.3f}，corr(log V, σ) {np.corrcoef(lv, np.log(sig))[0, 1]:5.3f}，成交量/深度 {vols[k].sum() / depth[k]:6.1f}")

# ---------------------------------------------------------------- [6] 成交规模分布
print("\n[6] 成交规模：整数规模与重复规模")
def honest_sizes(R_, n):
    s_ = np.exp(R_.normal(np.log(0.03), 1.6, n))
    rnd = R_.random(n) < 0.12                                    # 12% 的人用「整数」规模
    s_[rnd] = R_.choice([0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5], rnd.sum())
    return np.maximum(np.round(s_, 4), 1e-4)                    # 最小下单量 0.0001
def wash_sizes(R_, n, mode):
    if mode == "固定集合":
        return R_.choice([0.1234, 0.2468, 0.3333, 0.5, 0.75], n)
    return np.round(R_.uniform(0.1, 1.0, n), 4)
def size_stats(s_):
    u, c = np.unique(s_, return_counts=True)
    top10 = np.sort(c)[::-1][:10].sum() / len(s_)
    sig1 = np.isclose(s_ / 10 ** np.floor(np.log10(s_)), np.round(s_ / 10 ** np.floor(np.log10(s_))))
    return top10, sig1.mean()
for lab, s_ in [("诚实", honest_sizes(rng, 20000)), ("刷量·均匀", wash_sizes(rng, 20000, "均匀")), ("刷量·固定集合", wash_sizes(rng, 20000, "固定集合"))]:
    t10, r1 = size_stats(s_)
    print(f"    {lab:8s}：前 10 个规模占比 {t10:.3f}，一位有效数字规模占比 {r1:.3f}，中位数 {np.median(s_):.4f}")

# ---------------------------------------------------------------- [7] Benford 首位数字检验
print("\n[7] Benford")
d = np.arange(1, 10); pB = np.log10(1 + 1 / d)
print("    P(d) =", np.round(pB, 4), "和", pB.sum())
def first_digit(s_):
    return (s_ / 10 ** np.floor(np.log10(s_))).astype(int)
def benford_test(s_):
    c = np.bincount(first_digit(s_), minlength=10)[1:]
    chi, pv = stats.chisquare(c, pB * c.sum())
    return chi, pv, np.mean(np.abs(c / c.sum() - pB))
for sl in [0.5, 1.0, 2.0, 3.0]:
    chi, pv, mad = benford_test(np.exp(rng.normal(0, sl, 10000)))
    print(f"    对数正态 σ = {sl}，n = 10 000：χ² = {chi:8.1f}，p = {pv:.3g}，MAD = {mad:.4f}")
for n_ in [1000, 100000, 1000000]:
    chi, pv, mad = benford_test(np.exp(rng.normal(0, 1.2, n_)))
    print(f"    对数正态 σ = 1.2，n = {n_:>7d}：χ² = {chi:8.1f}，p = {pv:.3g}，MAD = {mad:.4f}")
def ln_digit_probs(sl):   # 对数正态（中位数 1）的精确首位数字概率
    k = np.arange(-30, 31)[:, None]
    return np.sum(stats.norm.cdf(np.log(np.arange(2, 11) * 10.0 ** k) / sl) - stats.norm.cdf(np.log(np.arange(1, 10) * 10.0 ** k) / sl), axis=0)
print("    单次抽样波动大；期望 χ² ≈ 8 + nΣ(q−p)²/p（q 为真实分布的首位概率）：")
for sl, n_ in [(1.0, 10000), (1.2, 100000), (1.2, 1000000)]:
    q = ln_digit_probs(sl); e_chi = 8 + n_ * np.sum((q - pB) ** 2 / pB)
    print(f"      σ = {sl}，n = {n_:>7d}：期望 χ² = {e_chi:6.1f}，p ≈ {stats.chi2.sf(e_chi, 8):.2g}")
chi, pv, mad = benford_test(rng.uniform(0.1, 1.0, 10000))
print(f"    均匀 [0.1, 1)：χ² = {chi:.1f}，MAD = {mad:.4f}（理论各位 1/9）")
for wf in [0.1, 0.3]:
    n_ = 10000; s_ = np.where(rng.random(n_) < wf, rng.uniform(0.1, 1.0, n_), np.exp(rng.normal(0, 2.5, n_)))
    chi, pv, mad = benford_test(s_)
    print(f"    混入 {wf:.0%} 均匀刷量：χ² = {chi:.1f}，p = {pv:.3g}，MAD = {mad:.4f}")
# 习题用的小表
obs = np.array([28, 20, 15, 10, 8, 6, 5, 4, 4])
chi, pv = stats.chisquare(obs, pB * obs.sum())
print(f"    小表 n = 100：χ² = {chi:.3f}，df = 8，p = {pv:.3f}")

# ---------------------------------------------------------------- [8] 自成交节奏与成交量镜像
print("\n[8] 到达间隔的变异系数与成交量镜像")
gp = rng.exponential(1.0, 20000)
gb = 2.0 * (1 + rng.uniform(-0.3, 0.3, 20000))
print(f"    泊松 CV = {gp.std() / gp.mean():.3f}；定时机器人（±30% 抖动）CV = {gb.std() / gb.mean():.3f}（理论 0.3/√3 = {0.3 / np.sqrt(3):.3f}）")
lvA, lvB = np.log(vols["A"]), np.log(vols["B"])
L = 2
mir = np.roll(vols["A"], L) * 3.0 * np.exp(rng.normal(0, 0.1, nb)); mir[:L] = mir[L]
lvF = np.log(mir + vols["F"] - wash)
def xcorr(a, b, lag):
    return np.corrcoef(a[max(0, -lag):len(a) - max(0, lag)], b[max(0, lag):len(b) - max(0, -lag)])[0, 1]
lg = np.arange(-5, 6)
cB = np.array([xcorr(lvA, lvB, k) for k in lg]); cF = np.array([xcorr(lvA, lvF, k) for k in lg])
print(f"    B 对 A：峰值滞后 {lg[cB.argmax()]}，相关 {cB.max():.3f}；镜像 F 对 A：峰值滞后 {lg[cF.argmax()]}，相关 {cF.max():.3f}")

# ---------------------------------------------------------------- [9] 加权中位数、崩溃点与操纵所需成交量（算例 3）
print("\n[9] VWAP 与加权中位数（算例 3）")
vw = np.sum(p * v) / v.sum()
print(f"    VWAP = {vw:.2f}；去掉 E 的 VWAP = {np.sum(p[:4] * v[:4]) / v[:4].sum():.2f}；加权中位数 = {wmedian(p, v):.0f}")
grid = np.linspace(59980, 60620, 64001)
obj = np.abs(p[None, :] - grid[:, None]) @ v
print(f"    网格最小化 Σw|x−m|：m = {grid[obj.argmin()]:.1f}")
v2 = v.copy(); v2[4] = 5 + 91
print(f"    E 刷量 91 BTC 后份额 {v2[4] / v2.sum():.4f}：加权中位数 = {wmedian(p, v2):.0f}，VWAP = {np.sum(p * v2) / v2.sum():.1f}")
print(f"    要让份额 ≥ 1/2，刷量 W ≥ V_h − v_E = {v[:4].sum() - v[4]:.0f} BTC")
for eps in [0.1, 0.2, 0.3, 0.4, 0.45]:
    print(f"    攻击者权重 ε = {eps:.2f}：加权中位数最大偏差 = Φ⁻¹(1/(2(1−ε))) = {Phinv(1 / (2 * (1 - eps))):.3f} σ；加权均值偏差 = ε·Δ 无界")
xs = rng.standard_normal(200001); ww = np.ones_like(xs)
eps = 0.3; m_bad = int(eps / (1 - eps) * len(xs))
print(f"    数值：ε = 0.3 时加权中位数 = {wmedian(np.r_[xs, np.full(m_bad, 1e6)], np.r_[ww, np.ones(m_bad)]):.3f}（理论 {Phinv(1 / (2 * 0.7)):.3f}）")
cap = 0.25
v3 = v.copy(); v3[4] = 95; p3 = p.copy()
print(f"    份额恰好 1/2（v_E = 95）：E 报价 60600（高于诚实价）时下中位数 = {wmedian(p3, v3):.0f}；", end="")
p3[4] = 59900
print(f"E 报价 59900（低于诚实价）时 = {wmedian(p3, v3):.0f}——恰好一半只能单向（向下）操纵")
print(f"    单家权重上限 c = {cap}：份额达到 1/2 需 ⌈1/(2c)⌉ = {int(np.ceil(1 / (2 * cap)))} 家，严格过半需 ⌊1/(2c)⌋+1 = {int(np.floor(1 / (2 * cap))) + 1} 家（上限只在来源数 ≥ 1/c 时可行）")
for wE, DE in [(0.30, 10.0), (0.30, 1.0)]:
    print(f"    经由权重 {wE}、深度 {DE:.0f} BTC/bp 的交易所把加权均值推高 5 bp：需推高 {5 / wE:.1f} bp，冲击成本 D(Δ/w)²/2 = {DE * (5 / wE) ** 2 / 2 * 1e-4 * 60000:,.0f} 美元")

# ---------------------------------------------------------------- [10] 陈旧价格：衰减权重
print("\n[10] 停机期间的陈旧价格")
Tn = 900; t = np.arange(Tn)
true = np.where(t < 300, 0.0, np.where(t < 600, -200 * (t - 300) / 300, -200.0))    # 5 分钟内跌 2%
halt = 240                                                                           # 最大的交易所（55%）240 秒起停机
noise = rng.normal(0, 1.0, (Tn, 5))
wts = np.array([0.55, 0.15, 0.12, 0.10, 0.08])
for h_ in [None, 30.0]:
    for meth in ["均值", "中位数"]:
        err = []
        for tt in t:
            px = true[tt] + noise[tt]; age = np.zeros(5)
            if tt >= halt: px[0] = true[halt]; age[0] = tt - halt
            w = wts * (1.0 if h_ is None else 2.0 ** (-age / h_))
            ref_ = np.sum(w * px) / w.sum() if meth == "均值" else wmedian(px, w)
            err.append(ref_ - true[tt])
        err = np.abs(err)
        print(f"    {'无衰减' if h_ is None else f'半衰期 {h_:.0f} 秒'}·加权{meth}：最大误差 {err.max():6.1f} bp，末端误差 {err[-1]:6.1f} bp")

# ---------------------------------------------------------------- [11] TWAP 窗口：偏差–延迟权衡（算例 4）
print("\n[11] TWAP 窗口（算例 4）")
sg, eta, n_ = 1.0, 3.0, 5.0
Wst = np.sqrt(3 * eta ** 2 / (n_ * sg ** 2))
mse = lambda W: sg ** 2 * W / 3 + eta ** 2 / (n_ * W)
print(f"    W* = √(3η²/(nσ²)) = {Wst:.3f} 秒，MSE = {mse(Wst):.4f}，RMSE = {np.sqrt(mse(Wst)):.4f} bp，平均延迟 W*/2 = {Wst / 2:.3f} 秒")
print(f"    n = 0.2/秒：W* = {np.sqrt(3 * eta ** 2 / (0.2 * sg ** 2)):.2f} 秒")
dt = 0.01; Tt = 20000.0; m = int(Tt / dt)
B = np.cumsum(rng.normal(0, sg * np.sqrt(dt), m))
tt_ = np.sort(rng.uniform(0, Tt, rng.poisson(n_ * Tt))); pr = B[(tt_ / dt).astype(int)] + rng.normal(0, eta, len(tt_))
for W in [0.5, Wst, 10.0]:
    ev = np.arange(20, Tt, 5.0); lo = np.searchsorted(tt_, ev - W); hi = np.searchsorted(tt_, ev)
    ok = hi > lo; cs = np.r_[0, np.cumsum(pr)]
    est = (cs[hi[ok]] - cs[lo[ok]]) / (hi[ok] - lo[ok]); tr = B[(ev[ok] / dt).astype(int) - 1]
    print(f"    W = {W:5.2f}：模拟 MSE {np.mean((est - tr) ** 2):.3f}，公式 {mse(W):.3f}（窗口内无成交占 {1 - ok.mean():.3f}）")

# ---------------------------------------------------------------- [12] 完整流水线：一小时的多交易所数据
print("\n[12] 一小时、6 家交易所的参考价格")
EX = dict(A=(3.0, 0.5, 0.0), B=(2.0, 0.8, 1.0), C=(1.0, 1.5, -1.0), D=(0.8, 1.5, 0.0), E=(0.6, 2.0, 2.0), F=(0.3, 2.0, 0.0))
def sim_hour(R_):
    """真实对数价格 X（bp，1 秒网格）+ 6 家交易所的成交；B 有 4 笔胖手指，D 的时钟快 3 秒，
    E 在 1500–2400 秒停机，F 是刷量交易所（价格镜像 A 的 3 秒前成交价，量很大）"""
    T_ = 3600
    X_ = np.cumsum(R_.normal(0, 1.0, T_)) + np.clip((np.arange(T_) - 1620) / 60, 0, 1) * (-150)   # 第 27 分钟 1 分钟内跌 1.5%
    trades = {}
    for k, (lam_, hs, basis) in EX.items():
        nk = R_.poisson(lam_, T_); tt = np.repeat(np.arange(T_), nk)
        src = tt - 3 if k == "D" else tt                      # D 的时间戳比真实时间快 3 秒
        px = X_[np.clip(src, 0, None)] + basis + hs * R_.choice([-1, 1], len(tt)) + R_.normal(0, 0.5, len(tt))
        sz = np.exp(R_.normal(np.log(0.03), 1.6, len(tt)))
        if k == "E":
            keep = (tt < 1500) | (tt >= 2400); tt, px, sz = tt[keep], px[keep], sz[keep]
        if k == "B":
            bad = R_.choice(len(tt), 4, replace=False); px[bad] += R_.choice([-1, 1], 4) * R_.uniform(300, 800, 4)
        trades[k] = [tt, px, sz]
    nw = R_.poisson(6.0, T_); tw = np.repeat(np.arange(T_), nw)
    tA, pA = trades["A"][0], trades["A"][1]
    j = np.clip(np.searchsorted(tA, tw - 3, side="right") - 1, 0, None)
    pw = pA[j] + R_.normal(0, 1.0, len(tw)); sw = R_.uniform(0.5, 2.0, len(tw))
    tt, px, sz = trades["F"]
    o = np.argsort(np.r_[tt, tw], kind="stable")
    trades["F"] = [np.r_[tt, tw][o], np.r_[px, pw][o], np.r_[sz, sw][o]]
    return X_, trades
def state(trades, T_, win=300, shift=None):
    """每秒每家：最新成交价、最新成交时刻、近 win 秒成交量；shift 为时间戳校正（秒）"""
    keys = list(trades); P_ = np.full((T_, 6), np.nan); A_ = np.full((T_, 6), np.nan); V_ = np.zeros((T_, 6))
    for j, k in enumerate(keys):
        tt, px, sz = trades[k]
        if shift and k in shift: tt = tt - shift[k]
        idx = np.searchsorted(tt, np.arange(T_), side="right") - 1; ok = idx >= 0
        P_[ok, j] = px[idx[ok]]; A_[ok, j] = np.arange(T_)[ok] - tt[idx[ok]]
        cs = np.r_[0, np.cumsum(sz)]; lo = np.searchsorted(tt, np.arange(T_) - win, side="right")
        V_[:, j] = cs[idx + 1] - cs[lo]
    return P_, A_, V_
def cap_weights(w, c):
    """单家权重上限 c：被截断的固定为 c，其余按比例分享剩下的 1 − c·(截断家数)，直到没有新的超限"""
    w = w / w.sum(); capped = np.zeros(len(w), bool)
    while True:
        free = ~capped
        if not free.any() or w[free].sum() == 0: break
        w[free] *= (1 - c * capped.sum()) / w[free].sum(); w[capped] = c
        new = free & (w > c + 1e-12)
        if not new.any() or capped.sum() + new.sum() >= len(w): break
        capped |= new
    return w
def estimate_offset(trades, T_, ref="A", tgt="D", maxlag=6):
    """用 1 秒收益的互相关估计 tgt 相对 ref 的时间戳偏差（秒）"""
    P_, _, _ = state(trades, T_)
    keys = list(trades); a = np.diff(P_[60:, keys.index(ref)]); b = np.diff(P_[60:, keys.index(tgt)])
    lags = np.arange(-maxlag, maxlag + 1)
    cc = [np.corrcoef(a[max(0, -L):len(a) - max(0, L)], b[max(0, L):len(b) - max(0, -L)])[0, 1] for L in lags]
    return int(lags[int(np.argmax(cc))])
def wash_flags(trades, k_=3.0, floor=0.3):
    """成交规模检验：各家对数规模中位数的稳健 z 超过 k 即标记"""
    ms = np.array([np.median(np.log(trades[k][2])) for k in trades])
    z_, _, _ = robust_z(ms, floor)
    return np.abs(z_) > k_
def references(X_, trades, h_=10.0, k_=5.0, floor=3.0, cap_=0.25, win=300):
    T_ = len(X_)
    P_, A_, V_ = state(trades, T_, win)
    dD = estimate_offset(trades, T_); flag = wash_flags(trades)
    Pc, Ac, Vc = state(trades, T_, win, shift={"D": dD})     # 稳健流水线：D 的时间戳按估计的偏差校正
    out = {m: np.full(T_, np.nan) for m in ["朴素 VWAP", "去掉 F 的 VWAP", "等权中位数", "成交量加权中位数", "稳健流水线"]}
    for t_ in range(win, T_):
        pp, vv = P_[t_], V_[t_]
        out["朴素 VWAP"][t_] = np.sum(pp * vv) / vv.sum()
        out["去掉 F 的 VWAP"][t_] = np.sum(pp[:5] * vv[:5]) / vv[:5].sum()
        out["等权中位数"][t_] = np.median(pp)
        out["成交量加权中位数"][t_] = wmedian(pp, vv)
        q, a, vq = Pc[t_][~flag], Ac[t_][~flag], Vc[t_][~flag]   # 被刷量检验标记的交易所剔除
        z_, _, _ = robust_z(q, floor)
        w = vq * 2.0 ** (-a / h_) * (np.abs(z_) <= k_)
        out["稳健流水线"][t_] = wmedian(q, cap_weights(w, cap_))
    return out, V_, dD, flag
def score(ref_, X_, win=300):
    e_ = ref_[win:] - X_[win:]
    lagbest = min(range(0, 11), key=lambda L: np.mean((ref_[win:] - X_[win - L:len(X_) - L]) ** 2))
    return np.sqrt(np.mean(e_ ** 2)), np.max(np.abs(e_)), lagbest
X_, trades = sim_hour(np.random.default_rng(912))
out, vol, dD, flag = references(X_, trades)
print(f"    估计的 D 时间戳偏差 {dD} 秒；成交规模检验标记：{[k for k, f in zip(EX, flag) if f]}")
print("    t = 1000 秒时近 5 分钟成交量份额 A–F：", np.round(vol[1000] / vol[1000].sum(), 3))
for m_, r_ in out.items():
    rm, mx, lb = score(r_, X_)
    print(f"    {m_:10s}：RMSE {rm:7.2f} bp，最大误差 {mx:7.1f} bp，最优对齐滞后 {lb} 秒")
agg = {m_: [] for m_ in out}
for sd in range(10):
    X2, tr2 = sim_hour(np.random.default_rng(1000 + sd)); o2 = references(X2, tr2)[0]
    for m_, r_ in o2.items(): agg[m_].append(score(r_, X2))
print("    10 个随机小时的中位数（RMSE / 最大误差 / 滞后）：")
for m_, a_ in agg.items():
    a_ = np.array(a_); print(f"      {m_:10s}：{np.median(a_[:, 0]):7.2f} / {np.median(a_[:, 1]):7.1f} / {np.median(a_[:, 2]):.0f}")
