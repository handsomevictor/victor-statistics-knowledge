"""E08 做市与信息博弈：做市 P&L 分解（价差 / 逆向选择 / 库存）、Glosten–Milgrom、Kyle、
Avellaneda–Stoikov（含资金费率）、VPIN、掠夺性交易、拥挤交易与均值场。

只用 numpy / scipy。所有数据为模拟，参数只取量级（如 ETH 年化波动率约 60%）。
"""
import numpy as np
from scipy import stats, optimize

np.set_printoptions(precision=4, suppress=True)
Phi, phi = stats.norm.cdf, stats.norm.pdf

# ---------------------------------------------------------------
print("[1] 做市 P&L = 价差收入 + 逆向选择（H 步加价）+ 库存重估；知情者知道未来 H 步的价格变动，只在 |变动| > h 时成交")
def pnl_per_step(h, a, H=1, s=1.0):
    sh = s * np.sqrt(H); c = h / sh
    return (1 - a) * h - a * 2 * sh * (phi(c) - c * (1 - Phi(c)))     # (1−α)h − α·E[(|S_{t+H}−S_t|−h)⁺]
def sim_mm(h, a, H, n, rng):
    dS = rng.standard_normal(n + 2 * H); S = np.r_[0, np.cumsum(dS)]
    fut = S[H:H + n] - S[:n]                                   # S_{t+H} − S_t
    inf = rng.random(n) < a
    side_u = np.where(rng.random(n) < 0.5, 1, -1)              # 做市商方向：+1 = 买入（对手卖）
    side = np.where(inf, np.where(np.abs(fut) > h, -np.sign(fut), 0), side_u)
    q = np.cumsum(side)
    total = h * np.sum(side != 0) + np.sum(q * dS[:n])          # 第 t 步成交后持有 q_t，承受 ΔS_{t+1}
    adv = np.sum(side * fut)
    mk = [np.mean((h + side * (S[t:t + n] - S[:n]))[(side != 0) & inf]) for t in range(0, 2 * H + 1)]
    return h * np.sum(side != 0) / n, adv / n, (total - h * np.sum(side != 0) - adv) / n, mk
rng = np.random.default_rng(8)
for a, H in [(0.2, 1), (0.5, 1), (0.2, 5)]:
    sp, ad, inv, mk = sim_mm(0.5, a, H, 400_000, rng)
    print(f"    h = 0.5σ，α = {a}，H = {H}：理论每步 {pnl_per_step(0.5, a, H):+.4f}；模拟 价差 {sp:.4f} + 逆向选择 {ad:+.4f} = {sp + ad:+.4f}；库存项 {inv:+.4f}（期望 0，方差大）")
print(f"    H = 5 时知情成交的 markout（含半价差）τ = 0…5：{np.round(mk[:6], 3)}")
for a in [0.2, 0.5]:
    print(f"    α = {a}：盈亏平衡半价差 h* = {optimize.brentq(lambda h: pnl_per_step(h, a), 1e-6, 10):.4f}σ（H = 1），{optimize.brentq(lambda h: pnl_per_step(h, a, 5), 1e-6, 30):.4f}σ（H = 5）")

# ---------------------------------------------------------------
print("\n[2] Glosten–Milgrom：V ∈ {2900, 3100}，先验 μ = P(V = 3100)，知情比例 α")
VL, VH = 2900.0, 3100.0
def gm_quotes(mu, a):
    pb = mu * (1 + a) / (mu * (1 + a) + (1 - mu) * (1 - a))   # P(H | 买)
    ps = mu * (1 - a) / (mu * (1 - a) + (1 - mu) * (1 + a))   # P(H | 卖)
    return VL + (VH - VL) * pb, VL + (VH - VL) * ps, pb, ps
ask, bid, pb, ps = gm_quotes(0.5, 0.2)
print(f"    μ = 0.5，α = 0.2：ask = {ask:.2f}，bid = {bid:.2f}，价差 {ask - bid:.2f}（= α·ΔV = {0.2 * 200:.0f}）")
ask2, bid2, _, _ = gm_quotes(pb, 0.2)
print(f"    第一笔是买单后 μ = {pb:.4f}：ask = {ask2:.2f}，bid = {bid2:.2f}，价差 {ask2 - bid2:.2f}")
# 蒙特卡洛核对 ask = E[V | 买]
rng = np.random.default_rng(21)
n = 1_000_000; V = np.where(rng.random(n) < 0.5, VH, VL); inf = rng.random(n) < 0.2
buy = np.where(inf, V == VH, rng.random(n) < 0.5)
print(f"    蒙特卡洛：E[V | 买] = {V[buy].mean():.2f}，E[V | 卖] = {V[~buy].mean():.2f}；做市商每笔对知情者 {np.mean(np.where(buy, ask - V, V - bid)[inf]):+.2f}、对非知情者 {np.mean(np.where(buy, ask - V, V - bid)[~inf]):+.2f}，总体 {np.mean(np.where(buy, ask - V, V - bid)):+.3f}")
def gm_path(a, n_tr, rng, mu0=0.5):
    V = VH if rng.random() < mu0 else VL; mu = mu0; out = []
    for _ in range(n_tr):
        ak, bd, pb, ps = gm_quotes(mu, a); out.append(ak - bd)
        b = (V == VH) if rng.random() < a else (rng.random() < 0.5)
        mu = pb if b else ps
    return np.array(out)
rng = np.random.default_rng(22)
for a in [0.1, 0.2, 0.4]:
    S = np.array([gm_path(a, 400, rng) for _ in range(2000)])
    first = [np.argmax(s < 0.1 * s[0]) if np.any(s < 0.1 * s[0]) else 400 for s in S]
    print(f"    α = {a}：平均价差 第 1 笔 {S[:, 0].mean():.1f}、第 20 笔 {S[:, 19].mean():.1f}、第 50 笔 {S[:, 49].mean():.1f}；价差首次 < 初始 10% 的中位交易笔数 {np.median(first):.0f}")

# ---------------------------------------------------------------
print("\n[3] Kyle 单期模型：v ~ N(p0, Σ0)，噪声 u ~ N(0, σu²)，x = β(v − p0)，p = p0 + λy")
sv, su = 60.0, 100.0
lam, beta = sv / (2 * su), su / sv
print(f"    σv = {sv:.0f}，σu = {su:.0f}：λ = σv/(2σu) = {lam:.4f}，β = σu/σv = {beta:.4f}，深度 1/λ = {1 / lam:.2f}")
x = beta * 30; y = x - 20; p = lam * y
print(f"    算例 v − p0 = 30，u = −20：x = {x:.2f}，y = {y:.2f}，p − p0 = {p:.2f}，知情者利润 {x * (30 - p):.1f}；期望利润 σvσu/2 = {sv * su / 2:.0f}")
rng = np.random.default_rng(3)
n = 200_000; v = sv * rng.standard_normal(n); u = su * rng.standard_normal(n); yy = beta * v + u
slope = np.polyfit(yy, v, 1)[0]; r2 = np.corrcoef(yy, v)[0, 1] ** 2
pp = lam * yy
print(f"    蒙特卡洛 n = {n}：v 对 y 回归的斜率 {slope:.4f}（λ = {lam}），R² = {r2:.4f}（理论 1/2），Var(v | p)/Σ0 = {np.var(v - pp) / sv ** 2:.4f}（理论 1/2）")
print(f"    知情者平均利润 {np.mean(beta * v * (v - pp)):.1f}，噪声交易者平均损失 {np.mean(u * (pp - v)):.1f}，做市商平均利润 {np.mean(yy * (pp - v)):+.2f}")
bs = np.linspace(0.2, 4, 400); prof = [np.mean(b * v * (v - lam * (b * v + u))) for b in bs]
print(f"    给定 λ，知情者把 β 换成 β′ 的平均利润在 β′ = {bs[np.argmax(prof)]:.3f} 处最大（理论 1/(2λ) = {1 / (2 * lam):.3f}）")

# ---------------------------------------------------------------
print("\n[4] Avellaneda–Stoikov：ETH 永续 S0 = 3000，σ = 2.5 USDT/√分钟（年化约 60%），T = 1 分钟，A = 140/分钟，k = 1.5/USDT")
S0, SIG, T, A, K, DT = 3000.0, 2.5, 1.0, 140.0, 1.5, 0.005
def as_quotes(s, q, tau, g, k=K, sig=SIG, carry=0.0):
    r = s - carry - q * g * sig ** 2 * tau
    half = 0.5 * g * sig ** 2 * tau + np.log(1 + g / k) / g
    return r, r - half, r + half
r, b, a = as_quotes(S0, 1, 1.0, 0.1)
print(f"    算例 q = 1，τ = 1，γ = 0.1：保留价 r = {r:.4f}，bid = {b:.4f}，ask = {a:.4f}，价差 {a - b:.4f}（= γσ²τ + (2/γ)ln(1+γ/k)）")
d_num = optimize.minimize_scalar(lambda d: -np.exp(-K * d) * (1 - np.exp(-0.1 * d)), bounds=(0, 10), method="bounded").x
print(f"    一阶条件：max_d e^(−kd)(1 − e^(−γd)) 的数值解 d = {d_num:.5f}，闭式 (1/γ)ln(1+γ/k) = {np.log(1 + 0.1 / K) / 0.1:.5f}；γ→0 时价差 → 2/k = {2 / K:.4f}")
def as_sim(g, n_path, rng, sym=False):
    n = int(T / DT); res = np.empty((n_path, 3))
    for i in range(n_path):
        s, q, cash, nf = S0, 0, 0.0, 0
        for t in range(n):
            tau = T - t * DT
            r, b, a = as_quotes(s, q, tau, g)
            if sym:
                half = (a - b) / 2; b, a = s - half, s + half
            if rng.random() < min(1, A * np.exp(-K * (s - b)) * DT): q += 1; cash -= b; nf += 1
            if rng.random() < min(1, A * np.exp(-K * (a - s)) * DT): q -= 1; cash += a; nf += 1
            s += SIG * np.sqrt(DT) * rng.standard_normal()
        res[i] = cash + q * s, q, nf
    return res
for g in [0.1]:
    for sym in [False, True]:
        R = as_sim(g, 1000, np.random.default_rng(40), sym=sym)
        print(f"    γ = {g}，{'对称（同价差、以中间价为中心）' if sym else 'AS 库存策略'}：1000 条路径 P&L 均值 {R[:, 0].mean():.2f}、标准差 {R[:, 0].std():.2f} USDT，期末 |q| 均值 {np.abs(R[:, 1]).mean():.2f}，成交笔数 {R[:, 2].mean():.1f}")
print("    P&L 均值 / 标准差 随 γ（各 400 条路径，AS 库存策略）：")
for g in [0.01, 0.05, 0.1, 0.3, 1.0]:
    R = as_sim(g, 400, np.random.default_rng(41))
    print(f"      γ = {g:<5}：均值 {R[:, 0].mean():6.2f}，标准差 {R[:, 0].std():5.2f}，期末 |q| {np.abs(R[:, 1]).mean():.2f}")
f8 = 0.0003
print(f"    资金费率 +0.03%/8h 在期内结算：多头每 ETH 付 S·f = {S0 * f8:.2f} USDT，保留价下移 {S0 * f8:.2f}；等价于目标库存 q* = −S·f/(γσ²τ) = {-S0 * f8 / (0.1 * SIG ** 2):.2f} ETH")
r, b, a_ = as_quotes(S0, 0, 1.0, 0.1, sig=0.25)
print(f"    手算 4（现货对冲后基差 σ_b = 0.25）：偏斜 γσ_b²τ = {0.1 * 0.25 ** 2:.5f}/ETH，价差 {a_ - b:.4f} USDT（{(a_ - b) / S0 * 1e4:.1f} bp），目标库存 q* = {-S0 * f8 / (0.1 * 0.25 ** 2):.0f} ETH")
print(f"    若把同样的费率摊成每分钟的漂移：S·f/480 = {S0 * f8 / 480:.5f} USDT/分钟，对 1 分钟视界的报价几乎没有影响")

# ---------------------------------------------------------------
print("\n[5] VPIN：每根 K 线非知情买卖 ~ Poisson(50)；第 200–300 根有知情买单 Poisson(μ)；第 400–500 根只有噪声波动 ×3")
def vpin_sim(rng, mu=40, eps=50, VB=1000, nwin=10, lamp=0.05, sn=0.5):
    nb = 600
    B = rng.poisson(eps, nb) + np.where((np.arange(nb) >= 200) & (np.arange(nb) < 300), rng.poisson(mu, nb), 0)
    Sx = rng.poisson(eps, nb)
    sd = np.where((np.arange(nb) >= 400) & (np.arange(nb) < 500), 3 * sn, sn)
    dP = lamp * (B - Sx) + sd * rng.standard_normal(nb)
    Vol = B + Sx
    bvc = Vol * Phi(dP / dP.std())
    out = {}
    for name, buy in [("真实方向", B.astype(float)), ("BVC", bvc)]:
        # 按成交量分桶：把每根 K 线的量按比例切到容量为 VB 的桶里
        cumV = np.cumsum(Vol); cumB = np.cumsum(buy); edges = np.arange(VB, cumV[-1], VB)
        Bk = np.interp(edges, cumV, cumB); bb = np.diff(np.r_[0, Bk])
        imb = np.abs(2 * bb - VB) / VB
        bar_of = np.searchsorted(cumV, edges)
        vp = np.convolve(imb, np.ones(nwin) / nwin, mode="full")[:len(imb)]
        vp[:nwin - 1] = np.nan
        out[name] = (bar_of, vp, imb)
    return out
rng = np.random.default_rng(5)
o = vpin_sim(rng)
for name, (bar, vp, imb) in o.items():
    seg = lambda lo, hi: np.nanmean(imb[(bar >= lo) & (bar < hi)])
    print(f"    {name}：桶不平衡均值 平静期 {seg(100, 200):.3f}，知情期 {seg(200, 300):.3f}，纯波动期 {seg(400, 500):.3f}")
print(f"    理论：真实方向、无知情 E|2B−V|/V ≈ √(2/(π·VB)) = {np.sqrt(2 / (np.pi * 1000)):.3f}；知情期 μ/(2ε+μ) = {40 / 140:.3f}")
rep = []
for sd in range(200):
    o = vpin_sim(np.random.default_rng(1000 + sd))
    rep.append([np.mean(o[nm][2][(o[nm][0] >= lo) & (o[nm][0] < hi)]) for nm in ["BVC", "真实方向"] for lo, hi in [(100, 200), (400, 500)]])
rep = np.array(rep); ratio = rep[:, 1] / rep[:, 0]
print(f"    200 次重复：BVC 平静期 {rep[:, 0].mean():.3f} → 纯波动期 {rep[:, 1].mean():.3f}，比值中位数 {np.median(ratio):.2f}（5%–95%：{np.percentile(ratio, 5):.2f}–{np.percentile(ratio, 95):.2f}，{np.mean(ratio > 1):.0%} 的重复中升高）；真实方向 {rep[:, 2].mean():.3f} → {rep[:, 3].mean():.3f}")

# ---------------------------------------------------------------
print("\n[6] 掠夺性交易：被迫卖出 X = 1000 ETH，分 T = 5 期；永久冲击 λ = 0.1、临时冲击 η = 0.2（USDT/ETH）")
Xd, Tn, lp, eta = 1000.0, 5, 0.1, 0.2
Aq = lp * Xd * (1 - 1 / (2 * Tn)) - eta * Xd / Tn
for N in [1, 2, 5, 50]:
    z = Aq / (2 * eta * (N + 1)); Z = N * z
    prof = z * (Aq - 2 * eta * Z)
    extra = Xd / Tn * ((lp / 2 + eta) * Z + (Tn - 1) * lp * Z)
    print(f"    掠夺者 N = {N:>2}：每人先卖 z* = {z:.2f}，合计 {Z:.1f}；每人利润 {prof:.1f}，合计 {N * prof:.1f}；被迫卖方多付 {extra:.1f} USDT")
print("    卖出期数 T 的影响（N = 1）：" + "，".join(f"T = {T}: A = {lp * Xd * (1 - 1 / (2 * T)) - eta * Xd / T:.1f}" for T in [2, 3, 5, 10]))
zz = optimize.minimize_scalar(lambda z: -z * (Aq - 2 * eta * z), bounds=(0, 1000), method="bounded").x
print(f"    N = 1 的数值最优 z = {zz:.3f}（闭式 A/(4η) = {Aq / (4 * eta):.3f}）")

# ---------------------------------------------------------------
print("\n[7] 拥挤交易：N 个套利者看到同一信号 α = 20，收益 x_i(α − κX) − ½γσ²x_i²，κ = 1，γσ² = 4")
al, ka, gs = 20.0, 1.0, 4.0
for N in [1, 2, 10, 100]:
    xs = al / (ka * (N + 1) + gs); X = N * xs
    m = N * al / (gs + ka * N)                      # 均值场：忽略自身冲击的不动点
    print(f"    N = {N:>3}：x* = {xs:.3f}，总头寸 {X:.2f}（均值场 {m:.2f}，上限 α/κ = {al / ka:.0f}），剩余 α {al - ka * X:.2f}，每人利润 {xs ** 2 * (ka + gs / 2):.3f}，30% 被迫平仓时留下者损失/期望利润 = {0.3 * ka * N / (ka + gs / 2):.2f}")
x = np.ones(10)
for it in range(200):
    for i in range(10):
        x[i] = (al - ka * (x.sum() - x[i])) / (2 * ka + gs)      # 逐个最优反应（Gauss–Seidel）
print(f"    N = 10 的最优反应迭代收敛到 x = {x[0]:.4f}（闭式 {al / (11 * ka + gs):.4f}）")

