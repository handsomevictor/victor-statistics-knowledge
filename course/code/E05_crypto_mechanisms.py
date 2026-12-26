"""E05 区块链的博弈与机制：EIP-1559 基础费、三明治攻击、优先 gas 拍卖（全支付拍卖）、PBS 构建者拍卖、
质押均衡与罚没、自私挖矿 MDP、LVR 与手续费、预言机操纵成本。

只用 numpy / scipy。所有数据为模拟；协议参数「以某版本为例」，见页面说明。
"""
import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(5)
np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------
print("[1] EIP-1559 基础费更新：b' = b·(1 + (g − G*)/(G*·d))，d = 8（以伦敦升级参数为例）")
def next_base(b, g, G=15e6, d=8):
    return b * (1 + (g - G) / (G * d))
print(f"    b = 20 gwei，区块用满 30M（目标 15M）→ b' = {next_base(20, 30e6):.4f}；用了 22.5M → {next_base(20, 22.5e6):.4f}；空块 → {next_base(20, 0):.4f}")
n10 = np.log(10) / np.log(1.125)
print(f"    连续满块使基础费变成 10 倍所需块数 ln10/ln1.125 = {n10:.2f} → {int(np.ceil(n10))} 块（12 秒一块约 {np.ceil(n10) * 12 / 60:.0f} 分钟）")
tip, maxfee = 2, 30
b1 = next_base(20, 30e6)
eff = min(maxfee, b1 + tip)
print(f"    用户 maxFee = {maxfee}、小费 = {tip} gwei，下一块基础费 {b1}：实付 {eff} gwei/gas；21000 gas 的转账燃烧 {b1 * 21000 / 1e9:.6f} ETH，提议者得 {tip * 21000 / 1e9:.6f} ETH")

# 需求模型：每块到达 Poisson(λ) 笔交易（每笔 1 单位 gas，目标 T = 100，上限 200），估值 ~ 对数正态（中位数 20 gwei）
T_, LIM, MU, SG, TIP = 100, 200, np.log(20), 1.0, 1.0
def b_star(lam):
    z = stats.norm.ppf(1 - T_ / lam)          # λ·P(v ≥ b + tip) = T
    return np.exp(MU + SG * z) - TIP
def elasticity(lam):
    b = b_star(lam); v = b + TIP; z = (np.log(v) - MU) / SG
    return lam / T_ * stats.norm.pdf(z) / (SG * v) * b      # ε = −d log g / d log b 在 b* 处
def simulate_1559(lams, b0, d=8, rng=rng):
    b = b0; bs, us = [], []
    for lam in lams:
        n = rng.poisson(lam)
        v = np.exp(MU + SG * rng.standard_normal(n))
        g = min(LIM, int(np.sum(v >= b + TIP)))
        bs.append(b); us.append(g)
        b = b * (1 + (g - T_) / (T_ * d))
    return np.array(bs), np.array(us)
lams = np.r_[np.full(200, 150.0), np.full(200, 450.0), np.full(200, 150.0)]
bs, us = simulate_1559(lams, 10.0)
for lam, lo, hi in [(150, 100, 200), (450, 300, 400), (150, 500, 600)]:
    print(f"    λ = {lam}：理论均衡 b* = {b_star(lam):.2f} gwei，模拟第 {lo}–{hi} 块均值 {bs[lo:hi].mean():.2f}，平均用量 {us[lo:hi].mean():.1f}（目标 100）")
for lam in [150, 450]:
    e = elasticity(lam)
    print(f"    λ = {lam}：需求弹性 ε = {e:.3f}，线性化收缩因子 1 − ε/8 = {1 - e / 8:.4f}，偏差半衰期 ln2/(−ln(1−ε/8)) = {np.log(2) / -np.log(1 - e / 8):.1f} 块")
k = np.argmax(bs[200:] >= 0.9 * b_star(450))
print(f"    需求冲击后基础费首次达到新均衡的 90%：第 {k} 块；冲击期间满块（用量 = 200）的比例 {np.mean(us[200:200 + k] == LIM):.2f}")

# ---------------------------------------------------------------
print("\n[2] 三明治攻击（恒定乘积池）")
def swap_y_for_x(x, y, dy, f):
    out = x * (1 - f) * dy / (y + (1 - f) * dy)
    return out, x - out, y + dy                 # 手续费留在池中
def swap_x_for_y(x, y, dx, f):
    out = y * (1 - f) * dx / (x + (1 - f) * dx)
    return out, x + dx, y - out
def sandwich(x, y, v, a, f):
    e1, x1, y1 = swap_y_for_x(x, y, a, f)       # 攻击者先买
    o, x2, y2 = swap_y_for_x(x1, y1, v, f)      # 受害者买
    u, _, _ = swap_x_for_y(x2, y2, e1, f)       # 攻击者卖回
    return u - a, o
def max_front(x, y, v, s, f):
    q0 = swap_y_for_x(x, y, v, f)[0]
    g = lambda a: sandwich(x, y, v, a, f)[1] - (1 - s) * q0
    if g(0) < 0: return 0.0
    hi = y
    while g(hi) > 0: hi *= 2
    return optimize.brentq(g, 0, hi, xtol=1e-9)
x0, y0, v0, s0 = 1000.0, 3e6, 3e4, 0.01
q0 = x0 * v0 / (y0 + v0)
z = (-v0 + np.sqrt(v0 ** 2 + 4 * y0 * (y0 + v0) / (1 - s0))) / 2
a_cf = z - y0
pi, o = sandwich(x0, y0, v0, a_cf, 0.0)
print(f"    池 (1000 ETH, 3 000 000 USDC)，受害者用 30 000 USDC 买 ETH，滑点容忍 1%，无手续费")
print(f"    报价 q0 = {q0:.5f} ETH，最低成交 (1−s)q0 = {(1 - s0) * q0:.5f}")
print(f"    闭式最大抢跑额 a* = z* − y = {a_cf:.2f} USDC（数值求根 {max_front(x0, y0, v0, s0, 0.0):.2f}）")
print(f"    受害者实得 {o:.5f} ETH；攻击者利润 {pi:.2f} USDC；近似 s·v = {s0 * v0:.0f}")
for f in [0.0005, 0.003]:
    a_ = max_front(x0, y0, v0, s0, f); pf, _ = sandwich(x0, y0, v0, a_, f)
    print(f"    手续费 {f:.2%}：最大抢跑 {a_:.0f} USDC，利润 {pf:.2f} USDC")
print("    利润随滑点容忍度（费率 0.3%）：")
for s in [0.003, 0.005, 0.01, 0.02, 0.05]:
    a_ = max_front(x0, y0, v0, s, 0.003); pf = sandwich(x0, y0, v0, a_, 0.003)[0] if a_ > 0 else 0.0
    print(f"      s = {s:.1%}：a* = {a_:>9.0f}，利润 {max(pf, 0):8.2f}")

# ---------------------------------------------------------------
print("\n[3] 优先 gas 拍卖 = 全支付拍卖（完全信息，奖金 V，n 个机器人，输家付出出价的 c 倍）")
def pga_sample(n, c, V, size, rng=rng):
    u = rng.random((size, n)) ** (n - 1)         # F(b)^(n−1) = u^(n−1)，F = U
    return V * u / (c + (1 - c) * u)
V = 1.0
for n, c in [(2, 1.0), (2, 0.2), (5, 1.0), (5, 0.2)]:
    B = pga_sample(n, c, V, 400_000)
    win = B.max(1); lose_pay = c * (B.sum(1) - win)
    # 单方偏离：固定出价 b 的期望收益（对手按均衡出价）
    dev = []
    for bb in [0.2, 0.5, 0.8]:
        others = B[:, 1:].max(1)
        dev.append(np.mean(np.where(bb > others, V - bb, -c * bb)))
    print(f"    n={n}, c={c}：E[最高出价] = {win.mean():.4f}，输家支付 {lose_pay.mean():.4f}，总支付 {(win + lose_pay).mean():.4f}（理论 V = 1）；"
          f"固定出价 0.2/0.5/0.8 的期望收益 {np.round(dev, 4)}（理论 0）")
print(f"    n=2, c=1 解析：出价 ~ U(0,1)，E[出价] = 1/2，E[最高] = 2/3，E[总支付] = 1")

# ---------------------------------------------------------------
print("\n[4] PBS：构建者拍卖（区块价值 = 公共 MEV C + 私有订单流 ~ Exp(θ)，英式 / 二价）")
C_, th = 0.05, 0.02
for n in [2, 5, 10]:
    vals = C_ + rng.exponential(th, (200_000, n))
    srt = np.sort(vals, 1)
    Hn = np.sum(1 / np.arange(1, n + 1))
    print(f"    n={n:>2}：提议者收入 E[v(2)] = {srt[:, -2].mean():.5f}（理论 C + θ(H_n − 1) = {C_ + th * (Hn - 1):.5f}），"
          f"赢家利润 E[v(1) − v(2)] = {(srt[:, -1] - srt[:, -2]).mean():.5f}（理论 θ = {th}），构建者份额 {(srt[:, -1] - srt[:, -2]).mean() / srt[:, -1].mean():.3f}")
m = 3.0
vals = C_ + rng.exponential(th, (200_000, 5)); vals[:, 0] = C_ + rng.exponential(th * m, 200_000)
w = np.argmax(vals, 1); srt = np.sort(vals, 1)
print(f"    5 个构建者，其中 1 号独家订单流规模 ×{m:.0f}：1 号胜率 {np.mean(w == 0):.3f}（对称时 0.2），赢家平均利润 {(srt[:, -1] - srt[:, -2]).mean():.5f}")

# ---------------------------------------------------------------
print("\n[5] 质押均衡：收益率 r(S) = c/√S + E/S，边际质押者的机会成本 ρ")
c_iss, E_el, rho, Q = 166.0, 3e5, 0.035, 1.2e8
print(f"    共识层收益（以合并后参数的常用近似为例 c ≈ {c_iss:.0f}）：S = 30M ETH 时 c/√S = {c_iss / np.sqrt(3e7):.4%}，年发行 c√S = {c_iss * np.sqrt(3e7):,.0f} ETH")
u = (-c_iss + np.sqrt(c_iss ** 2 + 4 * E_el * rho)) / (2 * E_el)
S_star = 1 / u ** 2
print(f"    E = {E_el:,.0f} ETH/年，ρ = {rho:.1%}：均衡 S* = 1/u²，u = (−c + √(c² + 4Eρ))/(2E) → S* = {S_star / 1e6:.2f}M ETH")
print(f"    数值求根核对：{optimize.brentq(lambda S: c_iss / np.sqrt(S) + E_el / S - rho, 1e5, 1e9) / 1e6:.2f}M；均衡时发行率 c√S*/Q = {c_iss * np.sqrt(S_star) / Q:.3%}")
iss = c_iss * np.sqrt(S_star) / Q
print(f"    持币不质押者的份额每年被稀释 {iss / (1 + iss):.3%}；质押者实际份额增长 (1 + r)/(1 + 发行率) − 1 = {(1 + rho) / (1 + iss) - 1:.3%}")

# ---------------------------------------------------------------
print("\n[6] 罚没：联盟占质押比例 f 时每单位质押的损失 ℓ(f) = min(1, 1/32 + 3f)（以 Bellatrix 参数为例）")
S_tot = 3e7
for f in [1e-6, 0.01, 0.1, 1 / 3]:
    lf = min(1, 1 / 32 + 3 * f)
    print(f"    f = {f:.6f}：损失比例 {lf:.4f}，联盟总损失 {f * S_tot * lf:,.0f} ETH")
print(f"    单个 32 ETH 验证者孤立被罚：约 {32 / 32:.2f} ETH；f = 1/3 的联盟（最终性冲突所需的最小规模）：失去全部 {S_tot / 3:,.0f} ETH")

# ---------------------------------------------------------------
print("\n[7] 自私挖矿作为 MDP（Sapirshtein–Sompolinsky–Zohar 2016 的状态空间，截断 T = 20）")
def sm_build(alpha, gamma, T):
    IRR, REL, ACT = 0, 1, 2
    idx = {(a, h, f): None for a in range(T + 1) for h in range(T + 1) for f in range(3)}
    for i, key in enumerate(idx): idx[key] = i
    S, P, N, RA, RH = [], [], [], [], []
    for (a, h, f), i in idx.items():
        A = [[(alpha, (1, 0, IRR), 0, h), (1 - alpha, (0, 1, REL), 0, h)]]                 # adopt
        if a > h:                                                                         # override
            A.append([(alpha, (a - h, 0, IRR), h + 1, 0), (1 - alpha, (a - h - 1, 1, REL), h + 1, 0)])
        if a < T and h < T:
            race = [(alpha, (a + 1, h, ACT), 0, 0), (gamma * (1 - alpha), (a - h, 1, REL), h, 0),
                    ((1 - gamma) * (1 - alpha), (a, h + 1, REL), 0, 0)]
            if f == REL and a >= h >= 1: A.append(race)                                   # match
            if f == ACT and a >= h: A.append(race)                                        # wait（平局进行中）
            else: A.append([(alpha, (a + 1, h, IRR), 0, 0), (1 - alpha, (a, h + 1, REL), 0, 0)])  # wait
        for tr in A:
            tr = tr + [(0.0, (0, 0, IRR), 0, 0)] * (3 - len(tr))
            S.append(i); P.append([t[0] for t in tr]); N.append([idx[t[1]] for t in tr])
            RA.append([t[2] for t in tr]); RH.append([t[3] for t in tr])
    return len(idx), np.array(S), np.array(P), np.array(N), np.array(RA, float), np.array(RH, float), idx[(0, 0, IRR)]
def sm_opt(alpha, gamma, T=20):
    nS, S, P, N, RA, RH, s0 = sm_build(alpha, gamma, T)
    starts = np.r_[0, np.flatnonzero(np.diff(S)) + 1]
    def gain(rho):                     # 奖励 r_a − ρ(r_a + r_h) 的最优平均收益（相对价值迭代）
        R = np.sum(P * (RA - rho * (RA + RH)), 1); V = np.zeros(nS)
        for _ in range(20000):
            Vn = np.maximum.reduceat(R + np.sum(P * V[N], 1), starts)
            g = Vn[s0] - V[s0]; Vn = Vn - Vn[s0]
            if np.max(np.abs(Vn - V)) < 1e-9: break
            V = Vn
        return g
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gain(mid) > 0 else (lo, mid)
    return (lo + hi) / 2
def es(a, g): return (a * (1 - a) ** 2 * (4 * a + g * (1 - 2 * a)) - a ** 3) / (1 - a * (1 + (2 - a) * a))
print("     α      γ    诚实    Eyal–Sirer   MDP 最优")
for g in [0.0, 0.5]:
    for a in [0.25, 0.30, 1 / 3, 0.35, 0.40]:
        print(f"    {a:.3f}  {g:.1f}   {a:.4f}   {max(es(a, g), 0):.4f}      {sm_opt(a, g):.4f}")
for a in [0.25, 0.35]:
    print(f"    γ = 1，α = {a}：MDP {sm_opt(a, 1.0):.4f}，闭式 α/(1−α) = {a / (1 - a):.4f}")
def threshold(g):
    lo, hi = 0.20, 0.40
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if sm_opt(mid, g) > mid + 1e-6 else (mid, hi)
    return (lo + hi) / 2
for g in [0.0, 0.5]:
    print(f"    γ = {g}：MDP 最优策略的盈利阈值 ≈ {threshold(g):.4f}；Eyal–Sirer 策略阈值 (1−γ)/(3−2γ) = {(1 - g) / (3 - 2 * g):.4f}")

# ---------------------------------------------------------------
print("\n[8] LVR：LP 相对再平衡组合的损失")
sig, Vpool, L = 0.8, 1e7, None
print(f"    σ = 80%，池子价值 1000 万美元：LVR 速率 σ²/8·V = {sig ** 2 / 8 * Vpool:,.0f} 美元/年 = {sig ** 2 / 8 * Vpool / 365:,.0f} 美元/天")
print(f"    手续费 0.3% 时覆盖 LVR 所需的日成交量 {sig ** 2 / 8 * Vpool / 365 / 0.003:,.0f} 美元（TVL 的 {sig ** 2 / 8 / 365 / 0.003:.2%}）")
# (a) 无手续费、每块都套利：逐块累加 LP 与再平衡组合之差
def lvr_paths(sig, f, dt, n, npaths, rng, poisson=True):
    L = 1.0; P = np.ones(npaths); p = np.ones(npaths)
    arb = np.zeros(npaths); fee = np.zeros(npaths); lvr_th = np.zeros(npaths); ntr = np.zeros(npaths)
    for t in range(n):
        h = rng.exponential(dt, npaths) if poisson else np.full(npaths, dt)
        P = P * np.exp(-0.5 * sig ** 2 * h + sig * np.sqrt(h) * rng.standard_normal(npaths))
        lvr_th += sig ** 2 / 8 * 2 * L * np.sqrt(P) * h        # 用区间末价格近似 ∫ σ²/8 V dt
        up = P > p / (1 - f); dn = P < p * (1 - f)
        pn = np.where(up, P * (1 - f), np.where(dn, P / (1 - f), p))
        dx = L * (1 / np.sqrt(p) - 1 / np.sqrt(pn)); dy = L * (np.sqrt(pn) - np.sqrt(p))   # 池子 ETH 流出 dx、USDC 净流入 dy
        prof = np.where(up, P * dx - dy / (1 - f), np.where(dn, -dy + P * dx / (1 - f), 0.0))
        fe = np.where(up, f * dy / (1 - f), np.where(dn, -f * P * dx / (1 - f), 0.0))       # 套利者付给 LP 的手续费（按市价计）
        arb += prof; fee += fe; ntr += up | dn; p = pn
    return arb, fee, lvr_th, ntr / n
dt = 12 / (365 * 86400); nblk = 7200 * 7
arb, _, lth, ptr = lvr_paths(sig, 0.0, dt, nblk, 200, rng)
print(f"    (a) 无手续费、7 天、200 条路径：套利者利润 / 理论 LVR 的均值 {np.mean(arb) / np.mean(lth):.4f}（理论 1）")
print("    (b) 有手续费（泊松出块，平均 12 秒）：P_trade = 1/(1 + f√(2λ)/σ)（稳态精确），套利利润 ≈ LVR × P_trade（快出块渐近）")
lam = 1 / dt
for f in [0.0005, 0.003, 0.01]:
    arb, fee, lth, ptr = lvr_paths(sig, f, dt, nblk, 200, rng)
    print(f"      f = {f:.2%}：套利利润 / LVR = {np.mean(arb) / np.mean(lth):.4f}，有套利的块占比 {np.mean(ptr):.4f}，公式 {1 / (1 + f * np.sqrt(2 * lam) / sig):.4f}；"
          f"套利者付的手续费 / LVR = {np.mean(fee) / np.mean(lth):.4f}，两者之和 {(np.mean(arb) + np.mean(fee)) / np.mean(lth):.4f}")
arb, _, lth, ptr = lvr_paths(sig, 0.003, dt, nblk, 200, rng, poisson=False)
print(f"      对照：固定 12 秒出块、f = 0.30%：套利利润 / LVR = {np.mean(arb) / np.mean(lth):.4f}，有套利的块占比 {np.mean(ptr):.4f}")
print("    (c) 对冲后 LP 的年化净收益 = f·v(f) − σ²/8·P_trade，噪声成交 v(f) = v0·exp(−f/φ)（φ = 0.5%：费率越高，噪声交易越少）")
for vday in [0.05, 0.2]:
    fs = np.linspace(1e-4, 0.03, 3000)
    net = fs * vday * 365 * np.exp(-fs / 0.005) - sig ** 2 / 8 / (1 + fs * np.sqrt(2 * lam) / sig)
    j = np.argmax(net)
    print(f"      v0 = 日 {vday:.0%} TVL：最优费率 {fs[j]:.4%}，净收益 {net[j]:+.2%}/年；费率 0.05% 时 {net[np.argmin(abs(fs - 0.0005))]:+.2%}，0.3% 时 {net[np.argmin(abs(fs - 0.003))]:+.2%}")

# ---------------------------------------------------------------
print("\n[9] 预言机操纵成本（恒定乘积池现价预言机 / TWAP）")
def push_cost(Vp, r):
    """把池价推到 r 倍、随后被套利拉回，操纵者的损失（不计手续费），池子价值 Vp。"""
    return Vp / 2 * (np.sqrt(r) - 1) ** 2 / np.sqrt(r)
Vp = 2e7
for d in [0.05, 0.10, 0.30]:
    print(f"    池子 2000 万美元，推高 {d:.0%}：一次的损失 {push_cost(Vp, 1 + d):,.0f}（近似 Vδ²/8 = {Vp * d * d / 8:,.0f}）")
for N in [1, 10, 30]:
    print(f"    N = {N:>2} 块 TWAP 抬高 10%：每块都被套利拉回 → 成本 {N * push_cost(Vp, 1.1):,.0f}；若攻击者连续出 N 块 → 约 {push_cost(Vp, 1.1):,.0f}")
LTV, Ccol = 0.8, 2e7
for d in [0.1, 0.3, 0.5]:
    prof = LTV * Ccol * (1 + d) - Ccol
    print(f"    抵押 2000 万、LTV 80%、预言机高估 {d:.0%}：借出 {LTV * Ccol * (1 + d):,.0f}，弃仓利润 {prof:+,.0f}；"
          f"现价预言机的操纵成本 {push_cost(Vp, 1 + d):,.0f}，30 块 TWAP {30 * push_cost(Vp, 1 + d):,.0f}")
print(f"    弃仓有利可图需要 δ > 1/LTV − 1 = {1 / LTV - 1:.0%}")
