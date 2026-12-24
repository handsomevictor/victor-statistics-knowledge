"""D02 加密交易机制的数学：收益与复利、APR / APY、期货基差、永续合约资金费率、保证金与强平、
AMM 恒定乘积、无常损失、LP 收益分布、资金费率套利的风险。

只用 numpy / scipy。所有数据都是模拟的，参数只取量级（例如 BTC / ETH 年化波动率约 50–80%），
不对应任何交易所某一天的真实数据。价格（50 000、3 000 等）只是便于手算的假设数字。
"""
import numpy as np
from scipy import stats

np.set_printoptions(precision=4, suppress=True)
Phi = stats.norm.cdf
YEAR = 365  # 加密市场 7×24 交易：一年 365 个交易日


# ---------------------------------------------------------------- [1] 收益的度量
print("[1] 简单收益、对数收益与波动拖累")
R = np.array([0.5, -0.5])
print(f"    +50% 再 −50%：算术平均 {R.mean():.2%}，财富 {np.prod(1 + R):.4f}，"
      f"几何平均 {np.prod(1 + R) ** 0.5 - 1:.4f}，对数收益之和 {np.log1p(R).sum():.4f}")
rng = np.random.default_rng(2024)
mu, sig = 0.20, 0.70                      # GBM 漂移（年化）与波动率（年化）：BTC 量级
mu_d, sig_d = mu / YEAR, sig / np.sqrt(YEAR)
n_path, n_day = 20000, YEAR
# 日简单收益 = exp(对数收益) − 1，对数收益 ~ N(μ_d − σ_d²/2, σ_d²)
logr = rng.normal(mu_d - sig_d ** 2 / 2, sig_d, size=(n_path, n_day))
simp = np.expm1(logr)
WT = np.exp(logr.sum(1))
print(f"    日简单收益的算术平均 = {simp.mean():.6f}（理论 μ/365 = {mu_d:.6f}）")
print(f"    日对数收益的平均     = {logr.mean():.6f}（理论 (μ − σ²/2)/365 = {(mu_d - sig_d ** 2 / 2):.6f}）")
print(f"    一年后财富：均值 {WT.mean():.4f}（理论 e^μ = {np.exp(mu):.4f}），中位数 {np.median(WT):.4f}"
      f"（理论 e^(μ−σ²/2) = {np.exp(mu - sig ** 2 / 2):.4f}），亏钱的路径占 {np.mean(WT < 1):.3f}"
      f"（理论 Φ(−(μ−σ²/2)/σ) = {Phi(-(mu - sig ** 2 / 2) / sig):.3f}）")
d = 0.03
print(f"    年化：日波动 3% × √365 = {d * np.sqrt(365):.4f}，× √252 = {d * np.sqrt(252):.4f}")
sd_ann = logr.sum(1).std()
print(f"    模拟：年对数收益的标准差 {sd_ann:.4f}，日对数收益标准差 × √365 = {logr.std() * np.sqrt(365):.4f}（σ = {sig}）")

# ---------------------------------------------------------------- [2] APR 与 APY
print("\n[2] APR ↔ APY")
f8 = 0.0001                                # 每 8 小时 0.01%
n8 = 3 * YEAR
apr = f8 * n8
print(f"    每 8 小时 0.01%：一年 {n8} 期，APR = {apr:.4%}，APY = (1+0.0001)^{n8} − 1 = {(1 + f8) ** n8 - 1:.4%}，"
      f"连续复利 e^APR − 1 = {np.expm1(apr):.4%}")
print("    APR = 10.95% 时，每年复利 n 次的 APY：" + "，".join(f"n={n} {(1 + apr / n) ** n - 1:.4%}" for n in [1, 12, 365, 1095, 8760]))
print(f"    反向：APY = 20% 对应的 APR（每日复利）= {365 * ((1.2) ** (1 / 365) - 1):.4%}，连续复利 ln(1.2) = {np.log(1.2):.4%}")

# ---------------------------------------------------------------- [3] 期货与基差
print("\n[3] 交割期货、基差与期现套利")
S, F, T = 50000.0, 51000.0, 90 / YEAR
print(f"    现货 {S:.0f}，90 天期货 {F:.0f}：基差 {F - S:.0f}，基差率 {F / S - 1:.4%}，"
      f"简单年化 {(F / S - 1) / T:.4%}，对数年化 {np.log(F / S) / T:.4%}")
r, q = 0.05, 0.03
F0 = 3000 * np.exp((r - q) * T)
print(f"    ETH 现货 3000，r = 5%，质押收益 q = 3%：90 天无套利远期 F = S·e^((r−q)T) = {F0:.2f}")
# 期现套利：借 USD 买现货、卖出期货，到期交割
fee = 0.0005
lock = (F * (1 - fee)) / (S * (1 + fee)) - 1
print(f"    期现套利锁定收益（双边各 0.05% 手续费）= {lock:.4%}，简单年化 {lock / T:.4%}；若资金成本 r = 5%，超额 {lock / T - 0.05:.4%}")

# ---------------------------------------------------------------- [4] 资金费率
print("\n[4] 永续合约资金费率：F = P + clamp(I − P, −0.05%, +0.05%)")
I, c = 0.0001, 0.0005


def funding(P, I=I, c=c):
    return P + np.clip(I - P, -c, c)


print("    溢价 → 资金费率：" + "，".join(f"{P:+.2%} → {funding(P):+.4%}" for P in [-0.0010, -0.0004, 0.0, 0.0003, 0.0006, 0.0012]))
print(f"    规律：P ∈ [I − c, I + c] = [{I - c:.2%}, {I + c:.2%}] 时资金费率恰好等于 I = {I:.2%}")
pos = 10000
print(f"    10 000 USDT 多头、资金费率 +0.03%：每期多头付出 {pos * 0.0003:.2f} USDT 给空头")
# AR(1) 溢价 → 8 小时平均 → 资金费率
rng = np.random.default_rng(7)
phi, muP, sP = 0.95, 0.0002, 0.0002        # 每小时：持续性、均值、冲击标准差
H = 24 * 365 * 4
P = np.empty(H)
P[0] = muP
eps = rng.normal(0, sP, H)
for t in range(1, H):
    P[t] = muP + phi * (P[t - 1] - muP) + eps[t]
Pbar = P.reshape(-1, 8).mean(1)
fr = funding(Pbar)
print(f"    模拟 4 年小时级溢价（φ = {phi}，均值 {muP:.2%}，冲击 sd {sP:.2%}）：")
print(f"      溢价样本 sd {P.std():.6f}，理论 s/√(1−φ²) = {sP / np.sqrt(1 - phi ** 2):.6f}；半衰期 ln0.5/lnφ = {np.log(0.5) / np.log(phi):.2f} 小时")
print(f"      资金费率：均值 {fr.mean():.4%}/8h（APR {fr.mean() * n8:.2%}），恰好等于 0.01% 的比例 {np.mean(np.isclose(fr, I)):.3f}")
ac = [np.corrcoef(Pbar[:-k], Pbar[k:])[0, 1] for k in (1, 2, 3)]
print(f"      8 小时平均溢价的自相关 ρ1..ρ3 = {np.round(ac, 3)}；近似 φ^(8k) = {np.round([phi ** (8 * k) for k in (1, 2, 3)], 3)}"
      f"（平均会让 ρ1 略大于 φ^8）")

# ---------------------------------------------------------------- [5] 强平价格与强平概率
print("\n[5] 逐仓强平价格与强平概率")


def liq_long(E, L, mmr, tau=0.0):
    return E * (1 - 1 / L + tau) / (1 - mmr - tau)


def liq_short(E, L, mmr, tau=0.0):
    return E * (1 + 1 / L - tau) / (1 + mmr + tau)


E, L, mmr = 50000.0, 10, 0.005
pl, ps = liq_long(E, L, mmr), liq_short(E, L, mmr)
print(f"    开仓 {E:.0f}，{L} 倍，mmr = {mmr:.1%}：多头强平价 {pl:.2f}（距离 {1 - pl / E:.4%}），空头强平价 {ps:.2f}（距离 {ps / E - 1:.4%}）")
print(f"    近似 1/L − mmr = {1 / L - mmr:.4%}")
pf = liq_long(E, L, mmr, 0.0005)
print(f"    计入 0.05% 手续费（开仓扣保证金 + 预留平仓费）：多头强平价 {pf:.2f}（距离 {1 - pf / E:.4%}）")
Q = 1.0
eq = E / L + Q * (pl - E)
print(f"    检验：强平价处权益 {eq:.4f} = 维持保证金 mmr·P = {mmr * pl:.4f}")
print("      L    多头距离   空头距离")
for LL in [2, 3, 5, 10, 20, 50, 100]:
    print(f"    {LL:>3}   {1 - liq_long(E, LL, mmr) / E:7.3%}   {liq_short(E, LL, mmr) / E - 1:7.3%}")


def p_hit_down(b, nu, s, T):
    """X_t = νt + sW_t，b < 0：P(min_{t≤T} X_t ≤ b)"""
    st = s * np.sqrt(T)
    return Phi((b - nu * T) / st) + np.exp(2 * nu * b / s ** 2) * Phi((b + nu * T) / st)


sig, Td, muA = 0.60, 30, 0.0
s_d = sig / np.sqrt(YEAR)
nu = (muA - sig ** 2 / 2) / YEAR
b = np.log(pl / E)
pa = p_hit_down(b, nu, s_d, Td)
p0 = 2 * Phi(b / (s_d * np.sqrt(Td)))
print(f"    σ = 60%，{Td} 天，10 倍多头：b = ln(P_liq/E) = {b:.4f}，σ√T = {s_d * np.sqrt(Td):.4f}")
print(f"      反射原理（无漂移）2Φ(b/σ√T) = {p0:.4f}；含漂移 ν = −σ²/2 的公式 = {pa:.4f}")
print(f"      只看到期时刻：P(X_T ≤ b) = {Phi((b - nu * Td) / (s_d * np.sqrt(Td))):.4f}（约为首达概率的一半）")
rng = np.random.default_rng(11)
npth, spd = 20000, 24
dt = 1 / spd
X = np.cumsum(rng.normal(nu * dt, s_d * np.sqrt(dt), size=(npth, Td * spd)), axis=1)
hit_h = np.mean(X.min(1) <= b)
hit_d = np.mean(X[:, spd - 1::spd].min(1) <= b)
beta = 0.5826
print(f"      蒙特卡洛 {npth} 条路径：每小时监控 {hit_h:.4f}，每日收盘监控 {hit_d:.4f}")
print(f"      Broadie–Glasserman 修正（障碍外移 0.5826σ√Δt）：小时 {p_hit_down(b - beta * s_d * np.sqrt(dt), nu, s_d, Td):.4f}，"
      f"日 {p_hit_down(b - beta * s_d, nu, s_d, Td):.4f}")
print("      L   7 天强平概率   30 天强平概率")
for LL in [2, 3, 5, 10, 20]:
    bb = np.log(liq_long(E, LL, mmr) / E)
    print(f"     {LL:>2}      {p_hit_down(bb, nu, s_d, 7):.4f}        {p_hit_down(bb, nu, s_d, 30):.4f}")

# ---------------------------------------------------------------- [6] 恒定杠杆的波动拖累
print("\n[6] 每日再平衡的恒定杠杆：对数增长率 g(L) = Lμ − L²σ²/2")
mu, sig = 0.30, 0.70
rng = np.random.default_rng(5)
logr = rng.normal((mu - sig ** 2 / 2) / YEAR, sig / np.sqrt(YEAR), size=(10000, YEAR))
Rs = np.expm1(logr)
print(f"    μ = {mu:.0%}，σ = {sig:.0%}；Kelly 杠杆 μ/σ² = {mu / sig ** 2:.3f}；零增长杠杆 2μ/σ² = {2 * mu / sig ** 2:.3f}")
print("      L    理论 g    模拟中位数   模拟均值   P(亏损>50%)")
for LL in [0.5, 1, 2, 3, 5]:
    lw = np.log(np.maximum(1 + LL * Rs, 1e-12)).sum(1)
    print(f"    {LL:>3}   {LL * mu - LL ** 2 * sig ** 2 / 2:+.4f}   {np.median(lw):+.4f}    {lw.mean():+.4f}    {np.mean(lw < np.log(0.5)):.3f}")

# ---------------------------------------------------------------- [7] AMM 恒定乘积
print("\n[7] 恒定乘积 AMM：池子 (100 ETH, 300 000 USDC)，买入 5 ETH")
x, y, dx, g = 100.0, 300000.0, 5.0, 0.003
k = x * y
dy_nofee = k / (x - dx) - y
dy = dy_nofee / (1 - g)
print(f"    k = {k:.0f}，现价 y/x = {y / x:.2f}")
print(f"    不含手续费需付 {dy_nofee:.2f} USDC，含 0.3% 手续费需付 {dy:.2f} USDC")
print(f"    平均成交价 {dy:.2f}/5 = {dy / dx:.2f}，相对现价滑点 {dy / dx / (y / x) - 1:.4%}（不含费 {dx / (x - dx):.4%} = Δx/(x−Δx)）")
P1 = (y + dy_nofee) / (x - dx)
print(f"    交易后边际价格 {P1:.2f}（不计留在池中的手续费），价格冲击 {P1 / (y / x) - 1:.4%} = (x/(x−Δx))² − 1 = {(x / (x - dx)) ** 2 - 1:.4%}")
print("    Δx/x     滑点(无费)   价格冲击")
for frac in [0.001, 0.01, 0.05, 0.1, 0.25]:
    d_ = frac * x
    print(f"    {frac:5.1%}   {d_ / (x - d_):8.4%}   {(x / (x - d_)) ** 2 - 1:8.4%}")
# 套利：外部价格从 3000 涨到 3300
Pext = 3300.0
x2 = np.sqrt(k / Pext)
y2 = np.sqrt(k * Pext)
print(f"    外部价格变为 {Pext:.0f}（无手续费）：套利者买走 {x - x2:.4f} ETH，付 {y2 - y:.2f} USDC，"
      f"按外部价卖出获利 {(x - x2) * Pext - (y2 - y):.2f} USDC")
hodl = x * Pext + y
lp = x2 * Pext + y2
print(f"    LP 价值 {lp:.2f}，持币价值 {hodl:.2f}，差 {lp - hodl:.2f}（= −套利利润），IL = {lp / hodl - 1:.4%}")

# ---------------------------------------------------------------- [8] 无常损失
print("\n[8] 无常损失 IL(r) = 2√r/(1+r) − 1")


def IL(r):
    return 2 * np.sqrt(r) / (1 + r) - 1


print("    r       IL        −(ln r)²/8")
for rr in [0.25, 0.5, 0.8, 1.25, 1.5, 2, 3, 4, 5]:
    print(f"    {rr:<5} {IL(rr):+.4%}   {-(np.log(rr)) ** 2 / 8:+.4%}")
print(f"    对称性：IL(2) = {IL(2):.6f}，IL(1/2) = {IL(0.5):.6f}")


def v3_il(r, k_):
    """区间 [P0/k, P0·k]（P0 = 1），价格变到 r 时相对持币的损失"""
    pa, pb = 1 / k_, k_
    x0 = 1 - 1 / np.sqrt(pb)
    y0 = 1 - np.sqrt(pa)
    rc = min(max(r, pa), pb)
    xr = 1 / np.sqrt(rc) - 1 / np.sqrt(pb)
    yr = np.sqrt(rc) - np.sqrt(pa)
    return (xr * r + yr) / (x0 * r + y0) - 1


print("    集中流动性区间 [1/k, k]：   k    r=1.05 的 IL   r=1.25 的 IL")
for k_ in [1.1, 1.5, 2, 4, 1e8]:
    print(f"    {k_:>29g}   {v3_il(1.05, k_):+.4%}      {v3_il(1.25, k_):+.4%}")

# ---------------------------------------------------------------- [9] LP 收益分布
print("\n[9] LP 收益 = 手续费 − 无常损失（GBM，零漂移，日频）")


def lp_sim(sig, gam, vol, Tdays, n=20000, seed=9):
    rng = np.random.default_rng(seed)
    sd = sig / np.sqrt(YEAR)
    lr = rng.normal(-sd ** 2 / 2, sd, size=(n, Tdays))
    Pp = np.exp(np.concatenate([np.zeros((n, 1)), np.cumsum(lr, 1)], 1))
    V = 2 * np.sqrt(Pp)                     # 初始 1 ETH + 1 USDC（价格归一为 1），池值 = 2√P
    fees = gam * vol * V[:, :-1].sum(1)     # 每天手续费 = 费率 × 成交量/池值 × 池值（不复投）
    il = V[:, -1] - (1 + Pp[:, -1])         # LP − 持币（不含费）
    return fees / 2, il / 2


sig, gam, vol, Td = 0.80, 0.003, 0.10, 90
fe, il = lp_sim(sig, gam, vol, Td)
net = fe + il
print(f"    σ = {sig:.0%}，费率 {gam:.1%}，日成交量 / TVL = {vol:.0%}，{Td} 天：")
print(f"      手续费均值 {fe.mean():.4%}（理论 γv·Σe^(−σ²t/8) = {gam * vol * np.sum(np.exp(-sig ** 2 * np.arange(Td) / YEAR / 8)):.4%}）")
print(f"      无常损失均值 {il.mean():.4%}（理论 e^(−σ_d²T/8) − 1，T 以天计 = {np.expm1(-sig ** 2 * Td / YEAR / 8):.4%}）")
print(f"      净收益（相对持币）均值 {net.mean():.4%}，中位数 {np.median(net):.4%}，P(LP 胜过持币) = {np.mean(net > 0):.3f}，5% 分位 {np.quantile(net, 0.05):.4%}")
be = sig ** 2 / YEAR / 8 / gam
print(f"      盈亏平衡日成交量 / TVL ≈ σ²/(8·365·γ) = {be:.4f}")
print("      成交量 ∝ σ（σ = 60% 时 v = 10%）：σ   手续费    IL       净")
for s_ in [0.4, 0.6, 0.8, 1.2, 1.6]:
    fe2, il2 = lp_sim(s_, gam, vol * s_ / 0.6, Td, n=10000)
    print(f"      {s_:>34.0%}  {fe2.mean():.3%}  {il2.mean():+.3%}  {fe2.mean() + il2.mean():+.3%}")

# ---------------------------------------------------------------- [10] 资金费率套利的风险
print("\n[10] 资金费率套利（现货多 + 永续空）：强平与反转风险")


def carry_sim(Lh, fmean_ann, sig, delay_days, Tdays=90, n=4000, mmr=0.005, seed=10):
    rng = np.random.default_rng(seed)
    spd = 24
    steps = Tdays * spd
    sd = sig / np.sqrt(YEAR * spd)
    lr = rng.normal(-sd ** 2 / 2, sd, size=(n, steps + delay_days * spd))
    Pp = np.exp(np.concatenate([np.zeros((n, 1)), np.cumsum(lr, 1)], 1))
    C = 1 / Lh
    # 资金费率：8 小时 AR(1)，均值 fmean_ann/1095，φ = 0.9，平稳 sd 0.01%
    nf = Tdays * 3
    fr = np.empty((n, nf))
    m = fmean_ann / 1095
    sdf = 0.0001
    e = rng.normal(0, sdf * np.sqrt(1 - 0.81), size=(n, nf))
    fr[:, 0] = m + rng.normal(0, sdf, n)
    for j in range(1, nf):
        fr[:, j] = m + 0.9 * (fr[:, j - 1] - m) + e[:, j]
    pnl = np.empty(n)
    liq = np.zeros(n, bool)
    for i in range(n):
        cum = 0.0
        done = False
        for t in range(1, steps + 1):
            if t % 8 == 0:
                cum += fr[i, t // 8 - 1] * Pp[i, t]
            if C + cum - (Pp[i, t] - 1) <= mmr * Pp[i, t]:
                liq[i] = True
                tt = t + delay_days * spd
                pnl[i] = (Pp[i, tt] - 1) - C
                done = True
                break
        if not done:
            pnl[i] = cum
    return pnl / (1 + C), liq


print("    资金费率均值年化 10%，σ = 70%，强平后 1 天才卖出现货；90 天：")
print("    对冲杠杆  强平概率  收益均值   5% 分位   亏损概率")
for Lh in [2, 5, 10]:
    ret, lq = carry_sim(Lh, 0.10, 0.70, 1)
    print(f"    {Lh:>6}    {lq.mean():.3f}   {ret.mean():+.4%}  {np.quantile(ret, 0.05):+.4%}   {np.mean(ret < 0):.3f}")
ret, lq = carry_sim(3, -0.05, 0.70, 0)
print(f"    资金费率反转（均值年化 −5%），杠杆 3：收益均值 {ret.mean():+.4%}，亏损概率 {np.mean(ret < 0):.3f}")
