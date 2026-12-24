"""D06 市场微观结构与高频数据：订单簿与微价格、Roll 价差、成交方向推断、微观结构噪声与已实现方差（签名图、TSRV）、
Epps 效应与 Hayashi–Yoshida、日内季节性、Hawkes 自激过程（Ogata 模拟、MLE、时间重标定检验）、价格冲击、Almgren–Chriss 最优执行。

只用 numpy / scipy。所有数据均为模拟，参数为量级假设（不是任何交易所的真实数据）：
  BTC 日波动率 3%（年化约 57%），1 秒采样，噪声标准差 ω ≈ 1 bp。
"""
import numpy as np
from scipy import optimize, stats

rng = np.random.default_rng(6)
np.set_printoptions(precision=4, suppress=True)
DAY = 86400                     # 加密市场 7×24：一天 = 86 400 秒
SIG_D = 0.03                    # 日波动率（对数收益标准差）
IV = SIG_D ** 2                 # 一天的积分方差


def sim_day(n=DAY, omega=1e-4, sig=SIG_D, rng=rng):
    """有效对数价格 X（布朗运动，n 步）与观测对数价格 Y = X + ε，ε ~ N(0, ω²) 独立。"""
    X = np.r_[0.0, np.cumsum(rng.normal(0, sig / np.sqrt(n), n))]
    return X, X + rng.normal(0, omega, n + 1)


def rv(y, step=1, offset=0):
    """在步长 step、起点 offset 的网格上计算已实现方差 Σ r²。"""
    p = y[offset::step]
    return np.sum(np.diff(p) ** 2)


# ---------------------------------------------------------------
print("[1] 直觉：同一天的数据，采样越密，「已实现波动率」越大")
X, Y = sim_day()
print(f"    真实积分方差 IV = {IV:.2e}（日波动率 3%）；噪声 ω = 1 bp")
for step, nm in [(1, "1 秒"), (60, "1 分钟"), (300, "5 分钟"), (1800, "30 分钟")]:
    r_ = rv(Y, step)
    print(f"    {nm:<6} RV = {r_:.3e}  → 日波动率 {np.sqrt(r_) * 100:.2f}%，年化 {np.sqrt(r_ * 365) * 100:.0f}%（无噪声的同一路径：{np.sqrt(rv(X, step)) * 100:.2f}%）")

# ---------------------------------------------------------------
print("\n[2] 订单簿：中间价、加权中间价（微价格）、队列赛跑")
bid, ask, vb, va = 3000.0, 3000.1, 8.0, 2.0
I_ = vb / (vb + va)
print(f"    买一 {bid} × {vb}，卖一 {ask} × {va}：中间价 {(bid + ask) / 2:.3f}，不平衡 I = {I_:.2f}，"
      f"微价格 I·ask + (1−I)·bid = {I_ * ask + (1 - I_) * bid:.3f}")


def queue_race(qb, qa, m=4000, cap=20000, rng=rng):
    """两条最优队列各自做对称随机游走（挂单 +1、撤单或被成交 −1）。卖一队列先耗尽 → 中间价上移。"""
    b = np.full(m, qb); a = np.full(m, qa); res = np.full(m, -1)
    for _ in range(cap):
        act = res < 0
        if not act.any(): break
        k = act.sum(); side = rng.random(k) < 0.5; step = np.where(rng.random(k) < 0.5, 1, -1)
        bi = b[act]; ai = a[act]
        bi = bi + np.where(side, step, 0); ai = ai + np.where(side, 0, step)
        b[act] = bi; a[act] = ai
        r_ = res[act]; r_[ai == 0] = 1; r_[(bi == 0) & (ai != 0)] = 0; res[act] = r_
    done = res >= 0
    return res[done].mean(), done.mean()


print("    qb  qa   I=qb/(qa+qb)  1−(2/π)arctan(qa/qb)  模拟 P(下一次变动向上)")
for qb, qa in [(1, 1), (3, 1), (8, 2), (2, 8), (5, 5), (12, 3)]:
    pu, frac = queue_race(qb, qa)
    print(f"    {qb:>2}  {qa:>2}   {qb / (qa + qb):.3f}         {1 - 2 / np.pi * np.arctan(qa / qb):.3f}               {pu:.3f}")
# AMM 等价深度：恒定乘积 x·y = k，把价格从 p 推到 p' 需要卖出的 X 数量
x0, y0 = 1000.0, 3_000_000.0; k = x0 * y0; p0 = y0 / x0
dx = 10.0; dy = y0 - k / (x0 + dx)
print(f"    AMM（{x0:.0f} ETH / {y0:,.0f} USDC）卖出 {dx:.0f} ETH：得 {dy:,.1f} USDC，均价 {dy / dx:.2f}，"
      f"成交后边际价格 {k / (x0 + dx) ** 2:.2f}（下跌 {(1 - k / (x0 + dx) ** 2 / p0) * 1e4:.0f} bp）")

# ---------------------------------------------------------------
print("\n[3] Roll 模型：p_t = m_t + (s/2)·q_t")
p6 = np.array([3000.0, 3000.4, 3000.0, 3000.4, 3000.4, 3000.0])
dp = np.diff(p6); d0 = dp - dp.mean()
g1 = np.mean(d0[1:] * d0[:-1])
print(f"    算例 6 笔成交：Δp = {dp}，均值 {dp.mean():.2f}；滞后 1 乘积 {d0[1:] * d0[:-1]}")
print(f"    γ̂₁ = {g1:.4f}（4 对取平均）→ Roll 价差 ŝ = 2√(−γ̂₁) = {2 * np.sqrt(-g1):.4f}（真实报价价差 0.4）")


def roll_sim(n, s, sig_u, rho=0.0, phi=0.0, rng=rng):
    """q：自相关为 ρ 的 ±1 马尔可夫链；有效价格增量 u：AR(1) 系数 φ。"""
    q = np.empty(n); q[0] = 1
    flip = rng.random(n) < (1 - rho) / 2
    for t in range(1, n): q[t] = -q[t - 1] if flip[t] else q[t - 1]
    e = rng.normal(0, sig_u * np.sqrt(1 - phi ** 2), n); u = np.empty(n); u[0] = rng.normal(0, sig_u)
    for t in range(1, n): u[t] = phi * u[t - 1] + e[t]
    return np.cumsum(u) + s / 2 * q


def acov1(p):
    d = np.diff(p); d = d - d.mean(); return np.mean(d[1:] * d[:-1])


s, sig_u = 0.4, 0.15
for rho, phi in [(0.0, 0.0), (0.4, 0.0), (0.0, 0.3)]:
    g = acov1(roll_sim(200_000, s, sig_u, rho, phi))
    th = phi * sig_u ** 2 - s ** 2 / 4 * (1 - rho) ** 2
    est = f"ŝ = {2 * np.sqrt(-g):.4f}" if g < 0 else "γ̂₁ > 0，Roll 估计无定义"
    print(f"    ρ(方向)={rho:.1f}，φ(有效价格动量)={phi:.1f}：γ̂₁ = {g:+.5f}（理论 {th:+.5f}），{est}（真值 0.4）")

# ---------------------------------------------------------------
print("\n[4] 成交方向推断：tick rule、quote rule、Lee–Ready；方向的长记忆")


def sign_sim(n, s, sig_m, p_in=0.2, delay=0, tick=0.1, rng=rng):
    """有效价格 m 随机游走；报价 = m ± s/2 取整到最小价位；部分成交（概率 p_in）在价差内部（隐藏单 / 中间价成交）。
    观察者看到的报价滞后 delay 笔成交。"""
    m = 3000 + np.cumsum(rng.normal(0, sig_m, n))
    bid = np.floor((m - s / 2) / tick) * tick; ask = bid + np.maximum(tick, np.round(s / tick) * tick)
    q = np.where(rng.random(n) < 0.5, 1, -1)
    inside = rng.random(n) < p_in
    price = np.where(q > 0, ask, bid)
    price = np.where(inside, (bid + ask) / 2, price)                     # 中间价成交
    mid_obs = np.r_[np.full(delay, (bid[0] + ask[0]) / 2), ((bid + ask) / 2)[:n - delay]] if delay else (bid + ask) / 2
    # tick rule：与上一个「不同」的价格比较
    tr = np.zeros(n); last = 0
    for t in range(1, n):
        d = price[t] - price[t - 1]
        last = 1 if d > 1e-9 else (-1 if d < -1e-9 else last)
        tr[t] = last
    qr = np.where(price > mid_obs + 1e-9, 1, np.where(price < mid_obs - 1e-9, -1, 0))
    lr = np.where(qr != 0, qr, tr)
    ok = slice(1, None)
    return [np.mean(x[ok] == q[ok]) for x in (tr, qr, lr)]


print("    σ_m/s   延迟   tick rule   quote rule(中间价算错)   Lee–Ready")
for sm, dl in [(0.05, 0), (0.3, 0), (0.05, 5), (0.3, 5)]:
    a = sign_sim(100_000, 0.2, sm, delay=dl)
    print(f"    {sm / 0.2:.2f}    {dl:>2}     {a[0]:.3f}       {a[1]:.3f}                    {a[2]:.3f}")


def metaorder_signs(n, alpha, k=20, rng=rng):
    """Lillo–Mike–Farmer：k 个交易者各自拆单，母单长度 ~ Pareto(α)，每步随机一个交易者成交一笔。"""
    sg = rng.choice([-1, 1], k); left = np.ceil(rng.pareto(alpha, k) + 1).astype(int); out = np.empty(n)
    who = rng.integers(0, k, n)
    for t in range(n):
        i = who[t]; out[t] = sg[i]; left[i] -= 1
        if left[i] == 0: sg[i] = rng.choice([-1, 1]); left[i] = int(np.ceil(rng.pareto(alpha) + 1))
    return out


eps = metaorder_signs(300_000, 1.5)
lags = np.unique(np.round(np.logspace(0, 3, 13)).astype(int))
ac = np.array([np.mean(eps[l:] * eps[:-l]) - eps.mean() ** 2 for l in lags])
sl = np.polyfit(np.log(lags[ac > 0][3:]), np.log(ac[ac > 0][3:]), 1)[0]
print(f"    母单长度尾指数 α=1.5：方向自相关 C(1)={ac[0]:.3f}，C(10)={ac[lags == 10][0]:.3f}，C(1000)={ac[-1]:.4f}；"
      f"对数–对数斜率 {sl:.2f}（理论 −(α−1) = −0.5）")

# ---------------------------------------------------------------
print("\n[5] 微观结构噪声与已实现方差")
n, om = DAY, 1e-4
print(f"    算例：n = {n}，ω² = {om ** 2:.0e}，IV = {IV:.0e} → E[RV] = IV + 2nω² = {IV:.1e} + {2 * n * om ** 2:.3e} = {IV + 2 * n * om ** 2:.3e}")
print(f"          5 分钟：n = 288 → E[RV] = {IV + 2 * 288 * om ** 2:.4e}，隐含日波动率 {np.sqrt(IV + 2 * 288 * om ** 2) * 100:.3f}%")
# 蒙特卡洛：较小的 n 以便多次重复
nn, M, om2 = 2000, 4000, 3e-4
Xs = np.cumsum(rng.normal(0, SIG_D / np.sqrt(nn), (M, nn)), 1); Xs = np.c_[np.zeros(M), Xs]
Ys = Xs + rng.normal(0, om2, (M, nn + 1))
RVs = np.sum(np.diff(Ys, axis=1) ** 2, 1)
v = IV / nn + 2 * om2 ** 2
print(f"    蒙特卡洛（n={nn}，ω={om2:.0e}，{M} 天）：E[RV] 模拟 {RVs.mean():.4e}，公式 {IV + 2 * nn * om2 ** 2:.4e}")
print(f"      Var[RV] 模拟 {RVs.var():.3e}，精确公式 2n·v² + 4(n−1)ω⁴ = {2 * nn * v ** 2 + 4 * (nn - 1) * om2 ** 4:.3e}")
# 签名图
print("    签名图（一天，ω = 1 bp；子网格平均）：")
X, Y = sim_day(omega=1e-4)
for step in [1, 5, 15, 60, 300, 900, 1800]:
    avg = np.mean([rv(Y, step, o) for o in range(0, step, max(1, step // 20))])
    print(f"      Δ = {step:>4} 秒：RV = {avg:.3e}，理论 IV + 2(n/Δ)ω² = {IV + 2 * DAY / step * 1e-8:.3e}")
IQ = SIG_D ** 4
nstar = (IQ / (4 * om ** 4)) ** (1 / 3)
print(f"    MSE 最优采样（只保留主导项 2IQ/n + 4n²ω⁴）：n* = (IQ/(4ω⁴))^(1/3) = {nstar:.0f}，Δ* ≈ {DAY / nstar:.0f} 秒")


def tsrv(y, K):
    n_ = len(y) - 1
    rv_all = np.sum(np.diff(y) ** 2)
    rv_avg = np.mean([np.sum(np.diff(y[k::K]) ** 2) for k in range(K)])
    nbar = (n_ - K + 1) / K
    return (rv_avg - nbar / n_ * rv_all) / (1 - nbar / n_)


print("    100 天模拟（ω = 1 bp）：估计量的偏差与标准差（单位 1e-4，IV = 9）")
est = {"RV 1 秒": [], "RV 5 分钟": [], f"RV Δ*={DAY / nstar:.0f}s": [], "TSRV K=5": [], "TSRV K=30": [], "TSRV K=300": []}
for d in range(100):
    X, Y = sim_day(omega=1e-4)
    est["RV 1 秒"].append(rv(Y)); est["RV 5 分钟"].append(rv(Y, 300))
    st = int(round(DAY / nstar)); est[f"RV Δ*={DAY / nstar:.0f}s"].append(rv(Y, st))
    for K in (5, 30, 300): est[f"TSRV K={K}"].append(tsrv(Y, K))
for k_, v_ in est.items():
    v_ = np.array(v_) * 1e4
    print(f"      {k_:<14} 均值 {v_.mean():7.3f}  偏差 {v_.mean() - 9:+7.3f}  标准差 {v_.std():.3f}  RMSE {np.sqrt(np.mean((v_ - 9) ** 2)):.3f}")
cst = (12 * om ** 4 / IQ) ** (1 / 3)
print(f"    TSRV 的渐近最优子网格数 K* = c*·n^(2/3)，c* = (12ω⁴/IQ)^(1/3) = {cst:.2e} → K* ≈ {cst * DAY ** (2 / 3):.1f}")
ra = np.sum(np.diff(Y) ** 2)
print(f"    噪声方差的估计：ω̂² = RV(1s)/(2n) → ω̂ = {np.sqrt(ra / (2 * DAY)) * 1e4:.3f} bp；扣除 IV 后 (RV(1s) − TSRV)/(2n) → ω̂ = {np.sqrt((ra - tsrv(Y, 5)) / (2 * DAY)) * 1e4:.3f} bp（真值 1）")

# ---------------------------------------------------------------
print("\n[6] Epps 效应与 Hayashi–Yoshida（无噪声，只有非同步交易）")


def epps_sim(days, lam1, lam2, rho=0.8, sig=SIG_D, rng=rng):
    out = []
    for _ in range(days):
        t1 = np.cumsum(rng.exponential(1 / lam1, int(DAY * lam1 * 1.3)))
        t1 = t1[t1 < DAY]
        t2 = np.cumsum(rng.exponential(1 / lam2, int(DAY * lam2 * 1.3) + 50)); t2 = t2[t2 < DAY]
        tt = np.r_[0.0, np.union1d(t1, t2), DAY]
        dt = np.diff(tt); z1 = rng.normal(size=len(dt)); z2 = rng.normal(size=len(dt))
        w1 = np.r_[0, np.cumsum(sig / np.sqrt(DAY) * np.sqrt(dt) * z1)]
        w2 = np.r_[0, np.cumsum(sig / np.sqrt(DAY) * np.sqrt(dt) * (rho * z1 + np.sqrt(1 - rho ** 2) * z2))]
        out.append((tt, w1, w2, np.r_[0.0, t1], np.r_[0.0, t2]))
    return out


def prev_tick(tt, w, tobs, grid):
    """grid 上每个时刻最近一次成交（≤ t）的价格。"""
    idx = np.searchsorted(tobs, grid, side="right") - 1
    return np.interp(tobs[idx], tt, w)


def hy(tt, w1, w2, t1, t2):
    x1 = np.interp(t1, tt, w1); x2 = np.interp(t2, tt, w2)
    r1 = np.diff(x1)
    nxt = np.searchsorted(t2, t1[1:], side="left"); nxt = np.minimum(nxt, len(t2) - 1)
    prv = np.searchsorted(t2, t1[:-1], side="right") - 1
    return np.sum(r1 * (x2[nxt] - x2[prv]))


lam1, lam2 = 1.0, 1 / 10
data = epps_sim(20, lam1, lam2)
c = 1 / lam1 + 1 / lam2 - 2 / (lam1 + lam2)
print(f"    BTC 平均每 {1 / lam1:.0f} 秒一笔，山寨币平均每 {1 / lam2:.0f} 秒一笔，真实相关 0.8；c = 1/λ₁ + 1/λ₂ − 2/(λ₁+λ₂) = {c:.2f} 秒")
for D in [1, 10, 60, 300, 1800]:
    g = np.arange(0, DAY + 1, D, dtype=float)
    s12 = s11 = s22 = 0.0
    for tt, w1, w2, t1, t2 in data:
        a = np.diff(prev_tick(tt, w1, t1, g)); b = np.diff(prev_tick(tt, w2, t2, g))
        s12 += a @ b; s11 += a @ a; s22 += b @ b
    th = 0.8 * max(0.0, 1 - c / D)
    print(f"      Δ = {D:>4} 秒：已实现相关 {s12 / np.sqrt(s11 * s22):.3f}（近似 ρ(1 − c/Δ) = {th:.3f}）")
h12 = sum(hy(*d_) for d_ in data)
h11 = sum(np.sum(np.diff(np.interp(d_[3], d_[0], d_[1])) ** 2) for d_ in data)
h22 = sum(np.sum(np.diff(np.interp(d_[4], d_[0], d_[2])) ** 2) for d_ in data)
print(f"    Hayashi–Yoshida 相关（用全部逐笔、不插值）：{h12 / np.sqrt(h11 * h22):.3f}")

# ---------------------------------------------------------------
print("\n[7] 日内季节性（假设的季节函数，不是真实数据）")
hrs = np.arange(24)
f_true = 1 + 0.35 * np.cos(2 * np.pi * (hrs - 15) / 24) + 0.4 * np.isin(hrs, [0, 8, 16])
f_true = f_true / np.sqrt(np.mean(f_true ** 2))
R = rng.standard_t(5, (120, 24)) / np.sqrt(5 / 3) * f_true * SIG_D / np.sqrt(24)
f_hat = np.sqrt(np.mean(R ** 2, 0)); f_hat = f_hat / np.sqrt(np.mean(f_hat ** 2))
print(f"    120 天小时收益：估计季节因子与真值的相关 {np.corrcoef(f_hat, f_true)[0, 1]:.3f}；最大 / 最小小时波动之比 真值 {f_true.max() / f_true.min():.2f}，估计 {f_hat.max() / f_hat.min():.2f}")
Rn = rng.standard_t(5, (120, 24)) / np.sqrt(5 / 3) * f_true * SIG_D / np.sqrt(24)          # 另外 120 天（样本外）
print(f"    样本外：各小时收益标准差的变异系数 去季节化前 {np.std(np.std(Rn, 0)) / np.mean(np.std(Rn, 0)):.3f}，除以 f̂ 后 {np.std(np.std(Rn / f_hat, 0)) / np.mean(np.std(Rn / f_hat, 0)):.3f}")

# ---------------------------------------------------------------
print("\n[8] Hawkes 过程：λ(t) = μ + Σ α·exp(−β(t − tᵢ))")


def hawkes_sim(mu, alpha, beta, T, rng=rng):
    """Ogata thinning：指数核在两次事件之间单调下降，当前强度就是上界。"""
    t, ev, S = 0.0, [], 0.0                       # S = Σ exp(−β(t − tᵢ))
    while True:
        lam_bar = mu + alpha * S
        w = rng.exponential(1 / lam_bar)
        S *= np.exp(-beta * w); t += w
        if t > T: break
        if rng.random() * lam_bar <= mu + alpha * S:      # 以概率 λ(t)/λ̄ 接受
            ev.append(t); S += 1.0
    return np.array(ev)


def hawkes_ll(th, t, T):
    """对数似然，O(n) 递推：A_i = exp(−β(tᵢ − tᵢ₋₁))·(1 + A_{i−1})。"""
    mu, alpha, beta = th
    A = np.zeros(len(t))
    for i in range(1, len(t)): A[i] = np.exp(-beta * (t[i] - t[i - 1])) * (1 + A[i - 1])
    return np.sum(np.log(mu + alpha * A)) - mu * T - alpha / beta * np.sum(1 - np.exp(-beta * (T - t)))


def hawkes_ll_naive(th, t, T):
    mu, alpha, beta = th
    lam = [mu + alpha * np.sum(np.exp(-beta * (ti - t[:i]))) for i, ti in enumerate(t)]
    return np.sum(np.log(lam)) - mu * T - alpha / beta * np.sum(1 - np.exp(-beta * (T - t)))


te = np.array([0.5, 1.0, 1.2]); mu, al, be = 0.5, 0.8, 2.0
A = [0.0]
for i in range(1, 3): A.append(np.exp(-be * (te[i] - te[i - 1])) * (1 + A[-1]))
print(f"    算例（μ=0.5，α=0.8，β=2，事件 0.5, 1.0, 1.2 秒）：A = {np.array(A)}，λ(tᵢ) = {mu + al * np.array(A)}")
print(f"      t = 1.2 之后瞬间强度 {mu + al * (1 + A[-1]):.4f}；T = 2 时对数似然 {hawkes_ll((mu, al, be), te, 2.0):.5f}（O(n²) 直接求和：{hawkes_ll_naive((mu, al, be), te, 2.0):.5f}）")
mu, al, be, T = 0.5, 1.4, 2.0, 20_000.0           # 分枝比 n = 0.7
ev = hawkes_sim(mu, al, be, T)
nbr = al / be
print(f"    模拟 T = {T:.0f} 秒，n = α/β = {nbr}：事件数 {len(ev)}，平均强度 {len(ev) / T:.4f}（理论 μ/(1−n) = {mu / (1 - nbr):.4f}）")
for w in [1, 10, 100]:
    cnt = np.histogram(ev, bins=np.arange(0, T + w, w))[0]
    kap = be * (1 - nbr)
    Ft = 1 + (1 / (1 - nbr) ** 2 - 1) * (1 - (1 - np.exp(-kap * w)) / (kap * w))
    print(f"      窗口 {w:>3} 秒：Fano 因子 Var/均值 = {cnt.var() / cnt.mean():.3f}（理论 {Ft:.3f}；泊松为 1）")
gaps = np.diff(ev)
print(f"      间隔的变异系数 {gaps.std() / gaps.mean():.3f}（指数分布为 1）；短于 0.1 秒的间隔比例 {np.mean(gaps < 0.1):.3f}（同均值的泊松 {1 - np.exp(-0.1 * len(ev) / T):.3f}）")
# MLE：手写对数似然 + scipy 优化；与泊松比较
ev2 = hawkes_sim(mu, al, be, 3000.0)
nll = lambda th: -hawkes_ll(np.exp(th), ev2, 3000.0)
fit = optimize.minimize(nll, np.log([0.3, 0.5, 1.0]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
mh, ah, bh = np.exp(fit.x)
fit2 = optimize.minimize(lambda th: -hawkes_ll(th, ev2, 3000.0), [0.3, 0.5, 1.0], method="L-BFGS-B", bounds=[(1e-4, None)] * 3)
H = optimize.approx_fprime(fit2.x, lambda th: optimize.approx_fprime(th, lambda u: -hawkes_ll(u, ev2, 3000.0), 1e-6)[0], 1e-6)
print(f"    MLE（T = 3000 秒，{len(ev2)} 个事件）：Nelder–Mead μ̂={mh:.3f}，α̂={ah:.3f}，β̂={bh:.3f}，n̂={ah / bh:.3f}（真值 0.5, 1.4, 2.0, 0.7）")
print(f"      L-BFGS-B（scipy）：{fit2.x}，两者对数似然 {-fit.fun:.3f} vs {-fit2.fun:.3f}")
llp = len(ev2) * np.log(len(ev2) / 3000.0) - len(ev2)
lr = 2 * (-fit.fun - llp)
print(f"      泊松 MLE λ̂ = N/T = {len(ev2) / 3000:.4f}，ℓ = {llp:.2f}；似然比 2Δℓ = {lr:.1f}（n = 0 在边界上，参考分布不是标准 χ²，但这个值远超任何临界值）")
# 时间重标定：Λ(tᵢ) − Λ(tᵢ₋₁) 应 iid ~ Exp(1)
Sv = np.zeros(len(ev2)); comp = np.zeros(len(ev2))
for i in range(1, len(ev2)):
    d_ = ev2[i] - ev2[i - 1]
    comp[i] = mh * d_ + ah / bh * (1 - np.exp(-bh * d_)) * (1 + Sv[i - 1])
    Sv[i] = np.exp(-bh * d_) * (1 + Sv[i - 1])
print(f"      时间重标定检验：Hawkes 拟合的 KS p = {stats.kstest(comp[1:], 'expon').pvalue:.3f}；泊松拟合的 KS p = {stats.kstest(np.diff(ev2) * len(ev2) / 3000, 'expon').pvalue:.2e}")
# 季节性会伪装成自激：非齐次泊松（无自激）用常数 μ 的 Hawkes 去拟合
Tn = 4 * 1440.0                                    # 4 天，单位：分钟
lam_t = lambda t: 1.0 * (1 + 0.8 * np.cos(2 * np.pi * t / 1440))
cand = np.cumsum(rng.exponential(1 / 1.8, int(Tn * 2.2))); cand = cand[cand < Tn]
evs = cand[rng.random(len(cand)) < lam_t(cand) / 1.8]
f3 = optimize.minimize(lambda th: -hawkes_ll(np.exp(th), evs, Tn), np.log([0.5, 0.2, 1.0]), method="Nelder-Mead", options={"maxiter": 4000})
m3, a3, b3 = np.exp(f3.x)
print(f"    季节性陷阱：无自激的非齐次泊松（日内强度在 0.2–1.8 次/分钟之间变化），常数 μ 的 Hawkes 拟合 n̂ = {a3 / b3:.3f}，β̂ = {b3:.4f} /分钟")

# ---------------------------------------------------------------
print("\n[9] 价格冲击：Kyle λ 与平方根律")
nmo = 5000
qv = 10 ** rng.uniform(-4, -1, nmo)                # 母单规模 Q / 日成交量 V
dur = qv / 0.1                                     # 参与率 10%：执行时长（天）
Y_ = 0.7
imp = Y_ * SIG_D * np.sqrt(qv) + rng.normal(0, SIG_D * np.sqrt(dur))
bins = np.logspace(-4, -1, 10); idx = np.digitize(qv, bins) - 1
xm = np.array([np.mean(qv[idx == b]) for b in range(9)]); ym = np.array([np.mean(imp[idx == b]) for b in range(9)])
sl_, ic_ = np.polyfit(np.log(xm), np.log(ym), 1)
print(f"    {nmo} 个模拟母单（真实 I = 0.7·σ·√(Q/V)，加上执行期间的价格噪声）：分箱均值的对数–对数斜率 {sl_:.3f}，Y 估计 {np.exp(ic_) / SIG_D:.3f}")
print(f"    单个母单的信噪比很低：Q/V = 0.1% 时期望冲击 {Y_ * SIG_D * np.sqrt(1e-3) * 1e4:.1f} bp，而执行期间价格噪声标准差 {SIG_D * np.sqrt(1e-2) * 1e4:.0f} bp")
# Kyle 型线性冲击：每 5 分钟的价格变动对净主动买量回归
nb = 20_000; of = rng.normal(0, 50, nb); lam_k = 0.8
dP = lam_k * of + rng.normal(0, 60, nb)
print(f"    Kyle 型回归 ΔP = λ·OF + 噪声：λ̂ = {np.polyfit(of, dP, 1)[0]:.4f}（真值 {lam_k}）")

# ---------------------------------------------------------------
print("\n[10] Almgren–Chriss 最优执行")
X0, tau, sig, eta, lam = 100.0, 1.0, 500.0, 2.5, 1e-5
x1 = X0 / (2 + lam * sig ** 2 * tau ** 2 / eta)
E = lambda xs: eta / tau * np.sum(np.diff(xs) ** 2)
V = lambda xs: sig ** 2 * tau * np.sum(xs[1:] ** 2)
for nm, xs in [("最优", np.array([X0, x1, 0.0])), ("TWAP", np.array([X0, 50.0, 0.0]))]:
    print(f"    两期 {nm}：x₁ = {xs[1]:.2f}，第一期卖 {X0 - xs[1]:.2f}；E = {E(xs):,.0f} 美元，SD = {np.sqrt(V(xs)):,.0f} 美元，E + λV = {E(xs) + lam * V(xs):,.0f}")
r2 = optimize.minimize_scalar(lambda x: E(np.array([X0, x, 0])) + lam * V(np.array([X0, x, 0])), bounds=(0, X0), method="bounded")
print(f"    数值最小化（scipy）：x₁ = {r2.x:.4f}")


def ac_traj(X0, N, tau, sig, eta, lam):
    kt2 = lam * sig ** 2 * tau ** 2 / eta
    kap = np.arccosh(1 + kt2 / 2) / tau
    t = np.arange(N + 1) * tau
    return X0 * np.sinh(kap * (N * tau - t)) / np.sinh(kap * N * tau) if kap > 0 else X0 * (1 - t / (N * tau)), kap


N = 20; tau = 1 / 4                                      # 5 小时，每 15 分钟一期
xs, kap = ac_traj(X0, N, tau, sig, eta, lam)
# 数值：求解一阶条件的三对角线性方程
kt2 = lam * sig ** 2 * tau ** 2 / eta
Amat = np.diag(np.full(N - 1, 2 + kt2)) - np.diag(np.ones(N - 2), 1) - np.diag(np.ones(N - 2), -1)
bvec = np.zeros(N - 1); bvec[0] = X0
xn = np.linalg.solve(Amat, bvec)
print(f"    N = {N} 期：κ = {kap:.4f} /小时，sinh 解与线性方程数值解的最大差 {np.max(np.abs(xs[1:-1] - xn)):.2e}")
print(f"      持仓（每 4 期）：{xs[::4]}")
print("    效率前沿：λ           E(美元)      SD(美元)")
for lm in [0, 1e-6, 1e-5, 1e-4]:
    xx = ac_traj(X0, N, tau, sig, eta, lm)[0] if lm > 0 else X0 * (1 - np.arange(N + 1) / N)
    print(f"              {lm:<8.0e}  {E(xx):>10,.0f}   {np.sqrt(V(xx)):>10,.0f}")
# 蒙特卡洛：实施缺口的均值与标准差
lm = 1e-5; xx = ac_traj(X0, N, tau, sig, eta, lm)[0]; nk = -np.diff(xx)
xi = rng.normal(size=(20000, N))
IS = np.sum(nk * eta / tau * nk) - np.sum(xx[1:] * sig * np.sqrt(tau) * xi, 1)
print(f"    蒙特卡洛（λ = 1e-5，2 万条路径）：实施缺口均值 {IS.mean():,.0f}（公式 {E(xx):,.0f}），标准差 {IS.std():,.0f}（公式 {np.sqrt(V(xx)):,.0f}）")

# ---------------------------------------------------------------
print("\n[11] 实施缺口（implementation shortfall）的分解：买入 10 BTC 的例子（价格为假设值）")
dec, arr = 60_000.0, 60_030.0
fills = np.array([[3, 60_040.0], [3, 60_055.0], [2, 60_070.0]])     # 成交 8 BTC，2 BTC 未成交
close = 60_150.0
q_f = fills[:, 0].sum(); vw = fills[:, 0] @ fills[:, 1] / q_f
delay = q_f * (arr - dec); exe = fills[:, 0] @ (fills[:, 1] - arr); opp = (10 - q_f) * (close - dec)
print(f"    决策价 {dec:,.0f}，到达价 {arr:,.0f}，成交 {q_f:.0f} BTC，成交均价 {vw:,.2f}，未成交 2 BTC，收盘 {close:,.0f}")
print(f"    延迟成本 {delay:,.0f}，执行成本 {exe:,.0f}，机会成本 {opp:,.0f}；合计 {delay + exe + opp:,.0f} 美元 = {(delay + exe + opp) / (10 * dec) * 1e4:.1f} bp（相对 10 BTC 的决策价值）")
