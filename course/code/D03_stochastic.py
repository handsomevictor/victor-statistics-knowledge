"""D03 随机过程与随机微积分入门：随机游走 → 布朗运动、二次变差、反射原理、Itô 积分与 Itô 引理、
几何布朗运动及其参数估计、Ornstein–Uhlenbeck 过程（AR(1) 离散化与 κ 的小样本偏差）、Merton 跳扩散、
Euler–Maruyama 与 Milstein 离散化误差。

只用 numpy / scipy。所有数据由固定种子模拟；参数量级：BTC / ETH 年化波动率约 50–80%，
资金费率 / 基差的均值回复半衰期为数天到数周（假设值，用于演示）。时间单位：年（OU 部分为天）。
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(2024)
Phi = stats.norm.cdf

# ---------------------------------------------------------------------------
print("[1] 对称随机游走的缩放：W_n(1) = S_n / √n")
for n in [4, 16, 256, 4096]:
    k = np.arange(n + 1)
    pmf = stats.binom.pmf(k, n, 0.5)            # S_n = 2K - n，K ~ Bin(n, 1/2)
    x = (2 * k - n) / np.sqrt(n)
    var = np.sum(pmf * x ** 2)
    p_gt1 = np.sum(pmf[x > 1])
    print(f"    n = {n:5d}：Var = {var:.4f}，P(W_n(1) > 1) = {p_gt1:.4f}（正态极限 {1 - Phi(1):.4f}）")

# ---------------------------------------------------------------------------
print("\n[2] 布朗运动的性质（20000 条路径，步长 1/1000）")
n_path, n_step = 20000, 1000
dt = 1 / n_step
W = np.cumsum(rng.normal(0, np.sqrt(dt), (n_path, n_step)), axis=1)
s_idx, t_idx = 299, 699                        # s = 0.3, t = 0.7
print(f"    E[W_0.7] = {W[:, t_idx].mean():+.4f}（理论 0），Var[W_0.7] = {W[:, t_idx].var():.4f}（理论 0.7）")
print(f"    Cov(W_0.3, W_0.7) = {np.cov(W[:, s_idx], W[:, t_idx])[0, 1]:.4f}（理论 min(s,t) = 0.3）")
for h in [0.1, 0.01, 0.001]:
    m = int(round(h / dt))
    dq = (W[:, m - 1]) / h                      # (W_h - W_0)/h
    print(f"    h = {h:<6}：Var[(W_h - W_0)/h] = {dq.var():9.2f}（理论 1/h = {1 / h:.0f}），"
          f"P(|ΔW/h| > 10) = {np.mean(np.abs(dq) > 10):.3f}（理论 {2 * (1 - Phi(10 * np.sqrt(h))):.3f}）")
del W

# ---------------------------------------------------------------------------
print("\n[3] 二次变差")
steps = np.array([+1, +1, -1, +1]) * np.sqrt(1 / 4)
print(f"    算例：4 步随机游走，T = 1，每步 ±√(1/4) = ±0.5，路径 + + − +")
print(f"      W 的取值：{np.concatenate([[0], np.cumsum(steps)])}")
print(f"      二次变差 Σ(ΔW)² = {np.sum(steps ** 2):.4f}（任何 ±0.5 路径都等于 T = 1），一阶变差 Σ|ΔW| = {np.sum(np.abs(steps)):.4f}")
Q4 = np.sum(rng.normal(0, 0.5, (200000, 4)) ** 2, axis=1)
print(f"      正态增量、n = 4：E[Q] = {Q4.mean():.4f}（理论 T = 1），sd[Q] = {Q4.std():.4f}（理论 √(2T²/n) = {np.sqrt(2 / 4):.4f}）")
fine = rng.normal(0, np.sqrt(1 / 2 ** 14), 2 ** 14)
tt = np.linspace(0, 1, 2 ** 14 + 1)
f_smooth = 0.5 * np.sin(2 * np.pi * tt)
print("      同一条路径在越来越细的划分上：")
print("        n        Σ(ΔW)²    Σ|ΔW|     光滑函数 0.5·sin(2πt) 的 Σ(Δf)²")
for k in [2, 4, 6, 8, 10, 12, 14]:
    n = 2 ** k
    dW = fine.reshape(n, -1).sum(axis=1)
    df = np.diff(f_smooth[:: 2 ** (14 - k)])
    print(f"        {n:<8d} {np.sum(dW ** 2):8.4f} {np.sum(np.abs(dW)):9.3f}   {np.sum(df ** 2):.2e}")
print(f"    E[Σ|ΔW|] = √(2nT/π)：n = 16384 时 {np.sqrt(2 * 16384 / np.pi):.1f}")

# ---------------------------------------------------------------------------
print("\n[4] 反射原理：P(max_{t≤T} W_t ≥ a) = 2 P(W_T ≥ a)")
n_path, n_step = 20000, 2000
dW = rng.normal(0, np.sqrt(1 / n_step), (n_path, n_step))
Wp = np.cumsum(dW, axis=1)
M = np.maximum(Wp.max(axis=1), 0)
for a in [0.5, 1.0, 2.0]:
    print(f"    a = {a}：模拟（2000 步监测）{np.mean(M >= a):.4f}，公式 2(1−Φ(a)) = {2 * (1 - Phi(a)):.4f}，"
          f"终点 P(W_1 ≥ a) = {np.mean(Wp[:, -1] >= a):.4f}")
sig, T, b = 0.6, 30 / 365, np.log(1.1)
z = b / (sig * np.sqrt(T))
print(f"    算例：年化波动率 60%，30 天，触及 +10%（对数距离 b = ln1.1 = {b:.5f}，零对数漂移）")
print(f"      σ√T = {sig * np.sqrt(T):.4f}，b/(σ√T) = {z:.4f}，终点高于 +10%：{1 - Phi(z):.4f}，30 天内触及：{2 * (1 - Phi(z)):.4f}")
for m in [30, 720]:      # 每天 / 每小时检查一次
    sub = Wp[:, :: n_step // m][:, :m] if n_step % m == 0 else None
    if sub is None:
        idx = np.round(np.linspace(1, n_step, m)).astype(int) - 1
        sub = Wp[:, idx]
    hit = np.mean(sub.max(axis=1) * sig * np.sqrt(T) >= b)
    bgk = 2 * (1 - Phi((b + 0.5826 * sig * np.sqrt(T / m)) / (sig * np.sqrt(T))))
    print(f"      只在 {m} 个离散时点检查：模拟 {hit:.4f}，BGK 修正公式（障碍上移 0.5826σ√Δt）{bgk:.4f}")
a = 1.0
tau_mean_trunc = np.mean(np.where(M >= a, 1, 0))
print(f"    首达时间 τ_a 的分布：P(τ_1 ≤ 1) = {2 * (1 - Phi(1)):.4f}；P(τ_1 ≤ 100) = {2 * (1 - Phi(1 / 10)):.4f}（终将到达，但 E[τ] = ∞）")

# ---------------------------------------------------------------------------
print("\n[5] Itô 积分 ∫_0^1 W dW：左端点 / 两端平均 / 右端点黎曼和（20000 条路径，n = 2000）")
Wl = np.concatenate([np.zeros((n_path, 1)), Wp[:, :-1]], axis=1)
L = np.sum(Wl * dW, axis=1)
Mid = np.sum(0.5 * (Wl + Wp) * dW, axis=1)
R = np.sum(Wp * dW, axis=1)
WT = Wp[:, -1]
print(f"    左端点（Itô）：均值 {L.mean():+.4f}（理论 0），方差 {L.var():.4f}（Itô 等距 ∫E[W²]dt = 1/2）")
print(f"      与 (W_T² − T)/2 的最大差 {np.max(np.abs(L - (WT ** 2 - 1) / 2)):.4f}")
print(f"    两端平均（Stratonovich）：均值 {Mid.mean():+.4f}（理论 T/2 = 0.5），与 W_T²/2 的最大差 {np.max(np.abs(Mid - WT ** 2 / 2)):.1e}")
print(f"    右端点：均值 {R.mean():+.4f}（理论 T = 1）")
mart = np.sum(np.sign(Wl) * dW, axis=1)          # 适应的策略：W>0 时做多一单位
print(f"    鞅性质：策略 f = sign(W_t)（看到现在才决定）的收益 ∫ f dW 均值 {mart.mean():+.4f}，方差 {mart.var():.4f}（理论 ∫E[f²]dt = 1）")
peek = np.sum(np.sign(dW) * dW, axis=1)          # 偷看未来：先看到 ΔW 再下注
print(f"    偷看未来的「策略」f = sign(ΔW) 的收益均值 {peek.mean():.2f}（= Σ|ΔW|，不是鞅）")
del dW, Wp, Wl

# ---------------------------------------------------------------------------
print("\n[6] Itô 引理：d(S²) = (2μ+σ²)S² dt + 2σS² dW；d log S = (μ − σ²/2)dt + σ dW")
S0, mu, sig, T = 100.0, 0.2, 0.7, 1.0
ES2 = S0 ** 2 * np.exp((2 * mu + sig ** 2) * T)
ES = S0 * np.exp(mu * T)
print(f"    算例 S0 = 100，μ = 0.2，σ = 0.7，T = 1：漂移系数 2μ+σ² = {2 * mu + sig ** 2:.2f}")
print(f"      E[S_1²] = 100²·e^0.89 = {ES2:.1f}，(E S_1)² = {ES ** 2:.1f}，Var(S_1) = {ES2 - ES ** 2:.1f}，sd = {np.sqrt(ES2 - ES ** 2):.2f}")
print(f"      对照 scipy.stats.lognorm：Var = {stats.lognorm(s=sig, scale=S0 * np.exp(mu - sig ** 2 / 2)).var():.1f}")
n_path, n_step = 20000, 1000
dt = T / n_step
dWm = rng.normal(0, np.sqrt(dt), (n_path, n_step))
logS = np.log(S0) + np.cumsum((mu - sig ** 2 / 2) * dt + sig * dWm, axis=1)
S = np.exp(logS)
Sprev = np.concatenate([np.full((n_path, 1), S0), S[:, :-1]], axis=1)
dS = S - Sprev
naive = np.sum(dS / Sprev, axis=1)                         # 朴素链式法则：d log S = dS/S
ito = naive - 0.5 * sig ** 2 * T                           # Itô：加上 ½ f''(S) σ²S² dt = −½σ² dt
true = logS[:, -1] - np.log(S0)
print(f"    log 收益：真实均值 {true.mean():.4f}（理论 μ−σ²/2 = {mu - sig ** 2 / 2:.4f}）；"
      f"朴素 Σ dS/S 均值 {naive.mean():.4f}（≈ μ）；Itô 修正后 {ito.mean():.4f}")
print(f"      逐路径误差 |Itô − 真实| 的平均 {np.mean(np.abs(ito - true)):.4f}，|朴素 − 真实| 的平均 {np.mean(np.abs(naive - true)):.4f}")
print(f"    E[S_1²] 的模拟 {np.mean(S[:, -1] ** 2):.0f}（理论 {ES2:.0f}）")

# ---------------------------------------------------------------------------
print("\n[7] 几何布朗运动：均值 vs 中位数（S0 = 100，μ = 0.2，σ = 0.7，T = 1）")
ST = S[:, -1]
print(f"    均值 S0·e^(μT) = {ES:.2f}，中位数 S0·e^((μ−σ²/2)T) = {S0 * np.exp(mu - sig ** 2 / 2):.2f}，"
      f"众数 S0·e^((μ−3σ²/2)T) = {S0 * np.exp(mu - 1.5 * sig ** 2):.2f}")
print(f"    P(S_1 > S0) = Φ((μ−σ²/2)√T/σ) = {Phi((mu - sig ** 2 / 2) / sig):.4f}")
print(f"    模拟：均值 {ST.mean():.2f}，中位数 {np.median(ST):.2f}，P(S_1 > 100) = {np.mean(ST > S0):.4f}")
for TT in [1, 5, 10, 20]:
    print(f"      T = {TT:2d} 年：均值 {S0 * np.exp(mu * TT):10.1f}，中位数 {S0 * np.exp((mu - sig ** 2 / 2) * TT):7.2f}，"
          f"P(S_T > S0) = {Phi((mu - sig ** 2 / 2) * np.sqrt(TT) / sig):.3f}")
del dWm, logS, S, Sprev, dS

# ---------------------------------------------------------------------------
print("\n[8] 离散采样下 GBM 参数的 MLE：μ 估不准，σ 估得准（真值 μ = 0.2，σ = 0.6）")
mu, sig = 0.2, 0.6
nu = mu - sig ** 2 / 2


def mle(r, d):
    """对数收益 r（间隔 d 年）→ (μ̂, σ̂)。ν̂ = r̄/d，σ̂² = Σ(r−r̄)²/(n d)，μ̂ = ν̂ + σ̂²/2。"""
    s2 = np.mean((r - r.mean()) ** 2) / d
    return r.mean() / d + s2 / 2, np.sqrt(s2)


T = 4
r = rng.normal(nu / 8760, sig / np.sqrt(8760), T * 8760)
m_hat, s_hat = mle(r, 1 / 8760)
print(f"    一条 4 年的小时数据（n = {r.size}）：μ̂ = {m_hat:.3f}（SE ≈ σ/√T = {sig / np.sqrt(T):.3f}），"
      f"σ̂ = {s_hat:.4f}（SE ≈ σ/√(2n) = {sig / np.sqrt(2 * r.size):.4f}）")
print("    2000 次重复（用充分统计量精确抽样）：")
print("      T(年)  频率      n          sd(μ̂)    理论 σ/√T   sd(σ̂)     理论 σ/√(2n)   P(μ̂<0)")
for T in [1, 4, 16]:
    for name, m in [("日", 365), ("小时", 8760), ("5 分钟", 105120)]:
        n = T * m
        d = 1 / m
        rbar = rng.normal(nu * d, sig * np.sqrt(d / n), 2000)
        ss = sig ** 2 * d * rng.chisquare(n - 1, 2000)
        s2 = ss / (n * d)
        mh = rbar / d + s2 / 2
        print(f"      {T:<6d}{name:<8s}{n:<10d} {mh.std():8.4f}   {sig / np.sqrt(T):8.4f}    {np.sqrt(s2).std():.6f}   {sig / np.sqrt(2 * n):.6f}     {np.mean(mh < 0):.3f}")
print(f"    要让 SE(μ̂) = 5%，需要 (σ/0.05)² = {(sig / 0.05) ** 2:.0f} 年数据——与采样频率无关")

# ---------------------------------------------------------------------------
print("\n[9] Ornstein–Uhlenbeck：dX = κ(θ − X)dt + σ dW（单位：天）")
hl = 7.0
kap = np.log(2) / hl
phi = np.exp(-kap)
print(f"    算例：半衰期 7 天 → κ = ln2/7 = {kap:.5f}/天；日频 φ = e^(−κ) = {phi:.6f}；小时频 φ = e^(−κ/24) = {np.exp(-kap / 24):.6f}")
print(f"      反过来：AR(1) 回归得 φ̂ = 0.95 → κ̂ = −ln0.95 = {-np.log(0.95):.5f}/天 → 半衰期 {np.log(2) / -np.log(0.95):.2f} 天")
theta, sd_stat = 10.0, 8.0                      # 资金费率（年化 %）：长期均值 10%，平稳标准差 8 个百分点
sigma = sd_stat * np.sqrt(2 * kap)
print(f"      平稳 sd 8 → σ = sd·√(2κ) = {sigma:.4f}；日频新息 sd = sd·√(1−φ²) = {sd_stat * np.sqrt(1 - phi ** 2):.4f}")
# 精确离散化 vs 理论
x = np.empty(200000)
x[0] = theta
eps = rng.normal(0, sd_stat * np.sqrt(1 - phi ** 2), x.size)
for t in range(1, x.size):
    x[t] = theta + phi * (x[t - 1] - theta) + eps[t]
acf = [np.corrcoef(x[:-s], x[s:])[0, 1] for s in [1, 7, 14]]
print(f"    长路径（20 万天）：均值 {x.mean():.3f}（θ = 10），sd {x.std():.3f}（8），ACF(1, 7, 14) = "
      f"{acf[0]:.3f}, {acf[1]:.3f}, {acf[2]:.3f}（理论 e^(−κs) = {phi:.3f}, 0.500, 0.250）")


def ar1_fit(x):
    X = np.column_stack([np.ones(x.size - 1), x[:-1]])
    c, ph = np.linalg.lstsq(X, x[1:], rcond=None)[0]
    return c, ph


print("    κ 的小样本偏差（真半衰期 7 天，日频，每个 T 2000 次重复）：")
print("      T(天)   E[φ̂]     近似 φ−(1+3φ)/T   E[κ̂]/κ   中位数 κ̂/κ   近似 1+(1+3φ)/(φκT)   半衰期估计中位数   P(φ̂≥1)")
for Tn in [60, 90, 180, 365, 1000]:
    ph_hat = np.empty(2000)
    for r_ in range(2000):
        e = rng.normal(0, sd_stat * np.sqrt(1 - phi ** 2), Tn)
        xx = np.empty(Tn)
        xx[0] = theta + sd_stat * rng.normal()
        for t in range(1, Tn):
            xx[t] = theta + phi * (xx[t - 1] - theta) + e[t]
        ph_hat[r_] = ar1_fit(xx)[1]
    ok = ph_hat < 1
    kh = -np.log(np.clip(ph_hat, 1e-6, 1 - 1e-9))
    print(f"      {Tn:<7d} {ph_hat.mean():.4f}   {phi - (1 + 3 * phi) / Tn:.4f}            {kh[ok].mean() / kap:6.3f}   {np.median(kh) / kap:6.3f}"
          f"        {1 + (1 + 3 * phi) / (phi * kap * Tn):6.3f}               {np.median(np.log(2) / kh):6.2f}           {np.mean(~ok):.3f}")

# ---------------------------------------------------------------------------
print("\n[10] Merton 跳扩散：日收益的峰度（σ = 0.5，λ = 12 次/年，μ_J = −0.03，σ_J = 0.06）")
sig, lam, muJ, sJ = 0.5, 12.0, -0.03, 0.06
EJ2 = muJ ** 2 + sJ ** 2
EJ4 = muJ ** 4 + 6 * muJ ** 2 * sJ ** 2 + 3 * sJ ** 4
for name, d in [("1 小时", 1 / 8760), ("1 天", 1 / 365), ("7 天", 7 / 365), ("30 天", 30 / 365)]:
    k2 = sig ** 2 * d + lam * d * EJ2
    k4 = lam * d * EJ4
    print(f"    {name:6s}：方差 {k2:.3e}（其中跳占 {lam * d * EJ2 / k2:.1%}），超额峰度 κ4/κ2² = {k4 / k2 ** 2:.3f}")
d = 1 / 365
N = rng.poisson(lam * d, 400000)
J = muJ * N + sJ * np.sqrt(N) * rng.normal(size=N.size)
r = sig * np.sqrt(d) * rng.normal(size=N.size) + J
print(f"    模拟 40 万个日收益：方差 {r.var():.3e}，超额峰度 {stats.kurtosis(r):.3f}（scipy.stats.kurtosis，Fisher 定义）")
z = (r - r.mean()) / r.std()
for q in [3, 4, 5]:
    print(f"      P(|z| > {q})：跳扩散 {np.mean(np.abs(z) > q):.2e}，正态 {2 * (1 - Phi(q)):.2e}，比值 {np.mean(np.abs(z) > q) / (2 * (1 - Phi(q))):.1f}")
k = np.exp(muJ + sJ ** 2 / 2) - 1
print(f"    漂移补偿：k̄ = E[e^J − 1] = {k:.5f}；要使 E[S_t] = S0 e^(μt)，对数漂移取 μ − σ²/2 − λk̄")

# ---------------------------------------------------------------------------
print("\n[11] Euler–Maruyama 与 Milstein（GBM，S0 = 100，μ = 0.2，σ = 0.7，T = 1，5000 条路径）")
S0, mu, sig = 100.0, 0.2, 0.7
nf = 1024
dWf = rng.normal(0, np.sqrt(1 / nf), (5000, nf))
S_exact = S0 * np.exp((mu - sig ** 2 / 2) + sig * dWf.sum(axis=1))
print("      n      Δt         强误差 Euler   强误差 Milstein   弱误差 Euler |E S²−E Ŝ²|（闭式）")
errs = []
for n in [4, 16, 64, 256, 1024]:
    dW = dWf.reshape(5000, n, -1).sum(axis=2)
    h = 1 / n
    Se = np.full(5000, S0)
    Sm = np.full(5000, S0)
    for i in range(n):
        Se = Se + mu * Se * h + sig * Se * dW[:, i]
        Sm = Sm + mu * Sm * h + sig * Sm * dW[:, i] + 0.5 * sig ** 2 * Sm * (dW[:, i] ** 2 - h)
    se_e = np.mean(np.abs(Se - S_exact))
    se_m = np.mean(np.abs(Sm - S_exact))
    weak = abs(S0 ** 2 * np.exp(2 * mu + sig ** 2) - S0 ** 2 * ((1 + mu * h) ** 2 + sig ** 2 * h) ** n)
    errs.append((h, se_e, se_m, weak))
    print(f"      {n:<6d} {h:<10.6f} {se_e:10.4f}   {se_m:12.4f}      {weak:12.2f}")
E = np.array(errs)
for j, name in [(1, "Euler 强"), (2, "Milstein 强"), (3, "Euler 弱")]:
    print(f"    {name}误差对 Δt 的双对数斜率：{np.polyfit(np.log(E[:, 0]), np.log(E[:, j]), 1)[0]:.3f}")
