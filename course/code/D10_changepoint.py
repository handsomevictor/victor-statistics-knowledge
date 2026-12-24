"""D10 变点检测与序贯蒙特卡洛 —— 朴素滚动检验的误报、似然比扫描统计量与其零分布、二分分割与 PELT、
CUSUM（手算算例、Markov 链 ARL、Siegmund 近似、模拟）、EWMA 与 Shiryaev–Roberts、贝叶斯在线变点检测（BOCPD）、
波动率变点 vs GARCH、粒子滤波（3 粒子算例、与卡尔曼对照、似然无偏性、随机波动率模型、φ 的网格似然）、多数据流监控。
场景：监控交易策略收益是否失效、BTC 波动率体制是否切换、交易所行情流是否出故障。
运行：python D10_changepoint.py   （Python 3.13+，numpy、scipy）
数据均为模拟，非真实数据。
"""
import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(1010)
np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------- 工具函数
def scan_stat(x, sigma=1.0):
    """单个均值变点（方差已知）：Z_k² = k(n−k)/n · (x̄_{1:k} − x̄_{k+1:n})² / σ²，k = 1..n−1。"""
    x = np.asarray(x, float); n = len(x); k = np.arange(1, n)
    c = np.cumsum(x)[:-1]
    m1, m2 = c / k, (x.sum() - c) / (n - k)
    return k, k * (n - k) / n * (m1 - m2) ** 2 / sigma ** 2


def cusum(x, delta, h):
    """CUSUM：S_t = max(0, S_{t−1} + δ(x_t − δ/2))；报警后归零重新开始。"""
    S, out, alarms = 0.0, [], []
    for t, xt in enumerate(x, 1):
        S = max(0.0, S + delta * (xt - delta / 2))
        out.append(S)
        if S >= h:
            alarms.append(t); S = 0.0
    return np.array(out), alarms


def cusum_arl_mc(h, delta, mu, m=200):
    """Brook–Evans Markov 链近似：把 [0, h) 切成 m 个格子，ARL = (I − Q)^{-1} 1 在状态 0 处的值。
    增量 ℓ = δx − δ²/2，x ~ N(μ, 1) ⇒ ℓ ~ N(δμ − δ²/2, δ²)。"""
    w = 2 * h / (2 * m - 1); c = np.arange(m) * w
    mean, sd = delta * mu - delta ** 2 / 2, delta
    up = (c[None, :] + w / 2 - c[:, None] - mean) / sd       # 从 i 到 j 的上界（标准化）
    lo = (c[None, :] - w / 2 - c[:, None] - mean) / sd
    Q = stats.norm.cdf(up) - stats.norm.cdf(lo)
    Q[:, 0] = stats.norm.cdf((w / 2 - c - mean) / sd)          # 落到 0 以下也归入状态 0
    return np.linalg.solve(np.eye(m) - Q, np.ones(m))[0]


def siegmund(h, delta, mu):
    """Siegmund 近似：把 CUSUM 写成标准形式 S/δ，阈值 h/δ，参考值 k = δ/2，漂移 Δ = μ − δ/2，b = h/δ + 1.166。"""
    b, D = h / delta + 1.166, mu - delta / 2
    return b * b if abs(D) < 1e-12 else (np.exp(-2 * D * b) + 2 * D * b - 1) / (2 * D * D)


def run_length_sim(stat_step, reps, rng, max_t=200000):
    """并行模拟 reps 条链直到全部报警，返回各自的报警时刻。stat_step(S, rng) → (新 S, 是否报警)。"""
    S = np.zeros(reps); T = np.zeros(reps, int); alive = np.ones(reps, bool); t = 0
    while alive.any() and t < max_t:
        t += 1
        S_new, hit = stat_step(S, rng)
        S = np.where(alive, S_new, S)
        newly = alive & hit
        T[newly] = t; alive &= ~hit
    return T


def ewma_arl_mc(L, lam, mu, m=151, z0=0.0):
    """单侧（上侧）EWMA：Z_t = (1−λ)Z_{t−1} + λx_t，Z_t > L·σ_Z 报警，σ_Z = √(λ/(2−λ))。Markov 链近似，下界截断在 −6σ_Z。"""
    sz = np.sqrt(lam / (2 - lam)); ucl, lcl = L * sz, -6 * sz
    edges = np.linspace(lcl, ucl, m + 1); c = (edges[:-1] + edges[1:]) / 2
    mean = (1 - lam) * c[:, None] + lam * mu
    cdf = stats.norm.cdf((edges[None, :] - mean) / lam)
    Q = np.diff(cdf, axis=1); Q[:, 0] += cdf[:, 0]               # 低于下界的质量并入最低格
    i0 = np.argmin(np.abs(c - z0 * sz))                        # 起点 Z_0 = z0·σ_Z（默认 0）
    return np.linalg.solve(np.eye(m) - Q, np.ones(m))[i0]


def calibrate(f, target, lo, hi):
    """二分法：找 θ 使 f(θ) = target（f 单调增）。"""
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2


def bocpd(x, hazard, pred_logpdf, init_stats, update_stats, rmax=None):
    """贝叶斯在线变点检测。r_t = x_t 所在段内、x_t 之前的观测个数（r_t = 0 表示 x_t 开启新段）。
    递推：P(r_t, x_{1:t}) = p(x_t | r_t 对应的段内历史) · Σ P(r_t | r_{t−1}) P(r_{t−1}, x_{1:t−1})。
    返回 R[t, r] = P(r_t = r | x_{1:t})。"""
    n = len(x); R = np.zeros((n, n))
    logp = np.array([0.0]); st = init_stats(1)                   # t = 1：r_1 = 0 的概率为 1
    for t in range(n):
        if t > 0:                                                  # 预测（转移）步
            grow = logp + np.log(1 - hazard)
            cp = np.logaddexp.reduce(logp) + np.log(hazard)
            logp = np.r_[cp, grow]
            st = [np.r_[a0, a] for a0, a in zip(init_stats(1), st)]
        logp = logp + pred_logpdf(x[t], st)                        # 乘以预测似然
        logp -= np.logaddexp.reduce(logp)
        R[t, :len(logp)] = np.exp(logp)
        st = update_stats(st, x[t])
    return R


# 已知方差的正态均值模型：先验 μ ~ N(m0, τ0²)，充分统计量 (段内样本数 n, 段内和 s)
def normal_mean_model(m0, tau0, sigma):
    def init(k): return [np.zeros(k), np.zeros(k)]
    def pred(xt, st):
        n, s = st; prec = 1 / tau0 ** 2 + n / sigma ** 2
        mean = (m0 / tau0 ** 2 + s / sigma ** 2) / prec
        return stats.norm.logpdf(xt, mean, np.sqrt(1 / prec + sigma ** 2))
    def upd(st, xt): return [st[0] + 1, st[1] + xt]
    return init, pred, upd


# 均值为 0、方差未知的正态：精度 ~ Gamma(α0, β0)（β 为率参数），预测分布 t_{2α}(0, √(β/α))
def normal_var_model(a0, b0):
    def init(k): return [np.full(k, a0), np.full(k, b0)]
    def pred(xt, st):
        a, b = st
        return stats.t.logpdf(xt, 2 * a, 0, np.sqrt(b / a))
    def upd(st, xt): return [st[0] + 0.5, st[1] + xt * xt / 2]
    return init, pred, upd


def bocpd_detect(R, tau, tol=10):
    """检测时刻（0 起的下标）：t ≥ τ 中第一个使 P(r_t < t − τ + tol | x_{1:t}) > 0.5 的 t，
    即「后验认为当前段开始于 τ − tol 之后」（允许变点位置估计有 tol 天的误差）。"""
    for t in range(tau, R.shape[0]):
        if R[t, :t - tau + tol].sum() > 0.5: return t
    return R.shape[0] - 1


def garch_filter(r, omega, alpha, beta, s0):
    s2 = np.empty(len(r)); s2[0] = s0
    for t in range(1, len(r)):
        s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
    return s2


def garch_fit(r):
    def nll(th):
        th = np.clip(th, -30, 30)
        om, a, b = np.exp(th[0]), 1 / (1 + np.exp(-th[1])), 1 / (1 + np.exp(-th[2]))
        b = b * (1 - a)                                            # 保证 α + β < 1
        s2 = garch_filter(r, om, a, b, r.var())
        return 0.5 * np.sum(np.log(2 * np.pi * s2) + r * r / s2)
    th = optimize.minimize(nll, [np.log(r.var() * 0.05), -2.0, 2.0], method="Nelder-Mead",
                           options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-8}).x
    th = np.clip(th, -30, 30)
    a = 1 / (1 + np.exp(-th[1])); b = (1 - a) / (1 + np.exp(-th[2]))
    return np.exp(th[0]), a, b


def systematic_resample(w, u):
    """系统重采样：位置 (u + k)/N，k = 0..N−1，u ∈ [0, 1)。返回被选中的粒子编号。"""
    N = len(w); pos = (u + np.arange(N)) / N
    return np.minimum(np.searchsorted(np.cumsum(w), pos), N - 1)


def pf_bootstrap(y, N, x0_sampler, propagate, loglik_obs, rng, resample=True, ess_frac=1.0, method="sys"):
    """bootstrap 粒子滤波。返回滤波均值、ESS 序列、对数似然估计、（可选）粒子。"""
    x = x0_sampler(N, rng); logw = np.zeros(N); T = len(y)
    mean, ess, ll = np.empty(T), np.empty(T), 0.0
    for t in range(T):
        x = propagate(x, rng)                                      # 预测：从状态方程抽样
        lw_inc = loglik_obs(y[t], x)                               # 权重 × 观测似然
        lw = logw + lw_inc
        c = np.max(lw); w_un = np.exp(lw - c)
        ll += c + np.log(w_un.sum()) - (np.log(np.exp(logw - logw.max()).sum()) + logw.max())   # log Σ W_{t−1} g_t
        w = w_un / w_un.sum()
        mean[t] = np.sum(w * x); ess[t] = 1 / np.sum(w * w)
        if resample and ess[t] < ess_frac * N + 1e-9:
            ii = systematic_resample(w, rng.random()) if method == "sys" else rng.choice(N, N, p=w)   # 系统 / 多项式重采样
            x = x[ii]; logw = np.zeros(N)
        else:
            logw = np.log(w + 1e-300)
    return mean, ess, ll


def kalman_ar1(y, phi, q, r, m0, P0):
    m, P, ll = m0, P0, 0.0; out = np.empty(len(y))
    for t, yt in enumerate(y):
        m, P = phi * m, phi * phi * P + q
        S = P + r; v = yt - m
        ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
        K = P / S; m, P = m + K * v, (1 - K) * P
        out[t] = m
    return out, ll


# ---------------------------------------------------------------- [1]
print("[1] 朴素做法：每天对最近 30 天的平均收益做单侧 z 检验（5%），策略其实从未失效")
mu0, sig = 0.10, 1.0                      # 日收益均值 0.10%，日波动 1%（年化夏普约 1.9）
reps, days, win = 4000, 365, 30
X = rng.normal(mu0, sig, (reps, days + win))
cs = np.cumsum(X, 1); roll = (cs[:, win:] - cs[:, :-win]) / win          # 第 t 天的 30 日均值
z = (roll - mu0) / (sig / np.sqrt(win))
fa = (z < -1.645).any(1)
first = np.where(fa, np.argmax(z < -1.645, 1) + 1, np.nan)
print(f"    一年内至少一次「失效」误报的概率 = {fa.mean():.3f}（单次检验只有 5%）；首次误报的中位时间 {np.nanmedian(first):.0f} 天")
print(f"    每天单独检验时，一年内的期望误报次数 = {(z < -1.645).sum(1).mean():.1f}")

# ---------------------------------------------------------------- [2]
print("\n[2] 似然比扫描统计量：n = 250 天，第 150 天后均值下降 0.5σ")
n, tau, dlt = 250, 150, 0.5
x = rng.normal(0, 1, n); x[tau:] -= dlt
k, Z2 = scan_stat(x)
kh = k[np.argmax(Z2)]
print(f"    max_k Z_k² = {Z2.max():.3f}，位置 k̂ = {kh}（真值 150）")
# 验证：Z_k² = 2·[ℓ₁(k) − ℓ₀]，ℓ₀ 是不分段、ℓ₁ 是在 k 处分两段的对数似然（方差已知）
ll0 = -0.5 * np.sum((x - x.mean()) ** 2)
ll1 = -0.5 * (np.sum((x[:kh] - x[:kh].mean()) ** 2) + np.sum((x[kh:] - x[kh:].mean()) ** 2))
print(f"    2(ℓ₁ − ℓ₀) = {2 * (ll1 - ll0):.3f}，与 Z_k̂² 相同")
null = {}
for nn in [50, 250, 1000]:
    m_ = np.array([scan_stat(rng.normal(0, 1, nn))[1].max() for _ in range(4000)])
    null[nn] = m_
    print(f"    零假设下 max Z² 的 95% 分位数（n = {nn:4d}，4000 次模拟）= {np.quantile(m_, 0.95):.2f}；"
          f"用 χ²₁ 临界值 3.84 的误报率 = {(m_ > 3.841).mean():.3f}")
crit250 = np.quantile(null[250], 0.95)
pv = (null[250] >= Z2.max()).mean()
print(f"    本例：模拟 p 值 = {pv:.4f}（若错用 χ²₁：p = {stats.chi2.sf(Z2.max(), 1):.2e}）")

# ---------------------------------------------------------------- [3]
print("\n[3] 多个变点：二分分割 vs 最优分割（PELT），罚项 β = 2 log n")
segs = [(0, 150, 0.0), (150, 300, 1.0), (300, 450, -0.5), (450, 600, 0.5)]
y = np.concatenate([rng.normal(m_, 1, b - a) for a, b, m_ in segs]); n = len(y)
beta = 2 * np.log(n)

def binseg(y, a, b, thr, out):
    if b - a < 4: return
    k_, z_ = scan_stat(y[a:b])
    j = np.argmax(z_)
    if z_[j] > thr:
        out.append(a + k_[j]); binseg(y, a, a + k_[j], thr, out); binseg(y, a + k_[j], b, thr, out)
bs = []; binseg(y, 0, n, beta, bs); bs = sorted(int(v) for v in bs)
cs1 = np.r_[0, np.cumsum(y)]; cs2 = np.r_[0, np.cumsum(y * y)]
def cost(s, t): return cs2[t] - cs2[s] - (cs1[t] - cs1[s]) ** 2 / (t - s)   # 段 (s, t] 的残差平方和 = −2ℓ + 常数
def pelt(prune=True):
    F = np.full(n + 1, np.inf); F[0] = -beta; last = np.zeros(n + 1, int); cand = [0]; evals = 0
    for t in range(1, n + 1):
        vals = [F[s] + cost(s, t) + beta for s in cand]; evals += len(cand)
        j = int(np.argmin(vals)); F[t] = vals[j]; last[t] = cand[j]
        if prune: cand = [s for s, v in zip(cand, vals) if v - beta <= F[t]]   # F(s)+C(s,t) > F(t) 的 s 永远不会最优
        cand.append(t)
    cps, t = [], n
    while t > 0: t = last[t]; cps.append(t)
    return sorted(int(v) for v in cps)[1:], F[n], evals
cp_op, F_op, ev_op = pelt(False); cp_pe, F_pe, ev_pe = pelt(True)
print(f"    真实变点 [150, 300, 450]；二分分割 {bs}；最优分割 {cp_op}；PELT {cp_pe}")
print(f"    目标函数值：最优分割 {F_op:.3f}，PELT {F_pe:.3f}（相同）；代价计算次数 {ev_op} vs {ev_pe}（剪枝省去 {1 - ev_pe / ev_op:.1%}）")

# ---------------------------------------------------------------- [4]
print("\n[4] 手算 CUSUM：标准化观测，设计变化 δ = 1，log LR_t = x_t − 0.5，阈值 h = 2")
xe = np.array([0.2, -0.4, 1.3, 0.9, 1.6, 0.7])
S = 0.0
for t, xt in enumerate(xe, 1):
    S_new = max(0.0, S + (xt - 0.5))
    print(f"    t={t}: x={xt:+.1f}, log LR = {xt - 0.5:+.1f}, S = max(0, {S:.1f} {xt - 0.5:+.1f}) = {S_new:.1f}" + ("  ← 报警 (S ≥ 2)" if S_new >= 2 and S < 2 else ""))
    S = S_new

# ---------------------------------------------------------------- [5]
print("\n[5] 平均运行长度：δ = 1 的 CUSUM。ARL₀ = 无变化时的平均误报间隔；ARL₁ = 一开始就变化时的平均检测时间")
print("     h    ARL₀(Markov链)  ARL₀(Siegmund)  ARL₀(模拟)   e^h     ARL₁(Markov链)  ARL₁(Siegmund)  ARL₁(模拟)  h/KL")
for h in [2.0, 3.0, 4.0, 5.0, 6.0]:
    a0, a1 = cusum_arl_mc(h, 1.0, 0.0), cusum_arl_mc(h, 1.0, 1.0)
    def step0(S, r, h=h): S = np.maximum(0, S + r.normal(0, 1, S.shape) - 0.5); return S, S >= h
    def step1(S, r, h=h): S = np.maximum(0, S + r.normal(1, 1, S.shape) - 0.5); return S, S >= h
    T0 = run_length_sim(step0, 2000, rng); T1 = run_length_sim(step1, 4000, rng)
    print(f"    {h:.0f}   {a0:9.1f}      {siegmund(h, 1, 0):9.1f}     {T0.mean():8.1f}   {np.exp(h):7.1f}   {a1:9.2f}       {siegmund(h, 1, 1):9.2f}      {T1.mean():7.2f}   {h / 0.5:5.1f}")
h5 = 5.0
print(f"    h = 5：ARL₀ ≈ {cusum_arl_mc(h5, 1, 0):.0f} 天（约 {cusum_arl_mc(h5, 1, 0) / 365:.1f} 年一次误报），ARL₁ ≈ {cusum_arl_mc(h5, 1, 1):.1f} 天")
print("    成本权衡（示意）：每次误报成本 1，未发现失效每天成本 0.5，真实变化平均 500 天一次；每 1000 天的期望成本 ≈ 1000/ARL₀ + 2·0.5·ARL₁")
hg = np.arange(1.0, 8.01, 0.25)
cost = [1000 / cusum_arl_mc(h, 1, 0) + 2 * 0.5 * cusum_arl_mc(h, 1, 1) for h in hg]
for h in [2.0, 3.0, 4.0, 5.0, 6.0]:
    print(f"      h = {h:.0f}：误报项 {1000 / cusum_arl_mc(h, 1, 0):6.2f}，延迟项 {cusum_arl_mc(h, 1, 1):5.2f}，合计 {1000 / cusum_arl_mc(h, 1, 0) + cusum_arl_mc(h, 1, 1):6.2f}")
print(f"      网格（步长 0.25）上的最优 h = {hg[int(np.argmin(cost))]:.2f}，成本 {min(cost):.2f}")
h02 = calibrate(lambda h: cusum_arl_mc(h, 0.2, 0.0), 500, 0.05, 5)
print(f"    策略失效：日均收益从 +0.10% 降到 −0.10%（σ = 1%，δ = 0.2σ），按 δ = 0.2 设计、ARL₀ = 500：h = {h02:.3f}，ARL₁ = {cusum_arl_mc(h02, 0.2, 0.2):.0f} 天")
# 自相关的影响：AR(1) 噪声（边际方差 1）
for rho in [0.3]:
    def step_ar(S, r, rho=rho):
        e = step_ar.e = rho * step_ar.e + np.sqrt(1 - rho ** 2) * r.normal(0, 1, S.shape)
        S = np.maximum(0, S + e - 0.5); return S, S >= 5.0
    step_ar.e = rng.normal(0, 1, 2000)
    Tar = run_length_sim(step_ar, 2000, rng)
    print(f"    若噪声其实是 AR(1)，ρ = {rho}（边际方差仍为 1），h = 5 的 ARL₀（模拟）= {Tar.mean():.0f}，名义值 931")

# ---------------------------------------------------------------- [6]
print("\n[6] EWMA vs CUSUM vs Shiryaev–Roberts：都校准到 ARL₀ = 500，比较不同真实变化 δ 下的 ARL₁")
hc = calibrate(lambda h: cusum_arl_mc(h, 1.0, 0.0), 500, 1, 8)
cfg = {"CUSUM(δ*=1)": lambda mu: cusum_arl_mc(hc, 1.0, mu)}
for lam in [0.05, 0.2, 0.5]:
    Lc = calibrate(lambda L: ewma_arl_mc(L, lam, 0.0), 500, 1, 5)
    cfg[f"EWMA(λ={lam})"] = (lambda mu, L=Lc, l=lam: ewma_arl_mc(L, l, mu))
    print(f"    EWMA λ = {lam}：L = {Lc:.3f}")
print(f"    CUSUM δ* = 1：h = {hc:.3f}")
shifts = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
for lam in [0.05, 0.2]:
    Lc = calibrate(lambda L: ewma_arl_mc(L, lam, 0.0), 500, 1, 5)
    print(f"    EWMA λ = {lam} 若变化发生时 Z 恰在 −2σ_Z（不利起点）：δ = 1 的 ARL₁ = {ewma_arl_mc(Lc, lam, 1.0, z0=-2.0):.1f}（从 0 出发 {ewma_arl_mc(Lc, lam, 1.0):.1f}）；CUSUM 的最坏起点就是 S = 0：{cusum_arl_mc(hc, 1.0, 1.0):.1f}")
print("    真实 δ:      " + "".join(f"{s_:>8.2f}" for s_ in shifts))
for nm, f in cfg.items():
    print(f"    {nm:<13}" + "".join(f"{f(s_):8.1f}" for s_ in shifts))
# Shiryaev–Roberts：R_t = (1 + R_{t−1})·LR_t；R_t − t 在无变化时是鞅 ⇒ ARL₀ ≥ A
def sr_step(A, mu):
    def f(R, r): R = (1 + R) * np.exp(r.normal(mu, 1, R.shape) - 0.5); return R, R >= A
    return f
for A in [300.0, 400.0]:
    T0 = run_length_sim(sr_step(A, 0.0), 3000, rng); T1 = run_length_sim(sr_step(A, 1.0), 3000, rng)
    print(f"    Shiryaev–Roberts A = {A:.0f}：ARL₀(模拟) = {T0.mean():.0f}（≥ A），ARL₁ = {T1.mean():.2f}")

# ---------------------------------------------------------------- [7]
print("\n[7] BOCPD 手算算例：σ = 1 已知，先验 μ ~ N(0, 1)，常数危险 H = 0.2，数据 0.2, 0.4, 3.0")
init, pred, upd = normal_mean_model(0.0, 1.0, 1.0)
xe = np.array([0.2, 0.4, 3.0])
Re = bocpd(xe, 0.2, pred, init, upd)
for t in range(3):
    print(f"    t={t + 1}: P(r_t = 0, 1, 2 | x_1:t) = {Re[t, :3]}")
# 逐步打印第 2、3 步的中间量
p0 = stats.norm.pdf(0.4, 0, np.sqrt(2)); p1 = stats.norm.pdf(0.4, 0.1, np.sqrt(1.5))
print(f"    t=2：预测密度 r=0：N(0.4; 0, 2) = {p0:.4f}；r=1：N(0.4; 0.1, 1.5) = {p1:.4f}；"
      f"未归一化 0.2×{p0:.4f} = {0.2 * p0:.4f}，0.8×{p1:.4f} = {0.8 * p1:.4f}")
q0 = stats.norm.pdf(3.0, 0, np.sqrt(2)); q1 = stats.norm.pdf(3.0, 0.2, np.sqrt(1.5)); q2 = stats.norm.pdf(3.0, 0.2, np.sqrt(4 / 3))
print(f"    t=3：预测密度 r=0：N(3; 0, 2) = {q0:.5f}，r=1（只用 x₂）：N(3; 0.2, 1.5) = {q1:.5f}，r=2（用 x₁,x₂）：N(3; 0.2, 4/3) = {q2:.5f}")
pri = np.array([0.2, 0.8 * Re[1, 0], 0.8 * Re[1, 1]]); un = pri * np.array([q0, q1, q2])
print(f"         先验（转移后）{pri}；乘以预测密度 {un}；归一化 {un / un.sum()}")

print("\n    完整序列：行情延迟（标准化）在第 100、200 天变化，均值 0 → 1.5 → 0.5，H = 1/100")
n = 300; xl = np.r_[rng.normal(0, 1, 100), rng.normal(1.5, 1, 100), rng.normal(0.5, 1, 100)]
init, pred, upd = normal_mean_model(0.0, 2.0, 1.0)
R = bocpd(xl, 1 / 100, pred, init, upd)
rmap = R.argmax(1)
drops = [t + 1 for t in range(1, n) if rmap[t] < rmap[t - 1] - 5]
print(f"    MAP 运行长度出现大幅回落的时刻（t，1 起）：{drops}")
for tc in [100, 200]:
    det = bocpd_detect(R, tc)
    print(f"    变点 {tc}：P(r_t < t − {tc} + 10) 首次超过 0.5 的时刻 t = {det + 1}，延迟 {det + 1 - tc} 天")

# ---------------------------------------------------------------- [8]
dl = []
for _ in range(100):
    xm = np.r_[rng.normal(0, 1, 100), rng.normal(1.5, 1, 100)]
    Rm = bocpd(xm, 1 / 100, pred, init, upd)
    dl.append(bocpd_detect(Rm, 100) + 1 - 100)
print(f"    100 次重复（均值 0 → 1.5）：延迟中位数 {np.median(dl):.0f} 天，四分位数 [{np.quantile(dl, 0.25):.0f}, {np.quantile(dl, 0.75):.0f}]")
print("\n[8] 波动率变点：BTC 日收益（%），第 400 天日波动从 2.5% 跳到 6%；BOCPD（精度 ~ Gamma）vs GARCH(1,1)")
r = np.r_[rng.normal(0, 2.5, 400), rng.normal(0, 6.0, 200)]
init, pred, upd = normal_var_model(2.0, 9.0)   # α₀ = 2，β₀ = 9：先验 E[σ²] = β₀/(α₀−1) = 9
R = bocpd(r, 1 / 250, pred, init, upd)
det = bocpd_detect(R, 400)
om, a, b = garch_fit(r)
s2 = garch_filter(r, om, a, b, r[:50].var())
mid = (2.5 + 6.0) / 2
gdet = next(t for t in range(400, 600) if np.sqrt(s2[t]) > mid)
print(f"    BOCPD：P(r_t < t − 400 + 10) 首次 > 0.5 在 t = {det + 1}，延迟 {det + 1 - 400} 天")
print(f"    GARCH(1,1) 全样本 MLE：ω = {om:.3f}，α = {a:.3f}，β = {b:.3f}，α+β = {a + b:.4f}（数据其实是两段独立同分布：真 α = 0）")
print(f"    GARCH 条件波动首次超过中点 {mid:.2f}% 在 t = {gdet + 1}，延迟 {gdet + 1 - 400} 天；变点前 GARCH 波动的范围 [{np.sqrt(s2[50:400]).min():.2f}, {np.sqrt(s2[50:400]).max():.2f}]%")
# BOCPD 的波动估计：按运行长度后验混合 E[σ² | r] = β_r/(α_r − 1)
ev = np.zeros(len(r))
for t in range(len(r)):
    rr_ = np.arange(t + 1); cs_ = np.r_[0, np.cumsum(r[:t + 1] ** 2)]
    a_r = 2.0 + (rr_ + 1) / 2; b_r = 9.0 + (cs_[t + 1] - cs_[t - rr_]) / 2      # 含 x_t 在内的段内统计量
    ev[t] = np.sum(R[t, :t + 1] * b_r / (a_r - 1))
truev = np.r_[np.full(400, 2.5), np.full(200, 6.0)]
for nm_, est in [("BOCPD", np.sqrt(ev)), ("GARCH", np.sqrt(s2))]:
    print(f"    {nm_} 波动估计的 RMSE：变点前（t = 51–400）{np.sqrt(np.mean((est[50:400] - 2.5) ** 2)):.3f}，变点后 30 天起（t = 431–600）{np.sqrt(np.mean((est[430:] - 6.0) ** 2)):.3f}")
oa = [garch_fit(seg) for seg in (r[:400], r[400:])]
print(f"    分段拟合：前段 α̂ = {oa[0][1]:.3f}，后段 α̂ = {oa[1][1]:.3f}（≈ 0：段内条件方差几乎是常数，「持续性」消失）")
print(f"    全样本 GARCH 的冲击半衰期 log 0.5 / log(α+β) = " + (f"{np.log(0.5) / np.log(a + b):.0f} 天" if a + b < 0.99999 else "∞（α+β 落在 1 的边界上，IGARCH）")
      + "：一次结构突变被解释成「极其持久的波动聚集」")


# ---------------------------------------------------------------- [9]
print("\n[9] 粒子滤波手算：3 个粒子（对数方差 x，单位 %²），观测日收益 y = 6%")
xp = np.array([1.5, 2.2, 3.0])
lw = stats.norm.logpdf(6.0, 0, np.exp(xp / 2))
w = np.exp(lw - lw.max()); w /= w.sum()
print(f"    σ = e^(x/2) = {np.exp(xp / 2)}；似然 g = {np.exp(lw)}")
print(f"    归一化权重 = {w}；ESS = 1/Σw² = {1 / np.sum(w * w):.3f}")
idx = systematic_resample(w, 0.3)
print(f"    系统重采样 u = 0.3：位置 {(0.3 + np.arange(3)) / 3}，累积权重 {np.cumsum(w)} → 选中粒子 {idx + 1}（1 起）")
print(f"    加权均值 E[x | y] ≈ Σ w x = {np.sum(w * xp):.4f}，对应波动 ≈ {np.exp(np.sum(w * xp) / 2):.3f}%")

# ---------------------------------------------------------------- [10]
print("\n[10] 线性高斯模型上的粒子滤波 vs 卡尔曼：x_t = 0.9x_{t−1} + w（q = 1），y_t = x_t + v（r = 1），T = 200")
phi, q, rr, T = 0.9, 1.0, 1.0, 200
xs = np.zeros(T); xprev = rng.normal(0, np.sqrt(q / (1 - phi ** 2)))
for t in range(T): xprev = phi * xprev + rng.normal(0, 1); xs[t] = xprev
ys = xs + rng.normal(0, 1, T)
km, kll = kalman_ar1(ys, phi, q, rr, 0.0, q / (1 - phi ** 2))
P0 = q / (1 - phi ** 2)
x0s = lambda N, g: g.normal(0, np.sqrt((P0 - q) / phi ** 2), N)      # φ²·Var + q = P0：propagate 后为平稳分布
prop = lambda x, g: phi * x + g.normal(0, np.sqrt(q), len(x))
obs = lambda yt, x: stats.norm.logpdf(yt, x, 1.0)
print(f"    卡尔曼精确对数似然 = {kll:.3f}")
for N in [50, 200, 1000, 5000]:
    errs, lls = [], []
    for _ in range(20):
        pm, _, pll = pf_bootstrap(ys, N, x0s, prop, obs, rng)
        errs.append(np.sqrt(np.mean((pm - km) ** 2))); lls.append(pll)
    print(f"    N = {N:5d}：滤波均值与卡尔曼的 RMSE = {np.mean(errs):.4f}；对数似然估计 均值 {np.mean(lls):.3f}，标准差 {np.std(lls):.3f}")

print("    似然估计的无偏性（T = 20，N = 50，4000 次）：")
T2 = 20; ys2 = ys[:T2]; _, kll2 = kalman_ar1(ys2, phi, q, rr, 0.0, P0)
reps2, N2 = 4000, 50
xx = rng.normal(0, np.sqrt((P0 - q) / phi ** 2), (reps2, N2)); llhat = np.zeros(reps2)
for t in range(T2):
    xx = phi * xx + rng.normal(0, 1, xx.shape)
    lw = stats.norm.logpdf(ys2[t], xx, 1.0); c = lw.max(1, keepdims=True); ww = np.exp(lw - c)
    llhat += c[:, 0] + np.log(ww.mean(1)); ww /= ww.sum(1, keepdims=True)
    pos = (rng.random((reps2, 1)) + np.arange(N2)) / N2
    ii = np.minimum((np.cumsum(ww, 1)[:, None, :] < pos[:, :, None]).sum(-1), N2 - 1)
    xx = np.take_along_axis(xx, ii, 1)
ratio = np.exp(llhat - kll2)
print(f"    E[p̂(y)/p(y)] = {ratio.mean():.4f} ± {1.96 * ratio.std() / np.sqrt(reps2):.4f}（无偏 ⇒ 1）；"
      f"E[log p̂ − log p] = {np.mean(llhat - kll2):.4f}（对数是有偏的，约为 −Var/2 = {-np.var(llhat - kll2) / 2:.4f}）")

# ---------------------------------------------------------------- [11]
print("\n[11] 随机波动率模型：x_t = μ + φ(x_{t−1} − μ) + σ_η η_t，y_t = e^{x_t/2} ε_t；μ = log 9（日波动约 3%），φ = 0.97，σ_η = 0.2")
mu_x, phi_s, se = np.log(9.0), 0.97, 0.2
T = 500; xv = np.empty(T); xprev = mu_x + rng.normal(0, se / np.sqrt(1 - phi_s ** 2))
for t in range(T): xprev = mu_x + phi_s * (xprev - mu_x) + rng.normal(0, se); xv[t] = xprev
yv = np.exp(xv / 2) * rng.normal(0, 1, T)
sd_stat = se / np.sqrt(1 - phi_s ** 2)
def sv_parts(ph):
    sd0 = se / np.sqrt(1 - ph ** 2)
    x0 = lambda N, g: mu_x + g.normal(0, sd0, N)
    pr = lambda x, g: mu_x + ph * (x - mu_x) + g.normal(0, se, len(x))
    ob = lambda yt, x: -0.5 * (np.log(2 * np.pi) + x + yt * yt * np.exp(-x))
    return x0, pr, ob
x0, pr, ob = sv_parts(phi_s)
print(f"    x 的平稳标准差 = {sd_stat:.3f}；真实日波动 e^(x/2) 的 5%–95% 区间 [{np.exp(np.quantile(xv, 0.05) / 2):.2f}, {np.exp(np.quantile(xv, 0.95) / 2):.2f}]%")
pm, ess, ll = pf_bootstrap(yv, 1000, x0, pr, ob, rng)
roll = np.array([np.sqrt(np.mean(yv[max(0, t - 19):t + 1] ** 2)) for t in range(T)])
print(f"    N = 1000：log 波动 RMSE（粒子滤波）= {np.sqrt(np.mean((pm / 2 - xv / 2) ** 2)):.3f}；20 日滚动标准差 = {np.sqrt(np.mean((np.log(roll) - xv / 2)[20:] ** 2)):.3f}")
print(f"    滤波波动与真实波动的相关 = {np.corrcoef(np.exp(pm / 2), np.exp(xv / 2))[0, 1]:.3f}；平均 ESS / N = {ess.mean() / 1000:.3f}")
_, ess_nr, _ = pf_bootstrap(yv, 1000, x0, pr, ob, rng, resample=False)
print(f"    不重采样（序贯重要性采样）：ESS 在 t = 10, 50, 200 时 = {ess_nr[9]:.1f}, {ess_nr[49]:.2f}, {ess_nr[199]:.2f}（N = 1000）")
for meth, nm_ in [("multi", "多项式"), ("sys", "系统")]:
    lls = [pf_bootstrap(yv, 500, x0, pr, ob, rng, method=meth)[2] for _ in range(20)]
    print(f"    {nm_}重采样（每步，N = 500，20 次）：log p̂(y) 的标准差 = {np.std(lls):.3f}")
lls = [pf_bootstrap(yv, 500, x0, pr, ob, rng, ess_frac=0.5)[2] for _ in range(20)]
print(f"    系统重采样、仅在 ESS < N/2 时（N = 500，20 次）：log p̂(y) 的标准差 = {np.std(lls):.3f}")
print("    φ 的网格似然（σ_η、μ 固定为真值，N = 500，每个 φ 5 次）：")
grid = [0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
res = []
for ph in grid:
    x0g, prg, obg = sv_parts(ph)
    lls = [pf_bootstrap(yv, 500, x0g, prg, obg, rng)[2] for _ in range(5)]
    res.append((ph, np.mean(lls), np.std(lls)))
    print(f"      φ = {ph:.3f}：log p̂(y) 均值 {np.mean(lls):9.2f}，标准差 {np.std(lls):.2f}")
print(f"    网格上的最大值点 φ̂ = {max(res, key=lambda z: z[1])[0]}（真值 0.97）")

# ---------------------------------------------------------------- [12]
print("\n[12] 同时监控 K 条数据流（K 个交易所行情 / 策略）：每条一个 δ = 1 的 CUSUM，250 天内至少一次误报的概率")
for K in [1, 10, 50]:
    for hK in sorted({5.0, 5.0 + np.log(K)}):
        hit = np.zeros(2000, bool); S = np.zeros((2000, K))
        for t in range(250):
            S = np.maximum(0, S + rng.normal(0, 1, S.shape) - 0.5); hit |= (S >= hK).any(1)
        print(f"    K = {K:2d}，h = {hK:.2f}：P(误报) = {hit.mean():.3f}；单条 ARL₀ = {cusum_arl_mc(hK, 1, 0):7.0f}，ARL₁ = {cusum_arl_mc(hK, 1, 1):.1f}")
