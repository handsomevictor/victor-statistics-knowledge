"""A13 贝叶斯统计 —— 共轭先验、后验预测、Metropolis–Hastings、Gibbs、层次模型与收缩。
运行：python A13_bayesian.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats, special

rng = np.random.default_rng(13)

# ---------- 1. Beta–二项：策略胜率 ----------
a0, b0 = 10, 10                       # 先验：胜率集中在 0.5 附近（相当于看过 20 笔「虚拟交易」）
k, n = 34, 50                         # 观测：50 笔交易赢 34 笔
post = stats.beta(a0 + k, b0 + n - k)
lo, hi = post.ppf([0.025, 0.975])
w_lo, w_hi = stats.binomtest(k, n).proportion_ci(method="wilson")
print(f"[1] 先验 Beta({a0},{b0})，数据 {k}/{n}：后验 Beta({a0 + k},{b0 + n - k})   后验均值 {post.mean():.4f}（MLE {k / n:.4f}）   "
      f"95% 可信区间 [{lo:.4f}, {hi:.4f}]   Wilson 置信区间 [{w_lo:.4f}, {w_hi:.4f}]   P(p > 0.5 | 数据) = {post.sf(0.5):.4f}")
print(f"    后验均值 = 先验均值与 MLE 的加权平均：权重 n/(a+b+n) = {n / (a0 + b0 + n):.4f}   "
      f"→ {(a0 + b0) / (a0 + b0 + n) * 0.5 + n / (a0 + b0 + n) * k / n:.4f}")

# ---------- 2. 后验预测：下一笔交易、未来 10 笔交易 ----------
p_next = (a0 + k) / (a0 + b0 + n)
m = 10
bb = stats.betabinom(m, a0 + k, b0 + n - k)
binom_plug = stats.binom(m, k / n)
sim = rng.binomial(m, post.rvs(200_000, random_state=rng))
print(f"[2] P(下一笔赢) = (a+k)/(a+b+n) = {p_next:.4f}   未来 {m} 笔中赢的笔数：后验预测（Beta-二项）方差 {bb.var():.3f}，"
      f"模拟 {sim.var():.3f}；代入 MLE 的二项方差 {binom_plug.var():.3f}（低估了参数不确定性）")

# ---------- 3. 正态–正态：基金 α 的收缩 ----------
sigma, years = 0.15, 3                # 年化残差波动 15%，3 年数据
se = sigma / np.sqrt(years)           # 年化 α 的标准误 ≈ 8.7%
alpha_hat = 0.06                      # 样本 α = 6%/年
tau = 0.02                            # 先验：α ~ N(0, 2%²)（大多数基金 α 接近 0）
w = tau**2 / (tau**2 + se**2)
post_mean, post_sd = w * alpha_hat, np.sqrt(1 / (1 / tau**2 + 1 / se**2))
print(f"[3] α̂ = {alpha_hat:.2%}（SE {se:.2%}）   先验 N(0, {tau:.0%}²)：数据权重 w = τ²/(τ²+SE²) = {w:.4f}   "
      f"后验均值 {post_mean:.3%}，后验 sd {post_sd:.3%}   —— 3 年数据几乎无法撼动「α ≈ 0」的先验")

# ---------- 4. 伽马–泊松：跳跃频率，后验预测为负二项 ----------
ag, bg = 2.0, 1.0                     # 先验 Gamma(形状 2, 速率 1)：每年约 2 次跳跃
jumps = np.array([3, 1, 4, 2, 5])     # 5 年观测
a_post, b_post = ag + jumps.sum(), bg + len(jumps)
pred = stats.nbinom(a_post, b_post / (b_post + 1))
lam_s = rng.gamma(a_post, 1 / b_post, 200_000)
sim = rng.poisson(lam_s)
print(f"[4] 后验 Gamma({a_post:.0f}, {b_post:.0f})：λ 的后验均值 {a_post / b_post:.4f}   明年跳跃数的后验预测：负二项 均值 {pred.mean():.4f} 方差 {pred.var():.4f}"
      f"（模拟 {sim.mean():.4f} / {sim.var():.4f}）   P(≥ 6 次) = {pred.sf(5):.4f}，代入泊松 {stats.poisson(a_post / b_post).sf(5):.4f}")

# ---------- 5. Metropolis–Hastings：贝叶斯逻辑回归 ----------
n = 60
x = rng.standard_normal(n)
y = (rng.random(n) < special.expit(-0.5 + 1.5 * x)).astype(float)
def log_post(b):                      # 先验 β ~ N(0, 2² I)
    eta = b[0] + b[1] * x
    return np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * np.sum(b**2) / 4.0
def mh(scale, N=40_000, start=(0.0, 0.0)):
    b = np.array(start); lp = log_post(b); out = np.empty((N, 2)); acc = 0
    for i in range(N):
        prop = b + scale * rng.standard_normal(2)
        lpp = log_post(prop)
        if np.log(rng.random()) < lpp - lp:
            b, lp = prop, lpp; acc += 1
        out[i] = b
    return out, acc / N
def ess(z):
    """有效样本量 N/τ，τ = −1 + 2 Σ_m (ρ_{2m} + ρ_{2m+1})，在成对和首次为负时截断（Geyer 初始正序列）。"""
    z = z - z.mean(); N = len(z)
    f = np.fft.rfft(z, 2 * N); acf = np.fft.irfft(f * np.conj(f))[:N]; acf /= acf[0]
    tau = -1.0
    for m in range(0, N // 2 - 1):
        pair = acf[2 * m] + acf[2 * m + 1]
        if pair < 0:
            break
        tau += 2 * pair
    return N / tau
for scale in [0.05, 0.6, 5.0]:
    ch, acc = mh(scale)
    burn = ch[5000:]
    print(f"[5] MH 提议步长 {scale:<4}：接受率 {acc:.3f}   β₁ 后验均值 {burn[:, 1].mean():.4f}   后验 sd {burn[:, 1].std():.4f}   ESS(β₁) ≈ {ess(burn[:, 1]):.0f} / {len(burn)}")
# 网格积分作为金标准
g0, g1 = np.linspace(-3, 2, 401), np.linspace(-1, 5, 481)
G = np.array([[log_post(np.array([u, v])) for u in g0] for v in g1])
P = np.exp(G - G.max()); P /= P.sum()
m1 = np.sum(P.sum(axis=1) * g1)
print(f"    网格积分：β₁ 后验均值 {m1:.4f}，后验 sd {np.sqrt(np.sum(P.sum(axis=1) * (g1 - m1) ** 2)):.4f}")

# ---------- 6. Gibbs：正态均值与方差（正态–逆伽马共轭，可与解析的 t 边际比较） ----------
data = 0.0005 + 0.012 * rng.standard_normal(40)                     # 40 个日收益
mu0, k0, a_, b_ = 0.0, 1.0, 2.0, 2e-4                                # μ | σ² ~ N(μ0, σ²/κ0)，σ² ~ IG(a, b)
nn, xb, S = len(data), data.mean(), np.sum((data - data.mean()) ** 2)
kn, mun = k0 + nn, (k0 * mu0 + nn * xb) / (k0 + nn)
an, bn = a_ + nn / 2, b_ + 0.5 * S + k0 * nn * (xb - mu0) ** 2 / (2 * (k0 + nn))
mu_t = stats.t(df=2 * an, loc=mun, scale=np.sqrt(bn / (an * kn)))   # μ 的解析边际后验
mu, s2, draws = 0.0, 1e-4, []
for it in range(30_000):
    # μ | σ², y ~ N((κ0 μ0 + n ȳ)/(κ0 + n), σ²/(κ0 + n))
    mu = rng.normal(mun, np.sqrt(s2 / kn))
    # σ² | μ, y ~ IG(a + (n+1)/2, b + ½[Σ(y−μ)² + κ0 (μ−μ0)²])
    s2 = 1 / rng.gamma(a_ + (nn + 1) / 2, 1 / (b_ + 0.5 * (np.sum((data - mu) ** 2) + k0 * (mu - mu0) ** 2)))
    draws.append((mu, s2))
d = np.array(draws[2000:])
print(f"[6] Gibbs：μ 后验均值 {d[:, 0].mean() * 1e4:.3f} bp（解析 {mu_t.mean() * 1e4:.3f}）   sd {d[:, 0].std() * 1e4:.3f} bp（解析 {mu_t.std() * 1e4:.3f}）   "
      f"P(μ > 0) = {np.mean(d[:, 0] > 0):.4f}（解析 {mu_t.sf(0):.4f}）")

# ---------- 7. 层次模型：8 只基金的 α，部分汇总（经验贝叶斯） ----------
J, reps = 8, 4000
se_j = np.array([0.05, 0.06, 0.07, 0.08, 0.06, 0.09, 0.05, 0.07])
for tau_true in [0.0, 0.02, 0.06, 0.15]:
    mse = {"不汇总": 0.0, "完全汇总": 0.0, "部分汇总(EB)": 0.0}
    for _ in range(reps):
        th = 0.01 + tau_true * rng.standard_normal(J)
        yj = th + se_j * rng.standard_normal(J)
        wj = 1 / se_j**2
        mu_hat = np.sum(wj * yj) / wj.sum()
        Q = np.sum(wj * (yj - mu_hat) ** 2)                         # 矩估计 τ²（DerSimonian–Laird）
        tau2 = max(0.0, (Q - (J - 1)) / (wj.sum() - np.sum(wj**2) / wj.sum()))
        B = se_j**2 / (se_j**2 + tau2)                              # 收缩因子
        est = {"不汇总": yj, "完全汇总": np.full(J, mu_hat), "部分汇总(EB)": B * mu_hat + (1 - B) * yj}
        for kk, e in est.items():
            mse[kk] += np.mean((e - th) ** 2) / reps
    print(f"[7] 8 只基金 α（SE 5%–9%），真实 τ = {tau_true:.0%}：平均 MSE ×10⁴  " + "   ".join(f"{kk} {v * 1e4:6.2f}" for kk, v in mse.items()))
