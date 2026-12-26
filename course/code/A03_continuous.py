"""A03 连续分布 —— numpy 手写 PDF / 构造 / 采样，再与 scipy.stats 对照。
运行：python A03_continuous.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import special, stats

rng = np.random.default_rng(3)
N = 400_000

# ---------- 1. 手写 PDF，与 scipy 对照 ----------
def t_pdf(x, nu):
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
    return np.exp(c - (nu + 1) / 2 * np.log1p(x**2 / nu))

def gamma_pdf(x, k, theta):
    return np.exp((k - 1) * np.log(x) - x / theta - special.gammaln(k) - k * np.log(theta))

def beta_pdf(x, a, b):
    return np.exp((a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - special.betaln(a, b))

def lognorm_pdf(x, mu, s):
    return np.exp(-(np.log(x) - mu)**2 / (2 * s**2)) / (x * s * np.sqrt(2 * np.pi))

print("[1] 手写 PDF vs scipy（在 x 处的值）")
for name, mine, ref in [
    ("t_4 at x=2.5", t_pdf(2.5, 4), stats.t.pdf(2.5, 4)),
    ("Gamma(k=3, θ=2) at x=4", gamma_pdf(4, 3, 2), stats.gamma.pdf(4, a=3, scale=2)),
    ("Beta(2,5) at x=0.3", beta_pdf(0.3, 2, 5), stats.beta.pdf(0.3, 2, 5)),
    ("LogN(0, 0.5²) at x=1.2", lognorm_pdf(1.2, 0, 0.5), stats.lognorm.pdf(1.2, s=0.5, scale=np.exp(0))),
]:
    print(f"    {name:<24} 手写 = {mine:.8f}   scipy = {ref:.8f}")

# ---------- 2. 由正态构造 χ²、t、F，用 KS 统计量与 scipy 的分布比较 ----------
z = rng.standard_normal((N, 8))
chi2_5 = (z[:, :5]**2).sum(axis=1)                         # χ²_5 = 5 个标准正态的平方和
t_5 = rng.standard_normal(N) / np.sqrt(chi2_5 / 5)         # t_5 = Z / sqrt(χ²_5 / 5)
chi2_3 = (z[:, 5:8]**2).sum(axis=1)
f_53 = (chi2_5 / 5) / (chi2_3 / 3)                          # F_{5,3}
print("[2] 构造 vs scipy 分布（KS 统计量越接近 0 越一致；N = 40 万时 ≈ 0.002 量级为正常抽样误差）")
print(f"    Σ Z²（5 个）  vs χ²_5 : KS = {stats.kstest(chi2_5, stats.chi2(5).cdf).statistic:.4f}")
print(f"    Z/√(χ²_5/5)   vs t_5  : KS = {stats.kstest(t_5, stats.t(5).cdf).statistic:.4f}")
print(f"    χ² 之比        vs F_5,3: KS = {stats.kstest(f_53, stats.f(5, 3).cdf).statistic:.4f}")

# ---------- 3. Gamma = 指数之和；逆变换采样 ----------
lam, k = 2.0, 4
expo = -np.log1p(-rng.random((N, k))) / lam                 # 逆变换：F⁻¹(u) = −log(1−u)/λ
g = expo.sum(axis=1)
print(f"[3] 4 个 Exp(2) 之和 vs Gamma(4, θ=1/2): KS = {stats.kstest(g, stats.gamma(a=k, scale=1/lam).cdf).statistic:.4f}"
      f"   均值 {g.mean():.4f}（理论 {k/lam}）  方差 {g.var():.4f}（理论 {k/lam**2}）")

# ---------- 4. 对数正态：一年后的价格 ----------
mu_d, s_d, T, P0 = 0.0005, 0.035, 365, 100.0                # 日对数收益的均值 / 波动（示意）
m, s = mu_d * T, s_d * np.sqrt(T)
print(f"[4] 一年后价格 P_T = P0·exp(N({m:.3f}, {s:.3f}²))：")
print(f"    中位数 = {P0*np.exp(m):.1f}   均值 = {P0*np.exp(m + s**2/2):.1f}   众数 = {P0*np.exp(m - s**2):.1f}"
      f"   P(P_T < P0) = {stats.norm.cdf(-m / s):.3f}")

# ---------- 5. 厚尾：|X| 超过 5 个「标准差」的概率 ----------
nu = 3
sd_t3 = np.sqrt(nu / (nu - 2))
print("[5] P(|X| > 5σ)：")
print(f"    正态            = {2*stats.norm.sf(5):.2e}")
print(f"    t_3（方差标准化）= {2*stats.t.sf(5*sd_t3, nu):.2e}   比正态高 {stats.t.sf(5*sd_t3, nu)/stats.norm.sf(5):,.0f} 倍")
print(f"    柯西 P(|X|>5)   = {2*stats.cauchy.sf(5):.3f}   （没有方差，按尺度参数 γ=1 计）")

# ---------- 6. 柯西样本均值不收敛：n 个柯西的均值仍是标准柯西 ----------
for n in [1, 100, 10_000]:
    means = rng.standard_cauchy((2_000, n)).mean(axis=1)
    q75, q25 = np.percentile(means, [75, 25])
    print(f"[6] n = {n:>6}：样本均值的四分位距 = {q75 - q25:.3f}（标准柯西的 IQR = 2）")

# ---------- 7. 帕累托尾指数：Hill 估计 ----------
alpha, xm = 2.5, 1.0
x = xm * (1 - rng.random(200_000))**(-1 / alpha)             # 逆变换采样
xs = np.sort(x)[::-1]
kk = 2_000                                                    # 用最大的 k 个观测
hill = 1 / np.mean(np.log(xs[:kk] / xs[kk]))
print(f"[7] 帕累托 α = {alpha}：Hill 估计（top {kk}）= {hill:.3f}   scipy.stats.pareto.fit → α̂ = "
      f"{stats.pareto.fit(x[:20_000], floc=0, fscale=xm)[0]:.3f}")
