"""A01 概率基础 —— numpy 手写 + scipy 对照。
运行：python A01_probability.py   （Python 3.13+，numpy、scipy）
所有市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)

# ---------- 1. 贝叶斯定理与基率：模拟 100 万天 ----------
prior, sens, fpr = 0.02, 0.90, 0.10          # P(崩盘)、P(信号|崩盘)、P(信号|无崩盘)
N = 1_000_000
crash = rng.random(N) < prior
signal = np.where(crash, rng.random(N) < sens, rng.random(N) < fpr)
post_mc = crash[signal].mean()               # 在「出现信号」的那些天里，崩盘的比例
post_bayes = sens * prior / (sens * prior + fpr * (1 - prior))
print(f"[1] P(崩盘|信号)  模拟 = {post_mc:.4f}   贝叶斯公式 = {post_bayes:.4f}")

# ---------- 2. Beta 先验 × 二项似然 → Beta 后验 ----------
a, b, k, n = 2, 2, 14, 20                    # 先验 Beta(2,2)；20 笔交易赢 14 笔
theta = np.linspace(0, 1, 100_001)
unnorm = theta**(a - 1) * (1 - theta)**(b - 1) * theta**k * (1 - theta)**(n - k)   # 先验 × 似然
post = unnorm / np.trapezoid(unnorm, theta)  # 手写归一化
mean_grid = np.trapezoid(theta * post, theta)
cdf = np.cumsum(post) * (theta[1] - theta[0])
ci_grid = theta[np.searchsorted(cdf, 0.025)], theta[np.searchsorted(cdf, 0.975)]
beta_post = stats.beta(a + k, b + n - k)     # 共轭解析解
print(f"[2] 后验均值   网格 = {mean_grid:.4f}   scipy Beta({a+k},{b+n-k}) = {beta_post.mean():.4f}")
print(f"    95% 可信区间 网格 = [{ci_grid[0]:.4f}, {ci_grid[1]:.4f}]   "
      f"scipy = [{beta_post.ppf(0.025):.4f}, {beta_post.ppf(0.975):.4f}]")

# ---------- 3. 联合分布与独立性：BTC / ETH 日收益（二元正态示意）----------
s1, s2, rho = 3.5, 4.5, 0.8                  # 日波动（%）与相关系数
cov = np.array([[s1**2, rho*s1*s2], [rho*s1*s2, s2**2]])
xy = rng.multivariate_normal([0, 0], cov, size=200_000)
edges = np.array([-np.inf, -5, -2, 2, 5, np.inf])           # 大跌 / 跌 / 平 / 涨 / 大涨
joint, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[edges, edges])
joint /= joint.sum()
indep = np.outer(joint.sum(1), joint.sum(0))                # 若独立，联合 = 边缘的乘积
print(f"[3] P(BTC 大跌, ETH 大跌) 联合 = {joint[0,0]:.4f}   独立假设下 = {indep[0,0]:.4f}"
      f"   比值 = {joint[0,0]/indep[0,0]:.1f}")
cov_hand = ((xy[:, 0] - xy[:, 0].mean()) * (xy[:, 1] - xy[:, 1].mean())).mean()
print(f"    Cov 手写 = {cov_hand:.3f}   np.cov = {np.cov(xy.T, ddof=0)[0,1]:.3f}   理论 ρσ₁σ₂ = {rho*s1*s2:.3f}")

# ---------- 4. 组合方差 Var(wX+(1-w)Y) 与最小方差权重 ----------
w = 0.5
var_formula = w**2*s1**2 + (1-w)**2*s2**2 + 2*w*(1-w)*rho*s1*s2
port = w*xy[:, 0] + (1-w)*xy[:, 1]
w_star = (s2**2 - rho*s1*s2) / (s1**2 + s2**2 - 2*rho*s1*s2)
print(f"[4] 50/50 组合波动  公式 = {np.sqrt(var_formula):.3f}%   模拟 = {port.std():.3f}%")
print(f"    最小方差权重 w* = {w_star:.3f}（>1 表示做空 ETH）")

# ---------- 5. 不相关 ≠ 独立 ----------
x = rng.standard_normal(500_000)
print(f"[5] Corr(X, X²) = {np.corrcoef(x, x**2)[0,1]:+.4f}   但 Y=X² 完全由 X 决定")

# ---------- 6. 全期望 / 全方差：平静 / 动荡两状态 ----------
p = np.array([0.8, 0.2]); mu = np.array([0.15, -0.5]); sg = np.array([2.0, 6.0])
z = rng.choice(2, size=1_000_000, p=p)
y = rng.normal(mu[z], sg[z])
m = p @ mu
within, between = p @ sg**2, p @ (mu - m)**2
kurt = p @ (3*sg**4 + 6*sg**2*(mu-m)**2 + (mu-m)**4) / (within + between)**2
print(f"[6] E[Y]   全期望公式 = {m:.4f}   模拟 = {y.mean():.4f}")
print(f"    Var(Y) = E[Var(Y|Z)] + Var(E[Y|Z]) = {within:.4f} + {between:.4f} = {within+between:.4f}"
      f"   模拟 = {y.var():.4f}")
print(f"    超额峰度 公式 = {kurt-3:.3f}   scipy.stats.kurtosis = {stats.kurtosis(y):.3f}")
