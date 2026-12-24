"""A12 广义线性模型 —— 指数族、连接函数、IRLS、逻辑回归、泊松回归、偏差与过度离散。
运行：python A12_glm.py   （Python 3.13+，numpy、scipy；scikit-learn 仅用于对照）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats, special

rng = np.random.default_rng(12)


def irls(X, y, family="binomial", tol=1e-10, max_iter=50, verbose=False):
    """迭代重加权最小二乘（= Newton 法，规范连接下 = Fisher scoring）。返回系数、标准误、迭代次数、每步对数似然。"""
    n, p = X.shape
    beta = np.zeros(p)
    hist = []
    for it in range(max_iter):
        eta = X @ beta
        if family == "binomial":
            mu = special.expit(eta)
            w = mu * (1 - mu)                                   # Var(Y) = μ(1−μ)，dμ/dη = μ(1−μ)
            ll = np.sum(y * eta - np.logaddexp(0, eta))
        else:                                                   # poisson, log 连接
            mu = np.exp(eta)
            w = mu
            ll = np.sum(y * eta - mu - special.gammaln(y + 1))
        hist.append(ll)
        z = eta + (y - mu) / w                                  # 工作响应（working response）
        beta_new = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    eta = X @ beta
    mu = special.expit(eta) if family == "binomial" else np.exp(eta)
    w = mu * (1 - mu) if family == "binomial" else mu
    cov = np.linalg.inv(X.T @ (w[:, None] * X))                 # Fisher 信息的逆
    return beta, np.sqrt(np.diag(cov)), it + 1, hist, mu


# ---------- 1. 指数族：E[Y] = b'(θ)，Var[Y] = φ b''(θ) ----------
for name, theta, b, samp in [
    ("伯努利", 0.7, lambda t: np.log1p(np.exp(t)), lambda t, m: rng.random(m) < special.expit(t)),
    ("泊松", 1.2, np.exp, lambda t, m: rng.poisson(np.exp(t), m)),
]:
    h = 1e-4
    b1 = (b(theta + h) - b(theta - h)) / (2 * h)
    b2 = (b(theta + h) - 2 * b(theta) + b(theta - h)) / h**2
    s = samp(theta, 400_000).astype(float)
    print(f"[1] {name} θ = {theta}：b'(θ) = {b1:.4f}，样本均值 {s.mean():.4f}；b''(θ) = {b2:.4f}，样本方差 {s.var():.4f}")

# ---------- 2. 逻辑回归：违约概率 vs 杠杆率（IRLS vs scikit-learn） ----------
n = 800
lev = rng.uniform(0, 4, n)                                      # 杠杆率（示意）
true_b = np.array([-4.0, 1.2])
X = np.c_[np.ones(n), lev]
y = rng.random(n) < special.expit(X @ true_b)
beta, se, iters, hist, mu = irls(X, y.astype(float))
from sklearn.linear_model import LogisticRegression
sk = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000).fit(lev[:, None], y)
print(f"[2] 逻辑回归（真值 −4.0, 1.2）：β̂ = ({beta[0]:.4f}, {beta[1]:.4f})   SE = ({se[0]:.4f}, {se[1]:.4f})   "
      f"IRLS {iters} 步收敛   sklearn ({sk.intercept_[0]:.4f}, {sk.coef_[0, 0]:.4f})")
print(f"    每步对数似然：" + "  ".join(f"{v:.3f}" for v in hist[:7]))
print(f"    优势比 e^β̂₁ = {np.exp(beta[1]):.3f}：杠杆率每增加 1，违约优势（odds）乘以 {np.exp(beta[1]):.2f}；"
      f"95% 区间 [{np.exp(beta[1] - 1.96 * se[1]):.2f}, {np.exp(beta[1] + 1.96 * se[1]):.2f}]")
print(f"    得分方程 Xᵀ(y − μ̂) = {np.abs(X.T @ (y - mu)).max():.1e}   ⇒ 预测违约数 {mu.sum():.2f} = 实际违约数 {y.sum()}")

# ---------- 3. 线性概率模型 vs 逻辑回归 ----------
b_lpm = np.linalg.lstsq(X, y.astype(float), rcond=None)[0]
pred_lpm = X @ b_lpm
print(f"[3] 线性概率模型：斜率 {b_lpm[1]:.4f}   预测概率范围 [{pred_lpm.min():.3f}, {pred_lpm.max():.3f}]   "
      f"< 0 的比例 {np.mean(pred_lpm < 0):.3f}；逻辑回归的平均边际效应（各公司 β̂₁·μ̂(1−μ̂) 的平均）= {np.mean(beta[1] * mu * (1 - mu)):.4f}")

# ---------- 4. 完全分离：MLE 不存在 ----------
xs = np.r_[rng.uniform(0, 1, 20), rng.uniform(1.2, 2, 20)]
ys = np.r_[np.zeros(20), np.ones(20)]
Xs = np.c_[np.ones(40), xs]
traj = []
b_sep = np.zeros(2)
for it in range(12):                                            # 手动 Newton 步，记录 β̂₁ 与对数似然
    eta = Xs @ b_sep
    mu_s = special.expit(eta)
    traj.append((it, b_sep[1], np.sum(ys * eta - np.logaddexp(0, eta))))
    w = np.maximum(mu_s * (1 - mu_s), 1e-300)
    b_sep = b_sep + np.linalg.solve(Xs.T @ (w[:, None] * Xs), Xs.T @ (ys - mu_s))
print("[4] 完全分离（x < 1 全为 0，x > 1.2 全为 1），Newton 迭代：" +
      "  ".join(f"第{i}步 β̂₁={b:.1f} ℓ={l:.2e}" for i, b, l in traj[2::3]) + "   —— β̂₁ 线性增长，ℓ → 0 但 MLE 不存在")

# ---------- 5. 泊松回归：日内成交笔数 vs 波动率 ----------
n = 500
vol = rng.uniform(0.5, 3, n)
Xp = np.c_[np.ones(n), vol]
cnt = rng.poisson(np.exp(1.0 + 0.6 * vol))
bp, sep, itp, _, mup = irls(Xp, cnt.astype(float), family="poisson")
dev = 2 * np.sum(np.where(cnt > 0, cnt * np.log(np.where(cnt > 0, cnt, 1) / mup), 0) - (cnt - mup))
pearson = np.sum((cnt - mup) ** 2 / mup)
print(f"[5] 泊松回归（真值 1.0, 0.6）：β̂ = ({bp[0]:.4f}, {bp[1]:.4f})   SE = ({sep[0]:.4f}, {sep[1]:.4f})   {itp} 步   "
      f"偏差 {dev:.1f}（df {n - 2}）   Pearson χ²/df = {pearson / (n - 2):.3f}")

# ---------- 6. 过度离散：负二项数据用泊松拟合 ----------
reps, k = 2000, 2.0                                             # NB 形状 k：Var = μ + μ²/k
hit_p = hit_q = 0
disp = []
for _ in range(reps):
    m = np.exp(1.0 + 0.6 * vol)
    c = rng.poisson(rng.gamma(k, m / k))                          # 伽马–泊松混合 = 负二项
    b, s, *_ , mu_ = irls(Xp, c.astype(float), family="poisson")
    phi = np.sum((c - mu_) ** 2 / mu_) / (n - 2)
    disp.append(phi)
    hit_p += abs(b[1] - 0.6) <= 1.96 * s[1]
    hit_q += abs(b[1] - 0.6) <= 1.96 * s[1] * np.sqrt(phi)
print(f"[6] 过度离散（负二项 k = {k}）：Pearson φ̂ 平均 {np.mean(disp):.2f}   斜率 95% 区间覆盖率 泊松 {hit_p / reps:.3f}   拟泊松（SE×√φ̂）{hit_q / reps:.3f}")

# ---------- 7. 偏差检验：嵌套模型的似然比 ~ χ² ----------
lr = []
for _ in range(2000):
    x2 = rng.standard_normal(n)                                 # 无关变量
    c = rng.poisson(np.exp(1.0 + 0.6 * vol))
    _, _, _, h0, _ = irls(Xp, c.astype(float), family="poisson")
    _, _, _, h1, _ = irls(np.c_[Xp, x2], c.astype(float), family="poisson")
    lr.append(2 * (h1[-1] - h0[-1]))
lr = np.array(lr)
print(f"[7] 加入无关变量的偏差下降 2Δℓ：均值 {lr.mean():.3f}（χ²₁ 理论 1）   > 3.841 的比例 {np.mean(lr > 3.841):.3f}（名义 0.05）")
