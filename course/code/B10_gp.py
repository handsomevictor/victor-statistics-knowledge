"""B10 高斯过程与贝叶斯优化 —— GP 回归（Cholesky 手写 vs scikit-learn）、对数边际似然与超参数优化、核的选择与组合、
预测区间的覆盖率、GP 均值 = 核岭回归、贝叶斯优化（期望改进 EI，手写）vs 随机搜索。
运行：python B10_gp.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, ExpSineSquared, Matern, WhiteKernel
from sklearn.kernel_ridge import KernelRidge

rng = np.random.default_rng(110)
f_true = lambda x: np.sin(3 * x) + 0.3 * x
X = np.sort(rng.uniform(0, 5, 20)); y = f_true(X) + rng.normal(0, 0.2, 20)
Xs = np.linspace(-1, 6, 300)


# ---------- 1. GP 回归：手写 vs sklearn ----------
def rbf(a, b, ell, sf2):
    return sf2 * np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / ell ** 2)

def gp_post(X, y, Xs, ell, sf2, sn2):
    K = rbf(X, X, ell, sf2) + sn2 * np.eye(len(X)); L = cholesky(K, lower=True)
    alpha = cho_solve((L, True), y); Ks = rbf(X, Xs, ell, sf2)
    mu = Ks.T @ alpha; v = cho_solve((L, True), Ks)
    var = sf2 - np.sum(Ks * v, 0)
    lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(X) * np.log(2 * np.pi)
    return mu, var, lml

ell, sf2, sn2 = 0.8, 1.0, 0.04
mu, var, lml = gp_post(X, y, Xs, ell, sf2, sn2)
k_fixed = C(sf2, "fixed") * RBF(ell, "fixed") + WhiteKernel(sn2, "fixed")
sk = GaussianProcessRegressor(k_fixed, optimizer=None).fit(X[:, None], y)
mu_sk, sd_sk = sk.predict(Xs[:, None], return_std=True)
print(f"[1] 固定超参数（ℓ={ell}, σ_f²={sf2}, σ_n²={sn2}）：均值最大差 {np.abs(mu - mu_sk).max():.1e}   "
      f"标准差最大差 {np.abs(np.sqrt(var + sn2) - sd_sk).max():.1e}（sklearn 的 std 含噪声项）   "
      f"对数边际似然 手写 {lml:.4f}  sklearn {sk.log_marginal_likelihood_value_:.4f}")
print(f"    远离数据（x=-1）的后验标准差 {np.sqrt(var[0]):.3f} ≈ 先验 σ_f = {np.sqrt(sf2):.3f}；数据中部（x=2.5）{np.sqrt(var[np.argmin(abs(Xs - 2.5))]):.3f}")

# ---------- 2. 超参数：最大化对数边际似然 ----------
def nlml(logp):
    e, s, n = np.exp(logp)
    return -gp_post(X, y, X[:1], e, s, n)[2]
best = min((minimize(nlml, np.log(p0), method="L-BFGS-B") for p0 in [[0.3, 1, 0.1], [1, 1, 0.01], [3, 2, 0.5]]), key=lambda r: r.fun)
gp_opt = GaussianProcessRegressor(C(1.0) * RBF(1.0) + WhiteKernel(0.1), n_restarts_optimizer=5, random_state=0).fit(X[:, None], y)
kp = gp_opt.kernel_.get_params()
print(f"[2] 最大化对数边际似然：手写 ℓ={np.exp(best.x[0]):.3f} σ_f²={np.exp(best.x[1]):.3f} σ_n²={np.exp(best.x[2]):.4f} LML={-best.fun:.4f}   "
      f"sklearn ℓ={kp['k1__k2__length_scale']:.3f} σ_f²={kp['k1__k1__constant_value']:.3f} σ_n²={kp['k2__noise_level']:.4f} LML={gp_opt.log_marginal_likelihood_value_:.4f}   （真实 σ_n²=0.04）")
for e in [0.1, 0.3, 1, 3, 10]:
    r = minimize(lambda lp: -gp_post(X, y, X[:1], e, np.exp(lp[0]), np.exp(lp[1]))[2], [0, np.log(0.1)], method="L-BFGS-B")
    print(f"    固定 ℓ={e:<4}：最优 σ_n²={np.exp(r.x[1]):.4f}   LML={-r.fun:8.3f}")

# ---------- 3. 核的选择：季节性数据 ----------
t = np.arange(0, 8, 0.1); ts = t[t < 6]; tt = t[t >= 6]
g = lambda t: 0.4 * t + np.sin(2 * np.pi * t) + 0.3 * np.sin(4 * np.pi * t)
yt = g(t) + rng.normal(0, 0.15, len(t)); ytr, yte = yt[t < 6], yt[t >= 6]
kernels = {"RBF": C() * RBF() + WhiteKernel(),
           "Matérn 5/2": C() * Matern(nu=2.5) + WhiteKernel(),
           "周期": C() * ExpSineSquared(1.0, 1.0) + WhiteKernel(),
           "RBF + 周期": C() * RBF(5.0) + C() * ExpSineSquared(1.0, 1.0) + WhiteKernel(),
           "RBF + RBF×周期": C() * RBF(5.0) + C() * RBF(5.0) * ExpSineSquared(1.0, 1.0) + WhiteKernel()}
print("[3] 季节性 + 趋势数据（训练 t<6，外推到 6≤t<8）：")
for name, k in kernels.items():
    gm = GaussianProcessRegressor(k, n_restarts_optimizer=3, normalize_y=True, random_state=0).fit(ts[:, None], ytr)
    m, sd = gm.predict(tt[:, None], return_std=True)
    print(f"    {name:<14} LML {gm.log_marginal_likelihood_value_:8.2f}   外推 RMSE {np.sqrt(np.mean((m - yte) ** 2)):.3f}   95% 区间覆盖率 {np.mean(np.abs(m - yte) < 1.96 * sd):.2f}")

# ---------- 4. 预测区间的覆盖率：超参数设错 ----------
Xte = rng.uniform(0, 5, 2000); yte_ = f_true(Xte) + rng.normal(0, 0.2, 2000)
e_opt, s_opt, n_opt = np.exp(best.x)
print("[4] 95% 预测区间在 2000 个新点上的覆盖率：" + "   ".join(
    f"ℓ×{m_}: {np.mean(np.abs(gp_post(X, y, Xte, e_opt * m_, s_opt, n_opt)[0] - yte_) < 1.96 * np.sqrt(gp_post(X, y, Xte, e_opt * m_, s_opt, n_opt)[1] + n_opt)):.3f}"
    for m_ in [0.2, 0.5, 1, 2, 5]))

# ---------- 5. GP 后验均值 = 核岭回归 ----------
kr = KernelRidge(alpha=sn2 / sf2, kernel="rbf", gamma=0.5 / ell ** 2).fit(X[:, None], y)
print(f"[5] GP 后验均值与核岭回归（α = σ_n²/σ_f²）预测的最大差 {np.abs(kr.predict(Xs[:, None]) - mu).max():.1e}")


# ---------- 6. 贝叶斯优化（EI）vs 随机搜索 ----------
forr = lambda x: (6 * x - 2) ** 2 * np.sin(12 * x - 4)           # Forrester 函数，[0,1] 上最小值约 -6.0207
grid = np.linspace(0, 1, 2001); fmin = forr(grid).min()

def fit_hyp(Xo, yo):
    def nl(lp):
        try:
            return -gp_post(Xo, yo, Xo[:1], *np.exp(lp))[2]
        except np.linalg.LinAlgError:
            return 1e10
    return np.exp(min((minimize(nl, np.log(p0), method="L-BFGS-B", bounds=[(-4, 1), (-3, 6), (-12, 0)]) for p0 in [[0.1, 10, 1e-4], [0.3, 30, 1e-3]]), key=lambda r: r.fun).x)

def bo(seed, n_init=3, n_iter=12, acq="EI"):
    r = np.random.default_rng(seed); Xo = r.uniform(0, 1, n_init); yo = forr(Xo); best_hist = [yo.min()]
    for _ in range(n_iter):
        m0 = yo.mean(); e, s, n = fit_hyp(Xo, yo - m0)
        mu_, var_, _ = gp_post(Xo, yo - m0, grid, e, s, n); mu_ += m0; sd_ = np.sqrt(np.maximum(var_, 1e-12))
        if acq == "EI":
            z = (yo.min() - mu_) / sd_; a = (yo.min() - mu_) * norm.cdf(z) + sd_ * norm.pdf(z)
        else:
            a = -(mu_ - 2.0 * sd_)                                       # LCB（最小化时的 UCB），κ = 2
        xn = grid[np.argmax(a)]; Xo = np.r_[Xo, xn]; yo = np.r_[yo, forr(xn)]; best_hist.append(yo.min())
    return np.array(best_hist)

runs = {"EI": np.array([bo(s) for s in range(30)]), "LCB": np.array([bo(s, acq="LCB") for s in range(30)])}
rand = np.array([np.minimum.accumulate(forr(np.random.default_rng(1000 + s).uniform(0, 1, 15)))[2:] for s in range(30)])
print(f"[6] Forrester 函数最小值 {fmin:.4f}；30 次重复，3 个随机初始点 + 12 次迭代后的平均遗憾（当前最好 − 全局最小）：")
for name, R in [*runs.items(), ("随机搜索", rand)]:
    print(f"    {name:<5} 第 5 / 10 / 15 次评估后 {R[:, 2].mean() - fmin:7.3f} / {R[:, 7].mean() - fmin:7.3f} / {R[:, -1].mean() - fmin:7.3f}   "
          f"15 次内找到全局最小（遗憾 < 0.01）的比例 {np.mean(R[:, -1] - fmin < 0.01):.2f}")
