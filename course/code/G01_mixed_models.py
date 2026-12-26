"""G01 混合效应与分层模型：部分池化与 BLUP、Henderson 方程 = 岭回归、随机斜率（EM）、ML vs REML、
方差分量的边界检验、GLMM 的 Laplace 近似、面板固定 / 随机效应与 Hausman 检验、组数少时的聚类稳健标准误、
经验贝叶斯 vs 全贝叶斯与 HMC 的中心化 / 非中心化。

只用 numpy / scipy / scikit-learn。场景：多币种的滑点、山寨币对 BTC 的 β、交易所用户的月度面板。
所有数据都是模拟的，参数只取量级（如「中小市值币种 10 万美元市价单滑点约十几 bp」为假设，不是历史数值）。
"""
import numpy as np
from scipy import stats, optimize, integrate
from scipy.special import ndtr
from sklearn.linear_model import Ridge

rng = np.random.default_rng(2026)
np.set_printoptions(precision=4, suppress=True)


def oneway_fit(n, ybar, ssw, reml=True):
    """单因素随机效应 y_ij = μ + u_j + ε_ij 的 ML / REML。
    参数化 γ = τ²/σ²：给定 γ，μ 与 σ² 有闭式，只需对 γ ≥ 0 做一维搜索。返回 (μ̂, σ̂², τ̂², 对数似然)。"""
    n = np.asarray(n, float); ybar = np.asarray(ybar, float); N = n.sum()

    def prof(g):
        w = n / (1 + n * g)                                   # Var(ȳ_j) = σ²(1/n_j + γ) 的倒数 × σ²
        mu = np.sum(w * ybar) / np.sum(w)
        Q = ssw + np.sum(w * (ybar - mu) ** 2)                # (y-μ)ᵀ V⁻¹ (y-μ) × σ²
        dof = N - 1 if reml else N
        s2 = Q / dof
        ll = -0.5 * (dof * np.log(s2) + np.sum(np.log1p(n * g)) + dof)
        if reml:
            ll -= 0.5 * np.log(np.sum(w))
        return ll, mu, s2

    grid = np.r_[0.0, np.exp(np.linspace(-9, 6, 160))]
    lls = np.array([prof(g)[0] for g in grid])
    k = int(np.argmax(lls))
    if k > 0:
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        r = optimize.minimize_scalar(lambda g: -prof(g)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
        g = r.x if -r.fun > lls[k] else grid[k]
    else:
        g = 0.0
    ll, mu, s2 = prof(g)
    return mu, s2, g * s2, ll


# ---------------------------------------------------------------
print("[1] 直觉：40 个币种的滑点（bp），不池化 / 完全池化 / 部分池化")
J, mu0, tau0, sig0 = 40, 15.0, 4.0, 20.0
def sim_coins(R):
    n = np.round(np.exp(R.uniform(np.log(3), np.log(300), J))).astype(int)
    th = R.normal(mu0, tau0, J)
    ybar = R.normal(th, sig0 / np.sqrt(n))
    ssw = sig0 ** 2 * R.chisquare(np.sum(n) - J)
    return n, th, ybar, ssw
n, th, ybar, ssw = sim_coins(rng)
mu_h, s2_h, t2_h, _ = oneway_fit(n, ybar, ssw)
B = (s2_h / n) / (s2_h / n + t2_h)
blup = mu_h + (1 - B) * (ybar - mu_h)
print(f"    REML：μ̂ = {mu_h:.2f}，σ̂ = {np.sqrt(s2_h):.2f}，τ̂ = {np.sqrt(t2_h):.2f}（真值 15、20、4）")
o = np.argsort(n)
print("    交易笔数最少的 3 个与最多的 3 个币：")
for j in list(o[:3]) + list(o[-3:]):
    print(f"      n={n[j]:>3d}  组均值 {ybar[j]:6.2f}  收缩因子 B={B[j]:.3f}  BLUP {blup[j]:6.2f}  真值 {th[j]:6.2f}")
sm = np.where(n < 30)[0]; top = sm[np.argmax(ybar[sm])]
print(f"    笔数 < 30 的 {len(sm)} 个币中组均值最高者：n={n[top]}，组均值 {ybar[top]:.2f}，BLUP {blup[top]:.2f}，真值 {th[top]:.2f}（赢家诅咒）")
mse = np.zeros(3); R2 = np.random.default_rng(11)
for r in range(500):
    n_, th_, yb_, ss_ = sim_coins(R2)
    m_, s2_, t2_, _ = oneway_fit(n_, yb_, ss_)
    B_ = (s2_ / n_) / (s2_ / n_ + t2_)
    mse += [np.mean((yb_ - th_) ** 2), np.mean((np.sum(n_ * yb_) / n_.sum() - th_) ** 2),
            np.mean((m_ + (1 - B_) * (yb_ - m_) - th_) ** 2)]
mse /= 500
print(f"    500 次模拟的平均 MSE（bp²）：不池化 {mse[0]:.2f}，完全池化 {mse[1]:.2f}，部分池化 {mse[2]:.2f}")

# ---------------------------------------------------------------
print("\n[2] 手算算例 1：3 个币种的 BLUP（σ² = 64，τ² = 16）")
n3 = np.array([2, 8, 50]); y3 = np.array([30.0, 18.0, 12.0]); s2, t2 = 64.0, 16.0
v = s2 / n3 + t2; w = 1 / v
mu_gls = np.sum(w * y3) / np.sum(w)
B3 = (s2 / n3) / v
print(f"    σ²/n_j = {s2 / n3}，Var(ȳ_j) = τ² + σ²/n_j = {v}")
print(f"    收缩因子 B_j = (σ²/n_j)/(τ²+σ²/n_j) = {B3}")
print(f"    GLS 总均值 μ̂ = Σw_jȳ_j/Σw_j = {np.sum(w * y3):.5f}/{np.sum(w):.5f} = {mu_gls:.4f}（简单平均 {y3.mean():.2f}，按笔数加权 {np.sum(n3 * y3) / n3.sum():.4f}）")
print(f"    BLUP μ̂ + (1-B_j)(ȳ_j - μ̂) = {mu_gls + (1 - B3) * (y3 - mu_gls)}")

# ---------------------------------------------------------------
print("\n[3] Henderson 混合模型方程 = GLS + BLUP = 岭回归（sklearn Ridge 对照）")
nj = np.array([3, 5, 2, 8, 4, 6]); Jg = len(nj); g = np.repeat(np.arange(Jg), nj); N = nj.sum()
x = rng.normal(0, 1, N); u = rng.normal(0, 1.5, Jg); yv = 2 + 0.7 * x + u[g] + rng.normal(0, 1, N)
X = np.c_[np.ones(N), x]; Z = np.eye(Jg)[g]; s2, t2 = 1.0, 1.5 ** 2
V = s2 * np.eye(N) + t2 * Z @ Z.T; Vi = np.linalg.inv(V)
b_gls = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ yv)
u_blup = t2 * Z.T @ Vi @ (yv - X @ b_gls)
C = np.block([[X.T @ X, X.T @ Z], [Z.T @ X, Z.T @ Z + (s2 / t2) * np.eye(Jg)]])
sol = np.linalg.solve(C, np.r_[X.T @ yv, Z.T @ yv])
print(f"    GLS β̂ = {b_gls}，MME β̂ = {sol[:2]}")
print(f"    BLUP û = τ²Zᵀ V⁻¹(y - Xβ̂) = {u_blup}")
print(f"    MME 与公式之差 max = {np.max(np.abs(sol[2:] - u_blup)):.2e}")
# 岭回归：对 û 加惩罚 λ = σ²/τ²，对 β 不加。先把 x 对组哑变量回归掉的部分保留：直接在 [x, Z] 上做，x 的系数不罚 → 用大尺度缩放近似「不罚」
scale = 1e4
rd = Ridge(alpha=s2 / t2, fit_intercept=True).fit(np.c_[x * scale, Z], yv)
u_r = rd.coef_[1:]
print(f"    Ridge(alpha=σ²/τ²={s2 / t2:.3f})：斜率 {rd.coef_[0] * scale:.6f}，组效应与 BLUP 之差 max = {np.max(np.abs(u_r - u_blup)):.2e}，截距之差 {abs(rd.intercept_ - b_gls[0]):.2e}")
# 截距不受罚时，MME 中截距那一行给出 Σ残差 = 0，组效应各行相加得 λΣû_j = Σ残差 = 0，所以两种解都自动满足 Σû_j = 0
print(f"    Σû_j：BLUP {u_blup.sum():.2e}，Ridge {u_r.sum():.2e}（截距不受罚 ⇒ 必然为 0）")

# ---------------------------------------------------------------
print("\n[4] 随机斜率：40 个山寨币对 BTC 的 β（日收益 %，历史长度不同），EM 算法求 ML")
def sim_betas(R, J=40, nmin=15, nmax=365, tb=0.3):
    nn = np.round(np.exp(R.uniform(np.log(nmin), np.log(nmax), J))).astype(int)
    Gt = np.array([[0.2 ** 2, 0.3 * 0.2 * tb], [0.3 * 0.2 * tb, tb ** 2]])
    U = R.multivariate_normal([0, 0], Gt, J)
    data = []
    for j in range(J):
        xx = R.normal(0, 3, nn[j]); yy = (0.0 + U[j, 0]) + (1.2 + U[j, 1]) * xx + R.normal(0, 4, nn[j])
        data.append((np.c_[np.ones(nn[j]), xx], yy))
    return nn, U, data
def lmm_ll(data, beta, G, s2):
    """边际对数似然：V_j = σ²I + X_j G X_jᵀ，用 Woodbury 恒等式只求 2×2 的逆。"""
    ll = 0.0; Gi = np.linalg.inv(G)
    for X, y in data:
        r = y - X @ beta; A = X.T @ X; b = X.T @ r; M = s2 * Gi + A
        logdet = len(y) * np.log(s2) + np.linalg.slogdet(np.eye(2) + G @ A / s2)[1]
        quad = (r @ r - b @ np.linalg.solve(M, b)) / s2
        ll += -0.5 * (logdet + quad + len(y) * np.log(2 * np.pi))
    return ll
def em_lmm(data, iters=2000, tol=1e-9):
    p = 2; XtX = [X.T @ X for X, _ in data]; Xty = [X.T @ y for X, y in data]; Nt = sum(len(y) for _, y in data)
    beta = np.linalg.solve(sum(XtX), sum(Xty)); G = np.eye(p); s2 = 1.0; llp = -np.inf
    for it in range(iters):
        Gi = np.linalg.inv(G); us, Cs = [], []
        for (X, y), A, b in zip(data, XtX, Xty):
            Cj = np.linalg.inv(A / s2 + Gi); us.append(Cj @ (b - A @ beta) / s2); Cs.append(Cj)
        beta = np.linalg.solve(sum(XtX), sum(b - A @ uj for A, b, uj in zip(XtX, Xty, us)))
        G = sum(np.outer(uj, uj) + Cj for uj, Cj in zip(us, Cs)) / len(data)
        s2 = sum(np.sum((y - X @ (beta + uj)) ** 2) + np.trace(A @ Cj) for (X, y), A, uj, Cj in zip(data, XtX, us, Cs)) / Nt
        ll = lmm_ll(data, beta, G, s2) if it % 20 == 0 or it == iters - 1 else None
        if ll is not None:
            if abs(ll - llp) < tol: break
            llp = ll
    return beta, G, s2, np.array(us), it + 1, llp
nn, U, data = sim_betas(rng)
beta_h, G_h, s2_h, us, its, ll_em = em_lmm(data)
b_ols = np.array([np.linalg.lstsq(X, y, rcond=None)[0] for X, y in data])
b_blup = beta_h + us
print(f"    EM {its} 次迭代：β̂ = {beta_h}（真值 [0, 1.2]），σ̂ = {np.sqrt(s2_h):.3f}（真值 4）")
print(f"    Ĝ：截距 sd {np.sqrt(G_h[0, 0]):.3f}（真值 0.2），斜率 sd {np.sqrt(G_h[1, 1]):.3f}（真值 0.3），相关 {G_h[0, 1] / np.sqrt(G_h[0, 0] * G_h[1, 1]):+.3f}（真值 +0.3）")
def negll(par):
    L = np.array([[np.exp(par[2]), 0], [par[3], np.exp(par[4])]]); Gm = L @ L.T; s2_ = np.exp(par[5])
    return -lmm_ll(data, par[:2], Gm + 1e-12 * np.eye(2), s2_)
L0 = np.linalg.cholesky(G_h + 1e-12 * np.eye(2))
res = optimize.minimize(negll, np.r_[0, 1, 0, 0, 0, np.log(10)], method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-7, "fatol": 1e-9})
print(f"    对照：直接用 Nelder–Mead 最大化边际似然：对数似然 {-res.fun:.4f}，EM {ll_em:.4f}；斜率 sd {np.hypot(res.x[3], np.exp(res.x[4])):.3f}")
true_b = 1.2 + U[:, 1]
print(f"    β 的 MSE：逐币 OLS {np.mean((b_ols[:, 1] - true_b) ** 2):.4f}，BLUP {np.mean((b_blup[:, 1] - true_b) ** 2):.4f}")
short = nn < 40
print(f"    历史 < 40 天的 {short.sum()} 个币：OLS MSE {np.mean((b_ols[short, 1] - true_b[short]) ** 2):.4f}，BLUP {np.mean((b_blup[short, 1] - true_b[short]) ** 2):.4f}")

# ---------------------------------------------------------------
print("\n[5] ML vs REML。手算算例 2：4 家交易所 × 3 天的滑点（bp）")
Y = np.array([[11, 12, 13], [14, 15, 16], [12, 13, 14], [15, 16, 17]], float); Jd, nd = Y.shape
gm = Y.mean(1); SSB = nd * np.sum((gm - Y.mean()) ** 2); SSW = np.sum((Y - gm[:, None]) ** 2)
MSB, MSW = SSB / (Jd - 1), SSW / (Jd * (nd - 1))
print(f"    组均值 {gm}，SSB = {SSB:.0f}，SSW = {SSW:.0f}，MSB = {MSB:.3f}，MSW = {MSW:.3f}")
print(f"    REML（= ANOVA 矩估计）：σ̂² = MSW = {MSW:.4f}，τ̂² = (MSB - MSW)/n = {(MSB - MSW) / nd:.4f}")
print(f"    ML：λ̂₂ = SSB/J = {SSB / Jd:.3f}，τ̂² = (SSB/J - MSW)/n = {(SSB / Jd - MSW) / nd:.4f}")
for reml in (True, False):
    m_, s2_, t2_, _ = oneway_fit(np.full(Jd, nd), gm, SSW, reml)
    print(f"      数值优化（{'REML' if reml else 'ML'}）：σ̂² = {s2_:.4f}，τ̂² = {t2_:.4f}")
print("    模拟（σ² = 1，τ² = 0.5，每组 n = 5，每个 J 各 20000 次）：")
for Jx in (3, 5, 10, 30):
    nx = 5; R5 = np.random.default_rng(100 + Jx)
    ssw_ = R5.chisquare(Jx * (nx - 1), 20000); ssb_ = (1 + nx * 0.5) * R5.chisquare(Jx - 1, 20000)
    msw_ = ssw_ / (Jx * (nx - 1))
    t_reml = np.maximum(0, (ssb_ / (Jx - 1) - msw_) / nx); t_ml = np.maximum(0, (ssb_ / Jx - msw_) / nx)
    print(f"      J={Jx:>2d}：E[τ̂²_REML] = {t_reml.mean():.3f}，E[τ̂²_ML] = {t_ml.mean():.3f}"
          f"（ML 未截断理论值 {0.5 - (1 + nx * 0.5) / (Jx * nx):.3f}）；P(τ̂²=0)：REML {np.mean(t_reml == 0):.3f}，ML {np.mean(t_ml == 0):.3f}")

# ---------------------------------------------------------------
print("\n[6] 方差分量的边界检验 H0: τ² = 0（REML 似然比，平衡数据有闭式）")
def lrt_bal(ssb, ssw, J, n):
    nu1, nu2 = J * (n - 1), J - 1
    msb, msw = ssb / nu2, ssw / nu1; l0 = (ssb + ssw) / (nu1 + nu2)
    return np.where(msb > msw, (nu1 + nu2) * np.log(l0) - nu1 * np.log(msw) - nu2 * np.log(msb), 0.0)
lr_ex = lrt_bal(SSB, SSW, Jd, nd)
print(f"    算例 2：LRT = {lr_ex:.4f}；朴素 χ²₁ p = {stats.chi2.sf(lr_ex, 1):.5f}，混合 ½χ²₀+½χ²₁ p = {0.5 * stats.chi2.sf(lr_ex, 1):.5f}，"
      f"精确 F = MSB/MSW = {MSB / MSW:.2f}，p = {stats.f.sf(MSB / MSW, Jd - 1, Jd * (nd - 1)):.5f}")
print("    H0 下（n = 5，每个 J 各 40000 次）：P(LRT=0) 与名义 5% 检验的实际拒绝率")
for Jx in (3, 5, 10, 30, 100):
    nx = 5; R6 = np.random.default_rng(200 + Jx)
    ssw_ = R6.chisquare(Jx * (nx - 1), 40000); ssb_ = R6.chisquare(Jx - 1, 40000)
    lr = lrt_bal(ssb_, ssw_, Jx, nx); F_ = (ssb_ / (Jx - 1)) / (ssw_ / (Jx * (nx - 1)))
    print(f"      J={Jx:>3d}：P(LRT=0) = {np.mean(lr == 0):.3f}（精确 P(F<1) = {stats.f.cdf(1, Jx - 1, Jx * (nx - 1)):.3f}）；"
          f"χ²₁ 临界 {np.mean(lr > 3.841):.4f}，混合临界 2.706 → {np.mean(lr > 2.706):.4f}，精确 F 检验 {np.mean(F_ > stats.f.ppf(0.95, Jx - 1, Jx * (nx - 1))):.4f}")
# LRT 在 F > 1 时是 F 的单调函数，所以「LRT > 2.706」⇔「F > f_c」，拒绝率可以精确算出（不用模拟）
def mix_size(Jx, nx, c=2.706):
    nu1, nu2 = Jx * (nx - 1), Jx - 1
    lr_of_F = lambda F: float(lrt_bal(F * nu2, nu1, Jx, nx))          # 取 SSW = nu1（MSW = 1），SSB = F·nu2
    fc = optimize.brentq(lambda F: lr_of_F(F) - c, 1 + 1e-9, 1e4)
    return stats.f.sf(fc, nu2, nu1)
print("    混合临界值 2.706 的精确检验水平（名义 5%）——取决于每组观测数 n：")
for nx in (2, 5, 20):
    print(f"      n={nx:>2d}：" + "，".join(f"J={Jx} {mix_size(Jx, nx):.4f}" for Jx in (3, 5, 10, 30)))

# ---------------------------------------------------------------
print("\n[7] GLMM：逻辑随机截距模型的 Laplace 近似")
expit = lambda z: 1 / (1 + np.exp(-z))
def h_fun(u, k, n, b0, tau):
    eta = b0 + u
    return k * eta - n * np.logaddexp(0, eta) - u ** 2 / (2 * tau ** 2) - 0.5 * np.log(2 * np.pi * tau ** 2)
def laplace(k, n, b0, tau, it=30):
    u = np.zeros_like(np.asarray(k, float))
    for _ in range(it):
        p = expit(b0 + u); g1 = k - n * p - u / tau ** 2; g2 = -n * p * (1 - p) - 1 / tau ** 2; u = u - g1 / g2
    p = expit(b0 + u); g2 = -n * p * (1 - p) - 1 / tau ** 2
    return h_fun(u, k, n, b0, tau) + 0.5 * np.log(2 * np.pi) - 0.5 * np.log(-g2), u, g2
gh_x, gh_w = np.polynomial.hermite.hermgauss(25)
def aghq(k, n, b0, tau):
    _, u, g2 = laplace(k, n, b0, tau); s = 1 / np.sqrt(-g2)
    uu = u[..., None] + np.sqrt(2) * s[..., None] * gh_x
    return np.log(np.sum(gh_w * np.exp(h_fun(uu, k[..., None], n[..., None] if np.ndim(n) else n, b0, tau) + gh_x ** 2), -1)) + np.log(np.sqrt(2) * s)
k4, n4, b04, tau4 = 3, 4, -1.0, 1.0
p0 = expit(b04); print(f"    算例 3：n = 4 次中 k = 3 次，β₀ = -1，τ = 1")
u_ = 0.0
for step in range(3):
    p = expit(b04 + u_); g1 = k4 - n4 * p - u_; g2 = -n4 * p * (1 - p) - 1
    print(f"      Newton 第 {step + 1} 步：u = {u_:.5f}，p = {p:.5f}，h' = {g1:.5f}，h'' = {g2:.5f}")
    u_ = u_ - g1 / g2
ll_lap, uh, g2h = laplace(np.array(3.0), 4, b04, tau4)
ex = integrate.quad(lambda uu: np.exp(h_fun(uu, 3, 4, b04, tau4)), -30, 30, epsabs=1e-14)[0]
print(f"      众数 û = {float(uh):.6f}，h''(û) = {float(g2h):.4f}；Laplace log L = {float(ll_lap):.5f}，数值积分 log L = {np.log(ex):.5f}，"
      f"相对误差 {np.exp(float(ll_lap)) / ex - 1:+.4f}")
for nn_ in (2, 4, 10, 40):
    kk = np.array(round(0.75 * nn_), float); e_ = integrate.quad(lambda uu: np.exp(h_fun(uu, kk, nn_, b04, tau4)), -40, 40, epsabs=1e-300, limit=200)[0]
    print(f"      n = {nn_:>2d}，k = {int(kk):>2d}：Laplace 的 L 相对误差 {np.exp(float(laplace(kk, nn_, b04, tau4)[0])) / e_ - 1:+.4f}")
print("    估计层面：J = 300 组，β₀ = -1，τ = 1.5，最大化 Laplace / 自适应 Gauss–Hermite（25 点）近似的边际似然（各 12 次）")
for nper in (2, 5, 30):
    est = {"Laplace": [], "AGHQ": []}
    R7 = np.random.default_rng(300 + nper)
    for r in range(12):
        uu = R7.normal(0, 1.5, 300); kk = R7.binomial(nper, expit(-1 + uu)).astype(float); nv = np.full(300, float(nper))
        for nm, fn in (("Laplace", lambda a, b: laplace(kk, nv, a, b)[0]), ("AGHQ", aghq)):
            f = (lambda th: -np.sum(laplace(kk, nv, th[0], np.exp(th[1]))[0])) if nm == "Laplace" else (lambda th: -np.sum(aghq(kk, nv, th[0], np.exp(th[1]))))
            est[nm].append(optimize.minimize(f, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7}).x)
    for nm in est:
        a = np.array(est[nm]); print(f"      每组 n = {nper:>2d}，{nm:<7s}：β̂₀ 均值 {a[:, 0].mean():+.3f}，τ̂ 均值 {np.exp(a[:, 1]).mean():.3f}（真值 -1、1.5）")
# 条件效应 vs 边际效应
for tau_ in (1.0, 1.5, 2.0):
    pa = lambda xx: integrate.quad(lambda uu: expit(1.0 * xx + uu) * stats.norm.pdf(uu, 0, tau_), -12 * tau_, 12 * tau_)[0]
    sl = (np.log(pa(0.01) / (1 - pa(0.01))) - np.log(pa(-0.01) / (1 - pa(-0.01)))) / 0.02
    pp = lambda xx: integrate.quad(lambda uu: stats.norm.cdf(1.0 * xx + uu) * stats.norm.pdf(uu, 0, tau_), -12 * tau_, 12 * tau_)[0]
    slp = (stats.norm.ppf(pp(0.01)) - stats.norm.ppf(pp(-0.01))) / 0.02
    print(f"    条件斜率 1、τ = {tau_}：logit 的边际斜率（x=0 处）{sl:.4f}，近似 1/√(1+0.346τ²) = {1 / np.sqrt(1 + 0.346 * tau_ ** 2):.4f}；"
          f"probit 的边际斜率 {slp:.4f}，精确 1/√(1+τ²) = {1 / np.sqrt(1 + tau_ ** 2):.4f}")

# ---------------------------------------------------------------
print("\n[8] 面板：交易所用户月度交易量（对数）对手续费折扣等级，固定效应 vs 随机效应与 Hausman 检验")
def panel_fit(y, x, Nn, T):
    xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    xw, yw = x - xm, y - ym
    b_fe = np.sum(xw * yw) / np.sum(xw ** 2); e_fe = yw - b_fe * xw
    s2e = np.sum(e_fe ** 2) / (Nn * (T - 1) - 1)
    Xb = np.c_[np.ones(Nn), xm[:, 0]]; cb = np.linalg.lstsq(Xb, ym[:, 0], rcond=None)[0]
    s2b = np.sum((ym[:, 0] - Xb @ cb) ** 2) / (Nn - 2); s2a = max(0.0, s2b - s2e / T)
    th = 1 - np.sqrt(s2e / (s2e + T * s2a))
    Xr = np.c_[np.full(Nn * T, 1 - th), (x - th * xm).ravel()]; yr = (y - th * ym).ravel()
    cr = np.linalg.lstsq(Xr, yr, rcond=None)[0]; V_re = s2e * np.linalg.inv(Xr.T @ Xr)[1, 1]
    V_fe = s2e / np.sum(xw ** 2)
    Xp = np.c_[np.ones(Nn * T), x.ravel()]; b_po = np.linalg.lstsq(Xp, y.ravel(), rcond=None)[0][1]
    H = (b_fe - cr[1]) ** 2 / (V_fe - V_re) if V_fe > V_re else np.nan
    # Mundlak：在随机效应模型里加入 x̄_i（用 pooled OLS + 按用户聚类的稳健 SE 做 Wald 检验）
    Xm = np.c_[np.ones(Nn * T), x.ravel(), np.repeat(xm[:, 0], T)]; cm = np.linalg.lstsq(Xm, y.ravel(), rcond=None)[0]
    em = (y.ravel() - Xm @ cm).reshape(Nn, T); XmR = Xm.reshape(Nn, T, 3)
    meat = sum(np.outer(XmR[i].T @ em[i], XmR[i].T @ em[i]) for i in range(Nn)); bread = np.linalg.inv(Xm.T @ Xm)
    Vm = bread @ meat @ bread * Nn / (Nn - 1)
    return dict(fe=b_fe, re=cr[1], po=b_po, se_fe=np.sqrt(V_fe), se_re=np.sqrt(V_re), th=th, H=H, s2e=s2e, s2a=s2a,
                mund=cm[1], mund_t=cm[2] / np.sqrt(Vm[2, 2]))
def sim_panel(R, Nn=200, T=5, gam=0.3, sa=1.0):
    a = R.normal(0, sa, Nn); x = gam * a[:, None] + R.normal(0, 1, (Nn, T)); y = 0.5 * x + a[:, None] + R.normal(0, 1, (Nn, T))
    return y, x
y8, x8 = sim_panel(rng)
f8 = panel_fit(y8, x8, 200, 5)
print(f"    一份数据（N=200 用户，T=5 个月，β=0.5，Corr(α_i, x_it) = {0.3 / np.sqrt(1.09):.3f}）：")
print(f"      合并 OLS {f8['po']:.4f}；随机效应 {f8['re']:.4f}（SE {f8['se_re']:.5f}，θ̂ = {f8['th']:.4f}）；固定效应 {f8['fe']:.4f}（SE {f8['se_fe']:.5f}）")
print(f"      Hausman H = ({f8['fe']:.4f} - {f8['re']:.4f})² / ({f8['se_fe']:.5f}² - {f8['se_re']:.5f}²) = {(f8['fe'] - f8['re']) ** 2:.6f} / {f8['se_fe'] ** 2 - f8['se_re'] ** 2:.6f} = {f8['H']:.2f}，p = {stats.chi2.sf(f8['H'], 1):.1e}")
print(f"      Mundlak：x_it 系数 {f8['mund']:.4f}（= 固定效应 {f8['fe']:.4f}），x̄_i 系数的稳健 t = {f8['mund_t']:.2f}")
print(f"    算例 4：σ_α² = 0.5，σ_ε² = 1，T = 4 时 θ = 1 - √(1/(1 + 4×0.5)) = {1 - np.sqrt(1 / 3):.4f}")
print("    500 次模拟（N=200，T=5）：")
for gam in (0.0, 0.1, 0.2, 0.3, 0.5):
    R8 = np.random.default_rng(int(800 + gam * 100)); rr = [panel_fit(*sim_panel(R8, gam=gam), 200, 5) for _ in range(500)]
    po = np.mean([r["po"] for r in rr]); re_ = np.mean([r["re"] for r in rr]); fe = np.mean([r["fe"] for r in rr])
    rej = np.mean([r["H"] > 3.841 for r in rr if np.isfinite(r["H"])]); rejm = np.mean([abs(r["mund_t"]) > 1.96 for r in rr])
    print(f"      γ={gam:.1f}（相关 {gam / np.sqrt(1 + gam ** 2):.3f}）：均值 合并 {po:.4f}，RE {re_:.4f}，FE {fe:.4f}；Hausman 拒绝率 {rej:.3f}，Mundlak 拒绝率 {rejm:.3f}")

# ---------------------------------------------------------------
print("\n[9] 聚类稳健标准误：组数 G 少时 95% 区间的覆盖率（每簇 20 个观测，x 与 ε 的簇内相关 0.5 / 0.3，各 500 次，bootstrap 299 次）")
def cluster_sim(R, G, m=20, rx=0.5, re_=0.3, B=299):
    gidx = np.repeat(np.arange(G), m)
    x = np.sqrt(rx) * R.normal(size=G)[gidx] + np.sqrt(1 - rx) * R.normal(size=G * m)
    e = np.sqrt(re_) * R.normal(size=G)[gidx] + np.sqrt(1 - re_) * R.normal(size=G * m)
    y = 1.0 + 0.0 * x + e
    X = np.c_[np.ones(G * m), x]; XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; r = y - X @ b
    s_iid = np.sqrt(np.sum(r ** 2) / (G * m - 2) * XtXi[1, 1])
    sc = np.zeros((G, 2)); np.add.at(sc, gidx, X * r[:, None])
    Vc = XtXi @ (sc.T @ sc) @ XtXi * G / (G - 1) * (G * m - 1) / (G * m - 2)
    t = b[1] / np.sqrt(Vc[1, 1])
    # 受约束的 wild cluster bootstrap（Rademacher）：在 H0: β=0 下的残差
    rt = y - y.mean(); st = np.zeros((G, 2)); np.add.at(st, gidx, X * rt[:, None])
    A = np.zeros((G, 2, 2)); np.add.at(A, gidx, X[:, :, None] * X[:, None, :])
    def wcb_p(W):
        db = (W @ st) @ XtXi.T                                        # β̂* - β̃，形状 (B, 2)
        scb = W[:, :, None] * st[None] - np.einsum("gij,bj->bgi", A, db)   # 每个簇的 Xᵀe*
        meat = np.einsum("bgi,bgj->bij", scb, scb)
        Vb = np.einsum("ij,bjk,kl->bil", XtXi, meat, XtXi) * G / (G - 1) * (G * m - 1) / (G * m - 2)
        tb = db[:, 1] / np.sqrt(Vb[:, 1, 1])
        # 全 +1 / 全 -1 的符号模式精确还原原样本的 t，只差浮点误差：比较时留一点容差，否则 p 值被低估
        return np.mean(np.abs(tb) >= abs(t) * (1 - 1e-10))
    p_rad = wcb_p(R.choice([-1.0, 1.0], size=(B, G)))                       # Rademacher：只有 2^G 种模式
    p_webb = wcb_p(R.choice(WEBB, size=(B, G)))                             # Webb 6 点：6^G 种模式
    return abs(b[1] / s_iid) > 1.96, abs(t) > 1.96, abs(t) > stats.t.ppf(0.975, G - 1), p_rad < 0.05, p_webb < 0.05
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
for G in (4, 5, 6, 8, 10, 20, 50):
    R9 = np.random.default_rng(900 + G); rj = np.array([cluster_sim(R9, G) for _ in range(500)])
    cov = 1 - rj.mean(0)
    print(f"      G={G:>2d}：iid SE {cov[0]:.3f}，CR1 + 正态 {cov[1]:.3f}，CR1 + t(G-1) {cov[2]:.3f}，WCB-Rademacher {cov[3]:.3f}，WCB-Webb {cov[4]:.3f}")
print(f"      Rademacher 权重下 p 值至少为 2/2^G：G=4 为 {2/2**4:.4f}，G=5 为 {2/2**5:.4f}，G=6 为 {2/2**6:.4f}——G≤5 时 5% 水平永远不拒绝")

# ---------------------------------------------------------------
print("\n[10] 组合：8 个新上线币种的平均滑点——经验贝叶斯（REML 代入）vs 全贝叶斯（网格积分）vs HMC")
nj10 = np.array([4, 6, 9, 14, 20, 30, 45, 60]); sj = 20 / np.sqrt(nj10); J10 = len(nj10)
# τ 的网格：0–30 密、30–100 疏；平坦先验在网格上等价于 Uniform(0, 100)，上限要远大于数据能支持的 τ
tgrid = np.r_[np.linspace(1e-3, 30, 400), np.arange(31, 101, 1.0)]
LDT = np.log(np.diff(tgrid, prepend=tgrid[0] - (tgrid[1] - tgrid[0])))   # 每个格点代表的区间长度（取对数）
def tau_post(y, s, prior="unif"):
    """flat μ 下 τ 的边际后验（Gelman BDA 5.4）；log p(τ|y) 也就是 REML 对数似然 + log p(τ)。"""
    V = s[None, :] ** 2 + tgrid[:, None] ** 2; w = 1 / V
    mu = np.sum(w * y, 1) / np.sum(w, 1); Vmu = 1 / np.sum(w, 1)
    lp = 0.5 * np.log(Vmu) - 0.5 * np.sum(np.log(V) + (y - mu[:, None]) ** 2 / V, 1)
    if prior == "hn": lp += stats.halfnorm.logpdf(tgrid, scale=5)
    if prior == "ig": lp += stats.invgamma.logpdf(tgrid ** 2, 0.001, scale=0.001) + np.log(2 * tgrid)
    return lp, mu, Vmu
def theta_cond(y, s, mu, Vmu):
    t2 = tgrid[:, None] ** 2; prec = 1 / s ** 2 + 1 / t2
    m = (y / s ** 2 + mu[:, None] / t2) / prec; v = 1 / prec + (1 / t2 / prec) ** 2 * Vmu[:, None]
    return m, v
def fb_interval(y, s, prior="unif", lev=0.9):
    lp, mu, Vmu = tau_post(y, s, prior); wt = np.exp(lp + LDT - (lp + LDT).max()); wt /= wt.sum()
    m, v = theta_cond(y, s, mu, Vmu); sd = np.sqrt(v)
    qs = []
    for a in ((1 - lev) / 2, (1 + lev) / 2):                      # 混合正态的分位数：对所有组同时二分
        lo, hi = np.full(len(y), -200.0), np.full(len(y), 200.0)
        for _ in range(45):
            mid = (lo + hi) / 2; F = np.sum(wt[:, None] * ndtr((mid - m) / sd), 0)
            lo, hi = np.where(F < a, mid, lo), np.where(F < a, hi, mid)
        qs.append((lo + hi) / 2)
    return np.c_[qs[0], qs[1]], tgrid[np.argmax(lp)], wt
def eb_interval(y, s, lev=0.9):
    lp, mu, Vmu = tau_post(y, s); k = np.argmax(lp); m, v = theta_cond(y, s, mu, Vmu)
    z = stats.norm.ppf((1 + lev) / 2); return np.c_[m[k] - z * np.sqrt(v[k]), m[k] + z * np.sqrt(v[k])], tgrid[k]
R10 = np.random.default_rng(1010)
th10 = R10.normal(15, 3, J10); y10 = R10.normal(th10, sj)
ebI, t_eb = eb_interval(y10, sj); fbI, _, wt = fb_interval(y10, sj)
print(f"    一份数据：组均值 {y10}；σ_j = {sj}")
print(f"    REML τ̂ = {t_eb:.3f}（= flat 先验下 τ 后验的众数）；全贝叶斯 τ 后验中位数 {tgrid[np.searchsorted(np.cumsum(wt), 0.5)]:.3f}，90% 区间 [{tgrid[np.searchsorted(np.cumsum(wt), 0.05)]:.3f}, {tgrid[np.searchsorted(np.cumsum(wt), 0.95)]:.3f}]")
print(f"    第 1 个币（n=4）：EB 90% 区间 [{ebI[0, 0]:.2f}, {ebI[0, 1]:.2f}]，全贝叶斯 [{fbI[0, 0]:.2f}, {fbI[0, 1]:.2f}]，真值 {th10[0]:.2f}")
for pr, nm in (("unif", "τ ~ 均匀"), ("hn", "τ ~ 半正态(0, 5)"), ("ig", "τ² ~ 逆伽马(0.001, 0.001)")):
    lp, _, _ = tau_post(y10, sj, pr); wt_ = np.exp(lp + LDT - (lp + LDT).max()); wt_ /= wt_.sum()
    print(f"      先验 {nm:<22s}：P(τ < 1 | y) = {wt_[tgrid < 1].sum():.3f}，τ 后验中位数 {tgrid[np.searchsorted(np.cumsum(wt_), 0.5)]:.3f}")
NC = 150
print(f"    覆盖率（真 τ = 3，σ_j 同上，每个 J 各 {NC} 次；J > 8 时重复使用这 8 个 σ_j）：")
for Jx in (4, 8, 16):
    sx = np.resize(sj, Jx); c_eb = c_fb = c_np = zero = 0; wid = np.zeros(2)
    R10b = np.random.default_rng(1100 + Jx)
    for r in range(NC):
        t_ = R10b.normal(15, 3, Jx); yy = R10b.normal(t_, sx)
        e_, te = eb_interval(yy, sx); f_, _, _ = fb_interval(yy, sx)
        c_eb += np.mean((e_[:, 0] <= t_) & (t_ <= e_[:, 1])); c_fb += np.mean((f_[:, 0] <= t_) & (t_ <= f_[:, 1]))
        c_np += np.mean(np.abs(yy - t_) <= 1.645 * sx); zero += te < 0.05; wid += [np.mean(e_[:, 1] - e_[:, 0]), np.mean(f_[:, 1] - f_[:, 0])]
    print(f"      J={Jx:>2d}：90% 区间覆盖率 EB {c_eb / NC:.3f}，全贝叶斯 {c_fb / NC:.3f}，不池化 {c_np / NC:.3f}；P(τ̂_REML≈0) = {zero / NC:.3f}；平均宽度 EB {wid[0] / NC:.2f}，FB {wid[1] / NC:.2f}")

def hmc(y, s, ncp, eps=0.2, L=12, iters=1500, warm=500, seed=0):
    Rh = np.random.default_rng(seed); Jy = len(y)
    def lp_grad(q):
        mu, lt, z = q[0], q[1], q[2:]; t = np.exp(lt)
        if ncp:
            th = mu + t * z; r = (y - th) / s ** 2
            lp = -0.5 * np.sum((y - th) ** 2 / s ** 2) - 0.5 * np.sum(z ** 2) + lt
            g = np.r_[np.sum(r), np.sum(r * t * z) + 1, r * t - z]
        else:
            d = z - mu
            lp = -0.5 * np.sum((y - z) ** 2 / s ** 2) - 0.5 * np.sum(d ** 2) / t ** 2 - Jy * lt + lt
            g = np.r_[np.sum(d) / t ** 2, np.sum(d ** 2) / t ** 2 - Jy + 1, (y - z) / s ** 2 - d / t ** 2]
        return lp, g
    q = np.r_[np.mean(y), np.log(3.0), np.zeros(Jy) if ncp else y.copy()]
    lp, g = lp_grad(q); out = []; div = 0; acc = 0
    for it in range(iters):
        e = eps * Rh.uniform(0.9, 1.1); p = Rh.normal(size=q.size); H0 = -lp + 0.5 * p @ p
        qn, pn, gn = q.copy(), p + 0.5 * e * g, g
        bad = False
        for l in range(L):
            qn = qn + e * pn; lpn, gn = lp_grad(qn)
            if not np.isfinite(lpn) or (-lpn + 0.5 * pn @ pn) - H0 > 1000: bad = True; break
            pn = pn + (e if l < L - 1 else 0.5 * e) * gn
        if bad:
            if it >= warm: div += 1
        else:
            H1 = -lpn + 0.5 * pn @ pn
            if np.log(Rh.uniform()) < H0 - H1: q, lp, g = qn, lpn, gn; acc += it >= warm
        if it >= warm: out.append(np.exp(q[1]))
    return np.array(out), div, acc / (iters - warm)
th_w = R10.normal(15, 0.5, J10); y_w = R10.normal(th_w, sj)      # 第二份数据：真 τ = 0.5，币种几乎没有差别
for nm, yy in (("数据 A（上面那份，真 τ = 3）", y10), ("数据 B（同样的 σ_j，真 τ = 0.5）", y_w)):
    lp, _, _ = tau_post(yy, sj); wt_ = np.exp(lp + LDT - (lp + LDT).max()); wt_ /= wt_.sum()
    print(f"    {nm}：REML τ̂ = {tgrid[np.argmax(lp)]:.3f}；网格精确 P(τ < 1) = {wt_[tgrid < 1].sum():.3f}，τ 的 5% 分位 {tgrid[np.searchsorted(np.cumsum(wt_), 0.05)]:.3f}")
    for ncp in (False, True):
        ch = [hmc(yy, sj, ncp, seed=10 + c) for c in range(4)]
        tt = np.concatenate([c[0] for c in ch]); lt = np.array([np.log(c[0]) for c in ch])
        W_ = lt.var(1, ddof=1).mean(); B_ = lt.shape[1] * lt.mean(1).var(ddof=1); rhat = np.sqrt(((lt.shape[1] - 1) / lt.shape[1] * W_ + B_ / lt.shape[1]) / W_)
        print(f"      HMC {'非中心化' if ncp else '中心化  '}（4 链 × 1000，ε=0.2，L=12）：发散 {sum(c[1] for c in ch):>3d} 次，接受率 {np.mean([c[2] for c in ch]):.2f}，log τ 的 R̂ = {rhat:.3f}，"
              f"P(τ < 1) = {np.mean(tt < 1):.3f}，5% 分位 {np.quantile(tt, 0.05):.3f}")
