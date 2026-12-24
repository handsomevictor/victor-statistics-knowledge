"""C09 缺失数据：三种缺失机制、完整案例分析的偏差、因子化似然、单一插补的问题、
多重插补与 Rubin 规则、EM 算法、MNAR 敏感性分析、陈旧价格与前值填充。

只用 numpy / scipy / sklearn。
数据：X = BTC 日收益（标准化，永远观测到），Y = 某山寨币日收益（标准化，可能缺失），
(X, Y) ~ 二元正态，均值 0、方差 1、相关 ρ = 0.7。缺失概率 P(R=0 | x, y) = expit(a − γ·z)，
z = 常数（MCAR）、x（MAR）或 y（MNAR）：值越低越容易缺失（「暴跌时小交易所宕机」）。
"""
import numpy as np
from scipy import stats, integrate, optimize
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression, BayesianRidge

rng = np.random.default_rng(9)
np.set_printoptions(precision=4, suppress=True)
RHO = 0.7
expit = lambda t: 1 / (1 + np.exp(-t))


def calib_a(rate, gamma):
    """求截距 a，使 E[expit(a − γZ)] = rate，Z ~ N(0,1)。"""
    f = lambda a: integrate.quad(lambda z: expit(a - gamma * z) * stats.norm.pdf(z), -10, 10)[0] - rate
    return optimize.brentq(f, -30, 30)


def gen(n, rng, mech="MAR", rate=0.4, gamma=1.5, a=None, reps=None):
    shape = (n,) if reps is None else (reps, n)
    x = rng.standard_normal(shape)
    y = RHO * x + np.sqrt(1 - RHO ** 2) * rng.standard_normal(shape)
    if mech == "MCAR":
        p = np.full(shape, rate)
    else:
        a = calib_a(rate, gamma) if a is None else a
        p = expit(a - gamma * (x if mech == "MAR" else y))
    obs = rng.uniform(size=shape) >= p          # R = 1：观测到
    return x, y, obs


def ols(x, y):
    xm, ym = x.mean(), y.mean()
    b = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)
    return ym - b * xm, b


# ---------------------------------------------------------------
print("[1] 手算例子 1：6 天数据，后两天（BTC 下跌日）山寨币收益缺失")
X1 = np.array([0., 1, 2, 3, -2, -1]); Y1 = np.array([0., 2, 2, 4, np.nan, np.nan]); o1 = ~np.isnan(Y1)
b0, b1 = ols(X1[o1], Y1[o1])
print(f"    完整案例：x̄_cc = {X1[o1].mean():.2f}，ȳ_cc = {Y1[o1].mean():.2f}，S_xx = {np.sum((X1[o1] - 1.5) ** 2):.2f}，"
      f"S_xy = {np.sum((X1[o1] - 1.5) * (Y1[o1] - 2)):.2f}，β̂₁ = {b1:.2f}，β̂₀ = {b0:.2f}")
yreg = np.where(o1, Y1, b0 + b1 * X1)
ymean = np.where(o1, Y1, Y1[o1].mean())
print(f"    x̄（全部 6 天）= {X1.mean():.2f}；因子化似然 / 回归估计：μ̂_Y = ȳ_cc + β̂₁(x̄ − x̄_cc) = {Y1[o1].mean() + b1 * (X1.mean() - X1[o1].mean()):.2f}")
print(f"    回归插补值：{yreg[~o1]}；插补后均值 {yreg.mean():.2f}")
print(f"    样本方差（ddof=1）：完整案例 {np.var(Y1[o1], ddof=1):.4f}，均值插补 {np.var(ymean, ddof=1):.4f}"
      f"（= (n_obs−1)/(n−1)·s² = {3 / 5 * np.var(Y1[o1], ddof=1):.4f}），回归插补 {np.var(yreg, ddof=1):.4f}")
rss = np.sum((Y1[o1] - b0 - b1 * X1[o1]) ** 2); s2yx = rss / o1.sum(); s2x = np.var(X1)
print(f"    MLE（除以 n）：σ̂²_x = {s2x:.4f}，σ̂²_y|x = RSS/n_cc = {rss:.2f}/4 = {s2yx:.4f}，"
      f"σ̂²_Y = σ̂²_y|x + β̂₁²σ̂²_x = {s2yx + b1 ** 2 * s2x:.4f}；回归插补的方差（除以 n）= {np.var(yreg):.4f}，"
      f"少了 σ̂²_y|x·n_mis/n = {s2yx * 2 / 6:.4f}")


def em_monotone(x, y, obs, iters=200, naive=False, tol=1e-12):
    """Y 部分缺失、X 完整的二元正态 EM。naive=True：只填条件均值、不加条件方差（迭代回归插补）。"""
    n = len(x); mx, sxx = x.mean(), x.var()
    my, syy, sxy = y[obs].mean(), y[obs].var(), np.cov(x[obs], y[obs], ddof=0)[0, 1]   # 初值：完整案例
    path = [(my, syy, sxy)]
    for t in range(iters):
        b = sxy / sxx; cv = syy - sxy ** 2 / sxx
        ey = np.where(obs, y, my + b * (x - mx))                          # E[y_i | x_i]
        ey2 = np.where(obs, y ** 2, ey ** 2 + (0 if naive else cv))      # E[y_i² | x_i]
        my_n = ey.mean(); syy_n = ey2.mean() - my_n ** 2; sxy_n = np.mean(x * ey) - mx * my_n
        path.append((my_n, syy_n, sxy_n))
        if max(abs(my_n - my), abs(syy_n - syy), abs(sxy_n - sxy)) < tol:
            my, syy, sxy = my_n, syy_n, sxy_n; break
        my, syy, sxy = my_n, syy_n, sxy_n
    return np.array(path)


Y1z = np.nan_to_num(Y1)
p = em_monotone(X1, Y1z, o1)
print(f"    EM（初值 = 完整案例）：第 1 步 μ_Y = {p[1, 0]:.4f}、σ_YY = {p[1, 1]:.4f}、σ_XY = {p[1, 2]:.4f}；{len(p) - 1} 步后收敛到 μ_Y = {p[-1, 0]:.4f}，σ_YY = {p[-1, 1]:.4f}")
pn = em_monotone(X1, Y1z, o1, naive=True)
print(f"    只填条件均值的「EM」收敛到 μ_Y = {pn[-1, 0]:.4f}，σ_YY = {pn[-1, 1]:.4f}（偏小）")

# ---------------------------------------------------------------
print("\n[2] 三种机制下完整案例分析的偏差（n = 500，缺失率 40%，γ = 1.5，2000 次重复；真值：均值 0、标准差 1、Y 对 X 的斜率 0.7、X 对 Y 的斜率 0.7）")
gamma, rate = 1.5, 0.4
a0 = calib_a(rate, gamma)
pi1 = lambda z: 1 - expit(a0 - gamma * z)                        # P(观测到 | z)
m_sel = integrate.quad(lambda z: z * pi1(z) * stats.norm.pdf(z), -10, 10)[0] / (1 - rate)   # E[Z | R=1]
print(f"    截距 a = {a0:.4f}；理论 E[Z | R=1] = {m_sel:.4f}")
for mech in ["MCAR", "MAR", "MNAR"]:
    x, y, o = gen(500, rng, mech, rate, gamma, reps=2000)
    nc = o.sum(1)
    ym = np.sum(y * o, 1) / nc; xm = np.sum(x * o, 1) / nc
    sy = np.sqrt(np.sum(((y - ym[:, None]) * o) ** 2, 1) / (nc - 1))
    cxy = np.sum((x - xm[:, None]) * (y - ym[:, None]) * o, 1)
    byx = cxy / np.sum(((x - xm[:, None]) * o) ** 2, 1); bxy = cxy / np.sum(((y - ym[:, None]) * o) ** 2, 1)
    # 回归估计（因子化似然的 MLE）：ȳ_cc + β̂(x̄ − x̄_cc)
    mreg = ym + byx * (x.mean(1) - xm)
    th = {"MCAR": 0.0, "MAR": RHO * m_sel, "MNAR": m_sel}[mech]
    print(f"    {mech:<4}：实际缺失率 {1 - o.mean():.3f}；CCA 均值偏差 {ym.mean():+.4f}（理论 {th:+.4f}），CCA 标准差 {sy.mean():.4f}，"
          f"Y~X 斜率 {byx.mean():.4f}，X~Y 斜率 {bxy.mean():.4f}，回归估计均值偏差 {mreg.mean():+.4f}")

# ---------------------------------------------------------------
print("\n[3] 单一插补（MAR，n = 200，缺失率 40%，2000 次重复）：把插补值当真实值时 μ_Y 的「95% 区间」覆盖率")
REPS, N = 2000, 200
res = {k: [] for k in ["完整案例", "均值插补", "回归插补", "随机回归插补"]}
for r in range(REPS):
    x, y, o = gen(N, rng, "MAR", rate, gamma, a=a0)
    b0_, b1_ = ols(x[o], y[o]); sres = np.sqrt(np.sum((y[o] - b0_ - b1_ * x[o]) ** 2) / (o.sum() - 2))
    comp = {"完整案例": y[o], "均值插补": np.where(o, y, y[o].mean()), "回归插补": np.where(o, y, b0_ + b1_ * x),
            "随机回归插补": np.where(o, y, b0_ + b1_ * x + sres * rng.standard_normal(N))}
    for k, v in comp.items():
        m, s = v.mean(), v.std(ddof=1); se = s / np.sqrt(len(v))
        xx = x[o] if k == "完整案例" else x
        res[k].append((m, s, np.corrcoef(xx, v)[0, 1], abs(m) <= 1.96 * se, 2 * 1.96 * se))
for k, v in res.items():
    v = np.array(v)
    print(f"    {k:<8}：μ̂ 均值 {v[:, 0].mean():+.4f}，σ̂ {v[:, 1].mean():.4f}，corr {v[:, 2].mean():.4f}，"
          f"覆盖率 {v[:, 3].mean():.3f}，区间平均宽度 {v[:, 4].mean():.4f}，μ̂ 的真实标准差 {v[:, 0].std():.4f}")


# ---------------------------------------------------------------
def mi_norm(x, y, o, m, rng, proper=True):
    """Y 缺失的正态线性模型多重插补（Rubin 1987 的贝叶斯回归抽样）。返回 m 份插补后的 y。"""
    Xc = np.column_stack([np.ones(o.sum()), x[o]]); yc = y[o]; nc = len(yc)
    XtXi = np.linalg.inv(Xc.T @ Xc); bh = XtXi @ Xc.T @ yc; rss = np.sum((yc - Xc @ bh) ** 2)
    L = np.linalg.cholesky(XtXi); out = []
    for _ in range(m):
        if proper:
            s2 = rss / rng.chisquare(nc - 2)                      # σ²* ~ RSS / χ²_{n_cc−2}
            b = bh + np.sqrt(s2) * L @ rng.standard_normal(2)      # β* ~ N(β̂, σ²*(XᵀX)⁻¹)
        else:
            s2, b = rss / (nc - 2), bh                             # 不抽参数：「不恰当」的插补
        out.append(np.where(o, y, b[0] + b[1] * x + np.sqrt(s2) * rng.standard_normal(len(x))))
    return out


def rubin(Q, U):
    Q, U = np.asarray(Q), np.asarray(U); m = len(Q)
    qb, ub, b = Q.mean(), U.mean(), Q.var(ddof=1)
    t = ub + (1 + 1 / m) * b; r = (1 + 1 / m) * b / ub
    nu = (m - 1) * (1 + 1 / r) ** 2 if b > 0 else np.inf
    return qb, ub, b, t, nu, (1 + 1 / m) * b / t


print("\n[4] 多重插补（同 [3] 的设定，1000 次重复）：Rubin 规则的覆盖率")
for proper in [True, False]:
    for m in [5, 20]:
        cov, wid, lam, est = [], [], [], []
        for r in range(1000):
            x, y, o = gen(N, rng, "MAR", rate, gamma, a=a0)
            Ys = mi_norm(x, y, o, m, rng, proper)
            qb, ub, b, t, nu, lm = rubin([v.mean() for v in Ys], [v.var(ddof=1) / N for v in Ys])
            h = stats.t.ppf(0.975, nu) * np.sqrt(t)
            cov.append(abs(qb) <= h); wid.append(2 * h); lam.append(lm); est.append(qb)
        print(f"    {'恰当' if proper else '不恰当（固定 β̂、σ̂）'} m={m:>2}：μ̂ 均值 {np.mean(est):+.4f}，覆盖率 {np.mean(cov):.3f}，"
              f"平均宽度 {np.mean(wid):.4f}，平均 λ̂ {np.mean(lam):.3f}，μ̂ 的真实标准差 {np.std(est):.4f}")
# 对照：IPW（sklearn 逻辑回归估计 P(R=1 | x)）
ipw = []
for r in range(1000):
    x, y, o = gen(N, rng, "MAR", rate, gamma, a=a0)
    ph = LogisticRegression(C=1e6).fit(x[:, None], o).predict_proba(x[:, None])[:, 1]
    w = o / ph; ipw.append(np.sum(w * np.nan_to_num(np.where(o, y, 0))) / np.sum(w))
print(f"    IPW（Hájek，倾向由 LogisticRegression 估计）：μ̂ 均值 {np.mean(ipw):+.4f}，标准差 {np.std(ipw):.4f}")

# ---------------------------------------------------------------
print("\n[5] 手算例子 2：Rubin 规则，m = 5")
Q = np.array([0.82, 0.75, 0.91, 0.70, 0.87]); U = np.array([0.040, 0.042, 0.038, 0.041, 0.039])
qb, ub, b, t, nu, lm = rubin(Q, U); tq = stats.t.ppf(0.975, nu)
print(f"    Q̄ = {qb:.4f}，Ū = {ub:.4f}，B = {b:.5f}，T = Ū + (1+1/m)B = {t:.5f}，√T = {np.sqrt(t):.4f}")
print(f"    r = (1+1/m)B/Ū = {(1 + 1 / 5) * b / ub:.4f}，ν = (m−1)(1+1/r)² = {nu:.1f}，λ = (1+1/m)B/T = {lm:.4f}")
print(f"    t_{{0.975, ν}} = {tq:.4f}，95% 区间 [{qb - tq * np.sqrt(t):.4f}, {qb + tq * np.sqrt(t):.4f}]；相对效率 (1+λ/m)⁻¹ = {1 / (1 + lm / 5):.4f}")
print(f"    只用第一份插补（单一插补）的区间：0.82 ± 1.96×√0.040 = [{0.82 - 1.96 * 0.2:.4f}, {0.82 + 1.96 * 0.2:.4f}]")

# ---------------------------------------------------------------
print("\n[6] 与 sklearn 对照（MAR，n = 2000，缺失率 40%）")
x, y, o = gen(2000, rng, "MAR", rate, gamma, a=a0)
D = np.column_stack([x, np.where(o, y, np.nan)])
mean_imp = SimpleImputer(strategy="mean").fit_transform(D)[:, 1]
print(f"    SimpleImputer(mean) 与手写均值插补的最大差 {np.max(np.abs(mean_imp - np.where(o, y, y[o].mean()))):.2e}")
Ys = mi_norm(x, y, o, 20, rng)
own = rubin([v.mean() for v in Ys], [v.var(ddof=1) / 2000 for v in Ys])
sk = []
for k in range(20):
    imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, random_state=k, max_iter=10).fit_transform(D)
    sk.append((imp[:, 1].mean(), imp[:, 1].var(ddof=1) / 2000))
skr = rubin(*zip(*sk))
print(f"    手写恰当 MI（m=20）：Q̄ = {own[0]:+.4f}，√T = {np.sqrt(own[3]):.4f}，λ̂ = {own[5]:.3f}")
print(f"    IterativeImputer(sample_posterior=True, m=20)：Q̄ = {skr[0]:+.4f}，√T = {np.sqrt(skr[3]):.4f}，λ̂ = {skr[5]:.3f}")
print(f"    完整数据（神谕）的 ȳ = {y.mean():+.4f}；完整案例 ȳ_cc = {y[o].mean():+.4f}")
cov_sk = []
for r in range(200):                                 # IterativeImputer 做 m = 5 的 MI，200 次重复（n = 200）的覆盖率
    x, y, o = gen(N, rng, "MAR", rate, gamma, a=a0); D = np.column_stack([x, np.where(o, y, np.nan)]); q, u = [], []
    for k in range(5):
        v = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, random_state=1000 * r + k).fit_transform(D)[:, 1]
        q.append(v.mean()); u.append(v.var(ddof=1) / N)
    rr = rubin(q, u); cov_sk.append(abs(rr[0]) <= stats.t.ppf(0.975, rr[4]) * np.sqrt(rr[3]))
print(f"    IterativeImputer m=5 在 [3] 的设定下 200 次重复的覆盖率 {np.mean(cov_sk):.3f}（每份插补用同一组回归系数，B 偏小）")

# ---------------------------------------------------------------
print("\n[7] EM：收敛到因子化似然的闭式 MLE；收敛速度随缺失比例变慢")
for rt in [0.2, 0.4, 0.6, 0.8]:
    x, y, o = gen(1000, rng, "MAR", rt, gamma)
    b0_, b1_ = ols(x[o], y[o]); s2yx_ = np.mean((y[o] - b0_ - b1_ * x[o]) ** 2)
    mu_cf = b0_ + b1_ * x.mean(); syy_cf = s2yx_ + b1_ ** 2 * x.var()
    pth = em_monotone(x, np.nan_to_num(np.where(o, y, 0)), o, iters=5000, tol=1e-13)
    d = np.abs(np.diff(pth[:, 0])); kk = min(20, len(d) // 2); ratio = d[kk] / d[kk - 1]
    pn = em_monotone(x, np.where(o, y, 0), o, iters=5000, naive=True, tol=1e-13)
    print(f"    缺失率 {1 - o.mean():.3f}：闭式 μ̂_Y = {mu_cf:+.5f}、σ̂²_Y = {syy_cf:.5f}；EM {len(pth) - 1} 步后 μ = {pth[-1, 0]:+.5f}、σ² = {pth[-1, 1]:.5f}；"
          f"相邻步长比 {ratio:.3f}；只填均值的迭代 σ² → {pn[-1, 1]:.5f}")


# 一般缺失模式（X、Y 都可能缺失）：EM vs scipy 直接最大化观测数据似然
def em_general(Z, iters=500):
    n = len(Z); M = ~np.isnan(Z); mu = np.nanmean(Z, 0); S = np.diag(np.nanvar(Z, 0)); ll = []
    for _ in range(iters):
        T1 = np.zeros(2); T2 = np.zeros((2, 2))
        for i in range(n):
            z = Z[i]; mo = M[i]
            if mo.all(): e = z.copy(); C = np.zeros((2, 2))
            elif not mo.any(): e = mu.copy(); C = S.copy()
            else:
                j, k = (0, 1) if mo[0] else (1, 0)          # j 观测，k 缺失
                e = z.copy(); e[k] = mu[k] + S[k, j] / S[j, j] * (z[j] - mu[j]); C = np.zeros((2, 2)); C[k, k] = S[k, k] - S[k, j] ** 2 / S[j, j]
            T1 += e; T2 += np.outer(e, e) + C
        mu = T1 / n; S = T2 / n - np.outer(mu, mu); ll.append(obs_ll(np.r_[mu, S[0, 0], S[1, 1], S[0, 1]], Z))
    return mu, S, ll


def obs_ll(th, Z):
    mu = th[:2]; S = np.array([[th[2], th[4]], [th[4], th[3]]])
    if th[2] <= 0 or th[3] <= 0 or np.linalg.det(S) <= 0: return -np.inf
    M = ~np.isnan(Z); l = 0.0
    bo = M.all(1); l += stats.multivariate_normal(mu, S).logpdf(Z[bo]).sum()
    for j in range(2):
        only = M[:, j] & ~M[:, 1 - j]; l += stats.norm(mu[j], np.sqrt(S[j, j])).logpdf(Z[only, j]).sum()
    return l


x, y, o = gen(300, rng, "MAR", 0.3, gamma)
ox = (rng.uniform(size=300) >= 0.25) | ~o                     # X 也有缺失（只在 Y 观测到的行），这里只比较两种最大化方法
Z = np.column_stack([np.where(ox, x, np.nan), np.where(o, y, np.nan)])
mu_e, S_e, ll = em_general(Z, 300)
opt = optimize.minimize(lambda th: -obs_ll(th, Z), np.r_[np.nanmean(Z, 0), np.nanvar(Z, 0), 0.0], method="Nelder-Mead",
                        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000, "maxfev": 40000})
print(f"    一般缺失模式（n=300，X 缺 {np.mean(~ox):.2f}、Y 缺 {np.mean(~o):.2f}）：EM μ = {mu_e}，Σ = [{S_e[0, 0]:.4f}, {S_e[0, 1]:.4f}; {S_e[1, 1]:.4f}]")
print(f"    scipy Nelder–Mead 直接最大化观测似然：μ = {opt.x[:2]}，Σ = [{opt.x[2]:.4f}, {opt.x[4]:.4f}; {opt.x[3]:.4f}]；"
      f"对数似然 EM {ll[-1]:.4f} vs NM {-opt.fun:.4f}；EM 对数似然单调不减：{bool(np.all(np.diff(ll) > -1e-9))}")

# ---------------------------------------------------------------
print("\n[8] MNAR（缺失依赖于 Y 本身，γ = 1.5，缺失率 40%，n = 500）：按 MAR 做的多重插补仍有偏；δ 调整的敏感性分析")
x, y, o = gen(500, rng, "MNAR", rate, gamma, a=a0)
Ys = mi_norm(x, y, o, 50, rng)
fm = 1 - o.mean()
base = rubin([v.mean() for v in Ys], [v.var(ddof=1) / 500 for v in Ys])
print(f"    真实 ȳ（含缺失值）= {y.mean():+.4f}；完整案例 {y[o].mean():+.4f}；MAR 多重插补 Q̄ = {base[0]:+.4f}，√T = {np.sqrt(base[3]):.4f}")
for dl in [0.0, -0.25, -0.5, -0.75, -1.0]:
    q = [np.where(o, v, v + dl).mean() for v in Ys]; u = [np.where(o, v, v + dl).var(ddof=1) / 500 for v in Ys]
    r_ = rubin(q, u); h = stats.t.ppf(0.975, r_[4]) * np.sqrt(r_[3])
    print(f"      δ = {dl:+.2f}：Q̄ = {r_[0]:+.4f}（= MAR 估计 + δ × 缺失比例 {base[0] + dl * fm:+.4f}），95% 区间 [{r_[0] - h:+.4f}, {r_[0] + h:+.4f}]")
print(f"    让估计回到真实均值所需的 δ ≈ (真值 − MAR 估计)/缺失比例 = {(y.mean() - base[0]) / fm:+.3f}；"
      f"真实的「缺失值 − MAR 预测」平均差 = {np.mean(y[~o] - np.mean([v[~o] for v in Ys], 0)):+.3f}")
big = gen(200000, rng, "MNAR", rate, gamma, a=a0)
bb0, bb1 = ols(big[0][big[2]], big[1][big[2]])
print(f"    大样本（n=200 000）：MAR 估计的极限 {bb0 + bb1 * big[0].mean():+.4f}，完整案例 {big[1][big[2]].mean():+.4f}，CCA 的 Y~X 斜率 {bb1:.4f}（真值 0.7）")

# ---------------------------------------------------------------
print("\n[9] 时间序列：小交易所宕机 → 陈旧价格（前值填充）与 β 估计（T = 1000，真 β = 0.7，500 次重复）")
def ts_sim(T, p, mech, rng):
    xb = rng.standard_normal(T); ya = 0.7 * xb + np.sqrt(1 - 0.49) * rng.standard_normal(T)
    if mech == "MCAR": miss = rng.uniform(size=T) < p
    else:
        s = np.abs(xb); w = np.exp(1.2 * s); miss = rng.uniform(size=T) < np.minimum(1, p * w / w.mean())
    miss[0] = False
    lp = np.cumsum(ya); lp_obs = lp.copy()
    for t in range(1, T):                              # 前值填充：价格停在上一个观测
        if miss[t]: lp_obs[t] = lp_obs[t - 1]
    r_locf = np.diff(lp_obs, prepend=0.0)
    return xb, ya, miss, r_locf
for mech in ["MCAR", "MAR"]:
    for p in [0.1, 0.3]:
        out = []
        for _ in range(500):
            xb, ya, miss, rl = ts_sim(1000, p, mech, rng)
            keep = ~miss
            keep2 = keep & np.r_[True, keep[:-1]]          # 当天和前一天都有价格：收益是真实的单日收益
            b_full = ols(xb, ya)[1]; b_cc = ols(xb[keep2], ya[keep2])[1]; b_locf = ols(xb, rl)[1]
            A = np.column_stack([np.ones(999), xb[1:], xb[:-1]]); cf = np.linalg.lstsq(A, rl[1:], rcond=None)[0]
            out.append((b_full, b_cc, b_locf, cf[1] + cf[2], ya.std(), ya[keep2].std(), rl.std(), np.mean(rl == 0)))
        v = np.array(out).mean(0)
        print(f"    {mech:<4} 宕机率 {p:.1f}：β 全数据 {v[0]:.3f}，删去受影响的日子 {v[1]:.3f}，前值填充 {v[2]:.3f}，前值填充 + Dimson（β_t + β_t−1）{v[3]:.3f}；"
              f"σ_Y 全数据 {v[4]:.3f}，删去 {v[5]:.3f}，前值填充 {v[6]:.3f}；零收益比例 {v[7]:.3f}")
