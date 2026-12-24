"""F10 影响函数与半参数效率：插件估计、影响函数手算、von Mises 展开与标准误、Bootstrap 对照、
效率界（缺失数据均值、ATE）、单步估计与 TMLE、Neyman 正交与交叉拟合、乘积速率条件。

只用 numpy / scipy / scikit-learn。收益单位：%（日收益），加密市场全年 365 天交易。
"""
import numpy as np
from scipy import stats
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

rng = np.random.default_rng(10)
np.set_printoptions(precision=4, suppress=True)
MU, SIG, ALPHA = 0.2, 4.0, 0.05            # 日均收益 0.2%，日波动 4%（年化约 76%），ES 水平 5%


def std_t(n, nu, r):
    """单位方差的 Student-t（nu > 2）。"""
    return r.standard_t(nu, n) * np.sqrt((nu - 2) / nu)


def t_tail(nu, a=ALPHA):
    """单位方差 t 分布的 a 分位数 q 与下尾均值 L = E[Z | Z <= q]。"""
    s = np.sqrt((nu - 2) / nu); ta = stats.t.ppf(a, nu)
    L = -(nu + ta ** 2) / (nu - 1) * stats.t.pdf(ta, nu) / a
    return s * ta, s * L


def sharpe(x): return x.mean() / x.std()
def es(x, a=ALPHA):
    """插件 ES = −(1/a)∫₀ᵃ F̂⁻¹(u)du（损失取正）：最小的 ⌊na⌋ 个全额计入，第 ⌊na⌋+1 个按零头计入。"""
    n = len(x); k = int(np.floor(n * a)); xs = np.sort(x)
    return -(xs[:k].sum() + (n * a - k) * xs[k]) / (n * a)
def if_sharpe(x):
    m, s = x.mean(), x.std(); z = (x - m) / s; sr = m / s
    return z - sr / 2 * (z ** 2 - 1)
def if_es(x, a=ALPHA):
    q = np.quantile(x, a); L = -es(x, a)
    return -((x - q) * (x <= q) / a + q - L)
def if_se(phi): return np.sqrt(np.mean(phi ** 2) / len(phi))

# ---------------------------------------------------------------
print("[1] 直觉：两年日收益（n=730，t5 尾部）上的夏普与 5% ES，标准误三种算法")
nu = 5; n = 730
x = MU + SIG * std_t(n, nu, rng)
sr, e5 = sharpe(x), es(x)
se_sr, se_es = if_se(if_sharpe(x)), if_se(if_es(x))
B = 2000; idx = rng.integers(0, n, (B, n)); xb = x[idx]
bs_sr = (xb.mean(1) / xb.std(1)).std(); bs_es = np.array([es(r) for r in xb]).std()
sp = stats.bootstrap((x,), sharpe, n_resamples=2000, method="percentile", random_state=1).standard_error
R = 3000; xs = MU + SIG * std_t(R * n, nu, rng).reshape(R, n)
mc_sr = (xs.mean(1) / xs.std(1)).std(); mc_es = np.array([es(r) for r in xs]).std()
print(f"    日夏普 {sr:.4f}（年化 {sr * np.sqrt(365):.3f}），5% ES = {e5:.3f}%")
print(f"    夏普标准误：影响函数 {se_sr:.4f}｜自写 bootstrap {bs_sr:.4f}｜scipy.stats.bootstrap {sp:.4f}｜蒙特卡洛真值 {mc_sr:.4f}")
print(f"    ES 标准误：  影响函数 {se_es:.4f}｜自写 bootstrap {bs_es:.4f}｜蒙特卡洛真值 {mc_es:.4f}")
print(f"    年化夏普的 95% 区间（影响函数）：{(sr - 1.96 * se_sr) * np.sqrt(365):.3f} 到 {(sr + 1.96 * se_sr) * np.sqrt(365):.3f}")

# ---------------------------------------------------------------
print("\n[2] 手算算例：正态 F（μ=0.2%，σ=4%），暴跌日 x=-10%")
xx = -10.0; z = (xx - MU) / SIG; SR = MU / SIG
print(f"    z = {z:.4f}；IF(均值) = {xx - MU:.2f}；IF(方差) = {(xx - MU) ** 2 - SIG ** 2:.2f}（%²）")
print(f"    IF(夏普) = z − SR/2·(z²−1) = {z - SR / 2 * (z ** 2 - 1):.5f}；n=365 时一天的冲击 ≈ IF/n = {(z - SR / 2 * (z ** 2 - 1)) / 365:.5f}（年化 {(z - SR / 2 * (z ** 2 - 1)) / 365 * np.sqrt(365):.4f}）")
za = stats.norm.ppf(ALPHA); q = MU + SIG * za; fq = stats.norm.pdf(za) / SIG
L = MU - SIG * stats.norm.pdf(za) / ALPHA
print(f"    5% 分位数 q = {q:.4f}%，f(q) = {fq:.6f}，ES = −L = {-L:.4f}%")
for xv in [-10.0, -7.0, -2.0]:
    ifq = (ALPHA - (xv <= q)) / fq; ifL = (xv - q) * (xv <= q) / ALPHA + q - L
    print(f"    x = {xv:+.0f}%：IF(5% 分位数) = {ifq:+.3f}，IF(ES) = −IF(L) = {-ifL:+.3f}")
Zg = np.linspace(-12, 12, 400001); w = stats.norm.pdf(Zg) * (Zg[1] - Zg[0])
ifL_z = (Zg - za) * (Zg <= za) / ALPHA + za - (-stats.norm.pdf(za) / ALPHA)
print(f"    渐近方差（σ=1）：分位数 α(1−α)/φ(z_α)² = {ALPHA * (1 - ALPHA) / stats.norm.pdf(za) ** 2:.4f}；ES E[IF²] = {np.sum(ifL_z ** 2 * w):.4f}")
rho = 0.5; u, v = 3.0, -3.0
print(f"    相关系数 ρ=0.5，坏报价点 (u,v)=(3,−3)：IF = uv − ρ(u²+v²)/2 = {u * v - rho * (u * u + v * v) / 2:.2f}；n=500 时 Δρ̂ ≈ {(u * v - rho * (u * u + v * v) / 2) / 500:.4f}")

# ---------------------------------------------------------------
print("\n[3] 经验影响函数（敏感度曲线）vs 理论：n−1 = 4999 个正态样本加入一点 x")
base = MU + SIG * rng.standard_normal(4999)
def sens(T, xv): return 5000 * (T(np.r_[base, xv]) - T(base))
for xv in [-10.0, -7.0, 5.0]:
    zz = (xv - MU) / SIG
    print(f"    x={xv:+.0f}：方差 {sens(np.var, xv):8.2f}（理论 {(xv - MU) ** 2 - SIG ** 2:8.2f}）｜夏普 {sens(sharpe, xv):+.4f}（理论 {zz - SR / 2 * (zz * zz - 1):+.4f}）"
          f"｜ES {sens(es, xv):+8.3f}（理论 {-((xv - q) * (xv <= q) / ALPHA + q - L):+8.3f}）")
g2 = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 4999)
r0 = np.corrcoef(g2.T)[0, 1]; r1 = np.corrcoef(np.r_[g2, [[u, v]]].T)[0, 1]
print(f"    相关系数：5000·(ρ̂ 加点后 − 加点前) = {5000 * (r1 - r0):.3f}（理论 −13.5）")

# ---------------------------------------------------------------
print("\n[4] von Mises 展开的余项：方差的插件估计 T(F̂)−T(F) = 平均 IF + 余项，余项 = −(x̄−μ)²")
for nn in [50, 500, 5000]:
    xs4 = rng.standard_normal((4000, nn))
    err = xs4.var(1) - 1; lin = np.mean(xs4 ** 2 - 1, 1); rem = err - lin
    print(f"    n={nn:5d}：sd(√n·误差) {np.sqrt(nn) * err.std():.4f}，sd(√n·线性项) {np.sqrt(nn) * lin.std():.4f}，"
          f"√n·余项均值 {np.sqrt(nn) * rem.mean():+.4f}（理论 −1/√n = {-1 / np.sqrt(nn):+.4f}），corr = {np.corrcoef(err, lin)[0, 1]:.5f}")

# ---------------------------------------------------------------
print("\n[5] 影响函数区间的覆盖率随尾部厚度（n=500，2000 次）：条件是 E[IF²] 有限")
for nu5 in [3, 4.5, 6, 30]:
    xs5 = MU + SIG * std_t(2000 * 500, nu5, rng).reshape(2000, 500)
    s = np.sqrt((nu5 - 2) / nu5); qz, Lz = t_tail(nu5)
    sr_true = MU / SIG; es_true = -(MU + SIG * Lz)
    cs = ce = cv = 0
    for r in xs5:
        a, b = sharpe(r), if_se(if_sharpe(r)); cs += abs(a - sr_true) <= 1.96 * b
        a, b = es(r), if_se(if_es(r)); ce += abs(a - es_true) <= 1.96 * b
        a, b = r.var(), if_se((r - r.mean()) ** 2 - r.var()); cv += abs(a - SIG ** 2) <= 1.96 * b
    print(f"    ν={nu5:>4}：方差覆盖 {cv / 2000:.3f}｜夏普覆盖 {cs / 2000:.3f}｜5% ES 覆盖 {ce / 2000:.3f}")

# ---------------------------------------------------------------
print("\n[6] 缺失数据下的均值：两种行情（X=0 平稳 70%，X=1 剧烈 30%），剧烈时 API 更容易断档")
p1, m0, m1, s0, s1 = 0.3, 2.0, 8.0, 1.0, 4.0
pi0, pi1 = 0.95, 0.5
psi = (1 - p1) * m0 + p1 * m1
bound = p1 * (1 - p1) * (m1 - m0) ** 2 + (1 - p1) * s0 ** 2 / pi0 + p1 * s1 ** 2 / pi1
v_ipw = (1 - p1) * (m0 ** 2 + s0 ** 2) / pi0 + p1 * (m1 ** 2 + s1 ** 2) / pi1 - psi ** 2
cc_lim = ((1 - p1) * pi0 * m0 + p1 * pi1 * m1) / ((1 - p1) * pi0 + p1 * pi1)
print(f"    ψ = E[Y] = {psi:.2f} bp；效率界 = Var(μ(X)) + E[σ²(X)/π(X)] = {p1 * (1 - p1) * (m1 - m0) ** 2:.2f} + {(1 - p1) * s0 ** 2 / pi0 + p1 * s1 ** 2 / pi1:.4f} = {bound:.4f}")
print(f"    无缺失时 Var(Y) = {p1 * (1 - p1) * (m1 - m0) ** 2 + (1 - p1) * s0 ** 2 + p1 * s1 ** 2:.2f}；已知 π 的 IPW（HT）n·Var = {v_ipw:.4f}；完整案例的极限 {cc_lim:.4f}")
n6, R6 = 1000, 4000
Xm = (rng.random((R6, n6)) < p1).astype(int)
Ym = np.where(Xm == 1, m1 + s1 * rng.standard_normal((R6, n6)), m0 + s0 * rng.standard_normal((R6, n6)))
Rm = rng.random((R6, n6)) < np.where(Xm == 1, pi1, pi0)
cc = np.array([Ym[r][Rm[r]].mean() for r in range(R6)])
ipw = np.mean(Rm * Ym / np.where(Xm == 1, pi1, pi0), 1)
def aipw2(X, Y, Rr):
    mu = np.array([Y[(X == k) & Rr].mean() for k in (0, 1)]); pih = np.array([Rr[X == k].mean() for k in (0, 1)])
    phi = mu[X] + Rr * (Y - mu[X]) / pih[X]; return phi.mean(), phi.std() / np.sqrt(len(Y))
aw = np.array([aipw2(Xm[r], Ym[r], Rm[r]) for r in range(R6)])
print(f"    {R6} 次模拟：完整案例均值 {cc.mean():.4f}（偏差 {cc.mean() - psi:+.4f}）；IPW n·Var = {n6 * ipw.var():.3f}；AIPW n·Var = {n6 * aw[:, 0].var():.3f}（界 {bound:.3f}）；"
      f"AIPW 区间覆盖 {np.mean(np.abs(aw[:, 0] - psi) <= 1.96 * aw[:, 1]):.3f}")

# ---------------------------------------------------------------
print("\n[7] ATE 的效率界 = AIPW（真 nuisance）的方差；返佣对用户 30 天成交额（对数）的效应")
def ate_world(n, r):
    X = r.standard_normal((n, 2)); e = expit(-0.3 + 0.9 * X[:, 0] - 0.5 * X[:, 1])
    T = (r.random(n) < e).astype(int)
    mu0 = 1 + X[:, 0] + 0.5 * X[:, 1] ** 2; tau = 0.4 + 0.3 * X[:, 0]; sd = 1 + 0.5 * (X[:, 0] > 0)
    Y = mu0 + T * tau + sd * r.standard_normal(n)
    return X, e, T, mu0, tau, sd, Y
X, e, T, mu0, tau, sd, Y = ate_world(2_000_000, rng)
b_ate = np.mean(sd ** 2 / e + sd ** 2 / (1 - e) + (tau - tau.mean()) ** 2)
print(f"    ATE = {tau.mean():.4f}；效率界 E[σ₁²/e + σ₀²/(1−e) + (τ(X)−ATE)²] = {b_ate:.3f}（蒙特卡洛积分，200 万点）")
est = []
for r_ in range(2000):
    X, e, T, mu0, tau, sd, Y = ate_world(1000, rng)
    a = np.mean(mu0 + tau - mu0 + T * (Y - mu0 - tau) / e - (1 - T) * (Y - mu0) / (1 - e))
    h = np.mean(T * Y / e - (1 - T) * Y / (1 - e)); est.append((a, h))
est = np.array(est)
print(f"    2000 次（n=1000，真 nuisance）：AIPW n·Var = {1000 * est[:, 0].var():.3f}；IPW n·Var = {1000 * est[:, 1].var():.3f}")

# ---------------------------------------------------------------
print("\n[8] 机器学习 nuisance：插件 / IPW / 单步（AIPW）/ TMLE，2 折交叉拟合，随机森林（60 次，n=1000）")
def miss_world(n, r):
    X = r.standard_normal((n, 4))
    Q = expit(-0.3 + 0.9 * X[:, 0] - 0.6 * X[:, 1] ** 2 + 0.5 * X[:, 0] * X[:, 2])
    pi = expit(0.6 + 1.0 * X[:, 0] - 0.7 * X[:, 1])
    Y = (r.random(n) < Q).astype(float); Rr = r.random(n) < pi
    return X, Y, Rr, Q, pi
psi8 = miss_world(2_000_000, rng)[3].mean()
def tmle_eps(Qh, H, Y):
    eps = 0.0
    for _ in range(50):
        p = expit(logit(Qh) + eps * H); g = np.sum(H * (Y - p)); hss = np.sum(H * H * p * (1 - p))
        st = g / hss; eps += st
        if abs(st) < 1e-10: break
    return eps
res8 = []
for r_ in range(60):
    X, Y, Rr, Q, pi = miss_world(1000, rng)
    fold = rng.permutation(1000) % 2; Qh = np.zeros(1000); ph = np.zeros(1000)
    for k in (0, 1):
        tr, te = fold != k, fold == k
        mq = RandomForestRegressor(40, min_samples_leaf=20, random_state=r_).fit(X[tr & Rr], Y[tr & Rr])
        mp = RandomForestClassifier(40, min_samples_leaf=20, random_state=r_).fit(X[tr], Rr[tr])
        Qh[te] = mq.predict(X[te]); ph[te] = mp.predict_proba(X[te])[:, 1]
    Qh = np.clip(Qh, 0.005, 0.995); ph = np.clip(ph, 0.05, 1)
    plug = Qh.mean(); ipw8 = np.mean(Rr * Y / ph)
    phi = Qh + Rr * (Y - Qh) / ph; one = phi.mean(); se1 = phi.std() / np.sqrt(1000)
    eps = tmle_eps(Qh[Rr], 1 / ph[Rr], Y[Rr]); Qs = expit(logit(Qh) + eps / ph); tm = Qs.mean()
    sc_before = np.mean(Rr * (Y - Qh) / ph); sc_after = np.mean(Rr * (Y - Qs) / ph)
    res8.append((plug, ipw8, one, tm, se1, sc_before, sc_after))
res8 = np.array(res8)
print(f"    真值 ψ = {psi8:.4f}")
for j, nm in enumerate(["插件（回归）", "IPW（估计的 π）", "单步 / AIPW", "TMLE"]):
    print(f"    {nm:<14}偏差 {res8[:, j].mean() - psi8:+.4f}  标准差 {res8[:, j].std():.4f}  |偏差|/标准差 = {abs(res8[:, j].mean() - psi8) / res8[:, j].std():.2f}")
print(f"    单步区间覆盖 {np.mean(np.abs(res8[:, 2] - psi8) <= 1.96 * res8[:, 4]):.3f}；TMLE（用同一 SE）覆盖 {np.mean(np.abs(res8[:, 3] - psi8) <= 1.96 * res8[:, 4]):.3f}")
print(f"    有效影响函数方程 Pₙφ：初始 Q̂ 下平均 |·| = {np.abs(res8[:, 5]).mean():.4f}，TMLE 更新后 {np.abs(res8[:, 6]).max():.1e}")

# ---------------------------------------------------------------
print("\n[9] 部分线性模型 Y = θD + g(X) + ε：非正交 vs 正交（不交叉拟合 / 交叉拟合），随机森林，θ = 0.5，60 次，n=1000")
def plr_world(n, r):
    X = r.standard_normal((n, 3))
    m = np.tanh(1.5 * X[:, 0]) + 0.5 * np.sin(2 * X[:, 1]); g = 1.2 * np.tanh(1.5 * X[:, 0]) + np.cos(2 * X[:, 1]) + 0.5 * X[:, 2] ** 2
    D = m + 0.7 * r.standard_normal(n); Y = 0.5 * D + g + r.standard_normal(n)
    return X, D, Y
def rf(Xa, ya, Xb, s, leaf): return RandomForestRegressor(40, min_samples_leaf=leaf, max_features=0.5, random_state=s).fit(Xa, ya).predict(Xb)
def orth(D, Y, mh, lh):
    vd = D - mh; th = np.sum(vd * (Y - lh)) / np.sum(vd * vd)
    psi_ = (Y - lh - th * vd) * vd; se = np.sqrt(np.mean(psi_ ** 2) / np.mean(vd * vd) ** 2 / len(D)); return th, se
res9 = []
for r_ in range(60):
    X, D, Y = plr_world(1000, rng); fold = rng.permutation(1000) % 2
    # 非正交：在一半数据上拟合 ĝ（学习 Y − θ̃D，θ̃ 用该半的正交估计），另一半上解 Σ D(Y − θD − ĝ) = 0
    a, b = fold == 0, fold == 1
    ma, la = rf(X[a], D[a], X[a], r_, 5), rf(X[a], Y[a], X[a], r_, 5)
    th0 = orth(D[a], Y[a], ma, la)[0]
    gh = rf(X[a], Y[a] - th0 * D[a], X[b], r_, 5)
    th_n = np.sum(D[b] * (Y[b] - gh)) / np.sum(D[b] ** 2)
    # 正交，不交叉拟合：全样本拟合、全样本代入（叶子 1：过拟合）
    th_in, se_in = orth(D, Y, rf(X, D, X, r_, 1), rf(X, Y, X, r_, 1))
    # 正交 + 2 折交叉拟合
    mh = np.zeros(1000); lh = np.zeros(1000)
    for k in (0, 1):
        tr, te = fold != k, fold == k
        mh[te] = rf(X[tr], D[tr], X[te], r_, 5); lh[te] = rf(X[tr], Y[tr], X[te], r_, 5)
    th_cf, se_cf = orth(D, Y, mh, lh)
    res9.append((th_n, th_in, se_in, th_cf, se_cf))
res9 = np.array(res9)
for j, nm in [(0, "非正交（样本分割）"), (1, "正交，不交叉拟合"), (3, "正交 + 交叉拟合")]:
    print(f"    {nm:<16}均值 {res9[:, j].mean():.4f}  偏差 {res9[:, j].mean() - 0.5:+.4f}  标准差 {res9[:, j].std():.4f}  偏差/标准差 {(res9[:, j].mean() - 0.5) / res9[:, j].std():+.2f}")
print(f"    区间覆盖：正交不交叉拟合 {np.mean(np.abs(res9[:, 1] - 0.5) <= 1.96 * res9[:, 2]):.3f}（SE 均值 {res9[:, 2].mean():.4f}）；"
      f"交叉拟合 {np.mean(np.abs(res9[:, 3] - 0.5) <= 1.96 * res9[:, 4]):.3f}（SE 均值 {res9[:, 4].mean():.4f}）")

# ---------------------------------------------------------------
print("\n[10] 乘积速率：人为给 nuisance 注入 c·n^(−a) 与 c·n^(−b) 的误差，AIPW 95% 区间的覆盖率（1000 次）")
def prod_cov(n, a, b, c=1.0, R=1000):
    X = rng.standard_normal((R, n)); pi = expit(0.5 + X); mu = np.sin(X) + X
    Y = mu + rng.standard_normal((R, n)); Rr = rng.random((R, n)) < pi
    muh = mu + c * n ** (-a); pih = expit(logit(pi) - c * n ** (-b))
    phi = muh + Rr * (Y - muh) / pih; est_ = phi.mean(1); se_ = phi.std(1) / np.sqrt(n)
    return np.mean(np.abs(est_ - 0) <= 1.96 * se_), np.mean(est_), np.mean(se_)
for a_, b_ in [(0.25, 0.25), (0.4, 0.2), (0.1, 0.1), (0.5, 0.0), (0.0, 0.5)]:
    row = []
    for nn in [500, 5000, 50000]:
        cv, m_, s_ = prod_cov(nn, a_, b_, R=400 if nn == 50000 else 1000); row.append(f"n={nn}: {cv:.3f}（偏差/SE {m_ / s_:+.2f}）")
    print(f"    a={a_:.2f}, b={b_:.2f}, a+b={a_ + b_:.2f}：" + "；".join(row))
