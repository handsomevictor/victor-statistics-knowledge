"""D07 资产定价实证与因子模型：CAPM 时间序列回归、排序组合与多因子 α、Fama–MacBeth 两步法与变量误差衰减、
White / Newey–West / 聚类标准误的检验水平、GRS 检验、因子动物园与多重检验、幸存者偏差。

只用 numpy / scipy / scikit-learn。数据全部是模拟的「加密资产面板」，收益为周度超额收益（小数，打印时换成 %）。
量级依据：加密市场指数年化波动约 60–80%（周波动 ≈ 70%/√52 ≈ 9%）；单个代币的特质波动远大于市场，周度 8–25%；
假设的市场风险溢价 0.5%/周（年化约 26%，夏普约 0.4）只是教学用的设定，不是历史估计。
"""
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(7)
np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------- 工具函数
def ols(y, X):
    """OLS：X 已含常数列。返回系数、残差、(X'X)^{-1}。"""
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    return b, y - X @ b, XtXi


def se_ols(e, X, XtXi):
    n, k = X.shape
    return np.sqrt(np.diag(XtXi) * (e @ e) / (n - k))


def se_white(e, X, XtXi):
    u = X * e[:, None]
    return np.sqrt(np.diag(XtXi @ (u.T @ u) @ XtXi))


def se_nw(e, X, XtXi, L):
    """Newey–West：Bartlett 权重 w_l = 1 − l/(L+1)；行按时间排序。"""
    u = X * e[:, None]
    S = u.T @ u
    for l in range(1, L + 1):
        G = u[l:].T @ u[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    return np.sqrt(np.diag(XtXi @ S @ XtXi))


def se_cluster(e, X, XtXi, g):
    """按 g 聚类的三明治；小样本修正 G/(G−1)。"""
    u = X * e[:, None]
    G = np.unique(g)
    sums = np.array([u[g == k].sum(0) for k in G])
    return np.sqrt(np.diag(XtXi @ (sums.T @ sums) @ XtXi) * len(G) / (len(G) - 1))


def nw_rule(T):
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def sim_panel(N, T, rng, mu_m=0.005, sd_m=0.09, mu_s=0.004, sd_s=0.04, alpha=None):
    """加密面板：r_it = α_i + β_i f_mt + b_i f_st + ε_it。
    z_i = 标准化的对数市值；b_i = −0.5 z_i（小币对「规模因子」暴露为正）；特质波动 12%·exp(−0.25 z_i)。"""
    z = rng.standard_normal(N)
    beta = np.clip(rng.normal(1.0, 0.35, N), 0.2, 2.2)
    b = -0.5 * z
    sig = 0.12 * np.exp(-0.25 * z)
    fm = rng.normal(mu_m, sd_m, T)
    fs = rng.normal(mu_s, sd_s, T)
    a = np.zeros(N) if alpha is None else alpha
    R = a + np.outer(fm, beta) + np.outer(fs, b) + rng.standard_normal((T, N)) * sig
    return dict(R=R, fm=fm, fs=fs, z=z, beta=beta, b=b, sig=sig)


# ---------------------------------------------------------------- [1]
print("[1] 手算算例 1：5 周的 CAPM 回归（单位：%/周）")
m = np.array([2.0, -3.0, 5.0, -1.0, 4.0])      # 市场超额收益
r = np.array([3.0, -5.0, 9.0, 0.0, 5.0])       # 代币超额收益
dm, dr = m - m.mean(), r - r.mean()
beta1 = (dm @ dr) / (dm @ dm)
alpha1 = r.mean() - beta1 * m.mean()
e1 = r - alpha1 - beta1 * m
s2 = e1 @ e1 / 3
se_b = np.sqrt(s2 / (dm @ dm)); se_a = np.sqrt(s2 * (1 / 5 + m.mean() ** 2 / (dm @ dm)))
print(f"    均值 m̄ = {m.mean():.2f}, r̄ = {r.mean():.2f}；Σ(m−m̄)(r−r̄) = {dm @ dr:.2f}，Σ(m−m̄)² = {dm @ dm:.2f}")
print(f"    β̂ = {beta1:.4f}，α̂ = r̄ − β̂ m̄ = {alpha1:.4f}")
print(f"    残差 {e1}，SSR = {e1 @ e1:.4f}，s² = SSR/(5−2) = {s2:.4f}")
print(f"    SE(β̂) = {se_b:.4f}，SE(α̂) = {se_a:.4f}，t(α̂) = {alpha1 / se_a:.3f}，双侧 p = {2 * stats.t.sf(abs(alpha1 / se_a), 3):.3f}")
lr = LinearRegression().fit(m[:, None], r)
print(f"    sklearn 对照：β̂ = {lr.coef_[0]:.4f}，α̂ = {lr.intercept_:.4f}")

# ---------------------------------------------------------------- [2]
rng = np.random.default_rng(702)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[2] 模拟面板：100 个代币 × 260 周；逐个做 CAPM 时间序列回归（所有真实 α = 0）")
N, T = 100, 260
P = sim_panel(N, T, rng)
X = np.c_[np.ones(T), P["fm"]]
ab = np.array([ols(P["R"][:, i], X)[0] for i in range(N)])
tA = np.array([(lambda b, e, Xi: b[0] / se_ols(e, X, Xi)[0])(*ols(P["R"][:, i], X)) for i in range(N)])
print(f"    β̂ 与真实 β 的相关 {np.corrcoef(ab[:, 1], P['beta'])[0, 1]:.3f}；β̂ − β 的标准差 {np.std(ab[:, 1] - P['beta']):.3f}")
print(f"    |t(α̂)| > 1.96 的代币：{np.sum(np.abs(tA) > 1.96)} / {N}（CAPM α 不为 0 只因遗漏了规模因子：α_i = b_i·μ_s）")
print(f"    检测 α：特质波动 12%/周，若真实 α = 0.5%/周，T = 260 周时 t 的期望 ≈ {0.005 / (0.12 / np.sqrt(260)):.2f}；"
      f"要让期望 t = 2 需要 T ≈ {(2 * 0.12 / 0.005) ** 2:.0f} 周（≈ {(2 * 0.12 / 0.005) ** 2 / 52:.0f} 年）")
btc = P["fm"] + rng.normal(0, 0.03, T)        # BTC = 市场指数 + BTC 特有成分（相关 ≈ 0.95）
Xb = np.c_[np.ones(T), btc]
bb = np.array([ols(P["R"][:, i], Xb)[0] for i in range(N)])
print(f"    以 BTC 为市场代理：corr(BTC, 指数) = {np.corrcoef(btc, P['fm'])[0, 1]:.3f}；"
      f"平均 β̂_BTC / β̂_指数 = {bb[:, 1].mean() / ab[:, 1].mean():.3f}（理论 Var(f)/(Var(f)+Var(η)) = {0.09**2 / (0.09**2 + 0.03**2):.3f}）")

# ---------------------------------------------------------------- [3]
rng = np.random.default_rng(703)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[3] 按规模排序的五分位组合（等权）：平均收益、CAPM α 与「市场 + 规模」两因子 α")
order = np.argsort(P["z"])                      # 由小到大
groups = np.array_split(order, 5)
Rp = np.column_stack([P["R"][:, g].mean(1) for g in groups])
k30 = int(0.3 * N)
smb = P["R"][:, order[:k30]].mean(1) - P["R"][:, order[-k30:]].mean(1)   # 自建规模因子：最小 30% − 最大 30%
X2 = np.c_[np.ones(T), P["fm"], smb]
print("    组合     平均(%)   CAPM α(%)   t      两因子 α(%)   t")
resC, resF = [], []
for j in range(5):
    b, e, Xi = ols(Rp[:, j], X); s = se_ols(e, X, Xi); resC.append(e)
    b2, e2, Xi2 = ols(Rp[:, j], X2); s2_ = se_ols(e2, X2, Xi2); resF.append(e2)
    print(f"    Q{j + 1}{'(小)' if j == 0 else '(大)' if j == 4 else '    '}  {Rp[:, j].mean() * 100:6.3f}   {b[0] * 100:7.3f}   {b[0] / s[0]:5.2f}      {b2[0] * 100:7.3f}    {b2[0] / s2_[0]:5.2f}")
hl = Rp[:, 0] - Rp[:, 4]
print(f"    小 − 大：平均 {hl.mean() * 100:.3f}%/周，t = {hl.mean() / (hl.std(ddof=1) / np.sqrt(T)):.2f}；真实期望差 {(P['b'][groups[0]].mean() - P['b'][groups[4]].mean()) * 0.4:.3f}%/周")


def grs(Ra, F):
    """GRS (1989)：Ra 为 T×N 测试资产，F 为 T×K 因子；返回统计量、p 值、α̂。"""
    T_, N_ = Ra.shape; K = F.shape[1]
    Xg = np.c_[np.ones(T_), F]
    B = np.linalg.lstsq(Xg, Ra, rcond=None)[0]
    E = Ra - Xg @ B
    Sig = E.T @ E / T_                                     # 残差协方差（MLE，除以 T）
    mu = F.mean(0); Om = np.atleast_2d(np.cov(F.T, bias=True))
    a = B[0]
    J = (T_ - N_ - K) / N_ * (a @ np.linalg.solve(Sig, a)) / (1 + mu @ np.linalg.solve(Om, mu))
    return J, stats.f.sf(J, N_, T_ - N_ - K), a


for nm, F in [("CAPM", P["fm"][:, None]), ("两因子", np.c_[P["fm"], smb])]:
    J, p, _ = grs(Rp, F)
    print(f"    GRS（5 个规模组合，{nm}）：J = {J:.3f}，F({5}, {T - 5 - F.shape[1]}) 的 p = {p:.4f}")

# ---------------------------------------------------------------- [4]
rng = np.random.default_rng(704)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[4] Fama–MacBeth 两步法")
print("    手算算例 2：3 个代币（β̂ = 0.5, 1.0, 1.5），3 周，每周做横截面回归 r_i = γ0 + λ β̂_i")
bh = np.array([0.5, 1.0, 1.5])
Rex = np.array([[2.0, 3.0, 5.0], [-4.0, -5.0, -6.0], [1.0, 3.0, 2.0]])
lam_t = np.array([np.polyfit(bh, Rex[t], 1) for t in range(3)])   # [斜率, 截距]
print(f"    每周 λ̂_t = {lam_t[:, 0]}，γ̂0_t = {lam_t[:, 1]}")
lm, ls = lam_t[:, 0].mean(), lam_t[:, 0].std(ddof=1)
print(f"    λ̂ = {lm:.4f}，s(λ̂_t) = {ls:.4f}，SE = s/√3 = {ls / np.sqrt(3):.4f}，t = {lm / (ls / np.sqrt(3)):.3f}")
# 模拟：前 104 周估计 β，后 156 周做横截面回归
T1, T2 = 104, 156
X1 = np.c_[np.ones(T1), P["fm"][:T1]]
bhat = np.array([ols(P["R"][:T1, i], X1)[0][1] for i in range(N)])
Z = np.c_[np.ones(N), bhat, P["z"]]
G = np.array([np.linalg.lstsq(Z, P["R"][T1 + t], rcond=None)[0] for t in range(T2)])
gm = G.mean(0); gs = G.std(0, ddof=1) / np.sqrt(T2)
print(f"    模拟（β̂ 用前 {T1} 周，横截面回归用后 {T2} 周；回归量：常数、β̂、规模 z）")
for j, nm in enumerate(["截距 γ0", "β 溢价 λ", "规模 z 的溢价"]):
    print(f"      {nm}：均值 {gm[j] * 100:+.3f}%/周，FM SE {gs[j] * 100:.3f}，t = {gm[j] / gs[j]:+.2f}")
print(f"      对照：同期市场因子的实现均值 f̄_m = {P['fm'][T1:].mean() * 100:.3f}%/周；规模溢价的真值 −0.5·μ_s = {-0.5 * 0.4:.2f}%/周")
yy = P["R"][T1:].ravel(); ZZ = np.tile(Z, (T2, 1))
bp, ep, XiP = ols(yy, ZZ)
sp = se_ols(ep, ZZ, XiP)
print(f"      混合 OLS（把 {T2}×{N} 个观测当独立）：λ̂ = {bp[1] * 100:.3f}，OLS SE {sp[1] * 100:.3f}（FM SE 的 {sp[1] / gs[1]:.2f} 倍）")
print(f"      固定回归量时：FM 均值 = 平均收益对 Z 的横截面回归 → 差 {np.abs(np.linalg.lstsq(Z, P['R'][T1:].mean(0), rcond=None)[0] - gm).max():.1e}")
c_sh = (gm[1] ** 2) / P["fm"][T1:].var()
print(f"      Shanken 修正因子 1 + λ̂²/σ̂²_f = {1 + c_sh:.4f}（周度夏普很小，修正可以忽略；主要问题是衰减偏差，见 [5]）")

# ---------------------------------------------------------------- [5]
rng = np.random.default_rng(705)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[5] 变量误差（EIV）：第一步 β̂ 的噪声让第二步溢价向 0 衰减")
print("    κ̂ = 每周「用 β̂ 的斜率」对「用真实 β 的斜率」回归的系数（156 周，每个 T1 重复 40 次取平均）")
print("    T1    κ 理论   κ̂ 模拟")
for T1_ in [13, 26, 52, 104, 208]:
    ks, kt = [], []
    for rep in range(40):
        Q = sim_panel(N, T1_ + T2, rng, mu_s=0.0, sd_s=0.0001)
        Xq = np.c_[np.ones(T1_), Q["fm"][:T1_]]
        bq = np.linalg.lstsq(Xq, Q["R"][:T1_], rcond=None)[0][1]
        Rt = Q["R"][T1_:]
        sl_hat = (Rt @ (bq - bq.mean())) / ((bq - bq.mean()) @ (bq - bq.mean()))
        bt = Q["beta"]
        sl_true = (Rt @ (bt - bt.mean())) / ((bt - bt.mean()) @ (bt - bt.mean()))
        ks.append((sl_hat @ sl_true) / (sl_true @ sl_true))
        vu = np.mean(Q["sig"] ** 2) / (T1_ * Q["fm"][:T1_].var())
        kt.append(bt.var() / (bt.var() + vu))
    print(f"    {T1_:<4}  {np.mean(kt):.3f}    {np.mean(ks):.3f}")

# ---------------------------------------------------------------- [6]
rng = np.random.default_rng(706)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[6] Newey–West")
print("    手算算例 3：某多空组合 5 周收益（%）u = 3, 2, 0, −1, 1，检验均值是否为 0")
u = np.array([3.0, 2.0, 0.0, -1.0, 1.0]); d = u - u.mean(); Tn = len(u)
g0 = d @ d / Tn; g1 = d[1:] @ d[:-1] / Tn
S1 = g0 + 2 * (1 - 1 / 2) * g1
print(f"    ū = {u.mean():.2f}；γ̂0 = {g0:.4f}，γ̂1 = {g1:.4f}；L = 1 时 w1 = 0.5，Ŝ = γ̂0 + 2·w1·γ̂1 = {S1:.4f}")
print(f"    Var(ū) = Ŝ/T = {S1 / Tn:.4f}，SE = {np.sqrt(S1 / Tn):.4f}（忽略自相关：√(γ̂0/T) = {np.sqrt(g0 / Tn):.4f}）")
Xc = np.ones((Tn, 1)); bc, ec, Xic = ols(u, Xc)
print(f"    回归形式（只有常数项）：NW(L=1) SE = {se_nw(ec, Xc, Xic, 1)[0]:.4f}，White SE = {se_white(ec, Xc, Xic)[0]:.4f}")
print(f"    带宽经验规则 L = ⌊4(T/100)^(2/9)⌋：T = 52 → {nw_rule(52)}，156 → {nw_rule(156)}，260 → {nw_rule(260)}，520 → {nw_rule(520)}")
print("    检验水平（名义 5%）：y_t = 0·x_t + ε_t，x 与 ε 都是 AR(1)（系数 ρ），T = 156，2000 次")
print("    ρ      OLS     White   NW(L=4)  NW(L=12)  理论方差膨胀 (1+ρ²)/(1−ρ²)")
Tm = 156
for rho in [0.0, 0.5, 0.9]:
    rej = np.zeros(4)
    for rep in range(2000):
        x = np.zeros(Tm); eps = np.zeros(Tm)
        zx, ze = rng.standard_normal(Tm), rng.standard_normal(Tm)
        x[0], eps[0] = zx[0] / np.sqrt(1 - rho ** 2 + 1e-12), ze[0] / np.sqrt(1 - rho ** 2 + 1e-12)
        for t in range(1, Tm):
            x[t] = rho * x[t - 1] + zx[t]; eps[t] = rho * eps[t - 1] + ze[t]
        Xr = np.c_[np.ones(Tm), x]; b, e, Xi = ols(eps, Xr)
        for k, s in enumerate([se_ols(e, Xr, Xi), se_white(e, Xr, Xi), se_nw(e, Xr, Xi, 4), se_nw(e, Xr, Xi, 12)]):
            rej[k] += abs(b[1] / s[1]) > 1.96
    print(f"    {rho:.1f}   " + "   ".join(f"{v / 2000:.3f}" for v in rej) + f"     {(1 + rho ** 2) / (1 - rho ** 2):.2f}")

# ---------------------------------------------------------------- [7]
rng = np.random.default_rng(707)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[7] 面板中的聚类标准误：y_it = 0·x_it + ε_it，x 与 ε 都含资产效应（占比 a）与时间效应（占比c），N = T = 50，500 次")
Np, Tp = 50, 50
gi = np.repeat(np.arange(Np), Tp); gt = np.tile(np.arange(Tp), Np)


def comp(a, c, rng):
    return (np.sqrt(a) * np.repeat(rng.standard_normal(Np), Tp) + np.sqrt(c) * np.tile(rng.standard_normal(Tp), Np)
            + np.sqrt(1 - a - c) * rng.standard_normal(Np * Tp))


print("    (a, c)        OLS    White  按资产  按时间  双向   Fama–MacBeth   Moulton 因子 1+(T−1)a²")
for a, c in [(0.0, 0.0), (0.25, 0.0), (0.0, 0.25), (0.25, 0.25)]:
    rej = np.zeros(6)
    for rep in range(500):
        x = comp(a, c, rng); y = comp(a, c, rng)
        Xr = np.c_[np.ones(Np * Tp), x]; b, e, Xi = ols(y, Xr)
        v_i = se_cluster(e, Xr, Xi, gi)[1] ** 2; v_t = se_cluster(e, Xr, Xi, gt)[1] ** 2
        v_w = se_white(e, Xr, Xi)[1] ** 2
        v_2 = v_i + v_t - v_w
        if v_2 <= 0: v_2 = max(v_i, v_t)
        sl = np.array([np.polyfit(x[gt == t], y[gt == t], 1)[0] for t in range(Tp)])
        ses = [se_ols(e, Xr, Xi)[1], np.sqrt(v_w), np.sqrt(v_i), np.sqrt(v_t), np.sqrt(v_2)]
        for k, s in enumerate(ses):
            rej[k] += abs(b[1] / s) > 1.96
        rej[5] += abs(sl.mean() / (sl.std(ddof=1) / np.sqrt(Tp))) > 1.96
    print(f"    ({a:.2f}, {c:.2f})  " + "  ".join(f"{v / 500:.3f}" for v in rej) + f"        {1 + (Tp - 1) * a * a:.2f}")

# ---------------------------------------------------------------- [8]
rng = np.random.default_rng(708)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[8] GRS 检验在 H0（所有 α = 0）下的分布：K = 1，10000 次")
for Ng, Tg in [(10, 60), (25, 60), (25, 260)]:
    Js, Ws = [], []
    for rep in range(10000):
        f = rng.normal(0.005, 0.09, Tg)
        be = rng.normal(1.0, 0.35, Ng); sg = rng.uniform(0.08, 0.2, Ng)
        Ra = np.outer(f, be) + rng.standard_normal((Tg, Ng)) * sg
        J, p, a_ = grs(Ra, f[:, None])
        Js.append(J); Ws.append(J * Ng / (Tg - Ng - 1) * Tg)   # 渐近 Wald：T·α'Σ⁻¹α/(1+SR²) ~ χ²_N
    Js, Ws = np.array(Js), np.array(Ws)
    d2 = Tg - Ng - 1
    print(f"    N = {Ng}, T = {Tg}：GRS 均值 {Js.mean():.3f}（F 理论 {d2 / (d2 - 2):.3f}），拒绝率 {np.mean(Js > stats.f.ppf(0.95, Ng, d2)):.3f}；"
          f"渐近 χ²_N Wald 拒绝率 {np.mean(Ws > stats.chi2.ppf(0.95, Ng)):.3f}；KS 检验 p = {stats.kstest(Js, stats.f(Ng, d2).cdf).pvalue:.2f}")
print(f"    5% 临界值：F(10, 49) → {stats.f.ppf(0.95, 10, 49):.4f}，F(5, 254) → {stats.f.ppf(0.95, 5, 254):.4f}")
f = rng.normal(0.005, 0.09, 60); Ra = 0.5 * f + rng.normal(0, 0.12, 60) + 0.002
J1, _, _ = grs(Ra[:, None], f[:, None])
b, e, Xi = ols(Ra, np.c_[np.ones(60), f])
print(f"    N = 1 时 GRS = t(α̂)²：GRS = {J1:.6f}，t² = {(b[0] / se_ols(e, np.c_[np.ones(60), f], Xi)[0]) ** 2:.6f}")

# ---------------------------------------------------------------- [9]
rng = np.random.default_rng(709)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[9] 因子动物园：300 个纯随机特征（每周随机排序），外加 5 个真实特征（溢价 γ = 0.3%/周/单位特征）")
N9, T9, M = 100, 260, 300
P9 = sim_panel(N9, T9, rng, mu_s=0.0, sd_s=0.0001)
C_true = rng.standard_normal((5, T9, N9))
R9 = P9["R"] + 0.003 * C_true.sum(0)
q = N9 // 5
tst = []
for k in range(M + 5):
    if k < M:
        ls_ = np.array([(lambda p: R9[t, p[-q:]].mean() - R9[t, p[:q]].mean())(rng.permutation(N9)) for t in range(T9)])
    else:
        ls_ = np.array([(lambda p: R9[t, p[-q:]].mean() - R9[t, p[:q]].mean())(np.argsort(C_true[k - M, t])) for t in range(T9)])
    tst.append(ls_.mean() / (ls_.std(ddof=1) / np.sqrt(T9)))
tst = np.array(tst); pv = 2 * stats.norm.sf(np.abs(tst)); Mt = M + 5
truth = np.r_[np.zeros(M), np.ones(5)].astype(bool)
srt = np.sort(pv); kk = np.nonzero(srt <= np.arange(1, Mt + 1) / Mt * 0.05)[0]
bh_thr = srt[kk[-1]] if len(kk) else 0.0
rules = {"|t|>1.96": pv < 0.05, "|t|>3": np.abs(tst) > 3, "Bonferroni": pv < 0.05 / Mt, "BH q=0.05": pv <= bh_thr}
print(f"    Bonferroni 的 |t| 门槛 = {stats.norm.isf(0.025 / Mt):.3f}；随机特征 t 值的标准差 {tst[:M].std():.3f}（理论 1）")
for k_, v in rules.items():
    print(f"    {k_:<11}：发现 {v.sum():3d} 个，其中伪发现 {np.sum(v & ~truth):3d} 个，真因子 {np.sum(v & truth)}/5")
print(f"    5 个真特征的 t 值：{np.round(tst[M:], 2)}")

# ---------------------------------------------------------------- [10]
rng = np.random.default_rng(710)                # 每节独立的随机数流：改动一节不影响其他节
print("\n[10] 幸存者偏差：150 个代币 × 156 周，所有代币的真实 α = 0，规模溢价 = 0；累计跌幅超过 90% 即退市")
N10, T10 = 150, 156
z = rng.standard_normal(N10); be = np.clip(rng.normal(1.0, 0.35, N10), 0.2, 2.2)
sig = 0.10 * np.exp(-0.35 * z)                 # 小币特质波动更大：周度约 7%–20%
fm = rng.normal(0.005, 0.09, T10)
Rs = np.clip(np.outer(fm, be) + rng.standard_normal((T10, N10)) * sig, -0.95, None)
price = np.cumprod(1 + Rs, 0)
dead_at = np.array([np.argmax(price[:, i] < 0.1) if np.any(price[:, i] < 0.1) else T10 for i in range(N10)])
alive = np.arange(T10)[:, None] <= dead_at[None, :]          # 退市那一周的收益计入，之后不再观测
surv = dead_at == T10
full_mean = np.nanmean(np.where(alive, Rs, np.nan)); surv_mean = Rs[:, surv].mean()
print(f"    退市 {np.sum(~surv)} 个（{np.mean(~surv) * 100:.0f}%）；理论平均周收益 β̄·μ_m = {be.mean() * 0.5:.3f}%")
print(f"    本样本市场因子的实现均值 f̄_m = {fm.mean() * 100:.3f}%/周 → 代币平均周收益的「样本内基准」β̄·f̄_m = {be.mean() * fm.mean() * 100:.3f}%")
print(f"    全体（退市前都计入）平均周收益 {full_mean * 100:.3f}%；只用幸存者 {surv_mean * 100:.3f}%")
small = z < np.quantile(z, 0.3); big = z > np.quantile(z, 0.7)
for nm, msk in [("全体", alive), ("幸存者", alive & surv[None, :])]:
    s_ = np.nanmean(np.where(msk[:, small], Rs[:, small], np.nan), 1); b_ = np.nanmean(np.where(msk[:, big], Rs[:, big], np.nan), 1)
    v = s_ - b_; v = v[~np.isnan(v)]
    print(f"    {nm}：小币 − 大币 平均 {v.mean() * 100:+.3f}%/周，t = {v.mean() / (v.std(ddof=1) / np.sqrt(len(v))):+.2f}；"
          f"小币退市比例 {np.mean(~surv[small]) * 100:.0f}%，大币 {np.mean(~surv[big]) * 100:.0f}%")
