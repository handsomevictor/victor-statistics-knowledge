"""C10 非参数统计：经验分布与 DKW 带、KS 检验（单样本、Lilliefors、两样本）、符号检验与 Wilcoxon 符号秩检验、
Mann–Whitney、厚尾下的功效与渐近相对效率、Kruskal–Wallis、核密度估计与带宽（Silverman、LSCV、精确 MISE）、
Nadaraya–Watson 与局部线性回归、留一交叉验证。

只用 numpy / scipy / sklearn。运行：python C10_nonparametric.py
"""
import itertools
import numpy as np
from scipy import stats, integrate, optimize
from sklearn.neighbors import KernelDensity

rng = np.random.default_rng(10)
np.set_printoptions(precision=4, suppress=True)


def ks_stat(x, cdf):
    """单样本 KS 统计量 D = max(D⁺, D⁻)，按排序后的 F(x_(i)) 计算。"""
    u = np.sort(cdf(x)); n = len(u); i = np.arange(1, n + 1)
    return max(np.max(i / n - u), np.max(u - (i - 1) / n))


def ranks(x):
    """平均秩（并列取平均），与 scipy.stats.rankdata 相同。"""
    return stats.rankdata(x)


# ---------------------------------------------------------------
print("[1] 经验分布函数：Glivenko–Cantelli 与 DKW 置信带（真实分布 N(0,1)，2000 次重复）")
for n in [50, 200, 1000, 5000]:
    Ds = []
    for _ in range(2000):
        u = np.sort(stats.norm.cdf(rng.standard_normal(n)))
        i = np.arange(1, n + 1)
        Ds.append(max(np.max(i / n - u), np.max(u - (i - 1) / n)))
    Ds = np.array(Ds); eps = np.sqrt(np.log(2 / 0.05) / (2 * n))
    print(f"    n={n:>5}：E[sup|F_n−F|] = {Ds.mean():.4f}，√n·E[D] = {np.sqrt(n) * Ds.mean():.3f}"
          f"（极限 √(π/2)·ln2 = {np.sqrt(np.pi / 2) * np.log(2):.3f}）；DKW 95% 带半宽 ε = {eps:.4f}，同时覆盖率 {np.mean(Ds <= eps):.3f}")
print(f"    DKW 的 √n·ε = √(ln40 / 2) = {np.sqrt(np.log(40) / 2):.4f}；Kolmogorov 分布 95% 分位 = {stats.kstwobign.ppf(0.95):.4f}")

# ---------------------------------------------------------------
print("\n[2] 单样本 KS：风险模型的 PIT 值 u_t = F̂_t(r_t) 应服从 U(0,1)")
u = np.array([0.12, 0.31, 0.38, 0.77, 0.91]); n = len(u); i = np.arange(1, n + 1)
Dp, Dm = i / n - u, u - (i - 1) / n
print(f"    i/n − u_(i) = {Dp}，D⁺ = {Dp.max():.2f}；u_(i) − (i−1)/n = {Dm}，D⁻ = {Dm.max():.2f}；D = {max(Dp.max(), Dm.max()):.2f}")
r = stats.kstest(u, "uniform", method="exact")
print(f"    scipy.stats.kstest：D = {r.statistic:.2f}，精确 p = {r.pvalue:.3f}；n = 5 时 5% 临界值 = {stats.kstwo.ppf(0.95, 5):.3f}")
print("    Lilliefors 问题：用样本均值、标准差代入正态后再做 KS（n = 250，真实为正态，5000 次）")
Dnull = []
for _ in range(5000):
    x = rng.standard_normal(250)
    Dnull.append(ks_stat(x, stats.norm(x.mean(), x.std(ddof=1)).cdf))
Dnull = np.array(Dnull); c_lil = np.quantile(Dnull, 0.95); c_ks = stats.kstwo.ppf(0.95, 250)
print(f"    名义 5% 的 KS 临界值 {c_ks:.4f}，实际拒绝率 {np.mean(Dnull > c_ks):.4f}；蒙特卡洛（Lilliefors）临界值 {c_lil:.4f}（≈ 0.886/√n = {0.886 / np.sqrt(250):.4f}）")
pw_ks, pw_lil = [], []
for nu in [3, 5, 10]:
    D = []
    for _ in range(2000):
        x = rng.standard_t(nu, 250)
        D.append(ks_stat(x, stats.norm(x.mean(), x.std(ddof=1)).cdf))
    D = np.array(D)
    print(f"    t_{nu:<2} 收益（n=250，一年日数据）：错用 KS 临界值的功效 {np.mean(D > c_ks):.3f}，Lilliefors 临界值的功效 {np.mean(D > c_lil):.3f}")

# ---------------------------------------------------------------
print("\n[3] 两样本 KS vs t 检验 vs Mann–Whitney（每组 100，α = 0.05，1000 次）")
scen = {"均值平移 0.4": (0.4, 1.0), "波动率 1 → 1.6（均值相同）": (0.0, 1.6), "原假设成立": (0.0, 1.0)}
for name, (d, s) in scen.items():
    rej = np.zeros(3)
    for _ in range(1000):
        a = rng.standard_normal(100); b = d + s * rng.standard_normal(100)
        rej += [stats.ttest_ind(a, b, equal_var=False).pvalue < 0.05,
                stats.mannwhitneyu(a, b).pvalue < 0.05,
                stats.ks_2samp(a, b).pvalue < 0.05]
    rej /= 1000
    print(f"    {name:<18}：Welch t {rej[0]:.3f}，Mann–Whitney {rej[1]:.3f}，KS {rej[2]:.3f}")

# ---------------------------------------------------------------
print("\n[4] 配对：符号检验与 Wilcoxon 符号秩检验（策略相对基准的 6 天超额收益，%）")
d = np.array([0.8, -0.3, 1.5, 0.4, -0.6, 2.1]); n = len(d)
R = ranks(np.abs(d)); Wp = R[d > 0].sum(); Wm = R[d < 0].sum()
print(f"    |d| 的秩 = {R}；W⁺ = {Wp:.0f}，W⁻ = {Wm:.0f}，W⁺ + W⁻ = n(n+1)/2 = {n * (n + 1) // 2}")
cnt = sum(1 for signs in itertools.product([0, 1], repeat=n) if np.dot(signs, np.arange(1, n + 1)) >= Wp)
print(f"    精确分布：2^{n} = {2 ** n} 种符号组合中 W⁺ ≥ {Wp:.0f} 的有 {cnt} 种，单侧 p = {cnt}/64 = {cnt / 64:.4f}，双侧 p = {2 * cnt / 64:.4f}")
print(f"    scipy.stats.wilcoxon（精确）：双侧 p = {stats.wilcoxon(d, method='exact').pvalue:.4f}")
print(f"    E[W⁺] = n(n+1)/4 = {n * (n + 1) / 4}，Var[W⁺] = n(n+1)(2n+1)/24 = {n * (n + 1) * (2 * n + 1) / 24:.2f}，"
      f"正态近似 z = {(Wp - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24):.3f}")
k_pos = int(np.sum(d > 0))
print(f"    符号检验：{k_pos} 个正，P(B ≥ {k_pos}) = {stats.binom.sf(k_pos - 1, n, 0.5):.4f}，双侧 p = {stats.binomtest(k_pos, n, 0.5).pvalue:.4f}；"
      f"单样本 t 检验 p = {stats.ttest_1samp(d, 0).pvalue:.4f}")

# ---------------------------------------------------------------
print("\n[5] Mann–Whitney：两家交易所的滑点（bp）")
A = np.array([1.8, 3.1, 0.9, 2.6]); B = np.array([2.9, 4.2, 3.5, 6.0, 2.2]); n1, n2 = len(A), len(B)
Rall = ranks(np.r_[A, B]); W = Rall[:n1].sum(); U_A = W - n1 * (n1 + 1) / 2; U_B = n1 * n2 - U_A
print(f"    合并后的秩：A {Rall[:n1]}，B {Rall[n1:]}；W_A = {W:.0f}，U_A = W_A − n1(n1+1)/2 = {U_A:.0f}，U_B = {U_B:.0f}")
print(f"    直接数对：#{{(a,b): a > b}} = {sum(a > b for a in A for b in B)}（= U_A）；AUC = P(B > A) 的估计 = U_B/(n1·n2) = {U_B / (n1 * n2):.2f}")
sums = [sum(c) for c in itertools.combinations(range(1, n1 + n2 + 1), n1)]
le = sum(s <= W for s in sums)
print(f"    精确分布：C(9,4) = {len(sums)} 种秩集合中秩和 ≤ {W:.0f} 的有 {le} 种，单侧 p = {le / len(sums):.4f}，双侧 p = {2 * le / len(sums):.4f}")
print(f"    scipy.stats.mannwhitneyu（精确）：U = {stats.mannwhitneyu(A, B, method='exact').statistic:.0f}，双侧 p = {stats.mannwhitneyu(A, B, method='exact').pvalue:.4f}；"
      f"Welch t 检验 p = {stats.ttest_ind(A, B, equal_var=False).pvalue:.4f}")
diffs = np.subtract.outer(B, A).ravel()
print(f"    Hodges–Lehmann 平移估计 = median(b − a) = {np.median(diffs):.2f} bp（均值差 {B.mean() - A.mean():.2f}）")
print(f"    E[U] = n1·n2/2 = {n1 * n2 / 2}，Var[U] = n1·n2·(n1+n2+1)/12 = {n1 * n2 * (n1 + n2 + 1) / 12:.3f}")

# ---------------------------------------------------------------
print("\n[6] 厚尾数据上的功效：Welch t vs Mann–Whitney（每组 30，平移 δ = 0.6，噪声为标准 t_ν，2000 次）")
for nu in [1, 2, 3, 5, 10, np.inf]:
    rej = np.zeros(4)
    for _ in range(2000):
        e = rng.standard_t(nu, 60) if np.isfinite(nu) else rng.standard_normal(60)
        a, b = e[:30], e[30:] + 0.6
        e0 = rng.standard_t(nu, 60) if np.isfinite(nu) else rng.standard_normal(60)
        rej += [stats.ttest_ind(a, b, equal_var=False).pvalue < 0.05, stats.mannwhitneyu(a, b).pvalue < 0.05,
                stats.ttest_ind(e0[:30], e0[30:], equal_var=False).pvalue < 0.05, stats.mannwhitneyu(e0[:30], e0[30:]).pvalue < 0.05]
    rej /= 2000
    lab = "∞(正态)" if not np.isfinite(nu) else str(int(nu))
    print(f"    ν = {lab:<7}：功效 t {rej[0]:.3f}，MW {rej[1]:.3f}；第一类错误 t {rej[2]:.3f}，MW {rej[3]:.3f}")

# ---------------------------------------------------------------
print("\n[7] 渐近相对效率 ARE(MW, t) = 12 σ² (∫f²)²")
def are(pdf, var, lo=-np.inf, hi=np.inf):
    I = integrate.quad(lambda x: pdf(x) ** 2, lo, hi, limit=200)[0]
    return 12 * var * I ** 2
print(f"    正态 {are(stats.norm.pdf, 1):.4f}（3/π = {3 / np.pi:.4f}）；均匀 {are(stats.uniform(-0.5, 1).pdf, 1 / 12, -0.5, 0.5):.4f}；"
      f"logistic {are(stats.logistic.pdf, np.pi ** 2 / 3):.4f}（π²/9 = {np.pi ** 2 / 9:.4f}）；Laplace {are(stats.laplace.pdf, 2):.4f}")
for nu in [3, 4, 5, 10, 30]:
    print(f"    t_{nu:<2}：{are(stats.t(nu).pdf, nu / (nu - 2)):.4f}")
for eps in [0.01, 0.05, 0.1]:
    pdf = lambda x, e=eps: (1 - e) * stats.norm.pdf(x) + e * stats.norm.pdf(x, 0, 3)
    print(f"    污染正态 (1−ε)N(0,1) + εN(0,3²)，ε = {eps}：{are(pdf, (1 - eps) + 9 * eps):.4f}")
par = lambda x: np.where(np.abs(x) <= np.sqrt(5), 3 / (4 * np.sqrt(5)) * (1 - x ** 2 / 5), 0.0)
print(f"    下界：抛物线密度（Hodges–Lehmann 1956）{are(par, 1, -np.sqrt(5), np.sqrt(5)):.4f}（108/125 = {108 / 125:.4f}）")
print("    t_3 下的样本量换算：t 检验要达到 MW 的功效，大约需要 1.9 倍样本")

# ---------------------------------------------------------------
print("\n[8] Kruskal–Wallis：三家交易所的成交确认延迟（秒），每家 3 笔")
g = [np.array([1.1, 2.3, 1.7]), np.array([2.0, 3.4, 2.8]), np.array([4.1, 2.6, 5.0])]
allx = np.concatenate(g); N = len(allx); Rg = ranks(allx); idx = np.cumsum([0] + [len(v) for v in g])
Rs = [Rg[idx[j]:idx[j + 1]] for j in range(3)]
H = 12 / (N * (N + 1)) * sum(len(r) * (r.mean() - (N + 1) / 2) ** 2 for r in Rs)
print(f"    各组秩 {[[int(v) for v in r] for r in Rs]}，组平均秩 {[round(float(r.mean()), 3) for r in Rs]}，总平均 (N+1)/2 = {(N + 1) / 2}")
print(f"    H = 12/(N(N+1)) Σ n_j (R̄_j − (N+1)/2)² = {H:.4f}；scipy.stats.kruskal H = {stats.kruskal(*g).statistic:.4f}，χ²₂ 近似 p = {stats.kruskal(*g).pvalue:.4f}")
perm = []
for _ in range(20000):
    rr = rng.permutation(np.arange(1, N + 1))
    perm.append(12 / (N * (N + 1)) * sum(3 * (rr[3 * j:3 * j + 3].mean() - 5) ** 2 for j in range(3)))
print(f"    置换分布（20000 次）的 p = P(H* ≥ H) = {np.mean(np.array(perm) >= H - 1e-12):.4f}（小样本下 χ² 近似不准）")
print("    k = 4 组、每组 20、噪声 t_2：第一类错误与功效（组均值 0, 0, 0, 0.8），2000 次")
rej = np.zeros(4)
for _ in range(2000):
    e = rng.standard_t(2, (4, 20)); e1 = e + np.array([0, 0, 0, 0.8])[:, None]
    e0 = rng.standard_t(2, (4, 20))
    rej += [stats.f_oneway(*e0).pvalue < 0.05, stats.kruskal(*e0).pvalue < 0.05, stats.f_oneway(*e1).pvalue < 0.05, stats.kruskal(*e1).pvalue < 0.05]
rej /= 2000
print(f"    第一类错误：ANOVA F {rej[0]:.3f}，KW {rej[1]:.3f}；功效：ANOVA F {rej[2]:.3f}，KW {rej[3]:.3f}")

# ---------------------------------------------------------------
print("\n[9] 核密度估计：手算、scipy、sklearn 对照；Silverman 与 LSCV 带宽")
x4 = np.array([-1.0, 0.0, 0.5, 2.0])
for h in [1.0, 0.5]:
    v = stats.norm.pdf((0 - x4) / h)
    print(f"    h = {h}：φ((0 − x_i)/h) = {v}，f̂(0) = Σ/(n h) = {v.sum() / (4 * h):.4f}")
kde_s = stats.gaussian_kde(x4, bw_method=1.0 / x4.std(ddof=1))   # scipy 的带宽 = bw_method × 样本标准差
kde_k = KernelDensity(kernel="gaussian", bandwidth=1.0).fit(x4[:, None])
print(f"    scipy gaussian_kde(bw_method = h/s) 在 0 处 = {kde_s(0.0)[0]:.4f}；sklearn KernelDensity(bandwidth=1) = {np.exp(kde_k.score_samples([[0.0]]))[0]:.4f}")
x = rng.standard_t(3, 500) * 2.0      # 厚尾的「日收益（%）」
sd, iqr = x.std(ddof=1), np.subtract(*np.percentile(x, [75, 25]))
h_silv = 0.9 * min(sd, iqr / 1.34) * len(x) ** (-0.2); h_scott = 1.06 * sd * len(x) ** (-0.2)
def lscv(h, x):
    d = np.subtract.outer(x, x) / h; n = len(x)
    term1 = stats.norm.pdf(d, scale=np.sqrt(2)).sum() / (n ** 2 * h)
    K = stats.norm.pdf(d); np.fill_diagonal(K, 0)
    return term1 - 2 * K.sum() / (n * (n - 1) * h)
hs = np.exp(np.linspace(np.log(0.05), np.log(3), 60)); cv = [lscv(h, x) for h in hs]
h_cv = hs[int(np.argmin(cv))]
grid = np.linspace(-15, 15, 3001); true = stats.t(3, scale=2).pdf(grid)
ise = lambda h: integrate.trapezoid((stats.gaussian_kde(x, bw_method=h / sd)(grid) - true) ** 2, grid)
print(f"    t_3×2 样本 n = 500：s = {sd:.3f}，IQR/1.34 = {iqr / 1.34:.3f}")
print(f"    带宽：正态参考 1.06·s·n^(-1/5) = {h_scott:.3f}，Silverman 0.9·min(s, IQR/1.34)·n^(-1/5) = {h_silv:.3f}，LSCV = {h_cv:.3f}")
print(f"    对应 ISE：{ise(h_scott):.5f}，{ise(h_silv):.5f}，{ise(h_cv):.5f}；网格上最优 h = {hs[int(np.argmin([ise(h) for h in hs]))]:.3f}")
r_nr, r_sv, h_nr_l, h_sv_l = [], [], [], []; rng9 = np.random.default_rng(99)   # 独立的随机流，不影响后续小节
gg = np.linspace(-20, 20, 801); tt = stats.t(3, scale=2).pdf(gg)
for _ in range(200):
    xx = 2 * rng9.standard_t(3, 500); s_ = xx.std(ddof=1); q_ = np.subtract(*np.percentile(xx, [75, 25]))
    for h_, lst, hl in [(1.06 * s_ * 500 ** -0.2, r_nr, h_nr_l), (0.9 * min(s_, q_ / 1.34) * 500 ** -0.2, r_sv, h_sv_l)]:
        f_ = stats.norm.pdf((gg[:, None] - xx[None, :]) / h_).sum(1) / (500 * h_)
        lst.append(integrate.trapezoid((f_ - tt) ** 2, gg)); hl.append(h_)
print(f"    重复 200 个样本：正态参考 h 的 10%–90% 分位 [{np.percentile(h_nr_l, 10):.3f}, {np.percentile(h_nr_l, 90):.3f}]，ISE 中位数 {np.median(r_nr):.5f}；"
      f"Silverman h [{np.percentile(h_sv_l, 10):.3f}, {np.percentile(h_sv_l, 90):.3f}]，ISE 中位数 {np.median(r_sv):.5f}；Silverman 更好的比例 {np.mean(np.array(r_sv) < np.array(r_nr)):.2f}")

# ---------------------------------------------------------------
print("\n[10] 高斯混合 + 高斯核的精确 MISE（Marron & Wand 1992）")
def mise_exact(h, n, w, mu, sg):
    w, mu, sg = map(np.asarray, (w, mu, sg))
    def Om(a):
        s = np.sqrt(a * h ** 2 + sg[:, None] ** 2 + sg[None, :] ** 2)
        return stats.norm.pdf(mu[:, None] - mu[None, :], scale=s)
    return 1 / (2 * np.sqrt(np.pi) * n * h) + w @ ((1 - 1 / n) * Om(2) - 2 * Om(1) + Om(0)) @ w
def r_f2(w, mu, sg):     # R(f'') = ∫ f''(x)² dx，对高斯混合的闭式
    w, mu, sg = map(np.asarray, (w, mu, sg)); s = np.sqrt(sg[:, None] ** 2 + sg[None, :] ** 2); z = mu[:, None] - mu[None, :]
    return w @ (stats.norm.pdf(z, scale=s) * (z ** 4 - 6 * z ** 2 * s ** 2 + 3 * s ** 4) / s ** 8) @ w
dens = {"标准正态": ([1], [0], [1]), "双峰 ½N(−1.5,½²)+½N(1.5,½²)": ([.5, .5], [-1.5, 1.5], [.5, .5]),
        "尖峰厚尾 ⅔N(0,1)+⅓N(0,0.1²)": ([2 / 3, 1 / 3], [0, 0], [1, .1])}
for name, (w, mu, sg) in dens.items():
    wv, mv, sv = map(np.asarray, (w, mu, sg)); var = np.sum(wv * (sv ** 2 + mv ** 2)) - np.sum(wv * mv) ** 2
    for n in [100, 1000]:
        res = optimize.minimize_scalar(lambda lh: mise_exact(np.exp(lh), n, w, mu, sg), bounds=(-6, 2), method="bounded")
        h_opt = np.exp(res.x); h_am = (1 / (2 * np.sqrt(np.pi)) / (r_f2(w, mu, sg) * n)) ** 0.2; h_nr = 1.06 * np.sqrt(var) * n ** (-0.2)
        print(f"    {name:<26} n={n:>4}：h* = {h_opt:.4f}（MISE {res.fun:.5f}），AMISE 的 h = {h_am:.4f}，"
              f"正态参考 h = {h_nr:.4f}（MISE {mise_exact(h_nr, n, w, mu, sg):.5f}，是最优的 {mise_exact(h_nr, n, w, mu, sg) / res.fun:.2f} 倍）")
w, mu, sg = [1], [0], [1]
ms = [optimize.minimize_scalar(lambda lh: mise_exact(np.exp(lh), n, w, mu, sg), bounds=(-6, 2), method="bounded").fun for n in [100, 1000, 10000]]
print(f"    标准正态：最优 MISE 每 10 倍样本缩小 {ms[0] / ms[1]:.2f}、{ms[1] / ms[2]:.2f} 倍（10^0.8 = {10 ** 0.8:.2f}，参数估计为 10 倍）")
ise_mc = []
for _ in range(400):
    xs = rng.standard_normal(200)
    f_hat = stats.gaussian_kde(xs, bw_method=0.4 / xs.std(ddof=1))(np.linspace(-6, 6, 1201))
    ise_mc.append(integrate.trapezoid((f_hat - stats.norm.pdf(np.linspace(-6, 6, 1201))) ** 2, np.linspace(-6, 6, 1201)))
print(f"    核对：N(0,1)、n = 200、h = 0.4，蒙特卡洛平均 ISE = {np.mean(ise_mc):.5f}，精确 MISE = {mise_exact(0.4, 200, w, mu, sg):.5f}")

# ---------------------------------------------------------------
print("\n[11] Nadaraya–Watson vs 局部线性（Epanechnikov 核手算 + 边界偏差模拟）")
xh = np.array([0., 1., 2., 3.]); yh = np.array([1.0, 1.4, 2.6, 2.9]); h = 2.5
wts = np.maximum(0, 1 - ((xh - 0) / h) ** 2)
nw0 = np.sum(wts * yh) / wts.sum()
xb = np.sum(wts * xh) / wts.sum(); b1 = np.sum(wts * (xh - xb) * (yh - nw0)) / np.sum(wts * (xh - xb) ** 2); ll0 = nw0 - b1 * xb
print(f"    x0 = 0，h = 2.5：权重 (1 − u²)₊ = {wts}；NW = Σw y / Σw = {nw0:.4f}")
print(f"    局部线性：加权均值 x̄_w = {xb:.4f}，斜率 b = {b1:.4f}，截距 = ȳ_w − b·x̄_w = {ll0:.4f}")
Xd = np.c_[np.ones(4), xh - 0]; beta = np.linalg.solve(Xd.T @ (wts[:, None] * Xd), Xd.T @ (wts * yh))
print(f"    矩阵形式 (XᵀWX)⁻¹XᵀWy = {beta}（截距相同）；全部 4 点的 OLS 截距 = {np.polyfit(xh, yh, 1)[1]:.4f}")
m = lambda x: np.sin(2 * np.pi * x) + 2 * x
def smooth(x0, x, y, h, deg):
    w = stats.norm.pdf((x - x0) / h)
    if deg == 0: return np.sum(w * y) / np.sum(w)
    X = np.c_[np.ones_like(x), x - x0]; return np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))[0]
for hh in [0.03, 0.06, 0.1]:
    est = {"nw0": [], "ll0": [], "nw5": [], "ll5": []}
    for _ in range(500):
        x = rng.uniform(0, 1, 200); y = m(x) + 0.4 * rng.standard_normal(200)
        est["nw0"].append(smooth(0, x, y, hh, 0)); est["ll0"].append(smooth(0, x, y, hh, 1))
        est["nw5"].append(smooth(0.5, x, y, hh, 0)); est["ll5"].append(smooth(0.5, x, y, hh, 1))
    b = {k: np.mean(v) - m(0 if k.endswith("0") else 0.5) for k, v in est.items()}
    sdv = {k: np.std(v) for k, v in est.items()}
    print(f"    h = {hh:<4}：x=0 处偏差 NW {b['nw0']:+.3f}（理论 ≈ h·m'(0)·√(2/π) = {hh * (2 * np.pi + 2) * np.sqrt(2 / np.pi):.3f}），LL {b['ll0']:+.3f}；"
          f"标准差 NW {sdv['nw0']:.3f}，LL {sdv['ll0']:.3f} | x=0.5 处偏差 NW {b['nw5']:+.3f}，LL {b['ll5']:+.3f}")

# ---------------------------------------------------------------
print("\n[12] 局部线性的平滑矩阵、有效自由度与留一交叉验证（n = 200）")
x = np.sort(rng.uniform(0, 1, 200)); y = m(x) + 0.4 * rng.standard_normal(200)
def Lmat(x, h):
    L = np.zeros((len(x), len(x)))
    for i, x0 in enumerate(x):
        w = stats.norm.pdf((x - x0) / h); X = np.c_[np.ones_like(x), x - x0]
        L[i] = np.linalg.solve(X.T @ (w[:, None] * X), (X * w[:, None]).T)[0]
    return L
L = Lmat(x, 0.05); yhat = L @ y
loo_short = np.mean(((y - yhat) / (1 - np.diag(L))) ** 2)
loo_brute = np.mean([(y[i] - smooth(x[i], np.delete(x, i), np.delete(y, i), 0.05, 1)) ** 2 for i in range(200)])
print(f"    h = 0.05：tr(L) = {np.trace(L):.2f}（有效自由度），行和 = {L.sum(1).min():.6f}…{L.sum(1).max():.6f}")
print(f"    LOOCV 捷径 mean[((y−ŷ)/(1−L_ii))²] = {loo_short:.5f}；逐点删除重拟合 = {loo_brute:.5f}")
for hh in [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3]:
    L = Lmat(x, hh); r_ = y - L @ y; df = np.trace(L)
    cvv = np.mean((r_ / (1 - np.diag(L))) ** 2); gcv = np.mean(r_ ** 2) / (1 - df / 200) ** 2
    xs = np.linspace(0, 1, 201); fit = np.array([smooth(x0, x, y, hh, 1) for x0 in xs])
    print(f"    h = {hh:<5}：df = {df:6.2f}，训练 MSE = {np.mean(r_ ** 2):.4f}，LOOCV = {cvv:.4f}，GCV = {gcv:.4f}，与真实 m 的 RMSE = {np.sqrt(np.mean((fit - m(xs)) ** 2)):.4f}")
print(f"    本样本的真实噪声均方 mean[(y − m(x))²] = {np.mean((y - m(x)) ** 2):.4f}（总体 σ² = 0.16）：LOOCV ≈ 噪声 + 拟合误差")
