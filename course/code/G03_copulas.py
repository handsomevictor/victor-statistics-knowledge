"""G03 Copula 与尾部相依：Sklar 与 Fréchet–Hoeffding 界、五个常用族、Kendall τ / Spearman ρ 与参数、
尾部相依系数、伪观测与极大伪似然（CML vs IFM）、拟合优度（AIC 与 Cramér–von Mises 参数 bootstrap）、
三维 vine copula、EVT 边际 + t copula 的组合 VaR / ES、共同波动率制造的「伪尾部相依」、
单因子高斯 vs t copula 下的 CDO 分级损失。

只用 numpy / scipy。所有数据都是模拟的；参数量级：BTC 日波动约 3–4%，山寨币 5–8%，日收益尾部指数约 3（C06 3.1）。
"""
import numpy as np
from scipy import stats, optimize, integrate, special

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(3)
N, Ni = special.ndtr, special.ndtri           # 标准正态 CDF / 分位数（与 stats.norm 相同，开销更小）
tcdf = lambda x, nu: special.stdtr(nu, x)      # t 分布 CDF / 分位数 / 对数密度（同上）
tppf = lambda p, nu: special.stdtrit(nu, p)
def tlogpdf(x, nu): return special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - (nu + 1) / 2 * np.log1p(x * x / nu)
EPS = 1e-12

# ---------------------------------------------------------------
# 五个族：参数化、抽样、密度、h 函数、CDF
#   gauss: ρ；t: (ρ, ν)；clayton: θ>0；gumbel: θ≥1；frank: θ≠0
# h(u|v) = P(U ≤ u | V = v) = ∂C(u,v)/∂v
# ---------------------------------------------------------------
def debye(k, th):
    return k / th ** k * integrate.quad(lambda t: t ** k / np.expm1(t), 0, th)[0]

def tau_of(fam, par):
    if fam in ("gauss", "t"):
        r = par if fam == "gauss" else par[0]
        return 2 / np.pi * np.arcsin(r)
    if fam == "clayton": return par / (par + 2)
    if fam == "gumbel": return 1 - 1 / par
    if fam == "frank": return 1 - 4 / par * (1 - debye(1, par))

def par_of_tau(fam, tau, nu=4):
    if fam == "gauss": return np.sin(np.pi * tau / 2)
    if fam == "t": return (np.sin(np.pi * tau / 2), nu)
    if fam == "clayton": return 2 * tau / (1 - tau)
    if fam == "gumbel": return 1 / (1 - tau)
    if fam == "frank": return optimize.brentq(lambda th: tau_of("frank", th) - tau, 1e-4, 200)

def lam_of(fam, par):
    """(λ_L, λ_U)"""
    if fam == "gauss": return 0.0, 0.0
    if fam == "t":
        r, nu = par; l = 2 * tcdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1); return l, l
    if fam == "clayton": return 2 ** (-1 / par), 0.0
    if fam == "gumbel": return 0.0, 2 - 2 ** (1 / par)
    if fam == "frank": return 0.0, 0.0

def sample(fam, par, n, rg):
    if fam in ("gauss", "t"):
        r = par if fam == "gauss" else par[0]
        z1 = rg.standard_normal(n); z2 = r * z1 + np.sqrt(1 - r * r) * rg.standard_normal(n)
        if fam == "gauss": return np.c_[N(z1), N(z2)]
        nu = par[1]; w = np.sqrt(rg.chisquare(nu, n) / nu)
        return np.c_[tcdf(z1 / w, nu), tcdf(z2 / w, nu)]
    if fam == "gumbel":                                  # Marshall–Olkin：正稳定分布（Kanter 表示）作为共同「脆弱因子」
        a = 1 / par; th = rg.uniform(0, np.pi, n); W = rg.exponential(1, n)
        V = np.sin(a * th) / np.sin(th) ** (1 / a) * (np.sin((1 - a) * th) / W) ** ((1 - a) / a) if a < 1 else np.ones(n)
        E = rg.exponential(1, (n, 2))
        return np.exp(-(E / V[:, None]) ** a)
    u = rg.uniform(size=n); w = rg.uniform(size=n)      # 条件反演：v = h^{-1}(w | u)
    return np.c_[u, hinv(fam, par, w, u)]

def logc(fam, par, u, v):
    u = np.clip(u, EPS, 1 - EPS); v = np.clip(v, EPS, 1 - EPS)
    if fam == "gauss":
        r = par; x, y = Ni(u), Ni(v)
        return -0.5 * np.log(1 - r * r) - (r * r * (x * x + y * y) - 2 * r * x * y) / (2 * (1 - r * r))
    if fam == "t":
        r, nu = par; x, y = tppf(u, nu), tppf(v, nu)
        q = (x * x + y * y - 2 * r * x * y) / (1 - r * r)
        l2 = special.gammaln((nu + 2) / 2) - special.gammaln(nu / 2) - np.log(nu * np.pi) - 0.5 * np.log(1 - r * r) - (nu + 2) / 2 * np.log1p(q / nu)
        return l2 - tlogpdf(x, nu) - tlogpdf(y, nu)
    if fam == "clayton":
        th = par
        return np.log1p(th) - (th + 1) * (np.log(u) + np.log(v)) - (2 + 1 / th) * np.log(u ** -th + v ** -th - 1)
    if fam == "gumbel":
        th = par; x, y = -np.log(u), -np.log(v); s = x ** th + y ** th; A = s ** (1 / th)
        return -A - np.log(u) - np.log(v) + (th - 1) * (np.log(x) + np.log(y)) + (1 / th - 2) * np.log(s) + np.log(A + th - 1)
    if fam == "frank":
        th = par; em = -np.expm1(-th)
        return np.log(th * em) - th * (u + v) - 2 * np.log(np.abs(em - (-np.expm1(-th * u)) * (-np.expm1(-th * v))))

def hfun(fam, par, u, v):
    u = np.clip(u, EPS, 1 - EPS); v = np.clip(v, EPS, 1 - EPS)
    if fam == "gauss": r = par; return N((Ni(u) - r * Ni(v)) / np.sqrt(1 - r * r))
    if fam == "t":
        r, nu = par; x, y = tppf(u, nu), tppf(v, nu)
        return tcdf((x - r * y) / np.sqrt((nu + y * y) * (1 - r * r) / (nu + 1)), nu + 1)
    if fam == "clayton": th = par; return v ** (-th - 1) * (u ** -th + v ** -th - 1) ** (-1 - 1 / th)
    if fam == "gumbel":
        th = par; x, y = -np.log(u), -np.log(v); s = x ** th + y ** th
        return np.exp(-s ** (1 / th)) / v * y ** (th - 1) * s ** (1 / th - 1)
    if fam == "frank":
        th = par; a = np.expm1(-th * u); b = np.expm1(-th * v)
        return np.exp(-th * v) * a / (np.expm1(-th) + a * b)

def hinv(fam, par, w, v):
    w = np.clip(w, EPS, 1 - EPS); v = np.clip(v, EPS, 1 - EPS)
    if fam == "gauss": r = par; return N(Ni(w) * np.sqrt(1 - r * r) + r * Ni(v))
    if fam == "t":
        r, nu = par; y = tppf(v, nu)
        return tcdf(tppf(w, nu + 1) * np.sqrt((nu + y * y) * (1 - r * r) / (nu + 1)) + r * y, nu)
    if fam == "clayton": th = par; return ((w * v ** (th + 1)) ** (-th / (1 + th)) + 1 - v ** -th) ** (-1 / th)
    if fam == "frank":
        th = par; X = w * np.expm1(-th) / (np.exp(-th * v) - w * np.expm1(-th * v)); return -np.log1p(X) / th
    lo, hi = np.full_like(w, EPS), np.full_like(w, 1 - EPS)    # gumbel：二分
    for _ in range(60):
        m = (lo + hi) / 2; f = hfun(fam, par, m, v) < w; lo = np.where(f, m, lo); hi = np.where(f, hi, m)
    return (lo + hi) / 2

GL_x, GL_w = np.polynomial.legendre.leggauss(48)
def Ccdf(fam, par, u, v):
    u = np.clip(np.asarray(u, float), EPS, 1 - EPS); v = np.clip(np.asarray(v, float), EPS, 1 - EPS)
    if fam == "clayton": return (u ** -par + v ** -par - 1) ** (-1 / par)
    if fam == "gumbel": return np.exp(-((-np.log(u)) ** par + (-np.log(v)) ** par) ** (1 / par))
    if fam == "frank": return -np.log1p(np.expm1(-par * u) * np.expm1(-par * v) / np.expm1(-par)) / par
    # 椭圆族：C(u,v) = ∫_0^u P(V ≤ v | U = s) ds，Gauss–Legendre
    s = (u[..., None] * (GL_x + 1) / 2)
    return np.sum(GL_w * hfun(fam, par, v[..., None], s), -1) * u / 2

FAMS = ["gauss", "t", "clayton", "gumbel", "frank"]
NAME = {"gauss": "高斯", "t": "t", "clayton": "Clayton", "gumbel": "Gumbel", "frank": "Frank"}

def t4q(u):
    """t(ν=4) 的分位数闭式，再除以 √2 标准化为方差 1"""
    u = np.asarray(u, float); a = 4 * u * (1 - u); q = np.sqrt(a)
    x = np.sign(u - 0.5) * 2 * np.sqrt(np.cos(np.arccos(q) / 3) / q - 1)
    return x / np.sqrt(2)

def pobs(x):
    return (stats.rankdata(x, axis=0)) / (len(x) + 1)

def fit1(fam, U):
    """一参数族的极大伪似然"""
    lo, hi = {"gauss": (-0.99, 0.99), "clayton": (0.01, 40), "gumbel": (1.0001, 30), "frank": (0.01, 60)}[fam]
    r = optimize.minimize_scalar(lambda p: -np.sum(logc(fam, p, U[:, 0], U[:, 1])), bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return r.x, -r.fun

def fit_t(U):
    """t copula：ρ 由 Kendall τ 反演（对所有椭圆 copula 成立），ν 用剖面极大伪似然（ν ∈ [2, 100]）"""
    r = np.sin(np.pi * stats.kendalltau(U[:, 0], U[:, 1])[0] / 2)
    f = lambda z: -np.sum(logc("t", (r, np.exp(z)), U[:, 0], U[:, 1]))
    z = optimize.minimize_scalar(f, bounds=(np.log(2), np.log(100)), method="bounded", options={"xatol": 1e-4})
    return (r, np.exp(z.x)), -z.fun

def fit(fam, U):
    return fit_t(U) if fam == "t" else fit1(fam, U)

# ---------------------------------------------------------------
print("[1] 直觉：边际相同、Kendall τ 相同（0.5），copula 不同 → 一起暴跌的频率不同")
n_days = 2000
sig = np.array([0.035, 0.045])             # BTC、ETH 日波动（量级假设）
cop1 = {"gauss": par_of_tau("gauss", 0.5), "t": par_of_tau("t", 0.5, 3), "clayton": par_of_tau("clayton", 0.5)}
for fam, par in cop1.items():
    U = sample(fam, par, n_days, rng); X = t4q(U) * sig
    q1 = np.quantile(X, 0.01, axis=0)
    both = np.sum((X[:, 0] <= q1[0]) & (X[:, 1] <= q1[1]))
    Ct = float(Ccdf(fam, par, 0.01, 0.01))
    print(f"    {NAME[fam]:8s} Pearson {np.corrcoef(X.T)[0, 1]:.3f}  Kendall {stats.kendalltau(X[:, 0], X[:, 1])[0]:.3f}  "
          f"两者都跌破各自 1% 分位的天数 {both:3d}（理论期望 n·C(0.01,0.01) = {n_days * Ct:.1f}）")
Ubig = {f: sample(f, p, 1_000_000, rng) for f, p in cop1.items()}
for fam in cop1:
    L = -(t4q(Ubig[fam]) * sig) @ np.array([0.5, 0.5])
    v = np.quantile(L, 0.99)
    print(f"    {NAME[fam]:8s} 50/50 组合 99% VaR = {100 * v:.2f}%，99% ES = {100 * L[L >= v].mean():.2f}%（100 万次模拟）")

# ---------------------------------------------------------------
print("\n[2] 算例：Clayton θ=2 时 C(0.05, 0.05)，与 Fréchet–Hoeffding 界、独立、高斯（同 τ）比较")
q = 0.05
Ccl = float(Ccdf("clayton", 2.0, q, q))
Cg = float(Ccdf("gauss", np.sin(np.pi / 4), q, q))
Cg2 = stats.multivariate_normal(cov=[[1, np.sin(np.pi / 4)], [np.sin(np.pi / 4), 1]]).cdf([Ni(q), Ni(q)])
print(f"    2·q^(-θ) − 1 = {2 * q ** -2 - 1:.0f}；C = 799^(-1/2) = {Ccl:.5f}；条件概率 C/q = {Ccl / q:.4f}")
print(f"    高斯 ρ = sin(π/4) = {np.sin(np.pi / 4):.4f}：C = {Cg:.5f}（scipy 二元正态 CDF {Cg2:.5f}），C/q = {Cg / q:.4f}")
print(f"    独立 Π = q² = {q * q:.5f}；W = max(2q−1, 0) = 0；M = min(q, q) = {q}")
uu = rng.uniform(size=(20000, 2)); ok = True
for fam in FAMS:
    par = par_of_tau(fam, 0.6, 4)
    Cv = Ccdf(fam, par, uu[:, 0], uu[:, 1])
    ok &= np.all(Cv <= np.minimum(uu[:, 0], uu[:, 1]) + 1e-6) and np.all(Cv >= np.maximum(uu.sum(1) - 1, 0) - 1e-6)   # 1e-6：椭圆族 CDF 的数值积分误差
print(f"    五个族（τ=0.6）在 2 万个随机点上都满足 W ≤ C ≤ M：{ok}")

# ---------------------------------------------------------------
print("\n[3] Kendall τ、Spearman ρ_S 与参数：闭式 vs 数值积分 vs 样本")
def tau_num(fam, par):              # τ = 4 E[C(U,V)] − 1，用 50 万个 copula 样本
    U = sample(fam, par, 500_000, rng); return 4 * np.mean(Ccdf(fam, par, U[:, 0], U[:, 1])) - 1
def rhoS_num(fam, par):             # ρ_S = 12 ∫∫ C du dv − 3（80×80 Gauss–Legendre）
    x, w = np.polynomial.legendre.leggauss(80); x = (x + 1) / 2; w = w / 2
    G = Ccdf(fam, par, x[:, None] * np.ones(80), np.ones(80)[:, None] * x)
    return 12 * w @ G @ w - 3
def gm_tau(phi_over_dphi):          # Genest–MacKay：τ = 1 + 4 ∫ φ/φ'
    return 1 + 4 * integrate.quad(phi_over_dphi, 0, 1)[0]
th = 2.0
print(f"    Clayton θ=2：τ 闭式 θ/(θ+2) = {tau_of('clayton', th):.4f}；Genest–MacKay 积分 {gm_tau(lambda t: -(t - t ** (th + 1)) / th):.4f}；4E[C]−1 = {tau_num('clayton', th):.4f}")
print(f"    Gumbel  θ=2：τ 闭式 1−1/θ = {tau_of('gumbel', th):.4f}；Genest–MacKay 积分 {gm_tau(lambda t: t * np.log(t) / th):.4f}；4E[C]−1 = {tau_num('gumbel', th):.4f}")
thf = par_of_tau("frank", 0.5)
print(f"    Frank：τ=0.5 对应 θ = {thf:.4f}；4E[C]−1 = {tau_num('frank', thf):.4f}")
r = np.sin(np.pi / 4)
print(f"    高斯 ρ = {r:.4f}：τ = (2/π)arcsin ρ = 0.5；ρ_S 闭式 (6/π)arcsin(ρ/2) = {6 / np.pi * np.arcsin(r / 2):.4f}，数值积分 {rhoS_num('gauss', r):.4f}")
for fam in ["clayton", "gumbel", "frank"]:
    par = par_of_tau(fam, 0.5)
    U = sample(fam, par, 4000, rng)
    print(f"    {NAME[fam]:8s}（τ=0.5，参数 {par:.3f}）：ρ_S 数值积分 {rhoS_num(fam, par):.4f}；4000 个样本 τ̂ = {stats.kendalltau(*U.T)[0]:.4f}，ρ̂_S = {stats.spearmanr(*U.T)[0]:.4f}")

# ---------------------------------------------------------------
print("\n[4] 尾部相依：极限值 vs 有限阈值上的 C(q,q)/q vs 有限样本估计（τ = 0.5）")
qs = [0.05, 0.01, 1e-3, 1e-5]
print("    族        λ_L     λ_U    " + "  ".join(f"C(q,q)/q@{x:g}" for x in qs))
for fam in FAMS:
    par = par_of_tau(fam, 0.5, 4)
    lL, lU = lam_of(fam, par)
    vals = [float(Ccdf(fam, par, x, x)) / x for x in qs]
    print(f"    {NAME[fam]:8s} {lL:.4f}  {lU:.4f}   " + "  ".join(f"{v:13.4f}" for v in vals))
r, nu = 0.7, 4
arg = np.sqrt((nu + 1) * (1 - r) / (1 + r))
print(f"    算例：t copula ρ=0.7, ν=4：√((ν+1)(1−ρ)/(1+ρ)) = {arg:.4f}，λ = 2·t_5(−{arg:.4f}) = {2 * tcdf(-arg, nu + 1):.4f}")
print(f"          同 ρ 下 ν=10：{lam_of('t', (0.7, 10))[0]:.4f}；ν=30：{lam_of('t', (0.7, 30))[0]:.4f}；高斯：0")
uc, vc = 0.05, 0.10; yc = tppf(vc, 4)                 # 手写 t copula 密度与 h 函数 vs scipy.stats.multivariate_t
mvt = stats.multivariate_t(shape=[[1, 0.7], [0.7, 1]], df=4)
c_sp = lambda s_: np.exp(mvt.logpdf([tppf(s_, 4), yc]) - stats.t.logpdf(tppf(s_, 4), 4) - stats.t.logpdf(yc, 4))
h_sp = integrate.quad(c_sp, 1e-12, uc, epsabs=1e-13, limit=200)[0]
print(f"    核对：t copula（ρ=0.7, ν=4）在 (u,v)=(0.05,0.10)：手写 log c = {logc('t', (0.7, 4), uc, vc):.6f}，scipy multivariate_t {np.log(c_sp(uc)):.6f}；"
      f"手写 h(u|v) = {hfun('t', (0.7, 4), uc, vc):.6f}，scipy 密度对 u 积分 {h_sp:.6f}")
print("    有限样本：n = 1500 天，t copula (τ=0.5, ν=4)，经验 P(V≤q | U≤q) 在 300 次重复中的均值 ± 标准差")
par = par_of_tau("t", 0.5, 4)
for qq in [0.05, 0.01]:
    est = []
    for _ in range(300):
        U = pobs(sample("t", par, 1500, rng)); m = U[:, 0] <= qq
        est.append(np.mean(U[m, 1] <= qq))
    print(f"      q = {qq}：{np.mean(est):.3f} ± {np.std(est):.3f}（精确 C(q,q)/q = {float(Ccdf('t', par, qq, qq)) / qq:.3f}，极限 λ = {lam_of('t', par)[0]:.3f}；每次只有约 {int(1500 * qq)} 个条件样本）")

# ---------------------------------------------------------------
print("\n[5] 伪观测与极大伪似然")
btc = np.array([-2.1, 0.8, -5.3, 1.9, 0.2]); eth = np.array([-1.0, 1.6, -6.8, 0.9, -2.4])
rb, re_ = stats.rankdata(btc), stats.rankdata(eth)
print(f"    5 天算例：BTC 秩 {rb.astype(int)}，ETH 秩 {re_.astype(int)}；伪观测 U = 秩/(n+1)：{rb / 6}，{re_ / 6}")
tau5 = stats.kendalltau(btc, eth)[0]; rs5 = stats.spearmanr(btc, eth)[0]
print(f"    Kendall τ̂ = {tau5:.3f}（10 对中 8 对同序、2 对异序）；Spearman ρ̂_S = {rs5:.3f}（Σd² = 4）")
print(f"    τ 反演：Clayton θ̂ = 2τ/(1−τ) = {par_of_tau('clayton', tau5):.3f}，Gumbel θ̂ = 1/(1−τ) = {par_of_tau('gumbel', tau5):.3f}，高斯 ρ̂ = sin(πτ/2) = {np.sin(np.pi * tau5 / 2):.4f}")
U5 = np.c_[rb / 6, re_ / 6]
print(f"    5 点上的 Clayton 极大伪似然 θ̂ = {fit1('clayton', U5)[0]:.3f}（样本太小，仅作演示）")
print("    CML（秩）vs IFM（先拟合边际）：真 Clayton θ = 2，边际 t3 × 4%，n = 500，100 次重复")
def tfit(x):
    """t 分布（位置–尺度）的极大似然：Nelder–Mead 优化 (log ν, μ, log s)"""
    f = lambda p: -np.sum(tlogpdf((x - p[1]) / np.exp(p[2]), np.exp(p[0]))) + len(x) * p[2]
    p = optimize.minimize(f, [np.log(5), np.median(x), np.log(np.std(x))], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 3000}).x
    return np.exp(p[0]), p[1], np.exp(p[2])
est = {"CML（秩）": [], "IFM，边际正确（t）": [], "IFM，边际误设为正态": [], "τ 反演": []}
for rep in range(100):
    U = sample("clayton", 2.0, 500, rng); X = tppf(U, 3) * 0.04
    est["CML（秩）"].append(fit1("clayton", pobs(X))[0])
    Ut = np.c_[[(lambda nu, m, sc: tcdf((X[:, j] - m) / sc, nu))(*tfit(X[:, j])) for j in range(2)]].T      # 每个边际做 t 分布 MLE
    est["IFM，边际正确（t）"].append(fit1("clayton", Ut)[0])
    Un = np.c_[[N((X[:, j] - X[:, j].mean()) / X[:, j].std()) for j in range(2)]].T
    est["IFM，边际误设为正态"].append(fit1("clayton", Un)[0])
    est["τ 反演"].append(par_of_tau("clayton", stats.kendalltau(X[:, 0], X[:, 1])[0]))
for k, v in est.items():
    v = np.array(v); print(f"      {k:16s} 均值 {v.mean():.3f}  标准差 {v.std():.3f}  RMSE {np.sqrt(np.mean((v - 2) ** 2)):.3f}  → λ_L = {2 ** (-1 / v.mean()):.3f}（真值 {2 ** -0.5:.3f}）")

# ---------------------------------------------------------------
print("\n[6] 拟合优度：AIC 与 Cramér–von Mises 统计量 S_n 的参数 bootstrap（真实 copula = t，ρ=0.7，ν=4，n=500）")
def ecop(U):                      # 经验 copula 在样本点上的值
    return np.mean((U[None, :, 0] <= U[:, None, 0]) & (U[None, :, 1] <= U[:, None, 1]), axis=1)
def Sn(U, fam, par):
    return np.sum((ecop(U) - Ccdf(fam, par, U[:, 0], U[:, 1])) ** 2)
def gof(U, fam, B, rg):
    par, _ = fit(fam, U); s0 = Sn(U, fam, par); n = len(U); sb = []
    for _ in range(B):
        Ub = pobs(sample(fam, par, n, rg)); pb, _ = fit(fam, Ub); sb.append(Sn(Ub, fam, pb))
    return s0, (1 + np.sum(np.array(sb) >= s0)) / (B + 1)
U = pobs(sample("t", (0.7, 4), 500, rng))
print("    族        参数                 对数伪似然    AIC       ΔAIC")
res = {f: fit(f, U) for f in FAMS}
aic = {f: 2 * (2 if f == "t" else 1) - 2 * res[f][1] for f in FAMS}
best = min(aic.values())
for f in FAMS:
    p = res[f][0]; ps = f"ρ={p[0]:.3f}, ν={p[1]:.2f}" if f == "t" else f"{p:.4f}"
    print(f"    {NAME[f]:8s} {ps:20s} {res[f][1]:10.2f}  {aic[f]:9.2f}  {aic[f] - best:7.2f}")
for f in ["gauss", "gumbel"]:
    s0, pv = gof(U, f, 100, rng)
    print(f"    S_n 检验 H0: {NAME[f]:6s}：S_n = {s0:.4f}，bootstrap p = {pv:.3f}（B = 100）")
print("    功效（20 个独立数据集，每个 n=500，B=40）：真 t(ν=4) 时拒绝「高斯」的比例；真高斯时拒绝「高斯」的比例")
rej_t = rej_g = 0
for k in range(20):
    rej_t += gof(pobs(sample("t", (0.7, 4), 500, rng)), "gauss", 40, rng)[1] < 0.05
    rej_g += gof(pobs(sample("gauss", 0.7, 500, rng)), "gauss", 40, rng)[1] < 0.05
aic_win = np.mean([ (lambda U: 2 * 2 - 2 * fit_t(U)[1] < 2 - 2 * fit1("gauss", U)[1])(pobs(sample("t", (0.7, 4), 500, rng))) for _ in range(20)])
print(f"      S_n：真 t 时拒绝 {rej_t}/20，真高斯时拒绝 {rej_g}/20；AIC 在真 t 时选中 t 而不是高斯的比例 {aic_win:.2f}")

# ---------------------------------------------------------------
print("\n[7] 三维 C-vine（根节点 BTC）：1 = BTC，2 = ETH，3 = ALT")
r12, r13, r23_1 = 0.7, 0.6, 0.3
u = np.array([0.05, 0.10, 0.08]); x = Ni(u)
c12 = np.exp(logc("gauss", r12, u[0], u[1])); c13 = np.exp(logc("gauss", r13, u[0], u[2]))
h21 = hfun("gauss", r12, u[1], u[0]); h31 = hfun("gauss", r13, u[2], u[0])
c23_1 = np.exp(logc("gauss", r23_1, h21, h31))
print(f"    x = Φ⁻¹(u) = {x}")
print(f"    c12 = {c12:.4f}，c13 = {c13:.4f}；h(u2|u1) = {h21:.4f}，h(u3|u1) = {h31:.4f}；c23|1 = {c23_1:.4f}")
print(f"    vine 密度 c = c12·c13·c23|1 = {c12 * c13 * c23_1:.4f}")
r23 = r12 * r13 + r23_1 * np.sqrt((1 - r12 ** 2) * (1 - r13 ** 2))
Rm = np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1]])
c3 = stats.multivariate_normal(cov=Rm).pdf(x) / np.prod(stats.norm.pdf(x))
print(f"    隐含 ρ23 = ρ12ρ13 + ρ23|1·√((1−ρ12²)(1−ρ13²)) = {r23:.4f}；三维高斯 copula 密度 = {c3:.4f}（与 vine 相同）")
def cvine_sample(n, e12, e13, e23, rg):
    w = rg.uniform(size=(n, 3)); u1 = w[:, 0]
    u2 = hinv(*e12, w[:, 1], u1)
    a = hinv(*e23, w[:, 2], hfun(*e12, u2, u1))      # 树 2 上的条件变量
    u3 = hinv(*e13, a, u1)
    return np.c_[u1, u2, u3]
tg = lambda r: 2 / np.pi * np.arcsin(r)                  # 「高斯等价」相关 ρ → Kendall τ
mix = (("t", (0.7, 4)), ("clayton", par_of_tau("clayton", tg(0.6))), ("frank", par_of_tau("frank", tg(0.3))))
Uv = cvine_sample(2000, *mix, rng)
print(f"    混合族 vine（各边 τ 与算例的 ρ = 0.7 / 0.6 / 0.3 相同）：BTC–ETH t(ρ=0.7, ν=4)，BTC–ALT Clayton(θ={mix[1][1]:.3f})，ETH–ALT|BTC Frank(θ={mix[2][1]:.3f})；n = 2000")
taus = [stats.kendalltau(Uv[:, i], Uv[:, j])[0] for i, j in [(0, 1), (0, 2), (1, 2)]]
print(f"    样本 Kendall τ：BTC–ETH {taus[0]:.3f}，BTC–ALT {taus[1]:.3f}，ETH–ALT {taus[2]:.3f}")
P = pobs(Uv); sel = {}
for (i, j, lab) in [(0, 1, "BTC–ETH"), (0, 2, "BTC–ALT")]:
    fits = {f: fit(f, P[:, [j, i]]) for f in FAMS}    # 列顺序 (u_j, u_i)：c 对称，无影响
    ai = {f: 2 * (2 if f == "t" else 1) - 2 * fits[f][1] for f in FAMS}; b = min(ai, key=ai.get); sel[lab] = (b, fits[b][0])
    print(f"      树 1 {lab}：按 AIC 选 {NAME[b]}，参数 {np.round(fits[b][0], 3)}")
z2 = hfun(*sel["BTC–ETH"], P[:, 1], P[:, 0]); z3 = hfun(*sel["BTC–ALT"], P[:, 2], P[:, 0])
Z = np.c_[z2, z3]
fits = {f: fit(f, Z) for f in FAMS}; ai = {f: 2 * (2 if f == "t" else 1) - 2 * fits[f][1] for f in FAMS}; b = min(ai, key=ai.get)
print(f"      树 2 ETH–ALT|BTC：伪观测 h(u_ETH|u_BTC)、h(u_ALT|u_BTC)，按 AIC 选 {NAME[b]}，参数 {np.round(fits[b][0], 3)}（Kendall τ̂ = {stats.kendalltau(z2, z3)[0]:.3f}）")
Ub = cvine_sample(1_000_000, *mix, rng)
p_v = np.mean(np.all(Ub <= 0.05, axis=1))
tb = [tau_of(*mix[0]), tau_of(*mix[1]), stats.kendalltau(Ub[:20000, 1], Ub[:20000, 2])[0]]
Rg = np.eye(3); Rg[0, 1] = Rg[1, 0] = np.sin(np.pi * tb[0] / 2); Rg[0, 2] = Rg[2, 0] = np.sin(np.pi * tb[1] / 2); Rg[1, 2] = Rg[2, 1] = np.sin(np.pi * tb[2] / 2)
Zg = rng.multivariate_normal(np.zeros(3), Rg, 1_000_000)
p_g = np.mean(np.all(N(Zg) <= 0.05, axis=1))
print(f"    三者同时跌破 5% 分位的概率：混合 vine {p_v:.4f}；两两 τ 相同的三维高斯 copula {p_g:.4f}（比值 {p_v / p_g:.2f}）")

print("    简化假设不成立：真实的 ETH–ALT|BTC 为 Frank，θ(u_BTC) = 1 + 14(1 − u_BTC)^8")
rng7 = np.random.default_rng(72)                         # 本小节自己的随机数流
theta_of = lambda u1: 1.0 + 14.0 * (1 - u1) ** 8
def true_vine(n, rg):
    w = rg.uniform(size=(n, 3)); u1 = w[:, 0]
    u2 = hinv(*mix[0], w[:, 1], u1)
    a = hinv("frank", theta_of(u1), w[:, 2], hfun(*mix[0], u2, u1))
    return np.c_[u1, u2, hinv(*mix[1], a, u1)]
P = pobs(true_vine(3000, rng7))
f12 = fit_t(P[:, [1, 0]])[0]; f13 = fit1("clayton", P[:, [2, 0]])[0]
Z = np.c_[hfun("t", f12, P[:, 1], P[:, 0]), hfun("clayton", f13, P[:, 2], P[:, 0])]
th23 = fit1("frank", Z)[0]; lo = P[:, 0] < 0.2
print(f"    n = 3000：树 2 伪观测的 Kendall τ̂：BTC 低于 20% 分位时 {stats.kendalltau(*Z[lo].T)[0]:.3f}，其余 {stats.kendalltau(*Z[~lo].T)[0]:.3f}；简化 vine 用一个常数 Frank θ̂ = {th23:.3f}")
Ut = true_vine(300_000, rng7); Us = cvine_sample(300_000, ("t", f12), ("clayton", f13), ("frank", th23), rng7)
pt, ps = np.mean(np.all(Ut <= 0.05, 1)), np.mean(np.all(Us <= 0.05, 1))
qt, qs_ = np.mean((Ut[:, 1] <= 0.05) & (Ut[:, 2] <= 0.05)), np.mean((Us[:, 1] <= 0.05) & (Us[:, 2] <= 0.05))
print(f"    三者同时跌破 5%：真实 {pt:.4f}，简化 vine {ps:.4f}（比值 {ps / pt:.2f}）；ETH、ALT 同时跌破 5%：真实 {qt:.4f}，简化 vine {qs_:.4f}（比值 {qs_ / qt:.2f}）（各 30 万次模拟）")

# ---------------------------------------------------------------
print("\n[8] 组合：EVT 边际（C06）+ copula → 50/50 BTC/ALT 组合的 VaR / ES")
rng8 = np.random.default_rng(8)
sig2 = np.array([0.035, 0.06]); wts = np.array([0.5, 0.5])
true_c = ("t", par_of_tau("t", 0.5, 3))
def gen(n, rg, cop=true_c): return t4q(sample(*cop, n, rg)) * sig2
def var_es(L, p): v = np.quantile(L, p); return v, L[L >= v].mean()
Lt = -gen(1_500_000, rng8) @ wts
truth = {p: var_es(Lt, p) for p in (0.99, 0.995)}
def gpd_fit(y):
    """GPD 极大似然（C06），Nelder–Mead 优化 (ξ, log β)"""
    def f(p):
        xi, b = p[0], np.exp(p[1]); z = 1 + xi * y / b
        if np.any(z <= 0): return 1e10
        return len(y) * p[1] + (np.sum(y) / b if abs(xi) < 1e-8 else (1 + 1 / xi) * np.sum(np.log(z)))
    p = optimize.minimize(f, [0.1, np.log(y.mean())], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8}).x
    return p[0], np.exp(p[1])
def gpd_ppf(p, xi, b): return -b * np.log1p(-p) if abs(xi) < 1e-8 else b / xi * ((1 - p) ** -xi - 1)
class SemiParam:
    """中间用经验分位数，两端 10% 用 GPD（超阈值方法）"""
    def __init__(s, x, pt=0.10):
        s.x = np.sort(x); s.pt = pt; s.lo, s.hi = np.quantile(x, pt), np.quantile(x, 1 - pt)
        s.gl = gpd_fit(s.lo - x[x < s.lo]); s.gu = gpd_fit(x[x > s.hi] - s.hi)
    def ppf(s, u):
        out = np.quantile(s.x, np.clip(u, s.pt, 1 - s.pt))
        m = u < s.pt; out[m] = s.lo - gpd_ppf(1 - u[m] / s.pt, *s.gl)
        m = u > 1 - s.pt; out[m] = s.hi + gpd_ppf(1 - (1 - u[m]) / s.pt, *s.gu)
        return out
def estimate(X, rg, nsim=200_000):
    out = {}
    mu, S = X.mean(0), np.cov(X.T); m, sd = -mu @ wts, np.sqrt(wts @ S @ wts)
    for p in (0.99, 0.995):
        z = Ni(p); out.setdefault("多元正态", {})[p] = (m + sd * z, m + sd * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) / (1 - p))
    Lh = -X @ wts; out["历史模拟"] = {p: var_es(Lh, p) for p in (0.99, 0.995)}
    mg = [SemiParam(X[:, j]) for j in range(2)]; U = pobs(X); tau = stats.kendalltau(X[:, 0], X[:, 1])[0]
    for lab, cop in [("EVT + 高斯 copula", ("gauss", np.sin(np.pi * tau / 2))), ("EVT + t copula", ("t", fit_t(U)[0])), ("EVT + Clayton", ("clayton", fit1("clayton", U)[0]))]:
        Us = sample(*cop, nsim, rg); Xs = np.c_[mg[0].ppf(Us[:, 0]), mg[1].ppf(Us[:, 1])]
        out[lab] = {p: var_es(-Xs @ wts, p) for p in (0.99, 0.995)}
    return out
X = gen(1000, rng8)
e1 = estimate(X, rng8)
print(f"    真实 DGP：t copula（τ=0.5，ν=3），边际 t4，日波动 3.5% / 6%；估计窗口 n = 1000 天")
print("    模型                 99% VaR   99% ES   99.5% VaR  99.5% ES   （单位 %）")
print(f"    {'真值（150 万次模拟）':18s}  {100 * truth[0.99][0]:6.2f}   {100 * truth[0.99][1]:6.2f}    {100 * truth[0.995][0]:6.2f}    {100 * truth[0.995][1]:6.2f}")
for k, v in e1.items():
    print(f"    {k:18s}  {100 * v[0.99][0]:6.2f}   {100 * v[0.99][1]:6.2f}    {100 * v[0.995][0]:6.2f}    {100 * v[0.995][1]:6.2f}")
print("    重复 20 次（每次新的 1000 天样本）：99% ES 估计 / 真值 的均值与标准差")
ratios = {}
for rep in range(20):
    e = estimate(gen(1000, rng8), rng8, 50_000)
    for k, v in e.items(): ratios.setdefault(k, []).append(v[0.99][1] / truth[0.99][1])
for k, v in ratios.items(): print(f"      {k:18s} {np.mean(v):.3f} ± {np.std(v):.3f}")

# ---------------------------------------------------------------
print("\n[9] 组合的陷阱：共同波动率会在原始收益中制造「尾部相依」")
from scipy.signal import lfilter
rng9 = np.random.default_rng(9)
def sv_path(n, a, rg, phi=0.98):
    """共同对数波动 s_t：AR(1)，平稳标准差 a；σ_t = exp(s_t − a²)"""
    e = rg.standard_normal(n) * a * np.sqrt(1 - phi ** 2); e[0] = rg.standard_normal() * a
    return lfilter([1], [1, -phi], e)
def sv_sim(n, a, rg, rho=0.5):
    """两个资产共享 s_t；新息是高斯 copula + 正态边际（λ = 0）"""
    sig_t = np.exp(sv_path(n, a, rg) - a * a)
    z1 = rg.standard_normal(n); z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rg.standard_normal(n)
    return np.c_[z1, z2] * sig_t[:, None], sig_t
def garch_h(r, w, al, be):
    x = np.r_[r.var(), w + al * r[:-1] ** 2]               # h_t = w + α r²_{t−1} + β h_{t−1}
    return lfilter([1], [1, -be], x)
def garch_fit(r):
    """GARCH(1,1)（A15）的高斯拟极大似然估计；返回标准化残差与明天波动率的预测 σ̂_{n+1}"""
    def par(p):                                            # ω > 0，α + β = 0.999·expit(p1) < 1，α : β = expit(p2) : (1 − expit(p2))
        s = 0.999 * special.expit(p[1]); return np.exp(p[0]), s * special.expit(p[2]), s * (1 - special.expit(p[2]))
    def nll(p):
        h = garch_h(r, *par(p)); return 0.5 * np.sum(np.log(h) + r ** 2 / h)
    p = optimize.minimize(nll, [np.log(r.var() * 0.05), 2.0, -2.0], method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-5, "fatol": 1e-6}).x
    w, al, be = par(p); h = garch_h(r, w, al, be)
    return r / np.sqrt(h), np.sqrt(w + al * r[-1] ** 2 + be * h[-1])
def emp_lam(U, q): m = U[:, 0] <= q; return np.mean(U[m, 1] <= q)
print("    每个 a 重复 5 次，每次 n = 4000 天；报告经验 P(V≤q | U≤q) 的平均，以及 t copula ν̂ 的中位数")
for a in [0.0, 0.5, 0.8]:
    acc = {k: [] for k in ["r5", "f5", "g5", "r1", "f1", "g1", "nr", "ng"]}
    for rep in range(5):
        Xr, st = sv_sim(4000, a, rng9)
        Ur, Uf = pobs(Xr), pobs(Xr / st[:, None])
        Ug = pobs(np.c_[garch_fit(Xr[:, 0])[0], garch_fit(Xr[:, 1])[0]])
        for q_, tag in [(0.05, "5"), (0.01, "1")]:
            acc["r" + tag].append(emp_lam(Ur, q_)); acc["f" + tag].append(emp_lam(Uf, q_)); acc["g" + tag].append(emp_lam(Ug, q_))
        acc["nr"].append(fit_t(Ur)[0][1]); acc["ng"].append(fit_t(Ug)[0][1])
    m = {k: np.mean(v) for k, v in acc.items()}
    print(f"    a = {a}：q=5%：原始 {m['r5']:.3f}，真 σ 过滤 {m['f5']:.3f}，GARCH 过滤 {m['g5']:.3f}；q=1%：原始 {m['r1']:.3f}，真 σ {m['f1']:.3f}，GARCH {m['g1']:.3f}；"
          f"ν̂ 中位数：原始 {np.median(acc['nr']):.1f}，GARCH 过滤 {np.median(acc['ng']):.1f}")
print(f"    参照：高斯 copula ρ=0.5 的精确 C(q,q)/q：q=5% 为 {float(Ccdf('gauss', 0.5, 0.05, 0.05)) / 0.05:.3f}，q=1% 为 {float(Ccdf('gauss', 0.5, 0.01, 0.01)) / 0.01:.3f}（ν 上限 100 表示「接近高斯」）")

# 端到端：真值 = 给定真实 s_n 模拟 s_{n+1} 与新息；三种做法：
#   真 σ 过滤（检验流程本身）/ GARCH 过滤后乘 σ̂_{n+1}（实际做法）/ 不过滤（无条件 ES）
print("\n    端到端：明天的条件 99% ES（共同波动 a = 0.5 × t copula 新息 τ=0.5、ν=4，边际 t4，历史 2000 天）")
a_e, phi_e, cop_e = 0.5, 0.98, ("t", par_of_tau("t", 0.5, 4))
def evt_t_es(Z, scale, rg, nsim=40_000):
    mg = [SemiParam(Z[:, j]) for j in range(2)]; c = fit_t(pobs(Z))[0]
    Us = sample("t", c, nsim, rg); Xs = np.c_[mg[0].ppf(Us[:, 0]), mg[1].ppf(Us[:, 1])] * scale
    return var_es(-Xs @ wts, 0.99)[1], c[1]
res = {"真 σ 过滤": [], "GARCH 过滤": [], "不过滤": []}; nus = {"GARCH 过滤": [], "不过滤": []}; es_tr = []
for rep in range(12):
    n = 2000; s_ = sv_path(n, a_e, rng9); sg = np.exp(s_ - a_e ** 2)
    X = t4q(sample(*cop_e, n, rng9)) * sig2 * sg[:, None]
    s1 = phi_e * s_[-1] + a_e * np.sqrt(1 - phi_e ** 2) * rng9.standard_normal(100_000)
    sg1 = np.exp(s1 - a_e ** 2)
    es_true = var_es(-(t4q(sample(*cop_e, 100_000, rng9)) * sig2 * sg1[:, None]) @ wts, 0.99)[1]
    e_o, _ = evt_t_es(X / sg[:, None], rng9.choice(sg1, 40_000)[:, None], rng9)
    G = [garch_fit(X[:, j]) for j in range(2)]
    e_g, nu_g = evt_t_es(np.column_stack([g[0] for g in G]), np.array([g[1] for g in G]), rng9)
    e_u, nu_u = evt_t_es(X, 1.0, rng9)
    es_tr.append(es_true); res["真 σ 过滤"].append(e_o / es_true); res["GARCH 过滤"].append(e_g / es_true); res["不过滤"].append(e_u / es_true)
    nus["GARCH 过滤"].append(nu_g); nus["不过滤"].append(nu_u)
print(f"    12 条独立路径；真实条件 99% ES 在 {100 * min(es_tr):.1f}% 到 {100 * max(es_tr):.1f}% 之间（随当时的波动状态变化）")
for k, v in res.items():
    v = np.array(v)
    print(f"      {k:8s} ES 估计 / 真值：均值 {v.mean():.2f}，范围 {v.min():.2f}–{v.max():.2f}，|log 比值| 中位数 {np.median(np.abs(np.log(v))):.2f}"
          + (f"；t copula ν̂ 中位数 {np.median(nus[k]):.1f}" if k in nus else ""))

# ---------------------------------------------------------------
print("\n[10] 单因子 copula 与 CDO 分级：100 个名字，1 年违约概率 2%，回收率 40%，资产相关 ρ = 0.3")
rng10 = np.random.default_rng(10)
def port_loss(nsc, pd, rho, nu, rg, n_names=100, rec=0.4):
    M = rg.standard_normal(nsc)
    if nu is None:
        p = N((Ni(pd) - np.sqrt(rho) * M) / np.sqrt(1 - rho))
    else:
        W = np.sqrt(rg.chisquare(nu, nsc) / nu)
        p = N((tppf(pd, nu) * W - np.sqrt(rho) * M) / np.sqrt(1 - rho))
    return rg.binomial(n_names, p) * (1 - rec) / n_names
tr = [(0, 0.03), (0.03, 0.07), (0.07, 0.15), (0.15, 0.30)]
def tranche_el(L, a, d): return np.mean(np.clip(L - a, 0, d - a)) / (d - a)
for lab, nu in [("高斯", None), ("t(ν=4)", 4)]:
    L = port_loss(400_000, 0.02, 0.3, nu, rng10)
    print(f"    {lab:7s} 组合期望损失 {100 * L.mean():.3f}%；P(损失 > 15%) = {np.mean(L > 0.15):.5f}；" + "，".join(f"[{int(100 * a)}–{int(100 * d)}%] 分级期望损失 {100 * tranche_el(L, a, d):.3f}%" for a, d in tr))
print("    （两种模型的单个名字违约概率与资产相关系数完全相同，差别只来自 copula。）")
