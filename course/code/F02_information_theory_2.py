"""F02 信息论 II：Fisher 信息、极小极大下界与模型选择。

[1] Fisher 信息的两种定义、KL 的二阶展开（以及均匀分布这个反例）
[2] 多参数 Fisher 信息：冗余参数的代价、夏普比率的 Cramér–Rao 下界
[3] Jeffreys 先验：重参数化不变性与区间的频率覆盖率
[4] 极小极大风险：正态均值，贝叶斯风险逼近 σ²/n
[5] Le Cam 两点法：正态均值的 σ²/n 下界；均匀分布的 1/n² 速率（Cramér–Rao 不适用时）
[6] Fano 不等式：M 个假设的错误概率下界；d 维与稀疏均值的速率
[7] 需要多少年才能分辨夏普 0.5 与 1？
[8] AIC 的偏差修正 2k：模拟、AICc 的精确形式、误设（异方差）下的失效
[9] BIC 的 Laplace 近似、NML 参数复杂度
[10] AIC vs BIC：选对模型的概率 vs 预测风险

只用 numpy / scipy / scikit-learn。
"""
import numpy as np
from scipy import stats, special, integrate, optimize
from sklearn.linear_model import LinearRegression

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(2024)

# ---------------------------------------------------------------
print("[1] Fisher 信息：两种定义与 KL 的二阶展开")
p0, p1 = 0.5, 0.55
kl = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
quad = 0.5 * (p1 - p0) ** 2 / (p0 * (1 - p0))
print(f"    伯努利 KL(0.5‖0.55) = {kl(p0, p1):.6f}，KL(0.55‖0.5) = {kl(p1, p0):.6f}，"
      f"二次近似 ½δ²I(0.5) = {quad:.6f}")
print(f"    scipy.stats.entropy 对照：{stats.entropy([p0, 1 - p0], [p1, 1 - p1]):.6f}")
N = 400_000
lam = 3.0; x = rng.poisson(lam, N)
s = x / lam - 1; ds = -x / lam ** 2                           # 泊松：得分与其导数
print(f"    泊松 λ=3：E[s²] = {np.mean(s ** 2):.4f}，−E[s'] = {-np.mean(ds):.4f}，理论 1/λ = {1 / lam:.4f}")
sig = 2.0; x = rng.normal(0, sig, N)
s = -1 / sig + x ** 2 / sig ** 3; ds = 1 / sig ** 2 - 3 * x ** 2 / sig ** 4   # 正态 σ（μ=0 已知）
print(f"    正态 σ=2：E[s] = {np.mean(s):+.4f}，E[s²] = {np.mean(s ** 2):.4f}，−E[s'] = {-np.mean(ds):.4f}，理论 2/σ² = {2 / sig ** 2:.4f}")
th = 2.0                                                      # 均匀 U(0, θ)：log f = −log θ（x<θ）
print(f"    均匀 U(0,2)：s = −1/θ，E[s] = {-1 / th:+.4f}（≠ 0），E[s²] = {1 / th ** 2:.4f}，−E[s'] = {-1 / th ** 2:+.4f}：两种定义不再相等")
for d in [0.5, 0.2, 0.05]:
    klN = np.log((sig + d) / sig) + sig ** 2 / (2 * (sig + d) ** 2) - 0.5   # KL(N(0,σ²)‖N(0,(σ+δ)²))
    print(f"    正态 σ=2，δ={d:<4}：KL = {klN:.6f}，½δ²I = {0.5 * d * d * 2 / sig ** 2:.6f}，比值 {klN / (d * d / sig ** 2):.4f}")
print("    均匀 U(0,2)：KL(θ‖θ+δ) = log(1+δ/θ) ≈ δ/θ —— 一阶，不是二次；KL(θ+δ‖θ) = ∞")

# ---------------------------------------------------------------
print("\n[2] 多参数 Fisher 信息：冗余参数的代价与夏普比率的下界")
n, m, v, sg = 50, 2.0, 1.0, 1.0
xd = m + np.sqrt(v) * stats.norm.ppf((np.arange(n) + 0.5) / n)      # 固定设计：均值 m、方差约 v
xd = m + (xd - xd.mean()) / xd.std() * np.sqrt(v)
I = np.array([[1, m], [m, m * m + v]]) / sg ** 2                    # 单个观测（设计平均）的信息矩阵
Iinv = np.linalg.inv(I)
B = 20000; e = rng.normal(0, sg, (B, n)); y = 1.0 + 0.5 * xd + e
Xd = np.column_stack([np.ones(n), xd])
bh = np.linalg.solve(Xd.T @ Xd, Xd.T @ y.T)                          # (2, B)
b_known = ((y - 1.0) @ xd) / (xd @ xd)                                # 截距已知时的 b̂
print(f"    回归 y = a + b x，x 的均值 m={m}、方差 v={v}，n={n}")
print(f"    截距未知：n·Var(b̂) 模拟 {n * bh[1].var():.4f}，下界 (I⁻¹)_bb = σ²/v = {Iinv[1, 1]:.4f}")
print(f"    截距已知：n·Var(b̂) 模拟 {n * b_known.var():.4f}，下界 1/I_bb = σ²/(m²+v) = {1 / I[1, 1]:.4f}；代价倍数 1+m²/v = {1 + m * m / v:.1f}")
lr = LinearRegression().fit(xd[:, None], y[0])
print(f"    sklearn 对照（第 1 组数据）：截距 {lr.intercept_:.4f}、斜率 {lr.coef_[0]:.4f}；手写 {bh[0, 0]:.4f}、{bh[1, 0]:.4f}")
n, SR = 250, 0.3
r = rng.normal(SR, 1.0, (B, n))
srh = r.mean(1) / r.std(1, ddof=1)
tnc = stats.nct(n - 1, SR * np.sqrt(n))                                 # √n·SR̂ 服从非中心 t
print(f"    夏普比率（每期 SR={SR}，n={n}）：n·Var(SR̂) 模拟 {n * srh.var():.4f}（MC 标准误 ≈ {n * srh.var() * np.sqrt(2 / (B - 1)):.4f}），"
      f"非中心 t 精确 {tnc.var():.4f}，E[SR̂] = {tnc.mean() / np.sqrt(n):.4f}，渐近 Cramér–Rao 1+SR²/2 = {1 + SR ** 2 / 2:.4f}")
yrs = 3; nd = 365 * yrs; srd = 1.0 / np.sqrt(365)
se_ann = np.sqrt((1 + srd ** 2 / 2) / nd) * np.sqrt(365)
print(f"    年化夏普 1、3 年日数据：SE(年化 SR̂) ≈ √((1+SR_d²/2)·365/n) = {se_ann:.4f}（≈ 1/√年数 = {1 / np.sqrt(yrs):.4f}）")

# ---------------------------------------------------------------
print("\n[3] Jeffreys 先验：重参数化不变性与区间覆盖率")
p, eta = 0.3, np.log(0.3 / 0.7)
I_p = 1 / (p * (1 - p)); dpdeta = p * (1 - p); I_eta = p * (1 - p)       # 对数优势参数下的信息
print(f"    p=0.3：√I_p·|dp/dη| = {np.sqrt(I_p) * dpdeta:.6f}，√I_η = {np.sqrt(I_eta):.6f}（相等 ⇒ 两种参数化下 Jeffreys 先验一致）")

def coverage(n, p, kind):
    k = np.arange(n + 1); pk = stats.binom.pmf(k, n, p)
    if kind == "wald":
        ph = k / n; h = 1.96 * np.sqrt(ph * (1 - ph) / n); lo, hi = ph - h, ph + h
    else:
        a = 0.5 if kind == "jeff" else 1.0
        lo = stats.beta.ppf(0.025, k + a, n - k + a); hi = stats.beta.ppf(0.975, k + a, n - k + a)
    return np.sum(pk * ((lo <= p) & (p <= hi)))

print("    n=20 的 95% 区间覆盖率（精确二项求和）：")
print("      p       Wald    均匀先验  Jeffreys")
for p in [0.02, 0.05, 0.1, 0.3, 0.5]:
    print(f"      {p:<6}  {coverage(20, p, 'wald'):.4f}  {coverage(20, p, 'unif'):.4f}    {coverage(20, p, 'jeff'):.4f}")
pg = np.linspace(0.01, 0.99, 99)
for kind, nm in [("wald", "Wald"), ("unif", "均匀先验"), ("jeff", "Jeffreys")]:
    c = np.array([coverage(20, q, kind) for q in pg])
    print(f"    {nm:<8} p∈[0.01,0.99] 平均覆盖 {c.mean():.4f}，最低 {c.min():.4f}")

# ---------------------------------------------------------------
print("\n[4] 极小极大风险：正态均值（σ=1，n=25）")
n, sg = 25, 1.0; v0 = sg ** 2 / n
print(f"    R(θ, X̄) = σ²/n = {v0:.4f}（与 θ 无关）；R(θ, 0.8X̄) = 0.64·σ²/n + 0.04θ²，θ=0 时 {0.64 * v0:.4f}，|θ|>{np.sqrt(0.36 * v0 / 0.04):.3f} 时超过 σ²/n")
for tau in [0.1, 0.3, 1.0, 10.0]:
    rb = v0 * tau ** 2 / (tau ** 2 + v0)
    th = rng.normal(0, tau, 200000); xb = th + rng.normal(0, np.sqrt(v0), th.size)
    est = tau ** 2 / (tau ** 2 + v0) * xb
    print(f"    先验 N(0,{tau}²)：贝叶斯风险公式 {rb:.5f}，模拟 {np.mean((est - th) ** 2):.5f}（→ σ²/n = {v0:.4f}）")

# ---------------------------------------------------------------
print("\n[5] Le Cam 两点法")
u = np.linspace(1e-4, 3, 300001)
f_p = 0.5 * u ** 2 * (1 - u); f_e = u ** 2 * stats.norm.sf(u)
print(f"    正态：Pinsker 版 sup_u ½u²(1−u) = {f_p.max():.5f}（2/27 = {2 / 27:.5f}，u*={u[f_p.argmax()]:.4f}）；"
      f"精确 TV 版 sup_u u²(1−Φ(u)) = {f_e.max():.5f}（u*={u[f_e.argmax()]:.4f}）")
sg, n, dl = 3.0, 100, 0.2                                                # 单位：%（日收益）
KLn = 2 * n * dl ** 2 / sg ** 2; tvP = np.sqrt(KLn / 2); tvE = 2 * stats.norm.cdf(dl * np.sqrt(n) / sg) - 1
print(f"    算例：σ=3%，n=100，δ=0.2%：KL_n = {KLn:.4f}，Pinsker TV ≤ {tvP:.4f}，精确 TV = {tvE:.4f}")
print(f"      下界（Pinsker）δ²/2·(1−TV) = {dl ** 2 / 2 * (1 - tvP):.5f} %²，RMSE ≥ {np.sqrt(dl ** 2 / 2 * (1 - tvP)):.4f}%；"
      f"（精确 TV）{dl ** 2 / 2 * (1 - tvE):.5f} %²；实际 σ²/n = {sg ** 2 / n:.4f} %²")
cg = np.linspace(0.01, 6, 6000)
for n in [10, 100, 1000]:
    th = 1.0
    bnd = max((c / (2 * n)) ** 2 / 2 * (1 / (1 + c / n)) ** n for c in cg)   # 2δ = cθ/n
    xs = rng.uniform(0, th, (4000, n)).max(1)
    mse_mle = np.mean((xs - th) ** 2); mse_ub = np.mean(((n + 1) / n * xs - th) ** 2)
    print(f"    均匀 U(0,1)，n={n:<5}：两点下界 {bnd:.3e}（≈{bnd * n * n:.4f}/n²），MLE max 的 MSE {mse_mle:.3e}（理论 2/((n+1)(n+2)) = {2 / ((n + 1) * (n + 2)):.3e}），无偏版 {mse_ub:.3e}")

# ---------------------------------------------------------------
print("\n[6] Fano 不等式")

def mi_1d(M, Dl, sd):
    """V 均匀取 {0..M-1}，X ~ N(V·Dl, sd²)：数值积分 I(V;X)（nat）。"""
    mus = np.arange(M) * Dl
    xs = np.linspace(mus[0] - 8 * sd, mus[-1] + 8 * sd, 20001)
    dens = stats.norm.pdf(xs[None, :], mus[:, None], sd)
    mix = dens.mean(0)
    integrand = np.where(dens > 0, dens * np.log(np.maximum(dens, 1e-300) / np.maximum(mix, 1e-300)), 0).mean(0)
    return integrate.trapezoid(integrand, xs)

fano = lambda I, M: max(0.0, 1 - (I + np.log(2)) / np.log(M))
M, Dl = 8, 0.5
print(f"    (a) 一维等距排列：M={M} 个均值，间距 Δ={Dl}，σ=1；最近邻判决（最优）")
for n in [4, 16, 64]:
    sd = 1 / np.sqrt(n); uu = Dl / (2 * sd)
    pe = 2 * (M - 1) / M * stats.norm.sf(uu)
    V = rng.integers(0, M, 40000); X = V * Dl + rng.normal(0, sd, V.size)
    Vh = np.clip(np.round(X / Dl), 0, M - 1)
    I_ex = mi_1d(M, Dl, sd); I_kl = n * Dl ** 2 * (M * M - 1) / 12 / 2
    print(f"      n={n:<3}：Pe 公式 {pe:.4f}，模拟 {np.mean(Vh != V):.4f}；I(V;X̄) = {I_ex:.4f} nat（≤ log M = {np.log(M):.4f}），"
          f"Fano 下界 {fano(I_ex, M):.4f}；用 KL 上界 I ≤ {I_kl:.3f} 时 Fano 下界 {fano(I_kl, M):.4f}")

def pe_orth(M, u):
    """M 个正交均值 u·e_j（噪声标准差 1）：最大坐标判决的错误概率 1 − ∫φ(z−u)Φ(z)^{M−1}dz。"""
    f = lambda z: stats.norm.pdf(z - u) * stats.norm.cdf(z) ** (M - 1)
    return 1 - integrate.quad(f, u - 10, u + 10, limit=200)[0]

print("    (b) 正交排列：θ_j = ε·e_j ∈ ℝ^M，u = ε√n/σ；Fano 用 I ≤ 平均 KL(P_j‖Q) = u²(1−1/M)/2")
for M in [4, 64, 1024]:
    row = []
    for uu in [1.0, 2.0, 3.0, 4.0, 5.0]:
        pe = pe_orth(M, uu); fb = fano(uu * uu * (1 - 1 / M) / 2, M)
        row.append(f"u={uu:.0f}: Pe {pe:.3f} / Fano {fb:.3f}")
    print(f"      M={M:<5}" + "；".join(row))
    Z = rng.normal(size=(2000, M)); Z[:, 0] += 3.0
    print(f"               u=3 的模拟 Pe {np.mean(Z.argmax(1) != 0):.3f}；√(2 log M) = {np.sqrt(2 * np.log(M)):.3f}")
print("    d 维正态均值（σ²/n = 1/100），s=5 个非零分量（大小 1）：")
n, s = 100, 5
for d in [10, 100, 1000]:
    reps = 400; th = np.zeros(d); th[:s] = 1.0
    Y = th + rng.normal(0, 1 / np.sqrt(n), (reps, d))
    lamb = np.sqrt(2 * np.log(d) / n)
    soft = np.sign(Y) * np.maximum(np.abs(Y) - lamb, 0)
    orac = np.zeros_like(Y); orac[:, :s] = Y[:, :s]
    rx, rs, ro = [np.mean(np.sum((E - th) ** 2, 1)) for E in (Y, soft, orac)]
    print(f"      d={d:<5}：X̄ 风险 {rx:.4f}（d/n = {d / n:.2f}），软阈值 {rs:.4f}（参照 2s·log(d/s)/n = {2 * s * np.log(d / s) / n:.4f}），知道支撑的神谕 {ro:.4f}（s/n = {s / n:.2f}）")

# ---------------------------------------------------------------
print("\n[7] 需要多少年才能分辨年化夏普 0.5 与 1？（日收益 i.i.d. 正态，σ 已知，365 天/年）")
dSR, eps = 0.5, 0.2
KL_need_P = 2 * (1 - eps) ** 2; KL_need_BH = np.log(1 / (2 * eps))
yrs_P = 2 * KL_need_P / dSR ** 2; yrs_BH = 2 * KL_need_BH / dSR ** 2
dd = 2 * stats.norm.isf(eps / 2); yrs_E = (dd / dSR) ** 2
print(f"    每年 KL = ΔSR²/2 = {dSR ** 2 / 2:.4f} nat；要 α+β ≤ {eps}：")
print(f"      Pinsker：KL ≥ 2(1−ε)² = {KL_need_P:.4f} ⇒ ≥ {yrs_P:.2f} 年（{yrs_P * 365:.0f} 天）")
print(f"      Bretagnolle–Huber：KL ≥ ln(1/(2ε)) = {KL_need_BH:.4f} ⇒ ≥ {yrs_BH:.2f} 年")
print(f"      精确（最优检验 = 似然比，α+β = 2Φ(−ΔSR√T/2)）：需要 ΔSR√T ≥ {dd:.4f} ⇒ {yrs_E:.2f} 年")
print(f"      对照 A08：单侧 α=0.05、功效 0.8：((1.645+0.842)/0.5)² = {((stats.norm.isf(0.05) + stats.norm.isf(0.2)) / dSR) ** 2:.2f} 年")
sa = 0.6                                                   # 年化波动率 60%（BTC 量级）
for freq, per in [("日", 365), ("周", 52)]:
    T = yrs_E; nobs = int(round(T * per)); sd = sa / np.sqrt(per)
    reps = 1000; errs = []
    for H, sr in [(0, 0.5), (1, 1.0)]:
        mu = sr * sa / per
        xb = rng.normal(mu, sd, (reps, nobs)).mean(1)
        thr = (0.5 + 1.0) / 2 * sa / per
        errs.append(np.mean(xb > thr) if H == 0 else np.mean(xb <= thr))
    print(f"    模拟（{freq}频，{nobs} 个观测，{reps} 次）：α = {errs[0]:.3f}，β = {errs[1]:.3f}，α+β = {sum(errs):.3f}（目标 {eps}）")
for rho in [-0.1, 0.1, 0.2]:
    print(f"    日收益 AR(1) 自相关 ρ={rho:+.1f}：均值的信息乘以 (1−ρ)/(1+ρ) = {(1 - rho) / (1 + rho):.3f}，所需年数 {yrs_E * (1 + rho) / (1 - rho):.1f}")

# ---------------------------------------------------------------
print("\n[8] AIC 的偏差修正：训练对数似然高估了样本外对数似然多少？")
P = 8; beta = np.array([1.0, 0.5, 0.25] + [0.0] * (P - 3))

def optimism(n, reps, hetero, rng):
    out = np.zeros((reps, P + 1))
    for b in range(reps):
        X = rng.normal(size=(n, P)); sd2 = (X[:, 3] ** 2) if hetero else np.ones(n)
        y = 0.3 + X @ beta + np.sqrt(sd2) * rng.normal(size=n)
        mu_true = 0.3 + X @ beta
        for p in range(P + 1):
            Z = np.column_stack([np.ones(n), X[:, :p]])
            bh, *_ = np.linalg.lstsq(Z, y, rcond=None)
            fit = Z @ bh; s2 = np.mean((y - fit) ** 2)
            ll_tr = -n / 2 * np.log(2 * np.pi * s2) - n / 2
            ll_te = -n / 2 * np.log(2 * np.pi * s2) - (np.sum(sd2) + np.sum((fit - mu_true) ** 2)) / (2 * s2)
            out[b, p] = ll_tr - ll_te
    return out.mean(0)

for n in [30, 200]:
    o = optimism(n, 1500, False, rng); k = np.arange(P + 1) + 2       # 截距 + p 个系数 + σ
    print(f"    n={n}（模型正确，正态噪声）：")
    print("      k        " + " ".join(f"{v:6d}" for v in k))
    print("      模拟偏差 " + " ".join(f"{v:6.2f}" for v in o))
    print("      nk/(n−k−1)" + " ".join(f"{v:6.2f}" for v in n * k / (n - k - 1)))
o = optimism(200, 1500, True, rng)
print("    n=200，异方差（噪声方差 = x₄²，x₄ 本身无关）：")
print("      模拟偏差 " + " ".join(f"{v:6.2f}" for v in o))
print(f"      从 p=3 到 p=4（加入 x₄）偏差增加 {o[4] - o[3]:.2f}（AIC 只按 1 计）；其他每加一个无关变量约增加 {np.mean(np.diff(o[4:])):.2f}")
print(f"    AIC 过拟合一个无关变量的概率 P(χ²₁ > 2) = {stats.chi2.sf(2, 1):.4f}；若该变量的真实惩罚应为 3：P(3χ²₁ > 2) = {stats.chi2.sf(2 / 3, 1):.4f}")

# ---------------------------------------------------------------
print("\n[9] BIC 的 Laplace 近似与 NML 复杂度（伯努利）")
for n, k in [(20, 6), (200, 60), (2000, 600)]:
    ph = k / n; ll = k * np.log(ph) + (n - k) * np.log(1 - ph)
    exact_u = special.betaln(k + 1, n - k + 1)                       # 均匀先验
    exact_j = special.betaln(k + 0.5, n - k + 0.5) - special.betaln(0.5, 0.5)   # Jeffreys 先验
    bic = ll - 0.5 * np.log(n)
    lap = bic + 0.5 * np.log(2 * np.pi) + 0.5 * np.log(ph * (1 - ph))
    print(f"    n={n:<5} k={k:<4}：log p(y) 精确（均匀先验）{exact_u:.4f}，Jeffreys 先验 {exact_j:.4f}；ℓ−½log n = {bic:.4f}（差 {exact_u - bic:+.4f}）；完整 Laplace {lap:.4f}（差 {exact_u - lap:+.5f}）")

def nml_logC(n):
    k = np.arange(n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lt = special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1) \
            + np.where(k > 0, k * np.log(k / n), 0) + np.where(k < n, (n - k) * np.log((n - k) / n), 0)
    return special.logsumexp(lt)

print(f"    n=3：C₃ = 1 + 4/9 + 4/9 + 1 = {np.exp(nml_logC(3)):.4f}（26/9 = {26 / 9:.4f}），log₂C₃ = {nml_logC(3) / np.log(2):.4f} 比特")
for n in [3, 10, 100, 1000, 10000]:
    lc = nml_logC(n) / np.log(2); asy = 0.5 * np.log2(n * np.pi / 2)
    print(f"    n={n:<6}：log₂Cₙ = {lc:.4f} 比特，渐近 ½log₂(nπ/2) = {asy:.4f}，BIC 的 ½log₂n = {0.5 * np.log2(n):.4f}")

# ---------------------------------------------------------------
print("\n[10] AIC vs BIC：一致性与效率")

def select_sim(n, reps, beta_true, P, rng):
    """嵌套模型 p = 0..P（截距 + 前 p 个变量），返回 AIC/AICc/BIC 选出的 p 与样本外超额风险。"""
    kt = beta_true.size; ch = np.zeros((reps, 3), int); risk = np.zeros((reps, 4))
    for b in range(reps):
        X = rng.normal(size=(n, kt)); y = X @ beta_true + rng.normal(size=n)
        Z = np.column_stack([np.ones(n), X[:, :P]]); G = Z.T @ Z; h = Z.T @ y; yy = y @ y
        aic, aicc, bic, rk = [], [], [], []
        for p in range(P + 1):
            bh = np.linalg.solve(G[:p + 1, :p + 1], h[:p + 1]); rss = yy - bh @ h[:p + 1]
            k = p + 2; ll = -n / 2 * (np.log(2 * np.pi * rss / n) + 1)
            aic.append(-2 * ll + 2 * k); aicc.append(-2 * ll + 2 * k + 2 * k * (k + 1) / (n - k - 1)); bic.append(-2 * ll + k * np.log(n))
            full = np.zeros(kt); full[:p] = bh[1:]
            rk.append(bh[0] ** 2 + np.sum((full - beta_true) ** 2))         # 新 x ~ N(0, I) 时的超额风险
        ch[b] = [np.argmin(aic), np.argmin(aicc), np.argmin(bic)]
        risk[b] = [rk[ch[b, 0]], rk[ch[b, 1]], rk[ch[b, 2]], min(rk)]
    return ch, risk

bA = np.array([1.0, 0.5, 0.25])
print("    情形 A：真模型在候选集中（3 个非零系数 1, 0.5, 0.25；候选 p = 0..8）——选中 p=3 的频率")
print("      n      AIC     AICc    BIC")
for n in [50, 100, 200, 400, 1600]:
    ch, _ = select_sim(n, 400, np.concatenate([bA, np.zeros(5)]), 8, rng)
    print(f"      {n:<5}  {np.mean(ch[:, 0] == 3):.3f}   {np.mean(ch[:, 1] == 3):.3f}   {np.mean(ch[:, 2] == 3):.3f}")
bB = 1.0 / np.arange(1, 31)
print("    情形 B：真模型不在候选集中（β_j = 1/j，j=1..30；候选 p = 0..12）——样本外超额风险 ×n")
print("      n      AIC     BIC     事后最优   AIC 平均 p   BIC 平均 p")
for n in [50, 200, 800, 1600]:
    ch, rk = select_sim(n, 300, bB, 12, rng)
    print(f"      {n:<5}  {n * rk[:, 0].mean():6.2f}  {n * rk[:, 2].mean():6.2f}  {n * rk[:, 3].mean():6.2f}     {ch[:, 0].mean():5.2f}        {ch[:, 2].mean():5.2f}")
