"""F03 高维推断 I：选择后推断与去偏 Lasso。

[1] 先选变量再做 OLS 的 t 检验：覆盖率随候选数下降
[2] 选最大均值：手算截断正态枢轴量，选择性区间 vs 朴素区间的覆盖率
[3] 样本分割：功效代价的解析式与模拟；多次分割 p 值的聚合
[4] Lasso 的多面体引理（Lee et al. 2016）：选择性区间的覆盖率
[5] 去偏 Lasso：一步修正、节点回归、z 统计量与覆盖率随稀疏度
[6] 后双重选择（Belloni–Chernozhukov–Hansen）vs 单次选择 vs 交叉拟合的部分剔除
[7] 加密例子：300 个候选特征中找出真正有用的，并给置信区间

只用 numpy / scipy / scikit-learn。所有数据都是模拟的。
"""
import warnings
import numpy as np
from scipy import stats, optimize
from scipy.special import log_ndtr
from sklearn.linear_model import Lasso, LinearRegression

warnings.filterwarnings("ignore")
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(3)


def toeplitz_X(n, p, rho, rng):
    """列之间相关 Corr(x_j, x_k) = rho^|j-k|（AR(1) 递推生成），每列方差 1。"""
    Z = rng.standard_normal((n, p))
    X = np.empty_like(Z); X[:, 0] = Z[:, 0]
    for j in range(1, p):
        X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho ** 2) * Z[:, j]
    return X


def ols(X, y):
    """带截距之外的普通最小二乘：返回系数、标准误、残差自由度。"""
    n, k = X.shape
    G = np.linalg.inv(X.T @ X); b = G @ X.T @ y
    r = y - X @ b; s2 = r @ r / (n - k)
    return b, np.sqrt(s2 * np.diag(G)), n - k


def tn_cdf(x, mu, sd, a, b):
    """截断正态 N(mu, sd^2) 截在 [a, b] 上的分布函数，在对数尺度计算以免尾部下溢。"""
    x, a, b = (x - mu) / sd, (a - mu) / sd, (b - mu) / sd
    if a + b > 0:                                 # 截断区间在右尾：用生存函数 Q(t) = Φ(-t)
        la, lx, lb = log_ndtr(-a), log_ndtr(-x), log_ndtr(-b)
        return -np.expm1(lx - la) / -np.expm1(lb - la)
    la, lx, lb = log_ndtr(a), log_ndtr(x), log_ndtr(b)
    return -np.expm1(la - lx) * np.exp(lx - lb) / -np.expm1(la - lb)


def selective_ci(y, sd, a, b, alpha=0.05):
    """反解枢轴量 F_mu(y) = 1-α/2 与 α/2，得到条件（选择性）置信区间。F 对 mu 单调递减。"""
    f = lambda mu, q: tn_cdf(y, mu, sd, a, b) - q
    lo_b, hi_b = y - 60 * sd, y + 60 * sd                 # 截断很紧时区间可以非常宽；超出搜索范围记为 ±∞
    root = lambda q: (optimize.brentq(f, lo_b, hi_b, args=(q,)) if f(lo_b, q) * f(hi_b, q) < 0
                      else (-np.inf if f(lo_b, q) < 0 else np.inf))
    return root(1 - alpha / 2), root(alpha / 2)


# ---------------------------------------------------------------
print("[1] 先选后测：n = 100，所有候选特征都是纯噪声（真实系数全为 0）")
n, R = 100, 2000
for p in [1, 10, 50, 200]:
    cover = 0; tmax = []; pv_small = 0
    for r in range(R):
        X = rng.standard_normal((n, p)); y = rng.standard_normal(n)
        j = np.argmax(np.abs(X.T @ y))           # 选与 y 相关最强的那个特征
        b, se, df = ols(X[:, [j]], y)
        t = b[0] / se[0]; tmax.append(abs(t))
        q = stats.t.ppf(0.975, df)
        cover += abs(b[0] - 0) <= q * se[0]       # 真值是 0
        pv_small += 2 * stats.t.sf(abs(t), df) < 0.05
    print(f"    候选 p = {p:>3}：所选特征的 |t| 平均 {np.mean(tmax):.2f}，95% 区间覆盖率 {cover / R:.3f}，"
          f"「p < 0.05」的比例 {pv_small / R:.3f}")

# ---------------------------------------------------------------
print("\n[2] 选最大均值：手算截断正态枢轴量")
y1, y2 = 1.2, 0.5                                 # 两个策略的均值（以标准误为单位）
a = y2                                             # 选择事件 {y1 ≥ y2} 给出的截断下界 V- = y2
F0 = tn_cdf(y1, 0.0, 1.0, a, np.inf)
print(f"    y = ({y1}, {y2})，选中策略 1；截断区间 [{a}, ∞)")
print(f"    Φ(1.2) = {stats.norm.cdf(1.2):.4f}，Φ(0.5) = {stats.norm.cdf(0.5):.4f}")
print(f"    枢轴量 F_0(1.2) = (Φ(1.2) − Φ(0.5)) / (1 − Φ(0.5)) = {F0:.4f}；选择性单侧 p = {1 - F0:.4f}，朴素单侧 p = {stats.norm.sf(1.2):.4f}")
print(f"    对照 scipy.stats.truncnorm：F_0(1.2) = {stats.truncnorm.cdf(y1, a, np.inf):.6f}，手写对数尺度版本 {F0:.6f}")
lo, hi = selective_ci(y1, 1.0, a, np.inf)
print(f"    选择性 95% 区间 [{lo:.3f}, {hi:.3f}]，朴素区间 [{y1 - 1.96:.3f}, {y1 + 1.96:.3f}]")
for K in [2, 10, 50]:
    Rk = 4000; cn = cs = 0; ws = []
    for r in range(Rk):
        mu = np.zeros(K); y = mu + rng.standard_normal(K)
        i = np.argmax(y); lb = np.max(np.delete(y, i))
        cn += abs(y[i] - mu[i]) <= 1.96
        lo, hi = selective_ci(y[i], 1.0, lb, np.inf)
        cs += lo <= mu[i] <= hi; ws.append(hi - lo)
    print(f"    K = {K:>2} 个策略、真均值全为 0：朴素区间覆盖率 {cn / Rk:.3f}，选择性区间覆盖率 {cs / Rk:.3f}（宽度中位数 {np.sort(ws)[len(ws) // 2]:.2f}，朴素 3.92）")

# ---------------------------------------------------------------
print("\n[3] 样本分割的功效代价")
d, n = 0.3, 200
z_full, z_half = d * np.sqrt(n), d * np.sqrt(n / 2)
pw = lambda z: stats.norm.cdf(z - 1.96) + stats.norm.cdf(-z - 1.96)
print(f"    效应 δ = {d}σ，n = {n}：全样本 z = {z_full:.3f}，功效 {pw(z_full):.4f}；一半样本 z = {z_half:.3f}，功效 {pw(z_half):.4f}")
# 有 p 个候选、只有 1 个真信号：分割（前半选 top-3、后半 Bonferroni 检验）vs 全样本 Bonferroni（检验全部 p 个）
p, k, Rs = 50, 3, 20000
for d in [0.15, 0.25, 0.35]:
    zA = rng.standard_normal((Rs, p)); zA[:, 0] += d * np.sqrt(n / 2)    # 前半样本的 z 统计量
    zB = rng.standard_normal((Rs, p)); zB[:, 0] += d * np.sqrt(n / 2)    # 后半样本的 z 统计量
    top = np.argsort(-np.abs(zA), axis=1)[:, :k]
    sel = (top == 0).any(1)
    rej_split = sel & (np.abs(zB[:, 0]) > stats.norm.ppf(1 - 0.025 / k))
    zF = (zA + zB) / np.sqrt(2)                                         # 全样本 z
    rej_bonf = np.abs(zF[:, 0]) > stats.norm.ppf(1 - 0.025 / p)
    print(f"    δ = {d:.2f}：分割（选 top-{k} 再检验）功效 {rej_split.mean():.3f}，全样本 Bonferroni（{p} 个）功效 {rej_bonf.mean():.3f}，"
          f"预先指定的单个检验 {pw(d * np.sqrt(n)):.3f}")
pv = np.array([0.01, 0.30, 0.04, 0.02, 0.60])
print(f"    多次分割的 p 值 {pv}：中位数 {np.median(pv):.2f}，聚合 p = min(1, 2·中位数) = {min(1, 2 * np.median(pv)):.2f}")
for g in [0.2, 0.5]:
    print(f"      Meinshausen 分位数聚合 γ = {g}：Q_γ(p/γ) = {min(1, np.quantile(pv / g, g, method='inverted_cdf')):.3f}")

# ---------------------------------------------------------------
print("\n[4] Lasso 的多面体引理：固定 λ 下的选择性区间（σ 已知）")
def lasso_fit(X, y, lam_lee):
    """Lee et al. 的尺度 ½‖y − Xβ‖² + λ‖β‖₁ ⇔ sklearn 的 alpha = λ / n。"""
    m = Lasso(alpha=lam_lee / len(y), fit_intercept=False, tol=1e-12, max_iter=200000).fit(X, y)
    return m.coef_

def lasso_polyhedron(X, M, s, lam):
    """选择事件 {Ŝ = M, 符号 = s} 写成 A y ≤ b（Lee et al. 2016 引理 4.1–4.2）。"""
    XM, Xm = X[:, M], np.delete(X, M, axis=1)
    G = np.linalg.inv(XM.T @ XM); XMp = G @ XM.T                     # X_M 的伪逆
    P = XM @ XMp
    A0 = np.vstack([Xm.T @ (np.eye(len(X)) - P), -Xm.T @ (np.eye(len(X)) - P)]) / lam
    w = Xm.T @ XMp.T @ s
    b0 = np.r_[1 - w, 1 + w]
    A1 = -np.diag(s) @ XMp; b1 = -lam * np.diag(s) @ G @ s
    return np.vstack([A0, A1]), np.r_[b0, b1], XMp

def trunc_limits(A, b, y, eta, sigma):
    c = sigma ** 2 * eta / (sigma ** 2 * eta @ eta)
    z = y - c * (eta @ y)
    Ac, resid = A @ c, b - A @ z
    neg, pos = Ac < -1e-10, Ac > 1e-10                  # |Ac| ≈ 0 的约束与 η'y 无关
    lo = np.max(resid[neg] / Ac[neg]) if np.any(neg) else -np.inf
    hi = np.min(resid[pos] / Ac[pos]) if np.any(pos) else np.inf
    return lo, hi

n, p, sigma, lam = 50, 10, 1.0, 12.0
beta = np.zeros(p); beta[:2] = [0.6, -0.4]
X = toeplitz_X(n, p, 0.3, np.random.default_rng(40)); X /= np.linalg.norm(X, axis=0) / np.sqrt(n)
mu_true = X @ beta
cov_sel = cov_naive = tot = 0; width_sel = []; sd_list = []; ex_done = False
for r in range(1500):
    y = mu_true + sigma * rng.standard_normal(n)
    bh = lasso_fit(X, y, lam); M = np.flatnonzero(np.abs(bh) > 1e-10)
    if len(M) == 0: continue
    s = np.sign(bh[M]); A, b, XMp = lasso_polyhedron(X, M, s, lam)
    assert np.all(A @ y <= b + 1e-6)                                   # y 确实在多面体里
    for k_, j in enumerate(M):
        eta = XMp[k_]; target = eta @ mu_true                          # 子模型中的总体系数
        lo_t, hi_t = trunc_limits(A, b, y, eta, sigma)
        sd = sigma * np.linalg.norm(eta)
        lo, hi = selective_ci(eta @ y, sd, lo_t, hi_t)
        cov_sel += lo <= target <= hi; width_sel.append(hi - lo)
        cov_naive += abs(eta @ y - target) <= 1.96 * sd; tot += 1; sd_list.append(sd)
        if not ex_done:
            print(f"    第一次实验：选中 {[int(m_) for m_ in M]}，符号 {s.astype(int).tolist()}；变量 {j} 的 OLS 系数 η'y = {eta @ y:.3f}，截断 [{lo_t:.3f}, {hi_t:.3f}]，"
                  f"选择性区间 [{lo:.3f}, {hi:.3f}]，朴素 [{eta @ y - 1.96 * sd:.3f}, {eta @ y + 1.96 * sd:.3f}]")
            ex_done = True
print(f"    {tot} 个（实验 × 入选变量）：选择性区间覆盖率 {cov_sel / tot:.3f}，朴素区间 {cov_naive / tot:.3f}；"
      f"选择性区间宽度中位数 {np.sort(width_sel)[len(width_sel) // 2]:.2f}（朴素区间宽度中位数 {2 * 1.96 * np.median(sd_list):.2f}），{np.mean(np.isinf(width_sel)):.1%} 的区间有一端无界")

# ---------------------------------------------------------------
print("\n[5] 去偏 Lasso（van de Geer et al. 2014 的节点回归版本）")
# 手算：正交设计下去偏 = 回到 z
z = np.array([0.8, 0.25, -0.1]); lam_ = 0.3
bl = np.sign(z) * np.maximum(np.abs(z) - lam_, 0)
print(f"    正交设计：z = X'y/n = {z}，λ = {lam_} → Lasso {bl}，去偏 b̂ = β̂ + (z − β̂) = {bl + (z - bl)}")
S = np.array([[1, 0.6], [0.6, 1]]); c = np.array([0.9, 0.7]); lam_ = 0.2
bb = np.linalg.solve(S, c - lam_)                                   # 两个都入选且为正时的 KKT 解
# 对照：Lasso 只依赖 X'X/n 与 X'y/n，造一个 n = 2 的等价数据集（X'X/n = Σ̂，X'y/n = c）交给 sklearn 求解
L = np.linalg.cholesky(S); Xs = np.sqrt(2) * L.T; ys = np.linalg.solve(Xs.T, 2 * c)
b_sk = Lasso(alpha=lam_, fit_intercept=False, tol=1e-14, max_iter=100000).fit(Xs, ys).coef_
print(f"    sklearn 在等价数据上的 Lasso 解 {b_sk}，KKT 猜解 {bb}")
Theta = np.linalg.inv(S)
deb = bb + Theta @ (c - S @ bb)
print(f"    相关设计 Σ̂ = [[1, .6], [.6, 1]]，X'y/n = {c}，λ = {lam_}：Lasso β̂ = {bb}，Θ = Σ̂⁻¹ 的第一行 {Theta[0]}")
print(f"    去偏 b̂ = β̂ + Θ(X'y/n − Σ̂β̂) = {deb}，OLS Σ̂⁻¹X'y/n = {np.linalg.solve(S, c)}")
print(f"    节点回归：x1 对 x2 回归，γ = 0.6，τ² = 1 − 0.36 = {1 - 0.36:.2f}，Θ 第一行 = (1, −γ)/τ² = {np.array([1, -0.6]) / 0.64}")

def nodewise_row(X, j, lam_node):
    n = len(X); Xmj = np.delete(X, j, axis=1)
    g = Lasso(alpha=lam_node, fit_intercept=False, tol=1e-8, max_iter=20000).fit(Xmj, X[:, j]).coef_
    resid = X[:, j] - Xmj @ g
    tau2 = X[:, j] @ resid / n                                       # τ̂² = x_j'(x_j − X_{−j}γ̂)/n
    row = np.insert(-g, j, 1.0) / tau2
    return row

def debiased(X, y, lam, lam_node, js):
    n, p = X.shape
    bh = Lasso(alpha=lam, fit_intercept=False, tol=1e-8, max_iter=20000).fit(X, y).coef_
    r = y - X @ bh
    sig = np.sqrt(r @ r / max(n - np.sum(bh != 0), 1))
    Sig = X.T @ X / n; out = []
    for j in js:
        th = nodewise_row(X, j, lam_node)
        b = bh[j] + th @ X.T @ r / n
        se = sig * np.sqrt(th @ Sig @ th / n)
        out.append((bh[j], b, se))
    return out, sig

n, p, rho = 100, 200, 0.5
lam = np.sqrt(2 * np.log(p) / n); lam_node = lam / 2
print(f"    n = {n}，p = {p}，Toeplitz ρ = {rho}，λ = √(2 log p / n) = {lam:.3f}，节点回归 λ_j = λ/2；每种稀疏度 200 次重复")
for s0 in [3, 10, 25]:
    beta = np.zeros(p); beta[np.arange(s0) * 7 % p] = 1.0              # 非零系数放在 0, 7, 14, …（每个 1.0）
    zz = {0: [], 1: [], 199: []}; lass = []                             # 0 号：信号；1 号：紧挨信号的零系数；199 号：远离所有信号的零系数
    for r in range(200):
        X = toeplitz_X(n, p, rho, rng); y = X @ beta + rng.standard_normal(n)
        out, sig = debiased(X, y, lam, lam_node, list(zz))
        for (j, lst), (bl_, b_, se_) in zip(zz.items(), out):
            lst.append((b_ - beta[j]) / se_)
        lass.append(out[0][0])
    msg = "；".join(f"{nm} z 均值 {np.mean(zz[j]):+.2f}、标准差 {np.std(zz[j]):.2f}、覆盖率 {np.mean(np.abs(zz[j]) <= 1.96):.3f}"
                   for j, nm in [(0, "信号 0 号"), (1, "邻居 1 号"), (199, "远处 199 号")])
    print(f"    s = {s0:>2}（s·log p/√n = {s0 * np.log(p) / np.sqrt(n):.1f}）：0 号的 Lasso 估计平均 {np.mean(lass):.3f}（真值 1）")
    print(f"        {msg}")

# ---------------------------------------------------------------
print("\n[6] 处理效应：单次选择 vs 后双重选择 vs 交叉拟合部分剔除（DML）")
def lasso_sel(X, v, lam):
    return np.flatnonzero(Lasso(alpha=lam, fit_intercept=False, tol=1e-8, max_iter=20000).fit(X, v).coef_ != 0)

n, p, alpha_true = 200, 300, 0.5                                        # p > n：「把所有控制变量都放进去」的 OLS 不可行
gam = np.zeros(p); gam[:5] = 0.8                                        # 前 5 个控制变量强烈影响处理 d
bet = np.zeros(p); bet[:5] = 0.25                                       # 同样的变量温和地影响结果 y
est = {k_: [] for k_ in ["单次选择", "后双重选择", "DML 交叉拟合", "神谕（只控制前 5 个）"]}
cov = {k_: 0 for k_ in est}
lam = np.sqrt(2 * np.log(p) / n)
for r in range(300):
    X = toeplitz_X(n, p, 0.3, rng)
    d = X @ gam + rng.standard_normal(n)
    y = alpha_true * d + X @ bet + rng.standard_normal(n)
    # 单次选择：Lasso 回归 y ~ (d, X)，d 不罚（把 d 放大 100 倍，罚项相当于缩小 100 倍），再对 d + 入选变量做 OLS
    Sy = lasso_sel(np.c_[d * 100, X], y, lam); Sy = Sy[Sy > 0] - 1
    res = {"单次选择": ols(np.c_[d, X[:, Sy]], y)}
    S1 = lasso_sel(X, y, lam); S2 = lasso_sel(X, d, lam); U = np.union1d(S1, S2)
    res["后双重选择"] = ols(np.c_[d, X[:, U]], y)
    res["神谕（只控制前 5 个）"] = ols(np.c_[d, X[:, :5]], y)
    folds = np.arange(n) % 2; ry = np.empty(n); rd = np.empty(n)
    for f in (0, 1):
        tr, te = folds != f, folds == f
        for v, out_ in ((y, ry), (d, rd)):              # 后 Lasso：在训练折上选变量再 OLS 重拟合，减小收缩偏差
            Sv = lasso_sel(X[tr], v[tr], lam)
            bv = ols(X[tr][:, Sv], v[tr])[0] if len(Sv) else np.zeros(0)
            out_[te] = v[te] - X[te][:, Sv] @ bv
    a_dml = rd @ ry / (rd @ rd); e = ry - a_dml * rd
    res["DML 交叉拟合"] = (np.array([a_dml]), np.array([np.sqrt(np.sum(rd ** 2 * e ** 2)) / (rd @ rd)]), n)
    for k_, (b_, se_, _) in res.items():
        est[k_].append(b_[0]); cov[k_] += abs(b_[0] - alpha_true) <= 1.96 * se_[0]
for k_, v in est.items():
    v = np.array(v)
    print(f"    {k_:<12}：均值 {v.mean():.3f}（真值 {alpha_true}），偏差 {v.mean() - alpha_true:+.3f}，标准差 {v.std():.3f}，95% 区间覆盖率 {cov[k_] / 300:.3f}")
S5 = 0.3 ** np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
cdb, vd = gam[:5] @ S5 @ bet[:5], gam[:5] @ S5 @ gam[:5] + 1
print(f"    若 5 个混杂全部遗漏：偏差 = γ'Σβ / (γ'Σγ + 1) = {cdb:.3f} / {vd:.3f} = {cdb / vd:.3f}")

# ---------------------------------------------------------------
print("\n[7] 加密例子：n = 250 个代币截面，p = 300 个候选特征，真正有用的只有 5 个")
n, p = 250, 300
X = toeplitz_X(n, p, 0.6, np.random.default_rng(77)); X = (X - X.mean(0)) / X.std(0)
beta = np.zeros(p); true_idx = np.array([5, 40, 41, 120, 260]); beta[true_idx] = [0.35, 0.25, -0.25, 0.2, -0.3]
y = X @ beta + rng.standard_normal(n); y -= y.mean()
print(f"    信号 R² ≈ {np.var(X @ beta) / np.var(y):.3f}（假设的量级）")
lam = np.sqrt(2 * np.log(p) / n); lam_node = lam / 2
bh = Lasso(alpha=lam, fit_intercept=False).fit(X, y).coef_
sel = np.flatnonzero(bh); print(f"    Lasso（λ = √(2 log p / n) = {lam:.3f}）选中 {len(sel)} 个：{sel}")
b_o, se_o, df_o = ols(X[:, sel], y)
print(f"    手写 OLS 系数与 sklearn LinearRegression 的最大差 {np.max(np.abs(b_o - LinearRegression(fit_intercept=False).fit(X[:, sel], y).coef_)):.1e}")
pv_naive = 2 * stats.t.sf(np.abs(b_o / se_o), df_o)
fd_naive = np.sum((pv_naive < 0.05) & ~np.isin(sel, true_idx))
print(f"    朴素「选后 OLS」：p < 0.05 的有 {np.sum(pv_naive < 0.05)} 个，其中假发现 {fd_naive} 个")
out, sig = debiased(X, y, lam, lam_node, range(p))
b = np.array([o[1] for o in out]); se = np.array([o[2] for o in out])
zz = b / se; pvals = 2 * stats.norm.sf(np.abs(zz))
cover = np.mean(np.abs(b - beta) <= 1.96 * se)
bonf = np.flatnonzero(pvals < 0.05 / p)
order = np.argsort(pvals); bh_k = np.max(np.r_[0, np.flatnonzero(pvals[order] <= 0.05 * np.arange(1, p + 1) / p) + 1])
bhsel = np.sort(order[:bh_k])
print(f"    σ̂ = {sig:.3f}；去偏 Lasso 的 300 个 95% 区间覆盖真值的比例 {cover:.3f}")
print(f"    Bonferroni（0.05/300）发现：{bonf}；BH（q = 0.05）发现：{bhsel}；真信号 {true_idx}")
for j in true_idx:
    print(f"      特征 {j:>3}：真值 {beta[j]:+.2f}，Lasso {bh[j]:+.3f}，去偏 {b[j]:+.3f} ± {1.96 * se[j]:.3f}，p = {pvals[j]:.2e}")
