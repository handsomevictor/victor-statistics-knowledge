"""B17 可解释性 —— 不纯度重要性（MDI）的偏差 vs 置换重要性 vs 删列重要性、相关特征如何分摊重要性、
PDP / ICE / ALE（与 sklearn.inspection 对照）、精确 Shapley 值（枚举所有特征子集）与其性质、KernelSHAP、LIME 的不稳定性、全局代理模型。
运行：python B17_interpretability.py   （Python 3.13+，numpy、scikit-learn；环境中没有 shap / lime 库，这里从定义出发实现，见 QUESTIONS.md）
数据均为模拟，非真实数据。
"""
from itertools import combinations
from math import factorial
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(117)
NAMES = ["x1", "x2", "x3", "x4", "x5"]
def make(r, n, rho=0.0):
    """y = 2·x1 + 1.5·sin(2·x2) + x3·x4 + ε；x5 与 x1 的相关系数为 ρ，但对 y 没有直接作用"""
    X = r.uniform(-2, 2, (n, 5)); X[:, 4] = rho * X[:, 0] + np.sqrt(1 - rho**2) * r.uniform(-2, 2, n)
    return X, 2 * X[:, 0] + 1.5 * np.sin(2 * X[:, 1]) + X[:, 2] * X[:, 3] + 0.3 * r.normal(size=n)

# ---------- 1. 三种特征重要性 ----------
def perm_imp(model, X, y, r, reps=10):                                            # 置换重要性：打乱一列后 R² 的下降
    base = r2_score(y, model.predict(X)); out = np.zeros((X.shape[1], reps))
    for j in range(X.shape[1]):
        for k in range(reps):
            Xp = X.copy(); Xp[:, j] = r.permutation(Xp[:, j]); out[j, k] = base - r2_score(y, model.predict(Xp))
    return out.mean(1)
gbm = lambda: GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=0)
print("[1] 特征重要性（GBM，训练 2 000 / 测试 2 000；真实模型 y = 2x1 + 1.5 sin(2x2) + x3·x4，x5 无直接作用）")
for rho in [0.0, 0.95]:
    Xtr, ytr = make(np.random.default_rng(1), 2000, rho); Xte, yte = make(np.random.default_rng(2), 2000, rho)
    m = gbm().fit(Xtr, ytr); pi = perm_imp(m, Xte, yte, np.random.default_rng(3)); base = r2_score(yte, m.predict(Xte))
    drop = [base - r2_score(yte, gbm().fit(np.delete(Xtr, j, 1), ytr).predict(np.delete(Xte, j, 1))) for j in range(5)]
    sk = permutation_importance(m, Xte, yte, n_repeats=10, random_state=0, scoring="r2").importances_mean
    print(f"    ρ(x1, x5) = {rho}：测试 R² {base:.3f}")
    for nm, v in [("MDI（不纯度）", m.feature_importances_), ("置换（自写）", pi), ("置换（sklearn）", sk), ("删列重训", drop)]:
        print(f"      {nm:<12}" + "  ".join(f"{n_}={x:.3f}" for n_, x in zip(NAMES, v)))
# MDI 偏向取值多的特征：加入两个纯噪声特征（一个连续、一个二值），用完全生长的随机森林
r = np.random.default_rng(4); Xb, yb = make(r, 1000); Xb = np.c_[Xb, r.normal(size=1000), r.integers(0, 2, 1000)]
Xbt, ybt = make(np.random.default_rng(5), 1000); Xbt = np.c_[Xbt, np.random.default_rng(6).normal(size=1000), np.random.default_rng(7).integers(0, 2, 1000)]
rf = RandomForestRegressor(200, random_state=0, n_jobs=-1).fit(Xb, yb)
pr = permutation_importance(rf, Xbt, ybt, n_repeats=10, random_state=0).importances_mean
print(f"    噪声特征（连续 / 二值）：随机森林 MDI {rf.feature_importances_[5]:.3f} / {rf.feature_importances_[6]:.4f}，"
      f"测试集置换重要性 {pr[5]:+.4f} / {pr[6]:+.4f}（真正有用的 x4：MDI {rf.feature_importances_[3]:.3f}，置换 {pr[3]:.3f}）")

# ---------- 2. PDP、ICE、ALE ----------
Xtr, ytr = make(np.random.default_rng(1), 2000, 0.0); m = gbm().fit(Xtr, ytr)
grid = np.linspace(-1.8, 1.8, 13)
def ice(model, X, j, grid):
    out = np.empty((len(X), len(grid)))
    for g, v in enumerate(grid):
        Xg = X.copy(); Xg[:, j] = v; out[:, g] = model.predict(Xg)
    return out
pd_own = ice(m, Xtr, 2, grid).mean(0)
pd_sk = partial_dependence(m, Xtr, [2], grid_resolution=13, custom_values={2: grid}, kind="average", method="brute")["average"][0]
I3 = ice(m, Xtr, 2, grid); slope = (I3[:, -1] - I3[:, 0]) / (grid[-1] - grid[0])
print(f"[2] x3 的 PDP：自写与 sklearn.inspection.partial_dependence 最大差 {np.abs(pd_own - pd_sk).max():.1e}；PDP 的范围 {np.ptp(pd_own):.2f}（近似平坦）")
print(f"    但 ICE 斜率与 x4 的相关系数 {np.corrcoef(slope, Xtr[:, 3])[0, 1]:.3f}，ICE 斜率的标准差 {slope.std():.2f}：交互作用被平均掉了")
for j, f_true in [(0, lambda v: 2 * v), (1, lambda v: 1.5 * np.sin(2 * v))]:
    pdj = ice(m, Xtr, j, grid).mean(0)
    print(f"    {NAMES[j]} 的 PDP（中心化）与真实函数（中心化）的最大差 {np.abs((pdj - pdj.mean()) - (f_true(grid) - f_true(grid).mean())).max():.3f}")
def ale(model, X, j, K=12):
    """累积局部效应：在 x_j 的分位数区间内，只对落在该区间的样本计算预测差，再累加并中心化"""
    q = np.quantile(X[:, j], np.linspace(0, 1, K + 1)); eff = np.zeros(K); cnt = np.zeros(K)
    b = np.clip(np.searchsorted(q, X[:, j], side="right") - 1, 0, K - 1)
    for k in range(K):
        S = X[b == k]
        if len(S) == 0:
            continue
        Hi, Lo = S.copy(), S.copy(); Hi[:, j] = q[k + 1]; Lo[:, j] = q[k]; eff[k] = (model.predict(Hi) - model.predict(Lo)).mean(); cnt[k] = len(S)
    acc = np.r_[0, np.cumsum(eff)]; mid = 0.5 * (acc[1:] + acc[:-1])
    return q, acc - np.sum(mid * cnt) / cnt.sum()
Xc, yc = make(np.random.default_rng(8), 3000, 0.95); mc = gbm().fit(Xc, yc)
pd5 = ice(mc, Xc, 4, np.linspace(-1.8, 1.8, 13)).mean(0); q5, a5 = ale(mc, Xc, 4)
pd1 = ice(mc, Xc, 0, np.linspace(-1.8, 1.8, 13)).mean(0); q1, a1 = ale(mc, Xc, 0)
print(f"    ρ = 0.95 时（x5 对 y 无直接作用）：x5 的 PDP 范围 {np.ptp(pd5):.2f}，ALE 范围 {np.ptp(a5):.2f}；x1 的 PDP 范围 {np.ptp(pd1):.2f}，ALE 范围 {np.ptp(a1):.2f}（真实 2·x1 在 [−1.8, 1.8] 上的范围 7.2）")
off = np.mean(np.abs(np.repeat(Xc[:, :1], 13, 1) - np.linspace(-1.8, 1.8, 13)[None]) > 1.0)
print(f"    PDP 在 x5 的网格上评估时，{100 * off:.0f}% 的（样本, 网格点）组合中 x1 与 x5 相差超过 1（训练数据中这种组合几乎不存在）")

# ---------- 3. Shapley 值 ----------
def shapley_exact(f, x, B):
    """干预式（interventional）Shapley 值：v(S) = E_B[f(x_S, X_{S̄})]，枚举全部 2^p 个子集"""
    p = len(x); v = {}
    for k in range(p + 1):
        for S in combinations(range(p), k):
            Z = B.copy(); Z[:, list(S)] = x[list(S)]; v[S] = f(Z).mean()
    phi = np.zeros(p)
    for j in range(p):
        for k in range(p):
            for S in combinations([i for i in range(p) if i != j], k):
                w = factorial(k) * factorial(p - k - 1) / factorial(p); phi[j] += w * (v[tuple(sorted(S + (j,)))] - v[S])
    return phi, v[()], v[tuple(range(p))]
B = Xtr[np.random.default_rng(9).choice(len(Xtr), 200, replace=False)]; x0 = np.array([1.0, 0.8, 1.5, -1.2, 0.3])
phi, base, fx = shapley_exact(m.predict, x0, B)
print(f"[3] x = {x0}：精确 Shapley 值 φ = {phi.round(3)}；基准 E f = {base:.3f}，f(x) = {fx:.3f}；Σφ = {phi.sum():.4f} = f(x) − E f = {fx - base:.4f}（有效性）")
f_true = lambda Z: 2 * Z[:, 0] + 1.5 * np.sin(2 * Z[:, 1]) + Z[:, 2] * Z[:, 3]; pht, bt, ft = shapley_exact(f_true, x0, B)
print(f"    对照：真实函数（无噪声）的 Shapley 值 {pht.round(3)}，f(x) − E f = {ft - bt:.3f}；交互项 x3·x4 = {x0[2] * x0[3]:.2f} 由 x3、x4 大致平分。"
      f"GBM 在这个点上低估了交互作用（φ3 + φ4 = {phi[2] + phi[3]:.2f} 对 {pht[2] + pht[3]:.2f}）：SHAP 解释的是模型，不是真相")
lin = LinearRegression().fit(Xtr, ytr); phl, _, _ = shapley_exact(lin.predict, x0, B)
print(f"    线性模型：精确 Shapley 与闭式 β_j (x_j − E x_j) 的最大差 {np.abs(phl - lin.coef_ * (x0 - B.mean(0))).max():.1e}")
def kernel_shap(f, x, B, M, r):
    """KernelSHAP：随机抽取特征子集，用 Shapley 核加权最小二乘拟合 v(S) ≈ φ0 + Σ_{j∈S} φ_j，并约束 Σφ = f(x) − φ0"""
    p = len(x); f0 = f(B).mean(); fx = f(x[None])[0]
    ks = np.arange(1, p); pk = (p - 1) / (ks * (p - ks)); pk /= pk.sum()                # 子集大小的抽样分布 ∝ Shapley 核 × 组合数
    Zs = np.zeros((M, p)); vs = np.zeros(M)
    for i in range(M):
        k = r.choice(ks, p=pk); S = r.choice(p, k, replace=False); Zs[i, S] = 1
        Zb = B.copy(); Zb[:, S] = x[S]; vs[i] = f(Zb).mean() - f0
    A = Zs[:, :-1] - Zs[:, [-1]]; t = vs - Zs[:, -1] * (fx - f0)                    # 消去最后一个 φ 以满足有效性约束
    ph = np.linalg.lstsq(A, t, rcond=None)[0]; return np.r_[ph, fx - f0 - ph.sum()]
for M in [10, 30, 100, 300]:
    errs = [np.abs(kernel_shap(m.predict, x0, B, M, np.random.default_rng(s_)) - phi).max() for s_ in range(10)]
    print(f"    KernelSHAP，{M:3d} 个子集样本：与精确值的最大绝对误差（10 次的平均）{np.mean(errs):.3f}")

# ---------- 4. LIME ----------
def lime(f, x, width, n, r, scale):
    """在 x 附近高斯扰动，按 exp(−d²/width²) 加权，拟合加权岭回归；返回局部系数"""
    Z = x + scale * r.normal(size=(n, len(x))); d = np.sqrt((((Z - x) / scale) ** 2).sum(1)); w = np.exp(-d**2 / width**2)
    return Ridge(alpha=1e-3).fit(Z, f(Z), sample_weight=w).coef_
sc = Xtr.std(0); true_grad = np.array([2, 3 * np.cos(2 * x0[1]), x0[3], x0[2], 0])
print(f"[4] LIME 在 x 处的局部系数（真实梯度 {true_grad.round(2)}）：")
for width in [0.5, 1.0, 3.0]:
    C = np.array([lime(m.predict, x0, width, 500, np.random.default_rng(s_), sc) for s_ in range(20)])
    print(f"    核宽度 {width}：20 次的均值 {C.mean(0).round(2)}，标准差 {C.std(0).round(2)}")

# ---------- 5. 全局代理模型 ----------
pred = m.predict(Xtr); Xte, yte = make(np.random.default_rng(2), 2000)
for d in [2, 3, 5]:
    sur = DecisionTreeRegressor(max_depth=d, random_state=0).fit(Xtr, pred)
    print(f"[5] 深度 {d} 的决策树代理：对 GBM 预测的保真度 R² {r2_score(m.predict(Xte), sur.predict(Xte)):.3f}（GBM 自身对 y 的测试 R² {r2_score(yte, m.predict(Xte)):.3f}）")
