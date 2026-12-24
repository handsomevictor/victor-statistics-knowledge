"""G07 低秩方法：SVD 与 Eckart–Young、低秩何时成立、核范数与矩阵补全（soft-impute）、相变、
交替最小二乘（显式 / 隐式反馈）、鲁棒 PCA（主成分追踪）、压缩感知（基追踪、相变、Lasso）、缺失非随机下的补全偏差。

只用 numpy / scipy / scikit-learn。场景：交易所的「用户 × 代币」交互矩阵、多交易所报价矩阵、期限结构矩阵。
全部数据由模拟生成，数值只说明方法，不代表任何真实市场。
"""
import time
import numpy as np
from scipy import optimize, stats
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge, Lasso

np.set_printoptions(precision=4, suppress=True)
T0 = time.time()


def svt(Y, lam):
    """奇异值软阈值：核范数的近端算子 prox_{λ||·||_*}(Y)。返回 (Z, 秩)。"""
    U, d, Vt = np.linalg.svd(Y, full_matrices=False)
    s = np.maximum(d - lam, 0.0)
    k = int((s > 0).sum())
    return (U[:, :k] * s[:k]) @ Vt[:k], k


def soft_impute(X, mask, lam, Z=None, iters=500, tol=1e-7, W=None):
    """soft-impute：Z ← SVT_λ(P_Ω(X) + P_Ω⊥(Z))。W（0–1 权重）不为 None 时做加权版本。"""
    Z = np.zeros_like(X) if Z is None else Z.copy()
    for t in range(iters):
        Y = np.where(mask, X, Z) if W is None else W * X + (1 - W) * Z
        Zn, k = svt(Y, lam)
        ch = np.linalg.norm(Zn - Z) ** 2 / max(np.linalg.norm(Z) ** 2, 1e-12)
        Z = Zn
        if ch < tol:
            break
    return Z, k, t + 1


def si_objective(X, mask, Z, lam):
    return 0.5 * np.sum((X - Z)[mask] ** 2) + lam * np.linalg.svd(Z, compute_uv=False).sum()


def als(X, mask, k, lam, iters=30, W=None, Q=None, seed=0, trace=False):
    """交替最小二乘：每一步都是 n（或 m）个并行的 k 维岭回归。W 为每个元素的权重（默认 = 观测指示）。"""
    n, m = X.shape
    W = mask.astype(float) if W is None else W
    if Q is None:
        Q = np.random.default_rng(seed).normal(0, 1, (m, k)) / np.sqrt(k)
    Q = Q.copy(); P = np.zeros((n, k)); hist = []
    WX = W * np.where(mask, X, 0.0); I = lam * np.eye(k)
    for t in range(iters):
        G = (W @ (Q[:, :, None] * Q[:, None, :]).reshape(m, k * k)).reshape(n, k, k) + I   # Σ_i w_ui q_i q_iᵀ + λI
        P = np.linalg.solve(G, (WX @ Q)[..., None])[..., 0]
        G = (W.T @ (P[:, :, None] * P[:, None, :]).reshape(n, k * k)).reshape(m, k, k) + I
        Q = np.linalg.solve(G, (WX.T @ P)[..., None])[..., 0]
        if trace:
            hist.append(0.5 * np.sum(W * (np.where(mask, X, 0.0) - P @ Q.T) ** 2) + 0.5 * lam * (np.sum(P ** 2) + np.sum(Q ** 2)))
    return (P, Q, hist) if trace else P @ Q.T


def rmse(A, B, sel):
    return float(np.sqrt(np.mean((A - B)[sel] ** 2)))


# =====================================================================
print("[1] SVD 与 Eckart–Young")
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, d, Vt = np.linalg.svd(A)
A1 = d[0] * np.outer(U[:, 0], Vt[0])
print(f"    A = [[3,0],[4,5]]：AᵀA 的特征值 {np.linalg.eigvalsh(A.T @ A)[::-1]}，奇异值 σ = {d}（√45 = {np.sqrt(45):.4f}，√5 = {np.sqrt(5):.4f}）")
print(f"    v₁ = {np.abs(Vt[0])}，u₁ = {np.abs(U[:, 0])}（= (1,3)/√10）")
print(f"    秩 1 近似 A₁ = σ₁u₁v₁ᵀ =\n{A1}")
print(f"    ‖A − A₁‖_F = {np.linalg.norm(A - A1):.4f}，‖A − A₁‖₂ = {np.linalg.norm(A - A1, 2):.4f}，都等于 σ₂；‖A‖_F² = {np.sum(A**2):.0f} = σ₁² + σ₂²")
rng = np.random.default_rng(1)
n1, n2, k = 60, 40, 5
G = rng.normal(size=(n1, n2)) @ np.diag(0.8 ** np.arange(n2)) @ np.linalg.qr(rng.normal(size=(n2, n2)))[0]
Ug, dg, Vgt = np.linalg.svd(G, full_matrices=False)
Gk = (Ug[:, :k] * dg[:k]) @ Vgt[:k]
tsvd = TruncatedSVD(n_components=k, algorithm="arpack", random_state=0).fit(G)
Gsk = tsvd.transform(G) @ tsvd.components_
rand_err = []
for _ in range(2000):                       # 随机的秩 5 近似：把 G 投影到随机的 5 维列空间 / 行空间
    Wq = np.linalg.qr(rng.normal(size=(n2, k)))[0]
    rand_err.append(np.linalg.norm(G - G @ Wq @ Wq.T))
print(f"    60×40 矩阵、k = 5：截断 SVD 误差² = {np.linalg.norm(G - Gk)**2:.4f}，Σ_{{i>5}} σᵢ² = {np.sum(dg[k:]**2):.4f}；"
      f"sklearn TruncatedSVD 重构与之相差 {np.abs(Gsk - Gk).max():.1e}")
print(f"    2000 个随机秩 5 近似的误差 / 最优误差：最小 {min(rand_err) / np.linalg.norm(G - Gk):.3f}（都 > 1）")

# =====================================================================
print("\n[2] 低秩何时成立：四种矩阵的奇异值谱（达到 90% / 99% 能量所需的成分数）")
rng = np.random.default_rng(2)
Tn, N = 500, 100


def ncomp(M, q):
    s = np.linalg.svd(M - M.mean(0), compute_uv=False) ** 2
    return int(np.searchsorted(np.cumsum(s) / s.sum(), q) + 1)


F = rng.normal(size=(Tn, 3)) * np.array([2.0, 1.0, 0.7]); B = rng.normal(size=(N, 3))
mats = {
    "因子收益（3 因子 + 特质噪声）": F @ B.T + 0.8 * rng.normal(size=(Tn, N)),
    "期限结构（500 天 × 100 个期限，光滑曲线）": None,
    "二值交互 1{uᵀv > 0}（秩 3 的符号）": None,
    "独立噪声": rng.normal(size=(Tn, N)),
}
tau = np.linspace(0.02, 1.0, N)                    # 期限（年）
lv, sl, cu = [np.cumsum(rng.normal(0, s, Tn)) + c for s, c in [(0.002, 0.06), (0.003, -0.02), (0.003, 0.01)]]
lam_ns = 0.5
load2 = (1 - np.exp(-tau / lam_ns)) / (tau / lam_ns); load3 = load2 - np.exp(-tau / lam_ns)
mats["期限结构（500 天 × 100 个期限，光滑曲线）"] = lv[:, None] + sl[:, None] * load2 + cu[:, None] * load3 + 0.0005 * rng.normal(size=(Tn, N))
mats["二值交互 1{uᵀv > 0}（秩 3 的符号）"] = (rng.normal(size=(Tn, 3)) @ rng.normal(size=(3, N)) > 0).astype(float)
for nm, M in mats.items():
    print(f"    {nm:<28s} 90%：{ncomp(M, 0.90):>3d}   99%：{ncomp(M, 0.99):>3d}")

print("    噪声边与最优截断：200 用户 × 80 代币，信号奇异值 θ = (80, 50, 30, 12)，噪声 σ = 1")
rng = np.random.default_rng(3)
n, m, theta = 200, 80, np.array([80.0, 50.0, 30.0, 12.0])
Uq = np.linalg.qr(rng.normal(size=(n, 4)))[0]; Vq = np.linalg.qr(rng.normal(size=(m, 4)))[0]
Lt = (Uq * theta) @ Vq.T
Xo = Lt + rng.normal(size=(n, m))
Uo, do, Vot = np.linalg.svd(Xo, full_matrices=False)
edge = np.sqrt(n) + np.sqrt(m)
pred = np.sqrt((theta**2 + n) * (theta**2 + m)) / theta
print(f"    噪声边 √n + √m = {edge:.2f}；可检测门槛 (nm)^(1/4) = {(n * m) ** 0.25:.2f}")
print(f"    观测奇异值前 6 个 {do[:6]}；理论 √((θ²+n)(θ²+m))/θ = {pred}")
errs = [np.linalg.norm((Uo[:, :kk] * do[:kk]) @ Vot[:kk] - Lt) for kk in range(9)]
print(f"    截断秩 k = 0..8 时 ‖X̂_k − L‖_F：{np.round(errs, 2)}；最优 k = {int(np.argmin(errs))}（真实秩 4）")
reps = []
for s in range(200):
    r2 = np.random.default_rng(1000 + s); Xr = Lt + r2.normal(size=(n, m))
    Ur, dr, Vr = np.linalg.svd(Xr, full_matrices=False)
    reps.append([np.linalg.norm((Ur[:, :kk] * dr[:kk]) @ Vr[:kk] - Lt) for kk in (3, 4)] + [dr[0]])
reps = np.array(reps)
print(f"    200 次重复：k = 3 的误差均值 {reps[:, 0].mean():.2f}，k = 4 的误差均值 {reps[:, 1].mean():.2f}；"
      f"k = 4 更好的比例 {np.mean(reps[:, 1] < reps[:, 0]):.2f}；最大奇异值均值 {reps[:, 2].mean():.2f}（理论 {pred[0]:.2f}）")

# =====================================================================
print("\n[3] 只缺一个元素的 2×2 矩阵：核范数最小的补全 vs 秩 1 补全")


def nuc22(a, b, c, x):
    return np.sqrt(a * a + b * b + c * c + x * x + 2 * abs(a * x - b * c))


for (a, b, c) in [(1, 1, 1), (1, 2, 3), (3, 2, 1)]:
    res = optimize.minimize_scalar(lambda x: nuc22(a, b, c, x), bounds=(-20, 20), method="bounded", options={"xatol": 1e-10})
    x1 = b * c / a
    xs = x1 if a * a >= b * c else a
    print(f"    [[{a},{b}],[{c},x]]：秩 1 补全 x = bc/a = {x1:.4f}（核范数 {nuc22(a, b, c, x1):.4f}）；"
          f"核范数最小点 x* = {res.x:.4f}（核范数 {res.fun:.4f}，公式给出 {xs:.4f}）；数值核范数 {np.linalg.svd([[a, b], [c, res.x]], compute_uv=False).sum():.4f}")

# =====================================================================
print("\n[4] 奇异值软阈值与 soft-impute：400 用户 × 120 代币，秩 4，噪声 0.3")
Ys = np.array([[3.0, 0.0], [4.0, 5.0]])
Zs, _ = svt(Ys, 1.0)
print(f"    算例：SVT₁(A) 的奇异值 {np.linalg.svd(Zs, compute_uv=False)}（= σ − 1）")
rng = np.random.default_rng(4)
Yr = rng.normal(size=(30, 20)); lam = 3.0
Zr, kr = svt(Yr, lam)
Uz, dz, Vzt = np.linalg.svd(Zr, full_matrices=False)
Gm = (Yr - Zr) / lam
print(f"    最优性条件 (Y − Z)/λ ∈ ∂‖Z‖_*：谱范数 {np.linalg.norm(Gm, 2):.6f} ≤ 1，"
      f"U_kᵀ(Y−Z)V_k/λ 与单位阵的最大差 {np.abs(Uz[:, :kr].T @ Gm @ Vzt[:kr].T - np.eye(kr)).max():.1e}（k = {kr}）")
n, m, r, sig = 400, 120, 4, 0.3
Ut = rng.normal(size=(n, r)); Vt_ = rng.normal(size=(m, r)); L = Ut @ Vt_.T / np.sqrt(r)
X = L + sig * rng.normal(size=L.shape)
for p in [0.05, 0.10, 0.20]:
    mask = rng.random(L.shape) < p; test = ~mask
    val = mask & (rng.random(L.shape) < 0.1); train = mask & ~val
    cm = np.array([X[mask[:, j], j].mean() if mask[:, j].any() else 0.0 for j in range(m)])
    Uz0, dz0, Vz0 = np.linalg.svd(np.where(mask, X, 0) / p, full_matrices=False)
    Z0 = (Uz0[:, :r] * dz0[:r]) @ Vz0[:r]
    best = (np.inf, None, None); Zw = None
    for lam in np.array([8, 6, 4, 3, 2, 1.5]) * np.sqrt(p / 0.1):      # λ 从大到小，热启动
        Zw, kl, _ = soft_impute(X, train, lam, Z=Zw, iters=150, tol=1e-5)
        e = rmse(Zw, X, val)
        if e < best[0]:
            best = (e, lam, Zw)
    Zsi, ksi, itsi = soft_impute(X, mask, best[1], Z=best[2], iters=300, tol=1e-6)
    Zal = als(X, mask, r, 1.0, iters=30)
    print(f"    p = {p:.2f}：列均值 {rmse(cm[None, :], L, test):.3f}  补零后截断 SVD {rmse(Z0, L, test):.3f}  "
          f"soft-impute(λ={best[1]:.2f}, 解的秩 {ksi}) {rmse(Zsi, L, test):.3f}  ALS(k=4) {rmse(Zal, L, test):.3f}   （未观测元素上的 RMSE，L 的标准差 {L.std():.2f}）")
mask = rng.random(L.shape) < 0.1
objs = []
Z = np.zeros_like(X)
for t in range(60):
    Z, _ = svt(np.where(mask, X, Z), 3.0); objs.append(si_objective(X, mask, Z, 3.0))
print(f"    soft-impute 目标函数单调下降：{np.all(np.diff(objs) <= 1e-9)}；第 1、10、60 步 {objs[0]:.1f}、{objs[9]:.1f}、{objs[-1]:.1f}")

# =====================================================================
print("\n[5] 相变：无噪声 40×40，秩 r × 观测比例 p，相对误差 < 1e-2 视为成功（2 次重复的成功率）")
rng = np.random.default_rng(5)
n = 40; ps = np.round(np.arange(0.1, 0.95, 0.1), 1)
print("    p     " + "  ".join(f"{p:.1f}" for p in ps) + "      自由度比 r(2n−r)/n²")
for meth in ["soft-impute", "ALS(已知秩)"]:
    print(f"    —— {meth}")
    for r in [1, 2, 4, 6]:
        row = []
        for p in ps:
            ok = 0
            for rep in range(2):
                Lr = rng.normal(size=(n, r)) @ rng.normal(size=(r, n)); mk = rng.random((n, n)) < p
                if meth == "soft-impute":
                    Z = np.zeros_like(Lr); lam0 = np.linalg.norm(np.where(mk, Lr, 0), 2)
                    for lam in lam0 * 0.6 ** np.arange(1, 22):
                        Z, _, _ = soft_impute(Lr, mk, lam, Z, iters=25, tol=1e-10)
                else:
                    Z = als(Lr, mk, r, 1e-6, iters=60, seed=rep)
                ok += np.linalg.norm(Z - Lr) / np.linalg.norm(Lr) < 1e-2
            row.append(ok / 2)
        print(f"    r={r}   " + "  ".join(f"{v:.1f}" for v in row) + f"      {r * (2 * n - r) / n**2:.3f}")

# =====================================================================
print("\n[6] 交替最小二乘（ALS）")
R3 = np.array([[5, 3, 0], [4, 0, 1], [0, 1, 2]], float); M3 = R3 > 0
q = np.ones(3); lam = 1.0
p_ = np.array([R3[u, M3[u]] @ q[M3[u]] / (q[M3[u]] @ q[M3[u]] + lam) for u in range(3)])
q_ = np.array([R3[M3[:, i], i] @ p_[M3[:, i]] / (p_[M3[:, i]] @ p_[M3[:, i]] + lam) for i in range(3)])
obj = lambda pp, qq: 0.5 * np.sum((R3 - np.outer(pp, qq))[M3] ** 2) + 0.5 * lam * (pp @ pp + qq @ qq)
print(f"    算例（3 用户 × 3 代币，秩 1，λ = 1，q⁽⁰⁾ = 1）：目标 {obj(np.zeros(3), q):.4f} → p 步后 {obj(p_, q):.4f} → q 步后 {obj(p_, q_):.4f}")
print(f"    p⁽¹⁾ = {p_}，q⁽¹⁾ = {q_}")
print(f"    缺失元素的预测：(1,3) = {p_[0] * q_[2]:.4f}，(2,2) = {p_[1] * q_[1]:.4f}，(3,1) = {p_[2] * q_[0]:.4f}")
pp, qq = p_.copy(), q_.copy()
for t in range(200):
    pp = np.array([R3[u, M3[u]] @ qq[M3[u]] / (qq[M3[u]] @ qq[M3[u]] + lam) for u in range(3)])
    qq = np.array([R3[M3[:, i], i] @ pp[M3[:, i]] / (pp[M3[:, i]] @ pp[M3[:, i]] + lam) for i in range(3)])
print(f"    收敛后目标 {obj(pp, qq):.4f}，预测 (1,3) = {pp[0] * qq[2]:.4f}，(2,2) = {pp[1] * qq[1]:.4f}，(3,1) = {pp[2] * qq[0]:.4f}")
rng = np.random.default_rng(6)
Qr = rng.normal(size=(15, 3)); yr = rng.normal(size=15)
own = np.linalg.solve(Qr.T @ Qr + 2.0 * np.eye(3), Qr.T @ yr)
skl = Ridge(alpha=2.0, fit_intercept=False).fit(Qr, yr).coef_
print(f"    单个用户的子问题 = 岭回归：手写解与 sklearn Ridge 的最大差 {np.abs(own - skl).max():.1e}")
n, m, r = 500, 200, 5
Ut = rng.normal(size=(n, r)); Vt_ = rng.normal(size=(m, r)); L = Ut @ Vt_.T / np.sqrt(r)
X = L + 0.5 * rng.normal(size=L.shape); mask = rng.random(L.shape) < 0.08; test = ~mask
print("    500 用户 × 200 代币，真实秩 5，观测 8%，噪声 0.5：训练 / 测试 RMSE（相对真实 L）")
for kk in [2, 5, 10, 20]:
    line = []
    for lam in [0.1, 5.0]:
        Z = als(X, mask, kk, lam, iters=20)
        line.append(f"λ={lam:<4} 训练 {rmse(Z, X, mask):.3f} 测试 {rmse(Z, L, test):.3f}")
    print(f"    k = {kk:<3d}" + "   |   ".join(line))
# 变分恒等式：‖Z‖_* = min_{PQᵀ=Z} (‖P‖²+‖Q‖²)/2，于是 ALS（k 足够大）与 soft-impute 的全局最优值相同
rng = np.random.default_rng(61)
n, m = 60, 40
L6 = rng.normal(size=(n, 3)) @ rng.normal(size=(3, m)); X6 = L6 + 0.3 * rng.normal(size=L6.shape); mk6 = rng.random(L6.shape) < 0.4
lam6 = 4.0
Zs6, k6, _ = soft_impute(X6, mk6, lam6, iters=3000, tol=1e-13)
Uz6, dz6, Vz6 = np.linalg.svd(Zs6, full_matrices=False)
Pv, Qv = Uz6[:, :k6] * np.sqrt(dz6[:k6]), Vz6[:k6].T * np.sqrt(dz6[:k6])
print(f"    变分恒等式：‖Ẑ‖_* = {dz6.sum():.4f}，(‖P‖²+‖Q‖²)/2 = {0.5 * (np.sum(Pv**2) + np.sum(Qv**2)):.4f}（P = U√D，Q = V√D）")
Pa, Qa, h = als(X6, mk6, 8, lam6, iters=400, trace=True)
print(f"    soft-impute 目标 {si_objective(X6, mk6, Zs6, lam6):.4f}（解的秩 {k6}）；ALS(k=8) 目标 {h[-1]:.4f}；两个解的最大差 {np.abs(Pa @ Qa.T - Zs6).max():.1e}")
# 隐式反馈
print("    隐式反馈：交易次数矩阵（只有「交易过」与「没交易过」，没有负反馈），每个用户留出一个交易过的代币")
rng = np.random.default_rng(62)
n, m, r = 600, 150, 4
Ui = rng.normal(size=(n, r)); Vi = rng.normal(size=(m, r)); pop = rng.normal(0, 1, m)
eta = -3.2 + pop[None, :] + Ui @ Vi.T / np.sqrt(r) * 1.3
C = rng.poisson(np.exp(eta)).astype(float)
users = np.where((C > 0).sum(1) >= 2)[0]
held = {}
Ctr = C.copy()
for u in users:
    j = rng.choice(np.where(C[u] > 0)[0]); held[u] = j; Ctr[u, j] = 0
Pm = (Ctr > 0).astype(float)


def implicit_als(Pm, Cn, k, lam, alpha, iters=12, seed=0):
    """Hu–Koren–Volinsky：所有元素都进入损失，权重 c = 1 + α·次数；YᵀC_uY = YᵀY + Yᵀ(C_u − I)Y 只需稀疏部分。"""
    n, m = Pm.shape; Cw = 1 + alpha * Cn; I = lam * np.eye(k)
    Y = np.random.default_rng(seed).normal(0, 0.1, (m, k)); Xu = np.zeros((n, k))
    for t in range(iters):
        G = Y.T @ Y + ((Cw - 1) @ (Y[:, :, None] * Y[:, None, :]).reshape(m, k * k)).reshape(n, k, k) + I
        Xu = np.linalg.solve(G, ((Cw * Pm) @ Y)[..., None])[..., 0]
        G = Xu.T @ Xu + ((Cw - 1).T @ (Xu[:, :, None] * Xu[:, None, :]).reshape(n, k * k)).reshape(m, k, k) + I
        Y = np.linalg.solve(G, ((Cw * Pm).T @ Xu)[..., None])[..., 0]
    return Xu @ Y.T


def hit10(S):
    h = []
    for u in users:
        s = S[u].copy(); s[Ctr[u] > 0] = -np.inf
        h.append(held[u] in np.argsort(-s)[:10])
    return np.mean(h)


Simp = implicit_als(Pm, Ctr, 8, 1.0, 5.0)
Sexp = als(Ctr, Ctr > 0, 8, 1.0, iters=12)
Spop = np.tile(Pm.sum(0), (n, 1)).astype(float)
print(f"    {len(users)} 个用户、150 个代币，观测密度 {Pm.mean():.3f}；命中率@10：流行度 {hit10(Spop):.3f}，"
      f"只用交易过的元素做显式 ALS {hit10(Sexp):.3f}，隐式 ALS（置信度 1+5c）{hit10(Simp):.3f}，随机 {10 / (m - Pm.sum(1).mean()):.3f}")

# =====================================================================
print("\n[7] 鲁棒 PCA（主成分追踪，ADMM）：200 分钟 × 40 条报价序列（5 个代币 × 8 个交易所），单位 bp")


def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def rpca(M, lam=None, iters=500, tol=1e-7):
    """主成分追踪 min ‖L‖_* + λ‖S‖₁ s.t. L + S = M；不精确增广拉格朗日（ADMM），μ 每步放大 1.05 倍（放大太快会过早满足约束、停在非最优点）。"""
    n1, n2 = M.shape
    lam = lam or 1 / np.sqrt(max(n1, n2)); mu = n1 * n2 / (4 * np.abs(M).sum()); mu_max = mu * 1e6
    L = np.zeros_like(M); S = np.zeros_like(M); Y = np.zeros_like(M)
    for t in range(iters):
        L, k = svt(M - S + Y / mu, 1 / mu)            # L 步：奇异值软阈值
        S = soft(M - L + Y / mu, lam / mu)             # S 步：逐元素软阈值
        Rm = M - L - S; Y += mu * Rm                   # 对偶上升
        if np.linalg.norm(Rm) / np.linalg.norm(M) < tol:
            break
        mu = min(mu * 1.05, mu_max)
    return L, S, k, t + 1


Tm, K, J = 200, 5, 8


def make_quotes(rng, rho, noise=0.5, step=False, row=False):
    f = rng.normal(0, 1, (Tm, 1)) * 8; idio = rng.normal(0, 1, (Tm, K)) * 6
    paths = np.cumsum(f + idio, 0)
    Lq = np.repeat(paths, J, axis=1) + rng.normal(0, 3, (K, J)).reshape(1, -1)
    S0 = np.zeros_like(Lq); idx = rng.random(Lq.shape) < rho
    S0[idx] = rng.choice([-1, 1], idx.sum()) * rng.uniform(20, 200, idx.sum())
    if step:
        S0[100:, 3] += 60; idx[100:, 3] = True
    if row:
        S0[120, :] -= 150; idx[120, :] = True
    return Lq, S0, idx, Lq + S0 + noise * rng.normal(size=Lq.shape)


def pca_resid(M, k):
    mu_ = M.mean(0); Uc, dc, Vc = np.linalg.svd(M - mu_, full_matrices=False)
    Lp = (Uc[:, :k] * dc[:k]) @ Vc[:k] + mu_
    return Lp, M - Lp


rng = np.random.default_rng(7)
print("    坏点比例  RPCA: ‖L̂−L‖/‖L‖  精确率 召回率 | PCA(6 成分): ‖L̂−L‖/‖L‖  精确率 召回率 | 逐列稳健 z: 召回率 | 截面稳健 z（已知分组）: 精确率 召回率")
for rho in [0.01, 0.05, 0.10, 0.20]:
    Lq, S0, idx, M = make_quotes(rng, rho)
    Lh, Sh, kh, it = rpca(M)
    sv = np.linalg.svd(Lh - Lh.mean(0), compute_uv=False); keff = int(np.sum(sv > 0.01 * sv[0]))
    det = np.abs(Sh) > 10; tp = (det & idx).sum()
    Lp, Rr = pca_resid(M, 6); mad = 1.4826 * np.median(np.abs(Rr)); dp = np.abs(Rr) > 5 * mad; tpp = (dp & idx).sum()
    med = np.median(M, 0); md = 1.4826 * np.median(np.abs(M - med), 0); dz_ = np.abs(M - med) / md > 5
    dx = np.zeros_like(idx)                                   # E09 式截面稳健 z：同一时刻、同一代币的 8 家交易所之间比较
    for kk in range(K):
        B = M[:, kk * J:(kk + 1) * J]; mb = np.median(B, 1, keepdims=True)
        sb = np.maximum(1.4826 * np.median(np.abs(B - mb), 1, keepdims=True), 1.0)   # MAD 下限 1bp
        dx[:, kk * J:(kk + 1) * J] = np.abs(B - mb) / sb > 5
    tpx = (dx & idx).sum()
    print(f"    {rho:.2f}      {np.linalg.norm(Lh - Lq) / np.linalg.norm(Lq):.4f}  {tp / max(det.sum(), 1):.3f}  {tp / idx.sum():.3f}  |"
          f"  {np.linalg.norm(Lp - Lq) / np.linalg.norm(Lq):.4f}  {tpp / max(dp.sum(), 1):.3f}  {tpp / idx.sum():.3f}  |  {(dz_ & idx).sum() / idx.sum():.3f}  |  {tpx / max(dx.sum(), 1):.3f}  {tpx / idx.sum():.3f}"
          f"   （L̂ 有效秩 {keff}）")
Lq, S0, idx, M = make_quotes(rng, 0.03, noise=0.0)
Lh, Sh, kh, it = rpca(M)
print(f"    无噪声、3% 坏点：‖L̂−L‖/‖L‖ = {np.linalg.norm(Lh - Lq) / np.linalg.norm(Lq):.1e}，‖Ŝ−S‖/‖S‖ = {np.linalg.norm(Sh - S0) / np.linalg.norm(S0):.1e}，L̂ 的秩 {kh}（真实秩 ≤ 6）")
Lq, S0, idx, M = make_quotes(rng, 0.03, step=True)
Lh, Sh, kh, it = rpca(M)
print(f"    失效 1：第 4 列从第 100 分钟起整体抬高 60bp（持续溢价）→ Ŝ 只拿走平均 {Sh[100:, 3].mean():.1f}bp，L̂ 吸收 {(Lh - Lq)[100:, 3].mean():.1f}bp")
Lq, S0, idx, M = make_quotes(rng, 0.03, row=True)
Lh, Sh, kh, it = rpca(M)
print(f"    失效 2：第 120 分钟所有序列同时 −150bp（全市场闪崩）→ Ŝ 在该行平均 {Sh[120].mean():.1f}bp，L̂ 吸收 {(Lh - Lq)[120].mean():.1f}bp")

# =====================================================================
print("\n[8] 压缩感知")


def basis_pursuit(Am, y):
    nn = Am.shape[1]
    res = optimize.linprog(np.ones(2 * nn), A_eq=np.hstack([Am, -Am]), b_eq=y, bounds=(0, None), method="highs")
    return res.x[:nn] - res.x[nn:]


a = np.array([2.0, 1.0])
x_l1 = basis_pursuit(a[None, :], np.array([2.0]))
x_l2 = a * 2 / (a @ a)
print(f"    算例 2x₁ + x₂ = 2：L1 最小解 {x_l1}（‖x‖₁ = {np.abs(x_l1).sum():.3f}），L2 最小解 {x_l2}（‖x‖₁ = {np.abs(x_l2).sum():.3f}）")
rng = np.random.default_rng(8)
n = 80; reps = 6
print(f"    相变（n = {n}，高斯 A，基追踪 = 线性规划，{reps} 次重复的成功率；行：δ = m/n，列：ρ = s/m）")
rhos = np.round(np.arange(0.1, 0.95, 0.1), 1)
print("    δ\\ρ  " + " ".join(f"{v:4.1f}" for v in rhos))
for delta in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    mm = int(round(delta * n)); row = []
    for rho in rhos:
        s_ = max(1, int(round(rho * mm))); ok = 0
        for rep in range(reps):
            Am = rng.normal(size=(mm, n)) / np.sqrt(mm); x0 = np.zeros(n)
            x0[rng.choice(n, s_, replace=False)] = rng.normal(size=s_)
            ok += np.linalg.norm(basis_pursuit(Am, Am @ x0) - x0) / np.linalg.norm(x0) < 1e-4
        row.append(ok / reps)
    print(f"    {delta:.1f}  " + " ".join(f"{v:4.2f}" for v in row))
# RIP 常数的下界（随机抽支撑集）
Am = rng.normal(size=(50, 100)) / np.sqrt(50); dmax = 0
for _ in range(2000):
    Sx = rng.choice(100, 8, replace=False); ev = np.linalg.eigvalsh(Am[:, Sx].T @ Am[:, Sx])
    dmax = max(dmax, 1 - ev[0], ev[-1] - 1)
print(f"    m = 50、n = 100 的高斯 A：随机抽 2000 个大小为 8 的支撑集，δ₈ 至少 {dmax:.3f}（远超 √2 − 1；RIP 只是充分条件）")
# 设计矩阵：独立高斯 vs 成组近重复列（20 个信号 × 5 份副本，如同一指标在 5 家交易所），无噪声与有噪声
n, mm, s_, sg = 100, 50, 6, 0.05


def design(kind):
    Am = rng.normal(size=(mm, n)) if kind == "g" else np.repeat(rng.normal(size=(mm, 20)), 5, axis=1) + 0.3 * rng.normal(size=(mm, n))
    return Am / np.linalg.norm(Am, axis=0)


for kind, nm in [("g", "独立高斯列"), ("grp", "成组近重复列（组内相关约 0.92）")]:
    ok = sup = 0; err = []
    for rep in range(30):
        x0 = np.zeros(n); x0[rng.choice(n, s_, replace=False)] = rng.choice([-1, 1], s_) * rng.uniform(0.5, 1.5, s_)
        Am = design(kind)
        ok += np.linalg.norm(basis_pursuit(Am, Am @ x0) - x0) / np.linalg.norm(x0) < 1e-4
        y = Am @ x0 + sg * rng.normal(size=mm)
        las = Lasso(alpha=0.002, fit_intercept=False, max_iter=100000).fit(Am, y).coef_
        sup += set(np.argsort(-np.abs(las))[:s_]) == set(np.flatnonzero(x0)); err.append(np.linalg.norm(las - x0) / np.linalg.norm(x0))
    print(f"    n=100, m=50, s=6，{nm}：无噪声基追踪成功率 {ok / 30:.2f}；σ=0.05 时 Lasso 前 6 大恰为真支撑集的比例 {sup / 30:.2f}，相对误差均值 {np.mean(err):.3f}")
# 有噪声：Lasso vs 最小范数
n, mm, s_, sg = 200, 80, 10, 0.05
x0 = np.zeros(n); x0[rng.choice(n, s_, replace=False)] = rng.choice([-1, 1], s_) * rng.uniform(0.5, 1.5, s_)
Am = rng.normal(size=(mm, n)) / np.sqrt(mm); y = Am @ x0 + sg * rng.normal(size=mm)
for al in [0.0005, 0.002, 0.01]:
    las = Lasso(alpha=al, fit_intercept=False, max_iter=100000).fit(Am, y).coef_
    print(f"    有噪声（n=200, m=80, s=10, σ=0.05）：Lasso(α={al}) 相对误差 {np.linalg.norm(las - x0) / np.linalg.norm(x0):.3f}，"
          f"非零个数 {np.sum(np.abs(las) > 1e-6)}，真支撑集全部入选 {set(np.flatnonzero(x0)) <= set(np.flatnonzero(np.abs(las) > 1e-6))}")
mn = np.linalg.pinv(Am) @ y
print(f"    对照：最小 L2 范数解相对误差 {np.linalg.norm(mn - x0) / np.linalg.norm(x0):.3f}")

# =====================================================================
print("\n[9] 组合：低秩补全 + 缺失非随机（200 用户 × 80 代币，秩 3，噪声 0.6，观测 20%；全局均值 + ALS(k=3, λ=2)；6 次重复，方括号为最小–最大）")
print("    logit P(观测) = a + γ·z，z 取个体噪声 E/σ（「赚了才会来评分」）或潜在偏好 L（「看好才会去交易」）")
print("    选择依据 γ   观测均值   未观测真值均值 | 朴素 ALS：偏差  RMSE | 真实倾向 IPW：偏差  RMSE")
for on, gams in [("E", [0.0, 0.5, 1.0, 2.0]), ("L", [0.5, 1.0, 2.0])]:
    for gam in gams:
        rows_ = []
        for seed in range(6):
            r9 = np.random.default_rng(900 + seed)
            n, m, r = 200, 80, 3
            Lm = r9.normal(size=(n, r)) @ r9.normal(size=(r, m)) / np.sqrt(r)
            E = 0.6 * r9.normal(size=Lm.shape); Xm = Lm + E
            z = gam * (E / 0.6 if on == "E" else Lm)
            a0 = optimize.brentq(lambda a_: np.mean(1 / (1 + np.exp(-(a_ + z)))) - 0.2, -30, 30)
            pi = 1 / (1 + np.exp(-(a0 + z)))
            mk = r9.random(Xm.shape) < pi; mis = ~mk
            mu0 = Xm[mk].mean()                                        # 全局均值 + 秩 3 残差（推荐系统的标准做法）
            Zn = mu0 + als(Xm - mu0, mk, 3, 2.0, iters=25)
            Wt = np.where(mk, 1 / np.maximum(pi, 0.05), 0.0); Wt /= Wt[mk].mean()   # 逆倾向权重，倾向截断在 0.05
            mu1 = np.sum(Wt * np.where(mk, Xm, 0)) / Wt.sum()          # 加权（Hájek）全局均值
            Zw = mu1 + als(Xm - mu1, mk, 3, 2.0, iters=25, W=Wt)
            rows_.append([Xm[mk].mean(), Lm[mis].mean(), Zn[mis].mean() - Lm[mis].mean(), rmse(Zn, Lm, mis),
                          Zw[mis].mean() - Lm[mis].mean(), rmse(Zw, Lm, mis)])
        R_ = np.array(rows_); mu_ = R_.mean(0)
        print(f"    {on}  {gam:.1f}    {mu_[0]:+.3f}     {mu_[1]:+.3f}        |  {mu_[2]:+.3f} [{R_[:, 2].min():+.2f},{R_[:, 2].max():+.2f}]  {mu_[3]:.3f}"
              f" | {mu_[4]:+.3f} [{R_[:, 4].min():+.2f},{R_[:, 4].max():+.2f}]  {mu_[5]:.3f}")

print("    γ = 2 时改变倾向截断下限（6 次重复的均值）：IPW 偏差 / RMSE")
for on in ["E", "L"]:
    line = []
    for floor in [0.05, 0.01, 0.0]:
        rows_ = []
        for seed in range(6):
            r9 = np.random.default_rng(900 + seed)
            n, m, r = 200, 80, 3
            Lm = r9.normal(size=(n, r)) @ r9.normal(size=(r, m)) / np.sqrt(r)
            E = 0.6 * r9.normal(size=Lm.shape); Xm = Lm + E
            z = 2.0 * (E / 0.6 if on == "E" else Lm)
            a0 = optimize.brentq(lambda a_: np.mean(1 / (1 + np.exp(-(a_ + z)))) - 0.2, -30, 30)
            pi = 1 / (1 + np.exp(-(a0 + z)))
            mk = r9.random(Xm.shape) < pi; mis = ~mk
            Wt = np.where(mk, 1 / np.maximum(pi, floor if floor > 0 else 1e-300), 0.0); Wt /= Wt[mk].mean()
            mu1 = np.sum(Wt * np.where(mk, Xm, 0)) / Wt.sum()
            Zw = mu1 + als(Xm - mu1, mk, 3, 2.0, iters=25, W=Wt)
            rows_.append([Zw[mis].mean() - Lm[mis].mean(), rmse(Zw, Lm, mis)])
        b_, r_ = np.mean(rows_, 0)
        line.append(f"{'不截断' if floor == 0 else f'截断 {floor}'} {b_:+.3f} / {r_:.3f}")
    print(f"    {on}：" + "；".join(line))

print(f"\n总运行时间 {time.time() - T0:.1f} 秒")
