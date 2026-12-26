"""B05 支持向量机与核方法 —— 手写 SMO（每次选最违反 KKT 条件的一对）求解对偶问题，与 scikit-learn 的 SVC / SVR 对照；
最大间隔的几何、强对偶与 KKT 条件、核技巧（显式特征映射 vs 核函数）、RBF 的 (C, γ) 网格、SVR、与逻辑回归的比较。
运行：python B05_svm.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
import time

import numpy as np
from scipy import optimize
from sklearn.datasets import make_circles, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC, SVR

rng = np.random.default_rng(105)


# ---------- 0. 通用 SMO：min ½ αᵀQα + pᵀα，0 ≤ α ≤ C，zᵀα = 0，Q_ij = z_i z_j K_ij ----------
def smo(K, z, p, C, eps=1e-8, max_iter=200_000):
    n = len(z); a = np.zeros(n); G = p.astype(float).copy()                # α = 0 时梯度 G = p
    for _ in range(max_iter):
        up = ((z > 0) & (a < C)) | ((z < 0) & (a > 0))                      # 可沿「增加 z_t α_t」方向移动
        lo = ((z < 0) & (a < C)) | ((z > 0) & (a > 0))
        v = -z * G
        i = np.where(up)[0][np.argmax(v[up])]; j = np.where(lo)[0][np.argmin(v[lo])]
        if v[i] - v[j] < eps:                                              # KKT 违反量 m(α) − M(α)
            break
        t = (v[i] - v[j]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)    # 沿 α_i += z_i t、α_j −= z_j t 的最优步长
        t = min(t, C - a[i] if z[i] > 0 else a[i], a[j] if z[j] > 0 else C - a[j])
        a[i] += z[i] * t; a[j] -= z[j] * t
        G += t * z * (K[:, i] - K[:, j])
    free = (a > 1e-9) & (a < C - 1e-9)
    b = np.mean(-z[free] * G[free]) if free.any() else (v[i] + v[j]) / 2
    return a, b


def svc_fit(K, y, C):                                                      # y ∈ {−1, +1}
    return smo(K, y.astype(float), -np.ones(len(y)), C)


def blobs(n, sep, sd=1.0):
    y = np.where(rng.random(n) < 0.5, 1, -1)
    X = rng.normal(0, sd, (n, 2)) + np.outer(y, [sep / 2, sep / 4])
    return X, y


# ---------- 1. 线性 SVM：手写 SMO vs sklearn ----------
X, y = blobs(80, 3.0)
for C in [0.05, 1.0]:
    a, b = svc_fit(X @ X.T, y, C)
    w = (a * y) @ X
    sk = SVC(kernel="linear", C=C, tol=1e-10).fit(X, y)
    alpha_sk = np.zeros(len(y)); alpha_sk[sk.support_] = np.abs(sk.dual_coef_[0])
    print(f"[1] C = {C}：手写 w = {np.round(w, 4)}, b = {b:.4f}   sklearn w = {np.round(sk.coef_[0], 4)}, b = {sk.intercept_[0]:.4f}   "
          f"α 最大差 {np.abs(a - alpha_sk).max():.1e}   支持向量 {np.sum(a > 1e-8)} / sklearn {len(sk.support_)}   间隔宽度 2/‖w‖ = {2 / np.linalg.norm(w):.4f}")

# ---------- 2. 最大间隔的几何：对所有方向 θ 求可达到的最大间隔，最优方向 = 硬间隔 SVM 的 w ----------
Xs, ys = blobs(40, 5.0, 0.8)
a, b = svc_fit(Xs @ Xs.T, ys, 1e6)                                         # C 很大 ≈ 硬间隔
w = (a * ys) @ Xs
th = np.linspace(0, 2 * np.pi, 200_001)
U = np.c_[np.cos(th), np.sin(th)]
P = Xs @ U.T
half = (P[ys == 1].min(0) - P[ys == -1].max(0)) / 2                        # 方向 u 上的半间隔（可分时为正）
k = np.argmax(half)
print(f"[2] 硬间隔：1/‖w‖ = {1 / np.linalg.norm(w):.6f}   max_θ 半间隔 = {half[k]:.6f}   "
      f"方向 θ*: SVM {np.degrees(np.arctan2(w[1], w[0])) % 360:.3f}°  网格搜索 {np.degrees(th[k]):.3f}°")

# ---------- 3. 强对偶与 KKT（软间隔，C = 1）----------
C = 1.0
a, b = svc_fit(X @ X.T, y, C); w = (a * y) @ X; f = X @ w + b
dual = a.sum() - 0.5 * np.sum(np.outer(a * y, a * y) * (X @ X.T))
xi = np.maximum(0, 1 - y * f)
primal = 0.5 * w @ w + C * xi.sum()
n = len(y)                                                                 # 用通用 QP（SLSQP）直接解原问题对照
obj = lambda v: 0.5 * v[:2] @ v[:2] + C * v[3:].sum()
cons = [{"type": "ineq", "fun": lambda v: y * (X @ v[:2] + v[2]) - 1 + v[3:]}]
res = optimize.minimize(obj, np.zeros(3 + n), constraints=cons, bounds=[(None, None)] * 3 + [(0, None)] * n, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
print(f"[3] 原问题（SLSQP）目标 {res.fun:.6f}   由对偶解恢复的原目标 {primal:.6f}   对偶目标 {dual:.6f}   对偶间隙 {primal - dual:.1e}")
m = y * f
g0, g1, g2 = a < 1e-8, (a > 1e-8) & (a < C - 1e-8), a > C - 1e-8
print(f"    KKT：α = 0 的点 {g0.sum()} 个，min y·f = {m[g0].min():.4f} (≥ 1)；0 < α < C 的点 {g1.sum()} 个，y·f ∈ [{m[g1].min():.6f}, {m[g1].max():.6f}] (= 1)；"
      f"α = C 的点 {g2.sum()} 个，max y·f = {m[g2].max():.4f} (≤ 1)；Σ α_i y_i = {np.sum(a * y):.1e}")

# ---------- 4. 核技巧：显式特征映射 vs 核函数 ----------
def phi2(X):                                                               # (1 + xᵀz)² 的显式特征映射（二维 → 六维）
    x1, x2 = X[:, 0], X[:, 1]; r2 = np.sqrt(2)
    return np.c_[np.ones(len(X)), r2 * x1, r2 * x2, x1 ** 2, x2 ** 2, r2 * x1 * x2]
Xc, yc = make_circles(200, noise=0.1, factor=0.4, random_state=5); yc = 2 * yc - 1
Kp = (1 + Xc @ Xc.T) ** 2
print(f"[4] ⟨φ(x), φ(z)⟩ 与 (1 + xᵀz)² 的最大差 {np.abs(phi2(Xc) @ phi2(Xc).T - Kp).max():.1e}")
s_lin = SVC(kernel="linear", C=1).fit(phi2(Xc), yc).decision_function(phi2(Xc))
s_ker = SVC(kernel="poly", degree=2, gamma=1, coef0=1, C=1).fit(Xc, yc).decision_function(Xc)
print(f"    在 φ(x) 上的线性 SVM 与多项式核 SVM：决策函数最大差 {np.abs(s_lin - s_ker).max():.1e}；线性核在原空间准确率 "
      f"{SVC(kernel='linear').fit(Xc, yc).score(Xc, yc):.3f}，二次核 {np.mean(np.sign(s_ker) == yc):.3f}")
D2 = ((Xc[:, None] - Xc[None]) ** 2).sum(-1)
for g in [0.1, 1, 10, 100]:
    ev = np.linalg.eigvalsh(np.exp(-g * D2))
    print(f"    RBF γ = {g:>5}：Gram 矩阵最小特征值 {ev.min():+.1e}（半正定），解释 99% 迹所需的特征值个数 {np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), 0.99) + 1}")
a, b = svc_fit(np.exp(-1.0 * D2), yc, 1.0)
sk = SVC(kernel="rbf", gamma=1.0, C=1.0, tol=1e-10).fit(Xc, yc)
print(f"    RBF SVM（γ = 1, C = 1）：手写决策函数与 sklearn 最大差 {np.abs(np.exp(-D2) @ (a * yc) + b - sk.decision_function(Xc)).max():.1e}")

# ---------- 5. RBF 的 (C, γ)：5 折交叉验证 ----------
Xm, ym = make_moons(300, noise=0.3, random_state=7)
Cs, gs = [0.1, 1, 10, 100], [0.1, 1, 10, 100]
print("[5] moons（噪声 0.3）5 折 CV 准确率（行 C，列 γ）：")
for C in Cs:
    row = [cross_val_score(SVC(C=C, gamma=g), Xm, ym, cv=5).mean() for g in gs]
    nsv = [len(SVC(C=C, gamma=g).fit(Xm, ym).support_) for g in gs]
    print(f"    C = {C:>5}：" + "  ".join(f"γ={g:<5} {r:.3f}（SV {s}）" for g, r, s in zip(gs, row, nsv)))

# ---------- 6. 支持向量回归（ε-不敏感损失）：手写 vs sklearn ----------
xr = np.sort(rng.uniform(-3, 3, 60)); yr = np.sin(xr) + rng.normal(0, 0.2, 60)
eps, C, g = 0.2, 5.0, 0.5
Kr = np.exp(-g * (xr[:, None] - xr[None]) ** 2)
nn = len(xr)
a, b = smo(np.block([[Kr, Kr], [Kr, Kr]]), np.r_[np.ones(nn), -np.ones(nn)], np.r_[eps - yr, eps + yr], C)
beta = a[:nn] - a[nn:]
svr = SVR(kernel="rbf", gamma=g, C=C, epsilon=eps, tol=1e-10).fit(xr[:, None], yr)
pred = Kr @ beta + b
print(f"[6] SVR：手写预测与 sklearn 最大差 {np.abs(pred - svr.predict(xr[:, None])).max():.1e}   支持向量 {np.sum(np.abs(beta) > 1e-8)} / sklearn {len(svr.support_)}   "
      f"管内（|残差| < ε）的点 {np.sum(np.abs(yr - pred) < eps - 1e-6)} 个，它们的 β 全为 0：{np.allclose(beta[np.abs(yr - pred) < eps - 1e-6], 0)}")

# ---------- 7. SVM vs 逻辑回归：稀疏性、概率、训练时间 ----------
Xa, ya = blobs(2000, 1.5); Xt, yt = blobs(20000, 1.5)
sv = SVC(kernel="linear", C=1).fit(Xa, ya); lr = LogisticRegression(C=1).fit(Xa, ya)
print(f"[7] 重叠的两团：线性 SVM 测试准确率 {sv.score(Xt, yt):.4f}（支持向量占 {len(sv.support_) / len(ya):.0%}）  逻辑回归 {lr.score(Xt, yt):.4f}   "
      f"两者方向夹角 {np.degrees(np.arccos(sv.coef_[0] @ lr.coef_[0] / np.linalg.norm(sv.coef_[0]) / np.linalg.norm(lr.coef_[0]))):.2f}°")
Xb, yb = make_moons(3000, noise=0.3, random_state=1)
for nfit in [1000, 2000, 4000, 8000]:
    Xf, yf = make_moons(nfit, noise=0.3, random_state=2)
    t0 = time.perf_counter(); s = SVC(C=10, gamma=1).fit(Xf, yf); t1 = time.perf_counter()
    print(f"    RBF SVC n = {nfit}：训练 {t1 - t0:.3f} 秒，支持向量 {len(s.support_)}（{len(s.support_) / nfit:.0%}），测试准确率 {s.score(Xb, yb):.3f}")
