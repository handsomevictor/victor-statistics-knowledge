"""G06 异常检测与市场操纵识别：异常的三种类型、距离与密度方法（马氏距离、MCD、KDE、kNN、LOF）、
Isolation Forest（手写 iTree 与 c(n)）、One-Class SVM（手写 SMO）、PCA / 自编码器重构误差、
时间序列的残差控制图与 CUSUM、无标签评估（注入异常、精确率@k、共形 p 值 + BH）、
洗售交易的图特征 + Isolation Forest、拉盘砸盘的量价模式、检测者与操纵者的阈值博弈。

只用 numpy / scipy / scikit-learn；所有数据都是模拟的。
"""
import numpy as np
from scipy import special, stats
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor

EULER = 0.5772156649015329


def auc(score, y):
    """AUC = P(异常的分数 > 正常的分数)，用秩（Mann–Whitney）计算，并列取平均秩。"""
    r = stats.rankdata(score)
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def prec_at_k(score, y, k):
    return y[np.argsort(-score)[:k]].mean()


def pdist2(A, B):
    return ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)


# ---------------------------------------------------------------- 距离 / 密度类打分
def knn_score(X, Q=None, k=10):
    """到第 k 个近邻的距离；Q=None 时对训练点自身打分（排除自己）。"""
    D = np.sqrt(pdist2(X if Q is None else Q, X))
    if Q is None:
        np.fill_diagonal(D, np.inf)
    return np.sort(D, axis=1)[:, k - 1]


def lof_score(X, k=20):
    """LOF（Breunig et al. 2000）：k 距离、可达距离、局部可达密度 lrd、LOF = 邻居 lrd 的均值 / 自己的 lrd。"""
    D = np.sqrt(pdist2(X, X))
    np.fill_diagonal(D, np.inf)
    nb = np.argsort(D, axis=1)[:, :k]
    kd = D[np.arange(len(X)), nb[:, -1]]
    reach = np.maximum(kd[nb], D[np.arange(len(X))[:, None], nb])   # reach-dist(p, o) = max(kd(o), d(p, o))
    lrd = 1 / reach.mean(1)
    return lrd[nb].mean(1) / lrd


def kde_score(X, Q=None):
    """−log f̂（高斯积核，Scott 带宽 h_j = σ_j n^{-1/(d+4)}）。"""
    n, d = X.shape
    h = X.std(0, ddof=1) * n ** (-1 / (d + 4))
    Q = X if Q is None else Q
    Z = ((Q[:, None, :] - X[None, :, :]) / h) ** 2
    f = np.exp(-0.5 * Z.sum(-1)).sum(1) / (n * np.prod(h) * (2 * np.pi) ** (d / 2))
    return -np.log(f + 1e-300)


def maha_score(X, mu, S):
    Si = np.linalg.inv(S)
    Z = X - mu
    return np.einsum("ij,jk,ik->i", Z, Si, Z)


# ---------------------------------------------------------------- Isolation Forest（手写）
def c_exact(n):
    """随机秩分割模型下 n 个点的平均隔离深度：c(n) = 2(H_n − 1)。"""
    return 0.0 if n <= 1 else 2 * (np.sum(1 / np.arange(1, n + 1)) - 1)


def c_approx(n):
    """Liu et al. (2008) 与 sklearn 的写法：2H(n−1) − 2(n−1)/n，H(i) ≈ ln i + γ；n = 2 时取 1。"""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2 * (np.log(n - 1) + EULER) - 2 * (n - 1) / n


def build_itree(X, depth, limit, rng):
    n = len(X)
    if n <= 1 or depth >= limit:
        return ("leaf", n)
    lo, hi = X.min(0), X.max(0)
    ok = np.where(hi > lo)[0]
    if len(ok) == 0:
        return ("leaf", n)
    q = rng.choice(ok)
    p = rng.uniform(lo[q], hi[q])
    m = X[:, q] < p
    return ("node", q, p, build_itree(X[m], depth + 1, limit, rng), build_itree(X[~m], depth + 1, limit, rng))


def path_len(x, t, e=0):
    while t[0] == "node":
        t = t[3] if x[t[1]] < t[2] else t[4]
        e += 1
    return e + c_approx(t[1])


def iforest(Xtr, Xte, n_trees=100, psi=256, rng=None, limit=None):
    psi = min(psi, len(Xtr))
    limit = int(np.ceil(np.log2(psi))) if limit is None else limit
    H = np.zeros(len(Xte))
    for _ in range(n_trees):
        t = build_itree(Xtr[rng.choice(len(Xtr), psi, replace=False)], 0, limit, rng)
        H += np.array([path_len(x, t) for x in Xte])
    Eh = H / n_trees
    return 2 ** (-Eh / c_approx(psi)), Eh


def exact_depth_1d(pts, target):
    """一维、分割点在 [min, max] 上均匀、不设深度上限时，target 被隔离的期望深度（精确递归）。"""
    pts = sorted(pts)
    if len(pts) <= 1:
        return 0.0
    lo, hi = pts[0], pts[-1]
    tot = 0.0
    for a, b in zip(pts[:-1], pts[1:]):           # 分割点落在相邻两点之间的概率 = 间隙 / 全距
        side = [p for p in pts if (p <= a) == (target <= a)]
        tot += (b - a) / (hi - lo) * (1 + exact_depth_1d(side, target))
    return tot


# ---------------------------------------------------------------- One-Class SVM（手写 SMO）
def ocsvm_smo(K, nu, tol=1e-6, max_iter=200000):
    """min ½αᵀKα  s.t. 0 ≤ α_i ≤ C = 1/(νn), Σα_i = 1。每次把质量从梯度最大的 j 挪到梯度最小的 i。"""
    n = len(K)
    C = 1 / (nu * n)
    a = np.full(n, 1 / n)
    G = K @ a
    for it in range(max_iter):
        up = a < C - 1e-12
        dn = a > 1e-12
        if not up.any() or not dn.any():
            break
        i = np.where(up)[0][np.argmin(G[up])]
        j = np.where(dn)[0][np.argmax(G[dn])]
        if G[j] - G[i] < tol:
            break
        eta = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        t = min((G[j] - G[i]) / eta, C - a[i], a[j])
        a[i] += t
        a[j] -= t
        G += t * (K[:, i] - K[:, j])
    free = (a > 1e-9) & (a < C - 1e-9)
    if free.any():
        rho = G[free].mean()
    else:
        up, dn = a < C - 1e-12, a > 1e-12
        rho = 0.5 * ((G[up].min() if up.any() else G.max()) + (G[dn].max() if dn.any() else G.min()))
    return a, rho, it


def rbf(A, B, g):
    return np.exp(-g * pdist2(A, B))


print("[1] 三种异常：对数小时成交量 = 季节项 + AR(1)（φ=0.3，σ=0.25），60 天")


def robz(x):
    return (x - np.median(x)) / (1.4826 * np.median(np.abs(x - np.median(x))))


def types_sim(rng, T=24 * 60):
    hour = np.arange(T) % 24
    u = np.zeros(T)
    for t in range(1, T):
        u[t] = 0.3 * u[t - 1] + 0.25 * rng.standard_normal()
    lv = 3.0 + 0.5 * np.cos(2 * np.pi * (hour - 15) / 24) + u      # 15 点（UTC）附近最活跃
    return hour, lv


i_pt, i_ctx, i_col = 10 * 24 + 15, 25 * 24 + 4, 40 * 24 + 2 + np.arange(6)
hits = np.zeros((300, 3, 3))
fa = np.zeros((300, 3))
for rep in range(300):
    hour, lv = types_sim(np.random.default_rng(6010 + rep))
    lv[i_pt] += 1.6                                                 # 点异常：活跃时段的巨量（×e^1.6）
    lv[i_ctx] += 1.5                                                # 上下文异常：凌晨 4 点出现「下午水平」的成交量
    lv[i_col] += 0.6                                                # 集体异常：连续 6 小时各高出 0.6
    gz = (lv - lv.mean()) / lv.std()
    prof = np.array([np.median(lv[hour == h]) for h in range(24)])
    rs = robz(lv - prof[hour])                                      # 季节残差的稳健 z
    w6 = robz(np.convolve(rs, np.ones(6), "valid"))                 # 6 小时窗口和，再按自身的稳健尺度标准化
    w6f = np.full(len(lv), -np.inf)
    w6f[5:] = w6                                                    # w6f[t] = 以 t 结尾的窗口
    for j, s in enumerate([np.abs(gz), np.abs(rs), w6f]):
        hits[rep, j] = [s[i_pt] > 4, s[i_ctx] > 4, s[i_col].max() > 4]
        m = np.ones(len(lv), bool)
        m[[i_pt, i_ctx]] = False
        m[i_col[0]:i_col[-1] + 6] = False
        fa[rep, j] = np.sum(s[m] > 4)
    if rep == 0:
        print(f"    第一条路径（全局 z / 残差 z）：点 {gz[i_pt]:+.2f} / {rs[i_pt]:+.2f}；上下文 {gz[i_ctx]:+.2f} / {rs[i_ctx]:+.2f}；"
              f"集体：单点残差 z 最大 {rs[i_col].max():.2f}，窗口统计量 {w6f[i_col[-1]]:.2f}")
print("    300 条路径、阈值 4 的检出率      点      上下文    集体    其余时刻平均误报")
for j, nm in enumerate(["全局 z", "季节残差 z", "6 小时窗口"]):
    print(f"    {nm:<22}{hits[:, j, 0].mean():>10.2f}{hits[:, j, 1].mean():>12.2f}{hits[:, j, 2].mean():>10.2f}{fa[:, j].mean():>14.2f}")
pi_, tpr, fpr, N = 0.001, 0.9, 0.01, 1_000_000
tp, fp = N * pi_ * tpr, N * (1 - pi_) * fpr
print(f"    基础率 0.1%、TPR 0.9、FPR 1%（100 万账户）→ 报警 {tp + fp:.0f} 个，真异常 {tp:.0f}，精确率 {tp / (tp + fp):.4f}")
print(f"            FPR 0.1% → 精确率 {N * pi_ * tpr / (N * pi_ * tpr + N * (1 - pi_) * 0.001):.4f}")

print("\n[2] 二维数据：一个密集簇 + 一个稀疏簇 + 全局异常 + 局部异常，7 种打分的 AUC")
rng = np.random.default_rng(602)
Xd = rng.normal([0, 0], 0.35, (300, 2))
Xs = rng.normal([4, 3], 1.0, (100, 2))
G = []
while len(G) < 10:
    p = rng.uniform([-4, -4], [9, 8])
    if np.linalg.norm(p) > 2.2 and np.linalg.norm(p - [4, 3]) > 3.6:
        G.append(p)
ang = rng.uniform(0, 2 * np.pi, 6)
L = np.c_[np.cos(ang), np.sin(ang)] * rng.uniform(1.4, 1.8, (6, 1))
X2 = np.vstack([Xd, Xs, np.array(G), L])
y2 = np.r_[np.zeros(400), np.ones(16)].astype(int)
loc = np.r_[np.zeros(410), np.ones(6)].astype(bool)
mcd = MinCovDet(random_state=0).fit(X2)
sc = {
    "马氏距离（经典）": maha_score(X2, X2.mean(0), np.cov(X2.T)),
    "稳健马氏（MCD）": mcd.mahalanobis(X2),
    "KDE：−log f̂": kde_score(X2),
    "kNN 距离（k=10）": knn_score(X2, k=10),
    "LOF（k=20）": lof_score(X2, 20),
    "Isolation Forest": iforest(X2, X2, 200, 256, np.random.default_rng(1))[0],
}
K2 = rbf(X2, X2, 0.5)
a2, rho2, _ = ocsvm_smo(K2, 0.05)
sc["One-Class SVM（ν=0.05, γ=0.5）"] = -(K2 @ a2 - rho2)
yl = y2.copy()
print("    方法                         全部 16 个异常 AUC   只看 6 个局部异常 AUC   精确率@16")
for k_, s in sc.items():
    m = ~(y2.astype(bool) & ~loc)                                 # 正常点 + 局部异常
    print(f"    {k_:<26}{auc(s, y2):>10.3f}{auc(s[m], y2[m]):>18.3f}{prec_at_k(s, y2, 16):>16.3f}")
sk_lof = -LocalOutlierFactor(n_neighbors=20).fit(X2).negative_outlier_factor_
print(f"    手写 LOF 与 sklearn LocalOutlierFactor 的最大差：{np.abs(sk_lof - sc['LOF（k=20）']).max():.2e}")

print("\n[3] 手算 LOF：一维 8 个点（k=2），密集簇 {0,1,2}、稀疏簇 {20,26,32,38}、可疑点 5")
x1 = np.array([0, 1, 2, 5, 20, 26, 32, 38], float)[:, None]
D1 = np.abs(x1 - x1.T)
np.fill_diagonal(D1, np.inf)
nb1 = np.argsort(D1, axis=1, kind="stable")[:, :2]
kd1 = D1[np.arange(8), nb1[:, -1]]
reach1 = np.maximum(kd1[nb1], D1[np.arange(8)[:, None], nb1])
lrd1 = 1 / reach1.mean(1)
lof1 = lrd1[nb1].mean(1) / lrd1
print("    点     k 距离   lrd       LOF     kNN 距离")
for i in range(8):
    print(f"    {x1[i, 0]:>4.0f}   {kd1[i]:>5.0f}   {lrd1[i]:.4f}   {lof1[i]:.4f}   {kd1[i]:>4.0f}")
sk1 = -LocalOutlierFactor(n_neighbors=2).fit(x1).negative_outlier_factor_
print(f"    sklearn LOF：{np.round(sk1, 4)}")
print(f"    kNN 距离：26（6）> 5（4）；LOF：5 为 {lof1[3]:.3f}，26 为 {lof1[5]:.3f}")

print("\n[4] Isolation Forest：平均隔离深度 c(n) 与一个 4 点算例")
print("        n   精确 2(H_n−1)   近似(论文/sklearn)   log2 n")
for n in [2, 3, 4, 8, 16, 64, 256, 1024]:
    print(f"    {n:>5}   {c_exact(n):>12.4f}   {c_approx(n):>17.4f}   {np.log2(n):>6.2f}")
pts = [0, 1, 2, 10]
ed = {p: exact_depth_1d(pts, p) for p in pts}
print("    点集 {0,1,2,10} 的精确期望深度：" + "，".join(f"h({p}) = {ed[p]:.4f}" for p in pts))
print(f"    s = 2^(−E[h]/c(4))：精确 c(4) = {c_exact(4):.4f} → s(10) = {2 ** (-ed[10] / c_exact(4)):.4f}，s(0) = {2 ** (-ed[0] / c_exact(4)):.4f}；"
      f"sklearn 的 c(4) = {c_approx(4):.4f} → s(10) = {2 ** (-ed[10] / c_approx(4)):.4f}")
Xp = np.array(pts, float)[:, None]
s_my, h_my = iforest(Xp, Xp, 4000, 4, np.random.default_rng(3))
skf = IsolationForest(n_estimators=4000, max_samples=4, random_state=0).fit(Xp)
print(f"    手写 iTree（4000 棵）：E[h] = {np.round(h_my, 4)}；sklearn 分数 = {np.round(-skf.score_samples(Xp), 4)}"
      f"（理论 {np.round([2 ** (-ed[p] / c_approx(4)) for p in pts], 4)}）")
rng = np.random.default_rng(4)
for nm, gen in [("均匀分布", lambda n: rng.uniform(0, 1, (n, 1))), ("正态分布", lambda n: rng.normal(0, 1, (n, 1))),
                ("指数分布", lambda n: rng.exponential(1, (n, 1)))]:
    dd = []
    for _ in range(20):
        Z = gen(256)
        t = build_itree(Z, 0, 10 ** 9, rng)
        dd.append(np.mean([path_len(z, t) for z in Z]))
    print(f"    256 个{nm}点（无深度上限）平均隔离深度 {np.mean(dd):.3f}（c(256) = {c_exact(256):.3f}）")

print("\n[5] 子采样 ψ 与掩蔽：1000 个正常点 + 一个紧密的异常簇（中心 (3.5,3.5)，标准差 0.15）")
rng = np.random.default_rng(605)
print("    异常簇大小 m    ψ=16    ψ=64    ψ=256   ψ=1000")
for m in [10, 50, 100]:
    Xn = rng.normal(0, 1, (1000, 2))
    Xa = rng.normal(3.5, 0.15, (m, 2))
    X5 = np.vstack([Xn, Xa])
    y5 = np.r_[np.zeros(1000), np.ones(m)].astype(int)
    row = [auc(iforest(X5, X5, 100, psi, np.random.default_rng(7))[0], y5) for psi in [16, 64, 256, 1000]]
    print(f"    {m:>10}     " + "  ".join(f"{v:.3f}" for v in row))

print("\n[6] One-Class SVM：手写 SMO vs sklearn；ν 性质「异常比例 ≤ ν ≤ 支持向量比例」")
rng = np.random.default_rng(606)
X6 = np.vstack([rng.normal([0, 0], 0.5, (200, 2)), rng.normal([3, 2], 0.8, (100, 2))])
K6 = rbf(X6, X6, 0.5)
print("      ν     异常比例   支持向量比例   ‖f_手写·νn − f_sklearn‖∞   SMO 迭代")
for nu in [0.02, 0.05, 0.1, 0.2, 0.5]:
    a6, rho6, it6 = ocsvm_smo(K6, nu)
    f6 = K6 @ a6 - rho6
    sk6 = OneClassSVM(nu=nu, gamma=0.5, tol=1e-8).fit(X6)
    fs = sk6.decision_function(X6)
    print(f"    {nu:>5}   {np.mean(f6 < -1e-5):>8.3f}   {np.mean(a6 > 1e-9):>10.3f}   {np.abs(f6 * nu * len(X6) - fs).max():>18.2e}   {it6:>8}")
a1, rho1, _ = ocsvm_smo(K6, 1.0)
print(f"    ν=1 时 α_i ≡ 1/n：max|α−1/n| = {np.abs(a1 - 1 / len(X6)).max():.1e}，决策函数 = 核密度（Parzen 窗）减常数")

print("\n[7] 重构误差：二维算例与 8 家交易所的分钟收益（bp）")
S2 = np.array([[1, 0.9], [0.9, 1]])
for v in [np.array([2, 2]), np.array([2, -2])]:
    lam, V = np.linalg.eigh(S2)
    pc = V[:, 1]
    spe = np.sum((v - pc * (pc @ v)) ** 2)
    print(f"    x = {v}：马氏 d² = {v @ np.linalg.inv(S2) @ v:.3f}，T²（第一主成分）= {(pc @ v) ** 2 / lam[1]:.3f}，SPE = {spe:.3f}，各坐标 |z| = 2")


def exchanges(n, rng, basis=True):
    f = 8 * rng.standard_normal(n)
    b = 1.0 * rng.standard_normal(n) if basis else np.zeros(n)
    load_b = np.r_[np.ones(4), -np.ones(4)] * 0.5
    return f[:, None] + b[:, None] * load_b[None, :] * 2 + 1.5 * rng.standard_normal((n, 8))


rng = np.random.default_rng(607)
Xtr = exchanges(3000, rng)
Xte = exchanges(2000, rng)
y7 = np.zeros(2000, int)
idx = rng.choice(2000, 40, replace=False)
y7[idx] = 1
ex = rng.integers(0, 8, 40)
Xte[idx, ex] += rng.choice([-1, 1], 40) * 9                    # 单家交易所偏离 9 bp（6σ_e）
mu, Sg = Xtr.mean(0), np.cov(Xtr.T)
lam, V = np.linalg.eigh(Sg)
lam, V = lam[::-1], V[:, ::-1]
print(f"    特征值（bp²）：{np.round(lam, 1)}")
uz = np.abs((Xte - mu) / Xtr.std(0)).max(1)
md = maha_score(Xte, mu, Sg)
for nm, s in [("单变量 max|z|", uz), ("马氏 d²", md)]:
    print(f"    {nm:<14} AUC {auc(s, y7):.3f}，精确率@40 {prec_at_k(s, y7, 40):.3f}")


def spe(X, mu, V, k):
    Z = X - mu
    R = Z - Z @ V[:, :k] @ V[:, :k].T
    return (R ** 2).sum(1)


for k in [1, 2, 3, 4]:
    s = spe(Xte, mu, V, k)
    print(f"    PCA 重构误差 SPE（k={k}） AUC {auc(s, y7):.3f}，精确率@40 {prec_at_k(s, y7, 40):.3f}")
sd = Xtr.std(0)
ae = MLPRegressor(hidden_layer_sizes=(16, 2, 16), activation="tanh", max_iter=3000, random_state=0, alpha=1e-4)
ae.fit((Xtr - mu) / sd, (Xtr - mu) / sd)
rec = (((Xte - mu) / sd - ae.predict((Xte - mu) / sd)) ** 2).sum(1)
print(f"    自编码器 8-16-2-16-8（tanh）重构误差 AUC {auc(rec, y7):.3f}，精确率@40 {prec_at_k(rec, y7, 40):.3f}")
Xc = Xtr.copy()
ci = rng.choice(3000, 150, replace=False)
Xc[ci, 2] += 9                                                 # 训练集里 5% 的行有同一种故障（交易所 3 偏高 9 bp）
muc, Sc = Xc.mean(0), np.cov(Xc.T)
lc, Vc = np.linalg.eigh(Sc)
lc, Vc = lc[::-1], Vc[:, ::-1]
y7b = np.zeros(2000, int)
Xte2 = exchanges(2000, rng)
ib = rng.choice(2000, 40, replace=False)
Xte2[ib, 2] += 9
y7b[ib] = 1
print(f"    训练集 5% 带同一故障：特征值 {np.round(lc[:4], 1)}；PC3 在交易所 3 上的载荷 {Vc[2, 2]:+.3f}")
for k in [1, 2, 3, 4]:
    print(f"      SPE(k={k}) AUC：干净训练 {auc(spe(Xte2, mu, V, k), y7b):.3f}，污染训练 {auc(spe(Xte2, muc, Vc, k), y7b):.3f}")

print("\n[8] 时间序列：残差控制图 vs CUSUM；拉盘砸盘")
rng = np.random.default_rng(608)


def ts_sim(rng, T=24 * 60):
    hour = np.arange(T) % 24
    u = np.zeros(T)
    for t in range(1, T):
        u[t] = 0.3 * u[t - 1] + 0.25 * rng.standard_normal()
    return hour, 3 + 0.5 * np.cos(2 * np.pi * (hour - 15) / 24) + u, 0.008 * rng.standard_normal(T)


def detect(logv, hour, h=5.0):
    prof = np.array([np.median(logv[:24 * 30][hour[:24 * 30] == k]) for k in range(24)])   # 用前 30 天估计
    r = logv - prof[hour]
    ph = np.corrcoef(r[1:24 * 30], r[:24 * 30 - 1])[0, 1]
    e = np.r_[0, r[1:] - ph * r[:-1]]
    sc = 1.4826 * np.median(np.abs(e[:24 * 30] - np.median(e[:24 * 30])))
    z = e / sc
    S, al = 0.0, []
    for t in range(len(z)):
        S = max(0.0, S + z[t] - 0.5)                                # CUSUM，设计变化 δ = 1
        if S >= h:
            al.append(t)
            S = 0.0
    return z, np.array(al)


n_sh = n_cu = 0
d_cu = []
fa_sh = fa_cu = 0
for rep in range(200):
    hour, lv, _ = ts_sim(rng)
    lv[24 * 40:] += 0.3                                             # 第 40 天起成交量水平上移 0.3（×1.35）
    z, al = detect(lv, hour)
    fa_sh += np.sum(np.abs(z[24 * 30:24 * 40]) > 4)
    fa_cu += np.sum((al >= 24 * 30) & (al < 24 * 40))
    n_sh += np.any(np.abs(z[24 * 40:24 * 40 + 48]) > 4)
    post = al[al >= 24 * 40]
    if len(post) and post[0] < 24 * 40 + 48:
        n_cu += 1
        d_cu.append(post[0] - 24 * 40)
print(f"    水平上移 0.3（200 次）：48 小时内报警比例 Shewhart(|z|>4) {n_sh / 200:.2f}，CUSUM(h=5) {n_cu / 200:.2f}，"
      f"CUSUM 中位延迟 {np.median(d_cu):.0f} 小时")
print(f"    变化前 10 天的平均误报：Shewhart {fa_sh / 200:.2f} 次，CUSUM {fa_cu / 200:.2f} 次")
hit_sh = hit_cu = 0
for rep in range(200):
    hour, lv, _ = ts_sim(rng)
    lv[24 * 45 + 3] += 1.2                                          # 单点尖峰（凌晨 3 点）
    z, al = detect(lv, hour)
    hit_sh += abs(z[24 * 45 + 3]) > 4
    hit_cu += np.any((al >= 24 * 45 + 3) & (al <= 24 * 45 + 5))
print(f"    尖峰 +1.2：Shewhart 当时报警 {hit_sh / 200:.2f}，CUSUM 2 小时内报警 {hit_cu / 200:.2f}")
pump_v = np.array([0.4, 0.7, 1.0, 1.3, 1.8, 0.9, 0.4])
pump_r = np.array([0.03, 0.03, 0.03, 0.03, -0.15, -0.02, 0.0])
first_joint, first_sh = [], []
for rep in range(200):
    hour, lv, r = ts_sim(rng)
    s0 = 24 * 50 + 2
    lv[s0:s0 + 7] += pump_v
    r[s0:s0 + 7] += pump_r
    z, _ = detect(lv, hour)
    W = np.convolve(z, np.ones(4), "valid") / 2                     # 过去 4 小时新息 z 之和 / √4
    R4 = np.convolve(r, np.ones(4), "valid") / (0.008 * 2)          # 过去 4 小时累计收益 / (σ√4)
    j = np.where((W[s0 - 3:s0 + 4] > 3) & (R4[s0 - 3:s0 + 4] > 3))[0]
    first_joint.append(j[0] if len(j) else 99)
    k = np.where(np.abs(z[s0:s0 + 7]) > 4)[0]
    first_sh.append(k[0] if len(k) else 99)
fj, fs_ = np.array(first_joint), np.array(first_sh)
print(f"    拉盘（4 小时各 +3%，第 5 小时 −15%）：量价联合规则砸盘前报警 {np.mean(fj <= 3):.2f}，"
      f"首次报警中位第 {np.median(fj[fj < 99]) + 1:.0f} 小时；单看成交量 |z|>4 砸盘前报警 {np.mean(fs_ <= 3):.2f}")

print("\n[9] 无标签评估：注入异常、污染率、共形 p 值 + BH")
rng = np.random.default_rng(609)
Xtr = exchanges(2000, rng)
mu, Sg = Xtr.mean(0), np.cov(Xtr.T)
lam, V = np.linalg.eigh(Sg)
V = V[:, ::-1]
for typ in ["单家坏点", "极端行情", "基差跳变"]:
    Xte = exchanges(1000, rng)
    yy = np.zeros(1000, int)
    ii = rng.choice(1000, 20, replace=False)
    yy[ii] = 1
    if typ == "单家坏点":
        Xte[ii, rng.integers(0, 8, 20)] += rng.choice([-1, 1], 20) * 7
    elif typ == "极端行情":
        Xte[ii] += (rng.choice([-1, 1], 20) * 32)[:, None]          # 所有交易所同时 ±32 bp（4σ_f）
    else:
        Xte[ii] += (rng.choice([-1, 1], 20) * 4)[:, None] * np.r_[np.ones(4), -np.ones(4)][None, :]
    Xall = np.vstack([Xtr, Xte])
    s = {"单变量 max|z|": np.abs((Xte - mu) / Xtr.std(0)).max(1), "马氏 d²": maha_score(Xte, mu, Sg),
         "kNN(k=10)": knn_score(Xtr, Xte, 10), "IF": iforest(Xtr, Xte, 100, 256, np.random.default_rng(11))[0],
         "SPE(k=2)": spe(Xte, mu, V, 2)}
    print(f"    注入「{typ}」20 个：" + "；".join(f"{k} {prec_at_k(v, yy, 20):.2f}" for k, v in s.items()) + "（P@20）")
# 污染率参数只决定阈值
rng = np.random.default_rng(610)
Xn = rng.normal(0, 1, (980, 2))
Xa = rng.normal(0, 1, (20, 2)) * 0.5 + rng.choice([-1, 1], (20, 2)) * 3
X9 = np.vstack([Xn, Xa])
y9 = np.r_[np.zeros(980), np.ones(20)].astype(int)
s9 = -IsolationForest(n_estimators=200, random_state=0).fit(X9).score_samples(X9)
print("    真实污染 2%，contamination = c：")
for c in [0.005, 0.01, 0.02, 0.05, 0.1]:
    thr = np.quantile(s9, 1 - c)
    fl = s9 >= thr
    print(f"      c = {c:<6} 报警 {fl.sum():>4} 个，精确率 {y9[fl].mean():.3f}，召回率 {fl[y9 == 1].mean():.3f}")
# 共形 p 值
cal = np.array([0.12, 0.25, 0.31, 0.38, 0.44, 0.5, 0.57, 0.63, 0.7, 0.78, 0.85, 0.93, 1.02, 1.1, 1.21, 1.35, 1.52, 1.8, 2.4])
tst = np.array([3.1, 2.9, 2.1, 1.05])
pv = (1 + (cal[None, :] >= tst[:, None]).sum(1)) / (len(cal) + 1)


def bh(p, q):
    m = len(p)
    o = np.argsort(p)
    ok = np.where(p[o] <= q * np.arange(1, m + 1) / m)[0]
    rej = np.zeros(m, bool)
    if len(ok):
        rej[o[:ok[-1] + 1]] = True
    return rej


print(f"    算例：19 个校准分数、4 个待检分数 {tst} → 共形 p 值 {pv}；BH(q=0.2) 拒绝 {bh(pv, 0.2).sum()} 个，Bonferroni(0.2/4) 拒绝 {(pv <= 0.05).sum()} 个")


def conformal_sim(rng, drift=1.0, cal_cont=0.0, reps=300, q=0.1, ncal=500):
    fdp, pw = [], []
    for _ in range(reps):
        tr = rng.normal(0, 1, (500, 2))
        m_, S_ = tr.mean(0), np.cov(tr.T)
        ca = rng.normal(0, 1, (ncal, 2))
        nc = int(cal_cont * ncal)
        if nc:
            ca[:nc] = rng.normal(0, 1, (nc, 2)) * 0.5 + 3.2
        te = rng.normal(0, 1, (1000, 2)) * drift
        ya = np.zeros(1000, bool)
        ya[:50] = True
        te[:50] = rng.normal(0, 1, (50, 2)) * 0.5 + 3.2
        sc_, st_ = maha_score(ca, m_, S_), maha_score(te, m_, S_)
        p = (1 + (sc_[None, :] >= st_[:, None]).sum(1)) / (ncal + 1)
        rj = bh(p, q)
        fdp.append((rj & ~ya).sum() / max(rj.sum(), 1))
        pw.append((rj & ya).sum() / 50)
    return np.mean(fdp), np.mean(pw)


rng = np.random.default_rng(611)
for nm, kw in [("校准集与测试正常点同分布", {}), ("测试正常点尺度漂移 ×1.3", {"drift": 1.3}), ("校准集混入 5% 异常", {"cal_cont": 0.05})]:
    f_, p_ = conformal_sim(rng, **kw)
    print(f"    共形 p 值 + BH(q=0.1)，{nm}：平均 FDP {f_:.3f}，功效 {p_:.3f}")
print("    校准集大小 n（m=1000，k=50 个异常，临界 m/(kq)−1 = 199）的功效："
      + "，".join(f"n={n} {conformal_sim(rng, reps=100, ncal=n)[1]:.3f}" for n in [200, 100, 50]))

print("\n[10] 洗售：交易图特征 + Isolation Forest（成交 ≥ 10 笔的账户）")


def wash_sim(rng, n_ret=400, n_mm=15, n_ring=6, camo=0.0):
    """返回成交列表 (卖方, 买方, 数量) 与账户类型（0 散户，1 做市商，2 洗售）。
    camo = 每笔洗售成交平均附带的伪装成交笔数（与随机散户 / 做市商的真实成交）。"""
    trades = []
    n_acc = n_ret + n_mm
    typ = [0] * n_ret + [1] * n_mm
    bias = rng.uniform(-1, 1, n_ret)
    for i in range(n_ret):
        for _ in range(1 + rng.poisson(np.exp(rng.normal(1.8, 0.8)))):
            cp = n_ret + rng.integers(n_mm) if rng.random() < 0.7 else rng.integers(n_ret)
            if cp == i:
                continue
            sz = np.exp(rng.normal(0, 1))
            buy = rng.random() < (1 + 0.6 * bias[i]) / 2
            trades.append((cp, i, sz) if buy else (i, cp, sz))
    for _ in range(300):                                            # 做市商之间对冲库存
        a_, b_ = rng.choice(n_mm, 2, replace=False)
        trades.append((n_ret + a_, n_ret + b_, np.exp(rng.normal(0.5, 1))))
    for r in range(n_ring):
        s = int(rng.choice([2, 3]))                                 # 2 人对倒或 3 人轮转
        mem = list(range(n_acc, n_acc + s))
        n_acc += s
        typ += [2] * s
        base = np.exp(rng.normal(0.3, 0.5))
        for t in range(int(rng.integers(15, 40)) * s):
            k = t % s
            trades.append((mem[k], mem[(k + 1) % s], base * np.exp(0.05 * rng.standard_normal())))
            for _ in range(rng.poisson(camo)):
                cp = n_ret + rng.integers(n_mm) if rng.random() < 0.7 else rng.integers(n_ret)
                sz = base * np.exp(0.3 * rng.standard_normal())
                trades.append((mem[k], cp, sz) if rng.random() < 0.5 else (cp, mem[k], sz))
    return trades, np.array(typ)


def wash_features(trades, n):
    W = np.zeros((n, n))                                            # W[u, v] = u 卖给 v 的总量
    cnt = np.zeros(n)
    for s_, b_, q_ in trades:
        W[s_, b_] += q_
        cnt[s_] += 1
        cnt[b_] += 1
    sell, buy = W.sum(1), W.sum(0)
    vol = sell + buy
    pair = W + W.T
    hhi = ((pair / vol[:, None]) ** 2).sum(1)                      # 对手方集中度（按成交量的 HHI）
    ndeg = (pair > 0).sum(1)
    loop2 = np.minimum(W, W.T).sum(1) * 2                           # 往返（2 环）上的成交量
    Wb = W > 0
    loop3 = np.zeros(n)
    for u in range(n):                                              # 3 环：u→v→w→u，按三条边的最小量计
        for v in np.where(Wb[u])[0]:
            ws = np.where(Wb[v] & Wb[:, u])[0]
            if len(ws):
                loop3[u] += 2 * np.minimum(np.minimum(W[u, v], W[v, ws]), W[ws, u]).sum()
    loop = np.minimum((loop2 + loop3) / vol, 1)
    net = np.abs(buy - sell) / vol
    plain = np.c_[np.log(vol), np.log(cnt), net]                    # 普通特征：成交量、笔数、净买卖比例
    graph = np.c_[net, np.log(ndeg), hhi, loop]                     # 图特征：净比例、对手方个数、集中度、环路占比
    return plain, graph, cnt, (ndeg, hhi, loop, net)


for camo in [0.0, 0.5, 1.0, 2.0]:
    res = []
    for rep in range(3):
        rng = np.random.default_rng(6120 + rep)
        tr_, ty_ = wash_sim(rng, camo=camo)
        pl, gr, cnt, raw = wash_features(tr_, len(ty_))
        keep = cnt >= 10
        pl, gr, ty = pl[keep], gr[keep], ty_[keep]
        yw = (ty == 2).astype(int)
        k = yw.sum()
        sp = iforest(pl, pl, 100, 64, np.random.default_rng(rep))[0]
        sg = iforest(gr, gr, 100, 64, np.random.default_rng(rep))[0]
        sg2 = iforest(gr, gr, 100, 256, np.random.default_rng(rep))[0]
        res.append([prec_at_k(sp, yw, k), prec_at_k(sg, yw, k), prec_at_k(sg2, yw, k), auc(sp, yw), auc(sg, yw),
                    np.mean(ty[np.argsort(-sp)[:k]] == 1)])
        if camo == 0 and rep == 0:
            ndeg, hhi, loop, net = (r_[keep] for r_ in raw)
            print("    第一次模拟（中位数）   个数   对手方数   HHI   环路占比   净比例")
            for t_, nm in [(0, "散户  "), (1, "做市商"), (2, "洗售  ")]:
                m_ = ty == t_
                print(f"      {nm}            {m_.sum():>4}   {np.median(ndeg[m_]):>6.0f}   {np.median(hhi[m_]):.2f}   {np.median(loop[m_]):>6.2f}   {np.median(net[m_]):>6.2f}")
            print("    伪装   P@k：普通 / 图ψ64 / 图ψ256    AUC：普通 / 图ψ64    普通特征前 k 名中做市商占比")
    r_ = np.mean(res, 0)
    print(f"    {camo:>4}        {r_[0]:.3f} / {r_[1]:.3f} / {r_[2]:.3f}         {r_[3]:.3f} / {r_[4]:.3f}           {r_[5]:.3f}")

print("\n[11] 阈值博弈：被抓则收益没收，U = b·a·(1−P) − L·P，P = Φ((a−τ)/σ)")
b = np.exp(0.5 * stats.norm.ppf((np.arange(1000) + 0.5) / 1000))   # 1000 个操纵者单位刷量的收益：对数正态的分位点
amax = 6.0


def best_resp(tau, sig, L, bb=b):
    """U'(a) ∝ σ(m(z) − z) − τ − L/b，m 为 Mills 比，m(z) − z 严格递减 → 二分求唯一驻点，再截到 [0, amax]。"""
    rhs = (tau + L / bb) / sig
    lo, hi = np.full(len(bb), -30.0), np.full(len(bb), 8.0)
    for _ in range(45):
        z = (lo + hi) / 2
        g = special.ndtr(-z) * np.sqrt(2 * np.pi) * np.exp(z * z / 2) - z - rhs
        lo, hi = np.where(g > 0, z, lo), np.where(g > 0, hi, z)
    return np.clip(tau + sig * (lo + hi) / 2, 0, amax)


def loss(tau, sig, L):
    a_ = best_resp(tau, sig, L)
    P = stats.norm.sf((tau - a_) / sig)
    fpr_ = stats.norm.sf(tau / np.sqrt(1 + sig ** 2))
    return 20 * fpr_ + np.mean(a_ * (1 - P)), a_, P, fpr_       # 误报成本（每 1% 误报 0.2）+ 漏掉的刷量


ag = np.linspace(0, amax, 6001)
P_ = stats.norm.sf((2.5 - ag) / 0.3)
U_ = b[::100, None] * ag[None, :] * (1 - P_) - 4 * P_
print(f"    二分解 vs 网格搜索（τ=2.5, σ=0.3, L=4）：最大差 {np.abs(best_resp(2.5, 0.3, 4, b[::100]) - ag[U_.argmax(1)]).max():.1e}")
print("    σ    τ    平均刷量  被抓概率  τ−a* 中位数  误报率   （L=4）")
for sig in [0.1, 0.5, 1.0]:
    for tau in [2.0, 3.0]:
        _, a_, P, fpr_ = loss(tau, sig, 4)
        print(f"    {sig:<4} {tau}   {a_.mean():>7.3f}  {P.mean():>7.3f}  {np.median(tau - a_):>10.3f}  {fpr_:>8.4f}")
taus = np.linspace(0.5, 6, 111)
for L in [1, 4, 10]:
    for sig in ([0.1, 0.25, 0.5, 0.75, 1.0, 1.5] if L == 4 else [0.1, 0.75]):
        ls = np.array([loss(t, sig, L)[0] for t in taus])
        fpr_ = stats.norm.sf(taus / np.sqrt(1 + sig ** 2))
        ln = 20 * fpr_ + amax * stats.norm.cdf((taus - amax) / sig)   # 假设操纵者不适应（一直 a = amax）
        i_s, i_n = ls.argmin(), ln.argmin()
        print(f"    L={L:<2} σ={sig:<4}：预判适应的最优 τ = {taus[i_s]:.2f}（损失 {ls[i_s]:.3f}）；天真的 τ = {taus[i_n]:.2f}（真实损失 {ls[i_n]:.3f}）")
