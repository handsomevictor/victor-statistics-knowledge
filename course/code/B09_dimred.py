"""B09 降维 —— PCA（SVD 手写 vs scikit-learn，重构误差 = 被丢弃的特征值之和）、收益率曲线的水平/斜率/曲率、
平行分析选维数、核 PCA（手写 vs scikit-learn）、经典 MDS = PCA、t-SNE（手写 vs scikit-learn）、t-SNE 的误导、
简化版 UMAP（手写；环境中未安装 umap-learn）与各方法的局部 / 全局结构保持度。
运行：python B09_dimred.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据：scikit-learn 自带的手写数字（load_digits，1797 张 8×8 图像）与模拟数据。
"""
import numpy as np
from scipy.optimize import curve_fit
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.datasets import load_digits, make_circles, make_swiss_roll
from sklearn.decomposition import PCA, KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.manifold._t_sne import _joint_probabilities

rng = np.random.default_rng(109)

# ---------- 1. PCA = 中心化数据的 SVD ----------
X, digit = load_digits(return_X_y=True)
Xc = X - X.mean(0)
U, d, Vt = np.linalg.svd(Xc, full_matrices=False)
lam = d ** 2 / (len(X) - 1)
sk = PCA().fit(X)
k = 10
Xk = (U[:, :k] * d[:k]) @ Vt[:k]
print(f"[1] 手写数字 1797×64：特征值与 sklearn 最大差 {np.abs(lam - sk.explained_variance_).max():.1e}   "
      f"前 2/10/20 个主成分解释方差 {lam[:2].sum() / lam.sum():.3f} / {lam[:10].sum() / lam.sum():.3f} / {lam[:20].sum() / lam.sum():.3f}")
print(f"    k=10 重构误差平方和 {((Xc - Xk) ** 2).sum():.1f} = (n-1)×被丢弃特征值之和 {(len(X) - 1) * lam[k:].sum():.1f}   "
      f"解释 90% 方差需要 {np.searchsorted(np.cumsum(lam) / lam.sum(), 0.9) + 1} 个主成分")

# ---------- 2. 收益率曲线：水平、斜率、曲率 ----------
mat = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
load_true = np.c_[np.ones(10), -np.exp(-mat / 3), (mat / 3) * np.exp(-mat / 3)]   # Nelson–Siegel 形状
F = rng.normal(size=(1000, 3)) * [8, 4, 2]                                         # 每日变化（基点）
dY = F @ load_true.T + rng.normal(size=(1000, 10)) * 0.8
p = PCA(3).fit(dY)
cosines = [abs(np.dot(p.components_[i], v) / np.linalg.norm(v)) for i, v in enumerate(np.linalg.qr(load_true)[0].T)]
print(f"[2] 收益率曲线 10 个期限：前 3 个主成分解释 {p.explained_variance_ratio_.round(3)}（合计 {p.explained_variance_ratio_.sum():.3f}）   "
      f"与正交化的真实因子载荷的 |cos| {np.round(cosines, 3)}")

# ---------- 3. 平行分析：特征值是否超过打乱后数据的特征值 ----------
def parallel(Z, B=50, q=95):
    ev = np.linalg.eigvalsh(np.corrcoef(Z.T))[::-1]
    perm = np.array([np.linalg.eigvalsh(np.corrcoef(np.column_stack([rng.permutation(c) for c in Z.T]).T))[::-1] for _ in range(B)])
    return int(np.sum(np.cumprod(ev > np.percentile(perm, q, axis=0))))
for r in [2, 4, 6]:
    Z = rng.normal(size=(300, r)) @ rng.normal(size=(r, 30)) * 0.6 + rng.normal(size=(300, 30))
    ev = np.linalg.eigvalsh(np.corrcoef(Z.T))[::-1]
    print(f"[3] 真实因子数 {r}：平行分析选 {parallel(Z)}   Kaiser 准则（特征值 > 1）选 {np.sum(ev > 1)}")

# ---------- 4. 核 PCA ----------
Xr, yr = make_circles(400, factor=0.3, noise=0.05, random_state=0)
g = 2.0
K = np.exp(-g * squareform(pdist(Xr, "sqeuclidean")))
n = len(Xr); H = np.eye(n) - 1 / n
Kc = H @ K @ H                                                         # 特征空间中心化
w, V = np.linalg.eigh(Kc); w, V = w[::-1], V[:, ::-1]
Z_hand = V[:, :2] * np.sqrt(w[:2])                                     # 训练点的投影 = √λ · 特征向量
kp = KernelPCA(2, kernel="rbf", gamma=g).fit(Xr)
Z_sk = kp.transform(Xr)
acc = lambda Z: LogisticRegression().fit(Z[:, :1], yr).score(Z[:, :1], yr)
print(f"[4] 核 PCA（RBF，γ={g}）：特征值与 sklearn 最大差 {np.abs(w[:2] - kp.eigenvalues_).max():.1e}   "
      f"投影最大差（允许符号翻转）{max(min(np.abs(Z_hand[:, j] - s * Z_sk[:, j]).max() for s in (1, -1)) for j in range(2)):.1e}   "
      f"只用第 1 个成分做逻辑回归的准确率：线性 PCA {acc(PCA(2).fit_transform(Xr)):.3f}  核 PCA {acc(Z_hand):.3f}")
Xr4, yr4 = make_circles(400, factor=0.4, noise=0.06, random_state=0)
Z4 = KernelPCA(4, kernel="rbf", gamma=g).fit_transform(Xr4)
print("    内圆半径 0.4 时，逐个核主成分单独分类的准确率：" + "  ".join(f"KPC{j + 1} {LogisticRegression().fit(Z4[:, j:j + 1], yr4).score(Z4[:, j:j + 1], yr4):.2f}" for j in range(4))
      + "   （分开两圈的方向不一定是第 1 个成分）")

# ---------- 5. 经典 MDS = PCA ----------
D2 = squareform(pdist(Xc[:300], "sqeuclidean"))
B = -0.5 * (np.eye(300) - 1 / 300) @ D2 @ (np.eye(300) - 1 / 300)
wb, Vb = np.linalg.eigh(B); Ymds = Vb[:, ::-1][:, :2] * np.sqrt(wb[::-1][:2])
Ypca = PCA(2).fit_transform(Xc[:300])
print(f"[5] 经典 MDS（双中心化距离矩阵的特征分解）与 PCA 得分最大差（允许符号翻转）"
      f"{max(min(np.abs(Ymds[:, j] - s * Ypca[:, j]).max() for s in (1, -1)) for j in range(2)):.1e}")


# ---------- 6. t-SNE ----------
def cond_P(D2, perp, tol=1e-5):
    n = len(D2); P = np.zeros((n, n)); target = np.log(perp)
    for i in range(n):
        lo, hi, beta = 0.0, np.inf, 1.0; d = np.delete(D2[i], i)
        for _ in range(100):
            e = np.exp(-(d - d.min()) * beta); s = e.sum(); pr = e / s
            H_ = -np.sum(pr * np.log(np.maximum(pr, 1e-300)))          # 熵（自然对数）
            if abs(H_ - target) < tol:
                break
            if H_ > target:
                lo = beta; beta = beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi = beta; beta = (beta + lo) / 2
        P[i, np.arange(n) != i] = pr
    return P

def tsne(X, perp=30, iters=1000, seed=0):
    n = len(X); P = cond_P(squareform(pdist(X, "sqeuclidean")), perp); P = (P + P.T) / (2 * n); P = np.maximum(P, 1e-12)
    r = np.random.default_rng(seed); Y = r.normal(size=(n, 2)) * 1e-4
    vel = np.zeros_like(Y); gains = np.ones_like(Y); lr = max(n / 12 / 4, 50)
    for t in range(iters):
        ex = 12.0 if t < 250 else 1.0; mom = 0.5 if t < 250 else 0.8
        num = 1 / (1 + squareform(pdist(Y, "sqeuclidean"))); np.fill_diagonal(num, 0); Q = np.maximum(num / num.sum(), 1e-12)
        G = 4 * (((ex * P - Q) * num)[:, :, None] * (Y[:, None] - Y[None])).sum(1)
        gains = np.where(np.sign(G) != np.sign(vel), gains + 0.2, gains * 0.8).clip(0.01)
        vel = mom * vel - lr * gains * G; Y = Y + vel
    return Y, np.sum(P * np.log(P / Q))

Xs = X[:500]
Dsq = squareform(pdist(Xs, "sqeuclidean"))
P_hand = cond_P(Dsq, 30); P_hand = (P_hand + P_hand.T) / (2 * 500)
P_sk = squareform(_joint_probabilities(Dsq.astype(np.float32), 30, 0))
Yh, kl_h = tsne(Xs, 30)
ts = TSNE(2, perplexity=30, method="exact", init="random", random_state=0).fit(Xs)
print(f"[6] t-SNE（数字前 500 张，困惑度 30）：联合概率 P 与 sklearn 最大差 {np.abs(P_hand - P_sk).max():.1e}   "
      f"KL(P‖Q)：手写 {kl_h:.3f}  sklearn(exact) {ts.kl_divergence_:.3f}   "
      f"可信度（10 近邻）：手写 {trustworthiness(Xs, Yh, n_neighbors=10):.3f}  sklearn {trustworthiness(Xs, ts.embedding_, n_neighbors=10):.3f}  PCA {trustworthiness(Xs, PCA(2).fit_transform(Xs), n_neighbors=10):.3f}")

# ---------- 7. t-SNE 会误导：簇的大小与簇间距离 ----------
A = rng.normal(size=(150, 10)); Bb = rng.normal(size=(150, 10)) * 10 + 60
Y, _ = tsne(np.r_[A, Bb], 30, 750)
spread = lambda Z: np.sqrt(((Z - Z.mean(0)) ** 2).sum(1).mean())
print(f"[7] 两簇标准差 1 vs 10：原空间散布比 {spread(Bb) / spread(A):.1f}，t-SNE 中散布比 {spread(Y[150:]) / spread(Y[:150]):.2f}")
C3 = np.r_[rng.normal(size=(100, 10)), rng.normal(size=(100, 10)) + np.r_[10, np.zeros(9)], rng.normal(size=(100, 10)) + np.r_[60, np.zeros(9)]]
cen = lambda Z: [Z[i * 100:(i + 1) * 100].mean(0) for i in range(3)]
for perp in [5, 30, 100]:
    Y, _ = tsne(C3, perp, 750); c = cen(Y); c0 = cen(C3)
    print(f"    三簇中心距离 A–B : A–C 原空间 1 : {np.linalg.norm(c0[2] - c0[0]) / np.linalg.norm(c0[1] - c0[0]):.1f}，"
          f"t-SNE（困惑度 {perp:>3}）1 : {np.linalg.norm(c[2] - c[0]) / np.linalg.norm(c[1] - c[0]):.2f}")


# ---------- 8. 简化版 UMAP（手写）与各方法的比较 ----------
def umap(X, k=15, min_dist=0.1, epochs=300, neg=5, seed=0):
    r = np.random.default_rng(seed); n = len(X); D = squareform(pdist(X))
    nn = np.argsort(D, 1)[:, 1:k + 1]; dn = np.take_along_axis(D, nn, 1); rho = dn[:, 0]
    W = np.zeros((n, n))
    for i in range(n):                                                 # σ_i：使 Σ exp(-(d-ρ)/σ) = log2 k
        lo, hi = 1e-6, 1e3
        for _ in range(64):
            s = (lo + hi) / 2
            if np.exp(-(dn[i] - rho[i]) / s).sum() > np.log2(k):
                hi = s
            else:
                lo = s
        W[i, nn[i]] = np.exp(-(dn[i] - rho[i]) / s)
    W = W + W.T - W * W.T                                               # 模糊并集
    xs = np.linspace(0, 3, 300)
    (a, b), _ = curve_fit(lambda x, a, b: 1 / (1 + a * x ** (2 * b)), xs, np.where(xs < min_dist, 1, np.exp(-(xs - min_dist))))
    Lap = np.eye(n) - W / np.sqrt(np.outer(W.sum(1), W.sum(1)))         # 谱初始化：归一化拉普拉斯的小特征向量
    Y = np.linalg.eigh(Lap)[1][:, 1:3]; Y = 10 * Y / np.abs(Y).max()
    I, J = np.nonzero(np.triu(W)); w = W[I, J]
    for ep in range(epochs):
        alpha = 1 - ep / epochs
        for e in np.nonzero(r.random(len(w)) < w)[0]:                   # 按权重抽边
            i, j = I[e], J[e]; d2 = ((Y[i] - Y[j]) ** 2).sum()
            g = -2 * a * b * d2 ** (b - 1) / (1 + a * d2 ** b) if d2 > 0 else 0
            step = np.clip(g * (Y[i] - Y[j]), -4, 4) * alpha; Y[i] += step; Y[j] -= step
            for kk in r.integers(0, n, neg):
                d2 = ((Y[i] - Y[kk]) ** 2).sum()
                g = 2 * b / ((0.001 + d2) * (1 + a * d2 ** b))
                Y[i] += np.clip(g * (Y[i] - Y[kk]), -4, 4) * alpha
    return Y, a, b

Xw, tw = make_swiss_roll(600, noise=0.3, random_state=0)
Yu, a, b = umap(Xw)
emb = {"PCA": PCA(2).fit_transform(Xw), "核 PCA": KernelPCA(2, kernel="rbf", gamma=0.01).fit_transform(Xw),
       "t-SNE": TSNE(2, perplexity=30, random_state=0).fit_transform(Xw), "UMAP（手写）": Yu}
dw = pdist(Xw)
Dw = squareform(dw); Gk = np.where(Dw <= np.sort(Dw, 1)[:, [10]], Dw, 0); geo = squareform(shortest_path(np.maximum(Gk, Gk.T), directed=False), checks=False)
print(f"[8] 瑞士卷 600 点（min_dist=0.1 拟合得 a={a:.3f}, b={b:.3f}）：")
for name, Y in emb.items():
    print(f"    {name:<9} 可信度(10 近邻) {trustworthiness(Xw, Y, n_neighbors=10):.3f}   "
          f"嵌入距离与原空间欧氏距离的 Spearman ρ {spearmanr(dw, pdist(Y))[0]:.3f}   与流形上测地距离的 Spearman ρ {spearmanr(geo, pdist(Y))[0]:.3f}")
