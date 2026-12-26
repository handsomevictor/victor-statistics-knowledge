"""B08 聚类 —— k-means（Lloyd 算法，手写 vs scikit-learn；随机初始化 vs k-means++）、选择 k（肘部、轮廓系数、BIC）、
高斯混合模型的 EM（手写 vs scikit-learn，对数似然单调上升）、层次聚类（手写 vs scipy）、DBSCAN（手写 vs scikit-learn）、
不同形状数据上的比较（调整兰德指数 ARI）。
运行：python B08_clustering.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import multivariate_normal
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(108)
X, ytrue = make_blobs(400, centers=[[0, 0], [4, 0], [2, 3.5], [6, 4]], cluster_std=[0.8, 1.0, 0.7, 1.1], random_state=8)


# ---------- 1. k-means：Lloyd 算法 ----------
def lloyd(X, C, iters=300):
    hist = []
    for _ in range(iters):
        D = ((X[:, None] - C[None]) ** 2).sum(-1); lab = D.argmin(1)
        hist.append(D[np.arange(len(X)), lab].sum())
        Cn = np.array([X[lab == k].mean(0) if np.any(lab == k) else C[k] for k in range(len(C))])
        if np.allclose(Cn, C):
            break
        C = Cn
    return C, lab, hist
C0 = X[rng.choice(len(X), 4, replace=False)]
C, lab, hist = lloyd(X, C0.copy())
sk = KMeans(4, init=C0, n_init=1, tol=0, algorithm="lloyd").fit(X)
print(f"[1] 手写 Lloyd：{len(hist)} 次迭代，惯性（组内平方和）{hist[-1]:.4f}   sklearn {sk.inertia_:.4f}   标签 ARI {adjusted_rand_score(lab, sk.labels_):.4f}   "
      f"惯性单调不增：{np.all(np.diff(hist) <= 1e-9)}")
Xh, _ = make_blobs(600, centers=12, cluster_std=0.6, center_box=(-12, 12), random_state=3)
rand = [lloyd(Xh, Xh[rng.choice(600, 12, replace=False)].copy())[2][-1] for _ in range(100)]
pp = [KMeans(12, init="k-means++", n_init=1, random_state=s).fit(Xh).inertia_ for s in range(100)]
print(f"    12 个簇、100 次运行的最终惯性：随机初始化 中位数 {np.median(rand):.1f}（最好 {min(rand):.1f}，最差 {max(rand):.1f}）   "
      f"k-means++ 中位数 {np.median(pp):.1f}（最好 {min(pp):.1f}，最差 {max(pp):.1f}）")

# ---------- 2. 选择 k：肘部、轮廓系数 ----------
def silhouette(X, lab):
    D = squareform(pdist(X)); s = np.zeros(len(X))
    for i in range(len(X)):
        same = lab == lab[i]; a = D[i, same].sum() / max(same.sum() - 1, 1)
        b = min(D[i, lab == k].mean() for k in np.unique(lab) if k != lab[i]); s[i] = (b - a) / max(a, b)
    return s.mean()
print("[2] k：" + "   ".join(f"k={k} 惯性 {KMeans(k, n_init=10, random_state=0).fit(X).inertia_:.0f} 轮廓 {silhouette_score(X, KMeans(k, n_init=10, random_state=0).fit_predict(X)):.3f}" for k in range(2, 8)))
lab4 = KMeans(4, n_init=10, random_state=0).fit_predict(X)
print(f"    手写轮廓系数 {silhouette(X, lab4):.6f} vs sklearn {silhouette_score(X, lab4):.6f}")


# ---------- 3. 高斯混合模型的 EM ----------
def em_gmm(X, mu, iters=500, tol=1e-10):
    n, p = X.shape; K = len(mu); S = np.array([np.cov(X.T) for _ in range(K)]); pi = np.ones(K) / K; ll_hist = []
    for _ in range(iters):
        dens = np.column_stack([pi[k] * multivariate_normal(mu[k], S[k]).pdf(X) for k in range(K)])
        ll = np.log(dens.sum(1)).sum(); ll_hist.append(ll)
        R = dens / dens.sum(1, keepdims=True)                                 # E 步：责任 r_ik
        Nk = R.sum(0); pi = Nk / n; mu = (R.T @ X) / Nk[:, None]              # M 步
        S = np.array([((R[:, k, None] * (X - mu[k])).T @ (X - mu[k])) / Nk[k] + 1e-6 * np.eye(p) for k in range(K)])
        if len(ll_hist) > 1 and ll_hist[-1] - ll_hist[-2] < tol:
            break
    return pi, mu, S, np.array(ll_hist), R
mu0 = X[rng.choice(len(X), 4, replace=False)]
pi, mu, S, ll, R = em_gmm(X, mu0.copy())
gm = GaussianMixture(4, covariance_type="full", means_init=mu0, weights_init=np.ones(4) / 4, precisions_init=np.array([np.linalg.inv(np.cov(X.T))] * 4),
                     tol=1e-12, max_iter=2000, reg_covar=1e-6).fit(X)
order = [np.argmin(((gm.means_ - m) ** 2).sum(1)) for m in mu]
print(f"[3] EM：{len(ll)} 次迭代，对数似然 {ll[0]:.2f} → {ll[-1]:.4f}（单调不减：{np.all(np.diff(ll) >= -1e-8)}）   sklearn 平均对数似然 × n = {gm.score(X) * len(X):.4f}   "
      f"均值最大差 {np.abs(gm.means_[order] - mu).max():.1e}   与真实标签 ARI {adjusted_rand_score(ytrue, R.argmax(1)):.3f}")
print("    BIC（越小越好）：" + "   ".join(f"K={k} {GaussianMixture(k, n_init=5, random_state=0).fit(X).bic(X):.1f}" for k in range(1, 8)))


# ---------- 4. 层次聚类：手写（朴素 O(n³)）vs scipy ----------
def agglom(X, method):
    D = squareform(pdist(X)); n = len(X); clusters = {i: [i] for i in range(n)}; heights = []
    while len(clusters) > 1:
        keys = list(clusters); best = (np.inf, None, None)
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                d = D[np.ix_(clusters[keys[a]], clusters[keys[b]])]
                v = {"single": d.min(), "complete": d.max(), "average": d.mean()}[method]
                if v < best[0]:
                    best = (v, keys[a], keys[b])
        v, a, b = best; clusters[a] = clusters[a] + clusters.pop(b); heights.append(v)
    return np.array(heights)
Xs = X[rng.choice(400, 60, replace=False)]
for m in ["single", "complete", "average"]:
    Z = linkage(Xs, m)
    print(f"[4] {m:<8} 链接：手写合并高度与 scipy 最大差 {np.abs(np.sort(agglom(Xs, m)) - np.sort(Z[:, 2])).max():.1e}   "
          f"共表相关系数 {cophenet(Z, pdist(Xs))[0]:.3f}   切成 4 簇的 ARI（全部 400 点）{adjusted_rand_score(ytrue, fcluster(linkage(X, m), 4, 'maxclust')):.3f}")
print(f"    Ward 链接 4 簇 ARI {adjusted_rand_score(ytrue, AgglomerativeClustering(4, linkage='ward').fit_predict(X)):.3f}")


# ---------- 5. DBSCAN：手写 vs sklearn ----------
def dbscan(X, eps, minpts):
    D = squareform(pdist(X)); nb = [np.where(D[i] <= eps)[0] for i in range(len(X))]
    core = np.array([len(v) >= minpts for v in nb]); lab = -np.ones(len(X), int); c = 0
    for i in range(len(X)):
        if not core[i] or lab[i] >= 0:
            continue
        stack = [i]; lab[i] = c
        while stack:
            j = stack.pop()
            if core[j]:
                for k in nb[j]:
                    if lab[k] < 0:
                        lab[k] = c; stack.append(k)
        c += 1
    return lab, core
Xm, ym = make_moons(400, noise=0.08, random_state=1)
Xm = np.r_[Xm, rng.uniform(-1.5, 2.5, (30, 2))]
lab, core = dbscan(Xm, 0.15, 5)
sk = DBSCAN(eps=0.15, min_samples=5).fit(Xm)
core_sk = np.zeros(len(Xm), bool); core_sk[sk.core_sample_indices_] = True
print(f"[5] DBSCAN（ε = 0.15, minPts = 5）：核心点集合相同 {np.array_equal(core, core_sk)}   噪声点集合相同 {np.array_equal(lab < 0, sk.labels_ < 0)}   "
      f"核心点的划分 ARI {adjusted_rand_score(lab[core], sk.labels_[core]):.3f}   簇数 {lab.max() + 1}   噪声点 {np.sum(lab < 0)}")

# ---------- 6. 四种算法在不同形状数据上的 ARI ----------
Xa = X @ np.array([[0.6, -0.64], [-0.41, 0.85]])                               # 各向异性（拉伸）
Xv, yv = make_blobs(400, centers=[[0, 0], [3, 0], [8, 0]], cluster_std=[0.3, 0.3, 2.0], random_state=2)
sets = {"球形团": (X, ytrue, 4, 0.5), "拉伸团": (Xa, ytrue, 4, 0.35), "双月": (Xm[:400], ym, 2, 0.15), "密度不同": (Xv, yv, 3, 0.5)}
print("[6] ARI（越接近 1 越好）：")
for name, (Z_, yy, k, eps) in sets.items():
    r = {"k-means": KMeans(k, n_init=10, random_state=0).fit_predict(Z_),
         "GMM": GaussianMixture(k, n_init=5, random_state=0).fit(Z_).predict(Z_),
         "单链接": fcluster(linkage(Z_, "single"), k, "maxclust"),
         "Ward": AgglomerativeClustering(k, linkage="ward").fit_predict(Z_),
         "DBSCAN": DBSCAN(eps=eps, min_samples=5).fit_predict(Z_)}
    print(f"    {name:<5}：" + "   ".join(f"{a} {adjusted_rand_score(yy, l):.3f}" for a, l in r.items()))
