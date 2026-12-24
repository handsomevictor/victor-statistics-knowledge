"""C16 图神经网络：图的表示与拉普拉斯、图傅里叶变换与低通滤波、随机块模型（SBM）上的半监督节点分类
（标签传播、只用特征、特征 + 邻居聚合、手写反向传播的两层 GCN）、同配性与异配性、过平滑、
GraphSAGE 的邻居采样方差、GAT 注意力系数、钱包欺诈检测。

只用 numpy / scipy / sklearn（没有 torch / networkx）。
"""
import numpy as np
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(16)


def gcn_norm(A, self_loops=True):
    """Â = D̃^{-1/2} (A + I) D̃^{-1/2}（self_loops=False 时不加自环）。"""
    At = A + np.eye(len(A)) if self_loops else A.astype(float)
    d = At.sum(1)
    dinv = 1 / np.sqrt(np.maximum(d, 1e-12))
    return At * dinv[:, None] * dinv[None, :]


def sbm(n, K, h, deg, rng):
    """K 个等大社区的随机块模型；期望平均度 deg，期望的同类边比例（边同配性）h。"""
    y = np.repeat(np.arange(K), n // K)
    m = n // K
    p_in = min(1.0, h * deg / (m - 1))
    p_out = min(1.0, (1 - h) * deg / (n - m))
    P = np.where(y[:, None] == y[None, :], p_in, p_out)
    U = rng.uniform(size=(n, n))
    A = np.triu(U < P, 1)
    A = (A | A.T).astype(float)
    return A, y


def features(y, d, sep, rng, K):
    """节点特征：x_i = μ_{y_i} + 噪声；sep 控制类中心的距离（特征本身的信息量）。"""
    mu = rng.standard_normal((K, d))
    mu = sep * mu / np.linalg.norm(mu, axis=1, keepdims=True)
    return mu[y] + rng.standard_normal((len(y), d))


def split(y, per_class, rng):
    tr = np.concatenate([rng.choice(np.where(y == c)[0], per_class, replace=False) for c in np.unique(y)])
    te = np.setdiff1d(np.arange(len(y)), tr)
    return tr, te


def edge_homophily(A, y):
    i, j = np.nonzero(np.triu(A, 1))
    return np.mean(y[i] == y[j])


def logreg_acc(Z, y, tr, te):
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Z[tr], y[tr])
    return clf.score(Z[te], y[te])


def label_prop(A, y, tr, K, alpha=0.9, iters=50):
    """Zhou et al. (2004)：F ← α S F + (1 − α) Y，S = D^{-1/2} A D^{-1/2}。不用任何特征。"""
    S = gcn_norm(A, self_loops=False)
    Y0 = np.zeros((len(y), K)); Y0[tr, y[tr]] = 1
    F = Y0.copy()
    for _ in range(iters):
        F = alpha * S @ F + (1 - alpha) * Y0
    return F.argmax(1)


class GCN:
    """L 层 GCN：H^{(l+1)} = ReLU(Â H^{(l)} W^{(l)})，最后一层不加 ReLU、接 softmax；全批量 Adam，手写反向传播。"""

    def __init__(self, dims, rng):
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2.0 / (a + b)) for a, b in zip(dims[:-1], dims[1:])]

    def forward(self, Ah, X):
        H, cache = X, []
        for l, W in enumerate(self.W):
            AH = Ah @ H
            Zl = AH @ W
            cache.append((AH, Zl))
            H = np.maximum(Zl, 0) if l < len(self.W) - 1 else Zl
        Zc = H - H.max(1, keepdims=True)
        P = np.exp(Zc); P /= P.sum(1, keepdims=True)
        return P, cache

    def loss_grad(self, Ah, X, y, tr, wd):
        P, cache = self.forward(Ah, X)
        m = len(tr)
        loss = -np.mean(np.log(P[tr, y[tr]] + 1e-12)) + wd * sum((W ** 2).sum() for W in self.W)
        G = np.zeros_like(P); G[tr] = P[tr]; G[tr, y[tr]] -= 1; G /= m        # ∂loss/∂(最后一层的 logits)
        grads = [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            AH, Zl = cache[l]
            if l < len(self.W) - 1:
                G = G * (Zl > 0)                                              # ReLU 的导数
            grads[l] = AH.T @ G + 2 * wd * self.W[l]                          # ∂/∂W = (Â H)^T G
            G = Ah.T @ (G @ self.W[l].T)                                      # 传回上一层：Â^T G W^T
        return loss, grads, P

    def fit(self, Ah, X, y, tr, epochs=200, lr=0.01, wd=5e-4):
        mW = [np.zeros_like(W) for W in self.W]; vW = [np.zeros_like(W) for W in self.W]
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, epochs + 1):
            loss, g, _ = self.loss_grad(Ah, X, y, tr, wd)
            for l in range(len(self.W)):
                mW[l] = b1 * mW[l] + (1 - b1) * g[l]; vW[l] = b2 * vW[l] + (1 - b2) * g[l] ** 2
                self.W[l] -= lr * (mW[l] / (1 - b1 ** t)) / (np.sqrt(vW[l] / (1 - b2 ** t)) + eps)
        return loss

    def predict(self, Ah, X):
        return self.forward(Ah, X)[0].argmax(1)


def gcn_acc(A, X, y, tr, te, rng, hidden=16, layers=2, epochs=200):
    Ah = gcn_norm(A)
    K = y.max() + 1
    net = GCN([X.shape[1]] + [hidden] * (layers - 1) + [K], rng)
    net.fit(Ah, X, y, tr, epochs=epochs)
    return np.mean(net.predict(Ah, X)[te] == y[te])


# ---------------------------------------------------------------
print("[1] 手算：3 节点路径图的拉普拉斯与二次型；4 节点图上的一层 GCN")
A3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
L3 = np.diag(A3.sum(1)) - A3
x3 = np.array([1.0, 3.0, 2.0])
print(f"    L = D − A =\n{L3}")
print(f"    x = {x3}：xᵀLx = {x3 @ L3 @ x3:.0f}；按边求和 (1−3)² + (3−2)² = {(1 - 3) ** 2 + (3 - 2) ** 2}")
print(f"    L 的特征值 {np.linalg.eigvalsh(L3)}（最小为 0，对应常数向量）")
A4 = np.zeros((4, 4))
for i, j in [(0, 1), (0, 2), (1, 2), (2, 3)]:
    A4[i, j] = A4[j, i] = 1
x4 = np.array([1.0, 0.0, 2.0, -1.0])
Ah4 = gcn_norm(A4)
print(f"    4 节点图：边 0–1, 0–2, 1–2, 2–3；加自环后的度 d̃ = {(A4 + np.eye(4)).sum(1)}")
print(f"    Â = D̃^(-1/2)(A+I)D̃^(-1/2) =\n{Ah4}")
print(f"    x = {x4}，Âx = {Ah4 @ x4}")
print(f"    节点 3：Âx₃ = x₃/2 + x₂/√8 = {-1 / 2 + 2 / np.sqrt(8):.4f}")
W4 = np.array([[0.5, -1.0]])                     # 1 维输入 → 2 维输出
print(f"    取 W = [0.5, −1]：H' = ReLU(Â x W) =\n{np.maximum(np.outer(Ah4 @ x4, W4[0]), 0)}")
print(f"    Â 的特征值 {np.linalg.eigvalsh(Ah4)}（最大为 1，都在 (−1, 1] 内）")

# ---------------------------------------------------------------
print("\n[2] 谱视角：资产相关性网络的谱聚类；随机几何图上的图傅里叶变换与低通滤波")
T, n_a, K_s = 500, 30, 3
sector = np.repeat(np.arange(K_s), n_a // K_s)
mkt = rng.standard_normal(T); fac = rng.standard_normal((T, K_s))
R = 0.6 * mkt[:, None] + 0.5 * fac[:, sector] + rng.standard_normal((T, n_a))
C = np.corrcoef(R.T)
Ac = ((C > 0.3) & ~np.eye(n_a, dtype=bool)).astype(float)
print(f"    30 只资产、3 个行业（市场因子 + 行业因子），相关系数阈值 0.3：边数 {int(Ac.sum() / 2)}，"
      f"同行业边的比例 {edge_homophily(Ac, sector):.3f}")
Lsym = np.eye(n_a) - gcn_norm(Ac, self_loops=False)
lam, U = np.linalg.eigh(Lsym)
print(f"    归一化拉普拉斯最小的 5 个特征值 {lam[:5]}（前 3 个远小于第 4 个：谱间隙 ⇔ 3 个松散连接的社区）")
emb = U[:, :K_s] / np.linalg.norm(U[:, :K_s], axis=1, keepdims=True)
lab = KMeans(K_s, n_init=10, random_state=0).fit_predict(emb)
print(f"    谱聚类（前 3 个特征向量 + k-means）与真实行业的 ARI = {adjusted_rand_score(sector, lab):.3f}")

ng = 150
P2 = rng.uniform(size=(ng, 2))
D2 = np.linalg.norm(P2[:, None] - P2[None], axis=2)
Ag = ((D2 < 0.16) & (D2 > 0)).astype(float)
Lg = np.diag(Ag.sum(1)) - Ag
lg, Ug = np.linalg.eigh(Lg)
f_true = np.sin(2 * np.pi * P2[:, 0]) + np.cos(np.pi * P2[:, 1])
f_obs = f_true + 0.6 * rng.standard_normal(ng)
fh = Ug.T @ f_obs
print(f"    随机几何图：150 个点，半径 0.16，平均度 {Ag.sum(1).mean():.1f}，连通分量数 {np.sum(lg < 1e-9)}")
print(f"    光滑信号 f 的 Dirichlet 能量 fᵀLf = {f_true @ Lg @ f_true:.1f}；加噪声后 {f_obs @ Lg @ f_obs:.1f}")
print(f"    帕塞瓦尔：‖x‖² = {f_obs @ f_obs:.3f}，‖x̂‖² = {fh @ fh:.3f}；能量的 {np.sum(fh[:15] ** 2) / np.sum(fh ** 2):.1%} 在最低的 15 个频率")
print(f"    含噪信号的 MSE = {np.mean((f_obs - f_true) ** 2):.4f}")
for Kc in [5, 15, 40, 150]:
    fl = Ug[:, :Kc] @ fh[:Kc]
    print(f"      理想低通（保留 K={Kc:>3} 个最低频率）：MSE = {np.mean((fl - f_true) ** 2):.4f}")
for tau in [0.1, 0.3, 1.0]:
    fl = Ug @ (np.exp(-tau * lg) * fh)
    print(f"      热核 g(λ)=e^(−{tau}λ)：MSE = {np.mean((fl - f_true) ** 2):.4f}")
Ahg = gcn_norm(Ag)
fk = f_obs.copy()
for k in range(1, 21):
    fk = Ahg @ fk
    if k in (1, 2, 4, 8, 20):
        print(f"      Â^k x，k={k:>2}：MSE = {np.mean((fk - f_true) ** 2):.4f}")

# ---------------------------------------------------------------
print("\n[3] SBM 半监督节点分类（n=300，3 类，平均度 8，同配性 h=0.8，16 维特征，每类 5 个标签）")
n, K, d = 300, 3, 16
A, y = sbm(n, K, 0.8, 8, rng)
X = features(y, d, 1.5, rng, K)
tr, te = split(y, 5, rng)
Ah = gcn_norm(A)
print(f"    实际边数 {int(A.sum() / 2)}，平均度 {A.sum(1).mean():.2f}，边同配性 {edge_homophily(A, y):.3f}，孤立点 {int(np.sum(A.sum(1) == 0))}")
# 梯度检查
net = GCN([d, 16, K], np.random.default_rng(0))
_, g, _ = net.loss_grad(Ah, X, y, tr, 5e-4)
i0, j0, eps = 3, 5, 1e-6
net.W[0][i0, j0] += eps; lp = net.loss_grad(Ah, X, y, tr, 5e-4)[0]
net.W[0][i0, j0] -= 2 * eps; lm = net.loss_grad(Ah, X, y, tr, 5e-4)[0]
net.W[0][i0, j0] += eps
print(f"    梯度检查 ∂L/∂W1[3,5]：反向传播 {g[0][i0, j0]:.6e}，中心差分 {(lp - lm) / (2 * eps):.6e}")
res = {}
res["只用特征（逻辑回归）"] = logreg_acc(X, y, tr, te)
res["标签传播（只用图）"] = np.mean(label_prop(A, y, tr, K)[te] == y[te])
res["特征 + 邻居均值 [X, ÂX]"] = logreg_acc(np.hstack([X, Ah @ X]), y, tr, te)
res["SGC：Â²X 上的逻辑回归"] = logreg_acc(Ah @ Ah @ X, y, tr, te)
res["两层 GCN（手写反向传播）"] = gcn_acc(A, X, y, tr, te, np.random.default_rng(1))
for k_, v in res.items():
    print(f"    {k_:<22} 测试准确率 {v:.3f}")

# ---------------------------------------------------------------
print("\n[4] 准确率 vs 每类标签数（10 次重复的平均；每次重新生成图、特征与标签）")
print("    每类标签   只用特征   标签传播   [X, ÂX]    GCN")
for pc in [2, 5, 10, 20, 50]:
    acc = np.zeros(4)
    for r in range(10):
        A, y = sbm(n, K, 0.8, 8, rng); X = features(y, d, 1.5, rng, K); tr, te = split(y, pc, rng)
        acc += [logreg_acc(X, y, tr, te), np.mean(label_prop(A, y, tr, K)[te] == y[te]),
                logreg_acc(np.hstack([X, gcn_norm(A) @ X]), y, tr, te), gcn_acc(A, X, y, tr, te, rng, epochs=150)]
    acc /= 10
    print(f"    {pc:>6}     {acc[0]:.3f}     {acc[1]:.3f}     {acc[2]:.3f}     {acc[3]:.3f}")

# ---------------------------------------------------------------
print("\n[5] 准确率 vs 同配性 h（3 类，随机连边时 h = 1/3；每类 20 个标签，10 次重复）")
print("      h     只用特征   ÂX（只用聚合）   [X, ÂX]    GCN")
for h in [0.0, 0.15, 0.33, 0.5, 0.7, 0.9]:
    acc = np.zeros(4)
    for r in range(10):
        A, y = sbm(n, K, h, 8, rng); X = features(y, d, 1.5, rng, K); tr, te = split(y, 20, rng); Ah = gcn_norm(A)
        acc += [logreg_acc(X, y, tr, te), logreg_acc(Ah @ X, y, tr, te),
                logreg_acc(np.hstack([X, Ah @ X]), y, tr, te), gcn_acc(A, X, y, tr, te, rng, epochs=150)]
    acc /= 10
    print(f"    {h:.2f}     {acc[0]:.3f}       {acc[1]:.3f}        {acc[2]:.3f}     {acc[3]:.3f}")

# ---------------------------------------------------------------
print("\n[6] 过平滑：Â^k X 随 k 的变化（h=0.8 的 SBM）")
A, y = sbm(n, K, 0.8, 8, rng); X = features(y, d, 1.5, rng, K); tr, te = split(y, 20, rng)
Ah = gcn_norm(A)
ev = np.linalg.eigvalsh(Ah)
dt = A.sum(1) + 1
u1 = np.sqrt(dt) / np.linalg.norm(np.sqrt(dt))
print(f"    Â 的特征值：最大 {ev[-1]:.4f}，第二大 {ev[-2]:.4f}，第三大 {ev[-3]:.4f}，最小 {ev[0]:.4f}；"
      f"图连通：{np.sum(np.abs(ev - 1) < 1e-8) == 1}")
Lt = np.eye(n) - Ah


def dirichlet(H):
    """归一化 Dirichlet 能量 tr(Hᵀ(I−Â)H) / ‖H‖²_F。"""
    return np.trace(H.T @ Lt @ H) / np.sum(H ** 2)


H = X.copy()
lam_far = max(abs(ev[0]), ev[-2])
print("      k    Dirichlet 能量   到极限 u₁u₁ᵀX 的相对距离   (max |λ|, λ≠1)^k   SGC 准确率")
lim = np.outer(u1, u1 @ X)
for k in range(0, 65):
    if k in (0, 1, 2, 4, 8, 16, 32, 64):
        dist = np.linalg.norm(H - lim) / np.linalg.norm(X - lim)
        print(f"    {k:>3}      {dirichlet(H):.5f}            {dist:.4f}                {lam_far ** k:.4f}        "
              f"{logreg_acc(H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12), y, tr, te):.3f}")
    H = Ah @ H
print(f"    极限中每一行 ∝ √d̃_i：极限行范数与 √d̃ 的相关系数 {np.corrcoef(np.linalg.norm(lim, axis=1), np.sqrt(dt))[0, 1]:.4f}")
print("    训练的 GCN 随层数（隐藏 16 维，200 轮，3 次重复平均）：")
for L_ in [1, 2, 3, 4, 6, 8, 16]:
    accs = [gcn_acc(A, X, y, tr, te, np.random.default_rng(s), layers=L_, epochs=200) for s in range(3)]
    print(f"      {L_:>2} 层：测试准确率 {np.mean(accs):.3f}")

# ---------------------------------------------------------------
print("\n[7] GraphSAGE 均值聚合的邻居采样：度 d=50 的节点，不放回采样 S 个邻居")
d_nb = 50
h_nb = rng.standard_normal(d_nb) * 1.5 + 0.3
s2 = np.var(h_nb)
print(f"    邻居特征的总体方差 s² = {s2:.4f}，完整均值 {h_nb.mean():.4f}")
print("      S    模拟方差     理论 s²/S·(d−S)/(d−1)    有放回 s²/S")
for S in [1, 5, 10, 25, 50]:
    est = np.array([h_nb[rng.choice(d_nb, S, replace=False)].mean() for _ in range(20000)])
    print(f"    {S:>3}    {est.var():.5f}       {s2 / S * (d_nb - S) / (d_nb - 1):.5f}               {s2 / S:.5f}")
fan = [25, 10]
print(f"    两层、每层采样 {fan}：每个目标节点最多触及 {fan[0]}×{fan[1]} = {fan[0] * fan[1]} 个两跳邻居（不随度增长）")

# ---------------------------------------------------------------
print("\n[8] GAT 注意力系数（手算例）：Wh_i = (1,0)，邻居（含自身）Wh = (1,0), (0,1), (1,1)；a = [a_src; a_dst] = [(0.5,0); (1,−1)]")
Wh = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
a_src, a_dst = np.array([0.5, 0.0]), np.array([1.0, -1.0])
e_raw = a_src @ Wh[0] + Wh @ a_dst
e = np.where(e_raw > 0, e_raw, 0.2 * e_raw)
alpha = np.exp(e) / np.exp(e).sum()
print(f"    aᵀ[Wh_i ‖ Wh_j] = {e_raw}；LeakyReLU(0.2) 后 e = {e}")
print(f"    α = softmax(e) = {alpha}；h_i' = Σ α_j Wh_j = {alpha @ Wh}")
print(f"    对比 GCN 的固定权重（若 i 的度为 2、邻居度均为 2，加自环后都为 1/3）：均值 = {Wh.mean(0)}")

# ---------------------------------------------------------------
print("\n[9] 钱包欺诈检测：600 个钱包、5% 欺诈，欺诈团伙内部频繁转账；特征只有弱信号")


def fraud_graph(n, frac, camo, rng):
    y = (rng.uniform(size=n) < frac).astype(int)
    f, g = np.where(y == 1)[0], np.where(y == 0)[0]
    A = np.zeros((n, n))
    for i in range(n):                         # 所有钱包（含欺诈钱包）：各随机选 2 个对手连边
        for j in rng.choice(n, 2, replace=False):
            if i != j:
                A[i, j] = A[j, i] = 1
    for i in f:                                # 欺诈钱包：6 条边，其中 camo 比例连向正常钱包（伪装）
        for _ in range(6):
            j = rng.choice(g) if rng.uniform() < camo else rng.choice(f)
            if i != j:
                A[i, j] = A[j, i] = 1
    X = rng.standard_normal((n, 8)); X[y == 1, :3] += 0.6
    return A, X, y


print("    伪装比例   只用特征 AUC   [X, ÂX] AUC   [X, ÂX, Â²X] AUC")
for camo in [0.0, 0.3, 0.6, 0.9]:
    aucs = np.zeros(3)
    for r in range(10):
        A, X, y = fraud_graph(600, 0.05, camo, rng); Ah = gcn_norm(A)
        idx = rng.permutation(600); tr, te = idx[:300], idx[300:]
        for c_, Z in enumerate([X, np.hstack([X, Ah @ X]), np.hstack([X, Ah @ X, Ah @ Ah @ X])]):
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Z[tr], y[tr])
            aucs[c_] += roc_auc_score(y[te], clf.predict_proba(Z[te])[:, 1])
    aucs /= 10
    print(f"      {camo:.1f}         {aucs[0]:.3f}          {aucs[1]:.3f}          {aucs[2]:.3f}")

# ---------------------------------------------------------------
print("\n[10] 聚合函数的表达力（WL / GIN）：邻居特征多重集 {1,1} 与 {1}")
for name, f in [("均值", np.mean), ("最大", np.max), ("求和", np.sum)]:
    print(f"    {name}聚合：{f([1.0, 1.0])} vs {f([1.0])} → {'能' if f([1.0, 1.0]) != f([1.0]) else '不能'}区分")
