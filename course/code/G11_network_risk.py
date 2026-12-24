"""G11 网络分析与系统性风险：图的统计量与随机图零模型（ER、配置模型、优先连接）、
中心性（度、特征向量、PageRank、介数）、社区发现（模块度与谱方法）、
违约传染（Eisenberg–Noe 清算向量、阈值级联）、系统性风险度量（CoVaR、MES）、
相关网络的最小生成树、链上交易网络（共同输入地址聚类、洗售环检测），
以及组合：Eisenberg–Noe + 单因子违约。

只用 numpy / scipy / scikit-learn；所有数据都是模拟的。
"""
import numpy as np
from scipy import sparse, stats
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path, minimum_spanning_tree, connected_components
from sklearn.metrics import adjusted_rand_score


# ---------------------------------------------------------------- 通用工具
def to_csr(edges, n):
    """无向边表 (E×2) → 对称 0/1 稀疏邻接矩阵（去重、去自环）"""
    e = np.asarray(edges)
    e = e[e[:, 0] != e[:, 1]]
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T
    A.data[:] = 1.0
    return A


def er_graph(n, z, rng):
    """G(n, p)，p = z/(n-1)"""
    p = z / (n - 1)
    iu, ju = np.triu_indices(n, 1)
    m = rng.binomial(len(iu), p)
    k = rng.choice(len(iu), m, replace=False)
    return to_csr(np.c_[iu[k], ju[k]], n)


def ba_graph(n, m, rng, pt=0.0):
    """优先连接（Barabási–Albert）；pt>0 时为 Holme–Kim 三元闭包版本"""
    nbr = [set() for _ in range(n)]
    rep = []                                   # 每条边的两个端点各记一次：按度抽样
    for i in range(m + 1):
        for j in range(i):
            nbr[i].add(j); nbr[j].add(i); rep += [i, j]
    for v in range(m + 1, n):
        tg = set()
        w = rep[rng.integers(len(rep))]
        tg.add(w)
        while len(tg) < m:
            cand = [u for u in nbr[w] if u not in tg] if rng.random() < pt else []
            u = cand[rng.integers(len(cand))] if cand else rep[rng.integers(len(rep))]
            tg.add(u)
            w = u
        for u in tg:
            nbr[v].add(u); nbr[u].add(v); rep += [v, u]
    edges = [(i, j) for i in range(n) for j in nbr[i] if i < j]
    return to_csr(edges, n)


def config_graph(deg, rng):
    """配置模型：随机配对「半边」，删去自环与重边（erased configuration model）"""
    stubs = np.repeat(np.arange(len(deg)), deg)
    rng.shuffle(stubs)
    if len(stubs) % 2:
        stubs = stubs[:-1]
    return to_csr(stubs.reshape(-1, 2), len(deg))


def clustering(A):
    """平均局部聚类系数（度 ≥ 2 的节点）与全局传递性"""
    k = np.asarray(A.sum(1)).ravel()
    tri = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
    ok = k >= 2
    local = tri[ok] / (k[ok] * (k[ok] - 1) / 2)
    return local.mean(), tri.sum() / (k * (k - 1) / 2).sum()


def avg_path(A, rng, ns=200):
    """从 ns 个随机源点做 BFS，平均最短路径长度（只算可达的点对）"""
    src = rng.choice(A.shape[0], ns, replace=False)
    D = shortest_path(A, unweighted=True, indices=src)
    d = D[np.isfinite(D) & (D > 0)]
    return d.mean()


def pagerank(P_rows, d=0.85, iters=None, tol=1e-15, x0=None):
    """P_rows[i] = i 指向的节点列表；悬挂节点的质量均匀分给所有节点"""
    n = len(P_rows)
    x = np.full(n, 1 / n) if x0 is None else x0.copy()
    hist = [x.copy()]
    for it in range(iters or 1000):
        y = np.full(n, (1 - d) / n)
        dang = 0.0
        for i, out in enumerate(P_rows):
            if out:
                y[out] += d * x[i] / len(out)
            else:
                dang += d * x[i]
        y += dang / n
        hist.append(y.copy())
        if iters is None and np.abs(y - x).sum() < tol:
            x = y
            break
        x = y
    return x, hist


def brandes(adj):
    """无权无向图的介数中心性（Brandes 2001），返回未归一化的值（每个无序点对计一次）"""
    n = len(adj)
    cb = np.zeros(n)
    for s in range(n):
        S, P = [], [[] for _ in range(n)]
        sig = np.zeros(n); sig[s] = 1
        dist = -np.ones(n); dist[s] = 0
        Q = [s]; h = 0
        while h < len(Q):
            v = Q[h]; h += 1; S.append(v)
            for w in adj[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1; Q.append(w)
                if dist[w] == dist[v] + 1:
                    sig[w] += sig[v]; P[w].append(v)
        dl = np.zeros(n)
        while S:
            w = S.pop()
            for v in P[w]:
                dl[v] += sig[v] / sig[w] * (1 + dl[w])
            if w != s:
                cb[w] += dl[w]
    return cb / 2


def modularity(A, c):
    A = np.asarray(A.todense()) if sparse.issparse(A) else A
    k = A.sum(1); m2 = k.sum()
    same = c[:, None] == c[None, :]
    return ((A - np.outer(k, k) / m2) * same).sum() / m2


def spectral_bisect(A):
    """Newman (2006)：模块度矩阵 B = A − kkᵀ/2m 的主特征向量的符号"""
    A = np.asarray(A.todense()) if sparse.issparse(A) else A
    k = A.sum(1); B = A - np.outer(k, k) / k.sum()
    w, V = np.linalg.eigh(B)
    s = np.where(V[:, -1] >= 0, 1, 0)
    return s, w[-1]


def sbm(n, cin, cout, rng):
    g = np.repeat([0, 1], n // 2)
    P = np.where(g[:, None] == g[None, :], cin / n, cout / n)
    U = rng.random((n, n))
    A = np.triu((U < P).astype(float), 1)
    return A + A.T, g


def clearing(Lmat, e, ext=None, alpha=1.0, beta=1.0):
    """Eisenberg–Noe（α=β=1）/ Rogers–Veraart（违约成本）的最大清算向量：
    「虚拟违约」算法：给定违约集 D 解线性方程，D 只增不减，至多 n 轮。
    Lmat[i, j] = i 欠 j 的金额；ext[i] = i 欠体系外债权人的金额。"""
    n = len(e)
    ext = np.zeros(n) if ext is None else ext
    pbar = Lmat.sum(1) + ext
    Pi = np.divide(Lmat, pbar[:, None], out=np.zeros_like(Lmat), where=pbar[:, None] > 0)
    p = pbar.copy(); D = np.zeros(n, bool); rounds = []
    for _ in range(n + 1):
        Dn = e + Pi.T @ p < pbar - 1e-12
        if (Dn == D).all() and rounds:
            break
        D = Dn | D
        rounds.append(np.flatnonzero(D).tolist())
        ND = ~D
        if D.any():
            M = np.eye(D.sum()) - beta * Pi[np.ix_(D, D)].T
            rhs = alpha * e[D] + beta * Pi[np.ix_(ND, D)].T @ pbar[ND]
            p = pbar.copy(); p[D] = np.linalg.solve(M, rhs)
    inflow = Pi.T @ p
    equity = np.where(D, 0.0, e + inflow - p)
    return p, D, equity, rounds, pbar


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        r = x
        while self.p[r] != r:
            r = self.p[r]
        while self.p[x] != r:
            self.p[x], x = r, self.p[x]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def pair_prec_rec(pred, true):
    """成对精确率 / 召回率：同簇的地址对中有多少真属于同一实体，反之亦然"""
    from collections import Counter
    c2 = lambda c: sum(v * (v - 1) // 2 for v in c.values())
    both = c2(Counter(zip(pred, true)))
    pp, tp = c2(Counter(pred)), c2(Counter(true))
    return both / max(pp, 1), both / max(tp, 1)


def qreg(x, y, q):
    """分位数回归 y ~ a + b x，线性规划（HiGHS）"""
    n = len(y)
    X = np.c_[np.ones(n), x]
    c = np.r_[0, 0, q * np.ones(n), (1 - q) * np.ones(n)]
    Aeq = sparse.hstack([sparse.csr_matrix(X), sparse.eye(n), -sparse.eye(n)])
    res = linprog(c, A_eq=Aeq, b_eq=y, bounds=[(None, None)] * 2 + [(0, None)] * (2 * n), method="highs")
    return res.x[:2]


def qreg_mm(x, y, q, iters=300, eps=1e-6):
    """Hunter–Lange MM 算法（页面 JS 用的同一算法），用来和精确 LP 对照"""
    a, b = np.quantile(y, q), 0.0
    for _ in range(iters):
        r = y - a - b * x
        w = 1 / (eps + np.abs(r))
        X = np.c_[np.ones_like(x), x]
        rhs = y + (2 * q - 1) / w
        coef = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * rhs))
        a, b = coef
    return np.array([a, b])


print("[1] 随机图零模型：n = 2000，平均度约 6")
rng = np.random.default_rng(11)
n = 2000
G = {"ER G(n,p)": er_graph(n, 6, rng), "优先连接 BA(m=3)": ba_graph(n, 3, rng)}
G["配置模型（BA 度序列）"] = config_graph(np.asarray(G["优先连接 BA(m=3)"].sum(1)).ravel().astype(int), rng)
G["Holme–Kim（三元闭包 0.8）"] = ba_graph(n, 3, rng, pt=0.8)
print("    图                         平均度   最大度   聚类系数   平均路径   E[k²]/E[k]")
for name, A in G.items():
    k = np.asarray(A.sum(1)).ravel()
    C, _ = clustering(A)
    print(f"    {name:<24}{k.mean():7.2f}{k.max():8.0f}{C:11.4f}{avg_path(A, rng):10.2f}{(k ** 2).mean() / k.mean():11.2f}")
print(f"    ER 理论：聚类系数 = p = {6 / 1999:.4f}；平均路径 ≈ ln n / ln z = {np.log(n) / np.log(6):.2f}")
kb = np.asarray(G["优先连接 BA(m=3)"].sum(1)).ravel()
kmin = 6
tail = kb[kb >= kmin]
alpha_hat = 1 + len(tail) / np.log(tail / (kmin - 0.5)).sum()
print(f"    BA 度分布尾部指数（离散近似 MLE，k ≥ {kmin}，{len(tail)} 个节点）：γ̂ = {alpha_hat:.2f}（理论 3）")
Ahk = G["Holme–Kim（三元闭包 0.8）"]
khk = np.asarray(Ahk.sum(1)).ravel().astype(int)
Cobs = clustering(Ahk)[0]
Cer = [clustering(er_graph(n, khk.mean(), rng))[0] for _ in range(20)]
Ccf = [clustering(config_graph(khk, rng))[0] for _ in range(20)]
print(f"    零模型检验：Holme–Kim 图的聚类系数 {Cobs:.4f}")
print(f"      ER 零模型（20 次）：均值 {np.mean(Cer):.4f}，标准差 {np.std(Cer, ddof=1):.4f}，z = {(Cobs - np.mean(Cer)) / np.std(Cer, ddof=1):.0f}")
print(f"      配置模型（保持度序列，20 次）：均值 {np.mean(Ccf):.4f}，标准差 {np.std(Ccf, ddof=1):.4f}，z = {(Cobs - np.mean(Ccf)) / np.std(Ccf, ddof=1):.0f}")
Cba = clustering(G["优先连接 BA(m=3)"])[0]
Cbacf = [clustering(config_graph(kb.astype(int), rng))[0] for _ in range(20)]
print(f"      对照：纯 BA 图的聚类系数 {Cba:.4f}，相对 ER z = {(Cba - np.mean(Cer)) / np.std(Cer, ddof=1):.0f}，"
      f"相对配置模型 z = {(Cba - np.mean(Cbacf)) / np.std(Cbacf, ddof=1):.1f}")

print("\n[2] 中心性")
print("    算例：A→B, A→C, B→C, C→A, D→C，阻尼 d = 0.85")
rows = [[1, 2], [2], [0], [2]]
pr, hist = pagerank(rows, 0.85)
N4 = 4
Gm = np.full((4, 4), 0.15 / 4)
for i, out in enumerate(rows):
    for j in out:
        Gm[i, j] += 0.85 / len(out)
w, V = np.linalg.eig(Gm.T)
v1 = np.real(V[:, np.argmax(np.real(w))]); v1 /= v1.sum()
print("    PageRank（A, B, C, D）：" + "，".join(f"{v:.5f}" for v in pr) + f"；Google 矩阵主特征向量最大差 {np.abs(pr - v1).max():.1e}")
errs = [np.abs(h - pr).sum() for h in hist[:11]]
print("    幂迭代 L1 误差 k = 0, 1, 2, 5, 10：" + "，".join(f"{errs[k]:.2e}" for k in [0, 1, 2, 5, 10])
      + f"；界 d^k·误差₀ 在 k=10 时为 {0.85 ** 10 * errs[0]:.2e}")
# 核心–外围 + 桥
def cp_graph(direct=False):
    adj = [[] for _ in range(43)]
    def add(a, b):
        adj[a].append(b); adj[b].append(a)
    for c in range(2):
        o = c * 21
        for i in range(3):
            for j in range(i):
                add(o + i, o + j)
            for t in range(6):
                add(o + i, o + 3 + i * 6 + t)
    add(42, 0); add(42, 21)
    if direct:
        add(1, 22)
    return adj
adj = cp_graph()
n43 = 43
Acp = np.zeros((n43, n43))
for i, nb in enumerate(adj):
    Acp[i, nb] = 1
deg = Acp.sum(1)
we, Ve = np.linalg.eigh(Acp)
eig = np.abs(Ve[:, -1]); eig /= eig.max()
prc, _ = pagerank(adj, 0.85)
btw = brandes(adj) / ((n43 - 1) * (n43 - 2) / 2)
print("    核心–外围 + 桥（43 个节点：两个社区，各 3 个核心 + 18 个外围，桥节点 42 只连两个核心）")
print("    节点        度    特征向量   PageRank   介数（归一化）")
for i, nm in [(0, "核心 0（连桥）"), (1, "核心 1"), (3, "外围 3"), (42, "桥 42")]:
    print(f"    {nm:<10}{deg[i]:5.0f}{eig[i]:11.3f}{prc[i]:11.4f}{btw[i]:12.3f}")
btw2 = brandes(cp_graph(True)) / ((n43 - 1) * (n43 - 2) / 2)
print(f"    加一条核心 1—核心 22 的直连边后，桥 42 的介数从 {btw[42]:.3f} 降到 {btw2[42]:.3f}")
rk = lambda v: int((v > v[42] + 1e-12).sum()) + 1
print(f"    桥 42 在 43 个节点中的排名：度 第 {rk(deg)}，特征向量 第 {rk(eig)}，PageRank 第 {rk(prc)}，介数 第 {rk(btw)}")
# 介数的暴力验证：两个三角形 + 桥
tri_adj = [[1, 2], [0, 2], [0, 1, 3], [2, 4, 5], [3, 5], [3, 4]]
print(f"    两个三角形 + 桥：Brandes 介数 = {brandes(tri_adj).tolist()}（节点 2、3 各为 6）")

print("\n[3] 社区发现：模块度与谱二分")
A6 = np.zeros((6, 6))
for i, nb in enumerate(tri_adj):
    A6[i, nb] = 1
c6 = np.array([0, 0, 0, 1, 1, 1])
s6, lam6 = spectral_bisect(A6)
print(f"    算例（两个三角形 + 桥，m = 7）：Q = {modularity(A6, c6):.6f}（= 5/14 = {5 / 14:.6f}）；"
      f"谱二分 = {s6.tolist()}，B 的最大特征值 {lam6:.4f}")
print("    SBM：n = 200，两组各 100，平均度 c = 5；c_in − c_out 从 0 到 8（每格 20 次）")
print("    c_in−c_out   c_in   c_out   谱二分 ARI   谱二分 Q    真实划分 Q   理论 c_in/(c_in+c_out)−1/2")
rng = np.random.default_rng(31)
for dlt in [0, 2, 3, 4, 5, 6, 8]:
    cin, cout = 5 + dlt / 2, 5 - dlt / 2
    ar, qs, qt = [], [], []
    for _ in range(20):
        A, g = sbm(200, cin, cout, rng)
        keep = A.sum(1) > 0
        s, _ = spectral_bisect(A[np.ix_(keep, keep)])
        ar.append(adjusted_rand_score(g[keep], s)); qs.append(modularity(A[np.ix_(keep, keep)], s)); qt.append(modularity(A, g))
    print(f"    {dlt:8.0f}{cin:8.1f}{cout:7.1f}{np.mean(ar):12.3f}{np.mean(qs):12.3f}{np.mean(qt):12.3f}{cin / (cin + cout) - 0.5:14.3f}")
print(f"    可检测阈值（n → ∞）：c_in − c_out > 2√c = {2 * np.sqrt(5):.2f}")

print("\n[4] Eisenberg–Noe 清算向量：3 家机构")
Lm = np.array([[0, 10, 10], [4, 0, 12], [6, 0, 0]], float)
e3 = np.array([5.0, 7.0, 2.0])
p, D, eq, rounds, pbar = clearing(Lm, e3)
print(f"    应付总额 p̄ = {pbar.tolist()}，外部资产 e = {e3.tolist()}")
print(f"    虚拟违约算法各轮的违约集：{[[chr(65 + i) for i in r] for r in rounds]}")
print(f"    清算支付 p = ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})（= 102/7, 100/7, 6）；权益 = {np.round(eq, 4).tolist()}")
print(f"    权益之和 {eq.sum():.4f} = 外部资产之和 {e3.sum():.1f}（无违约成本时网络只重新分配损失）")
Pi = Lm / pbar[:, None]
print(f"    不动点残差 max|p − min(p̄, e + Πᵀp)| = {np.abs(p - np.minimum(pbar, e3 + Pi.T @ p)).max():.1e}")
for g_ in [0.1, 0.3]:
    p2, D2, eq2, r2, _ = clearing(Lm, e3, alpha=1 - g_, beta=1 - g_)
    print(f"    违约成本 γ = {g_}（α = β = {1 - g_}）：p = ({p2[0]:.3f}, {p2[1]:.3f}, {p2[2]:.3f})，违约 {[chr(65 + i) for i in np.flatnonzero(D2)]}，"
          f"权益之和 {eq2.sum():.3f}，无谓损失 {e3.sum() - eq2.sum():.3f}")
for eA in [8.0, 10.0]:
    e_ = e3.copy(); e_[0] = eA
    p3, D3, eq3, r3, _ = clearing(Lm, e_)
    print(f"    e_A = {eA}：违约 {[chr(65 + i) for i in np.flatnonzero(D3)]}，p = {np.round(p3, 3).tolist()}")

print("\n[5] 阈值级联（Watts 2002）：ER 图 n = 3000，阈值 θ = 0.18，单个随机种子")
def cascade_size(A, k, seed, th):
    s = np.zeros(A.shape[0], bool); s[seed] = True
    while True:
        cnt = A @ s.astype(float)
        sn = s | ((k > 0) & (cnt >= th * k - 1e-9))
        if sn.sum() == s.sum():
            return s.sum()
        s = sn
def window(z, th):
    K = int(np.floor(1 / th + 1e-12))
    ks = np.arange(1, K + 1)
    return (ks * (ks - 1) * stats.poisson.pmf(ks, z)).sum() / z
rng = np.random.default_rng(51)
nC = 3000
print("    z      级联条件 Σk(k−1)p_kρ_k/z   全局级联频率   全局级联的平均规模")
for z in [1, 2, 3, 4, 5, 6, 7, 8, 10]:
    big, sz = 0, []
    for g_ in range(10):
        A = er_graph(nC, z, rng); k = np.asarray(A.sum(1)).ravel()
        for t in range(20):
            s_ = cascade_size(A, k, rng.integers(nC), 0.18)
            if s_ > 0.05 * nC:
                big += 1; sz.append(s_ / nC)
    print(f"    {z:<6}{window(z, 0.18):14.3f}{big / 200:18.3f}{(np.mean(sz) if sz else float('nan')):18.3f}")
from scipy.optimize import brentq
lo = brentq(lambda z: window(z, 0.18) - 1, 0.5, 2.5); hi = brentq(lambda z: window(z, 0.18) - 1, 3, 12)
print(f"    θ = 0.18（易感：k ≤ 5）的级联窗口（Poisson 度）：{lo:.3f} < z < {hi:.3f}")
print(f"    算例：z = 4 时条件值 = 4e⁻⁴(1+4+8+32/3) = {window(4, 0.18):.4f}；z = 8 时 {window(8, 0.18):.4f}")

print("\n[6] CoVaR 与 MES：资产 i 与全市场 s，T = 2000 天，σ_i = 5%，σ_s = 3%，相关 0.6，q = 5%")
q, rho, si, ss, T = 0.05, 0.6, 0.05, 0.03, 2000
zq = stats.norm.ppf(q)
dcov_g = rho * ss * zq
mes_g = rho * si * stats.norm.pdf(zq) / q
print(f"    高斯闭式：ΔCoVaR = ρσ_s z_q = {100 * dcov_g:.3f}%；MES = ρσ_i φ(z_q)/q = {100 * mes_g:.3f}%")
def biv(rng, T, nu):
    z1 = rng.standard_normal(T); z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(T)
    if nu:
        w = np.sqrt(rng.chisquare(nu, T) / nu)
        z1, z2 = z1 / w * np.sqrt((nu - 2) / nu), z2 / w * np.sqrt((nu - 2) / nu)
    return si * z1, ss * z2
def t_true(nu):
    """二元 t：给定 X_i = VaR_i 时 X_s 的 q 分位数（精确），减去给定 X_i = 中位数时的"""
    c = np.sqrt((nu - 2) / nu)
    zi = stats.t.ppf(q, nu)
    cq = lambda z: ss * c * (rho * z + np.sqrt(1 - rho ** 2) * np.sqrt((nu + z * z) / (nu + 1)) * stats.t.ppf(q, nu + 1))
    return cq(zi) - cq(0.0)
rng = np.random.default_rng(61)
xi0, xs0 = biv(rng, 600, 0)
ab_lp, ab_mm = qreg(xi0, xs0, q), qreg_mm(xi0, xs0, q)
print(f"    分位数回归：LP（HiGHS）系数 ({ab_lp[0]:.5f}, {ab_lp[1]:.4f})，MM 算法 ({ab_mm[0]:.5f}, {ab_mm[1]:.4f})")
for nu, lab in [(0, "高斯"), (3, "t（ν=3）")]:
    dc, ms = [], []
    for r in range(20):
        xi, xs = biv(rng, T, nu)
        a, b = qreg(xi, xs, q)
        dc.append(b * (np.quantile(xi, q) - np.median(xi)))
        ms.append(-xi[xs <= np.quantile(xs, q)].mean())
    tru = dcov_g if not nu else t_true(nu)
    mtru = mes_g if not nu else rho * si * np.sqrt((nu - 2) / nu) * (nu + stats.t.ppf(q, nu) ** 2) / (nu - 1) * stats.t.pdf(stats.t.ppf(q, nu), nu) / q
    print(f"    {lab:<8}线性分位数回归 ΔCoVaR {100 * np.mean(dc):.3f}% ± {100 * np.std(dc, ddof=1):.3f}%（20 次），真值 {100 * tru:.3f}%；"
          f"经验 MES {100 * np.mean(ms):.3f}% ± {100 * np.std(ms, ddof=1):.3f}%，真值 {100 * mtru:.3f}%")

print("\n[7] 相关网络的最小生成树：20 个币，单市场因子 + 3 个板块因子（真实相关不变）")
rng = np.random.default_rng(71)
NA = 20
sec = np.array([0] + [1] * 6 + [2] * 6 + [3] * 7)
beta = np.r_[1.0, rng.uniform(0.6, 1.0, NA - 1)]
gam = np.r_[0.0, rng.uniform(0.3, 0.7, NA - 1)]
idi = np.r_[0.3, rng.uniform(0.5, 0.9, NA - 1)]
Bf = np.zeros((NA, 4)); Bf[:, 0] = beta
for j in range(1, NA):
    Bf[j, sec[j]] = gam[j]
Cov = Bf @ Bf.T + np.diag(idi ** 2)
Rt = Cov / np.sqrt(np.outer(np.diag(Cov), np.diag(Cov)))
def mst_edges(R):
    Dm = np.sqrt(2 * (1 - np.clip(R, -1, 1)))
    np.fill_diagonal(Dm, 0)
    Tm = minimum_spanning_tree(Dm).tocoo()
    return {tuple(sorted(e)) for e in zip(Tm.row, Tm.col)}, Tm.data.sum()
def kruskal(R):
    Dm = np.sqrt(2 * (1 - R)); iu = np.triu_indices(len(R), 1)
    o = np.argsort(Dm[iu]); uf = UF(len(R)); E = set(); tot = 0
    for t in o:
        a, b = iu[0][t], iu[1][t]
        if uf.find(a) != uf.find(b):
            uf.union(a, b); E.add((a, b)); tot += Dm[a, b]
    return E, tot
Etrue, wt = mst_edges(Rt)
Ek, wk = kruskal(Rt)
hubdeg = sum(1 for e in Etrue if 0 in e)
print(f"    真实 MST：比特币（节点 0）的度 {hubdeg}；手写 Kruskal 与 scipy 的边集相同 {Ek == Etrue}，总长度差 {abs(wt - wk):.1e}")
Lc = np.linalg.cholesky(Cov)
print("    窗口 T（天）   与真实 MST 的重合比例   相邻（不重叠）窗口的边存活率   T/N")
for Tw in [60, 120, 250, 500, 1000]:
    ov, sv = [], []
    for r in range(50):
        X = (Lc @ rng.standard_normal((NA, 2 * Tw))).T
        E1, _ = mst_edges(np.corrcoef(X[:Tw].T)); E2, _ = mst_edges(np.corrcoef(X[Tw:].T))
        ov.append(len(E1 & Etrue) / (NA - 1)); sv.append(len(E1 & E2) / (NA - 1))
    print(f"    {Tw:<12}{np.mean(ov):16.3f}{np.mean(sv):24.3f}{Tw / NA:16.1f}")

print("\n[8] 共同输入启发式：300 个实体，2000 笔普通交易，每笔 CoinJoin 有 5 个参与者")
def addr_sim(rng, n_cj, detect=0.0):
    ne = 300
    na = 1 + rng.poisson(4, ne)
    owner = np.repeat(np.arange(ne), na); off = np.r_[0, np.cumsum(na)]
    uf = UF(len(owner))
    for _ in range(2000):
        en = rng.integers(ne); k = min(na[en], 1 + rng.binomial(2, 0.35))
        ins = off[en] + rng.choice(na[en], k, replace=False)
        for a in ins[1:]:
            uf.union(ins[0], a)
    for _ in range(n_cj):
        if rng.random() < detect:
            continue
        ens = rng.choice(ne, 5, replace=False)
        ins = [off[en] + rng.integers(na[en]) for en in ens]
        for a in ins[1:]:
            uf.union(ins[0], a)
    pred = np.array([uf.find(i) for i in range(len(owner))])
    pr_, rc_ = pair_prec_rec(pred, owner)
    sizes = np.bincount(pred)
    ncl = len(np.unique(pred))
    return pr_, rc_, sizes.max() / len(owner), ncl, len(owner)
rng = np.random.default_rng(81)
print("    CoinJoin 笔数   识别并剔除   成对精确率   成对召回率   最大簇占地址比例   簇数")
for ncj, det in [(0, 0), (10, 0), (30, 0), (60, 0), (100, 0), (60, 0.9)]:
    res = np.array([addr_sim(rng, ncj, det)[:4] for _ in range(10)]).mean(0)
    print(f"    {ncj:<14}{det:9.1f}{res[0]:13.3f}{res[1]:13.3f}{res[2]:17.3f}{res[3]:11.0f}")
# 与 scipy 的连通分量对照
rng2 = np.random.default_rng(82)
edges = rng2.integers(0, 500, (300, 2))
uf = UF(500)
for a, b in edges:
    uf.union(a, b)
ncc = connected_components(to_csr(edges, 500), directed=False)[0]
print(f"    并查集与 scipy connected_components 的分量数：{len({uf.find(i) for i in range(500)})} vs {ncc}")

print("\n[9] 洗售环检测：300 个散户（活跃度对数正态）+ 10 个做市商 + 长度 2–6 的环各 2 个，每环转 15 圈")
def wash_sim(rng, scale=1.0, ntr=6000):
    nr, nm = 300, 10
    rings, ids = [], nr + nm
    for L in [2, 3, 4, 5, 6]:
        for _ in range(2):
            rings.append(list(range(ids, ids + L))); ids += L
    n = ids
    W = np.zeros((n, n)); C = np.zeros((n, n))
    act = rng.lognormal(0, 1.2, nr); act /= act.sum()
    mmw = rng.lognormal(0, 0.8, nm); mmw /= mmw.sum()
    for _ in range(ntr):
        u = rng.choice(nr, p=act)
        v = nr + rng.choice(nm, p=mmw) if rng.random() < 0.6 else rng.choice(nr, p=act)
        if u == v:
            continue
        a, b = (u, v) if rng.random() < 0.5 else (v, u)
        W[a, b] += rng.lognormal(0, 1); C[a, b] += 1
    for ring in rings:
        for r in range(15):
            qv = scale * rng.lognormal(np.log(5), 0.3)
            for t in range(len(ring)):
                a, b = ring[t], ring[(t + 1) % len(ring)]
                W[a, b] += qv * rng.uniform(0.97, 1.03); C[a, b] += 1
        for u in ring:                       # 少量与做市商的真实成交作伪装
            for _ in range(3):
                v = nr + rng.choice(nm, p=mmw)
                a, b = (u, v) if rng.random() < 0.5 else (v, u)
                W[a, b] += rng.lognormal(0, 1); C[a, b] += 1
    lab = np.zeros(n, int)
    for ring in rings:
        lab[ring] = len(ring)
    mm = np.zeros(n, bool); mm[nr:nr + nm] = True
    return W, C, lab, mm
def find_cycles(W, C, Lmax, vmin=20, cmin=5, bal=1.3, cap=200000):
    """有界长度的简单有向环枚举（只从环上编号最小的节点出发，避免重复），
    只走成交 ≥ cmin 笔且金额 ≥ vmin 的边，只保留最大/最小边金额 ≤ bal 的环"""
    n = len(W)
    ok = (W >= vmin) & (C >= cmin)
    out = [np.flatnonzero(ok[i]) for i in range(n)]
    cyc = []
    def dfs(start, v, path, mn, mx):
        for w in out[v]:
            if len(cyc) >= cap:
                return
            if w == start and len(path) >= 2:
                lo, hi = min(mn, W[v, w]), max(mx, W[v, w])
                if hi / lo <= bal:
                    cyc.append(list(path))
            elif w > start and w not in path and len(path) < Lmax:
                path.append(w)
                dfs(start, w, path, min(mn, W[v, w]), max(mx, W[v, w]))
                path.pop()
    for s in range(n):
        dfs(s, s, [s], np.inf, 0)
    return cyc
rng = np.random.default_rng(91)
print("    设置（cmin = 5 笔，平衡 ≤ 1.3）          标记账户  其中洗售  召回率（环长 2 / 3 / 4 / 5 / 6）  误报  其中做市商")
setups = [("Lmax=3, vmin=20", 3, 20, False, 1.0), ("Lmax=6, vmin=20", 6, 20, False, 1.0),
          ("Lmax=6, vmin=5", 6, 5, False, 1.0), ("Lmax=6, vmin=5，排除做市商", 6, 5, True, 1.0),
          ("每圈金额 ×0.2，Lmax=6, vmin=20", 6, 20, True, 0.2), ("每圈金额 ×0.2，Lmax=6, vmin=5", 6, 5, True, 0.2)]
acc = {k[0]: [] for k in setups}
for rep in range(5):
    sims = {sc: wash_sim(np.random.default_rng(910 + rep), sc) for sc in [1.0, 0.2]}
    for nm_, Lmax, vmin, ex, sc in setups:
        W, C, lab, mm = sims[sc]
        cy = [c for c in find_cycles(W, C, Lmax, vmin) if not (ex and mm[c].any())]
        flag = np.zeros(len(W), bool)
        for c in cy:
            flag[c] = True
        rec = [flag[lab == L].mean() for L in [2, 3, 4, 5, 6]]
        acc[nm_].append([flag.sum(), (flag & (lab > 0)).sum(), *rec, (flag & (lab == 0)).sum(), (flag & mm).sum()])
for nm_, *_ in setups:
    a = np.mean(acc[nm_], 0)
    print(f"    {nm_:<34}{a[0]:7.1f}{a[1]:9.1f}      " + " / ".join(f"{v:.2f}" for v in a[2:7]) + f"{a[7]:9.1f}{a[8]:9.1f}")
# 随机有向图中的环数：E = (n)_L p^L / L
rng = np.random.default_rng(92)
n30, p30 = 30, 0.1
cnt = {3: [], 4: []}
for r in range(1000):
    Adir = (rng.random((n30, n30)) < p30).astype(float); np.fill_diagonal(Adir, 0)
    cy = find_cycles(Adir * 100, Adir * 100, 4, vmin=1, cmin=1, bal=np.inf)
    for L in [3, 4]:
        cnt[L].append(sum(1 for c in cy if len(c) == L))
for L in [3, 4]:
    th = np.prod(np.arange(n30, n30 - L, -1)) * p30 ** L / L
    print(f"    G(30, 0.1) 有向图中长度 {L} 的环：模拟均值 {np.mean(cnt[L]):.2f}，理论 (n)_L p^L / L = {th:.2f}")

print("\n[10] 组合：Eisenberg–Noe + 单因子违约，20 家平台，每家总资产 100，资本 8，外部资产收益 σ = 5%")
def combo(rng, rho, w, gamma, topo, S=20000, N=20, sig=0.05, K=8.0):
    IB = 100 * w; xb = 100 - IB; d = 100 - K - IB
    Lm = np.zeros((N, N))
    if topo == "complete":
        Lm[:] = IB / (N - 1); np.fill_diagonal(Lm, 0)
    elif topo == "ring":
        for i in range(N):
            Lm[i, (i + 1) % N] = IB
    ext = np.full(N, d)
    M = rng.standard_normal(S); eps = rng.standard_normal((S, N))
    X = xb * (1 + sig * (np.sqrt(rho) * M[:, None] + np.sqrt(1 - rho) * eps))
    X = np.maximum(X, 0)
    fund = (X + IB < d + IB).sum(1)
    tot = fund.copy(); loss = np.zeros(S)
    pbar = Lm.sum(1) + ext
    for s in np.flatnonzero(fund > 0):
        p, D, eq, _, _ = clearing(Lm, X[s], ext, 1 - gamma, 1 - gamma)
        tot[s] = D.sum()
        loss[s] = ((pbar - p) * ext / pbar).sum()
    return fund, tot, loss
rng = np.random.default_rng(101)
print("    情景                                基本面违约均值   总违约均值   P(总违约 ≥ 5)   总违约 99% 分位   外部债权人损失 99.9% 分位")
cases = [("ρ=0.3, 同业 20%, γ=0, 完全网络", 0.3, 0.2, 0.0, "complete"),
         ("ρ=0.3, 同业 20%, γ=0, 环形网络", 0.3, 0.2, 0.0, "ring"),
         ("ρ=0.3, 同业 20%, γ=0.3, 完全网络", 0.3, 0.2, 0.3, "complete"),
         ("ρ=0.3, 同业 20%, γ=0.3, 环形网络", 0.3, 0.2, 0.3, "ring"),
         ("ρ=0,   同业 20%, γ=0.3, 环形网络", 0.0, 0.2, 0.3, "ring"),
         ("ρ=0.3, 同业 35%, γ=0.3, 环形网络", 0.3, 0.35, 0.3, "ring")]
store = {}
for lab_, r_, w_, g_, tp in cases:
    f, t, l = combo(rng, r_, w_, g_, tp)
    store[lab_] = (f, t)
    print(f"    {lab_:<32}{f.mean():10.3f}{t.mean():13.3f}{(t >= 5).mean():14.4f}{np.quantile(t, 0.99):14.0f}{np.quantile(l, 0.999):18.2f}")
pd_ = stats.norm.cdf(-8 / (80 * 0.05))
print(f"    单家基本面 PD = Φ(−K/(σ·x̄)) = Φ(−2) = {pd_:.4f}（同业 20% 时 x̄ = 80）")
def implied_rho(t, N=20):
    """矩方法反推资产相关：违约率方差 → 违约相关 ρ_D → 二元正态反解 ρ（不同于 G10 3.7 对 Φ⁻¹(DR) 的正态极大似然；N=20 时多数情景零违约，那种方法无法直接套用）。Var(DR) = ρ_D·PD(1−PD)·(1−1/N) + PD(1−PD)/N"""
    dr = t / N; pdv = dr.mean()
    v = dr.var(); rhoD = (v - pdv * (1 - pdv) / N) / (pdv * (1 - pdv) * (1 - 1 / N))
    a = stats.norm.ppf(pdv)
    from scipy.stats import multivariate_normal
    f = lambda r: multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([a, a]) - pdv ** 2 - rhoD * pdv * (1 - pdv)
    return brentq(f, 1e-4, 0.99), rhoD
f, t = store["ρ=0.3, 同业 20%, γ=0.3, 环形网络"]
r_f, d_f = implied_rho(f); r_t, d_t = implied_rho(t)
print(f"    用违约次数反推资产相关（真实 ρ = 0.3，γ = 0.3，环形）：只用基本面违约 → {r_f:.3f}；用总违约（含传染）→ {r_t:.3f}")
