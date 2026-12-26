"""F05 因果发现 I：图模型与约束型算法。

d 分离（祖先道德图法）、线性高斯 SCM 的协方差与偏相关、忠实性与路径抵消、马尔可夫等价类枚举与 CPDAG（Meek 规则）、
偏相关的 Fisher z 检验（零分布、功效、样本量）、PC 算法（PC-stable 骨架 + v 结构 + Meek 规则）、
检验错误的传播、SHD / 精确率 / 召回、近乎不忠实时的失败、潜在混杂、非线性条件独立（HSIC）。

只用 numpy / scipy / scikit-learn。教学模型：L 杠杆、V 波动率、Q 清算额、S 价差、W 成交量（均已标准化，线性高斯）。
"""
import itertools
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

rng = np.random.default_rng(5)
np.set_printoptions(precision=3, suppress=True)


# ------------------------------------------------------------------ 基础工具
def scm_cov(p, W, noise=None):
    """线性 SCM：X = W^T X + e，W[i, j] 为 i→j 的系数。返回 Σ = (I-B)^{-1} D (I-B)^{-T}，B = W^T。"""
    D = np.diag(np.ones(p) if noise is None else noise)
    A = np.linalg.inv(np.eye(p) - W.T)
    return A @ D @ A.T


def scm_sample(W, n, rng):
    p = W.shape[0]
    order = topo_order(W)
    X = np.zeros((n, p))
    for j in order:
        X[:, j] = X @ W[:, j] + rng.standard_normal(n)
    return X


def topo_order(W):
    p = W.shape[0]; indeg = (W != 0).sum(0).astype(int); order = []; q = [i for i in range(p) if indeg[i] == 0]
    while q:
        i = q.pop(0); order.append(i)
        for j in range(p):
            if W[i, j] != 0:
                indeg[j] -= 1
                if indeg[j] == 0: q.append(j)
    return order


def pcorr(C, i, j, S):
    """由协方差 / 相关矩阵的子矩阵求偏相关：ρ_{ij·S} = -Ω_ij / sqrt(Ω_ii Ω_jj)，Ω 为子矩阵的逆。"""
    idx = [i, j] + list(S)
    Om = np.linalg.inv(C[np.ix_(idx, idx)])
    return -Om[0, 1] / np.sqrt(Om[0, 0] * Om[1, 1])


def fisher_p(r, n, k):
    z = np.sqrt(n - k - 3) * np.arctanh(np.clip(r, -0.9999999, 0.9999999))
    return 2 * stats.norm.sf(abs(z)), z


def dsep(par, x, y, S):
    """d 分离：x 与 y 在给定 S 时 d 分离 ⇔ 在 An(x∪y∪S) 的道德图中删去 S 后 x、y 不连通（Lauritzen）。par[j] = j 的父节点集合。"""
    anc = set([x, y]) | set(S); stack = list(anc)
    while stack:
        v = stack.pop()
        for u in par[v]:
            if u not in anc: anc.add(u); stack.append(u)
    nb = {v: set() for v in anc}
    for v in anc:
        ps = [u for u in par[v] if u in anc]
        for u in ps: nb[u].add(v); nb[v].add(u)
        for a, b in itertools.combinations(ps, 2): nb[a].add(b); nb[b].add(a)   # 道德化：父母「结婚」
    seen = {x}; stack = [x]
    while stack:
        v = stack.pop()
        for u in nb[v]:
            if u in S or u in seen: continue
            if u == y: return False
            seen.add(u); stack.append(u)
    return True


def parents_of(W):
    return [set(np.nonzero(W[:, j])[0]) for j in range(W.shape[0])]


# ------------------------------------------------------------------ 图与 PC 算法
def meek(head, adj):
    """Meek 规则 R1–R3。head[a, b] = 1 表示 a–b 这条边在 b 端有箭头。"""
    p = adj.shape[0]
    D = lambda a, b: adj[a, b] and head[a, b] and not head[b, a]       # a→b
    U = lambda a, b: adj[a, b] and not head[a, b] and not head[b, a]   # a—b
    changed = True
    while changed:
        changed = False
        for a, b in itertools.permutations(range(p), 2):
            if not U(a, b): continue
            r1 = any(D(c, a) and not adj[c, b] and c != b for c in range(p))
            r2 = any(D(a, c) and D(c, b) for c in range(p))
            r3 = any(U(a, c) and U(a, d) and D(c, b) and D(d, b) and not adj[c, d]
                     for c, d in itertools.combinations(range(p), 2))
            if r1 or r2 or r3:
                head[a, b] = 1; changed = True
    return head


def pc(p, test, alpha=None, stable=True):
    """PC-stable。test(i, j, S) 返回 (独立?, p 值, 偏相关)。返回邻接、sepset、箭头矩阵、检验次数、日志。"""
    adj = np.ones((p, p), bool); np.fill_diagonal(adj, False)
    sep = {}; ntest = 0; log = []; l = 0
    while True:
        a = [set(np.nonzero(adj[i])[0]) for i in range(p)] if stable else None
        cont = False
        for i, j in itertools.combinations(range(p), 2):
            if not adj[i, j]: continue
            done = set()
            for side in (i, j):
                other = j if side == i else i
                cand = sorted((a[side] if stable else set(np.nonzero(adj[side])[0])) - {other})
                if len(cand) < l: continue
                cont = True
                for S in itertools.combinations(cand, l):
                    if S in done: continue
                    done.add(S); ntest += 1
                    ind, pv, r = test(i, j, S)
                    log.append((l, i, j, S, ind, pv, r))
                    if ind:
                        adj[i, j] = adj[j, i] = False; sep[(i, j)] = sep[(j, i)] = set(S); break
                if not adj[i, j]: break
        if not cont: break
        l += 1
    head = np.zeros((p, p), int)
    for i, j in itertools.combinations(range(p), 2):
        if adj[i, j]: continue
        for k in range(p):
            if adj[i, k] and adj[j, k] and k not in sep.get((i, j), set()):
                head[i, k] = head[j, k] = 1                                # v 结构 i→k←j
    head = meek(head, adj)
    return adj, sep, head, ntest, log


def cpdag_of(W):
    p = W.shape[0]; adj = (W != 0) | (W != 0).T; head = np.zeros((p, p), int)
    par = parents_of(W)
    for k in range(p):
        for i, j in itertools.combinations(sorted(par[k]), 2):
            if not adj[i, j]: head[i, k] = head[j, k] = 1
    return adj, meek(head, adj)


def status(adj, head, i, j):
    if not adj[i, j]: return "none"
    hi, hj = head[j, i], head[i, j]
    return {(0, 0): "—", (0, 1): "→", (1, 0): "←", (1, 1): "↔"}[(hi, hj)]


def shd(est, tru):
    (ae, he), (at, ht) = est, tru; p = ae.shape[0]; miss = extra = orient = 0
    for i, j in itertools.combinations(range(p), 2):
        if at[i, j] and not ae[i, j]: miss += 1
        elif ae[i, j] and not at[i, j]: extra += 1
        elif ae[i, j] and status(ae, he, i, j) != status(at, ht, i, j): orient += 1
    return miss + extra + orient, miss, extra, orient


def skel_pr(est_adj, tru_adj):
    iu = np.triu_indices(est_adj.shape[0], 1)
    e, t = est_adj[iu], tru_adj[iu]; tp = np.sum(e & t)
    return tp / max(1, e.sum()), tp / max(1, t.sum())


def oracle_test(par):
    return lambda i, j, S: (dsep(par, i, j, set(S)), np.nan, np.nan)


def data_test(C, n, alpha):
    def t(i, j, S):
        r = pcorr(C, i, j, S); pv, _ = fisher_p(r, n, len(S)); return pv > alpha, pv, r
    return t


def fmt_graph(names, adj, head):
    p = len(names); out = []
    for i, j in itertools.combinations(range(p), 2):
        s = status(adj, head, i, j)
        if s != "none": out.append(f"{names[i]}{s}{names[j]}")
    return "  ".join(out)


NAMES = ["L", "V", "Q", "S", "W"]
W5 = np.zeros((5, 5))
W5[0, 2] = 0.8; W5[1, 2] = 0.8; W5[2, 3] = 0.7; W5[1, 4] = 0.7      # L→Q, V→Q, Q→S, V→W
S5 = scm_cov(5, W5)

# ---------------------------------------------------------------
print("[1] 教学模型 L→Q←V、Q→S、V→W：相关矩阵很「满」，全偏相关多出一条道德边")
R5 = S5 / np.sqrt(np.outer(np.diag(S5), np.diag(S5)))
Om = np.linalg.inv(R5); P5 = -Om / np.sqrt(np.outer(np.diag(Om), np.diag(Om))); np.fill_diagonal(P5, 1)
print("    总体协方差 Σ 的对角线（各变量方差）：", np.diag(S5))
print("    总体相关矩阵（行列顺序 L V Q S W）：\n", R5)
print("    给定其余全部变量的偏相关：\n", P5)
nz_r = np.sum(np.abs(R5[np.triu_indices(5, 1)]) > 1e-9); nz_p = np.sum(np.abs(P5[np.triu_indices(5, 1)]) > 1e-9)
print(f"    非零相关 {nz_r} 对，非零全偏相关 {nz_p} 对，真实边 4 条（多出的是 L–V：共同孩子 Q 让父母「结婚」）")
X = scm_sample(W5, 2000, rng); Rs = np.corrcoef(X.T)
print(f"    n=2000 的样本：|r| > 0.1 的有 {np.sum(np.abs(Rs[np.triu_indices(5, 1)]) > 0.1)} 对；样本 r(L,S) = {Rs[0, 3]:.3f}（总体 {R5[0, 3]:.3f}）")

# ---------------------------------------------------------------
print("\n[2] d 分离：祖先道德图法 + 与总体偏相关对照")
N7 = ["N", "L", "V", "Q", "S", "M", "W"]                 # 新闻、杠杆、波动率、清算、价差、做市深度、成交量
E7 = [("N", "V"), ("V", "Q"), ("L", "Q"), ("Q", "S"), ("V", "W"), ("M", "S"), ("M", "W")]
W7 = np.zeros((7, 7))
for a, b in E7: W7[N7.index(a), N7.index(b)] = 0.8
S7 = scm_cov(7, W7); par7 = parents_of(W7); ix = N7.index
for S in [[], ["S"], ["S", "Q"], ["S", "Q", "W"]]:
    d = dsep(par7, ix("L"), ix("M"), {ix(v) for v in S})
    r = pcorr(S7, ix("L"), ix("M"), [ix(v) for v in S])
    print(f"    L ⊥ M | {{{','.join(S)}}}：d 分离 = {d!s:5}  总体偏相关 = {r:+.4f}")
# 全部陈述：d 分离 ⇔ 偏相关为 0（系数一般时忠实）
cnt = agree = 0
for i, j in itertools.combinations(range(7), 2):
    rest = [k for k in range(7) if k not in (i, j)]
    for m in range(len(rest) + 1):
        for S in itertools.combinations(rest, m):
            cnt += 1; agree += dsep(par7, i, j, set(S)) == (abs(pcorr(S7, i, j, S)) < 1e-10)
print(f"    7 节点图的全部 {cnt} 个条件独立陈述中，「d 分离」与「总体偏相关 = 0」一致的有 {agree} 个")
X7 = scm_sample(W7, 200000, rng); C7 = np.cov(X7.T)
print(f"    蒙特卡洛（n = 200000）：r(L,M|S) = {pcorr(C7, ix('L'), ix('M'), [ix('S')]):+.4f}，r(L,M|S,Q) = {pcorr(C7, ix('L'), ix('M'), [ix('S'), ix('Q')]):+.4f}")

# ---------------------------------------------------------------
print("\n[3] 忠实性：X→M→Y 与 X→Y 两条路径相互抵消")
b, c = 0.8, 0.8
for a in [0.3, -0.64, -0.5]:
    Wt = np.zeros((3, 3)); Wt[0, 1] = b; Wt[1, 2] = c; Wt[0, 2] = a
    St = scm_cov(3, Wt); rxy = St[0, 2] / np.sqrt(St[0, 0] * St[2, 2])
    adj, sep, head, _, _ = pc(3, lambda i, j, S: (abs(pcorr(St, i, j, S)) < 1e-10, np.nan, np.nan))
    print(f"    a = {a:+.2f}：Cov(X,Y) = a + bc = {St[0, 2]:+.3f}，ρ(X,Y) = {rxy:+.4f}；PC（总体）输出 {fmt_graph(['X', 'M', 'Y'], adj, head)}")
ok = 0; R = 300
for r_ in range(R):
    Wt = np.zeros((3, 3)); Wt[0, 1] = b; Wt[1, 2] = c; Wt[0, 2] = -0.6
    Xt = scm_sample(Wt, 1000, rng); Ct = np.corrcoef(Xt.T)
    adj, *_ = pc(3, data_test(Ct, 1000, 0.05)); ok += adj[0, 2]
print(f"    a = -0.60（离抵消点 0.04），n = 1000：{R} 次中 PC 保留 X–Y 边的比例 {ok / R:.3f}")

# ---------------------------------------------------------------
print("\n[4] 马尔可夫等价类：枚举同骨架、同 v 结构的全部 DAG")
def is_acyclic(Wd):
    return len(topo_order(Wd)) == Wd.shape[0]
def vstructs(Wd):
    par = parents_of(Wd); adj = (Wd != 0) | (Wd != 0).T; out = set()
    for k in range(Wd.shape[0]):
        for i, j in itertools.combinations(sorted(par[k]), 2):
            if not adj[i, j]: out.add((i, k, j))
    return out
def eq_class(Wd):
    p = Wd.shape[0]; ed = [(i, j) for i in range(p) for j in range(p) if Wd[i, j]]; vs = vstructs(Wd); out = []
    for flips in itertools.product([0, 1], repeat=len(ed)):
        Wn = np.zeros_like(Wd)
        for (i, j), f in zip(ed, flips):
            if f: Wn[j, i] = 1
            else: Wn[i, j] = 1
        if is_acyclic(Wn) and vstructs(Wn) == vs: out.append(Wn)
    return out
ND = ["A", "B", "C", "D", "E"]
WD = np.zeros((5, 5))
for a_, b_ in [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("D", "E")]: WD[ND.index(a_), ND.index(b_)] = 1
cls = eq_class(WD); adj, head = cpdag_of(WD)
print(f"    菱形图 A→B, A→C, B→D, C→D, D→E：v 结构 {[(ND[i], ND[k], ND[j]) for i, k, j in vstructs(WD)]}，等价类大小 {len(cls)}")
print(f"    CPDAG：{fmt_graph(ND, adj, head)}")
cls5 = eq_class((W5 != 0).astype(float)); adj5, head5 = cpdag_of(W5)
print(f"    教学模型：等价类大小 {len(cls5)}；CPDAG：{fmt_graph(NAMES, adj5, head5)}")
for nm, Wc in [("链 X→Z→Y", [(0, 2), (2, 1)]), ("叉 X←Z→Y", [(2, 0), (2, 1)]), ("对撞 X→Z←Y", [(0, 2), (1, 2)])]:
    Wm = np.zeros((3, 3))
    for i, j in Wc: Wm[i, j] = 1
    print(f"    {nm}：等价类大小 {len(eq_class(Wm))}")

# ---------------------------------------------------------------
print("\n[5] 偏相关的 Fisher z 检验")
r_lvq = pcorr(S5, 0, 1, [2])
print(f"    算例：ρ(L,V|Q) = (0 − 0.5298²)/(1 − 0.5298²) = {r_lvq:.4f}（= −0.64/1.64 = {-0.64 / 1.64:.4f}）")
pv, z = fisher_p(r_lvq, 200, 1)
print(f"    n = 200，|S| = 1：atanh(ρ) = {np.arctanh(r_lvq):.4f}，统计量 √196·|atanh| = {abs(z):.3f}，p = {pv:.2e}")
ez = np.sqrt(96) * np.arctanh(0.1)
pw = stats.norm.cdf(ez - 1.959964) + stats.norm.cdf(-ez - 1.959964)
nreq = ((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) / np.arctanh(0.1)) ** 2 + 1 + 3
print(f"    ρ = 0.1，n = 100，|S| = 1：E[统计量] ≈ {ez:.3f}，功效 ≈ {pw:.3f}；功效 0.8 所需 n ≈ {nreq:.1f}")
# 零分布校准与功效：真实数据模拟
def sim_partial(rho, n, R, rng):
    """Z ~ N(0,1)；(X,Y) 给定 Z 的偏相关为 rho。返回 R 次 Fisher z 统计量。"""
    out = np.empty(R)
    for r_ in range(R):
        Z = rng.standard_normal(n); e1 = rng.standard_normal(n); e2 = rho * e1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
        Xc = np.c_[0.7 * Z + e1, 0.5 * Z + e2, Z]; C = np.corrcoef(Xc.T)
        out[r_] = fisher_p(pcorr(C, 0, 1, [2]), n, 1)[1]
    return out
z0 = sim_partial(0.0, 50, 4000, rng)
print(f"    零假设（n = 50）：z 的均值 {z0.mean():+.3f}，标准差 {z0.std():.3f}，α = 0.05 拒绝率 {np.mean(np.abs(z0) > 1.96):.4f}")
for rho, n in [(0.1, 100), (0.2, 200), (0.2, 400)]:
    zz = sim_partial(rho, n, 2000, rng); ez = np.sqrt(n - 4) * np.arctanh(rho)
    print(f"    ρ = {rho}，n = {n}：模拟功效 {np.mean(np.abs(zz) > 1.96):.3f}，解析 {stats.norm.cdf(ez - 1.96) + stats.norm.cdf(-ez - 1.96):.3f}")
# 对照：偏相关 = 残差相关（FWL）；与 sklearn / scipy 对照
Z = rng.standard_normal(300); Xa = 0.7 * Z + rng.standard_normal(300); Ya = 0.5 * Z + 0.3 * Xa + rng.standard_normal(300)
rX = Xa - LinearRegression().fit(Z[:, None], Xa).predict(Z[:, None]); rY = Ya - LinearRegression().fit(Z[:, None], Ya).predict(Z[:, None])
C = np.corrcoef(np.c_[Xa, Ya, Z].T)
print(f"    偏相关：精度矩阵公式 {pcorr(C, 0, 1, [2]):.6f}，sklearn 回归残差的相关 {np.corrcoef(rX, rY)[0, 1]:.6f}")
print(f"    p 值：Fisher z {fisher_p(pcorr(C, 0, 1, [2]), 300, 1)[0]:.3e}；对残差做 scipy pearsonr（自由度未扣 1，略偏小）{stats.pearsonr(rX, rY).pvalue:.3e}")

# ---------------------------------------------------------------
print("\n[6] PC 算法（PC-stable）在教学模型上")
par5 = parents_of(W5)
adj, sep, head, nt, log = pc(5, oracle_test(par5))
for l in range(3):
    lg = [x for x in log if x[0] == l]
    rm = [f"{NAMES[i]}–{NAMES[j]}|{{{','.join(NAMES[k] for k in S)}}}" for (_, i, j, S, ind, _, _) in lg if ind]
    print(f"    阶 {l}：{len(lg)} 次检验，删除 {rm}")
print(f"    共 {nt} 次检验；输出 CPDAG：{fmt_graph(NAMES, adj, head)}；与真 CPDAG 的 SHD = {shd((adj, head), (adj5, head5))[0]}")
inj = lambda i, j, S: (True, np.nan, np.nan) if (i, j, S) == (0, 2, ()) else (dsep(par5, i, j, set(S)), np.nan, np.nan)
adj_e, sep_e, head_e, nt_e, _ = pc(5, inj)
print(f"    注入一个第二类错误（把 L ⊥ Q 判为独立）：输出 {fmt_graph(NAMES, adj_e, head_e)}；SHD 分解（总, 缺, 多, 向）= {shd((adj_e, head_e), (adj5, head5))}")
Xs = scm_sample(W5, 500, rng); Cs = np.corrcoef(Xs.T)
adj_s, sep_s, head_s, nt_s, log_s = pc(5, data_test(Cs, 500, 0.05))
print(f"    样本 n = 500，α = 0.05：{nt_s} 次检验，输出 {fmt_graph(NAMES, adj_s, head_s)}，SHD = {shd((adj_s, head_s), (adj5, head5))[0]}")

# ---------------------------------------------------------------
print("\n[7] 随机 DAG（p = 10，期望度 2）：样本量、α 与 SHD / 精确率 / 召回")
def rand_dag(p, deg, rng):
    Wr = np.zeros((p, p)); prob = deg / (p - 1)
    for i, j in itertools.combinations(range(p), 2):
        if rng.random() < prob: Wr[i, j] = rng.uniform(0.4, 1.0) * rng.choice([-1, 1])
    perm = rng.permutation(p); return Wr[np.ix_(perm, perm)]
res = {}
for n in [50, 200, 1000, 5000]:
    for alpha in [0.01, 0.05]:
        acc = []
        for r_ in range(30):
            Wr = rand_dag(10, 2, rng); Xr = scm_sample(Wr, n, rng); Cr = np.corrcoef(Xr.T)
            ae, _, he, _, _ = pc(10, data_test(Cr, n, alpha)); at, ht = cpdag_of(Wr)
            s = shd((ae, he), (at, ht)); pr, rc = skel_pr(ae, at); acc.append([*s, pr, rc])
        res[(n, alpha)] = np.mean(acc, 0)
        m = res[(n, alpha)]
        print(f"    n = {n:5d}，α = {alpha:.2f}：SHD {m[0]:5.2f}（缺 {m[1]:.2f}，多 {m[2]:.2f}，向 {m[3]:.2f}）；骨架精确率 {m[4]:.3f}，召回 {m[5]:.3f}")

# ---------------------------------------------------------------
print("\n[8] 近乎不忠实：X→M→Y（b = c = 0.8）加直接边 a，抵消点 a = −0.64")
for n in [200, 2000]:
    row = []
    for a in [-0.9, -0.75, -0.64, -0.55, -0.4]:
        ok = 0
        for r_ in range(200):
            Wt = np.zeros((3, 3)); Wt[0, 1] = b; Wt[1, 2] = c; Wt[0, 2] = a
            Xt = scm_sample(Wt, n, rng); Ct = np.corrcoef(Xt.T)
            ae, _, he, _, _ = pc(3, data_test(Ct, n, 0.05)); ok += ae[0, 1] and ae[1, 2] and ae[0, 2]
        row.append(f"a={a:+.2f}: {ok / 200:.2f}")
    print(f"    n = {n}：恢复完整骨架的比例  " + "  ".join(row))

# ---------------------------------------------------------------
print("\n[9] 潜在混杂：观测 A, X, Y, B；U 不可观测")
NL = ["A", "X", "Y", "B", "U"]
for nm, edges in [("(a) A→X→Y←B，无 U", [("A", "X"), ("X", "Y"), ("B", "Y")]),
                  ("(b) A→X←U→Y←B，无 X→Y", [("A", "X"), ("U", "X"), ("U", "Y"), ("B", "Y")]),
                  ("(c) 同时有 U 与 X→Y", [("A", "X"), ("U", "X"), ("U", "Y"), ("B", "Y"), ("X", "Y")])]:
    Wl = np.zeros((5, 5))
    for a_, b_ in edges: Wl[NL.index(a_), NL.index(b_)] = 0.8
    parl = parents_of(Wl)
    adj, sep, head, _, _ = pc(4, lambda i, j, S: (dsep(parl, i, j, set(S)), np.nan, np.nan))
    print(f"    {nm}：PC（观测 4 个变量，总体）输出 {fmt_graph(NL[:4], adj, head)}")

# ---------------------------------------------------------------
print("\n[10] 非线性：偏相关检验看不见的依赖，HSIC 置换检验看得见")
def hsic_p(x, y, B, rng):
    n = len(x)
    def gram(v):
        d = (v[:, None] - v[None, :]) ** 2; h = np.median(d[d > 0]); return np.exp(-d / h)
    H = np.eye(n) - 1 / n; K = H @ gram(x) @ H; L = gram(y)
    stat = np.sum(K * L) / n ** 2; null = np.empty(B)
    for b_ in range(B):
        pi = rng.permutation(n); null[b_] = np.sum(K * L[np.ix_(pi, pi)]) / n ** 2
    return (1 + np.sum(null >= stat)) / (B + 1)
n = 300; x = rng.standard_normal(n); y = x ** 2 + 0.5 * rng.standard_normal(n)
print(f"    Y = X² + 噪声（n = {n}）：Pearson r = {np.corrcoef(x, y)[0, 1]:+.3f}，Fisher z p = {fisher_p(np.corrcoef(x, y)[0, 1], n, 0)[0]:.3f}；HSIC 置换 p = {hsic_p(x, y, 300, rng):.4f}")
z = rng.standard_normal(n); x = z ** 2 + 0.5 * rng.standard_normal(n); y = z ** 2 + 0.5 * rng.standard_normal(n)
C = np.corrcoef(np.c_[x, y, z].T); rlin = pcorr(C, 0, 1, [2])
knn = lambda v: v - (11 * KNeighborsRegressor(n_neighbors=11).fit(z[:, None], v).predict(z[:, None]) - v) / 10   # 留一 kNN（k = 10，不含自身）
print(f"    X = Z² + e₁，Y = Z² + e₂（X ⊥ Y | Z 成立）：线性偏相关 {rlin:+.3f}，Fisher z p = {fisher_p(rlin, n, 1)[0]:.2e}（假阳性）")
print(f"    先用留一 kNN 回归（k = 10）去掉 Z 再做 HSIC：p = {hsic_p(knn(x), knn(y), 300, rng):.3f}")
rej = 0
for r_ in range(40):
    z = rng.standard_normal(200); x = z ** 2 + 0.5 * rng.standard_normal(200); y = z ** 2 + 0.5 * rng.standard_normal(200)
    knn = lambda v: v - (11 * KNeighborsRegressor(n_neighbors=11).fit(z[:, None], v).predict(z[:, None]) - v) / 10
    rej += hsic_p(knn(x), knn(y), 200, rng) < 0.05
print(f"    40 次重复（n = 200）：线性偏相关检验几乎每次拒绝；kNN 残差 + HSIC 的拒绝率 {rej / 40:.3f}（名义 0.05，残差法共享的平滑偏差造成残余依赖）")
