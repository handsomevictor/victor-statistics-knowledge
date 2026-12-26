"""F06 因果发现 II：函数因果模型、得分搜索与时序因果。

[1] 线性高斯 vs 非高斯：两个方向的回归、反向残差的「不相关但不独立」、HSIC 检验
[2] ICA：旋转投影的峰度（手算）、手写 FastICA 与 sklearn FastICA 对照
[3] LiNGAM：成对熵判据的方向正确率；ICA-LiNGAM 恢复 4 变量的系数矩阵
[4] 加性噪声模型：非线性 + 高斯噪声时用局部线性回归与 HSIC 判方向
[5] BIC 得分：可分解性、得分等价（3 变量的全部 25 个 DAG）、贪心搜索
[6] NOTEARS：h(W) 手算与梯度检验、增广拉格朗日 + L-BFGS-B
[7] 可变排序陷阱：varsortability、sortnregress、标准化前后的 NOTEARS
[8] 时序因果：Granger 与传递熵（手算）、共同驱动下的成对 vs 条件 Granger、简化 PCMCI
[9] 多交易所领先–滞后：采样频率与异步成交

只用 numpy / scipy / scikit-learn，所有数据均为模拟。
"""
import itertools
import numpy as np
from scipy import stats, optimize, linalg
from sklearn.decomposition import FastICA
from sklearn.linear_model import LassoLarsIC

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(6)


def unif(n, r=rng):            # 单位方差的均匀分布
    return r.uniform(-np.sqrt(3), np.sqrt(3), n)


def gpow(n, q, r=rng):         # sign(z)|z|^q 标准化：q=1 高斯，q<1 亚高斯，q>1 超高斯
    z = r.standard_normal(n); e = np.sign(z) * np.abs(z) ** q
    return (e - e.mean()) / e.std()


def ols_resid(y, x):
    X = np.c_[np.ones(len(x)), x]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ b, b


def rbf_gram(x):
    d2 = (x[:, None] - x[None, :]) ** 2
    med = np.median(d2[np.triu_indices(len(x), 1)])
    return np.exp(-d2 / med)                      # 中位数启发式：带宽² = 中位数距离²


def hsic_test(x, y, n_perm=300, r=rng):
    """HSIC 置换检验：统计量 tr(K H L H)/n²，返回 (统计量, p 值)。"""
    n = len(x); H = np.eye(n) - 1 / n
    Kc = H @ rbf_gram(x) @ H; L = rbf_gram(y)
    stat = np.sum(Kc * L) / n ** 2
    null = np.empty(n_perm)
    for b in range(n_perm):
        p = r.permutation(n); null[b] = np.sum(Kc * L[np.ix_(p, p)]) / n ** 2
    return stat, (1 + np.sum(null >= stat)) / (1 + n_perm)


# ---------------------------------------------------------------
print("[1] 两个方向的线性回归：Y = X + E，Var X = Var E = 1")
n = 200000
for name, gen in [("均匀噪声", unif), ("高斯噪声", lambda k: rng.standard_normal(k))]:
    X = gen(n); E = gen(n); Y = X + E
    rf, bf = ols_resid(Y, X); rb, bb = ols_resid(X, Y)
    kx = stats.kurtosis(X); ke = stats.kurtosis(E)
    print(f"  {name}：正向斜率 {bf[1]:.4f}，反向斜率 {bb[1]:.4f}（理论 1/2）")
    print(f"    corr(残差, 回归量)：正向 {np.corrcoef(rf, X)[0, 1]:+.4f}，反向 {np.corrcoef(rb, Y)[0, 1]:+.4f}")
    print(f"    Cov(残差², 回归量²)：正向 {np.cov(rf ** 2, X ** 2)[0, 1]:+.4f}，反向 {np.cov(rb ** 2, Y ** 2)[0, 1]:+.4f}"
          f"（理论 (κ_X+κ_E)/4 = {(kx + ke) / 4:+.4f}，κ 为样本超额峰度）")
m = 400
for name, gen in [("均匀噪声", unif), ("高斯噪声", lambda k: rng.standard_normal(k))]:
    X = gen(m); Y = X + gen(m)
    rf, _ = ols_resid(Y, X); rb, _ = ols_resid(X, Y)
    s1, p1 = hsic_test(X, rf); s2, p2 = hsic_test(Y, rb)
    print(f"  HSIC 置换检验（n={m}，{name}）：正向残差⊥X 的 p = {p1:.3f}；反向残差⊥Y 的 p = {p2:.3f}")

# ---------------------------------------------------------------
print("\n[2] ICA：旋转投影的峰度 κ(θ) = κ_s (cos⁴θ + sin⁴θ)")
for th_deg in [0, 22.5, 45]:
    th = np.radians(th_deg)
    print(f"  θ = {th_deg:>4}°：cos⁴+sin⁴ = {np.cos(th) ** 4 + np.sin(th) ** 4:.4f}，均匀源 κ = {-1.2 * (np.cos(th) ** 4 + np.sin(th) ** 4):+.4f}")
n = 20000
S = np.c_[unif(n), unif(n)]                       # 两个独立的均匀源
A = np.array([[1.0, 0.6], [0.4, 1.0]])            # 混合矩阵
Xm = S @ A.T
th = np.radians(45); y = np.cos(th) * S[:, 0] + np.sin(th) * S[:, 1]
print(f"  模拟（n={n}）：θ=45° 投影的样本超额峰度 {stats.kurtosis(y):+.4f}（理论 -0.6）")
# 白化：z = D^{-1/2} Eᵀ (x - mean)
Xc = Xm - Xm.mean(0); C = np.cov(Xc.T); dval, Evec = np.linalg.eigh(C)
Wh = Evec @ np.diag(dval ** -0.5) @ Evec.T; Z = Xc @ Wh.T
print(f"  白化后协方差：{np.cov(Z.T).round(4).tolist()}")
# 手写 FastICA（峰度，对称正交化）
Wf = np.linalg.qr(rng.standard_normal((2, 2)))[0]
for it in range(100):
    Yp = Z @ Wf.T
    Wn = (Yp ** 3).T @ Z / n - 3 * Wf             # w ← E[z (wᵀz)³] − 3w
    U, _, Vt = np.linalg.svd(Wn); Wn = U @ Vt     # 对称正交化：W ← (W Wᵀ)^{-1/2} W
    if np.max(np.abs(np.abs(np.diag(Wn @ Wf.T)) - 1)) < 1e-10:
        Wf = Wn; break
    Wf = Wn
Shat = Z @ Wf.T
cm = np.abs(np.corrcoef(np.c_[S, Shat].T)[:2, 2:])
print(f"  手写 FastICA：{it + 1} 次迭代收敛；|corr(真源, 恢复源)| =\n{cm.round(4)}")
ica = FastICA(n_components=2, whiten="unit-variance", random_state=0, fun="cube")
Ssk = ica.fit_transform(Xm)
cm2 = np.abs(np.corrcoef(np.c_[S, Ssk].T)[:2, 2:])
print(f"  sklearn FastICA（fun='cube'）：|corr| 每个真源的最大值 = {cm2.max(1).round(4)}")
print(f"  各分量峰度：真源 {stats.kurtosis(S, axis=0).round(3)}，观测 {stats.kurtosis(Xm, axis=0).round(3)}，恢复 {stats.kurtosis(Shat, axis=0).round(3)}")
G = np.c_[rng.standard_normal(n), rng.standard_normal(n)] @ A.T
Gc = (G - G.mean(0)) @ Wh.T
ks = [stats.kurtosis(Gc @ np.array([np.cos(t), np.sin(t)])) for t in np.linspace(0, np.pi, 7)]
print(f"  高斯源：白化数据沿 7 个角度的峰度 {np.round(ks, 3)}（全都≈0，没有可识别的方向）")

# ---------------------------------------------------------------
print("\n[3] LiNGAM")
K1, K2, GAM = 79.047, 7.4129, 0.37457


def ent(u):
    """Hyvärinen 的最大熵近似：单位方差变量的微分熵（nats）。"""
    u = (u - u.mean()) / u.std()
    return (1 + np.log(2 * np.pi)) / 2 - K1 * (np.mean(np.log(np.cosh(u))) - GAM) ** 2 - K2 * np.mean(u * np.exp(-u ** 2 / 2)) ** 2


def pair_lr(x, y):
    """成对似然比判据：> 0 判 x→y。LR = H(y) + H(r_x) − H(x) − H(r_y)。"""
    x = (x - x.mean()) / x.std(); y = (y - y.mean()) / y.std(); rho = np.mean(x * y)
    s = np.sqrt(1 - rho ** 2)
    return ent(y) + ent((x - rho * y) / s) - ent(x) - ent((y - rho * x) / s)


print(f"  标准正态的熵 (1+ln2π)/2 = {(1 + np.log(2 * np.pi)) / 2:.4f}；近似公式对 n=10⁵ 个正态 = {ent(rng.standard_normal(100000)):.4f}，均匀 = {ent(unif(100000)):.4f}（真值 ln(2√3) = {np.log(2 * np.sqrt(3)):.4f}）")
R = 200
for q in [1.0, 0.5, 2.0]:
    row = []
    for nn in [100, 500, 2000]:
        ok = 0
        for _ in range(R):
            x = gpow(nn, q); b = rng.uniform(0.5, 1.5) * rng.choice([-1, 1]); y = b * x + gpow(nn, q)
            ok += pair_lr(x, y) > 0
        row.append(ok / R)
    kq = stats.kurtosis(gpow(400000, q))
    print(f"  噪声 sign(z)|z|^{q}（超额峰度 {kq:+.2f}）：方向正确率 n=100/500/2000 → {row[0]:.3f} / {row[1]:.3f} / {row[2]:.3f}")

# 因果充分性不成立：隐藏混杂 Z→X、Z→Y，X 与 Y 之间无边（单独的随机数流，不影响后面的结果）
rc = np.random.default_rng(7)
uc = lambda k: rc.uniform(-np.sqrt(3), np.sqrt(3), k)
for ax, ay in [(1.0, 1.0), (1.0, 0.5), (0.5, 1.0)]:
    pos = 0
    for _ in range(R):
        z = uc(1000); x = ax * z + 0.7 * uc(1000); y = ay * z + 0.7 * uc(1000)
        pos += pair_lr(x, y) > 0
    print(f"  隐藏混杂（均匀噪声，n=1000，载荷 Z→X {ax}、Z→Y {ay}，X 与 Y 无边）：判 X→Y 的比例 {pos / R:.3f}")

# ICA-LiNGAM：x = B x + e
B = np.array([[0, 0, 0, 0], [0.8, 0, 0, 0], [0, -0.7, 0, 0], [0.6, 0, 0.9, 0]], float)   # 1→2→3→4，1→4


def ica_lingam(X, seed=0, thr=0.15):
    d = X.shape[1]
    ica = FastICA(n_components=d, whiten="unit-variance", random_state=seed, max_iter=2000)
    ica.fit(X); W = ica.components_                     # 估计的解混矩阵，s = W x
    best = min(itertools.permutations(range(d)), key=lambda p: np.sum(1 / np.abs(W[list(p), range(d)])))
    Wp = W[list(best)]                                  # 行置换，使对角元尽量大
    Wp = Wp / np.diag(Wp)[:, None]                      # 对角归一为 1
    Bh = np.eye(d) - Wp
    Bh[np.abs(Bh) < thr] = 0
    return Bh


for name, gen in [("均匀噪声", lambda k: unif(k)), ("拉普拉斯噪声", lambda k: rng.laplace(0, 1 / np.sqrt(2), k)), ("高斯噪声", lambda k: rng.standard_normal(k))]:
    n = 3000; Ee = np.c_[[gen(n) for _ in range(4)]].T
    Xl = Ee @ np.linalg.inv(np.eye(4) - B).T             # x = (I−B)^{-1} e
    Bh = ica_lingam(Xl)
    shd = int(np.sum((Bh != 0) != (B != 0)))
    print(f"  ICA-LiNGAM（{name}，n={n}）：估计的 B =\n{Bh.round(2)}\n    与真实结构不同的位置数 {shd}，最大系数误差 {np.max(np.abs(Bh - B)):.3f}")

# ---------------------------------------------------------------
print("\n[4] 加性噪声模型：Y = X + b X³ + E，X ~ N(0,1)，E ~ N(0, 0.7²)（全是高斯）")


def loclin(x, y, h):
    """局部线性回归（高斯核），返回每个样本点处的拟合值。"""
    d = x[None, :] - x[:, None]; w = np.exp(-0.5 * (d / h) ** 2)
    s0 = w.sum(1); s1 = (w * d).sum(1); s2 = (w * d * d).sum(1)
    t0 = (w * y[None, :]).sum(1); t1 = (w * d * y[None, :]).sum(1)
    den = s0 * s2 - s1 ** 2
    ok = den > 1e-8 * s0 ** 2 * h ** 2                     # 带宽内几乎没有邻居时退回核加权平均（Nadaraya–Watson）
    return np.where(ok, (s2 * t0 - s1 * t1) / np.where(ok, den, 1.0), t0 / s0)


def anm_direction(x, y):
    hx = 0.5 * x.std() * len(x) ** -0.2; hy = 0.5 * y.std() * len(y) ** -0.2      # 带宽 = 0.5·sd·n^(-1/5)
    ry = y - loclin(x, y, hx); rx = x - loclin(y, x, hy)
    return hsic_test(x, ry, n_perm=200), hsic_test(y, rx, n_perm=200)


for bcub in [0.0, 0.5, 1.0]:
    m = 300; x = rng.standard_normal(m); y = x + bcub * x ** 3 + 0.7 * rng.standard_normal(m)
    (s1, p1), (s2, p2) = anm_direction(x, y)
    print(f"  b={bcub:.1f}（n={m}）：X→Y 残差独立性 HSIC = {s1:.5f}，p = {p1:.3f}；Y→X 残差独立性 HSIC = {s2:.5f}，p = {p2:.3f}")
ok = np.zeros((3, 3)); R4 = 20
for k, bcub in enumerate([0.0, 0.5, 1.0]):
    for _ in range(R4):
        m = 300; x = rng.standard_normal(m); y = x + bcub * x ** 3 + 0.7 * rng.standard_normal(m)
        (s1, p1), (s2, p2) = anm_direction(x, y)
        ok[k] += [p1 > 0.05, p2 > 0.05, (p1 > 0.05) and (p2 <= 0.05)]
print(f"  {R4} 次重复：b = 0 / 0.5 / 1 时，正向不拒绝独立的比例 {ok[:, 0] / R4}；反向不拒绝的比例 {ok[:, 1] / R4}；判对方向（正向接受且反向拒绝）的比例 {ok[:, 2] / R4}")

# ---------------------------------------------------------------
print("\n[5] BIC 得分（越小越好）：BIC = Σ_j [ n ln σ̂²_{j|Pa} + (|Pa_j|+1) ln n ]（省略与图无关的常数）")
nn = 100; S2 = np.array([[1, 0.6], [0.6, 1]])
b_e = 0.0 + 2 * np.log(nn); b_xy = nn * np.log(1 - 0.36) + 3 * np.log(nn)
print(f"  手算（n=100，r=0.6）：BIC(无边) = 2 ln n = {b_e:.3f}；BIC(X→Y) = n ln(1−r²) + 3 ln n = {b_xy:.3f}；BIC(Y→X) 相同；差 {b_xy - b_e:.3f}")
print(f"  无边与有边打平的临界 |r|：n ln(1−r²) + ln n = 0 → r² = 1 − n^(-1/n) = {1 - nn ** (-1 / nn):.4f}，|r| = {np.sqrt(1 - nn ** (-1 / nn)):.4f}")


def local_bic(Sig, j, pa, n):
    if len(pa) > 0:
        pa = list(pa); s2 = Sig[j, j] - Sig[j, pa] @ np.linalg.solve(Sig[np.ix_(pa, pa)], Sig[pa, j])
    else:
        s2 = Sig[j, j]
    return n * np.log(s2) + (len(pa) + 1) * np.log(n)


def all_dags(d):
    pairs = list(itertools.combinations(range(d), 2)); out = []
    for st in itertools.product([0, 1, 2], repeat=len(pairs)):      # 0 无边，1 i→j，2 j→i
        Adj = np.zeros((d, d), int)
        for (i, j), s in zip(pairs, st):
            if s == 1: Adj[i, j] = 1
            elif s == 2: Adj[j, i] = 1
        if np.trace(np.linalg.matrix_power(Adj + np.eye(d, dtype=int), d)) == d:   # 无环
            out.append(Adj)
    return out


def cls_key(Adj):
    d = len(Adj); sk = tuple(sorted((min(i, j), max(i, j)) for i in range(d) for j in range(d) if Adj[i, j]))
    v = tuple(sorted((min(a, b), c, max(a, b)) for c in range(d) for a in range(d) for b in range(d)
                     if a < b and Adj[a, c] and Adj[b, c] and not Adj[a, b] and not Adj[b, a]))
    return sk, v


dags = all_dags(3)
print(f"  3 个变量共有 {len(dags)} 个 DAG，{len(set(map(cls_key, dags)))} 个马尔可夫等价类")
for truth, Bt in [("链 X→Y→Z", np.array([[0, 0, 0], [0.8, 0, 0], [0, 0.8, 0]])), ("对撞 X→Y←Z", np.array([[0, 0, 0], [0.8, 0, 0.8], [0, 0, 0]]))]:
    n = 500; e = rng.standard_normal((n, 3)); Xd = e @ np.linalg.inv(np.eye(3) - Bt).T
    Sig = np.cov(Xd.T, bias=True)
    sc = [sum(local_bic(Sig, j, np.flatnonzero(Ad[:, j]), n) for j in range(3)) for Ad in dags]
    o = np.argsort(sc)
    names = lambda Ad: ",".join(f"{'XYZ'[i]}→{'XYZ'[j]}" for i in range(3) for j in range(3) if Ad[i, j]) or "空图"
    print(f"  真实 {truth}（n={n}）：前 4 名")
    for k in o[:4]:
        print(f"    {names(dags[k]):<14} BIC = {sc[k]:.3f}")
# 贪心爬山（加 / 删 / 反转一条边），d=5
d = 5; Bt = np.zeros((d, d)); Bt[1, 0] = 0.9; Bt[2, 0] = -0.8; Bt[3, 1] = 0.7; Bt[3, 2] = 0.8; Bt[4, 3] = 1.0
n = 1000; Xd = rng.standard_normal((n, d)) @ np.linalg.inv(np.eye(d) - Bt).T; Sig = np.cov(Xd.T, bias=True)
true_adj = (Bt.T != 0).astype(int)                      # Adj[i,j]=1 表示 i→j


def score(Ad): return sum(local_bic(Sig, j, np.flatnonzero(Ad[:, j]), n) for j in range(d))


def is_dag(Ad): return np.all(np.linalg.eigvals(Ad.astype(float)).real < 1e-9) if Ad.any() else True


Ad = np.zeros((d, d), int); cur = score(Ad); steps = 0
while True:
    best = (cur, None)
    for i in range(d):
        for j in range(d):
            if i == j: continue
            for op in ["add", "del", "rev"]:
                N = Ad.copy()
                if op == "add" and not Ad[i, j] and not Ad[j, i]: N[i, j] = 1
                elif op == "del" and Ad[i, j]: N[i, j] = 0
                elif op == "rev" and Ad[i, j]: N[i, j] = 0; N[j, i] = 1
                else: continue
                if not is_dag(N): continue
                s = score(N)
                if s < best[0] - 1e-9: best = (s, N)
    if best[1] is None: break
    Ad, cur = best[1], best[0]; steps += 1
print(f"  贪心爬山（d=5，n=1000）：{steps} 步后停止，BIC {cur:.2f}（真实结构 {score(true_adj):.2f}）；"
      f"骨架相同：{bool(np.all((Ad + Ad.T > 0) == (true_adj + true_adj.T > 0)))}，等价类相同：{cls_key(Ad) == cls_key(true_adj)}")
ed = lambda M: " ".join(f"{i + 1}→{j + 1}" for i in range(d) for j in range(d) if M[i, j])
print(f"    真实结构：{ed(true_adj)}；爬山结果：{ed(Ad)}")

# ---------------------------------------------------------------
print("\n[6] NOTEARS：h(W) = tr(exp(W∘W)) − d")
a, b = 1.0, 0.5
W2 = np.array([[0, a], [b, 0]])
h = np.trace(linalg.expm(W2 * W2)) - 2
print(f"  手算：W = [[0, {a}], [{b}, 0]]，h = 2(cosh(ab) − 1) = {2 * (np.cosh(a * b) - 1):.6f}；scipy expm 得 {h:.6f}；近似 (ab)² = {(a * b) ** 2:.4f}")
gW = linalg.expm(W2 * W2).T * W2 * 2
eps = 1e-6; num = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        Wp = W2.copy(); Wp[i, j] += eps; Wm = W2.copy(); Wm[i, j] -= eps
        num[i, j] = (np.trace(linalg.expm(Wp * Wp)) - np.trace(linalg.expm(Wm * Wm))) / (2 * eps)
print(f"  梯度 ∇h = (e^(W∘W))ᵀ ∘ 2W = {gW.round(6).tolist()}；数值差分 {num.round(6).tolist()}")
Wdag = np.array([[0, 1.3, 0], [0, 0, -0.7], [0, 0, 0]])
Wcyc = Wdag.copy(); Wcyc[2, 0] = 0.4
print(f"  DAG 1→2→3 的 h = {np.trace(linalg.expm(Wdag * Wdag)) - 3:.2e}；加一条回边 3→1（0.4）形成环后 h = {np.trace(linalg.expm(Wcyc * Wcyc)) - 3:.5f}")


def notears(X, lam=0.02, w_thr=0.3, max_iter=30, h_tol=1e-8, rho_max=1e16, log=None):
    n, d = X.shape; X = X - X.mean(0)
    def adj(w): return (w[:d * d] - w[d * d:]).reshape(d, d)
    def func(w):
        W = adj(w); Rr = X - X @ W
        loss = 0.5 / n * (Rr ** 2).sum(); G = -1.0 / n * X.T @ Rr
        E = linalg.expm(W * W); hh = np.trace(E) - d; Gh = E.T * W * 2
        obj = loss + 0.5 * rho * hh * hh + alpha * hh + lam * w.sum()
        g = G + (rho * hh + alpha) * Gh
        return obj, np.concatenate([(g + lam).ravel(), (-g + lam).ravel()])
    w = np.zeros(2 * d * d); rho, alpha, hv = 1.0, 0.0, np.inf
    bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    for it in range(max_iter):
        while rho < rho_max:
            sol = optimize.minimize(func, w, jac=True, method="L-BFGS-B", bounds=bnds)
            wn = sol.x; hn = np.trace(linalg.expm(adj(wn) ** 2)) - d
            if hn > 0.25 * hv: rho *= 10
            else: break
        w, hv = wn, hn; alpha += rho * hv
        if log is not None:
            Wc = adj(w); log.append((it + 1, rho, alpha, hv, 0.5 / n * ((X - X @ Wc) ** 2).sum()))
        if hv <= h_tol or rho >= rho_max: break
    W = adj(w); W[np.abs(W) < w_thr] = 0
    return W


def shd(Wh, Wt):
    """结构汉明距离：缺边、多边各算 1，方向反了算 1。"""
    A = (Wh != 0).astype(int); T = (Wt != 0).astype(int); s = 0
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            if (A[i, j], A[j, i]) != (T[i, j], T[j, i]): s += 1
    return s


Wt = np.zeros((5, 5)); Wt[0, 1] = 1.2; Wt[0, 2] = -0.9; Wt[1, 3] = 1.5; Wt[2, 3] = 0.8; Wt[3, 4] = -1.1   # W[i,j]：i→j
Xn = rng.standard_normal((1000, 5)) @ np.linalg.inv(np.eye(5) - Wt)
lg = []; Wn = notears(Xn, log=lg)
print("  d=5、n=1000 的线性高斯 SEM（噪声方差相等）：外层迭代")
for it, rho, al, hv, ls in lg:
    print(f"    第 {it} 轮：ρ = {rho:.0e}，α = {al:.4f}，h = {hv:.2e}，拟合损失 {ls:.4f}")
print(f"  估计的 W（阈值 0.3）：\n{Wn.round(2)}\n  SHD = {shd(Wn, Wt)}")

# ---------------------------------------------------------------
print("\n[7] 可变排序陷阱（Reisach et al. 2021）")


def rand_dag(d, p_edge, wlo, whi, r):
    perm = r.permutation(d); W = np.zeros((d, d))
    for a_ in range(d):
        for b_ in range(a_ + 1, d):
            if r.random() < p_edge:
                W[perm[a_], perm[b_]] = r.uniform(wlo, whi) * r.choice([-1, 1])
    return W


def varsortability(X, W):
    v = X.var(0); d = len(v); A = (W != 0).astype(float); P = A.copy(); num = den = 0.0
    reach = np.zeros_like(A); Ak = A.copy()
    for _ in range(d):
        reach += Ak; Ak = Ak @ A
    for i in range(d):
        for j in range(d):
            if reach[i, j] > 0:
                den += 1; num += 0.5 if abs(v[i] - v[j]) < 1e-9 * v[j] else (1.0 if v[i] < v[j] else 0.0)   # 相等（含浮点误差）记 1/2
    return num / den if den else np.nan


def sortnregress(X):
    d = X.shape[1]; order = np.argsort(X.var(0)); W = np.zeros((d, d))
    for k in range(1, d):
        j = order[k]; pa = order[:k]
        m = LassoLarsIC(criterion="bic").fit(X[:, pa], X[:, j])
        W[pa, j] = m.coef_
    W[np.abs(W) < 0.3] = 0
    return W


Rr = 10; rs = np.random.default_rng(66); res = {"vs": [], "vs_std": [], "snr": [], "snr_std": [], "nt": [], "nt_std": [], "rand": [], "edges": []}
for rep in range(Rr):
    W = rand_dag(5, 0.5, 0.5, 2.0, rs)
    X = rs.standard_normal((1000, 5)) @ np.linalg.inv(np.eye(5) - W)
    Xs = (X - X.mean(0)) / X.std(0)
    res["vs"].append(varsortability(X, W)); res["vs_std"].append(varsortability(Xs, W)); res["edges"].append(int((W != 0).sum()))
    res["snr"].append(shd(sortnregress(X), W)); res["snr_std"].append(shd(sortnregress(Xs), W))
    res["nt"].append(shd(notears(X), W)); res["nt_std"].append(shd(notears(Xs), W))
    # 随机排序 + 回归 的基线
    perm = rs.permutation(5); Wr = np.zeros((5, 5))
    for k in range(1, 5):
        j = perm[k]; pa = perm[:k]; mm = LassoLarsIC(criterion="bic").fit(X[:, pa], X[:, j]); Wr[pa, j] = mm.coef_
    Wr[np.abs(Wr) < 0.3] = 0; res["rand"].append(shd(Wr, W))
print(f"  {Rr} 个随机 DAG（d=5，边概率 0.5，|权重| ~ U(0.5, 2)，噪声 N(0,1)，n=1000），平均边数 {np.mean(res['edges']):.1f}")
print(f"  varsortability：原始数据 {np.mean(res['vs']):.3f}，标准化后 {np.mean(res['vs_std']):.3f}（随机排序期望 0.5）")
print(f"  平均 SHD：sortnregress 原始 {np.mean(res['snr']):.1f} / 标准化 {np.mean(res['snr_std']):.1f}；"
      f"NOTEARS 原始 {np.mean(res['nt']):.1f} / 标准化 {np.mean(res['nt_std']):.1f}；随机排序 + 回归 {np.mean(res['rand']):.1f}")

# ---------------------------------------------------------------
print("\n[8] 时序因果")
c, sig = 0.5, 1.0
te = 0.5 * np.log(1 + c ** 2 / sig ** 2)
print(f"  手算：y_t = 0.6 y_(t-1) + {c} x_(t-1) + e_t，x 为白噪声；TE(X→Y) = ½ ln(1 + c²/σ²) = {te:.4f} nats = {te / np.log(2):.4f} bits")


def lagmat(x, L):
    return np.column_stack([x[L - k:len(x) - k] for k in range(1, L + 1)])


def granger(y, x, L=1, Z=None):
    """y 对自身与 Z 的 L 阶滞后回归（受限），再加入 x 的滞后（完整）。返回 LR = T ln(RSS_r/RSS_f)、F、p、TE。"""
    T = len(y) - L; Yt = y[L:]
    Xr = [np.ones(T), lagmat(y, L)]
    if Z is not None:
        for z in np.atleast_2d(Z.T if Z.ndim > 1 else Z[None, :]): Xr.append(lagmat(z, L))
    Xr = np.column_stack(Xr); Xf = np.column_stack([Xr, lagmat(x, L)])
    rr = Yt - Xr @ np.linalg.lstsq(Xr, Yt, rcond=None)[0]; rf = Yt - Xf @ np.linalg.lstsq(Xf, Yt, rcond=None)[0]
    RSSr, RSSf = rr @ rr, rf @ rf
    F = (RSSr - RSSf) / L / (RSSf / (T - Xf.shape[1]))
    return T * np.log(RSSr / RSSf), F, stats.f.sf(F, L, T - Xf.shape[1]), 0.5 * np.log(RSSr / RSSf)


T = 20000; x = rng.standard_normal(T); y = np.zeros(T)
for t in range(1, T):
    y[t] = 0.6 * y[t - 1] + c * x[t - 1] + rng.standard_normal()
LR, F, p, teh = granger(y, x)
LR2, F2, p2, teh2 = granger(x, y)
print(f"  T={T}：TE 估计 {teh:.4f}（理论 {te:.4f}）；LR = 2T·TE = {LR:.1f}，F = {F:.1f}，p = {p:.1e}；反方向 TE {teh2:.5f}，p = {p2:.3f}")
# 共同驱动：Z → X（滞后 1），Z → Y（滞后 2）
T = 3000; z = np.zeros(T); xx = np.zeros(T); yy = np.zeros(T)
for t in range(2, T):
    z[t] = 0.5 * z[t - 1] + rng.standard_normal()
    xx[t] = 0.8 * z[t - 1] + 0.6 * rng.standard_normal()
    yy[t] = 0.8 * z[t - 2] + 0.6 * rng.standard_normal()
_, _, p_pair, te_pair = granger(yy, xx, L=2)
_, _, p_cond, te_cond = granger(yy, xx, L=2, Z=z)
print(f"  共同驱动 Z（Z→X 滞后 1，Z→Y 滞后 2，X 与 Y 之间无因果）：成对 Granger X→Y 的 p = {p_pair:.1e}（TE {te_pair:.4f}）；"
      f"条件于 Z 的滞后后 p = {p_cond:.3f}（TE {te_cond:.5f}）")


def parcorr_p(a, b, Zc):
    """偏相关检验（Fisher z）：残差相关，自由度 n − |Z| − 3。"""
    if Zc is not None and Zc.shape[1] > 0:
        Zc1 = np.c_[np.ones(len(a)), Zc]
        a = a - Zc1 @ np.linalg.lstsq(Zc1, a, rcond=None)[0]; b = b - Zc1 @ np.linalg.lstsq(Zc1, b, rcond=None)[0]
        k = Zc.shape[1]
    else:
        k = 0
    r_ = np.corrcoef(a, b)[0, 1]; zz = np.arctanh(r_) * np.sqrt(len(a) - k - 3)
    return r_, 2 * stats.norm.sf(abs(zz))


def sim_var(T, d, links, r, burn=200):
    """links: {(i, j, tau): coef} 表示 X_i(t−tau) → X_j(t)。每个变量还有自回归 0.7。"""
    X = np.zeros((T + burn, d))
    for t in range(3, T + burn):
        X[t] = 0.7 * X[t - 1] + r.standard_normal(d)
        for (i, j, tau), cf in links.items():
            X[t, j] += cf * X[t - tau, i]
    return X[burn:]


def lagged(X, tmax):
    T, d = X.shape; cols = {}
    for i in range(d):
        for tau in range(1, tmax + 1):
            cols[(i, tau)] = X[tmax - tau:T - tau, i]
    return cols, X[tmax:]


def pcmci(X, tmax=2, a_pc=0.2, alpha=0.01):
    cols, Y = lagged(X, tmax); d = X.shape[1]; parents = {}
    for j in range(d):                                        # PC1：逐步增大条件集，只用最强的若干个父节点
        P = list(cols.keys()); stat = {k: 0.0 for k in P}; p_ = 0
        while len(P) > p_:
            keep = []
            for k in P:
                S = [s for s in P if s != k][:p_]
                Zc = np.column_stack([cols[s] for s in S]) if S else None
                r_, pv = parcorr_p(cols[k], Y[:, j], Zc)
                if pv <= a_pc: keep.append(k); stat[k] = abs(r_)
            P = sorted(keep, key=lambda k: -stat[k]); p_ += 1
        parents[j] = P
    found = set()
    for j in range(d):                                        # MCI：条件于 Y 的父节点与 X_{t−τ} 的父节点（平移 τ）
        for (i, tau) in cols:
            S = [s for s in parents[j] if s != (i, tau)]
            S2 = [(ii, tt + tau) for (ii, tt) in parents[i] if tt + tau <= tmax]
            Zc = [cols[s] for s in S] + [cols[s] for s in S2 if s not in S and s != (i, tau)]
            Zc = np.column_stack(Zc) if Zc else None
            if parcorr_p(cols[(i, tau)], Y[:, j], Zc)[1] < alpha: found.add((i, j, tau))
    return found


def full_granger(X, tmax=2, alpha=0.01):
    cols, Y = lagged(X, tmax); keys = list(cols.keys()); found = set()
    for j in range(X.shape[1]):
        for k in keys:
            Zc = np.column_stack([cols[s] for s in keys if s != k])
            if parcorr_p(cols[k], Y[:, j], Zc)[1] < alpha: found.add((k[0], j, k[1]))
    return found


def pair_granger(X, tmax=2, alpha=0.01):
    cols, Y = lagged(X, tmax); found = set(); d = X.shape[1]
    for j in range(d):
        for i in range(d):
            if i == j: continue
            own = [cols[(j, t)] for t in range(1, tmax + 1)]
            for tau in range(1, tmax + 1):
                if parcorr_p(cols[(i, tau)], Y[:, j], np.column_stack(own))[1] < alpha: found.add((i, j, tau))
    return found


links = {(0, 1, 1): 0.3, (1, 2, 2): 0.3, (0, 3, 1): -0.3, (3, 4, 1): 0.3, (5, 6, 2): 0.3, (6, 7, 1): -0.3}
truth = set(links) | {(i, i, 1) for i in range(8)}
rp = np.random.default_rng(606); acc = {"成对 Granger": [], "全变量条件 Granger": [], "简化 PCMCI": []}
for rep in range(20):
    X = sim_var(150, 8, links, rp)
    for nm, fn in [("成对 Granger", pair_granger), ("全变量条件 Granger", full_granger), ("简化 PCMCI", pcmci)]:
        fd = {l for l in fn(X) if l[0] != l[1]}; tr_ = set(links)
        acc[nm].append((len(fd & tr_) / len(tr_), len(fd - tr_)))
print("  8 个变量、6 条跨变量滞后链接、自回归 0.7、T=150、α=0.01，20 次模拟：")
for nm, v in acc.items():
    v = np.array(v); print(f"    {nm:<10}：召回率 {v[:, 0].mean():.3f}，平均假阳性链接数 {v[:, 1].mean():.2f}")

# ---------------------------------------------------------------
print("\n[9] 多交易所领先–滞后：B 滞后 A 300 ms，C 滞后 A 1 s；基本单位 100 ms，模拟 2 小时")
rl = np.random.default_rng(909); Tt = 2 * 3600 * 10
SIG, ETA = 3e-5, 2e-5                                       # 每 100 ms 有效价格的波动（日化约 2.8%）与微观结构噪声（0.2 bp）
p = np.cumsum(rl.standard_normal(Tt + 10) * SIG)
pA = p[10:] + ETA * rl.standard_normal(Tt); pB = p[7:-3] + ETA * rl.standard_normal(Tt); pC = p[:-10] + ETA * rl.standard_normal(Tt)


def prev_tick(px, prob, r):
    """稀疏成交：每个 tick 以概率 prob 成交；未成交时沿用上一笔价格。"""
    trade = r.random(len(px)) < prob; trade[0] = True
    idx = np.maximum.accumulate(np.where(trade, np.arange(len(px)), 0))
    return px[idx]


pC_async = prev_tick(p[10:] + ETA * rl.standard_normal(Tt), 0.05, rl)   # 不滞后，但平均每 2 秒才成交一次
for asy in [False, True]:
    pc = pC_async if asy else pC
    print(f"  {'C 不滞后、但成交稀疏（每个 tick 成交概率 5%，用最近成交价）' if asy else '同步报价、真实滞后'}：滞后阶数 L = ceil(1.5 s / Δ)")
    for dt in [1, 5, 10, 50, 300]:
        L = int(np.ceil(15 / dt)); rA = np.diff(pA[::dt]); rB = np.diff(pB[::dt]); rC = np.diff(pc[::dt])
        out = []
        for (nm1, u), (nm2, v) in [(("A", rA), ("B", rB)), (("B", rB), ("A", rA)), (("A", rA), ("C", rC)), (("C", rC), ("A", rA))]:
            LRv, Fv, pv, teh_ = granger(v, u, L=L)
            out.append(f"{nm1}→{nm2} {100 * (1 - np.exp(-2 * teh_)):5.1f}%{'*' if pv < 0.01 else ' '}")
        cc = np.corrcoef(rA, rB)[0, 1]
        print(f"    Δ = {dt * 0.1:4.1f} s，L = {L:2d}，{len(rA):5d} 个收益：" + "  ".join(out) + f"  同期 corr(A,B) = {cc:.3f}")
print("  （百分数 = 加入对方滞后后可多解释的方差比例 1 − RSS_f/RSS_r；* 表示 Granger 检验 p < 0.01）")
