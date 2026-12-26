"""F07 异质处理效应与策略学习：S / T / X / R / DR 元学习器、因果树与因果森林（手写）、BLP / GATES、Qini 曲线、
双稳健策略价值与经验福利最大化、预算约束下的分配。

运行：python F07_heterogeneous_effects.py   （Python 3.13+，numpy、scipy、scikit-learn）
场景：交易所给用户发放手续费返还（处理 T），结局 Y 为该用户随后 30 天给交易所带来的净收入（已扣除返还成本，单位任意）；
协变量 x 为标准化的历史交易量（对数）。所有数据均为模拟，参数只是量级假设。
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import integrate, optimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(7)
sig = lambda z: 1 / (1 + np.exp(-z))
mu0 = lambda x: 1 + 0.8 * x + 0.8 * np.sin(2 * x)          # 不发返还时的净收入：随交易量上升，带非线性
tau = lambda x, h=1.0: 0.2 + h * (0.9 - 0.3 * x ** 2)      # CATE：中等用户为正，极小和极大用户为负；x~U(-3,3) 时 ATE 恒为 0.2


def sim(n, p=0.5, h=1.0, g=0.0, sd=1.0, r=rng):
    """x ~ U(-3,3)；倾向 e(x) = σ(logit p + g·x)；g = 0 即随机实验。"""
    x = r.uniform(-3, 3, n)
    e = sig(np.log(p / (1 - p)) + g * x)
    t = (r.random(n) < e).astype(float)
    y = mu0(x) + t * tau(x, h) + sd * r.standard_normal(n)
    return x, t, y, e


def RF(x, y, w=None, leaf=10, B=40):
    m = RandomForestRegressor(n_estimators=B, min_samples_leaf=leaf, max_samples=0.5, random_state=int(rng.integers(1 << 30)), n_jobs=1)
    m.fit(np.asarray(x).reshape(len(y), -1), y, sample_weight=None if w is None else w / np.mean(w))   # 权重归一到均值 1
    return lambda z: m.predict(np.asarray(z).reshape(len(z), -1))


def tau_pos_gain(h=1.0):
    """E[τ(X)·1{τ(X)>0}]，X ~ U(-3,3)：最优策略相对「都不发」的增益。"""
    c = min(3.0, np.sqrt((0.2 + 0.9 * h) / (0.3 * h))) if h > 0 else 3.0
    return ((0.2 + 0.9 * h) * 2 * c - 0.1 * h * 2 * c ** 3) / 6, c


# ---------------------------------------------------------------- [1]
print("[1] 直觉：随机实验中的平均效应与分人群效应（n = 20000，一半用户收到返还）")
x, t, y, _ = sim(20000)
d = y[t == 1].mean() - y[t == 0].mean(); se = np.sqrt(y[t == 1].var(ddof=1) / (t == 1).sum() + y[t == 0].var(ddof=1) / (t == 0).sum())
print(f"    ATE 估计 {d:.3f} ± {1.96 * se:.3f}（真值 0.2）")
for nm, lo, hi in [("小户 x<-1.5", -3, -1.5), ("中户 |x|≤1.5", -1.5, 1.5), ("大户 x>1.5", 1.5, 3)]:
    m = (x >= lo) & (x < hi)
    dd = y[m & (t == 1)].mean() - y[m & (t == 0)].mean()
    tv = integrate.quad(lambda u: tau(u), lo, hi)[0] / (hi - lo)
    print(f"    {nm}：差值 {dd:+.3f}，真实组内 CATE {tv:+.3f}")
g, c = tau_pos_gain(1.0)
print(f"    τ(x) > 0 ⇔ |x| < {c:.3f}，占用户 {c / 3:.3f}；只给这些人发：每用户增益 {g:.3f}；全发：0.200")

# ---------------------------------------------------------------- [2]
print("\n[2] 五种元学习器（基学习器：随机森林，min_samples_leaf=10；R / DR 第二阶段 leaf=40）；PEHE = √mean(τ̂−τ)²，5 次重复")
grid = np.linspace(-3, 3, 121)


def learners(x, t, y, grid, r=rng):
    out = {}
    S = RF(np.column_stack([x, t]), y)
    out["S"] = S(np.column_stack([grid, np.ones_like(grid)])) - S(np.column_stack([grid, np.zeros_like(grid)]))
    f1, f0 = RF(x[t == 1], y[t == 1]), RF(x[t == 0], y[t == 0])
    out["T"] = f1(grid) - f0(grid)
    p = t.mean()
    t1 = RF(x[t == 1], y[t == 1] - f0(x[t == 1])); t0 = RF(x[t == 0], f1(x[t == 0]) - y[t == 0])
    out["X"] = p * t0(grid) + (1 - p) * t1(grid)                      # g(x) = ê = p
    n = len(y); fold = r.permutation(n) % 2
    mh, m1h, m0h, eh = (np.zeros(n) for _ in range(4))
    for k in range(2):                                                # 两折交叉拟合
        tr, te = fold != k, fold == k
        mh[te] = RF(x[tr], y[tr])(x[te]); eh[te] = t[tr].mean()
        m1h[te] = RF(x[tr & (t == 1)], y[tr & (t == 1)])(x[te]); m0h[te] = RF(x[tr & (t == 0)], y[tr & (t == 0)])(x[te])
    rr = t - eh
    out["R"] = RF(x, (y - mh) / rr, w=rr ** 2, leaf=40)(grid)         # R 损失 = 以 (T−ê)² 为权的回归
    phi = m1h - m0h + t * (y - m1h) / eh - (1 - t) * (y - m0h) / (1 - eh)
    out["DR"] = RF(x, phi, leaf=40)(grid)
    return out


for p in [0.5, 0.1]:
    acc = {k: [] for k in ["S", "T", "X", "R", "DR"]}; spread = {k: [] for k in acc}
    for _ in range(5):
        o = learners(*sim(1000, p)[:3], grid)
        for k in acc:
            acc[k].append(np.sqrt(np.mean((o[k] - tau(grid)) ** 2))); spread[k].append(np.std(o[k]))
    print(f"    处理组比例 {p}：PEHE " + "，".join(f"{k} {np.mean(v):.3f}" for k, v in acc.items()))
    print(f"                    τ̂(x) 的标准差（真值 {np.std(tau(grid)):.3f}）：" + "，".join(f"{k} {np.mean(v):.3f}" for k, v in spread.items()))

# ---------------------------------------------------------------- [3]
print("\n[3] 算例 1：R 学习器（常数 τ）= 残差对残差回归")
T6 = np.array([1, 0, 1, 0, 1, 0.]); e6 = np.array([0.8, 0.6, 0.5, 0.5, 0.2, 0.3]); Y6 = np.array([5.0, 3.0, 4.0, 2.5, 2.0, 1.0]); m6 = np.array([4.0, 3.5, 3.0, 3.0, 1.0, 1.5])
r6, yt6 = T6 - e6, Y6 - m6
print(f"    T−ê = {r6}，Y−m̂ = {yt6}")
print(f"    τ̂ = Σ(T−ê)(Y−m̂) / Σ(T−ê)² = {np.sum(r6 * yt6):.3f} / {np.sum(r6 ** 2):.3f} = {np.sum(r6 * yt6) / np.sum(r6 ** 2):.4f}")
print(f"    数值最小化 R 损失：{optimize.minimize_scalar(lambda a: np.mean((yt6 - a * r6) ** 2)).x:.4f}")
# Robinson 分解：E[Y − m(X) | X, T] = (T − e(X)) τ(X)
x0 = 1.0; e0 = sig(0.8 * x0); xx = np.full(400000, x0); tt = (rng.random(400000) < e0).astype(float)
yy = mu0(xx) + tt * tau(xx) + rng.standard_normal(400000); m0 = mu0(x0) + e0 * tau(x0)
print(f"    Robinson 分解（x = 1，e = {e0:.3f}）：m(x) = μ0 + e·τ = {m0:.4f}；"
      f"E[Y−m | T=1] = {np.mean(yy[tt == 1] - m0):.4f}（理论 (1−e)τ = {(1 - e0) * tau(x0):.4f}），"
      f"E[Y−m | T=0] = {np.mean(yy[tt == 0] - m0):.4f}（理论 −eτ = {-e0 * tau(x0):.4f}）")
# 混杂下的 R 学习器，以及存在未观测混杂 U 时的失败
for nm, gU in [("可观测混杂 g = 1", 0.0), ("另有未观测混杂 U", 1.0)]:
    n = 4000; x = rng.uniform(-3, 3, n); U = rng.standard_normal(n)
    t = (rng.random(n) < sig(1.0 * x + gU * 1.5 * U)).astype(float)
    y = mu0(x) + t * tau(x) + gU * 1.0 * U + rng.standard_normal(n)
    fold = rng.permutation(n) % 2; mh = np.zeros(n); eh = np.zeros(n)
    for k in range(2):
        tr, te = fold != k, fold == k
        mh[te] = RF(x[tr], y[tr], leaf=20)(x[te])
        eh[te] = np.clip(LogisticRegression().fit(x[tr, None], t[tr]).predict_proba(x[te, None])[:, 1], 0.02, 0.98)
    rr = t - eh
    tR = RF(x, (y - mh) / rr, w=rr ** 2, leaf=60)(grid)
    naive = RF(x[t == 1], y[t == 1], leaf=20)(grid) - RF(x[t == 0], y[t == 0], leaf=20)(grid)
    print(f"    {nm}：R 学习器 PEHE {np.sqrt(np.mean((tR - tau(grid)) ** 2)):.3f}，平均偏差 {np.mean(tR - tau(grid)):+.3f}；"
          f"T 学习器 PEHE {np.sqrt(np.mean((naive - tau(grid)) ** 2)):.3f}，平均偏差 {np.mean(naive - tau(grid)):+.3f}")

# ---------------------------------------------------------------- [4]
print("\n[4] 算例 2：DR 伪结局；双稳健性与重叠")
T4 = np.array([1, 0, 1, 0.]); Y4 = np.array([3.0, 2.0, 1.0, 1.5]); e4 = np.array([0.8, 0.4, 0.25, 0.5])
m14 = np.array([2.5, 2.8, 1.5, 2.0]); m04 = np.array([2.0, 2.2, 1.2, 1.0])
phi4 = m14 - m04 + T4 * (Y4 - m14) / e4 - (1 - T4) * (Y4 - m04) / (1 - e4)
print(f"    φ = {phi4}，平均（= AIPW 的 ATE 估计）{phi4.mean():.4f}")
n = 200000; x, t, y, e = sim(n, 0.5, 1.0, g=1.0)
cases = {"μ̂ 对、ê 对": (mu0(x), mu0(x) + tau(x), e), "μ̂ 错（取常数）、ê 对": (np.full(n, 1.0), np.full(n, 1.5), e),
         "μ̂ 对、ê 错（取 0.5）": (mu0(x), mu0(x) + tau(x), np.full(n, 0.5)), "都错": (np.full(n, 1.0), np.full(n, 1.5), np.full(n, 0.5))}
for nm, (a0, a1, ee) in cases.items():
    ph = a1 - a0 + t * (y - a1) / ee - (1 - t) * (y - a0) / (1 - ee)
    bins = np.digitize(x, np.linspace(-3, 3, 7)) - 1
    err = [ph[bins == b].mean() - tau(x[bins == b]).mean() for b in range(6)]
    print(f"    {nm}：E[φ] − ATE = {ph.mean() - 0.2:+.4f}；分箱最大偏差 {np.max(np.abs(err)):.3f}；φ 的标准差 {ph.std():.2f}")
for gg in [0.0, 1.0, 2.0, 3.0]:
    x, t, y, e = sim(n, 0.5, 1.0, g=gg)
    ph = tau(x) + t * (y - mu0(x) - tau(x)) / e - (1 - t) * (y - mu0(x)) / (1 - e)
    print(f"    倾向斜率 g = {gg}：e(x) 取值 [{e.min():.3f}, {e.max():.3f}]，φ 的标准差 {ph.std():.2f}（理论 {np.sqrt(np.mean(1 / e + 1 / (1 - e)) + tau(x).var()):.2f}）")

# ---------------------------------------------------------------- [5]
print("\n[5] 因果树（手写）：诚实 vs 自适应；因果森林")


def ct_grow(X, t, y, idx, depth, max_depth, min_leaf):
    """分裂准则：Σ_叶 n_ℓ (τ̂_ℓ² − 2 V̂_ℓ)，V̂ = s1²/n1 + s0²/n0。"""
    node = {"leaf": True}
    if depth >= max_depth or len(idx) < 4 * min_leaf:
        return node
    best = (-np.inf, None, None)
    for j in range(X.shape[1]):
        o = idx[np.argsort(X[idx, j], kind="stable")]
        xs, tt, yy = X[o, j], t[o], y[o]
        cs = lambda v: np.concatenate([[0.0], np.cumsum(v)])
        n1, n0, s1, s0, q1, q0 = cs(tt), cs(1 - tt), cs(tt * yy), cs((1 - tt) * yy), cs(tt * yy * yy), cs((1 - tt) * yy * yy)

        def part(a1, a0, b1, b0, c1, c0):
            with np.errstate(divide="ignore", invalid="ignore"):
                m1, m0 = b1 / a1, b0 / a0
                v = (c1 - b1 * m1) / (a1 - 1) / a1 + (c0 - b0 * m0) / (a0 - 1) / a0
                return (a1 + a0) * ((m1 - m0) ** 2 - 2 * v)
        k = np.arange(1, len(o))
        L = part(n1[k], n0[k], s1[k], s0[k], q1[k], q0[k])
        R = part(n1[-1] - n1[k], n0[-1] - n0[k], s1[-1] - s1[k], s0[-1] - s0[k], q1[-1] - q1[k], q0[-1] - q0[k])
        ok = (n1[k] >= min_leaf) & (n0[k] >= min_leaf) & (n1[-1] - n1[k] >= min_leaf) & (n0[-1] - n0[k] >= min_leaf) & (xs[k - 1] < xs[k])
        if ok.any():
            crit = np.where(ok, L + R, -np.inf); b = int(np.argmax(crit))
            if crit[b] > best[0]:
                best = (crit[b], j, (xs[b] + xs[b + 1]) / 2)
    if best[1] is None:
        return node
    j, thr = best[1], best[2]
    return {"leaf": False, "j": j, "thr": thr,
            "l": ct_grow(X, t, y, idx[X[idx, j] <= thr], depth + 1, max_depth, min_leaf),
            "r": ct_grow(X, t, y, idx[X[idx, j] > thr], depth + 1, max_depth, min_leaf)}


def ct_leaf(node, X):
    """返回每行所在叶的编号（按先序遍历给叶编号）。"""
    ids = np.zeros(len(X), int); cnt = [0]

    def rec(nd, m):
        if nd["leaf"]:
            ids[m] = cnt[0]; cnt[0] += 1; return
        rec(nd["l"], m & (X[:, nd["j"]] <= nd["thr"])); rec(nd["r"], m & (X[:, nd["j"]] > nd["thr"]))
    rec(node, np.ones(len(X), bool))
    return ids, cnt[0]


def leaf_est(ids, K, t, y):
    out = []
    for k in range(K):
        a, b = y[(ids == k) & (t == 1)], y[(ids == k) & (t == 0)]
        out.append((a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))) if len(a) > 1 and len(b) > 1 else (np.nan, np.nan))
    return np.array(out)


G2 = np.column_stack([g.ravel() for g in np.meshgrid((np.arange(100) + 0.5) / 100, (np.arange(100) + 0.5) / 100)])
tau2 = lambda X, kind: 0.2 + (1.0 * ((X[:, 0] > 0.5) & (X[:, 1] < 0.5)) if kind == "rect" else np.zeros(len(X)))
for kind in ["const", "rect"]:
    cov = {"自适应": [], "诚实": []}; spreadL = {"自适应": [], "诚实": []}
    for rep in range(100):
        n = 2000; X = rng.random((n, 2)); t = (rng.random(n) < 0.5).astype(float)
        y = 1 + 2 * X[:, 0] + t * tau2(X, kind) + rng.standard_normal(n)
        half = rng.permutation(n) < n // 2
        for nm, (Ig, Je) in {"自适应": (np.arange(n), np.arange(n)), "诚实": (np.where(half)[0], np.where(~half)[0])}.items():
            tree = ct_grow(X[Ig], t[Ig], y[Ig], np.arange(len(Ig)), 0, 3, 25)
            ids, K = ct_leaf(tree, X[Je]); est = leaf_est(ids, K, t[Je], y[Je])
            gid, _ = ct_leaf(tree, G2); tv = np.array([tau2(G2[gid == k], kind).mean() for k in range(K)])
            ok = ~np.isnan(est[:, 0])
            cov[nm] += list(np.abs(est[ok, 0] - tv[ok]) <= 1.96 * est[ok, 1]); spreadL[nm] += list(est[ok, 0] - tv[ok])
    print(f"    τ = {'常数 0.2' if kind == 'const' else '0.2 + 1·1{x1>0.5, x2<0.5}'}（深度 3，100 次重复）：覆盖率 自适应 {np.mean(cov['自适应']):.3f}，诚实 {np.mean(cov['诚实']):.3f}；"
          f"叶估计误差的标准差 自适应 {np.std(spreadL['自适应']):.3f}，诚实 {np.std(spreadL['诚实']):.3f}")


def cforest(x, t, y, xq, B, min_leaf, r=rng):
    """一维因果森林：子样本一半用于分裂、一半用于估计；GRF 式权重 α_i(x) + 局部矩方程。"""
    n = len(y); eh = t.mean()
    fold = r.permutation(n) % 2; mh = np.zeros(n)
    for k in range(2):
        mh[fold == k] = RF(x[fold != k], y[fold != k], leaf=20)(x[fold == k])
    alpha = np.zeros((len(xq), n)); X1 = x[:, None]; Q = xq[:, None]; first = None
    for b in range(B):
        sub = r.choice(n, n // 2, replace=False); I, J = sub[: n // 4], sub[n // 4:]
        tree = ct_grow(X1[I], t[I], y[I], np.arange(len(I)), 0, 50, min_leaf)
        idJ, K = ct_leaf(tree, X1[J]); idQ, _ = ct_leaf(tree, Q)
        cnt = np.bincount(idJ, minlength=K)
        for k in np.unique(idQ):
            if cnt[k]:
                alpha[np.ix_(idQ == k, J[idJ == k])] += 1.0 / cnt[k]
        if b == 0:
            first = leaf_est(idJ, K, t[J], y[J])[idQ, 0]
    alpha /= B
    rr, yt = t - eh, y - mh
    return (alpha @ (rr * yt)) / (alpha @ (rr * rr)), first, alpha


x, t, y, _ = sim(2000, 0.5)
for B in [1, 10, 100]:
    est, first, al = cforest(x, t, y, grid, B, 30)
    print(f"    因果森林 B = {B:>3}：PEHE {np.sqrt(np.mean((est - tau(grid)) ** 2)):.3f}（第一棵树单独 {np.sqrt(np.nanmean((first - tau(grid)) ** 2)):.3f}）；权重之和 {al.sum(1).min():.3f}–{al.sum(1).max():.3f}")

# ---------------------------------------------------------------- [6]
print("\n[6] 异质性的检验：BLP 与 GATES（辅助样本 2000 训练得分，主样本 4000 做推断，p = 0.5 已知）")


def blp_gates(S, x, t, y, mh, p=0.5):
    H = (y - mh) * (t - p) / (p * (1 - p))                             # E[H | X] = τ(X)，对任何 mh 成立
    Z = np.column_stack([np.ones_like(S), S - S.mean()])
    beta = np.linalg.lstsq(Z, H, rcond=None)[0]; res = H - Z @ beta
    ZtZi = np.linalg.inv(Z.T @ Z); V = ZtZi @ (Z.T * res ** 2) @ Z @ ZtZi      # HC0 稳健协方差
    q = np.quantile(S, [0.2, 0.4, 0.6, 0.8]); grp = np.searchsorted(q, S)
    gates = [(H[grp == k].mean(), H[grp == k].std(ddof=1) / np.sqrt((grp == k).sum())) for k in range(5)]
    return beta, np.sqrt(np.diag(V)), gates


xa, ta, ya, _ = sim(2000, 0.5); xm, tm, ym, _ = sim(4000, 0.5)
f1, f0, fm = RF(xa[ta == 1], ya[ta == 1], leaf=20), RF(xa[ta == 0], ya[ta == 0], leaf=20), RF(xa, ya, leaf=20)
print(f"    主样本 ATE 的差值估计 {ym[tm == 1].mean() - ym[tm == 0].mean():.3f}（总体真值 0.2）")
for nm, S in {"真值 τ(x)": tau(xm), "T 学习器（随机森林）": f1(xm) - f0(xm), "纯噪声得分": rng.standard_normal(4000)}.items():
    beta, se, gates = blp_gates(S, xm, tm, ym, fm(xm))
    print(f"    {nm}：β1 = {beta[0]:.3f} ± {1.96 * se[0]:.3f}（ATE），β2 = {beta[1]:.3f}（SE {se[1]:.3f}，t = {beta[1] / se[1]:.2f}）；"
          "GATES = " + ", ".join(f"{g:+.2f}" for g, _ in gates))

# 失败情形：没有异质性（h = 0），得分在同一份数据上训练再检验
t_in, t_out = [], []
for _ in range(20):
    x, t, y, _ = sim(2000, 0.5, h=0.0); x2, t2, y2, _ = sim(2000, 0.5, h=0.0)
    g1, g0, gm = RF(x[t == 1], y[t == 1], leaf=5), RF(x[t == 0], y[t == 0], leaf=5), RF(x, y, leaf=5)
    b, s_, _ = blp_gates(g1(x) - g0(x), x, t, y, gm(x)); t_in.append(b[1] / s_[1])
    b, s_, _ = blp_gates(g1(x2) - g0(x2), x2, t2, y2, gm(x2)); t_out.append(b[1] / s_[1])
print(f"    h = 0（无异质性），20 次：同一样本：t 中位数 {np.median(t_in):.2f}、|t|>1.96 的比例 {np.mean(np.abs(t_in) > 1.96):.2f}；"
      f"独立样本：中位数 {np.median(t_out):.2f}、比例 {np.mean(np.abs(t_out) > 1.96):.2f}")

# ---------------------------------------------------------------- [7]
print("\n[7] 算例 3：Qini 曲线（8 个测试用户，按得分降序）")
s8 = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]); t8 = np.array([1, 0, 1, 1, 0, 0, 1, 0.]); y8 = np.array([3, 1, 2, 2, 2, 1, 0, 1.])


def qini(score, t, y):
    o = np.argsort(-score, kind="stable"); tt, yy = t[o], y[o]
    NT, NC, YT, YC = np.cumsum(tt), np.cumsum(1 - tt), np.cumsum(tt * yy), np.cumsum((1 - tt) * yy)
    with np.errstate(divide="ignore", invalid="ignore"):
        Q = np.where(NC > 0, YT - YC * NT / NC, YT)
    return np.concatenate([[0.0], Q])


Q8 = qini(s8, t8, y8)
fr8 = np.arange(9) / 8
print(f"    Q(k), k = 0..8：{np.round(Q8, 4)}；随机排序的终点 Q(8) = {Q8[-1]:.3f}")
print(f"    每用户 Qini 曲线 Q(k)/8 与随机线之间的面积（Qini 系数）= {np.trapezoid(Q8 / 8 - fr8 * Q8[-1] / 8, fr8):.4f}")
xa, ta, ya, _ = sim(2000, 0.5); xm, tm, ym, _ = sim(4000, 0.5)
f1, f0 = RF(xa[ta == 1], ya[ta == 1], leaf=20), RF(xa[ta == 0], ya[ta == 0], leaf=20)
for nm, S in {"真值 τ(x)": tau(xm), "T 学习器": f1(xm) - f0(xm), "随机得分": rng.random(4000)}.items():
    Q = qini(S, tm, ym) / len(ym); fr = np.arange(len(Q)) / (len(Q) - 1)
    coef = np.trapezoid(Q - fr * Q[-1], fr)
    print(f"    {nm}：Qini 系数 {coef:.4f}；曲线峰值 {Q.max():.3f}，出现在前 {fr[np.argmax(Q)]:.2f} 的用户")

# ---------------------------------------------------------------- [8]
print("\n[8] 策略学习：双稳健策略价值、经验福利最大化（区间策略 π(x) = 1{a ≤ x ≤ b}）")


def binned_mu(x, y, nb=20):
    e = np.linspace(-3, 3, nb + 1); b = np.clip(np.digitize(x, e) - 1, 0, nb - 1)
    mean = np.array([y[b == k].mean() if (b == k).any() else y.mean() for k in range(nb)])
    return lambda z: mean[np.clip(np.digitize(z, e) - 1, 0, nb - 1)]


def scores(x, t, y, p=0.5, r=rng):
    n = len(y); fold = r.permutation(n) % 2; m1, m0 = np.zeros(n), np.zeros(n)
    for k in range(2):
        tr, te = fold != k, fold == k
        m1[te] = binned_mu(x[tr & (t == 1)], y[tr & (t == 1)])(x[te]); m0[te] = binned_mu(x[tr & (t == 0)], y[tr & (t == 0)])(x[te])
    ipw = t * y / p - (1 - t) * y / (1 - p)
    dr = m1 - m0 + t * (y - m1) / p - (1 - t) * (y - m0) / (1 - p)
    return ipw, dr


def ewm_interval(x, s):
    """最大化 Σ_{a≤x_i≤b} s_i：按 x 排序后的最大子段和（Kadane）。"""
    o = np.argsort(x); v = s[o]; best, cur, bs, be, st = -np.inf, 0.0, 0, -1, 0
    for i, z in enumerate(v):
        if cur <= 0:
            cur, st = z, i
        else:
            cur += z
        if cur > best:
            best, bs, be = cur, st, i
    return (x[o][bs], x[o][be], best / len(x)) if best > 0 else (0.0, 0.0, 0.0)


true_gain = lambda a, b, h=1.0: ((0.2 + 0.9 * h) * (b - a) - 0.1 * h * (b ** 3 - a ** 3)) / 6
opt, cstar = tau_pos_gain()
pol = lambda z: (np.abs(z) < 1.5).astype(float)                       # 一个固定策略：只给 |x|<1.5 的用户
vI, vD = [], []
for _ in range(300):
    x, t, y, _ = sim(1000, 0.5); ipw, dr = scores(x, t, y)
    vI.append(np.mean(pol(x) * ipw)); vD.append(np.mean(pol(x) * dr))
print(f"    固定策略 1{{|x|<1.5}} 的增益：真值 {true_gain(-1.5, 1.5):.4f}；300 次模拟（n=1000）IPW 均值 {np.mean(vI):.4f}、标准差 {np.std(vI):.4f}；DR 均值 {np.mean(vD):.4f}、标准差 {np.std(vD):.4f}")
print(f"    最优策略：|x| < {cstar:.3f}，增益 {opt:.4f}")
for n in [250, 1000, 4000]:
    reg = {"IPW": [], "DR": []}; opti = []
    for _ in range(40):
        x, t, y, _ = sim(n, 0.5); ipw, dr = scores(x, t, y)
        for nm, s in [("IPW", ipw), ("DR", dr)]:
            a, b, v_in = ewm_interval(x, s); reg[nm].append(opt - true_gain(a, b))
            if nm == "DR":
                opti.append(v_in - true_gain(a, b))
    print(f"    n = {n:>4}：遗憾（40 次）IPW {np.mean(reg['IPW']):.4f}，DR {np.mean(reg['DR']):.4f}；DR 乐观偏差 {np.mean(opti):+.4f}")

# ---------------------------------------------------------------- [9]
print("\n[9] 算例 4：预算约束下的分配（分数背包）")
N5 = np.array([20, 30, 25, 15, 10.]); tau5 = np.array([0.9, 1.2, 0.5, 2.0, -0.3]); c5 = np.array([1.0, 2.0, 0.5, 4.0, 1.0]); Bud = 60.0
o = np.argsort(-tau5 / c5); left = Bud; val = 0.0
for k in o:
    if tau5[k] <= 0 or left <= 0:
        continue
    take = min(N5[k], left / c5[k]); val += take * tau5[k]; left -= take * c5[k]
    print(f"    细分 {'ABCDE'[k]}：τ/c = {tau5[k] / c5[k]:.2f}，发 {take:.2f} 人，花费 {take * c5[k]:.2f}，增益 {take * tau5[k]:.2f}")
lp = optimize.linprog(-tau5, A_ub=[c5], b_ub=[Bud], bounds=list(zip(np.zeros(5), N5)))
print(f"    贪心总增益 {val:.3f}；线性规划（scipy linprog）{-lp.fun:.3f}；按 τ 从大到小发：先给 D 全部 15 人花光 60，增益 {15 * 2.0:.1f}")
cost = lambda x: 0.2 * np.exp(0.6 * (x + 3))                    # 返还金额与交易量成正比；x 是对数交易量
xa, ta, ya, _ = sim(3000, 0.5); xp = rng.uniform(-3, 3, 20000)
f1, f0 = RF(xa[ta == 1], ya[ta == 1], leaf=20), RF(xa[ta == 0], ya[ta == 0], leaf=20); th = f1(xp) - f0(xp)
for frac in [0.1, 0.3]:
    Bp = frac * cost(xp).sum()
    out = []
    for key in [tau(xp) / cost(xp), th / cost(xp), th]:
        o = np.argsort(-key); cc = np.cumsum(cost(xp)[o]); sel = o[(cc <= Bp) & (key[o] > 0)]
        out.append(tau(xp)[sel].sum() / len(xp))
    print(f"    预算 = 全发成本的 {frac:.0%}：增益 按真 τ/c {out[0]:.4f}，按估计 τ̂/c {out[1]:.4f}，只按 τ̂ 排序 {out[2]:.4f}")
