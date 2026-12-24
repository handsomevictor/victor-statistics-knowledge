"""B06 决策树 —— 不纯度（基尼、熵、误分率）、手写 CART（分类 / 回归）与 scikit-learn 对照、
代价复杂度剪枝（最弱链接）与交叉验证、树的不稳定性、轴平行划分的局限、基于不纯度的特征重要性的偏差。
运行：python B06_trees.py   （Python 3.13+，numpy、scikit-learn）
数据均为模拟，非真实数据。
"""
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

rng = np.random.default_rng(106)

# ---------- 1. 不纯度与信息增益：一个小例子 ----------
gini = lambda p: 1 - np.sum(p ** 2)
entropy = lambda p: -np.sum(p[p > 0] * np.log2(p[p > 0]))
miscls = lambda p: 1 - p.max()
parent, L, R = np.array([40, 40]), np.array([30, 10]), np.array([10, 30])        # 方案 A
L2, R2 = np.array([20, 40]), np.array([20, 0])                                    # 方案 B
for name, f in [("基尼", gini), ("熵（比特）", entropy), ("误分率", miscls)]:
    g = lambda l, r: f(parent / 80) - (l.sum() * f(l / l.sum()) + r.sum() * f(r / r.sum())) / 80
    print(f"[1] {name:<6}：父节点 {f(parent / 80):.4f}   方案 A (30/10 | 10/30) 增益 {g(L, R):.4f}   方案 B (20/40 | 20/0) 增益 {g(L2, R2):.4f}")


# ---------- 2. 手写 CART（分类：基尼；回归：平方误差）----------
def best_split(X, y, idx, crit, min_leaf):
    best = (0.0, None, None)
    n = len(idx)
    for j in range(X.shape[1]):
        o = idx[np.argsort(X[idx, j], kind="stable")]; xs = X[o, j]; ys = y[o]
        if crit == "gini":
            c1 = np.cumsum(ys); nl = np.arange(1, n + 1); c1r = c1[-1] - c1; nr = n - nl
            with np.errstate(invalid="ignore", divide="ignore"):
                il = 1 - (c1 / nl) ** 2 - (1 - c1 / nl) ** 2; ir = 1 - (c1r / nr) ** 2 - (1 - c1r / nr) ** 2
            parent_imp = 1 - (c1[-1] / n) ** 2 - (1 - c1[-1] / n) ** 2
            score = n * parent_imp - (nl * il + nr * np.nan_to_num(ir))          # 加权不纯度的下降
        else:
            s1 = np.cumsum(ys); s2 = np.cumsum(ys ** 2); nl = np.arange(1, n + 1); nr = n - nl
            sse_l = s2 - s1 ** 2 / nl
            with np.errstate(invalid="ignore", divide="ignore"):
                sse_r = (s2[-1] - s2) - (s1[-1] - s1) ** 2 / nr
            score = (s2[-1] - s1[-1] ** 2 / n) - (sse_l + np.nan_to_num(sse_r))
        ok = (nl >= min_leaf) & (nr >= min_leaf) & np.r_[xs[1:] > xs[:-1], False]
        if ok.any():
            k = np.argmax(np.where(ok, score, -np.inf))
            if score[k] > best[0] + 1e-12:
                best = (score[k], j, (xs[k] + xs[k + 1]) / 2)
    return best


def grow(X, y, idx, crit="gini", depth=0, max_depth=99, min_leaf=1):
    node = {"n": len(idx), "value": y[idx].mean(), "idx": idx}
    if depth < max_depth and len(idx) >= 2 * min_leaf:
        g, j, t = best_split(X, y, idx, crit, min_leaf)
        if j is not None:
            m = X[idx, j] <= t
            node.update(feat=j, thr=t, left=grow(X, y, idx[m], crit, depth + 1, max_depth, min_leaf), right=grow(X, y, idx[~m], crit, depth + 1, max_depth, min_leaf))
    return node


def predict(node, x):
    while "feat" in node:
        node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
    return node["value"]


def leaves(node):
    return 1 if "feat" not in node else leaves(node["left"]) + leaves(node["right"])


X = rng.normal(size=(400, 4)); y = ((X[:, 0] + 0.5 * X[:, 1] ** 2 - 0.5 + 0.6 * rng.normal(size=400)) > 0).astype(int)
Xt = rng.normal(size=(4000, 4)); yt = ((Xt[:, 0] + 0.5 * Xt[:, 1] ** 2 - 0.5 + 0.6 * rng.normal(size=4000)) > 0).astype(int)
for d in [2, 4, None]:
    mine = grow(X, y, np.arange(400), "gini", max_depth=d or 99)
    sk = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X, y)
    pm = np.array([predict(mine, x) for x in Xt])
    print(f"[2] 分类树 max_depth = {d}：手写叶子 {leaves(mine)} / sklearn {sk.get_n_leaves()}   测试集概率完全相同的比例 {np.mean(np.abs(pm - sk.predict_proba(Xt)[:, 1]) < 1e-12):.4f}   "
          f"训练准确率 {sk.score(X, y):.3f}   测试准确率 {sk.score(Xt, yt):.3f}" + ("（深树中有增益完全相同的候选分裂，sklearn 随机打乱特征顺序决定取哪个）" if d is None else ""))
xr = np.sort(rng.uniform(0, 6, 200)); yr = np.sin(xr) + rng.normal(0, 0.3, 200)
mine = grow(xr[:, None], yr, np.arange(200), "mse", max_depth=3)
sk = DecisionTreeRegressor(max_depth=3).fit(xr[:, None], yr)
grid = np.linspace(0, 6, 601)
print(f"    回归树 max_depth = 3：手写与 sklearn 预测最大差 {np.abs(np.array([predict(mine, [g]) for g in grid]) - sk.predict(grid[:, None])).max():.1e}，叶子 {leaves(mine)}")


# ---------- 3. 代价复杂度剪枝：最弱链接序列 vs sklearn ----------
def prune_path(root, N):
    """R(t) = n_t/N · Gini(t)（与 sklearn 相同）；每步剪掉 g(t) = (R(t) − R(T_t)) / (|T_t| − 1) 最小的内部节点。"""
    def R(t):
        p = t["value"]; return t["n"] / N * (1 - p ** 2 - (1 - p) ** 2)
    def stats(t):
        if "feat" not in t:
            return R(t), 1
        a, b = stats(t["left"]), stats(t["right"]); return a[0] + b[0], a[1] + b[1]
    alphas = [0.0]
    while "feat" in root:
        cand = []
        def walk(t):
            if "feat" in t:
                rt, nl = stats(t); cand.append(((R(t) - rt) / (nl - 1), t)); walk(t["left"]); walk(t["right"])
        walk(root)
        g = min(c[0] for c in cand)
        for gc, t in cand:                                                  # 同一 α 下所有并列的节点一起剪
            if gc <= g + 1e-12 and "feat" in t:
                for k in ["feat", "thr", "left", "right"]:
                    t.pop(k)
        alphas.append(max(g, alphas[-1]))
    return np.array(alphas)
full = grow(X, y, np.arange(400), "gini")
a_mine = prune_path(full, 400)
a_sk = DecisionTreeClassifier(random_state=0).fit(X, y).cost_complexity_pruning_path(X, y).ccp_alphas
print(f"[3] 剪枝序列长度：手写 {len(a_mine)} / sklearn {len(a_sk)}   α 最大差 {np.abs(np.unique(np.round(a_mine, 12)) - np.unique(np.round(a_sk, 12))).max():.1e}   "
      f"最大的 6 个 α：{np.round(a_sk[-6:], 4)}")

# ---------- 4. 用交叉验证选 α（含 1-SE 规则）----------
cv = []
for a in a_sk[:-1]:
    s = cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), X, y, cv=10)
    cv.append((a, s.mean(), s.std() / np.sqrt(10), DecisionTreeClassifier(ccp_alpha=a, random_state=0).fit(X, y).get_n_leaves()))
cv = np.array(cv); k = np.argmax(cv[:, 1]); k1 = np.max(np.where(cv[:, 1] >= cv[k, 1] - cv[k, 2])[0])
for name, i in [("CV 最优", k), ("1-SE 规则", k1)]:
    m = DecisionTreeClassifier(ccp_alpha=cv[i, 0], random_state=0).fit(X, y)
    print(f"[4] {name}：α = {cv[i, 0]:.4f}，叶子 {int(cv[i, 3])}，CV 准确率 {cv[i, 1]:.3f} ± {cv[i, 2]:.3f}，测试准确率 {m.score(Xt, yt):.3f}")
print(f"    不剪枝：叶子 {int(cv[0, 3])}，测试准确率 {DecisionTreeClassifier(random_state=0).fit(X, y).score(Xt, yt):.3f}")

# ---------- 5. 不稳定性：自助样本上的根节点分裂与预测方差 ----------
roots, preds_deep, preds_small = [], [], []
for b in range(200):
    i = rng.integers(0, 400, 400)
    deep = DecisionTreeClassifier(random_state=0).fit(X[i], y[i]); small = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X[i], y[i])
    roots.append((deep.tree_.feature[0], round(deep.tree_.threshold[0], 2)))
    preds_deep.append(deep.predict_proba(Xt[:500])[:, 1]); preds_small.append(small.predict_proba(Xt[:500])[:, 1])
feats = np.array([r[0] for r in roots]); th = np.array([r[1] for r in roots])
print(f"[5] 200 个自助样本：根节点特征 x₀ 占 {np.mean(feats == 0):.0%}、x₁ 占 {np.mean(feats == 1):.0%}；x₀ 的阈值范围 [{th[feats == 0].min():.2f}, {th[feats == 0].max():.2f}]")
print(f"    预测概率的平均方差：深树 {np.mean(np.var(preds_deep, 0)):.4f}   深度 2 {np.mean(np.var(preds_small, 0)):.4f}   "
      f"200 棵深树的平均（bagging）测试准确率 {np.mean((np.mean(preds_deep, 0) > 0.5) == yt[:500]):.3f} vs 单棵深树 {np.mean((preds_deep[0] > 0.5) == yt[:500]):.3f}")

# ---------- 6. 轴平行划分的局限：边界方向与所需叶子数 ----------
print("[6] 线性边界 x₁ cos θ + x₂ sin θ > 0（无噪声，n = 1000），深度 4 的树 / 逻辑回归 的测试准确率：")
for deg in [0, 15, 30, 45]:
    t = np.radians(deg); Xa = rng.uniform(-1, 1, (1000, 2)); ya = (Xa @ [np.cos(t), np.sin(t)] > 0).astype(int)
    Xb = rng.uniform(-1, 1, (5000, 2)); yb = (Xb @ [np.cos(t), np.sin(t)] > 0).astype(int)
    tr = DecisionTreeClassifier(max_depth=4).fit(Xa, ya); full_t = DecisionTreeClassifier().fit(Xa, ya)
    print(f"    θ = {deg:>2}°：树（深度 4）{tr.score(Xb, yb):.3f}   完全生长的树需要 {full_t.get_n_leaves():>3} 个叶子   逻辑回归 {LogisticRegression(C=1e4).fit(Xa, ya).score(Xb, yb):.3f}")

# ---------- 7. 不纯度特征重要性偏向「取值多」的特征 ----------
n = 1000
Z = np.c_[rng.integers(0, 2, n), rng.normal(size=n), rng.integers(0, 2, n)]      # 二值信号、连续噪声、二值噪声
yz = Z[:, 0].astype(int) ^ (rng.random(n) < 0.3).astype(int)
Za, Zb, ya_, yb_ = train_test_split(Z, yz, test_size=0.5, random_state=0)
m = DecisionTreeClassifier(min_samples_leaf=5, random_state=0).fit(Za, ya_)
pi = permutation_importance(m, Zb, yb_, n_repeats=30, random_state=0).importances_mean
print(f"[7] 不纯度重要性（MDI）：信号 {m.feature_importances_[0]:.3f}  连续噪声 {m.feature_importances_[1]:.3f}  二值噪声 {m.feature_importances_[2]:.3f}   "
      f"测试集置换重要性：{pi[0]:.3f} / {pi[1]:.3f} / {pi[2]:.3f}")
