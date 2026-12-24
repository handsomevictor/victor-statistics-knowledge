"""B07 集成学习 —— Bagging 的方差公式、随机森林（OOB、max_features 与树间相关）、AdaBoost（手写 vs scikit-learn）、
梯度提升（平方损失 / 对数损失，手写 vs scikit-learn）、学习率与早停、直方图梯度提升（LightGBM / XGBoost 的思路）。
运行：python B07_ensembles.py   （Python 3.13+，numpy、scikit-learn）
xgboost / lightgbm 未安装时用 scikit-learn 的 HistGradientBoostingClassifier 代表同一类算法。数据均为模拟，非真实数据。
"""
import time

import numpy as np
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.metrics import log_loss
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

rng = np.random.default_rng(107)


def make(n, p=10):
    """10 个特征，其中 5 个有用（含交互与非线性）。"""
    X = rng.normal(size=(n, p))
    f = 1.2 * X[:, 0] - X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + np.sin(2 * X[:, 4])
    return X, (f + 0.8 * rng.normal(size=n) > 0).astype(int)
X, y = make(600); Xt, yt = make(10_000)

# ---------- 1. 平均 B 个相关估计量的方差：ρσ² + (1 − ρ)σ²/B ----------
B, rho, s2 = 25, 0.4, 1.0
C = s2 * (rho * np.ones((B, B)) + (1 - rho) * np.eye(B))
Z = rng.multivariate_normal(np.zeros(B), C, 200_000)
print(f"[1] B = {B}, ρ = {rho}：模拟 Var(平均) = {Z.mean(1).var():.4f}   公式 ρσ² + (1−ρ)σ²/B = {rho * s2 + (1 - rho) * s2 / B:.4f}   B → ∞ 的下限 ρσ² = {rho * s2:.2f}")

# ---------- 2. 随机森林：max_features 控制树间相关；OOB 误差 ≈ 测试误差 ----------
print("[2] 随机森林（500 棵树）：")
for mf in [1, 3, 10]:
    rf = RandomForestClassifier(500, max_features=mf, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
    P = np.array([t.predict_proba(Xt[:2000])[:, 1] for t in rf.estimators_])
    r = np.corrcoef(P)[np.triu_indices(500, 1)].mean()
    print(f"    max_features = {mf:>2}{'（= bagging）' if mf == 10 else '':<10}：树间预测相关 ρ̄ = {r:.3f}   单棵树测试准确率 {np.mean([np.mean((p > .5) == yt[:2000]) for p in P[:50]]):.3f}   "
          f"森林测试准确率 {rf.score(Xt, yt):.3f}   OOB 准确率 {rf.oob_score_:.3f}")
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=500, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
print(f"    BaggingClassifier（深树）：测试 {bag.score(Xt, yt):.3f}   OOB {bag.oob_score_:.3f}   单棵深树 {DecisionTreeClassifier(random_state=0).fit(X, y).score(Xt, yt):.3f}")
print(f"    每个样本不在某个自助样本中的概率 (1 − 1/n)^n = {(1 - 1 / 600) ** 600:.4f} → e⁻¹ = {np.exp(-1):.4f}")


# ---------- 3. AdaBoost（离散，树桩）：手写 vs sklearn（SAMME，K = 2）----------
def adaboost(X, y, M):
    n = len(y); w = np.ones(n) / n; ys = 2 * y - 1; stumps = []
    for _ in range(M):
        st = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y, sample_weight=w)
        miss = st.predict(X) != y
        err = w[miss].sum() / w.sum()
        a = np.log((1 - err) / err)                                       # SAMME（K=2）：经典 AdaBoost 的 2 倍，不影响 sign
        w = w * np.exp(a * miss); w /= w.sum()
        stumps.append((a, st))
    return stumps
ada_mine = adaboost(X, y, 200)
F = sum(a * (2 * st.predict(Xt) - 1) for a, st in ada_mine)
ada_sk = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=0).fit(X, y)
print(f"[3] AdaBoost（200 个树桩）：手写与 sklearn 预测一致比例 {np.mean((F > 0) == ada_sk.predict(Xt)):.4f}   "
      f"估计量权重最大差 {np.abs(np.array([a for a, _ in ada_mine]) - ada_sk.estimator_weights_).max():.1e}   测试准确率 {np.mean((F > 0) == yt):.3f}")


# ---------- 4. 梯度提升（平方损失）：每一轮用树拟合残差 ----------
def gbr(x, yy, M, lr, depth):
    F0 = yy.mean(); Fx = np.full(len(yy), F0); trees = []
    for _ in range(M):
        t = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(x, yy - Fx)   # 负梯度 = 残差
        Fx += lr * t.predict(x); trees.append(t)
    return lambda z: F0 + lr * sum(t.predict(z) for t in trees)
xr = rng.uniform(0, 6, (300, 1)); yr = np.sin(xr[:, 0]) + 0.3 * rng.normal(size=300)
f_mine = gbr(xr, yr, 100, 0.1, 2)
sk = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=2, criterion="squared_error", random_state=0).fit(xr, yr)
g = np.linspace(0, 6, 500)[:, None]
print(f"[4] 梯度提升回归（100 轮，η = 0.1，深度 2）：手写与 sklearn 预测最大差 {np.abs(f_mine(g) - sk.predict(g)).max():.1e}")


# ---------- 5. 梯度提升（对数损失）：伪残差 y − p，叶值用牛顿步 Σr / Σp(1 − p) ----------
def gbc(X, y, M, lr, depth):
    F0 = np.log(y.mean() / (1 - y.mean())); Fx = np.full(len(y), F0); trees = []
    for _ in range(M):
        p = 1 / (1 + np.exp(-Fx)); r = y - p
        t = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X32 := X.astype(np.float32), r)   # 树结构：对伪残差做最小二乘（sklearn 内部用 float32）
        leaf = t.apply(X32); vals = np.zeros(t.tree_.node_count)
        for l in np.unique(leaf):                                             # 叶值：对数损失的一步牛顿更新
            m = leaf == l; vals[l] = r[m].sum() / (p[m] * (1 - p[m])).sum()
        Fx += lr * vals[leaf]; trees.append((t, vals))
    return lambda Z: F0 + lr * sum(v[t.apply(Z.astype(np.float32))] for t, v in trees)
f_mine = gbc(X, y, 100, 0.1, 3)
skc = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, criterion="squared_error", random_state=0).fit(X, y)
print(f"[5] 梯度提升分类（100 轮）：训练集上手写与 sklearn 决策函数最大差 {np.abs(f_mine(X) - skc.decision_function(X)).max():.1e}；"
      f"测试集预测类别一致比例 {np.mean((f_mine(Xt) > 0) == skc.predict(Xt)):.4f}（深处节点有在训练集上等价的并列分裂，sklearn 每棵树用不同的随机特征顺序打破并列）   测试准确率 {skc.score(Xt, yt):.3f}")

# ---------- 6. 学习率（收缩）与早停 ----------
print("[6] 梯度提升分类（深度 3）：测试对数损失最低点")
for lr in [1.0, 0.3, 0.1, 0.03]:
    m = GradientBoostingClassifier(n_estimators=1000, learning_rate=lr, max_depth=3, random_state=0).fit(X, y)
    L = np.array([log_loss(yt, p[:, 1]) for p in m.staged_predict_proba(Xt)])
    print(f"    η = {lr:<4}：最优轮数 {L.argmin() + 1:>4}   最低测试对数损失 {L.min():.4f}   第 1000 轮 {L[-1]:.4f}")
es = GradientBoostingClassifier(n_estimators=2000, learning_rate=0.1, max_depth=3, validation_fraction=0.2, n_iter_no_change=20, random_state=0).fit(X, y)
print(f"    早停（20% 验证集，20 轮无改进即停）：停在第 {es.n_estimators_} 轮，测试准确率 {es.score(Xt, yt):.3f}")

# ---------- 7. 方法比较 + 直方图梯度提升 ----------
Xb, yb = make(20_000)
res = {
    "单棵树（剪枝 α=0.005）": DecisionTreeClassifier(ccp_alpha=0.005, random_state=0),
    "Bagging（200 棵深树）": BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=0, n_jobs=-1),
    "随机森林（500 棵，mtry=3）": RandomForestClassifier(500, max_features=3, random_state=0, n_jobs=-1),
    "AdaBoost（400 树桩）": AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=400, random_state=0),
    "梯度提升（300 轮，η=0.1，深度 3）": GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=3, random_state=0),
}
print("[7] n = 600 训练，测试准确率：" + "   ".join(f"{k} {v.fit(X, y).score(Xt, yt):.3f}" for k, v in res.items()))
for name, mdl in [("GradientBoostingClassifier", GradientBoostingClassifier(n_estimators=300, max_depth=3, random_state=0)),
                  ("HistGradientBoostingClassifier", HistGradientBoostingClassifier(max_iter=300, max_depth=3, early_stopping=False, random_state=0))]:
    t0 = time.perf_counter(); mdl.fit(Xb, yb); t1 = time.perf_counter()
    print(f"    n = 20000：{name:<31} 训练 {t1 - t0:5.2f} 秒   测试准确率 {mdl.score(Xt, yt):.3f}")
