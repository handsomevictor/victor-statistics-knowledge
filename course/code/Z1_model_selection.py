"""Z1 模型选择总览 —— 在 5 类典型数据上用 5 折交叉验证比较 7 种模型（没有免费的午餐），
并考察学习曲线：线性模型被偏差卡住，两种灵活模型的排名随样本量交换；最后用 numpy 验证 OLS 超额风险公式。
结果写入 Z1_benchmark.json 供网页热力图使用。
运行：python Z1_model_selection.py   （Python 3.13+，numpy、scikit-learn）
数据：sklearn 自带的 digits 与 make_friedman1 / make_moons；其余为模拟数据。
"""
import json, os, pathlib, time
os.environ.setdefault("OMP_NUM_THREADS", "1")                                   # HistGradientBoosting 在小数据上多线程反而慢很多（线程争用）
import numpy as np
from sklearn.datasets import load_digits, make_friedman1, make_moons
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

rng = np.random.default_rng(201)
# ---------- 数据集 ----------
def lin_small():                                                                  # 小样本、线性关系、噪声大
    X = rng.normal(size=(100, 10)); return X, X @ np.r_[1.0, -0.8, 0.6, 0.4, -0.3, np.zeros(5)] + 1.0 * rng.normal(size=100)
def sparse_hd():                                                                  # p ≫ n：1 000 个特征只有 10 个有用
    X = rng.normal(size=(200, 1000)); b = np.zeros(1000); b[:10] = 1.0; return X, X @ b + rng.normal(size=200)
def friedman():                                                                   # 表格、非线性 + 交互：y = 10 sin(π x1 x2) + 20 (x3 − 0.5)² + 10 x4 + 5 x5 + ε
    return make_friedman1(2000, n_features=10, noise=1.0, random_state=0)
def moons():
    return make_moons(1000, noise=0.3, random_state=0)
def digits():
    D = load_digits(); return D.data / 16.0, D.target
DATA = [("小样本线性（n=100, p=10）", lin_small, "reg"), ("高维稀疏（n=200, p=1000）", sparse_hd, "reg"),
        ("表格非线性（Friedman, n=2000）", friedman, "reg"), ("二维分类（moons, n=1000）", moons, "clf"), ("图像（digits 8×8, n=1797）", digits, "clf")]
sc = lambda m: make_pipeline(StandardScaler(), m)
MODELS = {
    "线性 / 逻辑回归": (lambda: LinearRegression(), lambda: sc(LogisticRegression(max_iter=2000))),
    "Lasso / L1 逻辑": (lambda: LassoCV(cv=5, random_state=0), lambda: sc(LogisticRegressionCV(Cs=8, l1_ratios=(1.0,), solver="saga", tol=1e-3, max_iter=3000, cv=3))),
    "k 近邻": (lambda: sc(KNeighborsRegressor(n_neighbors=10)), lambda: sc(KNeighborsClassifier(n_neighbors=10))),
    "RBF 核 SVM": (lambda: sc(SVR(C=10)), lambda: sc(SVC(C=10))),
    "随机森林": (lambda: RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=0), lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)),
    "梯度提升": (lambda: HistGradientBoostingRegressor(random_state=0), lambda: HistGradientBoostingClassifier(random_state=0)),
    "神经网络（MLP）": (lambda: sc(MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=2000, early_stopping=True, random_state=0)),
                      lambda: sc(MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=2000, early_stopping=True, random_state=0))),
}
print("[1] 5 折交叉验证（回归：R²；分类：准确率）")
res = {}
for dname, gen, kind in DATA:
    X, y = gen(); cv = KFold(5, shuffle=True, random_state=0) if kind == "reg" else StratifiedKFold(5, shuffle=True, random_state=0)
    row = {}
    for mname, (mr, mc) in MODELS.items():
        t0 = time.time(); s = cross_val_score(mr() if kind == "reg" else mc(), X, y, cv=cv, scoring="r2" if kind == "reg" else "accuracy")
        row[mname] = (round(float(s.mean()), 3), round(float(s.std()), 3), round(time.time() - t0, 2))
    res[dname] = row; best = max(row, key=lambda k: row[k][0])
    print(f"    {dname}：" + "，".join(f"{k} {v[0]:.3f}" for k, v in row.items()) + f"  → 最好：{best}")

# ---------- 学习曲线：简单模型 vs 灵活模型 ----------
print("[2] 学习曲线（y = sin(2x₁) + x₂² 的非线性回归，噪声标准差 1；测试 R²，20 次重复的平均）：")
def lc(n, reps=20):
    out = np.zeros((reps, 3))
    for r_ in range(reps):
        rr = np.random.default_rng(1000 + r_); X = rr.uniform(-2, 2, (n + 2000, 2)); y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + rr.normal(size=n + 2000)
        Xtr, ytr, Xte, yte = X[:n], y[:n], X[n:], y[n:]
        for k, m in enumerate([LinearRegression(), KNeighborsRegressor(n_neighbors=min(15, n)), HistGradientBoostingRegressor(random_state=0, min_samples_leaf=max(2, min(20, n // 10)))]):
            p = m.fit(Xtr, ytr).predict(Xte); out[r_, k] = 1 - np.mean((yte - p) ** 2) / np.var(yte)
    return out.mean(0)
curve = {}
for n in [20, 50, 100, 300, 1000, 3000]:
    v = lc(n); curve[n] = v.round(3).tolist()
    print(f"    n = {n:5d}：线性 {v[0]:+.3f}，k 近邻（k=15）{v[1]:+.3f}，梯度提升 {v[2]:+.3f}")
rmax = 1 - 1 / np.var(np.sin(2 * np.random.default_rng(0).uniform(-2, 2, 10**6)) + np.random.default_rng(1).uniform(-2, 2, 10**6) ** 2 + np.random.default_rng(2).normal(size=10**6))
print(f"    理论上限（贝叶斯最优）R² ≈ {rmax:.3f}")
out = pathlib.Path(__file__).with_name("Z1_benchmark.json")
out.write_text(json.dumps({"bench": {d: {m: v[0] for m, v in row.items()} for d, row in res.items()}, "curve": curve}, ensure_ascii=False))
print(f"    结果已写入 {out.name}")

# ---------- 3. numpy 手写：OLS 的超额风险 σ²p/(n−p−1)，与 sklearn 对照 ----------
print("[3] OLS 在新样本上的超额风险（高斯设计，σ = 1），numpy 手写最小二乘 vs 公式 σ²p/(n−p−1)：")
r3 = np.random.default_rng(3)
for n, p in [(30, 5), (100, 10), (200, 50)]:
    ex = []
    for _ in range(4000):
        X = r3.normal(size=(n, p)); b = r3.normal(size=p); y = X @ b + r3.normal(size=n)
        bh = np.linalg.solve(X.T @ X, X.T @ y)                                     # 正规方程
        ex.append(np.sum((bh - b) ** 2))                                          # x ~ N(0, I) 时 E[(xᵀ(β̂−β))²] = E‖β̂−β‖²
    print(f"    n = {n:3d}，p = {p:2d}：模拟 {np.mean(ex):.4f}，公式 {p / (n - p - 1):.4f}")
X = r3.normal(size=(50, 4)); y = X @ np.r_[1, 2, 0, -1] + r3.normal(size=50); A = np.c_[np.ones(50), X]
bh = np.linalg.lstsq(A, y, rcond=None)[0]; sk = LinearRegression().fit(X, y)
print(f"    numpy 最小二乘与 sklearn LinearRegression 的系数最大差：{np.max(np.abs(bh - np.r_[sk.intercept_, sk.coef_])):.1e}")
