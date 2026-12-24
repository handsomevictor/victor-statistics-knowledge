"""B02 模型评估 —— 混淆矩阵与分类指标、ROC/AUC、PR/AP、类别不平衡、代价敏感阈值、校准（Brier 分解、Platt、保序回归）、
交叉验证（K 折、LOOCV 捷径、1-SE 规则）、特征筛选泄漏、回归指标与样本外 R²。
运行：python B02_model_evaluation.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
import numpy as np
from scipy import stats
from sklearn import metrics
from sklearn.calibration import calibration_curve
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(102)


# ---------- 1. 混淆矩阵与指标：手写 vs sklearn ----------
def binormal(n, prev, d):                                         # 负类得分 N(0,1)，正类得分 N(d,1)
    y = (rng.random(n) < prev).astype(int)
    return y, rng.standard_normal(n) + d * y

y, s = binormal(20_000, 0.1, 1.5)
t = 1.0
yhat = (s > t).astype(int)
TP = np.sum((yhat == 1) & (y == 1)); FP = np.sum((yhat == 1) & (y == 0))
FN = np.sum((yhat == 0) & (y == 1)); TN = np.sum((yhat == 0) & (y == 0))
prec, rec = TP / (TP + FP), TP / (TP + FN)
f1 = 2 * prec * rec / (prec + rec)
mcc = (TP * TN - FP * FN) / np.sqrt(float((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)))
print(f"[1] 阈值 {t}：TP {TP}  FP {FP}  FN {FN}  TN {TN}   精确率 {prec:.4f}  召回率 {rec:.4f}  F1 {f1:.4f}  MCC {mcc:.4f}")
print(f"    sklearn：精确率 {metrics.precision_score(y, yhat):.4f}  召回率 {metrics.recall_score(y, yhat):.4f}  "
      f"F1 {metrics.f1_score(y, yhat):.4f}  MCC {metrics.matthews_corrcoef(y, yhat):.4f}   MCC = corr(y, ŷ) {np.corrcoef(y, yhat)[0, 1]:.4f}")

# ---------- 2. ROC 与 AUC：梯形面积 = Mann–Whitney = 双正态理论 ----------
def roc_by_hand(y, s):
    o = np.argsort(-s)
    ys = y[o]
    tpr = np.r_[0, np.cumsum(ys) / ys.sum()]
    fpr = np.r_[0, np.cumsum(1 - ys) / (1 - ys).sum()]
    return fpr, tpr
fpr, tpr = roc_by_hand(y, s)
auc_trap = np.trapezoid(tpr, fpr)
r = stats.rankdata(s)
n1, n0 = y.sum(), (1 - y).sum()
auc_mw = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
print(f"[2] AUC：梯形 {auc_trap:.4f}   Mann–Whitney {auc_mw:.4f}   sklearn {metrics.roc_auc_score(y, s):.4f}   "
      f"双正态理论 Φ(d/√2) = {stats.norm.cdf(1.5 / np.sqrt(2)):.4f}")

# ---------- 3. 类别不平衡：ROC/AUC 不变，PR/AP 随患病率下降 ----------
print("[3] 同一个得分模型（d = 1.5），不同正类比例：")
for prev in [0.5, 0.1, 0.01]:
    y3, s3 = binormal(200_000, prev, 1.5)
    print(f"    正类比例 {prev:<5}：AUC {metrics.roc_auc_score(y3, s3):.4f}   AP {metrics.average_precision_score(y3, s3):.4f}   "
          f"（随机分类器的 AP ≈ {prev}）   阈值 1.0 处精确率 {metrics.precision_score(y3, s3 > 1):.4f}")

# ---------- 4. 代价敏感阈值：p* = c_FP / (c_FP + c_FN) ----------
y4, s4 = binormal(400_000, 0.05, 1.5)
post = lambda s: 1 / (1 + (1 - 0.05) / 0.05 * np.exp(-1.5 * s + 1.5**2 / 2))   # 真后验概率 P(Y=1|s)
p = post(s4)
cFP, cFN = 1.0, 20.0
grid = np.linspace(0.005, 0.5, 400)
cost = [np.mean(cFP * ((p > g) & (y4 == 0)) + cFN * ((p <= g) & (y4 == 1))) for g in grid]
print(f"[4] c_FP = {cFP}, c_FN = {cFN}：经验最优概率阈值 {grid[np.argmin(cost)]:.4f}   理论 c_FP/(c_FP + c_FN) = {cFP / (cFP + cFN):.4f}   "
      f"（用 0.5 阈值的成本 {np.interp(0.5, grid, cost):.4f}，最优 {min(cost):.4f}）")

# ---------- 5. 校准：过度自信的模型，Brier 分解，Platt 与保序回归 ----------
def make_cal(n, k):
    z = 1.5 * rng.standard_normal(n)
    yy = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return yy, 1 / (1 + np.exp(-k * z))                          # k > 1：过度自信
def ece(yy, q, nb=10):
    b = np.minimum((q * nb).astype(int), nb - 1)
    return sum(np.abs(yy[b == i].mean() - q[b == i].mean()) * np.mean(b == i) for i in range(nb) if np.any(b == i))
y_cal, q_cal = make_cal(5000, 2.5)
y_te, q_te = make_cal(50_000, 2.5)
logit = lambda q: np.log(q / (1 - q))
platt = LogisticRegression(C=1e6).fit(logit(q_cal)[:, None], y_cal)
q_pl = platt.predict_proba(logit(q_te)[:, None])[:, 1]
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(q_cal, y_cal)
q_is = iso.predict(q_te)
print(f"[5] 过度自信模型（k = 2.5）：Platt 斜率 {platt.coef_[0, 0]:.3f}（理论 1/k = 0.4）")
for name, q in [("原始", q_te), ("Platt", q_pl), ("保序回归", q_is)]:
    print(f"    {name:<6} Brier {metrics.brier_score_loss(y_te, q):.4f}   log loss {metrics.log_loss(y_te, np.clip(q, 1e-6, 1 - 1e-6)):.4f}   ECE {ece(y_te, q):.4f}   AUC {metrics.roc_auc_score(y_te, q):.4f}")
qd = np.round(q_te, 1)                                           # 离散化预测，使 Brier 分解精确成立
ybar = y_te.mean()
rel = sum(np.mean(qd == v) * (v - y_te[qd == v].mean()) ** 2 for v in np.unique(qd))
res = sum(np.mean(qd == v) * (y_te[qd == v].mean() - ybar) ** 2 for v in np.unique(qd))
print(f"    Brier 分解（预测取 0.1 的倍数）：Brier {np.mean((qd - y_te) ** 2):.5f} = 可靠性 {rel:.5f} − 分辨率 {res:.5f} + 不确定性 {ybar * (1 - ybar):.5f} = {rel - res + ybar * (1 - ybar):.5f}")

# ---------- 6. 交叉验证：手写 K 折、LOOCV 捷径、1-SE 规则 ----------
n = 60
x = rng.uniform(-1, 1, n)
yy = np.sin(np.pi * x) + 0.35 * rng.standard_normal(n)
def kfold_mse(x, y, d, K, seed=0):
    idx = np.random.default_rng(seed).permutation(len(x)); folds = np.array_split(idx, K); errs = []
    for f in folds:
        tr = np.setdiff1d(idx, f)
        b = np.polyfit(x[tr], y[tr], d)
        errs.append(np.mean((y[f] - np.polyval(b, x[f])) ** 2))
    return np.mean(errs), np.std(errs, ddof=1) / np.sqrt(K)
res6 = [kfold_mse(x, yy, d, 10) for d in range(11)]
best = int(np.argmin([m for m, _ in res6]))
one_se = min(d for d in range(11) if res6[d][0] <= res6[best][0] + res6[best][1])
print("[6] 10 折 CV（多项式回归，n = 60）：" + " ".join(f"d{d}:{m:.3f}" for d, (m, _) in enumerate(res6)) + f"   最小 d = {best}，1-SE 规则 d = {one_se}")
sk = -cross_val_score(make_pipeline(PolynomialFeatures(3), LinearRegression()), x[:, None], yy, cv=KFold(10, shuffle=True, random_state=0),
                      scoring="neg_mean_squared_error").mean()
print(f"    3 阶：手写 10 折 {res6[3][0]:.4f}   sklearn {sk:.4f}（折的划分不同，数值接近即可）")
X3 = np.vander(x, 4)
H = X3 @ np.linalg.inv(X3.T @ X3) @ X3.T
e = yy - H @ yy
loo_short = np.mean((e / (1 - np.diag(H))) ** 2)
loo_brute = np.mean([(yy[i] - np.polyval(np.polyfit(np.delete(x, i), np.delete(yy, i), 3), x[i])) ** 2 for i in range(n)])
print(f"    LOOCV（3 阶）：捷径 mean((eᵢ/(1−hᵢᵢ))²) = {loo_short:.6f}   逐个删除重拟合 = {loo_brute:.6f}")

# ---------- 7. 泄漏：先在全部数据上筛选特征，再做交叉验证 ----------
n7, p7, k7 = 50, 5000, 20
wrong, right = [], []
for _ in range(50):
    X = rng.standard_normal((n7, p7)); y7 = np.r_[np.zeros(25), np.ones(25)].astype(int)   # 特征与标签完全无关
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    top = SelectKBest(f_classif, k=k7).fit(X, y7).get_support()
    wrong.append(cross_val_score(NearestCentroid(), X[:, top], y7, cv=cv).mean())
    right.append(cross_val_score(make_pipeline(SelectKBest(f_classif, k=k7), NearestCentroid()), X, y7, cv=cv).mean())
print(f"[7] 纯噪声（n = {n7}，p = {p7}，选 {k7} 个特征），50 次平均的 CV 准确率：在 CV 外筛选 {np.mean(wrong):.3f}   在 CV 内筛选 {np.mean(right):.3f}   真实 0.5")

# ---------- 8. 回归指标与样本外 R²（相对历史均值） ----------
T = 2000
xs = rng.standard_normal(T)
r8 = 0.002 + 0.0015 * xs + 0.02 * rng.standard_t(4, T) / np.sqrt(2)        # 弱可预测性 + 厚尾
f_model, f_mean, f_zero = np.full(T, np.nan), np.full(T, np.nan), np.zeros(T)
for t8 in range(250, T):                                         # 扩展窗口：只用 t 之前的数据
    b = np.polyfit(xs[:t8], r8[:t8], 1)
    f_model[t8] = np.polyval(b, xs[t8]); f_mean[t8] = r8[:t8].mean()
m = slice(250, T)
r2oos = lambda f: 1 - np.sum((r8[m] - f[m]) ** 2) / np.sum((r8[m] - f_mean[m]) ** 2)
for name, f in [("回归预测", f_model), ("零预测", f_zero), ("历史均值", f_mean)]:
    e8 = r8[m] - f[m]
    print(f"[8] {name:<4}：RMSE {np.sqrt(np.mean(e8**2)) * 100:.4f}%   MAE {np.mean(np.abs(e8)) * 100:.4f}%   R²_OOS {r2oos(f) * 100:+.2f}%   "
          + (f"方向准确率 {np.mean(np.sign(f[m]) == np.sign(r8[m])):.3f}" if np.any(f[m] != 0) else "方向准确率 —（不给方向）"))
print(f"    样本内 R²（全样本 OLS）{metrics.r2_score(r8, np.polyval(np.polyfit(xs, r8, 1), xs)) * 100:.2f}%")
