"""B04 分类基础 —— 逻辑回归（牛顿法）、KNN、高斯朴素贝叶斯、LDA / QDA：手写实现与 scikit-learn 对照；
LDA 的线性对数几率、朴素贝叶斯的「重复计数」、KNN 的维度灾难、生成式 vs 判别式的学习曲线。
运行：python B04_classification.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(104)
sig = lambda t: 1 / (1 + np.exp(-t))


def gauss2(n, mu0, mu1, S0, S1, prior=0.5):
    y = (rng.random(n) < prior).astype(int)
    X = np.where(y[:, None] == 1, rng.multivariate_normal(mu1, S1, n), rng.multivariate_normal(mu0, S0, n))
    return X, y


# ---------- 1. 逻辑回归：牛顿法（IRLS）vs sklearn ----------
def logit_newton(X, y, lam=0.0, iters=50):
    Xa = np.c_[np.ones(len(X)), X]; b = np.zeros(Xa.shape[1])
    P = lam * np.eye(len(b)); P[0, 0] = 0                                  # 截距不惩罚
    for _ in range(iters):
        p = sig(Xa @ b)
        g = Xa.T @ (y - p) - P @ b
        H = Xa.T @ (Xa * (p * (1 - p))[:, None]) + P
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-12:
            break
    return b
S = np.array([[1.0, 0.3], [0.3, 1.0]])
X, y = gauss2(500, [0, 0], [1.2, 0.8], S, S)
b = logit_newton(X, y)
sk = LogisticRegression(penalty=None, tol=1e-12, max_iter=10_000).fit(X, y)
print(f"[1] 逻辑回归（牛顿法）β̂ = {np.round(b, 4)}   sklearn {np.round(np.r_[sk.intercept_, sk.coef_[0]], 4)}   "
      f"最大差 {np.abs(b - np.r_[sk.intercept_, sk.coef_[0]]).max():.1e}   梯度范数 {np.abs(np.c_[np.ones(500), X].T @ (y - sig(np.c_[np.ones(500), X] @ b))).max():.1e}")

# ---------- 2. LDA：手写 vs sklearn；理论对数几率系数 ----------
def lda_fit(X, y):
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    Sp = ((X[y == 0] - m0).T @ (X[y == 0] - m0) + (X[y == 1] - m1).T @ (X[y == 1] - m1)) / (len(X) - 2)
    w = np.linalg.solve(Sp, m1 - m0)
    pi1 = y.mean()
    w0 = -0.5 * (m1 + m0) @ w + np.log(pi1 / (1 - pi1))
    return w0, w
w0, w = lda_fit(X, y)
lda = LinearDiscriminantAnalysis(solver="lsqr").fit(X, y)
w_true = np.linalg.solve(S, np.array([1.2, 0.8]))
print(f"[2] LDA 对数几率 w0 + wᵀx：手写 ({w0:.4f}, {w[0]:.4f}, {w[1]:.4f})   sklearn ({lda.intercept_[0]:.4f}, {lda.coef_[0, 0]:.4f}, {lda.coef_[0, 1]:.4f})   "
      f"总体真值 w = Σ⁻¹(μ₁ − μ₀) = ({w_true[0]:.4f}, {w_true[1]:.4f})   逻辑回归估计 ({b[1]:.4f}, {b[2]:.4f})")

# ---------- 3. QDA、朴素贝叶斯、KNN：手写 vs sklearn ----------
def qda_logodds(X, Xtr, ytr):
    out = 0
    for k, sgn in [(1, 1), (0, -1)]:
        Xk = Xtr[ytr == k]; m = Xk.mean(0); C = np.cov(Xk.T)
        d = X - m
        out = out + sgn * (-0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(C), d) - 0.5 * np.log(np.linalg.det(C)) + np.log(np.mean(ytr == k)))
    return out
def gnb_logodds(X, Xtr, ytr):
    out = 0
    for k, sgn in [(1, 1), (0, -1)]:
        Xk = Xtr[ytr == k]
        out = out + sgn * (stats.norm.logpdf(X, Xk.mean(0), Xk.std(0)).sum(1) + np.log(np.mean(ytr == k)))
    return out
def knn_pred(X, Xtr, ytr, k):
    D = ((X[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    return (ytr[np.argsort(D, axis=1)[:, :k]].mean(1) > 0.5).astype(int)
S1 = np.array([[2.0, -0.6], [-0.6, 0.5]])
Xq, yq = gauss2(400, [0, 0], [1, 1], S, S1)
Xt, yt = gauss2(4000, [0, 0], [1, 1], S, S1)
qda = QuadraticDiscriminantAnalysis().fit(Xq, yq)
gnb = GaussianNB(var_smoothing=0).fit(Xq, yq)
lq = qda_logodds(Xt, Xq, yq); ln_ = gnb_logodds(Xt, Xq, yq)
print(f"[3] QDA：手写与 sklearn 预测一致比例 {np.mean((lq > 0) == qda.predict(Xt)):.4f}   "
      f"高斯朴素贝叶斯：后验概率最大差 {np.abs(sig(ln_) - gnb.predict_proba(Xt)[:, 1]).max():.1e}（sklearn 用有偏方差，这里同样用 std(ddof=0)）")
kp = knn_pred(Xt[:500], Xq, yq, 15)
print(f"    KNN（k = 15）：手写与 sklearn 一致比例 {np.mean(kp == KNeighborsClassifier(15).fit(Xq, yq).predict(Xt[:500])):.4f}")
acc = {
    "LDA": np.mean(((Xt @ lda_fit(Xq, yq)[1] + lda_fit(Xq, yq)[0]) > 0) == yt),
    "QDA": np.mean((lq > 0) == yt),
    "朴素贝叶斯": np.mean((ln_ > 0) == yt),
    "逻辑回归": np.mean((np.c_[np.ones(len(Xt)), Xt] @ logit_newton(Xq, yq) > 0) == yt),
    "KNN k=15": np.mean(KNeighborsClassifier(15).fit(Xq, yq).predict(Xt) == yt),
}
print("    协方差不等的两类（QDA 正确）测试准确率：" + "   ".join(f"{k} {v:.3f}" for k, v in acc.items()))

# ---------- 4. 朴素贝叶斯的重复计数：相关特征下的过度自信 ----------
for rho in [0.0, 0.5, 0.9]:
    C = np.array([[1, rho], [rho, 1]])
    Xn, yn = gauss2(200_000, [0, 0], [0.8, 0.8], C, C)
    true_lo = Xn @ np.linalg.solve(C, [0.8, 0.8]) - 0.5 * np.array([0.8, 0.8]) @ np.linalg.solve(C, [0.8, 0.8])
    nb_lo = (Xn - 0.4).sum(1) * 0.8                                        # 已知边缘分布 N(0,1)/N(0.8,1) 的朴素贝叶斯
    pt, pn = sig(true_lo), sig(nb_lo)
    ll = lambda p: -np.mean(yn * np.log(p) + (1 - yn) * np.log(1 - p))
    print(f"[4] ρ = {rho}：准确率 真后验 {np.mean((pt > .5) == yn):.4f}  NB {np.mean((pn > .5) == yn):.4f}   "
          f"对数损失 真 {ll(pt):.4f}  NB {ll(pn):.4f}   NB 对数几率 / 真对数几率 的斜率 {np.polyfit(true_lo, nb_lo, 1)[0]:.3f}（理论 1 + ρ = {1 + rho:.1f}）")

# ---------- 5. 维度灾难：2 个有用特征 + 噪声特征 ----------
print("[5] 2 个有用特征（均值差 1.5）+ p − 2 个噪声特征，n = 200，测试 2000：")
for p in [2, 10, 50, 100]:
    errs = {"KNN k=15": [], "逻辑回归 L2": [], "LDA": []}
    for _ in range(5):
        mu = np.r_[1.5, 1.5, np.zeros(p - 2)] / np.sqrt(2)
        Xa, ya = gauss2(200, np.zeros(p), mu, np.eye(p), np.eye(p)); Xb, yb = gauss2(2000, np.zeros(p), mu, np.eye(p), np.eye(p))
        errs["KNN k=15"].append(1 - KNeighborsClassifier(15).fit(Xa, ya).score(Xb, yb))
        errs["逻辑回归 L2"].append(1 - LogisticRegression(C=1.0, max_iter=5000).fit(Xa, ya).score(Xb, yb))
        errs["LDA"].append(1 - LinearDiscriminantAnalysis().fit(Xa, ya).score(Xb, yb))
    print(f"    p = {p:>3}：" + "   ".join(f"{k} {np.mean(v):.3f}" for k, v in errs.items()) + f"   贝叶斯误差 {stats.norm.cdf(-1.5 / 2):.3f}")
print(f"    包含 1% 数据的超立方体邻域边长 e_p(0.01) = 0.01^(1/p)：" + "  ".join(f"p={p}: {0.01 ** (1 / p):.3f}" for p in [1, 2, 10, 50, 100]))

# ---------- 6. 生成式 vs 判别式（Ng & Jordan 2002）：学习曲线 ----------
p6 = 10
def draw6(n, kind):
    y6 = (rng.random(n) < 0.5).astype(int)
    if kind == "gauss":                                                  # 高斯同协方差：LDA 的假设成立
        X6 = rng.standard_normal((n, p6)) + 0.35 * y6[:, None]
    else:                                                                # 指数分布特征：对数几率仍是线性的，但 LDA 的正态同方差假设不成立
        X6 = rng.exponential(1, (n, p6)) / np.where(y6[:, None] == 1, 0.5, 1.0)
    return X6, y6
for kind, label in [("gauss", "高斯同协方差（LDA 正确）"), ("exp", "指数特征（只有逻辑回归正确）")]:
    Xte, yte = draw6(40_000, kind)
    res = []
    for n in [20, 50, 200, 1000, 5000]:
        e_l, e_g = [], []
        for _ in range(30):
            Xa, ya = draw6(n, kind)
            e_g.append(1 - LinearDiscriminantAnalysis().fit(Xa, ya).score(Xte, yte))
            e_l.append(1 - LogisticRegression(penalty=None, max_iter=5000).fit(Xa, ya).score(Xte, yte))
        res.append(f"n={n}: LDA {np.mean(e_g):.3f} / 逻辑 {np.mean(e_l):.3f}")
    print(f"[6] {label}：" + "   ".join(res))
