"""B01 学习框架 —— 损失函数与贝叶斯最优预测、经验风险最小化、复杂度与过拟合、偏差–方差分解、
训练误差的乐观度、多重选择（数据窥探）、Hoeffding 界、双下降。
运行：python B01_learning_framework.py   （Python 3.13+，numpy、scipy、scikit-learn）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from numpy.polynomial import legendre
from scipy import optimize, stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(101)

# ---------- 1. 不同损失的最优常数预测：均值 / 中位数 / 分位数 ----------
y = rng.lognormal(0.0, 0.8, 200_000) - 1.0                           # 右偏的「收益」
losses = {
    "平方损失": lambda c: np.mean((y - c) ** 2),
    "绝对损失": lambda c: np.mean(np.abs(y - c)),
    "pinball τ=0.05": lambda c: np.mean(np.maximum(0.05 * (y - c), (0.05 - 1) * (y - c))),
}
targets = {"平方损失": y.mean(), "绝对损失": np.median(y), "pinball τ=0.05": np.quantile(y, 0.05)}
print("[1] 对数正态 − 1 的样本：使经验风险最小的常数 c* 与对应的统计量")
for k, L in losses.items():
    c = optimize.minimize_scalar(L, bounds=(-1, 3), method="bounded", options={"xatol": 1e-8}).x
    print(f"    {k:<15} c* = {c:+.4f}   对应统计量 {targets[k]:+.4f}")


# ---------- 2. 多项式回归：复杂度 vs 训练 / 测试误差 ----------
f = lambda x: np.sin(np.pi * x)
sigma, n = 0.35, 30
def fit_poly(x, y, d):                                            # 手写：Legendre 基 + 最小二乘
    return np.linalg.lstsq(legendre.legvander(x, d), y, rcond=None)[0]
def pred_poly(b, x):
    return legendre.legvander(x, len(b) - 1) @ b

x_test = rng.uniform(-1, 1, 5000)
y_test = f(x_test) + sigma * rng.standard_normal(5000)
degrees = [0, 1, 3, 5, 8, 12, 15]
tr = {d: [] for d in degrees}; te = {d: [] for d in degrees}
for _ in range(300):
    x = rng.uniform(-1, 1, n); yy = f(x) + sigma * rng.standard_normal(n)
    for d in degrees:
        b = fit_poly(x, yy, d)
        tr[d].append(np.mean((yy - pred_poly(b, x)) ** 2))
        te[d].append(np.mean((y_test - pred_poly(b, x_test)) ** 2))
print(f"[2] sin(πx) + N(0, {sigma}²)，n = {n}，300 次平均（噪声方差 σ² = {sigma**2:.4f}）")
print("    阶数   " + "  ".join(f"{d:>7}" for d in degrees))
print("    训练   " + "  ".join(f"{np.mean(tr[d]):7.4f}" for d in degrees))
print("    测试   " + "  ".join(f"{np.median(te[d]):7.4f}" for d in degrees) + "   （测试误差取中位数：高阶时偶有极端值）")
x = rng.uniform(-1, 1, n); yy = f(x) + sigma * rng.standard_normal(n)
sk = make_pipeline(PolynomialFeatures(5), LinearRegression()).fit(x[:, None], yy)
print(f"    5 阶：手写 Legendre 最小二乘与 sklearn 预测的最大差 {np.abs(pred_poly(fit_poly(x, yy, 5), x_test) - sk.predict(x_test[:, None])).max():.1e}")

# ---------- 3. 偏差–方差分解（在网格上蒙特卡洛） ----------
xg = np.linspace(-0.95, 0.95, 39)
print("[3] 偏差² + 方差 + σ² 与期望测试误差（在 x 网格上平均，2000 个训练集）")
for d in [1, 3, 8]:
    P = np.empty((2000, len(xg)))
    for r in range(2000):
        x = rng.uniform(-1, 1, n); yy = f(x) + sigma * rng.standard_normal(n)
        P[r] = pred_poly(fit_poly(x, yy, d), xg)
    bias2 = np.mean((P.mean(0) - f(xg)) ** 2)
    var = np.mean(P.var(0))
    ynew = f(xg) + sigma * rng.standard_normal(P.shape)
    err = np.mean((ynew - P) ** 2)
    print(f"    阶数 {d}：偏差² {bias2:.4f}   方差 {var:.4f}   σ² {sigma**2:.4f}   和 {bias2 + var + sigma**2:.4f}   直接模拟的测试误差 {err:.4f}")

# ---------- 4. 训练误差的乐观度：E[Err_in − err] = 2pσ²/n（固定 X 的 OLS） ----------
n4, p4, s4 = 50, 10, 1.0
X = rng.standard_normal((n4, p4)); beta = rng.standard_normal(p4)
gap = []; train = []
for _ in range(20_000):
    y1 = X @ beta + s4 * rng.standard_normal(n4)
    y2 = X @ beta + s4 * rng.standard_normal(n4)                  # 同一组 x 上的新响应
    yhat = X @ np.linalg.lstsq(X, y1, rcond=None)[0]
    train.append(np.mean((y1 - yhat) ** 2)); gap.append(np.mean((y2 - yhat) ** 2) - train[-1])
print(f"[4] OLS n = {n4}, p = {p4}, σ = {s4}：训练 MSE 均值 {np.mean(train):.4f}（理论 σ²(1 − p/n) = {s4**2 * (1 - p4 / n4):.4f}）   "
      f"样本内乐观度 {np.mean(gap):.4f}（理论 2pσ²/n = {2 * p4 * s4**2 / n4:.4f}）")

# ---------- 5. 多重选择：从 M 个零优势策略中挑样本内最好的 ----------
T = 252
def emax(M):                                                      # M 个独立标准正态最大值的期望（数值积分）
    from scipy import integrate
    return integrate.quad(lambda z: z * M * stats.norm.pdf(z) * stats.norm.cdf(z) ** (M - 1), -10, 10)[0]
print("[5] M 个真实夏普为 0 的策略，各 1 年日收益；挑样本内年化夏普最高的一个")
for M in [1, 10, 100, 1000]:
    best_in, best_out = [], []
    for _ in range(300 if M < 1000 else 100):
        R_in = 0.01 * rng.standard_normal((T, M)); R_out = 0.01 * rng.standard_normal((T, M))
        sr_in = R_in.mean(0) / R_in.std(0, ddof=1) * np.sqrt(252)
        k = np.argmax(sr_in)
        best_in.append(sr_in[k]); best_out.append(R_out[:, k].mean() / R_out[:, k].std(ddof=1) * np.sqrt(252))
    print(f"    M = {M:>4}：样本内最佳夏普 {np.mean(best_in):.2f}   样本外 {np.mean(best_out):+.2f}   "
          f"理论 E[max of M 个 N(0,1)] = {emax(M):.2f}")

# ---------- 6. Hoeffding：0-1 损失下估计风险所需样本量 ----------
for eps, delta, M in [(0.02, 0.05, 1), (0.02, 0.05, 100), (0.01, 0.05, 1)]:
    print(f"[6] ε = {eps}, δ = {delta}, |H| = {M}：n ≥ ln(2M/δ)/(2ε²) = {np.log(2 * M / delta) / (2 * eps**2):.0f}")
eps, n6, p6 = 0.02, 4612, 0.3
cover = np.mean(np.abs(rng.binomial(n6, p6, 200_000) / n6 - p6) > eps)
print(f"    模拟：n = {n6}、真实错误率 {p6} 时 P(|R̂ − R| > {eps}) = {cover:.4f}（Hoeffding 保证 ≤ 0.05；它很保守）")

# ---------- 7. 双下降：线性模型只用前 p 个特征，p > n 时取最小范数解 ----------
n7, sig7, D = 40, 0.5, 500
ps = [2, 5, 10, 20, 30, 36, 40, 44, 50, 80, 150, 300, 500]
print(f"[7] 双下降：x ~ N(0, I_{D})，y = xᵀβ + ε（σ = {sig7}），n = {n7}；模型只用前 p 个特征，p > n 时用最小范数解（pinv）")
print("    p          " + " ".join(f"{p:>6}" for p in ps))
for a in [0.0, 1.0]:
    beta = np.arange(1, D + 1) ** (-a); beta /= np.linalg.norm(beta)       # ‖β‖ = 1，系数按 j^(−a) 衰减
    res = {p: [] for p in ps}
    for _ in range(300):
        X = rng.standard_normal((n7, D)); yy = X @ beta + sig7 * rng.standard_normal(n7)
        for p in ps:
            bh = np.zeros(D); bh[:p] = np.linalg.pinv(X[:, :p]) @ yy
            res[p].append(np.sum((bh - beta) ** 2) + sig7**2)            # 新样本上的期望平方误差
    print(f"    a = {a}：误差 " + " ".join(f"{np.median(res[p]):6.2f}" for p in ps))
print("    —— 两种信号结构都在 p = n 处出现尖峰；第二次下降能否低于第一次的最低点，取决于信号结构")
