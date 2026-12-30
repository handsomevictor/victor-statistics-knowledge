"""A00 线性代数与矩阵求导：全章的手算例子，用 numpy 再算一遍。

全章只用一张小表：两只币、五天的日收益（单位 %）。数字是编的，挑得好算。
每个工具都先按定义手写，再和 numpy / scipy 的结果对照。
运行：python A00_linear_algebra.py   （Python 3.13+，numpy、scipy）
"""
import numpy as np
from scipy.optimize import minimize

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)

# 一行是一天，一列是一只币（BTC、ETH）；两列的平均都正好是 0
X = np.array([[2, 1], [-2, -5], [0, 0], [2, 5], [-2, -1]], float)
btc, eth = X[:, 0], X[:, 1]
n = len(X)
Sigma = X.T @ X / (n - 1)


def tidy(v):
    """去掉 -0. 和舍入误差，只为了打印好看。"""
    return np.round(v, 6) + 0.0


def show(M):
    """把矩阵写成一行：[[a, b], [c, d]]。"""
    return "[" + ", ".join("[" + ", ".join(f"{v + 0.0:.4g}" for v in np.atleast_1d(r)) + "]" for r in np.atleast_2d(M)) + "]"


# ---------- 1. 向量：点积、长度、夹角、投影 ----------
w = np.array([0.5, 0.5])
print("[1] 向量")
print(f"    第 4 天，两只币各放一半：0.5*2 + 0.5*5 = {w @ X[3]:.2f}（%）")
print(f"    两列的点积 {btc @ eth:.0f}；长度 {np.linalg.norm(btc):.4f} 和 {np.linalg.norm(eth):.4f}")
cos = btc @ eth / (np.linalg.norm(btc) * np.linalg.norm(eth))
print(f"    夹角的余弦 {cos:.4f}（{np.degrees(np.arccos(cos)):.2f} 度）；np.corrcoef 的相关系数 {np.corrcoef(btc, eth)[0, 1]:.4f}")
c = btc @ eth / (btc @ btc)
res = eth - c * btc
print(f"    ETH 列投影到 BTC 列：倍数 {c:.2f}，残差 {tidy(res)}，残差与 BTC 的点积 {res @ btc:.0f}")

# ---------- 2. 求和写法和矩阵写法 ----------
print("\n[2] 求和写法 = 矩阵写法")
S_sum = np.zeros((2, 2))
for j in range(2):
    for k in range(2):
        for t in range(n):
            S_sum[j, k] += X[t, j] * X[t, k]
outer = sum(np.outer(x, x) for x in X)
print(f"    三层循环逐格相加 {show(S_sum)}")
print(f"    X.T @ X          {show(X.T @ X)}")
print(f"    五天的「列乘行」相加 {show(outer)}")
q = sum(w[i] * Sigma[i, j] * w[j] for i in range(2) for j in range(2))
print(f"    协方差矩阵 Sigma = {show(Sigma)}；np.cov 相同：{np.allclose(Sigma, np.cov(X.T))}")
print(f"    四格相加 {q:.2f} = w'Σw {w @ Sigma @ w:.2f} = 五天组合收益的样本方差 {np.var(X @ w, ddof=1):.2f}")

# ---------- 3. 解方程、行列式、共线、条件数 ----------
print("\n[3] 解方程组")
A = X[[0, 3]]                                   # 第 1 天和第 4 天
b = np.array([5.0, 9.0])
print(f"    A = {show(A)}，行列式 {np.linalg.det(A):.0f}，逆 {show(np.linalg.inv(A))}")
print(f"    反推持仓 x = {np.linalg.solve(A, b)}（万美元）")
A2 = X[[0, 4]]                                  # 第 1 天和第 5 天：两行成比例
print(f"    换成第 1、5 天：行列式 {np.linalg.det(A2):.0f}，秩 {np.linalg.matrix_rank(A2)}；A(1,-2) = {tidy(A2 @ [1, -2])}")
for rho in (0.0, cos, 0.99):
    s12 = rho * np.sqrt(4 * 13)
    S = np.array([[4, s12], [s12, 13]])
    lam = np.linalg.eigvalsh(S)
    w0 = np.array([0.5, 0.5])
    mu = S @ w0
    d = rng.standard_normal((20000, 2)) * 0.05 * np.linalg.norm(mu) / np.sqrt(2)
    dw = np.linalg.solve(S, d.T).T
    rin = np.linalg.norm(d, axis=1) / np.linalg.norm(mu)
    rout = np.linalg.norm(dw, axis=1) / np.linalg.norm(w0)
    print(f"    ρ = {rho:.3f}：条件数 {lam[1] / lam[0]:7.2f}；输入平均错 {rin.mean():.1%}，解平均错 {rout.mean():.1%}，最多放大 {np.max(rout / rin):.1f} 倍")

# ---------- 4. Var(Ax) = A Var(x) A' ----------
print("\n[4] 线性变换后的协方差")
B = np.array([[0.5, 0.5], [-1.5, 1.0]])         # 第 1 行：各一半；第 2 行：买 1 份 ETH、卖 1.5 份 BTC
print(f"    A Σ        = {show(B @ Sigma)}")
print(f"    A Σ A'     = {show(B @ Sigma @ B.T)}")
print(f"    五天数据直接算 = {show(np.cov((X @ B.T).T))}")
Lc = np.linalg.cholesky(Sigma)
m = 200_000
z_t = rng.standard_t(6, size=(m, 2)) / np.sqrt(1.5)   # 不是正态：自由度 6 的 t，缩放成方差 1
x_t = z_t @ Lc.T
print(f"    20 万个厚尾样本，模拟得到 {show(np.cov((x_t @ B.T).T))}（不需要正态）")
pick = x_t.max(axis=1)                          # A 偷看了 x：每天事后挑涨得多的那只
print(f"    如果每天事后挑涨得多的那只：方差 {pick.var():.2f}，平均 {pick.mean():.2f}；"
      f"固定持有 BTC 或 ETH 的方差是 4 和 13，平均都是 0")

# ---------- 5. 特征值与特征向量 ----------
print("\n[5] 特征值")
tr, det = np.trace(Sigma), np.linalg.det(Sigma)
r = np.sqrt(tr**2 - 4 * det)
lam, Q = np.linalg.eigh(Sigma)
print(f"    λ² - {tr:.0f}λ + {det:.0f} = 0 的根：{(tr + r) / 2:.0f} 和 {(tr - r) / 2:.0f}；eigh 给出 {lam[::-1]}")
print(f"    Σ(1,2) = {Sigma @ [1, 2]}，Σ(2,-1) = {Sigma @ [2, -1]}")
print(f"    谱分解拼回去：{show(Q @ np.diag(lam) @ Q.T)}")
v = np.array([1.0, 0.0])
ratios = []
for _ in range(4):
    v = Sigma @ v
    v /= np.linalg.norm(v)
    ratios.append(v[1] / v[0])
print("    从 (1,0) 开始幂迭代，第二分量 / 第一分量：" + "，".join(f"{x:.4f}" for x in ratios))
R = np.array([[1, .9, .9], [.9, 1, 0], [.9, 0, 1]])
print(f"    相关系数 0.9、0.9、0 拼成的 3×3 表，最小特征值 {np.linalg.eigvalsh(R)[0]:.4f}：不可能是真的相关矩阵")

# ---------- 6. Cholesky ----------
print("\n[6] Cholesky 分解")
print(f"    L = {show(Lc)}，L L' = {show(Lc @ Lc.T)}")
Z = rng.standard_normal((m, 2))
print(f"    独立的 Z 变成 LZ 之后，样本协方差 {show(np.cov((Z @ Lc.T).T))}")

# ---------- 7. SVD 与低秩近似 ----------
print("\n[7] SVD")
U, d, Vt = np.linalg.svd(X, full_matrices=False)
print(f"    X 的奇异值 {d}；d²/(n-1) = {d**2 / (n - 1)}，就是 Σ 的特征值")
X1 = d[0] * np.outer(U[:, 0], Vt[0])
print(f"    只留第一层：{show(X1)}")
print(f"    误差平方和 {np.sum((X - X1)**2):.2f} = 丢掉的奇异值的平方 {d[1]**2:.2f}")
T, N = 250, 20
F = rng.standard_normal((T, 2)) * [2.5, 1.2]    # 两个共同因子
load = np.c_[rng.uniform(0.6, 1.4, N), np.where(np.arange(N) < N // 2, 1.0, -1.0)]
signal = F @ load.T
Y = signal + 1.5 * rng.standard_normal((T, N))
U, d, Vt = np.linalg.svd(Y, full_matrices=False)
err = []
for k in (1, 2, 5, 20):
    Yk = (U[:, :k] * d[:k]) @ Vt[:k]
    err.append(f"k={k}：对数据 {np.linalg.norm(Y - Yk) / np.linalg.norm(Y):.3f}，对真信号 {np.linalg.norm(signal - Yk) / np.linalg.norm(signal):.3f}")
print("    模拟 250 天 × 20 只币（2 个共同因子加噪声），相对误差：\n      " + "\n      ".join(err))

# ---------- 8. 投影矩阵与迹 ----------
print("\n[8] 投影矩阵")
a = btc[:, None]
P = a @ np.linalg.inv(a.T @ a) @ a.T
Xc = np.c_[np.ones(n), btc]
H = Xc @ np.linalg.inv(Xc.T @ Xc) @ Xc.T
print(f"    投影到 BTC 列：P·ETH = {tidy(P @ eth)}；P² = P：{np.allclose(P @ P, P)}；tr(P) = {np.trace(P):.0f}")
print(f"    再加一列常数：tr(H) = {np.trace(H):.0f}，等于列数")

# ---------- 9. 求导规则与正规方程 ----------
print("\n[9] 梯度：公式对数值")


def num_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for k in range(len(x)):
        e = np.zeros_like(x)
        e[k] = h
        g[k] = (f(x + e) - f(x - e)) / (2 * h)
    return g


av, x0, M = np.array([2.0, 5.0]), np.array([0.5, 0.5]), np.array([[1.0, 4.0], [0.0, 3.0]])
print(f"    ∇(a'x)：公式 {av}，数值 {tidy(num_grad(lambda x: av @ x, x0))}")
print(f"    ∇(x'Σx)：公式 2Σx = {2 * Sigma @ x0}，数值 {tidy(num_grad(lambda x: x @ Sigma @ x, x0))}")
print(f"    A 不对称时 ∇(x'Ax)：(A+A')x = {(M + M.T) @ x0}，数值 {tidy(num_grad(lambda x: x @ M @ x, x0))}；2Ax = {2 * M @ x0} 是错的")
rss = lambda bt: np.sum((eth - Xc @ bt)**2)
b0 = np.array([0.0, 1.0])
print(f"    RSS 在 (α,β) = (0,1)：公式 -2X'e = {tidy(-2 * Xc.T @ (eth - Xc @ b0))}，数值 {tidy(num_grad(rss, b0))}")
bh = np.linalg.solve(Xc.T @ Xc, Xc.T @ eth)
print(f"    正规方程的解 {tidy(bh)}，RSS = {rss(bh):.0f}；np.linalg.lstsq 给出 {tidy(np.linalg.lstsq(Xc, eth, rcond=None)[0])}")

# ---------- 10. 拉格朗日乘子 ----------
print("\n[10] 带约束的最优")
one = np.ones(2)
y = np.linalg.solve(Sigma, one)
lam_g = 1 / (one @ y)
wg = lam_g * y
print(f"    最小方差组合 w = {wg}，乘子 = 方差 = {lam_g:.2f}；Σw = {Sigma @ wg}")
opt = minimize(lambda w: 0.5 * w @ Sigma @ w, x0=[0.5, 0.5], constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, tol=1e-12)
print(f"    scipy 数值最小化 w = {opt.x}，方差 {2 * opt.fun:.4f}")
half = lambda c: 0.5 * (c * wg) @ Sigma @ (c * wg)
print(f"    预算从 1 改成 1.01，目标 ½w'Σw 增加 {half(1.01) - half(1):.4f}，约等于乘子 × 0.01")
th = np.linspace(0, np.pi, 100_001)
D = np.c_[np.cos(th), np.sin(th)]
val = np.einsum("ij,jk,ik->i", D, Sigma, D)
best = D[val.argmax()]
print(f"    单位圆上 u'Σu 最大 {val.max():.4f}，方向 {best}，第二 / 第一分量 {best[1] / best[0]:.3f}")

# ---------- 11. log det、逆的导数、高斯极大似然 ----------
print("\n[11] log|Σ| 与逆的导数")
Si = np.linalg.inv(Sigma)
dS = np.zeros((2, 2))
dS[0, 0] = 0.1
print(f"    Σ₁₁ 从 4 变成 4.1：log|Σ| 增加 {np.log(np.linalg.det(Sigma + dS) / det):.4f}，公式 (Σ⁻¹)₁₁ × 0.1 = {Si[0, 0] * 0.1:.4f}")
print(f"    逆矩阵的变化 {show(np.linalg.inv(Sigma + dS) - Si)}，公式 -Σ⁻¹ dΣ Σ⁻¹ = {show(-Si @ dS @ Si)}")
h = 1e-6
E = np.array([[0.0, 1.0], [0.0, 0.0]])
ld = lambda S: np.log(np.linalg.det(S))
one_cell, both = [(ld(Sigma + h * M) - ld(Sigma - h * M)) / (2 * h) for M in (E, E + E.T)]
print(f"    log|Σ| 对协方差求导：只动 Σ₁₂ 一格 {one_cell:.3f}，Σ₁₂ 和 Σ₂₁ 一起动 {both:.3f}；(Σ⁻¹)₁₂ = {Si[0, 1]:.3f}")
S_mle = X.T @ X / n
nll = lambda S: 0.5 * n * (np.log(np.linalg.det(S)) + np.trace(np.linalg.solve(S, S_mle)))


def unpack(p):
    L = np.array([[np.exp(p[0]), 0], [p[1], np.exp(p[2])]])
    return L @ L.T


opt = minimize(lambda p: nll(unpack(p)), x0=[0, 0, 0], tol=1e-12)
print(f"    数值最大化高斯似然得到 Σ = {show(unpack(opt.x))}；公式 X'X/n = {show(S_mle)}")

# ---------- 12. 分块、Schur 补、Sherman–Morrison ----------
print("\n[12] 分块与秩一更新")
schur = Sigma[1, 1] - Sigma[1, 0] * Sigma[0, 1] / Sigma[0, 0]
print(f"    Schur 补 13 - 6*6/4 = {schur:.0f}；|Σ| = 4 × {schur:.0f} = {det:.0f}；(Σ⁻¹)₂₂ = {Si[1, 1]:.4f} = 1/{schur:.0f}")
z = np.random.default_rng(1).standard_normal(1_000_000)
C = np.cov(z, (z**2 - 1) / np.sqrt(2))
print(f"    不是正态时：Y = (X²-1)/√2，Schur 补 {C[1, 1] - C[0, 1] ** 2 / C[0, 0]:.2f}，可是知道 X 以后 Y 的方差是 0")
G = X.T @ X
Gi = np.linalg.inv(G)
u = np.array([2.0, 1.0])                        # 第 6 天的收益
g = Gi @ u
new = Gi - np.outer(g, g) / (1 + u @ g)
print(f"    加入第 6 天 (2,1)：A⁻¹u = {g}，分母 {1 + u @ g:.2f}")
print(f"    公式更新 {show(new)}")
print(f"    重新求逆 {show(np.linalg.inv(G + np.outer(u, u)))}")
