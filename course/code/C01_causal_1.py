"""C01 因果推断 I —— 潜在结果、随机化、调整公式、因果图（DAG）、后门准则、碰撞偏倚。
场景：交易所的「VIP 返佣计划」是否真的提高了用户的交易量。
运行：python C01_causal_1.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
from itertools import combinations

import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(101)

# ---------------------------------------------------------------- [1] 六位用户的潜在结果
print("[1] 六位用户（A–C 大户，D–F 散户）的潜在结果，单位：万 USDT 月交易量")
Y0 = np.array([10, 8, 9, 2, 3, 1], float)
Y1 = np.array([12, 10, 10, 3, 3, 3], float)
tau = Y1 - Y0
print(f"    个体效应 {tau.tolist()}，ATE = {tau.mean():.4f}")
T_self = np.array([1, 1, 1, 0, 0, 0])            # 自选择：大户参加
naive = Y1[T_self == 1].mean() - Y0[T_self == 0].mean()
att = tau[T_self == 1].mean()
sel = Y0[T_self == 1].mean() - Y0[T_self == 0].mean()
print(f"    自选择分配：朴素差 = {naive:.4f} = ATT {att:.4f} + 选择偏差 {sel:.4f}")
est = []
for tr in combinations(range(6), 3):
    T = np.zeros(6, int); T[list(tr)] = 1
    est.append(Y1[T == 1].mean() - Y0[T == 0].mean())
est = np.array(est)
n1 = n0 = 3; n = 6
S1, S0, St = Y1.var(ddof=1), Y0.var(ddof=1), tau.var(ddof=1)
neyman = S1 / n1 + S0 / n0 - St / n
print(f"    全部 {len(est)} 种「3 人参加」的随机分配：估计量的均值 {est.mean():.4f}（= ATE），"
      f"方差 {est.var():.4f}；Neyman 公式 S1²/n1 + S0²/n0 − Sτ²/n = {neyman:.4f}")
print(f"    其中给出 ≥ {naive:.2f} 的分配有 {(est >= naive - 1e-9).sum()} 种（就是自选择那一种）；最小 {est.min():.2f}，最大 {est.max():.2f}")

# ---------------------------------------------------------------- [2] 大样本：自选择强度
print("[2] 10 万用户：log 资产 X ~ N(0,1)，Y(0) = 2 + 1.5X + ε，个体效应 τ_i = 0.5 + 0.3X（大户受益更多）")
N = 100_000
X = rng.normal(size=N)
y0 = 2 + 1.5 * X + rng.normal(size=N)
ti = 0.5 + 0.3 * X
y1 = y0 + ti
for kappa in [0.0, 1.0, 2.0]:
    p = 1 / (1 + np.exp(-(-0.5 + kappa * X)))
    T = rng.random(N) < p
    y = np.where(T, y1, y0)
    nv = y[T].mean() - y[~T].mean()
    print(f"    κ = {kappa:.0f}：参加率 {T.mean():.3f}；朴素差 {nv:.3f}；ATE {ti.mean():.3f}；ATT {ti[T].mean():.3f}；"
          f"选择偏差 E[Y(0)|T=1] − E[Y(0)|T=0] = {y0[T].mean() - y0[~T].mean():.3f}")

# ---------------------------------------------------------------- [3] 分层调整（算例 2）
print("[3] 分层表（算例 2）：大户 1 000 人（参加 800，均值 12.0 vs 10.5），散户 4 000 人（参加 400，均值 3.0 vs 2.2）")
n_s = np.array([1000, 4000]); n_t = np.array([800, 400]); m1 = np.array([12.0, 3.0]); m0 = np.array([10.5, 2.2])
naive3 = (n_t * m1).sum() / n_t.sum() - ((n_s - n_t) * m0).sum() / (n_s - n_t).sum()
eff = m1 - m0
ate3 = (eff * n_s).sum() / n_s.sum()
att3 = (eff * n_t).sum() / n_t.sum()
print(f"    朴素差 {naive3:.4f}；层内效应 {eff.round(4).tolist()}；调整公式 ATE {ate3:.4f}；ATT（按参加者加权）{att3:.4f}")

# ---------------------------------------------------------------- [4] Fisher 随机化检验
print("[4] Fisher 随机化检验（尖锐零假设：每个人的效应都是 0），20 人随机分 10 / 10")
yA = np.round(rng.normal(5, 2, 20), 2)
Tr = np.zeros(20, int); Tr[rng.permutation(20)[:10]] = 1
yA = yA + 1.5 * Tr
obs = yA[Tr == 1].mean() - yA[Tr == 0].mean()
perm = np.array([yA[list(c)].mean() - np.delete(yA, list(c)).mean() for c in combinations(range(20), 10)])
p_exact = (np.abs(perm) >= abs(obs) - 1e-12).mean()
res = stats.permutation_test((yA[Tr == 1], yA[Tr == 0]), lambda a, b: a.mean() - b.mean(),
                             permutation_type="independent", n_resamples=np.inf, alternative="two-sided")
tt = stats.ttest_ind(yA[Tr == 1], yA[Tr == 0])
print(f"    观测差 {obs:.3f}；精确枚举 {len(perm)} 种分配的双侧 p = {p_exact:.4f}；"
      f"scipy.stats.permutation_test p = {res.pvalue:.4f}；等方差 t 检验 p = {tt.pvalue:.4f}")

# ---------------------------------------------------------------- [5] 三种基本结构
print("[5] 链、叉、对撞：X 与 Y 的相关系数（不控制 / 控制 M，即对 M 回归后的偏相关）")
def pcorr(a, b, c):
    ra = a - np.polyval(np.polyfit(c, a, 1), c); rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return np.corrcoef(ra, rb)[0, 1]
n5 = 50_000
e = rng.normal(size=(3, n5))
Xc = e[0]; Mc = 0.8 * Xc + e[1]; Yc = 0.8 * Mc + e[2]               # 链 X→M→Y
Mf = e[0]; Xf = 0.8 * Mf + e[1]; Yf = 0.8 * Mf + e[2]               # 叉 X←M→Y
Xk = e[0]; Yk = e[1]; Mk = 0.8 * Xk + 0.8 * Yk + e[2]               # 对撞 X→M←Y
for name, (x, m, y) in {"链 X→M→Y": (Xc, Mc, Yc), "叉 X←M→Y": (Xf, Mf, Yf), "对撞 X→M←Y": (Xk, Mk, Yk)}.items():
    print(f"    {name}：corr(X,Y) = {np.corrcoef(x, y)[0, 1]:+.3f}；控制 M 后 {pcorr(x, y, m):+.3f}")
print(f"    理论值：链 0.64/√(0.64·1.64+1) = {0.64 / np.sqrt(0.64 * 1.64 + 1):.3f}；"
      f"叉 0.64/1.64 = {0.64 / 1.64:.3f}；对撞控制 M 后 −0.64/(1+0.64) = {-0.64 / 1.64:.3f}")

# ---------------------------------------------------------------- [6] 线性结构因果模型与后门准则
print("[6] 线性结构因果模型（变量顺序 Z I U1 U2 T M Y C W），T 对 Y 的总效应 = 0.3 + 0.7×0.5 = 0.65")
names = ["Z", "I", "U1", "U2", "T", "M", "Y", "C", "W"]
k = {v: i for i, v in enumerate(names)}
B = np.zeros((9, 9))                                   # X = B X + e，B[i, j] 为 j → i 的系数
for (a, b), w in {("Z", "T"): 0.8, ("I", "T"): 0.5, ("U1", "T"): 0.6, ("T", "M"): 0.7, ("T", "Y"): 0.3, ("M", "Y"): 0.5,
                  ("Z", "Y"): 1.0, ("U2", "Y"): 0.6, ("T", "C"): 0.6, ("Y", "C"): 0.6, ("U1", "W"): 0.8, ("U2", "W"): 0.8}.items():
    B[k[b], k[a]] = w
A = np.linalg.inv(np.eye(9) - B)
Sigma = A @ A.T                                         # 所有误差项方差为 1
def pop_coef(S):
    idx = [k["T"]] + [k[s] for s in S]
    return np.linalg.solve(Sigma[np.ix_(idx, idx)], Sigma[idx, k["Y"]])[0]
n6 = 20_000
E = rng.normal(size=(n6, 9))
D = E @ A.T
for S in [[], ["Z"], ["Z", "I"], ["Z", "M"], ["Z", "C"], ["Z", "W"], ["I"]]:
    cols = [k["T"]] + [k[s] for s in S]
    lr = LinearRegression().fit(D[:, cols], D[:, k["Y"]])
    Xd = np.column_stack([np.ones(n6), D[:, cols]])
    bh, *_ = np.linalg.lstsq(Xd, D[:, k["Y"]], rcond=None)
    resid = D[:, k["Y"]] - Xd @ bh
    se = np.sqrt(resid.var(ddof=Xd.shape[1]) * np.linalg.inv(Xd.T @ Xd)[1, 1])
    print(f"    调整 {{{', '.join(S)}}}：".ljust(16) + f"总体值 {pop_coef(S):.4f}；样本 OLS {bh[1]:.4f}（sklearn {lr.coef_[0]:.4f}），标准误 {se:.4f}")

# ---------------------------------------------------------------- [7] 选择偏倚（Berkson）
print("[7] 项目的技术分与营销热度独立，只有两者之和 > c 的项目被交易所上架：上架项目中的相关系数")
a7, b7 = rng.normal(size=(2, 200_000))
for c in [-10, 0.0, 1.0, 2.0]:
    s = a7 + b7 > c
    print(f"    c = {c:+.0f}：上架比例 {s.mean():.3f}，相关系数 {np.corrcoef(a7[s], b7[s])[0, 1]:+.3f}")

# ---------------------------------------------------------------- [8] 遗漏变量偏差公式
print("[8] Y = τT + γZ + ε，T = δZ + u（Var Z = Var u = 1）：只对 T 回归的斜率 = τ + γ·δ/(δ² + 1)")
for tau8, g, d in [(0.5, 1.0, 0.8), (0.5, -1.0, 0.8), (0.0, 2.0, 1.5)]:
    Z8 = rng.normal(size=200_000); T8 = d * Z8 + rng.normal(size=200_000); Y8 = tau8 * T8 + g * Z8 + rng.normal(size=200_000)
    sl = np.polyfit(T8, Y8, 1)[0]
    print(f"    τ={tau8}, γ={g:+}, δ={d}：模拟斜率 {sl:.4f}；公式 {tau8 + g * d / (d * d + 1):.4f}")

# ---------------------------------------------------------------- [9] 条件 vs 干预
print("[9] 资产 Z 同时提高杠杆 T 与收益 Y：E[Y | T=t] 的斜率 vs E[Y | do(T=t)] 的斜率")
Z9 = rng.normal(size=200_000)
T9 = 2 + 1.5 * Z9 + rng.normal(size=200_000)
Y9 = -0.4 * T9 + 2.0 * Z9 + rng.normal(size=200_000)
obs_slope = np.polyfit(T9, Y9, 1)[0]
T9d = np.full_like(Z9, 3.0); Y9d3 = (-0.4 * T9d + 2.0 * Z9 + rng.normal(size=200_000)).mean()
T9d = np.full_like(Z9, 2.0); Y9d2 = (-0.4 * T9d + 2.0 * Z9 + rng.normal(size=200_000)).mean()
print(f"    观测数据的回归斜率 {obs_slope:.3f}（公式 −0.4 + 2·1.5/(1.5²+1) = {-0.4 + 3 / 3.25:.3f}）；"
      f"干预：E[Y|do(T=3)] − E[Y|do(T=2)] = {Y9d3 - Y9d2:.3f}（真值 −0.4）")
