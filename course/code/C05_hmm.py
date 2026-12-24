"""C05 隐马尔可夫模型与体制切换 —— 马尔可夫链、前向算法、前向–后向平滑、Viterbi、Baum–Welch（EM）、
状态数选择、Hamilton 体制切换与「平滑概率的前视偏差」、多步预测与混合分布的 VaR。
场景：加密市场的「平静」与「动荡」两种体制。
运行：python C05_hmm.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
from itertools import product

import numpy as np
from scipy import stats
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(505)

# ---------------------------------------------------------------- [1] 马尔可夫链
print("[1] 马尔可夫链：平静 → 平静 0.98，动荡 → 动荡 0.95")
A = np.array([[0.98, 0.02], [0.05, 0.95]])
w, V = np.linalg.eig(A.T)
pi = np.real(V[:, np.argmin(np.abs(w - 1))]); pi /= pi.sum()
print(f"    平稳分布 π = {pi.round(4).tolist()}（公式 (0.05, 0.02)/0.07 = ({0.05 / 0.07:.4f}, {0.02 / 0.07:.4f})）")
print(f"    期望持续时间 1/(1−p_ii)：平静 {1 / 0.02:.0f} 天，动荡 {1 / 0.05:.0f} 天")
for k in [1, 10, 50, 200]:
    print(f"    从平静出发 {k:>3} 天后处于动荡的概率 {np.linalg.matrix_power(A, k)[0, 1]:.4f}")
print(f"    第二大特征值 {sorted(np.abs(w))[0]:.2f} = 0.98 + 0.95 − 1；收敛速度 ∝ 0.93^k")

# ---------------------------------------------------------------- [2] 手算算例
print("[2] 算例：两个状态（平静 C、动荡 T），观测为「小波动 s / 大波动 L」，序列 s, L, L")
pi0 = np.array([0.5, 0.5]); A2 = np.array([[0.9, 0.1], [0.2, 0.8]])
B = {"s": np.array([0.8, 0.3]), "L": np.array([0.2, 0.7])}
obs = ["s", "L", "L"]
alpha = []
a = pi0 * B[obs[0]]
alpha.append(a)
for o in obs[1:]:
    a = (a @ A2) * B[o]
    alpha.append(a)
for t, a in enumerate(alpha, 1):
    print(f"    α_{t} = {a.round(5).tolist()}，和 = {a.sum():.5f}；滤波概率 P(T | y_1:{t}) = {a[1] / a.sum():.4f}")
lik = alpha[-1].sum()
beta = [np.ones(2)]
for o in reversed(obs[1:]):
    beta.insert(0, A2 @ (B[o] * beta[0]))
for t in range(3):
    g = alpha[t] * beta[t] / lik
    print(f"    β_{t + 1} = {beta[t].round(4).tolist()}；平滑概率 P(T | y_1:3) = {g[1]:.4f}")
paths = {}
for s in product([0, 1], repeat=3):
    p = pi0[s[0]] * B[obs[0]][s[0]]
    for t in range(1, 3):
        p *= A2[s[t - 1], s[t]] * B[obs[t]][s[t]]
    paths["".join("CT"[i] for i in s)] = p
print(f"    穷举 8 条路径：似然 = Σ = {sum(paths.values()):.5f}（前向算法 {lik:.5f}）；最可能路径 {max(paths, key=paths.get)}，概率 {max(paths.values()):.5f}")
d = np.log(pi0 * B[obs[0]]); bp = []
for o in obs[1:]:
    M = d[:, None] + np.log(A2)
    bp.append(M.argmax(0)); d = M.max(0) + np.log(B[o])
path = [int(d.argmax())]
for b in reversed(bp):
    path.insert(0, int(b[path[0]]))
print(f"    Viterbi：{''.join('CT'[i] for i in path)}，概率 {np.exp(d.max()):.5f}")
print(f"    逐点最可能（平滑概率 > 0.5）：{''.join('CT'[int(alpha[t][1] * beta[t][1] / lik > 0.5)] for t in range(3))}")

# ---------------------------------------------------------------- [3] 高斯 HMM：滤波、平滑、Viterbi
mu, sd = np.array([0.1, -0.3]), np.array([1.5, 5.0])        # 日收益（%）


def simulate(n, A, mu, sd, rng):
    s = np.empty(n, int); s[0] = 0
    for t in range(1, n):
        s[t] = rng.random() < A[s[t - 1], 1]
    return s, rng.normal(mu[s], sd[s])


def forward_backward(y, pi0, A, mu, sd):
    n, K = len(y), len(pi0)
    E = stats.norm.pdf(y[:, None], mu, sd)
    al, c = np.empty((n, K)), np.empty(n)
    a = pi0 * E[0]; c[0] = a.sum(); al[0] = a / c[0]
    for t in range(1, n):
        a = (al[t - 1] @ A) * E[t]; c[t] = a.sum(); al[t] = a / c[t]
    be = np.ones((n, K))
    for t in range(n - 2, -1, -1):
        be[t] = A @ (E[t + 1] * be[t + 1]) / c[t + 1]
    g = al * be
    xi = al[:-1, :, None] * A[None] * (E[1:] * be[1:])[:, None, :] / c[1:, None, None]
    return al, g, xi, np.log(c).sum()


def viterbi(y, pi0, A, mu, sd):
    lE = stats.norm.logpdf(y[:, None], mu, sd); lA = np.log(A)
    d = np.log(pi0) + lE[0]; bp = np.empty((len(y), len(pi0)), int)
    for t in range(1, len(y)):
        Mx = d[:, None] + lA; bp[t] = Mx.argmax(0); d = Mx.max(0) + lE[t]
    s = np.empty(len(y), int); s[-1] = d.argmax()
    for t in range(len(y) - 1, 0, -1):
        s[t - 1] = bp[t, s[t]]
    return s


print("[3] 高斯 HMM：平静 N(0.1%, 1.5%²)，动荡 N(−0.3%, 5%²)，n = 2000 天")
n = 2000
s, y = simulate(n, A, mu, sd, rng)
al, g, xi, ll = forward_backward(y, pi, A, mu, sd)
vit = viterbi(y, pi, A, mu, sd)
print(f"    真实处于动荡的天数比例 {s.mean():.3f}；对数似然 {ll:.2f}")
print(f"    状态判断正确率：滤波 {np.mean((al[:, 1] > 0.5) == s):.3f}，平滑 {np.mean((g[:, 1] > 0.5) == s):.3f}，Viterbi {np.mean(vit == s):.3f}")
naive = (np.abs(y) > 4.0).astype(int)
print(f"    对照：只看当天 |收益| > 4% 判为动荡 {np.mean(naive == s):.3f}；切换次数 真实 {np.sum(np.diff(s) != 0)}，Viterbi {np.sum(np.diff(vit) != 0)}，单日阈值 {np.sum(np.diff(naive) != 0)}")
starts = np.flatnonzero(np.diff(s) == 1) + 1
lags = [next((k for k in range(60) if t + k < n and al[t + k, 1] > 0.5), np.nan) for t in starts]
print(f"    进入动荡后，滤波概率超过 0.5 的延迟：中位数 {np.nanmedian(lags):.0f} 天（{len(starts)} 次进入）")

# ---------------------------------------------------------------- [4] Baum–Welch
def baum_welch(y, K, init, iters=200, tol=1e-8):
    pi0, A, mu, sd = init
    hist = []
    for _ in range(iters):
        al, g, xi, ll = forward_backward(y, pi0, A, mu, sd)
        hist.append(ll)
        pi0 = g[0]
        A = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
        mu = (g * y[:, None]).sum(0) / g.sum(0)
        sd = np.sqrt((g * (y[:, None] - mu) ** 2).sum(0) / g.sum(0))
        if len(hist) > 1 and hist[-1] - hist[-2] < tol:
            break
    return (pi0, A, mu, sd), hist


print("[4] Baum–Welch（EM）：从粗糙的初值出发")
init = (np.array([0.5, 0.5]), np.array([[0.9, 0.1], [0.1, 0.9]]), np.array([0.0, 0.0]), np.array([1.0, 3.0]))
(p_, A_, mu_, sd_), hist = baum_welch(y, 2, init)
print(f"    迭代 {len(hist)} 次；对数似然 {hist[0]:.2f} → {hist[-1]:.2f}；单调不减：{bool(np.all(np.diff(hist) > -1e-6))}")
print(f"    估计 A = {A_.round(4).tolist()}（真值 {A.tolist()}）")
print(f"    估计 μ = {mu_.round(3).tolist()}，σ = {sd_.round(3).tolist()}（真值 {mu.tolist()}，{sd.tolist()}）")
gm = GaussianMixture(n_components=2, random_state=0).fit(y[:, None])
lab = gm.predict(y[:, None]); hi = np.argmax(gm.covariances_.ravel())
print(f"    对照：忽略时间顺序的高斯混合（sklearn）判断正确率 {np.mean((lab == hi) == s):.3f}；HMM 平滑 {np.mean((forward_backward(y, p_, A_, mu_, sd_)[1][:, 1] > 0.5) == s):.3f}")

# ---------------------------------------------------------------- [5] 多个初值
print("[5] 随机初值：K = 2 时标签可能互换；K = 3 时 500 轮后各初值停在不同的地方（有的是局部极大，更多是还没收敛）")
for k in range(4):
    r = np.random.default_rng(k)
    ini = (np.array([0.5, 0.5]), np.array([[0.7, 0.3], [0.3, 0.7]]), r.normal(0, 2, 2), r.uniform(0.5, 6, 2))
    (_, _, m_, s_), h = baum_welch(y, 2, ini)
    print(f"    K = 2，初值 {k}：对数似然 {h[-1]:.2f}，σ̂ = {s_.round(2).tolist()}（顺序即状态标签）")
lls = []
for k in range(10):
    r = np.random.default_rng(50 + k)
    ini = (np.full(3, 1 / 3), r.dirichlet(np.ones(3) * 2, 3), r.normal(0, 1, 3), r.uniform(0.5, 6, 3))
    (_, _, m_, s_), h = baum_welch(y, 3, ini, iters=500)
    lls.append(h[-1])
    print(f"    K = 3，初值 {k}：对数似然 {h[-1]:.2f}，σ̂ = {np.sort(s_).round(2).tolist()}")
print(f"    K = 3 的不同最终值：{sorted(set(float(v) for v in np.round(lls, 1)))}")

# ---------------------------------------------------------------- [6] 状态数
print("[6] 用 BIC 选择状态数 K（参数个数 = (K−1) + K(K−1) + 2K）")
for K in [1, 2, 3]:
    best = -np.inf
    for k in range(5):
        r = np.random.default_rng(100 + k)
        ini = (np.full(K, 1 / K), np.full((K, K), 0.1 / max(K - 1, 1)) * (1 - np.eye(K)) + 0.9 * np.eye(K) if K > 1 else np.ones((1, 1)),
               np.quantile(y, (np.arange(K) + 0.5) / K) * 0.1, np.sort(r.uniform(1, 5, K)))
        best = max(best, baum_welch(y, K, ini, iters=300)[1][-1])
    npar = (K - 1) + K * (K - 1) + 2 * K
    print(f"    K = {K}：对数似然 {best:.2f}，参数 {npar}，BIC = {-2 * best + npar * np.log(n):.2f}")

# ---------------------------------------------------------------- [7] 体制切换策略与前视偏差
print("[7] 降杠杆规则：动荡概率 > 0.5 时空仓，否则满仓；用滤波概率（实时可得）vs 平滑概率（用了未来）")
al, g, _, _ = forward_backward(y, p_, A_, mu_, sd_)
pos_f = np.r_[1, (al[:-1, 1] <= 0.5).astype(float)]      # 用昨天收盘时的滤波概率决定今天的仓位
pos_s = (g[:, 1] <= 0.5).astype(float)                   # 用平滑概率（包含今天及以后的信息）
def summ(r):
    return f"年化收益 {r.mean() * 365:.1f}%，年化波动 {r.std() * np.sqrt(365):.1f}%，夏普 {r.mean() / r.std() * np.sqrt(365):.2f}，累计收益的最大回撤 {np.max(np.maximum.accumulate(np.cumsum(r)) - np.cumsum(r)):.0f} 个百分点"
print(f"    买入持有：{summ(y)}")
print(f"    滤波概率：{summ(pos_f * y)}")
print(f"    平滑概率（前视偏差）：{summ(pos_s * y)}")

# ---------------------------------------------------------------- [8] 预测
print("[8] 多步预测：P(s_{t+h}) = P(s_t | y_1:t) A^h；预测分布是两个正态的混合")
pt = np.array([0.3, 0.7])
for h in [1, 5, 20, 100]:
    ph = pt @ np.linalg.matrix_power(A, h)
    print(f"    h = {h:>3}：P(动荡) = {ph[1]:.4f}")
def mix_q(p, q):
    f = lambda x: p[0] * stats.norm.cdf(x, mu[0], sd[0]) + p[1] * stats.norm.cdf(x, mu[1], sd[1]) - q
    from scipy.optimize import brentq
    return brentq(f, -50, 50)
for p1 in [0.05, 0.5, 0.95]:
    p = np.array([1 - p1, p1])
    m = p @ mu; v = p @ (sd ** 2 + mu ** 2) - m ** 2
    print(f"    P(动荡) = {p1:.2f}：混合分布 1% VaR = {-mix_q(p, 0.01):.2f}%；同均值方差的正态 1% VaR = {-(m + np.sqrt(v) * stats.norm.ppf(0.01)):.2f}%")
