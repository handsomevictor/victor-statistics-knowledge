"""C14 大语言模型训练 II：Bradley–Terry 奖励模型、KL 正则化的最优策略、奖励过度优化、
策略梯度 / PPO 加 KL 惩罚、DPO、LLM 评估的统计学（胜率、Elo / BT 评分、位置偏差、bootstrap、污染）。

玩具设定：一个「策略」就是有限个候选回答上的概率分布（相当于固定一个提示 x 的情形），
回答用少量特征描述，人类偏好由隐藏的真实奖励按 Bradley–Terry 模型生成。
只用 numpy / scipy / sklearn。
"""
import numpy as np
from scipy import optimize, stats
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(14)
np.set_printoptions(precision=4, suppress=True)


def gibbs(logp_ref, r, beta):
    """KL 正则化目标的闭式最优策略 π*(y) ∝ π_ref(y) exp(r(y)/β)。返回 (π*, log Z)。"""
    a = logp_ref + r / beta
    lz = logsumexp(a)
    return np.exp(a - lz), lz


def kl(p, q):
    m = p > 0
    return float(np.sum(p[m] * (np.log(p[m]) - np.log(q[m]))))


# ---------------------------------------------------------------
print("[1] 手算：Bradley–Terry 概率、损失与梯度（r_A = 1.2, r_B = 0.4，标注者选了 A）")
rA, rB = 1.2, 0.4
p = expit(rA - rB)
print(f"    P(A ≻ B) = σ(0.8) = {p:.4f}；损失 −log σ(0.8) = {-np.log(p):.4f}；∂损失/∂r_A = −(1−p) = {-(1 - p):.4f}，∂/∂r_B = {1 - p:.4f}")
print(f"    若标注者选了 B：损失 −log σ(−0.8) = {-np.log(1 - p):.4f}")
n = 400_000
gA, gB = rng.gumbel(size=n), rng.gumbel(size=n)
print(f"    随机效用 U = r + Gumbel 噪声：模拟 P(U_A > U_B) = {np.mean(rA + gA > rB + gB):.4f}（logistic 理论 {p:.4f}）")
zA, zB = rng.standard_normal(n), rng.standard_normal(n)
print(f"    若噪声为 N(0,1)（Thurstone）：模拟 {np.mean(rA + zA > rB + zB):.4f}，理论 Φ(0.8/√2) = {stats.norm.cdf(0.8 / np.sqrt(2)):.4f}")

# ---------------------------------------------------------------
print("\n[2] 奖励模型：特征差上的逻辑回归（无截距）")
d = 4
w_true = np.array([1.0, -0.6, 0.8, 0.0])
K = 300
Phi = rng.standard_normal((K, d))          # 每个候选回答的特征


def make_pairs(n, rng, temp=1.0):
    i = rng.integers(0, K, n); j = rng.integers(0, K, n)
    keep = i != j; i, j = i[keep], j[keep]
    dX = Phi[i] - Phi[j]
    pij = expit(dX @ w_true / temp)
    y = (rng.random(len(i)) < pij).astype(int)   # 1 = 第一个回答被偏好
    return dX, y, pij


def newton_bt(dX, y, iters=30, ridge=1e-8):
    w = np.zeros(dX.shape[1])
    for _ in range(iters):
        p_ = expit(dX @ w)
        g = dX.T @ (y - p_) - ridge * w
        H = (dX * (p_ * (1 - p_))[:, None]).T @ dX + ridge * np.eye(len(w))
        w = w + np.linalg.solve(H, g)
    return w


Xte, yte, pte = make_pairs(20000, rng)
bayes_acc = np.mean(np.maximum(pte, 1 - pte))
print(f"    准确率上限 E[max(p,1−p)] = {bayes_acc:.4f}")
for N in [50, 200, 1000, 5000]:
    X, y, _ = make_pairs(N, rng)
    w = newton_bt(X, y)
    acc = np.mean((Xte @ w > 0) == (yte == 1))
    ll = -np.mean(yte * np.log(expit(Xte @ w)) + (1 - yte) * np.log(1 - expit(Xte @ w)))
    print(f"    N={N:>5} 对：ŵ = {w}，测试准确率 {acc:.4f}，测试对数损失 {ll:.4f}")
X, y, _ = make_pairs(1000, rng)
w_nt = newton_bt(X, y)
sk = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-10, max_iter=1000).fit(X, y)
print(f"    N=1000：手写牛顿法 ŵ = {w_nt}；sklearn LogisticRegression ŵ = {sk.coef_[0]}，最大差 {np.max(np.abs(w_nt - sk.coef_[0])):.2e}")
pp = expit(Xte @ w_nt)
bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(pp, bins) - 1, 0, 9)
ece = sum(np.mean(idx == b) * abs(pp[idx == b].mean() - yte[idx == b].mean()) for b in range(10) if np.any(idx == b))
print(f"    校准：ECE = {ece:.4f}；p̂ ≥ 0.9 的箱：预测 {pp[idx == 9].mean():.3f}，实际 {yte[idx == 9].mean():.3f}")
r_hat = Phi @ w_nt; r_true = Phi @ w_true
print(f"    corr(r̂, r*) = {np.corrcoef(r_hat, r_true)[0, 1]:.4f}（截距在差分中消掉，不可识别）")

# ---------------------------------------------------------------
print("\n[3] 手算：KL 正则化的最优策略（3 个回答，π_ref = (0.5, 0.3, 0.2)，r = (0, 1, 2)）")
pref3 = np.array([0.5, 0.3, 0.2]); r3 = np.array([0.0, 1.0, 2.0])
for beta in [0.5, 1.0, 2.0, 10.0]:
    pi, lz = gibbs(np.log(pref3), r3, beta)
    J = pi @ r3 - beta * kl(pi, pref3)
    print(f"    β={beta:>4}：π* = {pi}，E[r] = {pi @ r3:.4f}，KL(π*‖π_ref) = {kl(pi, pref3):.4f}，目标值 {J:.4f} = β·log Z = {beta * lz:.4f}")
pi1, _ = gibbs(np.log(pref3), r3, 1.0)
print(f"    β=1 逐项：π_ref·e^r = {pref3 * np.exp(r3)}，Z = {np.sum(pref3 * np.exp(r3)):.4f}")
obj = lambda th: -(np.exp(th - logsumexp(th)) @ r3 - 1.0 * kl(np.exp(th - logsumexp(th)), pref3))
res = optimize.minimize(obj, np.zeros(3), method="BFGS")
print(f"    数值最大化（softmax 参数化，BFGS）：π = {np.exp(res.x - logsumexp(res.x))}，与闭式的最大差 {np.max(np.abs(np.exp(res.x - logsumexp(res.x)) - pi1)):.1e}")

# ---------------------------------------------------------------
print("\n[4] 奖励–KL 前沿：KL 正则化最优策略 vs best-of-n（50 个回答）")
K4 = 50
r4 = rng.standard_normal(K4)
lp4 = np.log(rng.dirichlet(np.ones(K4) * 2))
print("    β       KL      E[r]   |   n    KL(精确)  log n−(n−1)/n   E[r]")
o = np.argsort(r4); F = np.cumsum(np.exp(lp4[o]))
for beta, nn in zip([2.0, 1.0, 0.5, 0.25, 0.1], [2, 4, 8, 16, 64]):
    pi, _ = gibbs(lp4, r4, beta)
    Fprev = np.concatenate([[0], F[:-1]])
    pbon = np.zeros(K4); pbon[o] = F ** nn - Fprev ** nn          # n 个样本中最大者的分布
    print(f"    {beta:<5} {kl(pi, np.exp(lp4)):7.3f}  {pi @ r4:6.3f}   | {nn:>3}  {kl(pbon, np.exp(lp4)):7.3f}   {np.log(nn) - (nn - 1) / nn:7.3f}     {pbon @ r4:6.3f}")
for nn in [4, 16]:
    pbon = np.zeros(K4); Fprev = np.concatenate([[0], F[:-1]]); pbon[o] = F ** nn - Fprev ** nn
    kb = kl(pbon, np.exp(lp4))
    bet = optimize.brentq(lambda b: kl(gibbs(lp4, r4, b)[0], np.exp(lp4)) - kb, 1e-3, 100)
    print(f"    同样的 KL = {kb:.3f}：BoN(n={nn}) 的 E[r] = {pbon @ r4:.4f}，KL 正则化最优策略（β={bet:.3f}）的 E[r] = {gibbs(lp4, r4, bet)[0] @ r4:.4f}")

# ---------------------------------------------------------------
print("\n[5] 奖励过度优化（Goodhart）：回答特征 (q, ℓ) ~ π_ref = N(0, I)，真实奖励 r* = q + ℓ − 0.5ℓ²")
c1, c2 = 1.0, 0.5
n5 = 2000
Z5 = rng.standard_normal((2 * n5, 2))                  # 从 π_ref 抽回答，两两组成偏好对
Fa, Fb = Z5[:n5], Z5[n5:]
rtrue = lambda F: F[:, 0] + c1 * F[:, 1] - c2 * F[:, 1] ** 2
y5 = (rng.random(n5) < expit(rtrue(Fa) - rtrue(Fb))).astype(int)
a5, b5 = newton_bt(Fa - Fb, y5)
print(f"    线性代理：r̂ = {a5:.3f}·q + {b5:.3f}·ℓ")


def tilt(t, a, b, c=0.0):
    """π_t ∝ π_ref · exp(t·r̂)，r̂ = a q + b ℓ + c ℓ²（t = 1/β）。q 方向：N(ta, 1)；ℓ 方向：精度 1−2tc 的正态。"""
    lam = 1 - 2 * t * c
    mq, ml, vl = t * a, t * b / lam, 1 / lam
    KL = mq ** 2 / 2 + (vl + ml ** 2 - 1 + np.log(lam)) / 2
    Etrue = mq + c1 * ml - c2 * (vl + ml ** 2)
    Eprox = a * mq + b * ml + c * (vl + ml ** 2)
    return KL, Eprox, Etrue, ml


ts = np.linspace(0, 4, 401)
G = np.array([tilt(t, a5, b5) for t in ts])
k_star = np.argmax(G[:, 2]); d = np.sqrt(G[:, 0])
for t in [0, 0.5, 1.5, ts[k_star], 4.0]:
    KL_, Ep, Et, ml = tilt(t, a5, b5)
    print(f"    β={1 / t if t > 0 else np.inf:6.3f}：KL={KL_:6.3f}，√KL={np.sqrt(KL_):5.3f}，代理奖励 {Ep:6.3f}，真实奖励 {Et:6.3f}，平均 ℓ {ml:5.3f}"
          + ("  ← 真实奖励最高" if t == ts[k_star] else ""))
print(f"    代理单调上升：{bool(np.all(np.diff(G[:, 1]) > 0))}；真实奖励峰值在 KL ≈ {G[k_star, 0]:.2f}（β ≈ {1 / ts[k_star]:.2f}）")
coef = np.polyfit(d, G[:, 2] - G[0, 2], 2)
print(f"    真实奖励增量 = {coef[1]:.3f}·d − {-coef[0]:.3f}·d²，d = √KL（残差 {np.max(np.abs(np.polyval(coef, d) - (G[:, 2] - G[0, 2]))):.1e}）")
# 蒙特卡洛核对闭式：从 π_ref 抽大量样本、按 exp(t·r̂) 重加权
t0 = 0.5; S = rng.standard_normal((400000, 2)); lw = t0 * (a5 * S[:, 0] + b5 * S[:, 1]); wgt = np.exp(lw - lw.max()); wgt /= wgt.sum()
print(f"    重加权 MC（β=2）：真实奖励 {wgt @ rtrue(S):.3f}（闭式 {tilt(t0, a5, b5)[2]:.3f}），KL {np.sum(wgt * np.log(wgt * len(wgt))):.3f}（闭式 {tilt(t0, a5, b5)[0]:.3f}）")
F5q = np.column_stack([Fa, Fa[:, 1] ** 2]) - np.column_stack([Fb, Fb[:, 1] ** 2])
a5q, b5q, c5q = newton_bt(F5q, y5)
print(f"    加入 ℓ²：r̂ = {a5q:.3f}q + {b5q:.3f}ℓ {c5q:+.3f}ℓ²；β=0.25 时真实奖励 {tilt(4.0, a5q, b5q, c5q)[2]:.3f}（线性代理 {tilt(4.0, a5, b5)[2]:.3f}）")

# ---------------------------------------------------------------
print("\n[6] 策略梯度 + KL 惩罚：REINFORCE 与 PPO-clip 收敛到闭式最优 π*（5 个回答，β = 0.5）")
pref6 = np.array([0.35, 0.25, 0.20, 0.12, 0.08]); r6 = np.array([0.0, 0.5, 1.0, 1.5, 2.0]); beta6 = 0.5
pistar6, lz6 = gibbs(np.log(pref6), r6, beta6)
print(f"    闭式 π* = {pistar6}，最优目标值 β log Z = {beta6 * lz6:.4f}")


def softmax(t): e = np.exp(t - t.max()); return e / e.sum()


def run_reinforce(rng, T=600, B=64, lr=0.15, baseline=True):
    th = np.log(pref6).copy(); tv = []
    for t in range(T):
        pi = softmax(th); ys = rng.choice(5, size=B, p=pi)
        R = r6[ys] - beta6 * (np.log(pi[ys]) - np.log(pref6[ys]))     # 奖励减去 KL 惩罚（单步 = 整个序列）
        A = R - R.mean() if baseline else R
        g = np.zeros(5)
        for y_, a_ in zip(ys, A):
            g += a_ * (np.eye(5)[y_] - pi)                                # ∇θ log softmax = e_y − π
        th += lr * g / B; tv.append(0.5 * np.abs(softmax(th) - pistar6).sum())
    return softmax(th), np.array(tv)


def run_ppo(rng, T=150, B=64, lr=0.15, epochs=4, eps=0.2):
    th = np.log(pref6).copy(); tv = []
    for t in range(T):
        old = softmax(th); ys = rng.choice(5, size=B, p=old)
        R = r6[ys] - beta6 * (np.log(old[ys]) - np.log(pref6[ys])); A = R - R.mean()
        for _ in range(epochs):
            pi = softmax(th); rho = pi[ys] / old[ys]
            active = ((A > 0) & (rho < 1 + eps)) | ((A < 0) & (rho > 1 - eps))   # 未被截断的样本才有梯度
            g = np.zeros(5)
            for y_, a_, rh, ac in zip(ys, A, rho, active):
                if ac: g += a_ * rh * (np.eye(5)[y_] - pi)
            th += lr * g / B
        tv.append(0.5 * np.abs(softmax(th) - pistar6).sum())
    return softmax(th), np.array(tv)


pi_rf, tv_rf = run_reinforce(np.random.default_rng(1))
pi_rf0, tv_rf0 = run_reinforce(np.random.default_rng(1), baseline=False)
pi_pp, tv_pp = run_ppo(np.random.default_rng(1))
print(f"    REINFORCE（带基线，600 步）：π = {pi_rf}，TV(π, π*) = {tv_rf[-1]:.4f}；最后 100 步平均 TV {tv_rf[-100:].mean():.4f}")
print(f"    REINFORCE（不带基线）：最后 100 步平均 TV {tv_rf0[-100:].mean():.4f}")
print(f"    PPO-clip（150 轮 × 4 个 epoch）：π = {pi_pp}，TV(π, π*) = {tv_pp[-1]:.4f}")
# 逐 token KL：两步「序列」，词表 3
p1 = np.array([0.5, 0.3, 0.2]); q1 = np.array([0.4, 0.4, 0.2])
P2 = np.array([[0.6, 0.2, 0.2], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]]); Q2 = np.array([[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]])
joint_p = (p1[:, None] * P2).ravel(); joint_q = (q1[:, None] * Q2).ravel()
chain = kl(p1, q1) + sum(p1[a] * kl(P2[a], Q2[a]) for a in range(3))
y1 = rng.choice(3, size=200000, p=p1); y2 = np.array([rng.choice(3, p=P2[a]) for a in y1[:20000]])
tok = np.log(p1[y1[:20000]] / q1[y1[:20000]]) + np.log(P2[y1[:20000], y2] / Q2[y1[:20000], y2])
print(f"    逐 token KL 求和：序列 KL = {kl(joint_p, joint_q):.4f}；链式法则 KL(第1步) + E[KL(第2步)] = {chain:.4f}；采样的逐 token 对数比之和的均值 {tok.mean():.4f}")
# KL 估计量（Schulman 2020）：y ~ π，ratio = π_ref/π
ys = rng.choice(5, size=100000, p=pistar6); ratio = pref6[ys] / pistar6[ys]
k1, k2, k3 = -np.log(ratio), 0.5 * np.log(ratio) ** 2, (ratio - 1) - np.log(ratio)
print(f"    KL(π*‖π_ref) 真值 {kl(pistar6, pref6):.4f}；单样本估计量均值 / 标准差：k1 {k1.mean():.4f}/{k1.std():.3f}（{np.mean(k1 < 0):.0%} 的样本为负），"
      f"k2 {k2.mean():.4f}/{k2.std():.3f}（有偏），k3 {k3.mean():.4f}/{k3.std():.3f}（无偏且 ≥ 0）")

# ---------------------------------------------------------------
print("\n[7] DPO：直接从偏好对优化策略；隐式奖励 β log(π_θ/π_ref) 与 BT 奖励只差一个常数")
y_w, y_l = 0.30, 0.20
m = 0.1 * (np.log(0.30 / 0.25) - np.log(0.20 / 0.25))
print(f"    手算一对：β=0.1，π_θ(y_w)=0.30、π_ref(y_w)=0.25，π_θ(y_l)=0.20、π_ref(y_l)=0.25：隐式奖励差 = 0.1·(log1.2 − log0.8) = {m:.5f}，"
      f"损失 −log σ = {-np.log(expit(m)):.4f}，梯度权重 σ(−差) = {expit(-m):.4f}")
K7 = 8
r7 = np.array([-1.0, -0.5, 0.0, 0.3, 0.6, 1.0, 1.4, 2.0])
lpref7 = np.log(rng.dirichlet(np.ones(K7) * 3))
n7 = 3000
a7 = rng.integers(0, K7, n7); b7 = rng.integers(0, K7, n7); keep = a7 != b7; a7, b7 = a7[keep], b7[keep]
win_a = rng.random(len(a7)) < expit(r7[a7] - r7[b7])
W7 = np.where(win_a, a7, b7); L7 = np.where(win_a, b7, a7)


def bt_nll(rr):
    return -np.sum(np.log(expit(rr[W7] - rr[L7]))) + 1e-9 * np.sum(rr ** 2)


r_bt = optimize.minimize(bt_nll, np.zeros(K7), method="L-BFGS-B").x
for beta in [0.1, 1.0]:
    def dpo_loss(th, beta=beta):
        lp = th - logsumexp(th)
        h = beta * ((lp[W7] - lpref7[W7]) - (lp[L7] - lpref7[L7]))
        return -np.sum(np.log(expit(h)))
    def dpo_grad(th, beta=beta):
        lp = th - logsumexp(th); pi = np.exp(lp)
        h = beta * ((lp[W7] - lpref7[W7]) - (lp[L7] - lpref7[L7])); wgt = expit(-h) * beta
        g = np.zeros(K7); np.add.at(g, W7, -wgt); np.add.at(g, L7, wgt)
        return g - pi * g.sum()                               # 链式法则穿过 log-softmax
    th = optimize.minimize(dpo_loss, lpref7.copy(), jac=dpo_grad, method="L-BFGS-B", options={"gtol": 1e-10, "maxiter": 5000}).x
    lp = th - logsumexp(th); r_impl = beta * (lp - lpref7)
    diff = r_impl - r_bt
    pi_rlhf, _ = gibbs(lpref7, r_bt, beta)
    print(f"    β={beta}：隐式奖励 − BT 奖励 = {diff}（标准差 {diff.std():.1e}，即只差常数）；"
          f"DPO 策略与「BT 奖励 + 闭式 RLHF」策略的最大差 {np.max(np.abs(np.exp(lp) - pi_rlhf)):.1e}")
print(f"    BT 奖励（中心化）{r_bt - r_bt.mean()}；真实奖励（中心化）{r7 - r7.mean()}")
# 确定性偏好下 DPO 的隐式奖励差会一直增大
lr_, h = 1.0, 0.0
traj = []
for t in range(1, 10001):
    h += lr_ * expit(-h)          # 对差 h 做梯度下降：∂(−log σ(h))/∂h = −σ(−h)
    if t in (10, 100, 1000, 10000): traj.append(h)
print(f"    确定性偏好：隐式奖励差在 10/100/1000/10000 步后 = {np.round(traj, 2)}（按 log t 增长）")

# ---------------------------------------------------------------
print("\n[8] 评估 I：胜率与置信区间、LLM 裁判的位置偏差")
n8 = 300
delta = rng.normal(0.25, 1.0, n8)                    # 每个提示上 A 比 B 好多少（潜在质量差）
true_wr = expit(delta).mean()


def judge(first_minus_second, b, rng):
    """裁判：P(选第一个) = σ(质量差 + b)，b > 0 表示偏爱第一个位置。"""
    return (rng.random(len(first_minus_second)) < expit(first_minus_second + b)).astype(float)


b = 0.8
sA = judge(delta, b, rng)                 # A 总在第一位：A 胜 = 选了第一个
sB = 1 - judge(-delta, b, rng)            # B 总在第一位：A 胜 = 选了第二个
both = (sA + sB) / 2                      # 两种顺序各评一次取平均
print(f"    真实胜率（无偏差裁判的期望）= {true_wr:.4f}")
for nm, s in [("A 总在前", sA), ("B 总在前", sB), ("两种顺序平均", both)]:
    se = s.std(ddof=1) / np.sqrt(n8)
    boot = np.array([rng.choice(s, n8).mean() for _ in range(2000)])
    print(f"    {nm:<8}：胜率 {s.mean():.4f}，正态 95% CI [{s.mean() - 1.96 * se:.4f}, {s.mean() + 1.96 * se:.4f}]，bootstrap [{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}]")
print(f"    顺序不一致率 = {np.mean(sA != sB):.3f}")
print(f"    期望值：A 总在前 {expit(delta + b).mean():.4f}，B 总在前 {(1 - expit(-delta + b)).mean():.4f}，平均 {(0.5 * (expit(delta + b) + expit(delta - b))).mean():.4f}（被拉向 0.5）")
cov = {k: 0 for k in ["A 总在前", "两种顺序平均"]}
for rep in range(1000):
    sa = judge(delta, b, rng); sb = 1 - judge(-delta, b, rng)
    for k, s in [("A 总在前", sa), ("两种顺序平均", (sa + sb) / 2)]:
        se = s.std(ddof=1) / np.sqrt(n8); cov[k] += abs(s.mean() - true_wr) <= 1.96 * se
print(f"    95% CI 覆盖率（1000 次）：A 总在前 {cov['A 总在前'] / 1000:.3f}，两种顺序平均 {cov['两种顺序平均'] / 1000:.3f}")

# ---------------------------------------------------------------
print("\n[9] 评估 II：Elo 在线更新 vs Bradley–Terry 极大似然")
EA = 1 / (1 + 10 ** ((1600 - 1500) / 400))
print(f"    手算：R_A=1500, R_B=1600，E_A = 1/(1+10^(100/400)) = {EA:.4f}；A 胜、K=32：R_A' = 1500 + 32×(1−{EA:.4f}) = {1500 + 32 * (1 - EA):.2f}，R_B' = {1600 - 32 * (1 - EA):.2f}")
true_elo = np.array([0, 40, 80, 120, 200, 300], float)
Mm = len(true_elo); N9 = 3000
ia = rng.integers(0, Mm, N9); ib = (ia + rng.integers(1, Mm, N9)) % Mm
pa = 1 / (1 + 10 ** ((true_elo[ib] - true_elo[ia]) / 400))
wa = (rng.random(N9) < pa).astype(float)


def elo_run(order, Kf):
    R = np.full(Mm, 1000.0)
    for t in order:
        a, b_ = ia[t], ib[t]; e = 1 / (1 + 10 ** ((R[b_] - R[a]) / 400))
        R[a] += Kf * (wa[t] - e); R[b_] -= Kf * (wa[t] - e)
    return R - R[0]


def bt_mle(idx):
    X = np.zeros((len(idx), Mm)); X[np.arange(len(idx)), ia[idx]] = 1; X[np.arange(len(idx)), ib[idx]] = -1
    lr = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-10, max_iter=2000).fit(X[:, 1:], wa[idx])   # 模型 0 作为基准（评分 0）
    return np.concatenate([[0], lr.coef_[0]]) * 400 / np.log(10)


for Kf in [4, 32]:
    Rs = np.array([elo_run(rng.permutation(N9), Kf) for _ in range(100)])
    print(f"    Elo（K={Kf:>2}）100 种对局顺序：平均 {Rs.mean(0).round(1)}，顺序造成的标准差 {Rs.std(0).round(1)}")
bt = bt_mle(np.arange(N9))
boot = np.array([bt_mle(rng.integers(0, N9, N9)) for _ in range(200)])
print(f"    BT 极大似然（与顺序无关）：{bt.round(1)}，bootstrap 标准误 {boot.std(0).round(1)}；真实 {true_elo}")
print(f"    BT 排名与真实排名的 Spearman 相关 {stats.spearmanr(bt, true_elo)[0]:.3f}")

# ---------------------------------------------------------------
print("\n[10] 评估 III：n 道题上的准确率——bootstrap CI、配对比较、污染")
n10 = 200
diff = rng.normal(0, 2.0, n10)                          # 题目难度
pA, pB = expit(0.8 - diff), expit(1.3 - diff)           # 两个模型在每道题上答对的概率
cA = (rng.random(n10) < pA).astype(float); cB = (rng.random(n10) < pB).astype(float)
accA, accB = cA.mean(), cB.mean()
seA = np.sqrt(accA * (1 - accA) / n10)
bootA = np.array([rng.choice(cA, n10).mean() for _ in range(5000)])
print(f"    模型 A：准确率 {accA:.3f}，正态 CI ±{1.96 * seA:.3f}，bootstrap 95% CI [{np.quantile(bootA, 0.025):.3f}, {np.quantile(bootA, 0.975):.3f}]")
d_ = cB - cA
se_unp = np.sqrt(cA.var(ddof=1) / n10 + cB.var(ddof=1) / n10); se_pair = d_.std(ddof=1) / np.sqrt(n10)
idx = rng.integers(0, n10, (5000, n10)); bd = (cB[idx] - cA[idx]).mean(1)
print(f"    B − A = {accB - accA:+.3f}：不配对 SE {se_unp:.4f}，配对 SE {se_pair:.4f}（对错相关 {np.corrcoef(cA, cB)[0, 1]:.2f}）")
print(f"    配对 bootstrap 95% CI [{np.quantile(bd, 0.025):+.3f}, {np.quantile(bd, 0.975):+.3f}]；不配对 z = {(accB - accA) / se_unp:.2f}，配对 z = {(accB - accA) / se_pair:.2f}")
b01, b10 = np.sum((cA == 1) & (cB == 0)), np.sum((cA == 0) & (cB == 1))
print(f"    McNemar：A对B错 {b01}、A错B对 {b10}，精确 p = {stats.binomtest(int(b10), int(b01 + b10), 0.5).pvalue:.4f}")
# 多次重复：理论 SE 与覆盖
sims_new, sims_fix = [], []
for rep in range(2000):
    dd = rng.normal(0, 2.0, n10)                         # 每次从题库重新抽 200 道题
    a_ = (rng.random(n10) < expit(0.8 - dd)).astype(float); b_ = (rng.random(n10) < expit(1.3 - dd)).astype(float)
    sims_new.append(b_.mean() - a_.mean())
    a_ = (rng.random(n10) < pA).astype(float); b_ = (rng.random(n10) < pB).astype(float)   # 固定这 200 道题，只重复作答
    sims_fix.append(b_.mean() - a_.mean())
print(f"    差的标准差（2000 次）：重抽题目 {np.std(sims_new):.4f}，固定题目 {np.std(sims_fix):.4f}")
leak = rng.random(n10) < 0.2                            # 20% 的题出现在模型 C 的训练数据中
pC = np.where(leak, 0.98, pA)
cC = (rng.random(n10) < pC).astype(float)
print(f"    污染：C 与 A 能力相同，{leak.sum()} 题泄漏；C 总准确率 {cC.mean():.3f}（A {accA:.3f}），泄漏题 {cC[leak].mean():.3f}，干净题 {cC[~leak].mean():.3f}")
print(f"    期望 0.2×0.98 + 0.8×p ≈ {0.2 * 0.98 + 0.8 * pA.mean():.3f}，虚高 {0.2 * 0.98 + 0.8 * pA.mean() - pA.mean():.3f}")
