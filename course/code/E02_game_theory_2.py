"""E02 博弈论 II：不完全信息、挤兑与学习。

贝叶斯纳什均衡（志愿者困境的阈值均衡）、Spence 信号博弈、Diamond–Dybvig 挤兑、Morris–Shin 全局博弈（稳定币赎回）、
信息瀑布、虚拟对弈（含 Shapley 不收敛例子）、后悔匹配与（粗）相关均衡、Hedge 的后悔界与零和博弈、
双线性博弈上的梯度下降–上升（GAN 的玩具版）、logit 量化响应均衡（QRE）及其极大似然估计。
只用 numpy / scipy。所有数据都是模拟的。
"""
import numpy as np
from scipy import optimize, stats

np.set_printoptions(precision=4, suppress=True)
Phi, Phinv = stats.norm.cdf, stats.norm.ppf

# ---------------------------------------------------------------
print("[1] 贝叶斯志愿者困境：谁来调用 keeper / 更新预言机（成本是私人信息）")
def volunteer_threshold(n, lo=0.0, hi=1.0):
    """成本 c_i ~ U[lo, hi]，价值 1。阈值 c* 满足 c* = (1 - F(c*))^(n-1)。"""
    F = lambda c: np.clip((c - lo) / (hi - lo), 0, 1)
    g = lambda c: c - (1 - F(c)) ** (n - 1)
    if g(lo) >= 0: return lo
    return optimize.brentq(g, lo, max(hi, 1.0))
for n in [2, 3, 5, 10]:
    cs = volunteer_threshold(n)
    q = 1 - cs                                   # 单人不行动的概率（U[0,1]）
    print(f"    n={n:>2}：阈值 c* = {cs:.4f}，P(无人) = {q ** n:.4f}"
          f"；完全信息混合均衡 {0.5 ** (n / (n - 1)):.4f}")
for n in [2, 5, 10]:
    cs = volunteer_threshold(n, 0.2, 1.0); q = 1 - (cs - 0.2) / 0.8
    print(f"    成本 ~ U[0.2, 1]，n={n:>2}：c* = {cs:.4f}，P(无人) = {q ** n:.4f}")
rng = np.random.default_rng(2)
c = rng.uniform(0, 1, (200_000, 2))
act = c <= 0.5
pay = np.where(act[:, 0], 1 - c[:, 0], act[:, 1].astype(float))
dev = np.where(c[:, 0] <= 0.6, 1 - c[:, 0], act[:, 1].astype(float))   # 玩家 1 偏离到阈值 0.6
print(f"    n=2 手算：c* = 1/2，P(无人) = 1/4；蒙特卡洛 P(无人) = {np.mean(~act.any(1)):.4f}")
print(f"    玩家 1 的期望收益：阈值 0.5 → {pay.mean():.4f}（解析 (0.5 − 0.125) + 0.5·0.5 = 0.625），"
      f"单方面改用阈值 0.6 → {dev.mean():.4f}（更低）")

# ---------------------------------------------------------------
print("\n[2] Spence 信号博弈：团队代币锁仓期作为信号")
thH, thL, k, p = 2.0, 1.0, 0.5, 0.6               # 价值、H 型的单位锁仓成本（L 型为 1）、先验 P(H)
e_lo, e_hi = (thH - thL) / 1.0, (thH - thL) / k
print(f"    价值 θ_H={thH}, θ_L={thL}；锁仓成本 L 型 1·e，H 型 {k}·e；先验 P(H)={p}")
print(f"    分离均衡的锁仓期 e* ∈ [{e_lo:.2f}, {e_hi:.2f}]")
print(f"    最低成本分离（Riley）e*={e_lo:.2f}：H 得 {thH - k * e_lo:.2f}，L 得 {thL:.2f}")
print(f"    混同于 e=0：估值 {thL + p * (thH - thL):.2f}，H 得 {thL + p * (thH - thL):.2f}，L 得 {thL + p * (thH - thL):.2f}"
      f"；p > 1 − k = {1 - k:.2f} 时 H 也更喜欢混同")

# ---------------------------------------------------------------
print("\n[3] Diamond–Dybvig：最优存款合约与挤兑阈值")
pi, R, gam = 0.25, 1.5, 2.0
c1 = 1 / (pi + (1 - pi) * R ** (1 / gam - 1)); c2 = c1 * R ** (1 / gam)
u = lambda x: x ** (1 - gam) / (1 - gam)
res = optimize.minimize_scalar(lambda r1: -(pi * u(r1) + (1 - pi) * u((1 - pi * r1) * R / (1 - pi))), bounds=(1.0, 1 / pi - 1e-6), method="bounded")
print(f"    π={pi}, R={R}, CRRA γ={gam}：闭式 r1 = c1 = {c1:.4f}，c2 = {c2:.4f}；数值最优 r1 = {res.x:.4f}")
print(f"    预算 π·c1 + (1−π)·c2/R = {pi * c1 + (1 - pi) * c2 / R:.4f}；一阶条件 u'(c1)/u'(c2) = {(c1 / c2) ** (-gam):.4f} = R")
def c2_of(f, r1, R, pi, ell):
    """f 比例在 t=1 提取时，等到 t=2 的人每人得到多少。银行持有流动储备 π·r1（t=1→2 收益 1）与长期资产 1−π·r1
    （t=2 收益 R，t=1 提前变卖只值 ell）。储备不够时变卖长期资产；变卖完仍不够则银行倒闭，等待者得 0。"""
    if f <= pi: return ((1 - pi * r1) * R + (pi - f) * r1) / (1 - f)
    need = (f - pi) * r1 / ell
    if f >= 1 or need >= 1 - pi * r1: return 0.0
    return (1 - pi * r1 - need) * R / (1 - f)
for ell in [1.0, 0.8]:
    fbar = (R - c1 - pi * c1 * R * (1 - 1 / ell)) / (c1 * (R / ell - 1))
    fb_num = optimize.brentq(lambda f: c2_of(f, c1, R, pi, ell) - c1, pi, 0.999)
    print(f"    清算价值 ℓ={ell}：挤兑阈值 f̄ = {fbar:.4f}（数值 {fb_num:.4f}）")

# ---------------------------------------------------------------
print("\n[4] Morris–Shin 全局博弈：稳定币赎回")
cc, sig = 0.2, 0.1
th_star = 1 - cc; x_star = th_star + sig * Phinv(1 - cc)
print(f"    c={cc}, σ={sig}（均匀先验）：θ* = 1 − c = {th_star:.4f}，x* = θ* + σΦ⁻¹(1−c) = {x_star:.4f}")
for th in [0.7, 0.9]:
    A = Phi((x_star - th) / sig)
    print(f"    θ={th}：A = {A:.4f}，{'≥ θ → 脱锚' if A >= th else '< θ → 守住'}")
rng = np.random.default_rng(4)
N, days = 2000, 4000
thetas = rng.uniform(-0.2, 1.2, days)
A_sim = np.array([np.mean(t + sig * rng.standard_normal(N) < x_star) for t in thetas])
fail = A_sim >= thetas
print(f"    模拟 {days} 天、每天 {N} 个持有人：脱锚的最大 θ = {thetas[fail].max():.4f}，守住的最小 θ = {thetas[~fail].min():.4f}（理论 0.8）")
post = lambda x: 1 - Phi((x - th_star) / sig)   # 均匀先验下 P(θ ≤ θ* | x)
print(f"    边际持有人（x = x*）认为脱锚概率 = {post(x_star):.4f} = c")
def ms_roots(sig, tau, y, c):
    """在 z = Φ⁻¹(θ) 上找根（极端尾部的根在 θ 上离 0、1 极近）。"""
    G = lambda z: (Phi(z) - y) * sig / tau ** 2 - z - np.sqrt(1 + sig ** 2 / tau ** 2) * Phinv(c)
    g = np.linspace(-9, 9, 36001); v = G(g)
    idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    return [Phi(optimize.brentq(G, g[i], g[i + 1])) for i in idx]
tau, y = 0.2, 0.6
print(f"    正态公共先验 θ ~ N({y}, {tau}²)：唯一性条件 σ ≤ √(2π)·τ² = {np.sqrt(2 * np.pi) * tau ** 2:.4f}")
for s_ in [0.01, 0.05, 0.1, 0.15, 0.2, 0.4]:
    r_ = ms_roots(s_, tau, y, cc)
    print(f"      σ={s_:<5}：{len(r_)} 个阈值均衡 θ* = {', '.join(f'{v:.4g}' for v in r_)}")

# ---------------------------------------------------------------
print("\n[5] 信息瀑布：按顺序决定是否买入新币，能看到前人的行动")
def cascade(q, n, rng):
    state = bool(rng.random() < 0.5); sig_ = (rng.random(n) < q) == state      # 信号以概率 q 正确
    d = 0; acts = []
    for s_ in sig_:
        if d >= 2: a = True
        elif d <= -2: a = False
        else: a = bool(s_)                       # |d| ≤ 1：跟随自己的信号（平局时也跟随自己）
        if abs(d) < 2: d += 1 if a else -1        # 瀑布开始后行动不再透露信号
        acts.append(a)
    return state, np.array(acts), sig_
for q in [0.6, 0.7, 0.8]:
    rng = np.random.default_rng(5)
    out = [cascade(q, 40, rng) for _ in range(20_000)]
    right = np.mean([a[-1] == s_ for s_, a, _ in out])
    maj = np.mean([(sg.sum() > 20) == s_ if sg.sum() != 20 else 0.5 for s_, _, sg in out])
    print(f"    q={q}：最后一人正确 {right:.4f}（公式 q²/(q²+(1−q)²) = {q * q / (q * q + (1 - q) ** 2):.4f}）；"
          f"汇总 40 个信号投票 {maj:.4f}；10 人无瀑布 {(2 * q * (1 - q)) ** 5:.4f}")

# ---------------------------------------------------------------
print("\n[6] 虚拟对弈：石头剪刀布收敛，Shapley 博弈不收敛")
RPS = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)
SH_A = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)   # 行玩家收益
SH_B = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)   # 列玩家收益
def fictitious(A, B, T, a0=0, b0=1):
    cA = np.zeros(3); cB = np.zeros(3); cA[a0] += 1; cB[b0] += 1; a, b = a0, b0; runs = []; cur = 1
    dist = []
    for t in range(1, T):
        na = int(np.argmax(A @ (cB / cB.sum()))); nb = int(np.argmax((cA / cA.sum()) @ B))
        if na == a: cur += 1
        else: runs.append(cur); cur = 1
        a, b = na, nb; cA[a] += 1; cB[b] += 1
        dist.append(np.abs(cA / cA.sum() - 1 / 3).max())
    return cA / cA.sum(), cB / cB.sum(), runs, np.array(dist)
for name, A, B in [("石头剪刀布", RPS, -RPS), ("Shapley", SH_A, SH_B)]:
    fa, fb, runs, dist = fictitious(A, B, 100_000)
    print(f"    {name}：T=1e5 时行玩家经验频率 {fa}，与 1/3 的最大偏差：t=1e3 {dist[999]:.4f}，1e4 {dist[9999]:.4f}，1e5 {dist[-1]:.4f}")
    print(f"      最后 6 段同一动作的长度：{runs[-6:]}")

# ---------------------------------------------------------------
print("\n[7] 后悔匹配：经验联合分布收敛到粗相关均衡（无条件）/ 相关均衡（条件）——以 Shapley 博弈为例")
def regret_matching(A, B, T, rng, conditional=False, mu=6.0):
    """A、B 为行 / 列玩家收益（行玩家动作 × 列玩家动作）。返回经验联合分布。"""
    K = A.shape[0]; Rg = [np.zeros(K), np.zeros(K)]; D = [np.zeros((K, K)), np.zeros((K, K))]; last = [0, 0]; J = np.zeros((K, K))
    for t in range(1, T + 1):
        acts = []
        for i in range(2):
            if not conditional:                    # 按正的累计后悔成比例出招
                pos = np.maximum(Rg[i], 0); pr = pos / pos.sum() if pos.sum() > 0 else np.full(K, 1 / K)
            else:                                  # 以上一轮动作 j 为起点，按「j→k」的正后悔 / (μt) 切换
                j = last[i]; pr = np.maximum(D[i][j], 0) / (mu * t); pr[j] = 0; pr[j] = 1 - pr.sum()
            acts.append(int(rng.choice(K, p=pr)))
        a, b = acts; J[a, b] += 1
        u1 = A[:, b]; u2 = B[a, :]                 # 各自每个动作在本轮的收益
        Rg[0] += u1 - u1[a]; Rg[1] += u2 - u2[b]   # 无条件后悔：「每一轮都换成 k」能多赚多少
        D[0][a] += u1 - u1[a]; D[1][b] += u2 - u2[b]   # 条件后悔：「每次出 j 时都换成 k」
        last = [a, b]
    return J / T
def violations(J, A, B):
    """CE 违反度：max_{i,j,k} Σ π(j,·)[u_i(k,·) − u_i(j,·)]；CCE 违反度：max_{i,k} Σ π(a)[u_i(k,a_-i) − u_i(a)]。"""
    K = A.shape[0]; ce = cce = -np.inf
    for k in range(K):
        cce = max(cce, (J * (A[k][None, :] - A)).sum(), (J * (B[:, k][:, None] - B)).sum())
        for j in range(K):
            if j != k: ce = max(ce, (J[j, :] * (A[k, :] - A[j, :])).sum(), (J[:, j] * (B[:, k] - B[:, j])).sum())
    return ce, cce
nashJ = np.full((3, 3), 1 / 9)
print(f"    Shapley 博弈唯一纳什：双方各 1/3，人均收益 1/3；纳什的 CE / CCE 违反度 {np.round(violations(nashJ, SH_A, SH_B), 6)}")
for cond in [False, True]:
    for seed in [0, 1, 2]:
        J = regret_matching(SH_A, SH_B, 50_000, np.random.default_rng(70 + seed), conditional=cond)
        ce, cce = violations(J, SH_A, SH_B)
        print(f"    {'条件' if cond else '无条件'}后悔匹配 T=5e4 种子 {seed}：CCE 违反度 {cce:+.4f}，CE 违反度 {ce:+.4f}，"
              f"收益 ({(J * SH_A).sum():.3f}, {(J * SH_B).sum():.3f})")
U = np.array([[0, 7], [2, 6]], float)            # 懦夫博弈（抢 / 让），E01 的红绿灯例子的变体
CE3 = np.array([[0, 1], [1, 1]]) / 3; nash2 = np.outer([1 / 3, 2 / 3], [1 / 3, 2 / 3])
print(f"    对照（懦夫博弈）：混合纳什人均 {(nash2 * U).sum():.3f}；「抢让、让抢、让让各 1/3」的相关均衡人均 {(CE3 * U).sum():.3f}，"
      f"CE 违反度 {violations(CE3, U, U.T)[0]:+.4f}")

# ---------------------------------------------------------------
print("\n[8] Hedge（乘性权重）：后悔界与零和博弈")
K, T = 3, 1000
eta = np.sqrt(8 * np.log(K) / T); bound = np.sqrt(T * np.log(K) / 2)
print(f"    K={K}, T={T}：η* = √(8 lnK / T) = {eta:.4f}，后悔上界 √(T lnK / 2) = {bound:.2f}")
w2 = np.ones(3)
for t_, l in enumerate([np.array([0, 1, 1.]), np.array([1, 0, 1.])], 1):
    w2 = w2 * np.exp(-0.5 * l); print(f"    手算（η=0.5）：第 {t_} 轮损失 {l} 后权重 {w2}，下一轮概率 p = {w2 / w2.sum()}")
def hedge_run(L, eta):
    w = np.zeros(L.shape[1]); exp_loss = 0.0
    for l in L:
        p_ = np.exp(-eta * (w - w.min())); p_ /= p_.sum(); exp_loss += p_ @ l; w += l
    return exp_loss - w.min()
def ftl_run(L):
    w = np.zeros(L.shape[1]); loss = 0.0
    for l in L:
        a = int(np.argmin(w)); loss += l[a]; w += l
    return loss - w.min()
adv = np.zeros((T, K)); adv[0] = [0.5, 0, 1]
for t in range(1, T): adv[t] = [0, 1, 1] if t % 2 else [1, 0, 1]
rng = np.random.default_rng(8)
iid = (rng.random((T, K)) < np.array([0.5, 0.45, 0.55])).astype(float)
for name, L in [("交替对抗损失", adv), ("独立随机损失", iid)]:
    print(f"    {name}：Hedge 后悔 {hedge_run(L, eta):.2f}（≤ {bound:.2f}），跟随领先者 FTL 后悔 {ftl_run(L):.2f}")
def hedge_selfplay(A, T, eta, x0=(0.6, 0.3, 0.1), y0=(0.2, 0.5, 0.3)):
    """A 为行玩家收益（行最大化），先线性映射到 [0,1]。从 (x0, y0) 出发，返回最后一轮与时间平均策略。"""
    lo, hi = A.min(), A.max(); A01 = (A - lo) / (hi - lo)
    wx = np.log(x0) / eta; wy = -np.log(y0) / eta; sx = np.zeros(3); sy = np.zeros(3)
    for t in range(T):
        x = np.exp(eta * (wx - wx.max())); x /= x.sum(); y = np.exp(-eta * (wy - wy.min())); y /= y.sum()
        sx += x; sy += y; wx += A01 @ y; wy += A01.T @ x
    return x, y, sx / T, sy / T
def gap(A, x, y): return (A @ y).max() - (x @ A).min()
WRPS = np.array([[0, -1, 2], [1, 0, -1], [-2, 1, 0]], float)
for name, A in [("石头剪刀布", RPS), ("加权石头剪刀布（石头赢剪刀得 2）", WRPS)]:
    T2 = 20_000; e2 = np.sqrt(8 * np.log(3) / T2)
    x, y, xb, yb = hedge_selfplay(A, T2, e2)
    # 线性规划求纳什：max v s.t. A^T x ≥ v, Σx = 1
    res = optimize.linprog(np.r_[np.zeros(3), -1], A_ub=np.c_[-A.T, np.ones(3)], b_ub=np.zeros(3),
                           A_eq=np.r_[np.ones(3), 0][None], b_eq=[1], bounds=[(0, None)] * 3 + [(None, None)])
    print(f"    {name}：LP 纳什 x = {res.x[:3]}，值 {-res.fun:.4f}")
    print(f"      Hedge 自对弈 T={T2}：时间平均 x̄ = {xb}，对偶间隙 {gap(A, xb, yb):.4f}"
          f"（≤ 界 {((np.log(1 / 0.1) + np.log(1 / 0.2)) / e2 + e2 * T2 / 4) / T2 * (A.max() - A.min()):.4f}）；最后一轮 x_T = {x}，间隙 {gap(A, x, y):.4f}")
# 界 = [ln(1/min x0) + ln(1/min y0)]/η + ηT/4，除以 T 再乘收益范围：非均匀起点时 ln K 要换成 ln(1/π0)

# ---------------------------------------------------------------
print("\n[9] 双线性博弈 min_x max_y xy：梯度下降–上升（GAN 训练的玩具版）")
eta9, T9 = 0.1, 200
def gda(kind, T=T9, eta=eta9, z0=(1.0, 1.0)):
    x, y = z0; xp, yp = z0; xs = []
    for _ in range(T):
        if kind == "sim": x, y = x - eta * y, y + eta * x
        elif kind == "alt": x = x - eta * y; y = y + eta * x
        else: x, y, xp, yp = x - 2 * eta * y + eta * yp, y + 2 * eta * x - eta * xp, x, y
        xs.append((x, y))
    return np.array(xs)
for kind, nm_ in [("sim", "同时更新"), ("alt", "交替更新"), ("opt", "乐观 GDA")]:
    tr = gda(kind)
    print(f"    {nm_}：{T9} 步后到原点距离 {np.hypot(*tr[-1]):.4f}（起点 {np.sqrt(2):.4f}），时间平均点 {tr.mean(0)}")
print(f"    同时更新的迭代矩阵特征值模 √(1+η²) = {np.sqrt(1 + eta9 ** 2):.5f}；{T9} 步放大 (1+η²)^(T/2) = {(1 + eta9 ** 2) ** (T9 / 2):.4f}")
print(f"    交替更新矩阵 [[1,−η],[η,1−η²]] 的特征值模 {np.abs(np.linalg.eigvals([[1, -eta9], [eta9, 1 - eta9 ** 2]]))}")

# ---------------------------------------------------------------
print("\n[10] logit 量化响应均衡（QRE）与理性参数 λ 的极大似然估计")
L_ = lambda z: 1 / (1 + np.exp(-z))
def qre(lam, X):
    """非对称猜硬币：行收益 (U,L)=X,(D,R)=1，其余 0；列收益 (U,R)=(D,L)=1。返回 (P(U), P(L))。"""
    h = lambda p: p - L_(lam * ((X + 1) * L_(lam * (1 - 2 * p)) - 1))
    p = optimize.brentq(h, 1e-12, 1 - 1e-12); return p, L_(lam * (1 - 2 * p))
for X in [1, 3, 9]:
    print(f"    X={X}：纳什 P(U)=0.5, P(L)={1 / (1 + X):.4f}；QRE λ=1：{np.round(qre(1, X), 4)}，λ=3：{np.round(qre(3, X), 4)}，λ=30：{np.round(qre(30, X), 4)}")
rng = np.random.default_rng(10)
Xs, n_per, lam_true = [0.5, 1, 2, 4], 200, 2.0
data = []
for X in Xs:
    p_, q_ = qre(lam_true, X); data.append((X, rng.binomial(n_per, p_), rng.binomial(n_per, q_)))
def nll(lam):
    s = 0.0
    for X, nu, nl in data:
        p_, q_ = qre(lam, X); s += nu * np.log(p_) + (n_per - nu) * np.log(1 - p_) + nl * np.log(q_) + (n_per - nl) * np.log(1 - q_)
    return -s
fit = optimize.minimize_scalar(nll, bounds=(0.01, 30), method="bounded")
h_ = 1e-4; info = (nll(fit.x + h_) - 2 * nll(fit.x) + nll(fit.x - h_)) / h_ ** 2
print(f"    模拟实验：每个 X∈{Xs} 各 {n_per} 轮，真实 λ={lam_true}")
for X, nu, nl in data: print(f"      X={X}：行选 U 的频率 {nu / n_per:.3f}，列选 L 的频率 {nl / n_per:.3f}")
print(f"    λ̂ = {fit.x:.4f}，SE（观测信息）= {1 / np.sqrt(info):.4f}；−ℓ(λ̂) = {fit.fun:.2f}")
nash_ll = sum(n_per * np.log(0.5) + nl * np.log(1 / (1 + X)) + (n_per - nl) * np.log(X / (1 + X)) for X, nu, nl in data)
print(f"    对照：纳什预测（λ=∞）的对数似然 {nash_ll:.2f}，QRE {-fit.fun:.2f}；λ=0（均匀随机）{-nll(1e-9):.2f}")
