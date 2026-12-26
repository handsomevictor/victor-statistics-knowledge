"""C12 强化学习：MDP、贝尔曼方程、动态规划、蒙特卡洛与 TD、Q-learning / SARSA、策略梯度、Actor–Critic 与 PPO。

只用 numpy / scipy；所有环境（执行问题、网格世界、悬崖行走、随机游走、短走廊）都从定义手写。
"""
import random
import numpy as np
from scipy import linalg, optimize

rng = np.random.default_rng(12)
pyr = random.Random(12)          # 标量循环里用标准库的随机数（比逐个调用 numpy 快）
np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------
# 环境 1：最优执行（卖出 Q 单位，T 步，流动性体制是一条两状态马尔可夫链）
# ---------------------------------------------------------------
Q_INV, T_EX = 10, 5
KAPPA = np.array([0.05, 0.30])            # 冲击系数：0 = 流动性好，1 = 流动性差；卖 n 单位的成本 κ_z n²


def exec_dp(lam, rho):
    """倒推求最优策略。状态 (t, q, z)，动作 n ∈ {0..q}；回报 = −(κ_z n² + λ (q−n)²)；最后一步必须卖完。"""
    P = np.array([[rho, 1 - rho], [1 - rho, rho]])
    V = np.zeros((T_EX + 1, Q_INV + 1, 2)); pol = np.zeros((T_EX, Q_INV + 1, 2), int)
    for t in range(T_EX - 1, -1, -1):
        for q in range(Q_INV + 1):
            for z in range(2):
                acts = [q] if t == T_EX - 1 else range(q + 1)
                best, bn = -np.inf, 0
                for n in acts:
                    v = -(KAPPA[z] * n * n + lam * (q - n) ** 2) + P[z] @ V[t + 1, q - n]
                    if v > best + 1e-12: best, bn = v, n
                V[t, q, z], pol[t, q, z] = best, bn
    return V, pol


def exec_eval(lam, rho, policy):
    """给定策略 policy(t, q, z) -> n，精确计算期望成本（初始体制按平稳分布 50/50）。"""
    P = np.array([[rho, 1 - rho], [1 - rho, rho]])
    V = np.zeros((T_EX + 1, Q_INV + 1, 2))
    for t in range(T_EX - 1, -1, -1):
        for q in range(Q_INV + 1):
            for z in range(2):
                n = q if t == T_EX - 1 else min(q, policy(t, q, z))   # 固定计划在不可达的状态上可能超卖，截到 q
                V[t, q, z] = -(KAPPA[z] * n * n + lam * (q - n) ** 2) + P[z] @ V[t + 1, q - n]
    return -0.5 * (V[0, Q_INV, 0] + V[0, Q_INV, 1])


def open_loop_best(lam, rho):
    """不看体制的最优「固定计划」：枚举所有整数卖出序列 (n_0..n_{T-1})。
    对称链从平稳分布出发，每一步 κ_z 的边际期望都是 κ̄ = (κ_好 + κ_差)/2，所以固定计划的期望成本 = κ̄Σn² + λΣ(剩余)²（与 ρ 无关）。"""
    kb = KAPPA.mean(); best, bs = np.inf, None
    def rec(prefix, left):
        nonlocal best, bs
        if len(prefix) == T_EX - 1:
            seq = prefix + [left]; rem = Q_INV - np.cumsum(seq)
            c = kb * np.sum(np.square(seq)) + lam * np.sum(np.square(rem))
            if c < best: best, bs = c, seq
            return
        for n in range(left + 1): rec(prefix + [n], left - n)
    rec([], Q_INV)
    assert abs(best - exec_eval(lam, rho, lambda t, q, z: bs[t])) < 1e-9     # 与精确的策略评估一致
    return best, bs


print("[1] 最优执行：10 单位、5 步，冲击 κ_z·n²（κ = 0.05 好 / 0.30 差），库存风险 λ·q²；期望成本")
for lam, rho in [(0.0, 0.8), (0.05, 0.8), (0.2, 0.8), (0.05, 0.5)]:
    V, pol = exec_dp(lam, rho)
    c_opt = -0.5 * (V[0, Q_INV, 0] + V[0, Q_INV, 1])
    twap = lambda t, q, z: int(round(q / (T_EX - t)))
    c_twap = exec_eval(lam, rho, twap)
    c_all = exec_eval(lam, rho, lambda t, q, z: q)
    c_ol, seq = open_loop_best(lam, rho)
    print(f"    λ={lam:<4} ρ={rho}：自适应 {c_opt:.3f}｜固定计划 {seq} {c_ol:.3f}｜TWAP {c_twap:.3f}｜全卖 {c_all:.3f}")
    print(f"        t=0 卖出：好 {pol[0, Q_INV, 0]}，差 {pol[0, Q_INV, 1]}")
V, pol = exec_dp(0.05, 0.8)
print(f"    λ=0.05, ρ=0.8，t=1 的最优卖出量（q = 0..10）：")
print("      好:", pol[1, :, 0].tolist()); print("      差:", pol[1, :, 1].tolist())

# ---------------------------------------------------------------
print("\n[2] 手算小 MDP：s1、s2 与终止状态，γ = 0.9")
# s1：左 → 奖励 0.2，留在 s1；右 → 奖励 0，0.8 到 s2、0.2 留在 s1
# s2：左 → 奖励 0，回到 s1；右 → 奖励 5，终止
g = 0.9
P_small = {  # (s, a) -> [(prob, s', r)]，s' = 2 为终止
    (0, 0): [(1.0, 0, 0.2)], (0, 1): [(0.8, 1, 0.0), (0.2, 0, 0.0)],
    (1, 0): [(1.0, 0, 0.0)], (1, 1): [(1.0, 2, 5.0)],
}
def q_small(V, s, a):
    return sum(p * (r + g * (V[s2] if s2 < 2 else 0.0)) for p, s2, r in P_small[(s, a)])
# 策略评估：随机策略 π(左)=π(右)=0.5 → 线性方程 (I − γP^π) v = r^π
Ppi = np.zeros((2, 2)); rpi = np.zeros(2)
for s in range(2):
    for a in range(2):
        for p, s2, r in P_small[(s, a)]:
            rpi[s] += 0.5 * p * r
            if s2 < 2: Ppi[s, s2] += 0.5 * p
v_rand = linalg.solve(np.eye(2) - g * Ppi, rpi)
print(f"    随机策略：P^π = {Ppi.tolist()}，r^π = {rpi.tolist()}，V^π = (I − γP^π)⁻¹ r^π = {v_rand.round(4).tolist()}")
v_right = linalg.solve(np.eye(2) - g * np.array([[0.2, 0.8], [0.0, 0.0]]), np.array([0.0, 5.0]))
print(f"    「总是向右」策略：V = {v_right.round(4).tolist()}")
V = np.zeros(3)
for k in range(1, 61):
    Vn = V.copy()
    for s in range(2): Vn[s] = max(q_small(V, s, 0), q_small(V, s, 1))
    if k <= 4: print(f"    VI 第 {k} 轮：V1 = {Vn[0]:.4f}, V2 = {Vn[1]:.4f}（s1：Q左 {q_small(V, 0, 0):.4f}，Q右 {q_small(V, 0, 1):.4f}）")
    V = Vn
print(f"    60 轮后 V* = ({V[0]:.4f}, {V[1]:.4f})；解析 V*(s1) = 3.6/0.82 = {3.6 / 0.82:.4f}")
# Q-learning 的两条固定轨迹（α = 0.5）
Qs = np.zeros((3, 2)); al = 0.5
trace = [(0, 1, 0.0, 1), (1, 1, 5.0, 2), (0, 1, 0.0, 1), (1, 1, 5.0, 2)]
for i, (s, a, r, s2) in enumerate(trace):
    tgt = r + g * (Qs[s2].max() if s2 < 2 else 0.0); old = Qs[s, a]
    Qs[s, a] += al * (tgt - Qs[s, a])
    print(f"    Q-learning 第 {i + 1} 步 (s{s + 1}, {'右' if a else '左'}, r={r}, {'s' + str(s2 + 1) if s2 < 2 else '终止'})：目标 {tgt:.4f}，Q {old:.4f} → {Qs[s, a]:.4f}")
# TD(0) 对同一轨迹估计 V
Vt = np.zeros(3)
for s, a, r, s2 in trace:
    Vt[s] += al * (r + g * Vt[s2] - Vt[s])
print(f"    TD(0) 走完同样四步：V(s1) = {Vt[0]:.4f}, V(s2) = {Vt[1]:.4f}")

# ---------------------------------------------------------------
# 环境 2：AIMA 4×3 网格世界
# ---------------------------------------------------------------
W_, H_ = 4, 3
WALL = (1, 1); GOAL = (3, 2); PIT = (3, 1)          # (x, y)，从 0 开始；y 向上
CELLS = [(x, y) for y in range(H_) for x in range(W_) if (x, y) != WALL]
IDX = {c: i for i, c in enumerate(CELLS)}
DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0)]          # 上 右 下 左
TERM = {IDX[GOAL]: 1.0, IDX[PIT]: -1.0}


def grid_model(r_step, slip):
    """P[a, s, s']，R[a, s, s']。转移到终止格时得到 ±1，终止格吸收且价值为 0。"""
    nS = len(CELLS); P = np.zeros((4, nS, nS)); R = np.zeros((4, nS, nS))
    for s, (x, y) in enumerate(CELLS):
        if s in TERM: continue
        for a in range(4):
            for d, p in [(a, 1 - 2 * slip), ((a + 1) % 4, slip), ((a + 3) % 4, slip)]:
                nx, ny = x + DIRS[d][0], y + DIRS[d][1]
                s2 = IDX.get((nx, ny), s) if 0 <= nx < W_ and 0 <= ny < H_ else s
                P[a, s, s2] += p
                R[a, s, s2] = r_step + TERM.get(s2, 0.0)
    return P, R


def value_iteration(P, R, gam, tol=1e-12, kmax=100000):
    V = np.zeros(P.shape[1]); hist = []
    for k in range(kmax):
        Qv = (P * (R + gam * V[None, None, :])).sum(2)
        Vn = Qv.max(0); d = np.abs(Vn - V).max(); hist.append(Vn); V = Vn
        if d < tol: break
    return V, Qv.argmax(0), hist


def policy_eval(P, R, gam, pi):
    """pi: [nS, 4] 的动作概率。终止格行全零，故 I − γP^π 可逆（γ=1 时也可逆，只要策略能到达终止）。"""
    nS = P.shape[1]
    Ppi = np.einsum('sa,ast->st', pi, P); rpi = np.einsum('sa,ast,ast->s', pi, P, R)
    return linalg.solve(np.eye(nS) - gam * Ppi, rpi)


def policy_iteration(P, R, gam):
    nS = P.shape[1]; pol = np.zeros(nS, int); it = 0
    while True:
        it += 1
        V = policy_eval(P, R, gam, np.eye(4)[pol])
        newp = (P * (R + gam * V[None, None, :])).sum(2).argmax(0)
        if np.array_equal(newp, pol): return V, pol, it
        pol = newp


ARROW = '↑→↓←'
def show_grid(V, pol=None):
    rows = []
    for y in range(H_ - 1, -1, -1):
        row = []
        for x in range(W_):
            if (x, y) == WALL: row.append('  墙  '); continue
            s = IDX[(x, y)]
            if s in TERM: row.append(f"{TERM[s]:+.0f}终止".rjust(6)); continue
            row.append(f"{V[s]:+.3f}" + (ARROW[pol[s]] if pol is not None else ''))
        rows.append('      ' + '  '.join(row))
    return '\n'.join(rows)


print("\n[3] 4×3 网格世界（AIMA Fig. 17.1）：每步 r = −0.04，滑移 0.1+0.1，γ = 1")
P, R = grid_model(-0.04, 0.1)
Vs, pols, hist = value_iteration(P, R, 1.0)
print(show_grid(Vs, pols))
print(f"    价值迭代收敛轮数（sup 变化 < 1e-12）：{len(hist)}；V*(起点 (1,1)) = {Vs[IDX[(0, 0)]]:.4f}（AIMA 给出 0.705）")
Vp, polp, it = policy_iteration(P, R, 1.0)
print(f"    策略迭代：{it} 轮评估后策略不再变化；与价值迭代的最大差 {np.abs(Vp - Vs).max():.2e}")
for gam in [0.9, 0.99]:
    Vg, _, hg = value_iteration(P, R, gam)
    err = [np.abs(h - Vg).max() for h in hg]
    ratios = [err[k + 1] / err[k] for k in range(5, 15)]
    print(f"    γ={gam}：VI 轮数 {len(hg)}，误差逐轮收缩比 ≈ {np.mean(ratios):.3f}（上界 γ = {gam}），第 10 轮误差 {err[9]:.2e}，界 γ^10·‖V0−V*‖ = {gam ** 10 * np.abs(Vg).max():.2e}")
print("    每步奖励 r 改变时 (1,1)、(3,2)、(3,1)、(4,1) 处的最优动作（γ = 1）：")
for r_ in [-2.0, -0.5, -0.2, -0.04, -0.01]:
    P_, R_ = grid_model(r_, 0.1); V_, p_, _ = value_iteration(P_, R_, 1.0)
    acts = ''.join(ARROW[p_[IDX[c]]] for c in [(0, 0), (2, 1), (2, 0), (3, 0)])
    print(f"      r={r_:+.2f}：{acts}，V*(1,1) = {V_[IDX[(0, 0)]]:+.3f}")

# ---------------------------------------------------------------
print("\n[4] 回报 G_0 的分布（γ = 1，从 (1,1) 出发，各 10 000 条轨迹）")
CUMP = np.cumsum(P, axis=2)                      # 用累积概率 + 均匀数抽下一个状态（比 rng.choice 快得多）
def rollout_grid(pi_cum, s0, gam, R_, cum, max_steps=1000):
    s, G, disc, n = s0, 0.0, 1.0, 0
    while s not in TERM and n < max_steps:
        a = int(np.searchsorted(pi_cum[s], pyr.random(), side='right'))
        s2 = int(np.searchsorted(cum[a, s], pyr.random(), side='right'))
        G += disc * R_[a, s, s2]; disc *= gam; s = s2; n += 1
    return G, n, s
pi_rand = np.full((len(CELLS), 4), 0.25)
for nm, pi in [("随机策略", pi_rand), ("最优策略", np.eye(4)[pols])]:
    Vex = policy_eval(P, R, 1.0, pi)[IDX[(0, 0)]]
    pc = np.cumsum(pi, 1); pc[:, -1] = 1.0
    sims = np.array([rollout_grid(pc, IDX[(0, 0)], 1.0, R, CUMP) for _ in range(10000)])
    print(f"    {nm}：精确 V^π(1,1) = {Vex:+.4f}；模拟 {sims[:, 0].mean():+.4f} ± {1.96 * sims[:, 0].std() / np.sqrt(len(sims)):.4f}，"
          f"G_0 标准差 {sims[:, 0].std():.3f}，到达 +1 出口的比例 {np.mean(sims[:, 2] == IDX[GOAL]):.3f}，平均步数 {sims[:, 1].mean():.1f}")

# ---------------------------------------------------------------
print("\n[5] 随机游走 A–E（从 C 出发，右端奖励 1）：RMS 误差，100 次重复平均")
true_rw = np.arange(1, 6) / 6
def rw_run(method, alpha, n_ep):
    V = [0.5] * 7; V[0] = V[6] = 0.0; errs = []          # 下标 1..5 = A..E，0 与 6 为终止
    for ep in range(n_ep):
        s, traj = 3, []
        while 0 < s < 6:
            s2 = s + (1 if pyr.random() < 0.5 else -1); traj.append((s, 1.0 if s2 == 6 else 0.0, s2)); s = s2
        if method == 'td':
            for s, r, s2 in traj: V[s] += alpha * (r + V[s2] - V[s])
        else:
            G = traj[-1][1]                              # γ = 1、只有终点有奖励：每个时刻的回报都等于最终奖励
            for s, r, s2 in traj: V[s] += alpha * (G - V[s])
        errs.append(np.sqrt(np.mean((np.array(V[1:6]) - true_rw) ** 2)))
    return np.array(errs)
for method, alphas in [('td', [0.05, 0.1, 0.15]), ('mc', [0.01, 0.02, 0.04])]:
    for a_ in alphas:
        E = np.mean([rw_run(method, a_, 100) for _ in range(100)], 0)
        print(f"    {method.upper()} α={a_:<5}：RMS 第 10 / 50 / 100 局 {E[9]:.3f} / {E[49]:.3f} / {E[99]:.3f}")

# ---------------------------------------------------------------
print("\n[6] 4×3 网格上的 Q-learning（γ = 1，r = −0.04，α = 0.1，ε = 0.2，20 次重复）")
NXT = [[[(float(CUMP[a, s, s2]), s2) for s2 in range(len(CELLS)) if P[a, s, s2] > 0] for s in range(len(CELLS))] for a in range(4)]
def grid_next(a, s):
    u = pyr.random()
    for c, s2 in NXT[a][s]:
        if u < c: return s2
    return NXT[a][s][-1][1]
def q_learning_grid(n_ep, alpha, eps, r_step=-0.04, keep=(100, 500, 2000, 5000)):
    nS = len(CELLS); Q = [[0.0] * 4 for _ in range(nS)]; snaps = {}
    for ep in range(1, n_ep + 1):
        s = IDX[(0, 0)]; n = 0
        while s not in TERM and n < 500:
            q = Q[s]
            if pyr.random() < eps: a = pyr.randrange(4)
            else:
                m = max(q); a = pyr.choice([i for i in range(4) if q[i] == m])
            s2 = grid_next(a, s); r = r_step + TERM.get(s2, 0.0)
            q[a] += alpha * (r + (0.0 if s2 in TERM else max(Q[s2])) - q[a])
            s = s2; n += 1
        if ep in keep: snaps[ep] = np.array(Q)
    return snaps
nonterm = [s for s in range(len(CELLS)) if s not in TERM]
res = {ep: [] for ep in (100, 500, 2000, 5000)}
for rep in range(20):
    for ep, Qm in q_learning_grid(5000, 0.1, 0.2).items():
        Vq = Qm.max(1)
        res[ep].append((np.abs(Vq[nonterm] - Vs[nonterm]).max(), np.mean(Qm[nonterm].argmax(1) == pols[nonterm]), Vq[IDX[(0, 0)]]))
for ep in res:
    a_ = np.array(res[ep])
    print(f"    {ep:>5} 局：‖maxQ − V*‖∞ {a_[:, 0].mean():.3f}，贪心正确比例 {a_[:, 1].mean():.3f}，maxQ(1,1) {a_[:, 2].mean():.3f}（V* = {Vs[IDX[(0, 0)]]:.3f}）")
for eps in [0.02, 0.2, 0.4]:                              # 探索率的影响：3 000 局后，30 次重复
    out = []
    for rep in range(30):
        Qm = q_learning_grid(3000, 0.1, eps, keep=(3000,))[3000]
        out.append((np.abs(Qm.max(1)[nonterm] - Vs[nonterm]).max(), np.mean(Qm[nonterm].argmax(1) == pols[nonterm])))
    out = np.array(out)
    print(f"    ε={eps:<4} 3000 局（30 次）：‖maxQ − V*‖∞ {out[:, 0].mean():.3f}（标准差 {out[:, 0].std():.3f}），贪心正确比例 {out[:, 1].mean():.3f}")

# ---------------------------------------------------------------
print("\n[7] 悬崖行走（4×12，每步 −1，掉崖 −100）：α = 0.5，500 局，30 次重复；贪心路径 13 步 = 贴崖，17 步 = 安全路")
CW, CH = 12, 4
def cliff_step(x, y, a):
    nx, ny = min(CW - 1, max(0, x + DIRS[a][0])), min(CH - 1, max(0, y + DIRS[a][1]))
    if ny == 0 and 1 <= nx <= CW - 2: return 0, 0, -100.0, False
    return nx, ny, -1.0, (nx == CW - 1 and ny == 0)
def cliff_run(method, eps, n_ep, alpha=0.5):
    Q = [[[0.0] * 4 for _ in range(CH)] for _ in range(CW)]; rets = []
    def pick(x, y):
        if pyr.random() < eps: return pyr.randrange(4)
        q = Q[x][y]; m = max(q); return pyr.choice([i for i in range(4) if q[i] == m])
    for ep in range(n_ep):
        x, y = 0, 0; a = pick(x, y); G = 0.0; done = False; n = 0
        while not done and n < 1000:
            nx, ny, r, done = cliff_step(x, y, a); G += r; n += 1
            a2 = pick(nx, ny)
            nxt = 0.0 if done else (Q[nx][ny][a2] if method == 'sarsa' else max(Q[nx][ny]))
            Q[x][y][a] += alpha * (r + nxt - Q[x][y][a]); x, y, a = nx, ny, a2
        rets.append(G)
    x, y, L, top = 0, 0, 0, 0                            # 学到的贪心路径（不探索）
    while not (x == CW - 1 and y == 0) and L < 100:
        q = Q[x][y]; x, y, r, _ = cliff_step(x, y, q.index(max(q))); L += 1; top = max(top, y)
    return np.array(rets), L
for eps in [0.1, 0.02]:
    for method in ['sarsa', 'q']:
        out = [cliff_run(method, eps, 500) for _ in range(30)]
        R_ = np.mean([o[0] for o in out], 0); Ls = [o[1] for o in out]
        print(f"    ε={eps:<4} {'SARSA' if method == 'sarsa' else 'Q-learning':<10}：最后 100 局平均回报 {R_[-100:].mean():7.2f}，贪心路径步数中位数 {int(np.median(Ls))}")

# ---------------------------------------------------------------
print("\n[8] 策略梯度的方差：a_t ~ Bern(σ(θ))，r_t = c + a_t + N(0,1)，θ = 0，真实梯度 T·p(1−p)；G0 = 整条回报，Gt = 从 t 起，Gt-b = 再减基线")
def pg_estimators(T, c, theta, n, sd=1.0):
    p = 1 / (1 + np.exp(-theta))
    A = (rng.random((n, T)) < p).astype(float)
    Rw = c + A + sd * rng.standard_normal((n, T))
    score = A - p                                    # ∂/∂θ log π(a) = a − p
    G = Rw.sum(1, keepdims=True)
    Gt = np.cumsum(Rw[:, ::-1], 1)[:, ::-1]          # 从 t 起的回报（reward-to-go）
    bt = (T - np.arange(T)) * (c + p)                 # b_t = E[G_t]
    return p, {"G0": (score * G).sum(1), "Gt": (score * Gt).sum(1), "Gt-b": (score * (Gt - bt)).sum(1)}
for T, c in [(1, 0.0), (1, 5.0), (10, 0.0), (10, 5.0), (50, 0.0)]:
    p, est = pg_estimators(T, c, 0.0, 200000)
    s = "；".join(f"{k} 均值 {v.mean():.2f} 方差 {v.var():.1f}" for k, v in est.items())
    print(f"    T={T:<3} c={c}：真实梯度 {T * p * (1 - p):.2f}｜{s}")

# ---------------------------------------------------------------
print("\n[9] 短走廊（Sutton & Barto 例 13.1），30 次重复的平均")
def corridor_J(p):
    # V0 = −1 + p V1 + (1−p) V0；V1 = −1 + p V0 + (1−p) V2；V2 = −1 + (1−p) V1
    A = np.array([[p, -p, 0], [-p, 1, -(1 - p)], [0, -(1 - p), 1]]); b = -np.ones(3)
    return linalg.solve(A, b)[0]
res_opt = optimize.minimize_scalar(lambda p: -corridor_J(p), bounds=(0.01, 0.99), method='bounded')
print(f"    J(p) = V(起点)：J(0.1) = {corridor_J(0.1):.2f}，J(0.5) = {corridor_J(0.5):.2f}，J(0.9) = {corridor_J(0.9):.2f}；"
      f"最优 p* = {res_opt.x:.4f}（解析 2 − √2 = {2 - np.sqrt(2):.4f}），J(p*) = {-res_opt.fun:.4f}")
def corridor_step(s, a):                                 # a = 1 向右；状态 1 中方向相反
    return max(0, s + (1 if a else -1) * (-1 if s == 1 else 1))
def corridor_run(method, n_ep, a_th, a_w=0.0, theta0=(0.0, 2.2)):
    """策略只有两个参数 (θ_右, θ_左)，看不到状态；评论家 / 基线 w[s] 是表格型的（可以看到状态）。"""
    th = list(theta0); w = [0.0] * 4; Gs = []
    for ep in range(n_ep):
        pR = 1 / (1 + np.exp(-(th[0] - th[1]))); s, traj = 0, []
        while s < 3 and len(traj) < 1000:
            a = 1 if pyr.random() < pR else 0
            s2 = corridor_step(s, a); traj.append((s, a))
            if method == 'ac':                           # δ = r + v(s') − v(s)
                delta = -1.0 + w[s2] - w[s]; w[s] += a_w * delta
                gsc = a - pR                             # ∂ log π / ∂θ_右 = a − p，∂/∂θ_左 = −(a − p)
                th[0] += a_th * delta * gsc; th[1] -= a_th * delta * gsc
                pR = 1 / (1 + np.exp(-(th[0] - th[1])))
            s = s2
        L = len(traj); Gs.append(-L)
        if method != 'ac':
            for t, (s, a) in enumerate(traj):
                Gt = -(L - t); gsc = a - pR
                if method == 'baseline':
                    d = Gt - w[s]; w[s] += a_w * d
                else:
                    d = Gt
                th[0] += a_th * d * gsc; th[1] -= a_th * d * gsc
    return np.array(Gs)
print(f"    初始策略 θ = (0, 2.2)：P(右) = {1 / (1 + np.exp(2.2)):.3f}，J = {corridor_J(1 / (1 + np.exp(2.2))):.2f}")
for nm, method, a_th, a_w in [('REINFORCE', 'reinforce', 2 ** -13, 0), ('REINFORCE', 'reinforce', 2 ** -9, 0),
                             ('REINFORCE + 基线', 'baseline', 2 ** -9, 2 ** -6), ('Actor–Critic', 'ac', 2 ** -7, 2 ** -4)]:
    runs = np.array([corridor_run(method, 1000, a_th, a_w) for _ in range(30)]); m = runs.mean(0)
    print(f"    {nm:<15} α_θ=2^{int(np.log2(a_th))}{'' if not a_w else f'，α_w=2^{int(np.log2(a_w))}'}：局 1–50 {m[:50].mean():7.2f}｜"
          f"201–250 {m[200:250].mean():7.2f}｜951–1000 {m[950:].mean():7.2f}｜末 100 局均值的跨重复标准差 {runs[:, 900:].mean(1).std():.2f}")

# ---------------------------------------------------------------
MU = np.array([1.0, 0.8, 0.6, 0.3, 0.0]); SDR = 1.5
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
def ppo_update(th, p0, a, adv, epochs, lr, clip, eps_clip=0.2):
    """在同一批 (a, adv) 上做 epochs 轮全批量梯度上升；clip=False 为不截断的重要性采样代理目标。"""
    for e in range(epochs):
        p = softmax(th); rho = p[a] / p0[a]
        dr = rho[:, None] * (np.eye(5)[a] - p[None, :])         # ∂ρ_i/∂θ = ρ_i (e_{a_i} − π)
        active = np.ones(len(a), bool) if not clip else ~(((adv > 0) & (rho > 1 + eps_clip)) | ((adv < 0) & (rho < 1 - eps_clip)))
        th = th + lr * (active[:, None] * adv[:, None] * dr).mean(0)
    return th
print("\n[10] PPO 截断：5 动作 softmax，奖励均值 (1.0, 0.8, 0.6, 0.3, 0.0)、标准差 1.5，N = 32，优势 = r − 批均值，学习率 2，ε = 0.2")
print("    (a) 一批数据上做 E 轮（1 000 次重复）")
for clip in [False, True]:
    for E in [1, 5, 20]:
        st = []
        for _ in range(1000):
            th0 = np.zeros(5); p0 = softmax(th0)
            a = rng.choice(5, size=32, p=p0); r = MU[a] + SDR * rng.standard_normal(32); adv = r - r.mean()
            p = softmax(ppo_update(th0, p0, a, adv, E, 2.0, clip)); rho = p[a] / p0[a]
            surr = np.mean(np.minimum(rho * adv, np.clip(rho, 0.8, 1.2) * adv)) if clip else np.mean(rho * adv)
            st.append((p @ MU - p0 @ MU, surr, np.sum(p0 * np.log(p0 / p)), p.max()))
        x = np.array(st)
        print(f"      {'PPO-clip' if clip else '不截断  '} E={E:>2}：真实 ΔJ {x[:, 0].mean():+.3f}，代理目标 {x[:, 1].mean():+.3f}，"
              f"KL(π_old‖π) {x[:, 2].mean():.3f}，max π {x[:, 3].mean():.2f}")
print("    (b) 迭代 30 批、每批 E 轮（300 次重复）")
for E in [1, 10]:
    for clip in [False, True]:
        Js, wrong = [], 0
        for _ in range(300):
            th = np.zeros(5); J = []
            for it in range(30):
                p0 = softmax(th); a = rng.choice(5, size=32, p=p0); r = MU[a] + SDR * rng.standard_normal(32)
                th = ppo_update(th, p0, a, r - r.mean(), E, 2.0, clip); J.append(softmax(th) @ MU)
            pf = softmax(th); wrong += (pf.argmax() != 0) and pf.max() > 0.8; Js.append(J)
        Js = np.array(Js)
        print(f"      E={E:>2} {'PPO-clip' if clip else '不截断  '}：平均 J 第 5 批 {Js[:, 4].mean():.3f}，第 30 批 {Js[:, 29].mean():.3f}（10% 分位 {np.quantile(Js[:, 29], 0.1):.3f}），"
              f"锁死在次优动作（π>0.8）{wrong / 300:.3f}")
print(f"    参考：J(均匀策略) = {MU.mean():.2f}，最优 J = {MU.max():.2f}")
