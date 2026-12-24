"""E01 博弈论 I：均衡与零和博弈。

逆向归纳与标准式、重复剔除劣势策略、纯 / 混合纳什均衡（无差异条件与支撑枚举）、
连续策略的手续费竞争（Hotelling–Bertrand）、logit 平滑最优反应的不动点、
零和博弈 = 线性规划（scipy linprog 解原问题与对偶）、相关均衡（线性规划）、
有限期讨价还价的子博弈完美均衡、重复囚徒困境（触发策略阈值、带执行噪声的长期平均收益）、
复制子动态与有限种群模拟。只用 numpy / scipy；所有收益数字都是示意性的。
"""
import itertools
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(2024)
np.set_printoptions(precision=4, suppress=True)


def pure_nash(A, B, strict=False):
    """纯策略纳什均衡：A、B 分别是行、列玩家的收益矩阵。"""
    out = []
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if A[i, j] >= A[:, j].max() - 1e-12 and B[i, j] >= B[i, :].max() - 1e-12:
                out.append((i, j))
    return out


def support_enum(A, B, tol=1e-9):
    """支撑枚举：对每一对等大小的支撑，解无差异方程，检查非负与无正偏离。适用于非退化的小博弈。"""
    m, n = A.shape
    eq = []
    for k in range(1, min(m, n) + 1):
        for I in itertools.combinations(range(m), k):
            for J in itertools.combinations(range(n), k):
                # 列玩家的 q（支撑 J）使行玩家在 I 上无差异：A[I,J] q = v 1，sum q = 1
                Mq = np.zeros((k + 1, k + 1)); Mq[:k, :k] = A[np.ix_(I, J)]; Mq[:k, k] = -1; Mq[k, :k] = 1
                Mp = np.zeros((k + 1, k + 1)); Mp[:k, :k] = B[np.ix_(I, J)].T; Mp[:k, k] = -1; Mp[k, :k] = 1
                rhs = np.r_[np.zeros(k), 1]
                try:
                    sq = np.linalg.solve(Mq, rhs); sp = np.linalg.solve(Mp, rhs)
                except np.linalg.LinAlgError:
                    continue
                q = np.zeros(n); q[list(J)] = sq[:k]; p = np.zeros(m); p[list(I)] = sp[:k]
                if q.min() < -tol or p.min() < -tol:
                    continue
                if (A @ q).max() > sq[k] + tol or (p @ B).max() > sp[k] + tol:
                    continue
                if not any(np.allclose(p, e[0]) and np.allclose(q, e[1]) for e in eq):
                    eq.append((p, q, p @ A @ q, p @ B @ q))
    return eq


# ---------------------------------------------------------------
print("[1] 进入博弈：逆向归纳 vs 标准式的纳什均衡")
M_, D_, K_, W_ = 10.0, 4.0, 1.0, -2.0           # 垄断利润、双寡头利润、进入成本、价格战利润
leaf = {"不进入": (0.0, M_), "进入-容纳": (D_ - K_, D_), "进入-价格战": (W_ - K_, W_)}
inc = "容纳" if leaf["进入-容纳"][1] >= leaf["进入-价格战"][1] else "价格战"
ent = "进入" if leaf["进入-" + inc][0] > leaf["不进入"][0] else "不进入"
print(f"    逆向归纳：{ent} / {inc}，收益 {leaf[ent + ('-' + inc if ent == '进入' else '')]}")
A1 = np.array([[W_ - K_, D_ - K_], [0, 0]]); B1 = np.array([[W_, D_], [M_, M_]])   # 行：进入/不进入；列：价格战/容纳
names_r, names_c = ["进入", "不进入"], ["价格战", "容纳"]
print("    标准式纯策略纳什均衡：", [(names_r[i], names_c[j]) for i, j in pure_nash(A1, B1)])
q_thr = (D_ - K_) / ((D_ - K_) - (W_ - K_))
print(f"    支撑「不进入」所需的价格战概率 q ≥ {q_thr:.2f}")

# ---------------------------------------------------------------
print("\n[2] 重复剔除严格劣势策略：两家交易所的手续费档位（bp）")
fees = np.array([1, 3, 5, 7, 9.0]); t_h, b_h = 5.0, 0.1
s1 = np.clip(0.5 + b_h + (fees[None, :] - fees[:, None]) / (2 * t_h), 0, 1)   # 行 = 大所的份额
A2 = fees[:, None] * s1 * 10; B2 = fees[None, :] * (1 - s1) * 10
R, C, log = list(range(5)), list(range(5)), []
while True:
    hit = None
    for r in R:
        for r2 in R:
            if r2 != r and all(A2[r2, c] > A2[r, c] for c in C):
                hit = ("大所", r, r2); break
        if hit: break
    if not hit:
        for c in C:
            for c2 in C:
                if c2 != c and all(B2[r, c2] > B2[r, c] for r in R):
                    hit = ("小所", c, c2); break
            if hit: break
    if not hit: break
    who, x, y = hit
    (R if who == "大所" else C).remove(x)
    log.append(f"{who}-{fees[x]:.0f}")
print("    剔除顺序（被删的一方-费率）：", "，".join(log))
print(f"    剩下：大所 {fees[R]}，小所 {fees[C]}；纯策略纳什均衡 {[(fees[i], fees[j]) for i, j in pure_nash(A2, B2)]}")
# 被混合策略严格占优：LP  max ε  s.t. Σ σ_k A[k, c] ≥ A[r, c] + ε
Am = np.array([[3, 0], [0, 3], [1, 1.0]])
res = linprog(c=[0, 0, -1], A_ub=np.c_[-Am[:2].T, np.ones(2)], b_ub=-Am[2], A_eq=[[1, 1, 0]], b_eq=[1], bounds=[(0, None), (0, None), (None, None)])
print(f"    混合占优：C 被 σ={res.x[:2]} 的 A、B 混合占优，余量 ε={res.x[2]:.2f}")

# ---------------------------------------------------------------
print("\n[3] 2×2 博弈：无差异条件与支撑枚举")
c_, L_, g_, F_ = 1.0, 4.0, 2.0, 6.0               # 审查成本、刷量造成的损失、刷量收益、罚款
A3 = np.array([[-c_, -c_], [-L_, 0]]); B3 = np.array([[-F_, 0], [g_, 0]])   # 行：审查/不审查；列：刷量/守规
p_star = g_ / (g_ + F_); q_star = c_ / L_
print(f"    检查博弈：p* = g/(g+F) = {p_star:.4f}，q* = c/L = {q_star:.4f}")
for p, q, va, vb in support_enum(A3, B3):
    print(f"    支撑枚举：p = {p}, q = {q}，收益 ({va:.4f}, {vb:.4f})")
print("    罚款 F = 6, 12, 24 时审查概率", [round(g_ / (g_ + F2), 4) for F2 in [6, 12, 24]], "，刷量概率恒为", c_ / L_)
presets = {
    "囚徒困境（做市商价差战）": (np.array([[3, 0], [5, 1.0]]), np.array([[3, 5], [0, 1.0]])),
    "协调（矿工选链）": (np.array([[2, 0], [0, 1.0]]), np.array([[2, 0], [0, 1.0]])),
    "胆小鬼（抢同一笔套利）": (np.array([[6, 2], [7, 0.0]]), np.array([[6, 7], [2, 0.0]])),
}
for nm, (A, B) in presets.items():
    eqs = support_enum(A, B)
    print(f"    {nm}：" + "；".join(f"(p,q)=({e[0][0]:.3f},{e[1][0]:.3f}) 收益({e[2]:.2f},{e[3]:.2f})" for e in eqs))

# ---------------------------------------------------------------
print("\n[4] 连续策略：两家交易所的手续费竞争（Hotelling 差异化 Bertrand）")
def br(fo, c, t, grid=np.linspace(0, 40, 40001)):
    s = np.clip(0.5 + (fo - grid) / (2 * t), 0, 1)
    return grid[np.argmax((grid - c) * s)]
for t, c1, c2 in [(4.0, 1.0, 1.0), (4.0, 1.0, 2.5), (0.5, 1.0, 1.0)]:
    f1 = f2 = 20.0
    for it in range(60):
        f1n, f2n = br(f2, c1, t), br(f1, c2, t)
        if abs(f1n - f1) + abs(f2n - f2) < 1e-6: break
        f1, f2 = f1n, f2n
    print(f"    t={t}, c=({c1},{c2})：迭代 {it} 轮 f=({f1:.3f}, {f2:.3f})；闭式 ({t + (2 * c1 + c2) / 3:.3f}, {t + (2 * c2 + c1) / 3:.3f})")

# ---------------------------------------------------------------
print("\n[5] 存在性：logit 平滑最优反应的不动点（检查博弈）")
sig = lambda z: 1 / (1 + np.exp(-z))
def logit_fp(lam):
    phi = lambda p: sig(lam * (L_ * sig(lam * (g_ - (g_ + F_) * p)) - c_))   # p → q(p) → p'
    lo, hi = 0.0, 1.0                                                         # φ(p) − p 连续且两端异号 → 二分
    for _ in range(100):
        mid = (lo + hi) / 2
        if phi(mid) - mid > 0: lo = mid
        else: hi = mid
    p = (lo + hi) / 2; return p, sig(lam * (g_ - (g_ + F_) * p))
print("    λ = 0.5, 2, 10, 100 的不动点 (p, q)：", "，".join("({:.4f}, {:.4f})".format(*logit_fp(l)) for l in [0.5, 2, 10, 100]))

# ---------------------------------------------------------------
print("\n[6] 零和博弈 = 线性规划：防守者 vs 攻击者")
val, s_on, s_off = np.array([10.0, 5.0, 2.0]), 0.2, 0.8   # 跨链桥、热钱包、预言机的可盗价值（百万美元）；被监控 / 未被监控时的成功率
A6 = -np.array([[s_on * val[0], s_off * val[1], s_off * val[2]], [s_off * val[0], s_on * val[1], s_off * val[2]]])
print("    A =", A6.tolist())
def solve_zero_sum(A):
    m, n = A.shape
    # 行玩家：max v  s.t. A^T p ≥ v·1, Σp = 1, p ≥ 0   （变量 [p, v]）
    r = linprog(np.r_[np.zeros(m), -1], A_ub=np.c_[-A.T, np.ones(n)], b_ub=np.zeros(n),
                A_eq=[np.r_[np.ones(m), 0]], b_eq=[1], bounds=[(0, None)] * m + [(None, None)], method="highs")
    # 列玩家（对偶）：min w  s.t. A q ≤ w·1, Σq = 1, q ≥ 0
    d = linprog(np.r_[np.zeros(n), 1], A_ub=np.c_[A, -np.ones(m)], b_ub=np.zeros(m),
                A_eq=[np.r_[np.ones(n), 0]], b_eq=[1], bounds=[(0, None)] * n + [(None, None)], method="highs")
    return r.x[:m], r.x[m], d.x[:n], d.x[n], r.ineqlin.marginals
p6, v6, q6, w6, mu = solve_zero_sum(A6)
print(f"    原问题 p* = {p6}，v = {v6:.6f}；对偶 q* = {q6}，w = {w6:.6f}；影子价格 {-mu}")
A_rand = rng.normal(size=(6, 6))
p, v, q, w, _ = solve_zero_sum(A_rand)
print(f"    随机 6×6：v = {v:.6f}，w = {w:.6f}，|v−w| = {abs(v - w):.1e}，支撑 {np.sum(p > 1e-9)}/{np.sum(q > 1e-9)}，min_j(p*ᵀA)_j = {(p @ A_rand).min():.6f}，max_i(Aq*)_i = {(A_rand @ q).max():.6f}")
pp = rng.dirichlet(np.ones(6), 2000); qq = rng.dirichlet(np.ones(6), 2000)
print(f"    弱对偶成立的比例（2000 对随机 p, q）= {np.mean((pp @ A_rand).min(1) <= (A_rand @ qq.T).max(0)):.3f}")
rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0.0]])
p, v, q, w, _ = solve_zero_sum(rps)
print(f"    石头剪刀布：v = {v:.2e}，p* = {p}")

# ---------------------------------------------------------------
print("\n[7] 相关均衡：胆小鬼博弈（退让 Y / 激进 A）")
A7, B7 = presets["胆小鬼（抢同一笔套利）"]
def ce_lp(A, B, obj):
    # 变量 π(i,j) 按行展开；激励约束：对行玩家被建议 i、考虑改成 i'：Σ_j π(i,j)[A(i,j) − A(i',j)] ≥ 0
    m, n = A.shape; rows = []
    for i in range(m):
        for i2 in range(m):
            if i2 != i:
                r = np.zeros((m, n)); r[i, :] = A[i, :] - A[i2, :]; rows.append(-r.ravel())
    for j in range(n):
        for j2 in range(n):
            if j2 != j:
                r = np.zeros((m, n)); r[:, j] = B[:, j] - B[:, j2]; rows.append(-r.ravel())
    res = linprog(-obj.ravel(), A_ub=np.array(rows), b_ub=np.zeros(len(rows)), A_eq=[np.ones(m * n)], b_eq=[1], bounds=[(0, None)] * (m * n), method="highs")
    return res.x.reshape(m, n)
pi = ce_lp(A7, B7, A7 + B7)
print(f"    最大总收益 CE π = {pi.ravel()}，每人 {np.sum(pi * A7):.4f}")
for nm, P in [("交通灯", np.array([[0, .5], [.5, 0]])), ("三格各 1/3", np.array([[1, 1], [1, 0]]) / 3),
              ("混合纳什乘积分布", np.outer([2 / 3, 1 / 3], [2 / 3, 1 / 3]))]:
    ic = min(P[0] @ (A7[0] - A7[1]), P[1] @ (A7[1] - A7[0]), P[:, 0] @ (B7[:, 0] - B7[:, 1]), P[:, 1] @ (B7[:, 1] - B7[:, 0]))
    print(f"    {nm}：每人 {np.sum(P * A7):.4f}，最小激励余量 {ic:+.4f}")

# ---------------------------------------------------------------
print("\n[8] 子博弈完美：有限轮讨价还价（场外大宗交易分剩余）")
def bargain(T, d1, d2):
    x = 1.0                                   # 最后一轮的提议者拿走全部
    for t in range(T - 1, 0, -1):             # 第 t 轮提议者 = 1（t 奇）或 2（t 偶）；回应者的折现因子
        d_resp = d2 if t % 2 == 1 else d1
        x = 1 - d_resp * x
    return x                                  # 第 1 轮提议者（玩家 1）的份额
print("    δ=0.9，T = 1, 2, 3, 4, 10, 50 时玩家 1 的份额：", [round(bargain(T, .9, .9), 4) for T in [1, 2, 3, 4, 10, 50]])
print(f"    极限 (1−δ2)/(1−δ1δ2) = {(1 - .9) / (1 - .81):.4f}；δ=(0.95, 0.8)：{(1 - .8) / (1 - .95 * .8):.4f}（T=200 倒推 {bargain(200, .95, .8):.4f}）")

# ---------------------------------------------------------------
print("\n[9] 重复囚徒困境：触发策略与执行噪声")
Rr, Ss, Tt, Pp = 3.0, 0.0, 5.0, 1.0
print(f"    冷酷触发阈值 δ* = {(Tt - Rr) / (Tt - Pp):.3f}；卡特尔 n = 2, 3, 5, 10 时 δ* =", [round(1 - 1 / n, 3) for n in [2, 3, 5, 10]])
# 单期冷酷 = 只看上一期的冷酷触发（上期 CC 才合作）：两人同时出错回到 CC 时会恢复，不是真正的永久惩罚
strategies = {"单期冷酷": [1, 0, 0, 0], "以牙还牙": [1, 0, 1, 0], "宽容以牙还牙": [1, 1 / 3, 1, 1 / 3], "赢留输变": [1, 0, 0, 1]}
U = np.array([Rr, Ss, Tt, Pp])                 # 结果 CC, CD, DC, DD 下自己的收益
def stationary(s, eps):
    # 状态 = 上一轮 (自己, 对手) ∈ {CC, CD, DC, DD}；对手看到的是 (对手, 自己)
    swap = [0, 2, 1, 3]; Pm = np.zeros((4, 4))
    for st in range(4):
        a = s[st] * (1 - eps) + (1 - s[st]) * eps; b = s[swap[st]] * (1 - eps) + (1 - s[swap[st]]) * eps
        Pm[st] = [a * b, a * (1 - b), (1 - a) * b, (1 - a) * (1 - b)]
    w, V = np.linalg.eig(Pm.T); v = np.real(V[:, np.argmin(abs(w - 1))]); return v / v.sum()
def simulate(s, eps, H, reps, rng):
    tot = np.zeros(reps); st = np.zeros(reps, int)            # 初始都合作（状态 CC）
    swap = np.array([0, 2, 1, 3]); s = np.array(s)
    for t in range(H):
        a = rng.random(reps) < np.abs((rng.random(reps) < eps) - s[st])   # 意图合作的概率 s[st]，再以 ε 翻转
        b = rng.random(reps) < np.abs((rng.random(reps) < eps) - s[swap[st]])
        st = np.where(a, np.where(b, 0, 1), np.where(b, 2, 3)); tot += U[st]
    return tot / H
eps = 0.05
for nm, s in strategies.items():
    pi_s = stationary(s, eps)
    mc = simulate(s, eps, 2000, 400, rng)
    print(f"    ε={eps} {nm}：理论 {pi_s @ U:.4f}，模拟 {mc.mean():.4f} ± {mc.std() / np.sqrt(len(mc)):.4f}")

# ---------------------------------------------------------------
print("\n[10] 复制子动态")
def rps_w(w): return np.array([[0, -1, w], [w, 0, -1], [-1, w, 0.0]])
def rhs(x, A): f = A @ x; return x * (f - x @ f)
def rk4(x, A, dt, n):
    for _ in range(n):
        k1 = rhs(x, A); k2 = rhs(x + dt / 2 * k1, A); k3 = rhs(x + dt / 2 * k2, A); k4 = rhs(x + dt * k3, A)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x
x0 = np.array([0.6, 0.25, 0.15])
for w in [0.6, 1.0, 1.5]:
    xT = rk4(x0, rps_w(w), 0.01, 4000)
    print(f"    w = {w}：x(40) = {xT}，x1x2x3：{np.prod(x0):.5f} → {np.prod(xT):.5f}")
V_, C_ = 4.0, 10.0
HD = np.array([[(V_ - C_) / 2, V_], [0, V_ / 2]])
print(f"    鹰鸽 V/C = {V_ / C_:.2f}，该处 ẋ = {rhs(np.array([V_ / C_, 1 - V_ / C_]), HD)[0]:.1e}")
N, G, s_sel, mu = 500, 3000, 0.2, 0.002
x = 0.05; path = []
for gen in range(G):
    fH = np.exp(s_sel * (HD[0] @ [x, 1 - x])); fD = np.exp(s_sel * (HD[1] @ [x, 1 - x]))
    pH = x * fH / (x * fH + (1 - x) * fD); pH = pH * (1 - mu) + (1 - pH) * mu
    x = rng.binomial(N, pH) / N; path.append(x)
path = np.array(path)
print(f"    Wright–Fisher N={N}：后半段均值 {path[G // 2:].mean():.4f}，标准差 {path[G // 2:].std():.4f}")
