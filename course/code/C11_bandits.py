"""C11 多臂老虎机：Hoeffding 与 UCB 奖励项、Thompson 采样的 Beta 后验、遗憾分解、
先探索后利用（ETC）、ε-greedy / UCB1 / KL-UCB / Thompson 的遗憾对比与 Lai–Robbins 下界、
非平稳（折扣 Thompson、滑动窗口 UCB）、上下文老虎机 LinUCB、A/B 测试与老虎机的取舍。

只用 numpy / scipy / sklearn。
"""
import numpy as np
from scipy import stats, integrate
from sklearn.linear_model import Ridge

rng = np.random.default_rng(11)
np.set_printoptions(precision=4, suppress=True)


def kl_bern(p, q):
    """Bernoulli 的 KL 散度 KL(Ber(p) || Ber(q))。"""
    p = np.clip(p, 1e-12, 1 - 1e-12); q = np.clip(q, 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


# ---------------------------------------------------------------
print("[1] Hoeffding 尾界与 UCB1 的奖励项")
mu, n, B = 0.3, 20, 200_000
xbar = rng.binomial(n, mu, B) / n
for c in [0.1, 0.2, 0.3]:
    print(f"    n={n}, μ={mu}：P(μ̂ − μ ≥ {c}) 模拟 {np.mean(xbar - mu >= c - 1e-12):.4f} ≤ Hoeffding exp(−2nc²) = {np.exp(-2 * n * c * c):.4f}")
t = 11
for nn in [4, 3]:
    print(f"    δ = t⁻⁴ ⇒ c = √(ln(1/δ)/(2n)) = √(2 ln t / n)：t={t}, n={nn} 时 c = {np.sqrt(2 * np.log(t) / nn):.4f}")
print("    手算：3 个交易所，前 10 轮的下单次数 n = (4, 3, 3)，成交次数 s = (2, 2, 1)；第 t = 11 轮决策")
n_a = np.array([4, 3, 3]); s_a = np.array([2, 2, 1])
mh = s_a / n_a; bonus = np.sqrt(2 * np.log(t) / n_a)
print(f"    均值 μ̂ = {mh}，奖励项 √(2 ln 11 / n) = {bonus}，UCB 指数 = {mh + bonus} → 选第 {np.argmax(mh + bonus) + 1} 个")
eps = 0.1
print(f"    对照 ε-greedy（ε = {eps}）：选第 2 个的概率 = 1 − ε + ε/3 = {1 - eps + eps / 3:.4f}，其余各 {eps / 3:.4f}")

# ---------------------------------------------------------------
print("\n[2] Thompson 采样：两个策略的 Beta 后验（先验 Beta(1,1)）")
aA, bA, aB, bB = 1 + 3, 1 + 1, 1 + 1, 1 + 1       # A：3 胜 1 负；B：1 胜 1 负
pB = integrate.quad(lambda x: stats.beta.pdf(x, aB, bB) * stats.beta.cdf(x, aA, bA), 0, 1)[0]
print(f"    A ~ Beta({aA},{bA})，均值 {aA / (aA + bA):.4f}；B ~ Beta({aB},{bB})，均值 {aB / (aB + bB):.4f}")
print(f"    P(θ_B > θ_A) = ∫ f_B(x) F_A(x) dx = {pB:.4f}（精确分数 {pB * 35:.4f}/35），即 Thompson 选 B 的概率")
draws = rng.beta(aB, bB, 400_000) > rng.beta(aA, bA, 400_000)
print(f"    蒙特卡洛：{draws.mean():.4f}")
print(f"    B 再赢一次 → Beta(3,2)：P(θ_B > θ_A) = {integrate.quad(lambda x: stats.beta.pdf(x, 3, 2) * stats.beta.cdf(x, aA, bA), 0, 1)[0]:.4f}")


# ---------------------------------------------------------------
def run(policy, mu, T, R, rng, **kw):
    """向量化地同时跑 R 条独立的 Bernoulli 老虎机。返回 (每步伪遗憾的平均累积, 最终各臂次数 N[R,K])。"""
    mu = np.asarray(mu); K = len(mu); best = mu.max()
    N = np.zeros((R, K)); S = np.zeros((R, K)); reg = np.zeros(T); rows = np.arange(R)
    for t in range(1, T + 1):
        if policy == "ts":
            a = np.argmax(rng.beta(S + 1, N - S + 1), axis=1)
        elif t <= K:
            a = np.full(R, t - 1)
        else:
            m = S / N
            if policy == "greedy":
                idx = m
            elif policy == "eps":
                idx = m
            elif policy == "ucb":
                idx = m + np.sqrt(2 * np.log(t) / N)
            elif policy == "klucb":
                lo, hi = m.copy(), np.ones_like(m); bound = np.log(t) / N
                for _ in range(25):
                    q = (lo + hi) / 2; ok = kl_bern(m, q) <= bound
                    lo = np.where(ok, q, lo); hi = np.where(ok, hi, q)
                idx = lo
            a = np.argmax(idx + 1e-9 * rng.random((R, K)), axis=1)
            if policy == "eps":
                e = kw["eps"] if "eps" in kw else min(1.0, kw["c"] * K / t)
                ex = rng.random(R) < e
                a = np.where(ex, rng.integers(0, K, R), a)
        r = rng.random(R) < mu[a]
        N[rows, a] += 1; S[rows, a] += r
        reg[t - 1] = np.mean(best - mu[a])
    return np.cumsum(reg), N


print("\n[3] 遗憾分解：R_T = Σ_a Δ_a E[N_a(T)]")
mu3 = np.array([0.6, 0.5, 0.4]); N3 = np.array([70, 20, 10])
print(f"    手算：μ = {mu3}，T = 100，N = {N3}：R = 0.1×20 + 0.2×10 = {np.sum((mu3.max() - mu3) * N3):.1f}")
cr, N = run("eps", mu3, 1000, 2000, rng, eps=0.1)
print(f"    模拟（ε = 0.1，T = 1000，2000 次）：直接累计 Σ_t (μ* − μ_At) = {cr[-1]:.3f}；Σ_a Δ_a · mean(N_a) = {np.sum((mu3.max() - mu3) * N.mean(0)):.3f}")
print(f"    平均次数 E[N_a] = {N.mean(0)}；理论 ε 部分下界 εT(1/K)ΣΔ = {0.1 * 1000 / 3 * 0.3:.3f}")

# ---------------------------------------------------------------
print("\n[4] 先探索后利用（ETC）：两个 N(μ_i, 1) 臂，差距 Δ")
T = 10000
for D in [0.1, 0.2, 0.5]:
    ms = np.arange(1, T // 2)
    Rm = ms * D + (T - 2 * ms) * D * stats.norm.cdf(-D * np.sqrt(ms / 2))
    m_star = int(np.ceil(4 / D ** 2 * np.log(T * D ** 2 / 4)))
    print(f"    Δ={D}：精确最优 m = {ms[np.argmin(Rm)]}，遗憾 {Rm.min():.2f}；公式 m* = (4/Δ²)ln(TΔ²/4) = {m_star}，遗憾 {Rm[m_star - 1]:.2f}；"
          f"m=50 时 {Rm[49]:.2f}，m=1000 时 {Rm[999]:.2f}")
D, m = 0.2, 300
R = 20000
x1 = rng.normal(D, 1 / np.sqrt(m), R); x2 = rng.normal(0, 1 / np.sqrt(m), R)
wrong = x2 > x1
print(f"    蒙特卡洛（Δ=0.2, m=300，{R} 次）：选错概率 {wrong.mean():.4f}（理论 Φ(−Δ√(m/2)) = {stats.norm.cdf(-D * np.sqrt(m / 2)):.4f}），"
      f"遗憾 {np.mean(m * D + (T - 2 * m) * D * wrong):.2f}（理论 {m * D + (T - 2 * m) * D * stats.norm.cdf(-D * np.sqrt(m / 2)):.2f}）")

# ---------------------------------------------------------------
print("\n[5] 5 个交易所的成交率 μ = (0.40, 0.45, 0.50, 0.55, 0.60)，T = 10 000，各 300 次重复")
mu5 = np.array([0.40, 0.45, 0.50, 0.55, 0.60]); T = 10000; R = 300
Dl = mu5.max() - mu5; sub = Dl > 0
c_lr = np.sum(Dl[sub] / kl_bern(mu5[sub], mu5.max()))
print(f"    Lai–Robbins 常数 Σ Δ_a / KL(μ_a, μ*) = {c_lr:.2f}；下界 c·ln T：T=1000 时 {c_lr * np.log(1000):.1f}，T=10000 时 {c_lr * np.log(T):.1f}")
res = {}
for name, pol, kw in [("greedy", "greedy", {}), ("ε=0.1", "eps", {"eps": 0.1}), ("ε_t=min(1,5K/t)", "eps", {"c": 5}),
                      ("UCB1", "ucb", {}), ("KL-UCB", "klucb", {}), ("Thompson", "ts", {})]:
    cr, N = run(pol, mu5, T, R, rng, **kw)
    res[name] = (cr, N)
    # 标准误：用 Σ Δ_a N_a 在各次之间的标准差
    per = (N * Dl).sum(1)
    print(f"    {name:<16} R(1000) = {cr[999]:7.1f}   R(10000) = {cr[-1]:7.1f} ± {per.std() / np.sqrt(R):5.1f}   "
          f"R(10000)/ln(10000) = {cr[-1] / np.log(T):6.2f}   最优臂占比 {N[:, -1].mean() / T:.3f}   "
          f"线性遗憾（R>500）的比例 {np.mean(per > 500):.3f}")
print("    斜率 [R(10000) − R(1000)] / ln 10（与 Lai–Robbins 常数 %.2f 比较）：" % c_lr
      + "，".join(f"{k} {(v[0][-1] - v[0][999]) / np.log(10):.1f}" for k, v in res.items() if k in ("UCB1", "KL-UCB", "Thompson")))

# ---------------------------------------------------------------
print("\n[6] UCB1：次优臂次数 E[N_a(T)] 与两个理论量（T = 10000）")
N_ucb = res["UCB1"][1].mean(0); N_ts = res["Thompson"][1].mean(0)
for a in range(4):
    print(f"    μ_a={mu5[a]:.2f}（Δ={Dl[a]:.2f}）：UCB1 {N_ucb[a]:7.1f}，Thompson {N_ts[a]:7.1f}，"
          f"Auer 上界 8lnT/Δ² + 1 + π²/3 = {8 * np.log(T) / Dl[a] ** 2 + 1 + np.pi ** 2 / 3:8.1f}，Lai–Robbins lnT/KL = {np.log(T) / kl_bern(mu5[a], 0.6):7.1f}")

# ---------------------------------------------------------------
print("\n[7] 非平稳：3 个策略的胜率每 2000 步轮换（T = 10000，200 次）")
T = 10000; R = 200; K = 3
base = np.array([0.55, 0.50, 0.45])
def mu_at(t): return np.roll(base, (t // 2000) % 3)
def run_ns(kind, R, rng, gamma=0.99, W=500):
    S = np.zeros((R, K)); F = np.zeros((R, K)); reg = 0.0; rows = np.arange(R)
    hist_a = np.zeros((T, R), dtype=int); hist_r = np.zeros((T, R))
    for t in range(T):
        m_ = mu_at(t)
        if kind in ("ts", "dts"):
            a = np.argmax(rng.beta(S + 1, F + 1), axis=1)
        else:   # 滑动窗口 UCB
            if t < K:
                a = np.full(R, t)
            else:
                lo = max(0, t - W)
                Nw = np.stack([(hist_a[lo:t] == k).sum(0) for k in range(K)], 1)
                Sw = np.stack([((hist_a[lo:t] == k) * hist_r[lo:t]).sum(0) for k in range(K)], 1)
                idx = np.where(Nw > 0, Sw / np.maximum(Nw, 1) + np.sqrt(2 * np.log(min(t, W)) / np.maximum(Nw, 1)), np.inf)
                a = np.argmax(idx + 1e-9 * rng.random((R, K)), axis=1)
        r = (rng.random(R) < m_[a]).astype(float)
        if kind == "dts":
            S *= gamma; F *= gamma
        S[rows, a] += r; F[rows, a] += 1 - r
        hist_a[t] = a; hist_r[t] = r
        reg += np.mean(m_.max() - m_[a])
    return reg
for name, kind, kw in [("Thompson（不遗忘）", "ts", {}), ("折扣 Thompson γ=0.99", "dts", {"gamma": 0.99}),
                       ("折扣 Thompson γ=0.999", "dts", {"gamma": 0.999}), ("滑动窗口 UCB W=500", "swucb", {"W": 500})]:
    print(f"    {name:<22} R(10000) = {run_ns(kind, R, rng, **kw):7.1f}")
print(f"    参照：均匀随机选 R = {T * np.mean(base.max() - base):.1f}")

# ---------------------------------------------------------------
print("\n[8] 上下文老虎机：LinUCB（d = 4 维市场特征，K = 3 个交易场所，T = 3000，100 次）")
d, K, T, R, sig = 4, 3, 3000, 100, 0.5
def run_lin(kind, rng, alpha=1.0, lam=1.0, eps=0.1):
    tot = np.zeros(T)
    for rep in range(R):
        th = rng.normal(0, 1, (K, d)) / np.sqrt(d)
        A = np.stack([lam * np.eye(d)] * K); b = np.zeros((K, d)); Ainv = np.stack([np.eye(d) / lam] * K)
        Nn = np.zeros(K); Ss = np.zeros(K); reg = np.zeros(T)
        for t in range(T):
            x = np.r_[1.0, rng.normal(0, 1, d - 1)]
            ex = th @ x
            if kind == "lin":
                thh = np.einsum("kij,kj->ki", Ainv, b)
                ucb = thh @ x + alpha * np.sqrt(np.einsum("i,kij,j->k", x, Ainv, x))
                a = int(np.argmax(ucb))
            elif kind == "lin_eps":
                thh = np.einsum("kij,kj->ki", Ainv, b)
                a = int(rng.integers(K)) if rng.random() < eps else int(np.argmax(thh @ x))
            else:   # 不看上下文的 UCB1（奖励是连续值，用同样的形式）
                a = t if t < K else int(np.argmax(Ss / Nn + np.sqrt(2 * np.log(t) / Nn)))
            r = ex[a] + sig * rng.standard_normal()
            if kind.startswith("lin"):
                Ax = Ainv[a] @ x
                Ainv[a] -= np.outer(Ax, Ax) / (1 + x @ Ax)       # Sherman–Morrison
                A[a] += np.outer(x, x); b[a] += r * x
            Nn[a] += 1; Ss[a] += r
            reg[t] = ex.max() - ex[a]
        tot += np.cumsum(reg)
    return tot / R, A, b
for name, kind, kw in [("LinUCB α=1", "lin", {"alpha": 1.0}), ("LinUCB α=0.1", "lin", {"alpha": 0.1}),
                       ("线性 ε-greedy ε=0.1", "lin_eps", {}), ("UCB1（忽略上下文）", "ucb", {})]:
    cr, A, b = run_lin(kind, rng, **kw)
    print(f"    {name:<20} R(500) = {cr[499]:7.1f}   R(3000) = {cr[-1]:7.1f}")
# 岭回归闭式解 A⁻¹b 与 sklearn Ridge 对照
X = np.c_[np.ones(200), rng.normal(0, 1, (200, d - 1))]; y = X @ np.array([0.2, -0.5, 0.3, 0.1]) + sig * rng.standard_normal(200)
th_cf = np.linalg.solve(np.eye(d) + X.T @ X, X.T @ y)
th_sk = Ridge(alpha=1.0, fit_intercept=False).fit(X, y).coef_
print(f"    θ̂ = (λI + XᵀX)⁻¹Xᵀy = {th_cf}；sklearn Ridge(α=1, 无截距) = {th_sk}；最大差 {np.abs(th_cf - th_sk).max():.2e}")
print("    手算（d = 2）：x₁ = (1,0) 得 r = 1.0，x₂ = (1,1) 得 r = 0.5，λ = 1")
A2 = np.eye(2) + np.outer([1, 0], [1, 0]) + np.outer([1, 1], [1, 1]); b2 = 1.0 * np.array([1, 0]) + 0.5 * np.array([1, 1])
A2i = np.linalg.inv(A2); th2 = A2i @ b2
print(f"    A = {A2.tolist()}，b = {b2}，A⁻¹ = {A2i.round(4).tolist()}，θ̂ = {th2}")
for xx in ([1, 1], [1, 0]):
    xx = np.array(xx, float); w = np.sqrt(xx @ A2i @ xx)
    print(f"    x = {xx}：xᵀθ̂ = {xx @ th2:.4f}，√(xᵀA⁻¹x) = {w:.4f}，α = 1 时 UCB = {xx @ th2 + w:.4f}")
x0 = np.array([1.0, 0.5, -1.0, 0.0]); Ainv0 = np.linalg.inv(np.eye(d) + X.T @ X)
print(f"    x = {x0}：x̂ᵀθ = {x0 @ th_cf:.4f}，宽度 √(xᵀA⁻¹x) = {np.sqrt(x0 @ Ainv0 @ x0):.4f}")

# ---------------------------------------------------------------
print("\n[9] A/B 测试 vs 老虎机：两个版本的转化率 (0.10, 0.12)，T = 20 000，各 1000 次")
mu2 = np.array([0.10, 0.12]); T = 20000; R = 1000
# (a) 全程 50/50
nA = T // 2
pa = rng.binomial(nA, mu2[0], R) / nA; pb = rng.binomial(nA, mu2[1], R) / nA
se = np.sqrt(pa * (1 - pa) / nA + pb * (1 - pb) / nA); z = (pb - pa) / se
print(f"    全程 50/50 A/B：遗憾 {T / 2 * 0.02:.1f}；双侧 z 检验显著（α=0.05）的比例（功效）{np.mean(np.abs(z) > 1.96):.3f}；"
      f"Δ̂ 的标准误 {se.mean():.4f}；μ̂_A 偏差 {pa.mean() - mu2[0]:+.5f}")
# (b) Thompson
cr, N = run("ts", mu2, T, R, rng)
print(f"    Thompson：遗憾 {cr[-1]:.1f}；分给较差版本的流量 {N[:, 0].mean():.0f}（占 {N[:, 0].mean() / T:.3f}）；"
      f"最终多数流量在较好版本的比例 {np.mean(N[:, 1] > N[:, 0]):.3f}")
# 自适应采样下样本均值的偏差：重新跑一次记录成功次数
def ts_bias(mu, T, R, rng):
    K = len(mu); N = np.zeros((R, K)); S = np.zeros((R, K)); rows = np.arange(R)
    for t in range(T):
        a = np.argmax(rng.beta(S + 1, N - S + 1), axis=1)
        r = rng.random(R) < mu[a]; N[rows, a] += 1; S[rows, a] += r
    return S / N, N
est, N = ts_bias(mu2, 2000, 4000, rng)
print(f"    自适应采样的偏差（T = 2000，4000 次）：μ̂_A 平均 {est[:, 0].mean():.4f}（真值 0.10，偏差 {est[:, 0].mean() - 0.10:+.4f}），"
      f"μ̂_B 平均 {est[:, 1].mean():.4f}（偏差 {est[:, 1].mean() - 0.12:+.4f}）")
nAB = int(np.ceil((1.96 + 0.8416) ** 2 * (0.1 * 0.9 + 0.12 * 0.88) / 0.02 ** 2))
print(f"    参照：80% 功效所需的每组样本量（C03 公式）≈ {nAB}")
