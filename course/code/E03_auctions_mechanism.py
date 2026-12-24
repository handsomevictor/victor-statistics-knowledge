"""E03 拍卖与机制设计：二价拍卖的占优策略、一价拍卖的对称均衡（次序统计量公式）、收益等价（包络定理）、
风险厌恶如何打破收益等价、Myerson 最优拍卖（虚拟价值、保留价、非对称竞拍人）、多单位 VCG、
共同价值与赢家诅咒、荷兰式清算拍卖、从一价拍卖出价数据估计估值分布（Guerre–Perrigne–Vuong 两步法）。

只用 numpy / scipy / scikit-learn。所有数据都是模拟的；价值单位是「归一化价值」（例如以某 NFT 地板价、
某批抵押品的市价为 1）。
"""
import numpy as np
from scipy import stats, integrate, optimize
from sklearn.neighbors import KernelDensity

rng = np.random.default_rng(3)
np.set_printoptions(precision=4, suppress=True)


def bid_fpa(v, F, n, grid=4001):
    """一价拍卖对称均衡：β(v) = v − ∫_0^v F(y)^{n−1} dy / F(v)^{n−1}（数值积分，F 为 [0,1] 上的分布函数）。"""
    y = np.linspace(0, 1, grid)
    G = F(y) ** (n - 1)
    cumG = np.concatenate([[0], np.cumsum((G[1:] + G[:-1]) / 2 * np.diff(y))])
    Gv = np.interp(v, y, G); cv = np.interp(v, y, cumG)
    return np.where(Gv > 0, v - cv / np.maximum(Gv, 1e-300), 0.0)


# ---------------------------------------------------------------
print("[1] 二价拍卖：如实出价是占优策略；一价拍卖：最优出价依赖对手策略")
n, v = 4, 0.7
b = np.linspace(0, 1.5, 150001)
for k, a in [(1.0, 0.0), (0.75, 0.0), (0.75, 0.2), (0.5, 0.3)]:   # 对手出价 b_j = a + k·v_j，v_j ~ U[0,1]
    c = np.clip((b - a) / k, 0, 1)                                       # P(对手最高出价 < b) = c^{n−1}
    # 二价：U(b) = E[(v − Z) 1{Z < b}]，Z = a + k·Y₁
    U2 = (v - a) * c ** (n - 1) - k * (n - 1) / n * c ** n
    U1 = (v - b) * c ** (n - 1)                                          # 一价：(v − b)·P(赢)
    iv = np.argmin(np.abs(b - v))
    print(f"    对手 b_j = {a:.2f} + {k:.2f}·v_j：二价 max U − U(v) = {U2.max() - U2[iv]:.1e}（如实出价总是最优），"
          f"一价最优出价 {b[np.argmax(U1)]:.4f}")
print(f"    公式：对手 b_j = a + k·v_j 时一价最优反应 = a + (n−1)/n·(v − a)（不超过 a+k）；a=0.2 时 = {0.2 + 0.75 * 0.5:.4f}")

# ---------------------------------------------------------------
print("\n[2] 一价拍卖对称均衡出价 β(v) = E[Y₁ | Y₁ < v]，Y₁ 为其余 n−1 人价值的最大值")
print(f"    均匀分布 n=4，v=0.8：闭式 (n−1)/n·v = {3 / 4 * 0.8:.4f}；数值积分 {bid_fpa(0.8, lambda x: x, 4):.4f}")
Fp = lambda x: x ** 2                                                     # 幂分布 F(v)=v²
print(f"    幂分布 F=v²，n=3，v=0.9：闭式 a(n−1)/(a(n−1)+1)·v = 4/5·0.9 = {0.8 * 0.9:.4f}；数值积分 {bid_fpa(0.9, Fp, 3):.4f}")
# 用蒙特卡洛直接算条件期望 E[Y₁ | Y₁ < v]
Y1 = np.sqrt(rng.random((400000, 2))).max(axis=1)                         # F=v² 的逆变换：V = √U
print(f"    蒙特卡洛 E[Y₁ | Y₁ < 0.9]（F=v²，n−1=2 个对手）= {Y1[Y1 < 0.9].mean():.4f}")
# 最优反应检验：对手都按 β 出价时，价值 v 的最优出价是否就是 β(v)
vv = 0.9; bb = np.linspace(0.3, 0.9, 60001)
p_win = np.clip(bb / 0.8, 0, 1) ** (2 * 2)                                # P(两个对手出价都 < b) = F(b/0.8)^2
print(f"    网格搜索最优反应：argmax_b (v−b)·P(赢) = {bb[np.argmax((vv - bb) * p_win)]:.4f}")
Fb = lambda x: stats.beta.cdf(x, 2, 3)
print(f"    Beta(2,3) 价值、n=4：β(0.3), β(0.5), β(0.8) = {bid_fpa(np.array([0.3, 0.5, 0.8]), Fb, 4)}")

# ---------------------------------------------------------------
print("\n[3] 收益等价：均匀价值，n=3，模拟 200 000 场拍卖")
n, L = 3, 200000
V = rng.random((L, n)); Vs = np.sort(V, axis=1)
rev = {
    "一价（出价 (n−1)/n·v）": (n - 1) / n * Vs[:, -1],
    "二价（如实出价）": Vs[:, -2],
    "全支付（出价 (n−1)/n·vⁿ）": ((n - 1) / n * V ** n).sum(axis=1),
    "英式（时钟每步 0.01）": np.ceil(Vs[:, -2] / 0.01) * 0.01,          # 第二高的人退出时价格停在格点上
}
for k_, r in rev.items():
    print(f"    {k_:<24s} 平均收益 {r.mean():.4f} ± {1.96 * r.std() / np.sqrt(L):.4f}，方差 {r.var():.5f}")
print(f"    理论：E[收益] = (n−1)/(n+1) = {(n - 1) / (n + 1):.4f}；Var 二价 = 2(n−1)/((n+1)²(n+2)) = {2 * (n - 1) / ((n + 1) ** 2 * (n + 2)):.5f}；"
      f"Var 一价 = (n−1)²/(n(n+1)²(n+2)) = {(n - 1) ** 2 / (n * (n + 1) ** 2 * (n + 2)):.5f}")
rho = 0.5                                                                 # 风险厌恶：u(x) = x^ρ
r_ra = (n - 1) / (n - 1 + rho) * Vs[:, -1]
print(f"    风险厌恶 ρ={rho}：一价出价 (n−1)/(n−1+ρ)·v，平均收益 {r_ra.mean():.4f}（理论 {(n - 1) / (n - 1 + rho) * n / (n + 1):.4f}），二价不变 {rev['二价（如实出价）'].mean():.4f}")

# ---------------------------------------------------------------
print("\n[4] 包络定理：m(v) = q(v)·v − ∫₀ᵛ q(y) dy（U(0)=0）对任意格式成立")
n = 3
q = lambda x: x ** (n - 1)
for vv in [0.5, 0.9]:
    m_env = q(vv) * vv - integrate.quad(q, 0, vv)[0]
    m_fpa = q(vv) * (n - 1) / n * vv                                      # 一价：赢的概率 × 出价
    m_spa = integrate.quad(lambda y: y * (n - 1) * y ** (n - 2), 0, vv)[0]  # 二价：E[Y₁ 1{Y₁<v}]
    m_ap = (n - 1) / n * vv ** n                                           # 全支付：总是付出价
    print(f"    v={vv}：包络公式 {m_env:.5f}；一价 {m_fpa:.5f}；二价 {m_spa:.5f}；全支付 {m_ap:.5f}")

# ---------------------------------------------------------------
print("\n[5] Myerson：虚拟价值 φ(v) = v − (1−F)/f，最优保留价 r* = φ⁻¹(0)")


def rev_reserve(r, F, f, n, vmax):
    """二价 + 保留价 r 的期望收益 = n ∫_r φ(v) F^{n−1} f dv"""
    phi = lambda v: v - (1 - F(v)) / f(v)
    return n * integrate.quad(lambda v: phi(v) * F(v) ** (n - 1) * f(v), r, vmax, limit=200)[0]


Fu, fu = (lambda v: v), (lambda v: 1.0)
for nn in [2, 5]:
    res = optimize.minimize_scalar(lambda r: -rev_reserve(r, Fu, fu, nn, 1), bounds=(0, 1), method="bounded")
    print(f"    均匀 n={nn}：R(0) = {rev_reserve(0, Fu, fu, nn, 1):.4f}，数值最优 r* = {res.x:.4f}，R(r*) = {-res.fun:.4f}")
print(f"    手算 n=2：R(r) = 1/3 + r² − 4r³/3，R(1/2) = 5/12 = {5 / 12:.4f}；Bulow–Klemperer：n=3 无保留价 R = 1/2 = {rev_reserve(0, Fu, fu, 3, 1):.4f}")
# 蒙特卡洛验证 n=2、r=0.5
V = rng.random((400000, 2)); hi = V.max(1); lo = V.min(1)
pay = np.where(hi < 0.5, 0, np.maximum(lo, 0.5))
print(f"    蒙特卡洛 n=2、r=0.5：{pay.mean():.4f}")
Fe, fe = (lambda v: 1 - np.exp(-v)), (lambda v: np.exp(-v))
print(f"    指数(均值 1)：φ(v) = v − 1，r* = 1；n=2 时 R(0) = {rev_reserve(0, Fe, fe, 2, 40):.4f}，R(1) = {rev_reserve(1, Fe, fe, 2, 40):.4f}")
rb = optimize.brentq(lambda v: v - (1 - stats.beta.cdf(v, 2, 3)) / stats.beta.pdf(v, 2, 3), 0.05, 0.95)
print(f"    Beta(2,3)：r* = {rb:.4f}")
# 非对称：竞拍人 1 ~ U[0,1]，竞拍人 2 ~ U[0,s]
s = 2.0; L = 400000
v1 = rng.random(L); v2 = s * rng.random(L)
p1, p2 = 2 * v1 - 1, 2 * v2 - s                                         # 虚拟价值
w1 = (p1 >= p2) & (p1 >= 0); w2 = (p2 > p1) & (p2 >= 0)
# 门槛支付：赢家付「仍能赢的最低价值」
t1 = np.maximum(0.5, (p2 + 1) / 2); t2 = np.maximum(s / 2, (p1 + s) / 2)
rev_my = np.where(w1, t1, 0) + np.where(w2, t2, 0)
virt = np.maximum(np.maximum(p1, p2), 0)
rev_spa = np.minimum(v1, v2)
eff_my = np.mean(np.where(w1, v1, 0) + np.where(w2, v2, 0)); eff_best = np.maximum(v1, v2).mean()
print(f"    非对称 s={s}：Myerson 收益（门槛支付）{rev_my.mean():.4f}，E[max(φ₁,φ₂,0)] = {virt.mean():.4f}；"
      f"二价无保留价 {rev_spa.mean():.4f}；Myerson 分配的总福利 {eff_my:.4f} vs 有效分配 {eff_best:.4f}")
print(f"    精确值：Myerson 收益 31/48 = {31 / 48:.4f}，Myerson 福利 11/12 = {11 / 12:.4f}，有效福利 13/12 = {13 / 12:.4f}，二价无保留价 5/12 = {5 / 12:.4f}")

# ---------------------------------------------------------------
print("\n[6] VCG（k 个相同单位、每人最多要 1 个）：按「外部性」收费 = 第 k+1 高的出价")


def welfare(vals, k):
    return np.sort(vals)[::-1][:k].sum()


ex = np.array([0.9, 0.7, 0.5, 0.4, 0.2])                                  # 手算算例：k = 2
for i in [0, 1]:
    print(f"    算例 k=2：价值 {ex[i]}，没有它时他人最大福利 {welfare(np.delete(ex, i), 2):.1f}，"
          f"有它时他人得到 {welfare(ex, 2) - ex[i]:.1f}，VCG 支付 {welfare(np.delete(ex, i), 2) - (welfare(ex, 2) - ex[i]):.1f}")
vals = np.round(rng.random(8), 3); k = 3
order = np.argsort(-vals); winners = order[:k]
for i in winners:
    others = np.delete(vals, i)
    ext = welfare(others, k) - (welfare(vals, k) - vals[i])                # 没有 i 时他人的福利 − 有 i 时他人的福利
    print(f"    竞拍人 {i}：价值 {vals[i]:.3f}，VCG 支付（外部性）{ext:.3f}")
print(f"    第 k+1 高的价值 = {np.sort(vals)[::-1][k]:.3f}：所有赢家支付相同（统一价格）")

# ---------------------------------------------------------------
print("\n[7] 共同价值与赢家诅咒：X_i = V + σZ_i，扁平先验")
sigma = 1.0


def e_max(n):
    return integrate.quad(lambda z: z * n * stats.norm.pdf(z) * stats.norm.cdf(z) ** (n - 1), -10, 10)[0]


def e_second(n):  # 第二大的期望
    return integrate.quad(lambda z: z * n * (n - 1) * stats.norm.pdf(z) * stats.norm.cdf(z) ** (n - 2) * stats.norm.sf(z), -10, 10)[0]


def c_eq(n):     # E[w]，w 的密度 ∝ φ(w)² Φ(w)^{n−2}
    num = integrate.quad(lambda w: w * stats.norm.pdf(w) ** 2 * stats.norm.cdf(w) ** (n - 2), -10, 10)[0]
    den = integrate.quad(lambda w: stats.norm.pdf(w) ** 2 * stats.norm.cdf(w) ** (n - 2), -10, 10)[0]
    return num / den


print(f"    e₂ = 1/√π = {1 / np.sqrt(np.pi):.4f}（数值 {e_max(2):.4f}）；e₃ = 3/(2√π) = {3 / (2 * np.sqrt(np.pi)):.4f}（数值 {e_max(3):.4f}）")
for n in [2, 5, 10, 20]:
    Zs = rng.standard_normal((100000, n)); Zs.sort(axis=1)
    naive = -(sigma * Zs[:, -2])                                           # 二价拍卖如实报告估计值：利润 = V − X_(2)
    eq = naive + sigma * c_eq(n)
    print(f"    n={n:2d}：赢家估计偏差 σe_n = {sigma * e_max(n):.4f}（模拟 {Zs[:, -1].mean():.4f}）；"
          f"天真出价的赢家利润 {-sigma * e_second(n):+.4f}（模拟 {naive.mean():+.4f}）；均衡出价 x−σc_n（c_n={c_eq(n):.4f}）的利润 {eq.mean():+.4f}")

# ---------------------------------------------------------------
print("\n[8] 荷兰式清算拍卖：市价 m=100，清算人成本 c ~ U[0, d]，价值 v = m − c")
m, d = 100.0, 5.0
for n in [2, 4, 10]:
    c = rng.uniform(0, d, (200000, n)); vv = m - c
    clear = (m - d) + (n - 1) / n * (vv.max(1) - (m - d))                 # 平移的均匀分布：β(v) = (m−d) + (n−1)/n·(v − (m−d))
    print(f"    n={n:2d}：平均成交折价 {np.mean(m - clear):.4f}（理论 2d/(n+1) = {2 * d / (n + 1):.4f}）")

# ---------------------------------------------------------------
print("\n[9] GPV：从一价拍卖的出价反推估值分布（真值 Beta(2,3)，n=4，L=500 场）")
n, L = 4, 500
Vg = rng.beta(2, 3, (L, n))
B = bid_fpa(Vg.ravel(), Fb, n)                                            # 均衡出价
N = B.size
h = 1.06 * B.std(ddof=1) * N ** (-0.2)                                    # Silverman 带宽
G_hat = lambda x: np.mean(B[None, :] <= np.atleast_1d(x)[:, None], axis=1)  # 经验分布函数
g_hat = lambda x: stats.norm.pdf((np.atleast_1d(x)[:, None] - B[None, :]) / h).mean(1) / h
pseudo = B + G_hat(B) / ((n - 1) * g_hat(B))
keep = (B > B.min() + h) & (B < B.max() - h)                              # 边界修剪
print(f"    N = {N} 个出价，带宽 h = {h:.4f}，修剪后保留 {keep.sum()}")
print(f"    全样本：出价均值 {B.mean():.4f}，真实价值均值 {Vg.mean():.4f}")
print(f"    修剪样本：出价均值 {B[keep].mean():.4f}（会低估价值）；伪价值均值 {pseudo[keep].mean():.4f}；真实价值均值 {Vg.ravel()[keep].mean():.4f}（同一修剪样本）")
print(f"    伪价值 − 真实价值：中位绝对误差 {np.median(np.abs(pseudo[keep] - Vg.ravel()[keep])):.4f}")
# 第二步：伪价值的核密度，与真密度比较；与 scipy / sklearn 对照
xs = np.linspace(0.02, 0.98, 97)
h2 = 1.06 * pseudo[keep].std(ddof=1) * keep.sum() ** (-0.2)
f_gpv = stats.norm.pdf((xs[:, None] - pseudo[keep][None, :]) / h2).mean(1) / h2
f_kde = stats.gaussian_kde(pseudo[keep], bw_method=h2 / pseudo[keep].std(ddof=1))(xs)
f_skl = np.exp(KernelDensity(bandwidth=h2).fit(pseudo[keep][:, None]).score_samples(xs[:, None]))
f_bid = stats.gaussian_kde(B)(xs)
f_true = stats.beta.pdf(xs, 2, 3)
ise = lambda fh: np.sum((fh - f_true) ** 2) * (xs[1] - xs[0])
print(f"    手写 KDE vs scipy gaussian_kde 最大差 {np.abs(f_gpv - f_kde).max():.2e}；vs sklearn KernelDensity {np.abs(f_gpv - f_skl).max():.2e}")
print(f"    积分平方误差 ISE：把出价当价值 {ise(f_bid):.4f}；GPV 伪价值 {ise(f_gpv):.4f}")
ks_bid = stats.kstest(B, lambda x: stats.beta.cdf(x, 2, 3)).statistic
ks_gpv = stats.kstest(pseudo[keep], lambda x: stats.beta.cdf(x, 2, 3)).statistic
print(f"    与真实 F 的 KS 距离：出价 {ks_bid:.4f}，伪价值 {ks_gpv:.4f}")
# 反事实：用估计出的价值分布算最优保留价
ps = np.sort(pseudo[keep])
Fh = lambda r: np.searchsorted(ps, r) / ps.size
fh = lambda r: stats.norm.pdf((r - ps) / h2).mean() / h2
r_hat = optimize.brentq(lambda r: r - (1 - Fh(r)) / fh(r), 0.1, 0.8)
print(f"    由伪价值估计的最优保留价 r̂* = {r_hat:.4f}（真值 {rb:.4f}）")
# 手算算例：均匀 n=3，b=0.4
print(f"    算例：均匀 n=3，出价 ~ U[0, 2/3]，G(b)=1.5b，g=1.5，b=0.4 ⇒ v = b + G/(2g) = {0.4 + 1.5 * 0.4 / (2 * 1.5):.4f}")
