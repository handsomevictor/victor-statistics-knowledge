"""D05 投资组合构建与协方差估计：均值–方差与有效前沿、估计误差（误差最大化）、Wishart 逆的偏差、
Marchenko–Pastur 与特征值裁剪、Ledoit–Wolf 收缩（手写 vs sklearn）、因子模型协方差、风险平价（牛顿法）、
Black–Litterman、滚动窗口回测（换手与交易成本、相关性体制）。

只用 numpy / scipy / scikit-learn。所有数据都是模拟的，参数只是量级假设：
加密资产年化波动约 50%–130%，彼此相关系数约 0.3–0.8；一年按 365 个交易日（加密市场全年交易）。
"""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.covariance import LedoitWolf, OAS, ledoit_wolf_shrinkage

rng = np.random.default_rng(5)
np.set_printoptions(precision=4, suppress=True)
DAYS = 365


def gmv(S):
    """全局最小方差组合 w = Σ⁻¹1 / 1'Σ⁻¹1。"""
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()


def frontier_abcd(mu, S):
    """有效前沿的四个常数 A = 1'Σ⁻¹1，B = 1'Σ⁻¹μ，C = μ'Σ⁻¹μ，D = AC − B²。"""
    i1 = np.linalg.solve(S, np.ones(len(S))); im = np.linalg.solve(S, mu)
    A, B, C = i1.sum(), im.sum(), mu @ im
    return A, B, C, A * C - B * B


def lw_identity(X):
    """Ledoit–Wolf (2004) 向 m·I 收缩，手写。X: T×N，先去均值，S 用分母 T。返回 (Σ̂, δ*)。"""
    T, N = X.shape
    Y = X - X.mean(0)
    S = Y.T @ Y / T
    m = np.trace(S) / N
    d2 = np.sum((S - m * np.eye(N)) ** 2) / N                         # ‖S − mI‖²，范数为 tr(AA')/N
    b2bar = sum(np.sum((np.outer(y, y) - S) ** 2) / N for y in Y) / T ** 2
    b2 = min(b2bar, d2)
    delta = b2 / d2
    return delta * m * np.eye(N) + (1 - delta) * S, delta


def lw_constcorr(X):
    """Ledoit–Wolf (2004, "Honey, I shrunk...") 向常数相关矩阵收缩。返回 (Σ̂, δ*)。"""
    T, N = X.shape
    Y = X - X.mean(0)
    S = Y.T @ Y / T
    s = np.sqrt(np.diag(S))
    R = S / np.outer(s, s)
    rbar = (R.sum() - N) / (N * (N - 1))
    F = rbar * np.outer(s, s); np.fill_diagonal(F, np.diag(S))
    Y2 = Y ** 2
    pi_mat = (Y2.T @ Y2) / T - S ** 2
    pi_hat = pi_mat.sum()
    theta_ii = (Y ** 3).T @ Y / T - np.diag(S)[:, None] * S        # θ_{ii,ij}
    rho_off = rbar * (np.outer(1 / s, s) * theta_ii)                # √(s_jj/s_ii)·θ_{ii,ij}
    np.fill_diagonal(rho_off, 0)
    rho_hat = np.trace(pi_mat) + rho_off.sum()
    gamma_hat = np.sum((F - S) ** 2)
    kappa = (pi_hat - rho_hat) / gamma_hat
    delta = max(0.0, min(1.0, kappa / T))
    return delta * F + (1 - delta) * S, delta


def mp_clip(X):
    """Marchenko–Pastur 特征值裁剪：相关矩阵中低于 λ+ 的特征值换成它们的平均值，再还原成协方差。"""
    T, N = X.shape
    S = np.cov(X, rowvar=False)
    s = np.sqrt(np.diag(S)); R = S / np.outer(s, s)
    lam, V = np.linalg.eigh(R)
    q = N / T
    lp = (1 + np.sqrt(q)) ** 2
    noise = lam < lp
    lam2 = lam.copy()
    if noise.any():
        lam2[noise] = lam[noise].mean()                              # 保持迹不变
    R2 = V @ np.diag(lam2) @ V.T
    d = np.sqrt(np.diag(R2)); R2 = R2 / np.outer(d, d)
    return R2 * np.outer(s, s), int((~noise).sum())


def pca_factor(X, K):
    """统计因子模型：Σ̂ = B̂Σ̂_fB̂' + D̂，B̂ 与因子来自样本协方差的前 K 个主成分。"""
    S = np.cov(X, rowvar=False)
    lam, V = np.linalg.eigh(S)
    idx = np.argsort(lam)[::-1][:K]
    L = V[:, idx] * np.sqrt(lam[idx])                                 # B̂Σ̂_f^{1/2}
    common = L @ L.T
    D = np.diag(np.maximum(np.diag(S) - np.diag(common), 1e-8))
    return common + D


def erc_newton(S, b=None, tol=1e-12, it=50):
    """等风险贡献（风险平价）：牛顿法解 Σy = b/y（Spinu 2013 的凸表述），再归一化 w = y/Σy。"""
    N = len(S); b = np.full(N, 1 / N) if b is None else b
    y = 1 / np.sqrt(np.diag(S)); y = y / np.sqrt(y @ S @ y)          # 从反波动率出发
    for k in range(it):
        g = S @ y - b / y
        H = S + np.diag(b / y ** 2)
        step = np.linalg.solve(H, g)
        t = 1.0
        while np.any(y - t * step <= 0): t /= 2                       # 保持 y > 0
        y = y - t * step
        if np.max(np.abs(step)) < tol: break
    return y / y.sum(), k + 1


def rc(w, S):
    """风险贡献：RC_i = w_i (Σw)_i（方差贡献），占比 RC_i / w'Σw。"""
    v = w * (S @ w)
    return v, v / v.sum()


# =====================================================================
print("[1] 两资产最小方差组合（算例 1）：BTC σ₁=60%，ETH σ₂=80%，ρ=0.8（年化）")
s1, s2, r12 = 0.6, 0.8, 0.8
num = s2 ** 2 - r12 * s1 * s2; den = s1 ** 2 + s2 ** 2 - 2 * r12 * s1 * s2
w1 = num / den
var_min = s1 ** 2 * s2 ** 2 * (1 - r12 ** 2) / den
print(f"    w₁* = (σ₂² − ρσ₁σ₂)/(σ₁² + σ₂² − 2ρσ₁σ₂) = {num:.4f}/{den:.4f} = {w1:.4f}，w₂* = {1 - w1:.4f}")
print(f"    最小方差 = σ₁²σ₂²(1−ρ²)/(σ₁²+σ₂²−2ρσ₁σ₂) = {var_min:.5f}，σ_min = {np.sqrt(var_min):.4f}")
S2 = np.array([[s1 ** 2, r12 * s1 * s2], [r12 * s1 * s2, s2 ** 2]])
o = minimize_scalar(lambda a: np.array([a, 1 - a]) @ S2 @ np.array([a, 1 - a]), bounds=(-3, 3), method="bounded")
print(f"    矩阵公式 Σ⁻¹1/1'Σ⁻¹1 = {gmv(S2)}；scipy 数值最小化 w₁ = {o.x:.4f}")
for rr in [0.3, 0.5, 0.75, 0.8, 0.95]:
    d_ = s1 ** 2 + s2 ** 2 - 2 * rr * s1 * s2
    print(f"    ρ = {rr:<4}: w₁* = {(s2 ** 2 - rr * s1 * s2) / d_:.4f}，σ_min = {np.sqrt(s1 ** 2 * s2 ** 2 * (1 - rr ** 2) / d_):.4f}")
print("    ρ > σ₁/σ₂ = 0.75 时 w₂* < 0：最小方差组合会做空波动更大的那个资产")

# =====================================================================
print("\n[2] N 资产有效前沿：8 个模拟加密资产（单因子相关结构，年化）")
names = ["BTC", "ETH", "币3", "币4", "币5", "币6", "币7", "币8"]
sig = np.array([0.55, 0.70, 0.90, 0.75, 0.95, 1.00, 1.20, 1.30])
load = np.array([0.85, 0.85, 0.75, 0.70, 0.70, 0.65, 0.55, 0.50])
Rtrue = np.outer(load, load); np.fill_diagonal(Rtrue, 1)
Sig = Rtrue * np.outer(sig, sig)
SR = np.array([0.50, 0.45, 0.40, 0.35, 0.30, 0.30, 0.25, 0.25])
mu = SR * sig
print(f"    μ（年化超额）= {mu}")
A, B, C, D = frontier_abcd(mu, Sig)
print(f"    A = {A:.4f}, B = {B:.4f}, C = {C:.4f}, D = AC − B² = {D:.4f}")
wg = gmv(Sig)
print(f"    GMV 权重 = {wg}；均值 B/A = {B / A:.4f}，σ = 1/√A = {1 / np.sqrt(A):.4f}")
wt = np.linalg.solve(Sig, mu); wt = wt / wt.sum()
print(f"    切点组合（r=0）权重 = {wt}；Sharpe = √C = {np.sqrt(C):.4f}（数值 {wt @ mu / np.sqrt(wt @ Sig @ wt):.4f}）")
m0 = 0.35
w_m = np.linalg.solve(Sig, (C - B * m0) / D * np.ones(8) + (A * m0 - B) / D * mu)
print(f"    前沿公式：目标均值 {m0} 时 σ² = (A m² − 2B m + C)/D = {(A * m0 ** 2 - 2 * B * m0 + C) / D:.5f}，拉格朗日解 w'Σw = {w_m @ Sig @ w_m:.5f}，w'1 = {w_m.sum():.4f}，w'μ = {w_m @ mu:.4f}")
print(f"    单个资产最高 Sharpe {SR.max():.2f}；1/N 组合 Sharpe {np.ones(8) @ mu / np.sqrt(np.ones(8) @ Sig @ np.ones(8)):.4f}；最优组合 Sharpe {np.sqrt(C):.4f}")

# =====================================================================
print("\n[3] 分散化：等权组合方差 = (1/N)·平均方差 + (1 − 1/N)·平均协方差")
for N_ in [2, 8]:
    S_ = Sig[:N_, :N_]
    vbar = np.mean(np.diag(S_)); cbar = (S_.sum() - np.trace(S_)) / (N_ * (N_ - 1))
    w_ = np.ones(N_) / N_
    print(f"    N={N_}: w'Σw = {w_ @ S_ @ w_:.5f}；公式 {vbar / N_ + (1 - 1 / N_) * cbar:.5f}；平均协方差（N→∞ 的极限）{cbar:.5f}")

# =====================================================================
print("\n[4] 估计误差：μ 比 Σ 难估计得多（T 天日数据，年化）")
for T in [365, 1095]:
    se_mu = sig[0] / np.sqrt(T / DAYS)
    se_sig = sig[0] / np.sqrt(2 * T)                                   # 正态下 σ̂ 的标准误 ≈ σ/√(2T)
    print(f"    T={T} 天：BTC μ̂ 的标准误 = σ/√(年数) = {se_mu:.3f}（μ 本身 {mu[0]:.3f}）；σ̂ 的标准误 ≈ σ/√(2T) = {se_sig:.4f}")
reps, T = 300, 730
ins, act, true_s, ew, util_gap, cerr = [], [], np.sqrt(C), [], [], []
Lsig = np.linalg.cholesky(Sig / DAYS)
for r in range(reps):
    X = mu / DAYS + rng.standard_normal((T, 8)) @ Lsig.T
    mh, Sh = X.mean(0) * DAYS, np.cov(X, rowvar=False) * DAYS
    Ah, Bh, Ch, Dh = frontier_abcd(mh, Sh)
    w = np.linalg.solve(Sh, mh)                                        # 切点方向（r=0），Sharpe 与缩放无关
    ins.append(np.sqrt(Ch)); act.append(w @ mu / np.sqrt(w @ Sig @ w))
    wmv = np.linalg.solve(Sh, mh) / 2.0                                # γ = 2 的均值–方差权重（剩余放稳定币）
    util_gap.append((wmv @ mh) - (wmv @ mu))
    cerr.append(np.corrcoef(mh - mu, wmv)[0, 1])
print(f"    T = {T} 天、{reps} 次模拟：样本内最大 Sharpe 平均 {np.mean(ins):.3f}；真实最优 {true_s:.3f}；样本切点组合的真实 Sharpe 平均 {np.mean(act):.3f}（中位数 {np.median(act):.3f}）")
print(f"    1/N 的真实 Sharpe = {np.ones(8) @ mu / np.sqrt(np.ones(8) @ Sig @ np.ones(8)):.3f}；样本切点组合真实 Sharpe 低于 1/N 的比例 {np.mean(np.array(act) < np.ones(8) @ mu / np.sqrt(np.ones(8) @ Sig @ np.ones(8))):.2f}")
print(f"    误差最大化：γ=2 的均值–方差组合，「估计的期望收益 − 真实期望收益」平均 {np.mean(util_gap):.3f}（年化），始终为正的比例 {np.mean(np.array(util_gap) > 0):.2f}")
print(f"    每次模拟中 corr(μ̂_i − μ_i, w_i) 的平均 = {np.mean(cerr):.3f}：权重最大的恰是被高估最多的资产")
Ty = T / DAYS
print(f"    解析（Σ 已知）：E[μ̂'Σ⁻¹μ̂] = C + N/T_年 = {C:.3f} + {8 / Ty:.3f} → 样本内 Sharpe ≈ √{C + 8 / Ty:.3f} = {np.sqrt(C + 8 / Ty):.3f}；"
      f"γ=2 时乐观偏差 N/(γT_年) = {8 / (2 * Ty):.3f}")
# Michaud 重抽样（没有不卖空约束，权重和为 1）：从 N(μ̂, Σ̂) 重抽 B 组样本，按同一风险厌恶 γ 平均权重
sh = {(k, g): [] for k in ["普通", "重抽样"] for g in [2, 10]}
for r in range(100):
    X = mu / DAYS + rng.standard_normal((T, 8)) @ Lsig.T
    mh, Sh = X.mean(0) * DAYS, np.cov(X, rowvar=False) * DAYS
    def fw(m_, S_):
        i1 = np.linalg.solve(S_, np.ones(8)); im = np.linalg.solve(S_, m_)
        return i1 / i1.sum(), im - im.sum() * i1 / i1.sum()          # w(γ) = w_gmv + (1/γ)·z，1'w = 1
    g0, z0 = fw(mh, Sh)
    Lh = np.linalg.cholesky(Sh / DAYS); gb, zb = np.zeros(8), np.zeros(8)
    for b in range(50):
        Xb = mh / DAYS + rng.standard_normal((T, 8)) @ Lh.T
        g_, z_ = fw(Xb.mean(0) * DAYS, np.cov(Xb, rowvar=False) * DAYS); gb += g_ / 50; zb += z_ / 50
    shp = lambda w: w @ mu / np.sqrt(w @ Sig @ w)
    for g in [2, 10]:
        sh[("普通", g)].append(shp(g0 + z0 / g)); sh[("重抽样", g)].append(shp(gb + zb / g))
print("    Michaud（没有不卖空约束、每次 50 组重抽样、100 次模拟）的真实 Sharpe 平均："
      + "；".join(f"γ={g}：普通 {np.mean(sh[('普通', g)]):.3f}，重抽样 {np.mean(sh[('重抽样', g)]):.3f}" for g in [2, 10]))

# =====================================================================
print("\n[5] Wishart 逆的偏差：E[Σ̂⁻¹] = T/(T−N−2)·Σ⁻¹（Σ̂ 去均值、分母 T）")
for N_, T_ in [(10, 60), (30, 60), (50, 120)]:
    Sg = np.diag(np.linspace(0.5, 2, N_))
    L_ = np.linalg.cholesky(Sg)
    acc, ins_v, oos_v = np.zeros((N_, N_)), [], []
    sg_gmv = 1 / np.sum(np.linalg.inv(Sg))
    for r in range(2000):
        X = rng.standard_normal((T_, N_)) @ L_.T
        Sh = np.cov(X, rowvar=False, bias=True)
        Si = np.linalg.inv(Sh); acc += Si
        w = Si.sum(1) / Si.sum()
        ins_v.append(1 / Si.sum()); oos_v.append(w @ Sg @ w)
    ratio = np.mean(np.diag(acc / 2000) * np.diag(Sg))
    print(f"    N={N_:<3} T={T_:<4}: 模拟 E[(Σ̂⁻¹)_ii]/(Σ⁻¹)_ii = {ratio:.4f}，公式 T/(T−N−2) = {T_ / (T_ - N_ - 2):.4f}")
    print(f"              样本内 GMV 方差 / 真值 = {np.mean(ins_v) / sg_gmv:.4f}（公式 (T−N)/T = {(T_ - N_) / T_:.4f}）；"
          f"样本外 / 真值 = {np.mean(oos_v) / sg_gmv:.4f}（公式 (T−2)/(T−N−1) = {(T_ - 2) / (T_ - N_ - 1):.4f}）")

# =====================================================================
print("\n[6] 特征值被拉开与 Marchenko–Pastur：纯噪声（真实相关矩阵 = I）")
N_ = 200
for T_ in [400, 800, 4000]:
    q = N_ / T_
    X = rng.standard_normal((T_, N_))
    lam = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))
    lo, hi = (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2
    print(f"    N={N_}, T={T_}, q={q:.3f}: MP 支撑 [{lo:.3f}, {hi:.3f}]；样本特征值 [{lam.min():.3f}, {lam.max():.3f}]；真值全是 1；落在支撑内的比例 {np.mean((lam > lo - 0.02) & (lam < hi + 0.02)):.3f}")
q = 0.25; lo, hi = (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2
mp_pdf = lambda x: np.sqrt(np.maximum((hi - x) * (x - lo), 0)) / (2 * np.pi * q * x)
print(f"    MP 密度积分（q=0.25）= {np.trapezoid(mp_pdf(np.linspace(lo, hi, 20001)), np.linspace(lo, hi, 20001)):.4f}；均值 = {np.trapezoid(np.linspace(lo, hi, 20001) * mp_pdf(np.linspace(lo, hi, 20001)), np.linspace(lo, hi, 20001)):.4f}（理论 1）")
print("    加入一个「市场因子」（所有资产载荷 0.7：全市场共同涨跌的方向）：")
T_ = 800; f = rng.standard_normal(T_); X = 0.7 * f[:, None] + np.sqrt(1 - 0.49) * rng.standard_normal((T_, N_))
lam = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
print(f"    最大特征值 {lam[0]:.2f}（理论 ≈ 1 + 0.49(N−1) = {1 + 0.49 * (N_ - 1):.2f}），第二大 {lam[1]:.3f}；超过 λ+ = {(1 + np.sqrt(N_ / T_)) ** 2:.3f} 的个数 {np.sum(lam > (1 + np.sqrt(N_ / T_)) ** 2)}")
print(f"    噪声特征值应按 σ² = 1 − λ₁/N = {1 - lam[0] / N_:.3f} 重新缩放 MP：上界 {(1 - lam[0] / N_) * (1 + np.sqrt(N_ / T_)) ** 2:.3f}")
def sect_corr(sizes, N=120, a=0.6, b=0.5):                             # 市场载荷 a、板块载荷 b，其余为特质（单位方差）
    k = np.concatenate([np.repeat(np.arange(len(sizes)), sizes), -np.ones(N - sum(sizes), int)])
    B = np.zeros((N, 1 + len(sizes))); B[:, 0] = a; B[k >= 0, 1 + k[k >= 0]] = b
    C = B @ B.T; np.fill_diagonal(C, 1); return np.sort(np.linalg.eigvalsh(C))[::-1]
print("    「市场 + 3 板块」的真实特征值（N=120，市场载荷 0.6，板块载荷 0.5）：")
print(f"      板块 40/40/40 覆盖全部资产：前 5 个 {np.round(sect_corr([40, 40, 40])[:5], 3)} —— 三个板块指示向量之和 = 全 1 向量，被市场吸收，只剩 2 个板块方向")
print(f"      板块 30/25/20 + 45 个无板块（图 9）：前 5 个 {np.round(sect_corr([30, 25, 20])[:5], 3)} —— 3 个板块方向都出现")

# =====================================================================
print("\n[7] Ledoit–Wolf 收缩：手写 vs sklearn；常相关目标；OAS")
N_, T_ = 30, 60
b_ = rng.uniform(0.4, 0.9, N_); s_ = rng.uniform(0.03, 0.06, N_)          # 日波动 3%–6%
Ct = np.outer(b_, b_); np.fill_diagonal(Ct, 1); Sg = Ct * np.outer(s_, s_)
L_ = np.linalg.cholesky(Sg)
X = rng.standard_normal((T_, N_)) @ L_.T
Sh, dl = lw_identity(X)
sk = LedoitWolf().fit(X)
print(f"    N={N_}, T={T_}：手写 δ* = {dl:.5f}；sklearn LedoitWolf.shrinkage_ = {sk.shrinkage_:.5f}；ledoit_wolf_shrinkage = {ledoit_wolf_shrinkage(X):.5f}")
print(f"    手写 Σ̂ 与 sklearn covariance_ 最大差 {np.max(np.abs(Sh - sk.covariance_)):.2e}")
Scc, dcc = lw_constcorr(X)
oas = OAS().fit(X)
S_ml = np.cov(X, rowvar=False, bias=True)
fro = lambda M: np.sum((M - Sg) ** 2)
print(f"    常相关目标 δ* = {dcc:.4f}；OAS 收缩强度 = {oas.shrinkage_:.4f}")
tt_, ii_ = np.meshgrid(np.arange(40), np.arange(5), indexing="ij")      # 确定性的 40×5 小数据，页面 JS 用同一公式生成
Xs = 0.02 * np.sin(1.3 * tt_ + 0.7 * ii_ ** 2) + 0.01 * np.cos(0.37 * tt_ * (ii_ + 1)) + 0.015 * np.sin(0.11 * tt_ + 1)
print(f"    确定性小数据（40×5，x_ti = 0.02 sin(1.3t+0.7i²) + 0.01 cos(0.37t(i+1)) + 0.015 sin(0.11t+1)）：sklearn 收缩强度 {LedoitWolf().fit(Xs).shrinkage_:.6f}，手写 {lw_identity(Xs)[1]:.6f}；常相关 δ* {lw_constcorr(Xs)[1]:.6f}")
print(f"    条件数：样本 {np.linalg.cond(S_ml):.0f}，LW(νI) {np.linalg.cond(Sh):.1f}，真值 {np.linalg.cond(Sg):.1f}")
grid = np.linspace(0, 1, 51)
reps = 100; ds, dcs, fl = [], [], {}
Lf = {"I": np.zeros(51), "CC": np.zeros(51)}; Lg = {"I": np.zeros(51), "CC": np.zeros(51)}
for r in range(reps):
    X = rng.standard_normal((T_, N_)) @ L_.T
    S0 = np.cov(X, rowvar=False, bias=True); m = np.trace(S0) / N_
    Fcc = lw_constcorr(X)[0]; dcc_r = lw_constcorr(X)[1]
    Fcc = (Fcc - (1 - dcc_r) * S0) / dcc_r if dcc_r > 0 else Fcc    # 还原常相关目标 F
    ds.append(lw_identity(X)[1]); dcs.append(dcc_r)
    for key, M_ in [("样本", S0), ("LW(νI)", lw_identity(X)[0]), ("LW(常相关)", lw_constcorr(X)[0]), ("OAS", OAS().fit(X).covariance_)]:
        fl[key] = fl.get(key, 0) + fro(M_) * 1e6 / reps
    for j, d in enumerate(grid):
        for key, Ft in [("I", m * np.eye(N_)), ("CC", Fcc)]:
            Sd = (1 - d) * S0 + d * Ft
            Lf[key][j] += fro(Sd) / reps
            Lg[key][j] += np.sqrt(gmv(Sd + 1e-14 * np.eye(N_)) @ Sg @ gmv(Sd + 1e-14 * np.eye(N_))) / reps if d > 0 else np.nan
print("    与真值的 Frobenius 误差²（×1e6，100 次平均）：" + "，".join(f"{k} {v:.2f}" for k, v in fl.items()))
best_v = np.sqrt(1 / np.sum(np.linalg.inv(Sg)))
for key, lab, dd_ in [("I", "νI", ds), ("CC", "常相关", dcs)]:
    jf = int(np.argmin(Lf[key])); jg = 1 + int(np.nanargmin(Lg[key][1:]))
    print(f"    目标 {lab}（{reps} 次平均）：Frobenius 期望误差最小的 δ = {grid[jf]:.2f}，LW 的 δ* 平均 {np.mean(dd_):.3f}（标准差 {np.std(dd_):.3f}）；"
          f"GMV 真实波动最小的 δ = {grid[jg]:.2f}，此时波动 / 最优 = {Lg[key][jg] / best_v:.3f}（δ=0.02 时 {Lg[key][1] / best_v:.3f}）")

# =====================================================================
print("\n[8] 协方差估计量的样本外比较：最小方差组合的真实波动 / 理论最优波动（N=50，市场 + 3 个不覆盖全部资产的板块因子）")
N_ = 50
sector = np.repeat([0, 1, 2, -1], [14, 12, 10, 14])                 # 3 个大小不等的板块 + 14 个不属于任何板块的币
bm = rng.uniform(0.5, 0.9, N_); bs = rng.uniform(0.4, 0.7, N_); sd_ = rng.uniform(0.03, 0.07, N_)
Bf = np.zeros((N_, 4)); Bf[:, 0] = bm; ins = sector >= 0; Bf[np.arange(N_)[ins], 1 + sector[ins]] = bs[ins]
Cf = Bf @ Bf.T; idv = np.maximum(1 - np.diag(Cf), 0.15); Cf = Cf + np.diag(idv)
dd = np.sqrt(np.diag(Cf)); Cf = Cf / np.outer(dd, dd)
Sg = Cf * np.outer(sd_, sd_); L_ = np.linalg.cholesky(Sg)
best = np.sqrt(1 / np.sum(np.linalg.inv(Sg)))
lam_true = np.linalg.eigvalsh(Cf)[::-1]
print(f"    真实相关矩阵前 6 个特征值 {np.round(lam_true[:6], 3)}（板块不覆盖全部资产，3 个板块方向都不与市场共线）；平均相关 {(Cf.sum() - N_) / (N_ * (N_ - 1)):.3f}")
print("    T     样本     LW(νI)  LW常相关  MP裁剪  PCA-1因子 PCA-4因子  1/N")
for T_ in [40, 60, 120, 250, 500]:
    res = {k: [] for k in ["samp", "lw", "cc", "mp", "f1", "f4", "ew"]}
    for r in range(40):
        X = rng.standard_normal((T_, N_)) @ L_.T
        vol = lambda w: np.sqrt(w @ Sg @ w) / best
        if T_ > N_ + 2: res["samp"].append(vol(gmv(np.cov(X, rowvar=False))))
        res["lw"].append(vol(gmv(lw_identity(X)[0])))
        res["cc"].append(vol(gmv(lw_constcorr(X)[0])))
        res["mp"].append(vol(gmv(mp_clip(X)[0])))
        res["f1"].append(vol(gmv(pca_factor(X, 1))))
        res["f4"].append(vol(gmv(pca_factor(X, 4))))
        res["ew"].append(vol(np.ones(N_) / N_))
    fm = lambda v: f"{np.mean(v):7.3f}" if v else "   不可用"
    print(f"    {T_:<5}" + "  ".join(fm(res[k]) for k in ["samp", "lw", "cc", "mp", "f1", "f4", "ew"]))
print(f"    参数个数：样本协方差 N(N+1)/2 = {N_ * (N_ + 1) // 2}；4 因子模型 NK + K(K+1)/2 + N = {N_ * 4 + 10 + N_}")

# =====================================================================
print("\n[9] 风险贡献（算例 2）：BTC 60%、ETH 80%、基差策略 10%；ρ(BTC,ETH)=0.8，其余 0.1")
s3 = np.array([0.6, 0.8, 0.1]); R3 = np.array([[1, 0.8, 0.1], [0.8, 1, 0.1], [0.1, 0.1, 1]])
S3 = R3 * np.outer(s3, s3)
print(f"    Σ =\n{S3}")
for nm, w in [("等权", np.ones(3) / 3), ("最小方差", gmv(S3)), ("反波动率", (1 / s3) / np.sum(1 / s3)), ("风险平价(ERC)", erc_newton(S3)[0])]:
    v, p = rc(w, S3)
    print(f"    {nm:<10} w = {w}，Σw = {S3 @ w}，RC = w∘Σw = {v}，σ_p = {np.sqrt(v.sum()):.4f}，RC 占比 = {p}")
w_erc, its = erc_newton(S3)
print(f"    ERC 牛顿法 {its} 步收敛；各资产 RC 占比的最大偏差 {np.max(np.abs(rc(w_erc, S3)[1] - 1 / 3)):.1e}")
w_rp = np.ones(3) / 3
for k in range(500):                                                    # 对照：简单不动点迭代 w_i ∝ 1/(Σw)_i
    w_rp = 1 / (S3 @ w_rp); w_rp /= w_rp.sum()
print(f"    不动点迭代 w ∝ 1/(Σw)（500 次）= {w_rp}；与牛顿解差 {np.max(np.abs(w_rp - w_erc)):.1e}")
print(f"    检验：Σ_i RC_i/σ_p = σ_p（欧拉分解）：{np.sum(rc(w_erc, S3)[0]) / np.sqrt(w_erc @ S3 @ w_erc):.5f} vs {np.sqrt(w_erc @ S3 @ w_erc):.5f}")

# =====================================================================
print("\n[10] Black–Litterman（算例 3）：BTC/ETH，市值权重 (0.7, 0.3)，风险厌恶 γ = 1，τ = 0.05")
wm = np.array([0.7, 0.3]); gam, tau = 1.0, 0.05
pi = gam * S2 @ wm
print(f"    均衡（隐含）超额收益 π = γΣw_mkt = {pi}")
P = np.array([[0.0, 1.0]]); Q = np.array([0.20])
for Om in [0.032, 0.0032, 0.32]:
    Omg = np.array([[Om]])
    K = tau * S2 @ P.T @ np.linalg.inv(P @ (tau * S2) @ P.T + Omg)
    mu_bl = pi + K @ (Q - P @ pi)
    prec = np.linalg.inv(tau * S2) + P.T @ np.linalg.inv(Omg) @ P
    mu_bl2 = np.linalg.solve(prec, np.linalg.inv(tau * S2) @ pi + P.T @ np.linalg.inv(Omg) @ Q)
    w_bl = np.linalg.solve(gam * S2, mu_bl)
    print(f"    观点「ETH 超额收益 20%」，Ω = {Om}: 增益 K = {K.ravel()}，μ_BL = {mu_bl}（精度形式 {mu_bl2}），权重 (γΣ)⁻¹μ_BL = ({w_bl[0]:.5f}, {w_bl[1]:.5f})")
print("    Ω → 0：μ_BL(ETH) → 0.20；Ω → ∞：μ_BL → π、权重 → 市值权重")

# =====================================================================
print("\n[11] 滚动窗口回测：10 个模拟币，两状态体制（平静 / 暴跌），每 7 天调仓，单边成本 10 bp")
N_, Td = 10, 1460
P_tr = np.array([[0.99, 0.01], [0.05, 0.95]])                           # 平静 / 暴跌 的转移概率（C05）


def sim_path(rng):
    st = np.zeros(Td, int)
    for t in range(1, Td): st[t] = st[t - 1] if rng.random() < P_tr[st[t - 1], st[t - 1]] else 1 - st[t - 1]
    beta = rng.uniform(0.5, 1.5, N_); idio = rng.uniform(0.02, 0.035, N_)
    fvol = np.where(st == 0, 0.025, 0.06); fmu = np.where(st == 0, 0.002, -0.004)   # 市场因子日波动 2.5% / 6%
    F = fmu + fvol * rng.standard_normal(Td)
    Rt = F[:, None] * beta + idio * np.where(st == 0, 1.0, 1.3)[:, None] * rng.standard_normal((Td, N_))
    return Rt, st


Rt, st = sim_path(rng)
c_avg = []
for k in [0, 1]:
    Cm = np.corrcoef(Rt[st == k], rowvar=False); c_avg.append((Cm.sum() - N_) / (N_ * (N_ - 1)))
print(f"    暴跌状态占比 {np.mean(st == 1):.3f}（平稳分布 0.01/(0.01+0.05) = {0.01 / 0.06:.3f}）；平均两两相关：平静 {c_avg[0]:.3f}，暴跌 {c_avg[1]:.3f}")


def backtest(Rt, L=180, step=7, cost=0.001, st=None):
    T, N = Rt.shape
    out = {}; pr = {}
    for name in ["1/N", "GMV-样本", "GMV-LW", "ERC-LW", "MV-样本"]:
        w = np.ones(N) / N; rets, turn = [], []
        for t in range(L, T):
            if (t - L) % step == 0:
                X = Rt[t - L:t]
                if name == "1/N": wt_ = np.ones(N) / N
                elif name == "GMV-样本": wt_ = gmv(np.cov(X, rowvar=False))
                elif name == "GMV-LW": wt_ = gmv(lw_identity(X)[0])
                elif name == "ERC-LW": wt_ = erc_newton(lw_identity(X)[0])[0]
                else:
                    z = np.linalg.solve(np.cov(X, rowvar=False), X.mean(0)); wt_ = z / np.abs(z).sum()
                tv = np.abs(wt_ - w).sum(); turn.append(tv); w = wt_
                if name in ("GMV-样本", "GMV-LW") and st is not None and t + step <= T:
                    Sh_ = np.cov(X, rowvar=False) if name == "GMV-样本" else lw_identity(X)[0]
                    real = np.mean((Rt[t:t + step] @ wt_) ** 2)             # 未来 7 天的已实现方差（日）
                    pr.setdefault(name, []).append((st[t], real / (wt_ @ Sh_ @ wt_)))
            else:
                tv = 0.0
            rp = w @ Rt[t]
            rets.append(rp - cost * tv)
            w = w * (1 + Rt[t]) / (1 + rp)                                 # 权重随价格漂移
        rets = np.array(rets)
        out[name] = (rets.mean() * DAYS, rets.std() * np.sqrt(DAYS), rets.mean() / rets.std() * np.sqrt(DAYS), np.mean(turn), np.sum(turn) / (len(rets) / DAYS))
    return (out, pr) if st is not None else out


res, pr = backtest(Rt, st=st)
print("    一条路径：策略    年化收益   年化波动   Sharpe   每次调仓换手   年换手")
for k, (m_, v_, s_, tv_, at_) in res.items():
    print(f"    {k:<10} {m_:8.3f}  {v_:8.3f}  {s_:7.3f}   {tv_:9.3f}   {at_:7.2f}")
for k, v in pr.items():
    v = np.array(v)
    print(f"    {k}：已实现方差 / 预测方差，平静期调仓 {np.mean(v[v[:, 0] == 0, 1]):.2f}，暴跌期调仓 {np.mean(v[v[:, 0] == 1, 1]):.2f}（1 表示预测准确）")
agg = {}
for r in range(20):
    Rr, sr = sim_path(rng)
    for cost in [0.0, 0.001]:
        for k, v in backtest(Rr, cost=cost).items(): agg.setdefault((k, cost), []).append(v)
print("    20 条独立路径的平均：策略   Sharpe(无成本)  Sharpe(10bp)  年化波动  年换手   Sharpe 的路径间标准差")
for k in res:
    a0, a1 = np.array(agg[(k, 0.0)]), np.array(agg[(k, 0.001)])
    print(f"    {k:<10} {a0[:, 2].mean():9.3f}   {a1[:, 2].mean():9.3f}   {a1[:, 1].mean():8.3f}  {a1[:, 4].mean():6.2f}   {a1[:, 2].std():.3f}")
for L in [30, 365]:
    rL = backtest(Rt, L=L)
    print(f"    窗口 L={L}: GMV-样本 波动 {rL['GMV-样本'][1]:.3f}、每次换手 {rL['GMV-样本'][3]:.3f}；GMV-LW 波动 {rL['GMV-LW'][1]:.3f}、每次换手 {rL['GMV-LW'][3]:.3f}")
