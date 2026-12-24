"""G10 信用与违约风险：PD / LGD / EAD 与组合损失、Merton 回顾与首达（Black–Cox）模型、
利差期限结构的短端问题与跳跃修正、强度模型与信用三角 s ≈ λ·LGD、自举违约强度、
异质性（gamma 脆弱因子）、Vasicek 单因子大组合极限、从短历史估计资产相关、
评级迁移矩阵与动量、暴露曲线与 CVA、错向风险、
组合：期权隐含波动率 → 违约距离 → 违约强度 → 生存分析检验。

只用 numpy / scipy。所有数据都是模拟的；参数量级：BTC 年化波动率 50–80%，
加密交易 / 借贷类机构的资产波动率 25–70%（取决于持仓与对冲），回收率 20–60%（取决于抵押与清算）。
"""
import numpy as np
from scipy import stats, optimize, integrate, special, linalg

np.set_printoptions(precision=4, suppress=True)
N, Ni = special.ndtr, special.ndtri                       # 标准正态 CDF / 分位数
GH_x, GH_w = np.polynomial.hermite_e.hermegauss(120)     # ∫ f(m) φ(m) dm ≈ Σ w_k f(x_k)
GH_w = GH_w / np.sqrt(2 * np.pi)


def cond_pd(pd, rho, m):
    """单因子模型：给定共同因子 M = m 时的条件违约概率 p(m)"""
    if rho == 0:
        return np.full(np.shape(m), pd, dtype=float)
    return N((Ni(pd) - np.sqrt(rho) * m) / np.sqrt(1 - rho))


def var_es(L, a):
    s = np.sort(L); k = int(np.floor(a * s.size))
    return s[k], s[k:].mean()


# ---------------------------------------------------------------
print("[1] 40 个借款人的账本（每笔 2.5%，PD 3%，LGD 60%）")
n, pd, lgd = 40, 0.03, 0.6
rg = np.random.default_rng(1)
for rho in [0.0, 0.2, 0.4]:
    M = rg.standard_normal(400_000)
    L = rg.binomial(n, cond_pd(pd, rho, M)) * lgd / n * 100          # 损失，% 账本
    pg = cond_pd(pd, rho, GH_x)
    P0 = np.sum(GH_w * (1 - pg) ** n)                                # P(L = 0) = E[(1 - p(M))^n]
    Ep2 = np.sum(GH_w * pg ** 2)                                     # E[p(M)^2] = Φ2(z, z; ρ)
    sd = np.sqrt(n * pd * (1 - pd) + n * (n - 1) * (Ep2 - pd ** 2)) * lgd / n * 100
    v99, e99 = var_es(L, 0.99)
    print(f"    ρ = {rho:.1f}：EL {L.mean():.3f}%（解析 {100 * pd * lgd:.3f}%）  P(L=0) {np.mean(L == 0):.4f}（解析 {P0:.4f}）"
          f"  sd {L.std():.3f}%（解析 {sd:.3f}%）  VaR99 {v99:.2f}%  ES99 {e99:.2f}%")

print("\n[2] 算例 1")
z = Ni(pd)
print(f"    EL = 0.03 × 0.6 = {pd * lgd:.4f}；P(L=0) = 0.97^40 = {0.97 ** 40:.4f}")
print(f"    独立 sd = 1.5% × √(40 × 0.03 × 0.97) = {1.5 * np.sqrt(40 * 0.03 * 0.97):.4f}%")
Phi2 = stats.multivariate_normal(mean=[0, 0], cov=[[1, 0.2], [0.2, 1]]).cdf([z, z])
rhoD = (Phi2 - pd ** 2) / (pd * (1 - pd))
print(f"    Φ⁻¹(0.03) = {z:.4f}；ρ=0.2 时 Φ2(z,z;0.2) = {Phi2:.6f}（scipy）vs GH 积分 {np.sum(GH_w * cond_pd(pd, 0.2, GH_x) ** 2):.6f}")
print(f"    ρ_D = (Φ2 − PD²)/(PD(1−PD)) = {rhoD:.4f}；sd = 1.5% × √(40·0.0291 + 40·39·{Phi2 - pd ** 2:.6f}) = "
      f"{1.5 * np.sqrt(40 * pd * (1 - pd) + 40 * 39 * (Phi2 - pd ** 2)):.4f}%")


# ---------------------------------------------------------------
def merton(V, K, r, sig, T):
    d1 = (np.log(V / K) + (r + sig ** 2 / 2) * T) / (sig * np.sqrt(T)); d2 = d1 - sig * np.sqrt(T)
    E = V * N(d1) - K * np.exp(-r * T) * N(d2); D = V - E
    return E, D, -np.log(D / K) / T - r, d1, d2


def pd_merton(V, K, mu, sig, T):
    return N(-(np.log(V / K) + (mu - sig ** 2 / 2) * T) / (sig * np.sqrt(T)))


def pd_bc(V, B, mu, sig, T):
    """首达概率 P(min_{t≤T} V_t ≤ B)，V 为 GBM（漂移 μ），B < V"""
    b, nu, s = np.log(V / B), mu - sig ** 2 / 2, sig * np.sqrt(T)
    return N((-b - nu * T) / s) + np.exp(-2 * nu * b / sig ** 2) * N((-b + nu * T) / s)


print("\n[3] 算例 2：Merton vs 首达")
V0, K, sig, mu, r, T = 100.0, 75.0, 0.30, 0.05, 0.04, 1.0
DD = (np.log(V0 / K) + (mu - sig ** 2 / 2) * T) / (sig * np.sqrt(T))
E0, D0, s0, d1, d2 = merton(V0, K, r, sig, T)
print(f"    ln(V/K) = {np.log(V0 / K):.5f}；DD = {DD:.4f}；Merton PD = {pd_merton(V0, K, mu, sig, T):.4f}；Q 测度 N(−d2) = {N(-d2):.4f}")
print(f"    E0 = {E0:.3f}，D0 = {D0:.3f}，利差 s = {1e4 * s0:.1f} bp")
print(f"    首达 PD：P {pd_bc(V0, K, mu, sig, T):.4f}，Q {pd_bc(V0, K, r, sig, T):.4f}")
rg = np.random.default_rng(3)
npath, nstep = 20_000, 252
dt = T / nstep
X = np.cumsum((mu - sig ** 2 / 2) * dt + sig * np.sqrt(dt) * rg.standard_normal((npath, nstep)), axis=1)
b = np.log(V0 / K)
pd_term = np.mean(X[:, -1] < -b); pd_daily = np.mean(X.min(axis=1) < -b)
bgk = pd_bc(V0, K * np.exp(-0.5826 * sig * np.sqrt(dt)), mu, sig, T)
print(f"    MC（2 万条，每日）：到期 {pd_term:.4f}，首达 {pd_daily:.4f}（BGK {bgk:.4f}）")
print("    PD(T)：" + "，".join(f"T={t:g}: Merton {pd_merton(V0, K, mu, sig, t):.3f} / 首达 {pd_bc(V0, K, mu, sig, t):.3f}" for t in [0.25, 1, 2, 5]))


# ---------------------------------------------------------------
def put_jump(V, K, r, sig, T, lam, muJ, dJ):
    """Merton 跳扩散下的欧式看跌：按跳跃次数 n 的泊松权重对条件对数正态价格求和"""
    kb = np.exp(muJ + dJ ** 2 / 2) - 1; tot = 0.0
    for k in range(200):
        w = stats.poisson.pmf(k, lam * T)
        if k > lam * T + 10 and w < 1e-15: break
        m = np.log(V) + (r - lam * kb - sig ** 2 / 2) * T + k * muJ; s = np.sqrt(sig ** 2 * T + k * dJ ** 2)
        tot += w * (K * N((np.log(K) - m) / s) - np.exp(m + s * s / 2) * N((np.log(K) - m - s * s) / s))
    return np.exp(-r * T) * tot


def spread_jump(V, K, r, sig, T, lam, muJ, dJ):
    return -np.log(1 - put_jump(V, K, r, sig, T, lam, muJ, dJ) * np.exp(r * T) / K) / T


def short_limit(V, K, lam, muJ, dJ):
    a = V / K; c = (-np.log(a) - muJ) / dJ
    return lam * (N(c) - a * np.exp(muJ + dJ ** 2 / 2) * N(c - dJ))


print("\n[4] 利差期限结构（V=100, K=75, σ=30%, r=4%；λ=0.5, μ_J=−0.3, δ_J=0.15）")
lamJ, muJ, dJ = 0.5, -0.3, 0.15
for t in [1 / 52, 1 / 12, 0.25, 1, 3, 5, 10]:
    print(f"    T = {t:7.4f}：扩散 {1e4 * merton(V0, K, r, sig, t)[2]:9.3f} bp   跳跃 {1e4 * spread_jump(V0, K, r, sig, t, lamJ, muJ, dJ):8.2f} bp")
print(f"    短端极限 = {1e4 * short_limit(V0, K, lamJ, muJ, dJ):.2f} bp；T=0.001： {1e4 * spread_jump(V0, K, r, sig, 1e-3, lamJ, muJ, dJ):.2f} bp")
print(f"    λ=0 = Merton：{spread_jump(V0, K, r, sig, 1, 0, muJ, dJ):.8f} vs {merton(V0, K, r, sig, 1)[2]:.8f}")
rg = np.random.default_rng(4); nmc = 400_000
kb = np.exp(muJ + dJ ** 2 / 2) - 1
nj = rg.poisson(lamJ, nmc)
lnV = np.log(V0) + (r - lamJ * kb - sig ** 2 / 2) + sig * rg.standard_normal(nmc) + nj * muJ + np.sqrt(nj) * dJ * rg.standard_normal(nmc)
pay = np.exp(-r) * np.maximum(K - np.exp(lnV), 0)
print(f"    跳扩散看跌：公式 {put_jump(V0, K, r, sig, 1, lamJ, muJ, dJ):.4f}，MC {pay.mean():.4f} ± {pay.std() / np.sqrt(nmc):.4f}；E_Q[V_T]e^(−r) = {np.mean(np.exp(lnV)) * np.exp(-r):.3f}")


# ---------------------------------------------------------------
def legs(lams, knots, r, R):
    """分段常数强度（knots = [0, T1, T2, ...]）、连续支付保费的 CDS：返回各期限的年金 A(T_k) 与保护腿 PV"""
    A = np.zeros(len(lams)); Pr = np.zeros(len(lams)); F = 1.0; a_c = p_c = 0.0
    for k, lam in enumerate(lams):
        h = knots[k + 1] - knots[k]; I = F * (1 - np.exp(-(r + lam) * h)) / (r + lam)
        a_c += I; p_c += (1 - R) * lam * I; A[k], Pr[k] = a_c, p_c; F *= np.exp(-(r + lam) * h)
    return A, Pr


def bootstrap(spreads, knots, r, R):
    lams = []
    for k, s in enumerate(spreads):
        f = lambda lam: (lambda A, P: P[-1] / A[-1] - s)(*legs(lams + [lam], knots[:k + 2], r, R))
        lams.append(optimize.brentq(f, 1e-8, 5.0))
    return np.array(lams)


print("\n[5] 信用三角与自举")
lam = 0.10; A, Pr = legs([lam], [0, 5], 0.04, 0.4)
print(f"    λ=0.1, R=40%：5 年平价利差 = {Pr[0]:.6f} / {A[0]:.6f} = {Pr[0] / A[0]:.6f}")
q = integrate.quad(lambda t: 0.6 * lam * np.exp(-(0.04 + lam) * t), 0, 5)[0]
print(f"    保护腿 quad {q:.6f}")
print(f"    算例 3：λ = 0.1；S(1) = {np.exp(-0.1):.4f}, PD(1) = {1 - np.exp(-0.1):.4f}，S(5) = {np.exp(-0.5):.4f}")
knots = [0, 1, 2, 3, 4, 5]
for s1, s5, lab in [(0.03, 0.06, "上升 "), (0.12, 0.07, "倒挂 ")]:
    sp = np.interp([1, 2, 3, 4, 5], [1, 5], [s1, s5])
    ex = bootstrap(list(sp), knots, 0.04, 0.4)
    H = sp * np.arange(1, 6) / 0.6; ap = np.diff(np.r_[0, H])
    print(f"    {lab}{1e4 * sp.round(4)} bp：精确 λ = {ex.round(4)}；近似 {ap.round(4)}；S(5) {np.exp(-ex.sum()):.4f} / {np.exp(-H[-1]):.4f}")
prem, R_ = 0.08, 0.3
lq = prem / (1 - R_)
print(f"    存款溢价 8%、R=30%：λ_Q = {lq:.4f}, PD_Q(1) = {1 - np.exp(-lq):.4f}")
print(f"    稳定币 0.97、R=70%：q = {0.03 / 0.3:.3f}")


# ---------------------------------------------------------------
print("\n[6] gamma 脆弱因子（λ̄=0.1, 1/k=1）")
lb, kk = 0.10, 1.0
rg = np.random.default_rng(6)
Z = rg.gamma(kk, 1 / kk, 400_000); tau = rg.exponential(1 / (lb * Z))
for t in [1, 5, 10]:
    print(f"    t={t:2d}：闭式 {(1 + lb * t / kk) ** -kk:.4f}, MC {np.mean(tau > t):.4f}, e^(−λ̄t) {np.exp(-lb * t):.4f}；h(t) {lb / (1 + lb * t / kk):.4f}")


# ---------------------------------------------------------------
def vas_cdf(x, pd, rho): return N((np.sqrt(1 - rho) * Ni(x) - Ni(pd)) / np.sqrt(rho))
def vas_q(a, pd, rho): return N((Ni(pd) + np.sqrt(rho) * Ni(a)) / np.sqrt(1 - rho))
def vas_pdf(x, pd, rho):
    y = Ni(x); return np.sqrt((1 - rho) / rho) * np.exp(0.5 * y ** 2 - (np.sqrt(1 - rho) * y - Ni(pd)) ** 2 / (2 * rho))
def vas_es(a, pd, rho): return integrate.quad(lambda u: vas_q(u, pd, rho), a, 1, limit=200)[0] / (1 - a)


print("\n[7] Vasicek")
pd, rho = 0.02, 0.2
print(f"    算例 4：Φ⁻¹(0.02) = {Ni(0.02):.4f}，Φ⁻¹(0.999) = {Ni(0.999):.4f}，√ρ·3.0902 = {np.sqrt(rho) * Ni(0.999):.4f}")
print(f"    q99.9 = Φ({(Ni(pd) + np.sqrt(rho) * Ni(0.999)) / np.sqrt(1 - rho):.4f}) = {vas_q(0.999, pd, rho):.4f}；× LGD 45% = {0.45 * vas_q(0.999, pd, rho):.4f}；EL = {0.45 * pd:.4f}")
print(f"    ∫f = {integrate.quad(lambda x: vas_pdf(x, pd, rho), 0, 1, limit=200)[0]:.6f}, 均值 {integrate.quad(lambda x: x * vas_pdf(x, pd, rho), 0, 1, limit=200)[0]:.6f}")
print(f"    ES99.9 = {vas_es(0.999, pd, rho):.4f}；P(DR > 10%) = {1 - vas_cdf(0.10, pd, rho):.5f}")
rg = np.random.default_rng(7)
for nn in [100, 1000]:
    M = rg.standard_normal(400_000); DR = rg.binomial(nn, cond_pd(pd, rho, M)) / nn
    print(f"    n = {nn:4d}：q99.9 {np.quantile(DR, 0.999):.4f}（极限 {vas_q(0.999, pd, rho):.4f}），均值 {DR.mean():.4f}")
print("    PD 2%：" + "，".join(f"ρ={rr:.2f}: q99.9={vas_q(0.999, pd, rr):.3f}, ρ_D={(stats.multivariate_normal(cov=[[1, rr], [rr, 1]]).cdf([Ni(pd)] * 2) - pd ** 2) / (pd * (1 - pd)):.3f}" for rr in [0.05, 0.1, 0.2, 0.3, 0.5]))


# ---------------------------------------------------------------
print("\n[8] 由违约率历史估计 ρ（真值 PD 2%、ρ 0.15）")
def est_rho(k, n):
    y = Ni(np.clip(k / n, 0.5 / n, 1 - 0.5 / n)); s2 = y.var(axis=-1)
    rh = s2 / (1 + s2); return rh, N(y.mean(axis=-1) * np.sqrt(1 - rh))
rg = np.random.default_rng(8); pd, rho = 0.02, 0.15
for nn, Ty in [(500, 10), (500, 20), (500, 50), (100, 20), (5000, 20)]:
    M = rg.standard_normal((2000, Ty)); k = rg.binomial(nn, cond_pd(pd, rho, M))
    rh, ph = est_rho(k, nn); q = vas_q(0.999, ph, rh)
    print(f"    n={nn:5d}，T={Ty:2d}：ρ̂ 均值 {rh.mean():.3f}，5–95% [{np.quantile(rh, .05):.3f}, {np.quantile(rh, .95):.3f}]；"
          f"q99.9 5–95% [{np.quantile(q, .05):.3f}, {np.quantile(q, .95):.3f}]（真值 {vas_q(0.999, pd, rho):.3f}）")


# ---------------------------------------------------------------
print("\n[9] 迁移矩阵（A、B、C、D）")
P = np.array([[0.90, 0.08, 0.015, 0.005], [0.05, 0.85, 0.08, 0.02], [0.01, 0.09, 0.80, 0.10], [0, 0, 0, 1.0]])
P2 = P @ P
print(f"    算例 5：(P²)_BD = 0.05×0.005 + 0.85×0.02 + 0.08×0.10 + 0.02×1 = {P2[1, 3]:.5f}；(P²)_AD = {P2[0, 3]:.5f}，(P²)_CD = {P2[2, 3]:.5f}")
print("    累积 PD：" + "；".join(f"n={k}: " + " ".join(f"{v:.4f}" for v in np.linalg.matrix_power(P, k)[:3, 3]) for k in [1, 2, 5, 10]))
Q = linalg.logm(P).real
print(f"    log P 非对角最小值 {Q[:3][np.where(~np.eye(4, dtype=bool)[:3])].min():.5f}；expm 还原误差 {np.abs(linalg.expm(Q) - P).max():.1e}")
print(f"    Q 的违约列：{Q[:3, 3].round(5)}")


def sim_mig(rg, P, start, n_names, years, m):
    """动量：上一年被降级（未违约）的名字，本年降级概率 ×m，留在原级的概率相应减少"""
    st = np.full(n_names, start); flag = np.zeros(n_names, bool); hist = [st.copy()]; flags = [flag.copy()]
    for _ in range(years):
        new = st.copy()
        for i in range(3):
            for f in (False, True):
                idx = np.where((st == i) & (flag == f))[0]
                if idx.size == 0: continue
                row = P[i].copy()
                if f:
                    dn = row[i + 1:].sum(); row[i + 1:] *= m; row[i] -= (m - 1) * dn
                new[idx] = rg.choice(4, size=idx.size, p=row)
        flag = (new > st) & (new < 3); st = new; hist.append(st.copy()); flags.append(flag.copy())
    return np.array(hist)


rg = np.random.default_rng(9)
for m in [1.0, 2.0]:
    H = np.concatenate([sim_mig(rg, P, s, 4000, 10, m) for s in range(3)], axis=1)
    C = np.zeros((4, 4))
    for t in range(10):
        a, b2 = H[t], H[t + 1]
        for i in range(3):
            C[i] += np.bincount(b2[a == i], minlength=4)
    Ph = np.vstack([C[:3] / C[:3].sum(1, keepdims=True), [0, 0, 0, 1]])
    emp = [np.mean(H[5, 4000 * s:4000 * (s + 1)] == 3) for s in range(3)]
    mk = np.linalg.matrix_power(Ph, 5)[:3, 3]
    print(f"    动量 m = {m:.0f}：P̂ 对角 {np.diag(Ph)[:3].round(3)}；5 年 PD 实际 {np.round(emp, 4)} vs P̂^5 {mk.round(4)}")


# ---------------------------------------------------------------
print("\n[10] 远期的暴露与 CVA（名义 1 百万，σ=60%）")
sig, S0 = 0.6, 1.0
EE = lambda t: S0 * (2 * N(sig * np.sqrt(t) / 2) - 1)
PFE = lambda t, a=0.95: S0 * (np.exp(-sig ** 2 * t / 2 + Ni(a) * sig * np.sqrt(t)) - 1)
rg = np.random.default_rng(10)
St = S0 * np.exp(-sig ** 2 / 2 * np.array([0.25, 0.5, 0.75, 1])[None, :] + sig * np.cumsum(np.sqrt(0.25) * rg.standard_normal((400_000, 4)), axis=1))
Vt = St - S0
print("    EE 解析/MC：" + "，".join(f"t={t}: {EE(t):.4f}/{np.maximum(Vt[:, i], 0).mean():.4f}" for i, t in enumerate([0.25, 0.5, 0.75, 1])))
print("    PFE95 解析/MC：" + "，".join(f"t={t}: {PFE(t):.4f}/{np.quantile(Vt[:, i], 0.95):.4f}" for i, t in enumerate([0.25, 0.5, 0.75, 1])))
lam, LGD = 0.05, 0.6
ts = np.array([0.25, 0.5, 0.75, 1.0]); tm = ts - 0.125; dP = np.exp(-lam * (ts - 0.25)) - np.exp(-lam * ts)
print(f"    算例 6：中点 EE {EE(tm).round(5)}，ΔPD {dP.round(6)}")
print(f"    CVA 中点 {LGD * np.sum(EE(tm) * dP):.6f}；右端点 {LGD * np.sum(EE(ts) * dP):.6f}；连续 {LGD * integrate.quad(lambda t: EE(t) * lam * np.exp(-lam * t), 0, 1)[0]:.6f} 百万")
mpor = 5 / 365
print(f"    MPoR 5 天：EE {EE(mpor):.5f}，CVA {LGD * EE(mpor) * (1 - np.exp(-lam)):.6f} 百万")


# ---------------------------------------------------------------
print("\n[11] 错向风险（高斯 copula）")
rg = np.random.default_rng(11); npth, nw = 100_000, 52
W = np.cumsum(np.sqrt(1 / nw) * rg.standard_normal((npth, nw)), axis=1)
Sp = S0 * np.exp(-sig ** 2 / 2 * np.arange(1, nw + 1) / nw + sig * W)
eta = rg.standard_normal(npth); base = LGD * integrate.quad(lambda t: EE(t) * lam * np.exp(-lam * t), 0, 1)[0]
for rw in [-0.5, 0.0, 0.3, 0.6]:
    eps = -rw * W[:, -1] + np.sqrt(1 - rw ** 2) * eta
    tau = -np.log(1 - N(eps)) / lam
    hit = tau <= 1; idx = np.clip(np.round(tau[hit] * nw).astype(int), 1, nw) - 1
    x = LGD * np.maximum(Sp[hit, idx] - S0, 0); cva = x.sum() / npth; se = np.sqrt(np.mean(np.r_[x, np.zeros(npth - x.size)] ** 2) - cva ** 2) / np.sqrt(npth)
    print(f"    ρ_w = {rw:+.1f}：CVA = {cva:.6f} ± {se:.6f}（独立 {base:.6f}，倍数 {cva / base:.2f}）")


# ---------------------------------------------------------------
def kmv(E, sE, K, r, T):
    """由权益价值 E 与权益波动率 σ_E 反解资产价值 V 与资产波动率 σ_V（E06 3.9 的迭代）"""
    sV = sE * E / (E + K); V = E + K * np.exp(-r * T)
    for _ in range(300):
        for _ in range(3):
            d1 = (np.log(V / K) + (r + sV ** 2 / 2) * T) / (sV * np.sqrt(T))
            f = V * N(d1) - K * np.exp(-r * T) * N(d1 - sV * np.sqrt(T)) - E
            V = V - f / N(d1)
        sV_new = sE * E / (N(d1) * V)
        if np.all(np.abs(sV_new - sV) < 1e-10): break
        sV = sV_new
    return V, sV


def combo(rg, n=400, weeks=104, vrp=0.15, lamJ=0.3, rho_f=0.2, method="bc", mu=0.08, r=0.04, muJ=-0.25, dJ=0.10, wd=0.15):
    """真实世界：资产 = GBM + 跳跃 + 共同因子，每周末检查 V ≤ K（违约）；分析师只看到权益价值与「期权隐含」权益波动率"""
    lev = rg.uniform(0.15, 0.55, n); sig = rg.uniform(0.20, 0.50, n); V0 = 100.0; K = lev * V0
    E0, _, _, d1, _ = merton(V0, K, r, sig, 1.0)
    sE = N(d1) * sig * V0 / E0 * (1 + vrp) * np.exp(0.05 * rg.standard_normal(n))     # 隐含波动率 = 真实权益波动率 ×(1+溢价)× 噪声；简化：不含跳跃方差
    Vh, sh = kmv(E0, sE, K, r, 1.0)
    dt = 1 / 52; tg = np.arange(1, weeks + 1) * dt
    if method == "bc":                                                                    # 每周检查：障碍按 BGK 下移 0.5826σ√Δt（D03）
        PDm = pd_bc(Vh[:, None], (K * np.exp(-0.5826 * sh * np.sqrt(dt)))[:, None], mu, sh[:, None], tg[None, :])
    else:
        PDm = pd_merton(Vh[:, None], K[:, None], mu, sh[:, None], tg[None, :])
    Hm = -np.log(1 - np.clip(PDm, 0, 1 - 1e-12))                                          # 模型累积强度 H_i(t) = −ln S_i(t)
    kb = np.exp(muJ + dJ ** 2 / 2) - 1; lnV = np.full(n, np.log(V0))
    t_exit = np.full(n, weeks); dead = np.zeros(n, bool); alive = np.ones(n, bool)
    cens = rg.exponential(1 / wd, n) * 52                                                 # 退出样本的时间（周）
    for k in range(weeks):
        Mk = rg.standard_normal(); nj = rg.poisson(lamJ * dt, n)
        lnV += (mu - lamJ * kb - sig ** 2 / 2) * dt + sig * np.sqrt(dt) * (np.sqrt(rho_f) * Mk + np.sqrt(1 - rho_f) * rg.standard_normal(n)) \
            + nj * muJ + np.sqrt(nj) * dJ * rg.standard_normal(n)
        out = alive & (cens < k + 1)
        t_exit[out] = k; alive &= ~out                                                      # 第 k 周内退出：观测了 k 个完整周
        d = alive & (lnV <= np.log(K))
        dead |= d; t_exit[d] = k + 1; alive &= ~d
    H_exit = np.where(t_exit > 0, Hm[np.arange(n), np.maximum(t_exit, 1) - 1], 0.0)
    return dict(PD2=PDm[:, -1], H=H_exit, dead=dead, t=t_exit)


def poisson_ci(O):
    lo = np.where(O > 0, stats.chi2.ppf(0.025, 2 * np.maximum(O, 1)) / 2, 0.0)
    return lo, stats.chi2.ppf(0.975, 2 * O + 2) / 2


print("\n[12] 隐含波动率 → KMV → 首达 PD → O/E 检验（400 家，2 年）")
E_, D_, _, d1_, _ = merton(120.0, 100.0, 0.04, 0.25, 1.0)
Vr, sr = kmv(np.array([E_]), np.array([N(d1_) * 0.25 * 120 / E_]), np.array([100.0]), 0.04, 1.0)
print(f"    KMV 自检：V̂ = {Vr[0]:.6f}，σ̂_V = {sr[0]:.6f}")
for method, vrp, lamJ, rf, lab in [("bc", 0.0, 0.0, 0.0, "模型正确"), ("bc", 0.0, 0.0, 0.2, "共同因子 0.2"),
                                    ("merton", 0.0, 0.0, 0.2, "Merton 终点"), ("bc", 0.15, 0.0, 0.2, "溢价 15%"),
                                    ("bc", 0.0, 0.3, 0.2, "跳跃 0.3"), ("bc", 0.15, 0.3, 0.2, "溢价 + 跳跃（默认）")]:
    rg = np.random.default_rng(12); OE = []; GR = []
    for rep in range(200):
        c = combo(rg, vrp=vrp, lamJ=lamJ, rho_f=rf, method=method)
        OE.append([c["dead"].sum(), c["H"].sum()])
        g = np.digitize(c["PD2"], np.quantile(c["PD2"], [1 / 3, 2 / 3]))
        GR.append([[c["dead"][g == j].sum(), c["H"][g == j].sum()] for j in range(3)])
    OE = np.array(OE); ratio = OE[:, 0] / OE[:, 1]; lo, hi = poisson_ci(OE[:, 0])
    print(f"    {lab}：O {OE[:, 0].mean():.1f}，E {OE[:, 1].mean():.1f}，O/E 中位数 {np.median(ratio):.2f}，"
          f"5–95% [{np.quantile(ratio, .05):.2f}, {np.quantile(ratio, .95):.2f}]；泊松区间覆盖 {np.mean((lo <= OE[:, 1]) & (OE[:, 1] <= hi)):.2f}")
GR = np.array(GR)                                                                         # 默认设置的分组结果（200 次）
for j, lab in enumerate(["低", "中", "高"]):
    print(f"    默认·{lab}组：O 均值 {GR[:, j, 0].mean():.1f}，E 均值 {GR[:, j, 1].mean():.2f}，O = 0 的比例 {np.mean(GR[:, j, 0] == 0):.2f}")
