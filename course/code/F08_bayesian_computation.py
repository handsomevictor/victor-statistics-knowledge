"""F08 贝叶斯计算进阶：随机游走 MH 的维数代价、HMC 与蛙跳、NUTS（带对偶平均步长自适应）、
Neal 漏斗与非中心化、多交易所波动率层次模型、分裂 R̂ / 秩归一化 / bulk 与 tail ESS / MCSE、
平均场变分推断（闭式与 ADVI）、重要性抽样与 PSIS 的 k̂、PSIS-LOO、模拟校准（SBC）。

只用 numpy / scipy。所有数据都是模拟的。
"""
import time
import numpy as np
from scipy import stats, optimize

np.set_printoptions(precision=4, suppress=True)
T0 = time.time()

# =====================================================================
# 通用工具：HMC、NUTS、诊断
# =====================================================================
def leapfrog(x, p, g, eps, grad_fn):
    """一步蛙跳：半步动量、整步位置、半步动量。grad_fn 返回 (log π, ∇log π)。"""
    p = p + 0.5 * eps * g
    x = x + eps * p
    lp, g = grad_fn(x)
    p = p + 0.5 * eps * g
    return x, p, g, lp

def hmc(grad_fn, x0, eps, L, n, rng, jitter=0.0):
    """静态 HMC（单位质量矩阵）。jitter>0 时步长在 [1-jitter, 1+jitter]·eps 内均匀抖动。"""
    x = np.array(x0, float); lp, g = grad_fn(x); out = np.empty((n, len(x))); acc = 0.0; ngrad = 0
    for i in range(n):
        e = eps * (1 + jitter * (2 * rng.random() - 1)) if jitter else eps
        p0 = rng.standard_normal(len(x)); xn, pn, gn, lpn = x, p0, g, lp
        for _ in range(L):
            xn, pn, gn, lpn = leapfrog(xn, pn, gn, e, grad_fn)
        ngrad += L
        dH = (lpn - 0.5 * pn @ pn) - (lp - 0.5 * p0 @ p0)          # −ΔH
        a = 1.0 if dH >= 0 else (np.exp(dH) if np.isfinite(dH) else 0.0)
        acc += a
        if rng.random() < a:
            x, lp, g = xn, lpn, gn
        out[i] = x
    return out, acc / n, ngrad

def rwm(logp, x0, s, n, rng):
    x = np.array(x0, float); lp = logp(x); out = np.empty((n, len(x))); acc = 0
    for i in range(n):
        y = x + s * rng.standard_normal(len(x)); ly = logp(y)
        if np.log(rng.random()) < ly - lp:
            x, lp = y, ly; acc += 1
        out[i] = x
    return out, acc / n

def nuts(grad_fn, x0, n_warm, n_samp, rng, delta=0.8, max_depth=7):
    """NUTS（Hoffman & Gelman 2014 的算法 3 + 对偶平均步长自适应，单位质量矩阵）。
    返回 样本、预热后的步长、发散次数、梯度计算次数、平均树深。"""
    cnt = [0]
    def gf(x):
        cnt[0] += 1; return grad_fn(x)
    x = np.array(x0, float); lp, g = gf(x); d = len(x)
    # 找一个合理的初始步长：让一步蛙跳的接受概率越过 0.5
    eps = 1.0; p = rng.standard_normal(d)
    _, p1, _, lp1 = leapfrog(x, p, g, eps, gf)
    a = 2.0 * ((lp1 - 0.5 * p1 @ p1) - (lp - 0.5 * p @ p) > np.log(0.5)) - 1
    for _ in range(50):
        _, p1, _, lp1 = leapfrog(x, p, g, eps, gf)
        dd = (lp1 - 0.5 * p1 @ p1) - (lp - 0.5 * p @ p)
        if not np.isfinite(dd) or a * dd <= -a * np.log(2): break
        eps *= 2.0 ** a
    mu, Hbar, leb, gamma, t0, kappa = np.log(10 * eps), 0.0, 0.0, 0.05, 10, 0.75

    def build(x, p, g, logu, v, j, e, H0):
        if j == 0:
            x1, p1, g1, lp1 = leapfrog(x, p, g, v * e, gf)
            H1 = lp1 - 0.5 * p1 @ p1
            if not np.isfinite(H1): H1 = -np.inf
            n1 = int(logu <= H1); s1 = logu < H1 + 1000.0         # ΔH > 1000 记为发散
            return x1, p1, g1, x1, p1, g1, x1, lp1, g1, n1, s1, min(1.0, np.exp(min(0.0, H1 - H0))), 1, not s1
        xm, pm, gm, xp, pp, gp, x1, lp1, g1, n1, s1, a1, na1, dv = build(x, p, g, logu, v, j - 1, e, H0)
        if s1:
            if v == -1:
                xm, pm, gm, _, _, _, x2, lp2, g2, n2, s2, a2, na2, dv2 = build(xm, pm, gm, logu, v, j - 1, e, H0)
            else:
                _, _, _, xp, pp, gp, x2, lp2, g2, n2, s2, a2, na2, dv2 = build(xp, pp, gp, logu, v, j - 1, e, H0)
            if n1 + n2 > 0 and rng.random() < n2 / (n1 + n2):
                x1, lp1, g1 = x2, lp2, g2
            a1 += a2; na1 += na2; n1 += n2; dv = dv or dv2
            dx = xp - xm
            s1 = s2 and dx @ pm >= 0 and dx @ pp >= 0            # U 型转向判据
        return xm, pm, gm, xp, pp, gp, x1, lp1, g1, n1, s1, a1, na1, dv

    out = np.empty((n_samp, d)); ndiv = 0; depths = []; grads_samp = 0
    for m in range(1, n_warm + n_samp + 1):
        c0 = cnt[0]
        p0 = rng.standard_normal(d); H0 = lp - 0.5 * p0 @ p0
        logu = H0 - rng.exponential()
        xm = xp = x; pm = pp = p0; gm = gp = g; j = 0; nn = 1; s = True; div = False
        while s and j < max_depth:
            v = 1 if rng.random() < 0.5 else -1
            if v == -1:
                xm, pm, gm, _, _, _, x1, lp1, g1, n1, s1, al, nal, dv = build(xm, pm, gm, logu, v, j, eps, H0)
            else:
                _, _, _, xp, pp, gp, x1, lp1, g1, n1, s1, al, nal, dv = build(xp, pp, gp, logu, v, j, eps, H0)
            div = div or dv
            if s1 and rng.random() < min(1.0, n1 / nn):
                x, lp, g = x1, lp1, g1
            nn += n1; dx = xp - xm
            s = s1 and dx @ pm >= 0 and dx @ pp >= 0
            j += 1
        if m <= n_warm:                                          # 对偶平均
            Hbar = (1 - 1 / (m + t0)) * Hbar + (delta - al / nal) / (m + t0)
            le = mu - np.sqrt(m) / gamma * Hbar; eta = m ** -kappa
            leb = eta * le + (1 - eta) * leb; eps = np.exp(le)
            if m == n_warm: eps = np.exp(leb)
        else:
            out[m - n_warm - 1] = x; ndiv += div; depths.append(j); grads_samp += cnt[0] - c0
    return out, eps, ndiv, grads_samp, np.mean(depths)

def autocov(x):
    n = len(x); xc = x - x.mean(); f = np.fft.rfft(xc, 2 * n)
    return np.fft.irfft(f * np.conj(f))[:n] / n

def ess(ch):
    """多链 ESS（Vehtari et al. 2021；Geyer 初始单调正序列）。ch 形状 (M, N)。"""
    ch = np.atleast_2d(ch); M, N = ch.shape
    ac = np.array([autocov(c) for c in ch])
    mean_var = ac[:, 0].mean() * N / (N - 1)
    var_plus = mean_var * (N - 1) / N + (ch.mean(1).var(ddof=1) if M > 1 else 0.0)
    rho = 1 - (mean_var - ac.mean(0)) / var_plus; rho[0] = 1.0
    P = []
    for t in range(0, N - 1, 2):
        pt = rho[t] + rho[t + 1]
        if pt < 0: break
        P.append(pt)
    P = np.minimum.accumulate(P)
    tau = max(-1 + 2 * P.sum(), 1 / np.log10(M * N))
    return M * N / tau

def split(ch):
    ch = np.atleast_2d(ch); h = ch.shape[1] // 2
    return np.vstack([ch[:, :h], ch[:, -h:]])

def rhat_basic(ch):
    ch = np.atleast_2d(ch); M, N = ch.shape
    W = ch.var(1, ddof=1).mean(); B = N * ch.mean(1).var(ddof=1)
    return np.sqrt(((N - 1) / N * W + B / N) / W)

def ranknorm(ch):
    r = stats.rankdata(ch, method="average").reshape(ch.shape)
    return stats.norm.ppf((r - 0.375) / (ch.size + 0.25))

def rhat_rank(ch):
    s = split(ch)
    return max(rhat_basic(ranknorm(s)), rhat_basic(ranknorm(np.abs(s - np.median(s)))))

def ess_bulk(ch): return ess(ranknorm(split(ch)))

def ess_tail(ch):
    s = split(ch); q05, q95 = np.quantile(s, [0.05, 0.95])
    return min(ess((s <= q05).astype(float)), ess((s >= q95).astype(float)))

def diag(ch):
    return dict(rhat=rhat_rank(ch), bulk=ess_bulk(ch), tail=ess_tail(ch))

def gpdfit(x):
    """广义 Pareto 拟合（Zhang & Stephens 2009 的经验贝叶斯估计 + Vehtari 等的弱信息先验修正）。"""
    x = np.sort(x); n = len(x); m = 30 + int(np.sqrt(n)); prior = 3
    xstar = x[int(n / 4 + 0.5) - 1]
    theta = 1 / x[-1] + (1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))) / prior / xstar
    k = np.array([np.mean(np.log1p(-t * x)) for t in theta])
    lth = n * (np.log(-theta / k) - k - 1)
    w = np.exp(lth - lth.max()); w /= w.sum()
    th = np.sum(theta * w)
    k = np.mean(np.log1p(-th * x)); sigma = -k / th
    k = (k * n + 0.5 * 10) / (n + 10)
    return k, sigma

def psis(logw):
    """Pareto 平滑重要性抽样：返回平滑后的对数权重与 k̂。"""
    S = len(logw); lw = logw - logw.max()
    M = int(np.ceil(min(0.2 * S, 3 * np.sqrt(S))))
    o = np.argsort(lw); cutoff = lw[o[-M - 1]]
    tail = o[-M:]
    k, sigma = gpdfit(np.exp(lw[tail]) - np.exp(cutoff))
    pz = (np.arange(1, M + 1) - 0.5) / M
    q = np.exp(cutoff) + sigma * np.expm1(-k * np.log1p(-pz)) / k
    out = lw.copy(); out[tail] = np.minimum(np.log(q), 0.0)        # 截断在原始最大权重
    return out, k

# =====================================================================
print("[1] 随机游走 MH 的维数代价：目标 N(0, I_d)，提议步长 s = ℓ/√d")
acc_th = lambda l: 2 * stats.norm.cdf(-l / 2)
res = optimize.minimize_scalar(lambda l: -l * l * acc_th(l), bounds=(0.5, 5), method="bounded")
print(f"    理论：接受率 a(ℓ) = 2Φ(−ℓ/2)；每维期望平方跳距 ∝ ℓ²·a(ℓ) 在 ℓ* = {res.x:.4f} 处最大，a(ℓ*) = {acc_th(res.x):.4f}")
print(f"    算例：d = 100、ℓ = 2.38 → s = {2.38 / 10:.3f}，a = 2Φ(−1.19) = {acc_th(2.38):.4f}")
rng = np.random.default_rng(1)
logp_std = lambda x: -0.5 * x @ x
grad_std = lambda x: (-0.5 * x @ x, -x)
print("      d    RWM 接受率   RWM ESS/次(x₁)   d×ESS/次    HMC(ε=1.2·d^-1/4, L=⌈1.5/ε⌉) 接受率   ESS/梯度")
for d in [10, 50, 200]:
    ch, a = rwm(logp_std, rng.standard_normal(d), 2.38 / np.sqrt(d), 20000, rng)
    e1 = ess(ch[2000:, 0]) / 18000
    eps = 1.2 * d ** -0.25; L = int(np.ceil(1.5 / eps))
    chh, ah, ng = hmc(grad_std, rng.standard_normal(d), eps, L, 2000, rng, jitter=0.1)
    e2 = ess(chh[200:, 0]) / (1800 * L)
    print(f"    {d:>4}    {a:.3f}        {e1:.4f}          {d * e1:.3f}       {ah:.3f}  (L={L})                       {e2:.4f}")

# =====================================================================
print("\n[2] 蛙跳积分：一步算例、辛性（雅可比行列式）、可逆性、能量误差")
x, p, eps = 1.0, 0.5, 0.5
ph = p - eps / 2 * x; x1 = x + eps * ph; p1 = ph - eps / 2 * x1
H = lambda x, p: 0.5 * x * x + 0.5 * p * p
print(f"    U(θ)=θ²/2，θ₀=1，p₀=0.5，ε=0.5：p½={ph:.5f}，θ₁={x1:.5f}，p₁={p1:.5f}")
print(f"    H₀={H(x, p):.6f}，H₁={H(x1, p1):.6f}，ΔH={H(x1, p1) - H(x, p):.6f}，接受概率 e^(−ΔH)={np.exp(-(H(x1, p1) - H(x, p))):.5f}")
Ht = lambda x, p, e: 0.5 * p * p + 0.5 * (1 - e * e / 4) * x * x
print(f"    影子哈密顿量 H̃ = p²/2 + (1−ε²/4)θ²/2：H̃₀={Ht(x, p, eps):.6f}，H̃₁={Ht(x1, p1, eps):.6f}（守恒）；ΔH = ε²(θ₁²−θ₀²)/8 = {eps ** 2 * (x1 ** 2 - x ** 2) / 8:.6f}")
gU = lambda z: (-0.5 * np.sum(z ** 2) - 0.25 * np.sum(z ** 4), -z - z ** 3)   # 非线性目标：U = θ²/2 + θ⁴/4
def lf_map(z, L=10, e=0.3):
    q, pp = z[:2].copy(), z[2:].copy(); _, g = gU(q)
    for _ in range(L): q, pp, g, _ = leapfrog(q, pp, g, e, gU)
    return np.r_[q, pp]
z0 = np.array([0.7, -0.4, 0.3, 1.1]); J = np.empty((4, 4)); h = 1e-6
for k in range(4):
    dz = np.zeros(4); dz[k] = h; J[:, k] = (lf_map(z0 + dz) - lf_map(z0 - dz)) / (2 * h)
zL = lf_map(z0); back = lf_map(np.r_[zL[:2], -zL[2:]])
print(f"    非线性目标 U=Σθ²/2+θ⁴/4，二维，10 步蛙跳：雅可比行列式 = {np.linalg.det(J):.8f}（体积守恒）；翻转动量再走 10 步回到起点的误差 {np.max(np.abs(back[:2] - z0[:2])):.1e}")
print("    一维标准正态上 L=20 步的最大 |ΔH|（θ₀=1, p₀=0.5）：")
for e in [0.1, 0.5, 1.0, 1.5, 1.9, 2.1]:
    q, pp, mx = 1.0, 0.5, 0.0; E0 = H(q, pp); mxe = 0.0; qe, pe = 1.0, 0.5
    for _ in range(20):
        pp -= e / 2 * q; q += e * pp; pp -= e / 2 * q; mx = max(mx, abs(H(q, pp) - E0))
        qe, pe = qe + e * pe, pe - e * qe; mxe = max(mxe, abs(H(qe, pe) - E0))
    bound = e * e * Ht(1.0, 0.5, e) / (4 - e * e) if e < 2 else np.inf
    print(f"      ε={e:<4} 蛙跳 {mx:.3e}（上界 ε²H̃/(4−ε²) = {bound:.3e}）   显式欧拉 {mxe:.3e}")

# =====================================================================
print("\n[3] 各向异性高斯（d=50，σᵢ 从 0.1 到 1 等距）：步长的稳定性极限 2·σ_min = 0.2")
sig = np.linspace(0.1, 1, 50)
grad_an = lambda x: (-0.5 * np.sum((x / sig) ** 2), -x / sig ** 2)
rng = np.random.default_rng(3)
for e in [0.05, 0.1, 0.15, 0.19, 0.21, 0.25]:
    L = int(np.ceil(1.6 / e))
    ch, a, ng = hmc(grad_an, sig * rng.standard_normal(50), e, L, 600, rng, jitter=0.1)
    es = ess(ch[100:, -1] / sig[-1])
    print(f"    ε={e:<5} L={L:<3} 接受率 {a:.3f}   最大尺度坐标的 ESS/梯度 {es / (500 * L):.4f}")
print("    步数的周期性（一维标准正态、ε=0.1、无抖动）：Lε 接近 π 时提议 ≈ −θ，接近 2π 时 ≈ θ（回到原处）")
grad_1 = lambda x: (-0.5 * x @ x, -x)
for L in [8, 16, 31, 47, 63]:
    ch, a, _ = hmc(grad_1, [0.0], 0.1, L, 1500, np.random.default_rng(L))
    r1 = np.corrcoef(ch[1:, 0], ch[:-1, 0])[0, 1]
    print(f"      L={L:<3} Lε={0.1 * L:.1f}  一阶自相关 {r1:+.3f}   ESS/次 {ess(ch[:, 0]) / 1500:.3f}")

# =====================================================================
print("\n[4] 二维相关正态（ρ=0.95）：RWM vs HMC vs NUTS，每次梯度 / 密度计算的 ESS")
rho = 0.95; S2 = np.array([[1, rho], [rho, 1]]); P2 = np.linalg.inv(S2)
lp2 = lambda x: -0.5 * x @ P2 @ x
g2 = lambda x: (-0.5 * x @ P2 @ x, -P2 @ x)
rng = np.random.default_rng(4)
ch, a = rwm(lp2, [0, 0], 0.45, 20000, rng)
print(f"    RWM（s=0.45）：接受率 {a:.3f}，ESS(x₁) = {ess(ch[:, 0]):.0f} / 20000 次密度计算 → {ess(ch[:, 0]) / 20000:.4f} / 次")
ch, a, ng = hmc(g2, [0, 0], 0.18, 10, 2000, rng, jitter=0.1)
print(f"    HMC（ε=0.18, L=10）：接受率 {a:.3f}，ESS(x₁) = {ess(ch[:, 0]):.0f} / {ng} 次梯度 → {ess(ch[:, 0]) / ng:.4f} / 次")
ch, e_ad, nd, ng, dep = nuts(g2, [0, 0], 500, 2000, rng)
print(f"    NUTS：自适应步长 {e_ad:.3f}，平均树深 {dep:.2f}，ESS(x₁) = {ess(ch[:, 0]):.0f} / {ng} 次梯度 → {ess(ch[:, 0]) / ng:.4f} / 次，发散 {nd}")

# =====================================================================
print("\n[5] Neal 漏斗（v ~ N(0,3²)，x₁..₉ | v ~ N(0, e^v)）：中心化 vs 非中心化，NUTS 各 4 条链 × 2000")
def g_funnel(z):
    v, x = z[0], z[1:]; ev = np.exp(-v); s = x @ x
    return -v * v / 18 - 0.5 * s * ev - 4.5 * v, np.r_[-v / 9 + 0.5 * s * ev - 4.5, -x * ev]
g_funnel_nc = lambda z: (-z[0] ** 2 / 18 - 0.5 * z[1:] @ z[1:], np.r_[-z[0] / 9, -z[1:]])
print(f"    真值：P(v < −2) = Φ(−2/3) = {stats.norm.cdf(-2 / 3):.4f}，E[v] = 0，sd(v) = 3")
for name, gfn in [("中心化", g_funnel), ("非中心化", g_funnel_nc)]:
    rng = np.random.default_rng(5); chs = []; nd_t = 0; ng_t = 0; epss = []
    for c in range(4):
        ch, e_ad, nd, ng, dep = nuts(gfn, np.r_[rng.normal(0, 1), rng.normal(0, 1, 9)], 500, 2000, rng)
        chs.append(ch[:, 0]); nd_t += nd; ng_t += ng; epss.append(e_ad)
    V = np.array(chs); dg = diag(V)
    print(f"    {name}：步长 {np.mean(epss):.3f}，发散 {nd_t} / 8000，P̂(v<−2) = {np.mean(V < -2):.4f}，v 的均值 {V.mean():+.3f}，"
          f"sd {V.std():.3f}，min v {V.min():+.2f}，R̂ {dg['rhat']:.3f}，bulk-ESS {dg['bulk']:.0f}，tail-ESS {dg['tail']:.0f}")

# =====================================================================
print("\n[6] 多交易所波动率的层次模型（8 家交易所，对数年化波动率）")
J = 8; n_days = np.array([360, 300, 200, 120, 90, 60, 40, 30])
mu_true, tau_true = np.log(0.6), 0.05
rng = np.random.default_rng(6)
theta_true = mu_true + tau_true * rng.standard_normal(J)
sig_j = 1 / np.sqrt(n_days)                   # 峰度 κ≈5 时 Var(log s) ≈ (κ−1)/(4n) = 1/n
y_obs = theta_true + sig_j * rng.standard_normal(J)
m0, s0, st = np.log(0.6), 0.5, 0.2            # 先验：μ ~ N(log 0.6, 0.5²)，τ ~ 半正态(0, 0.2)
print(f"    σⱼ = {sig_j}")
print(f"    真值 θⱼ = {theta_true}")
print(f"    观测 yⱼ = {y_obs}（年化波动率 {np.exp(y_obs)}）")
def make_models(y, sj):
    def gc(z):
        mu, lt, th = z[0], z[1], z[2:]; t = np.exp(lt); d = th - mu
        lp = -0.5 * np.sum((y - th) ** 2 / sj ** 2) - 0.5 * np.sum(d * d) / t ** 2 - J * lt - 0.5 * (mu - m0) ** 2 / s0 ** 2 - 0.5 * t * t / st ** 2 + lt
        return lp, np.r_[np.sum(d) / t ** 2 - (mu - m0) / s0 ** 2, np.sum(d * d) / t ** 2 - J - t * t / st ** 2 + 1, (y - th) / sj ** 2 - d / t ** 2]
    def gn(z):
        mu, lt, eta = z[0], z[1], z[2:]; t = np.exp(lt); r = (y - mu - t * eta) / sj ** 2
        lp = -0.5 * np.sum((y - mu - t * eta) ** 2 / sj ** 2) - 0.5 * eta @ eta - 0.5 * (mu - m0) ** 2 / s0 ** 2 - 0.5 * t * t / st ** 2 + lt
        return lp, np.r_[np.sum(r) - (mu - m0) / s0 ** 2, t * np.sum(r * eta) - t * t / st ** 2 + 1, t * r - eta]
    return gc, gn
def run_hier(y, sj, seed, label):
    gc, gn = make_models(y, sj); out = {}
    for name, gfn in [("中心化", gc), ("非中心化", gn)]:
        rng = np.random.default_rng(seed); chs = []; nd_t = 0; ng_t = 0
        for c in range(4):
            z0 = np.r_[m0 + 0.1 * rng.standard_normal(), np.log(0.1) + 0.5 * rng.standard_normal(), 0.1 * rng.standard_normal(J) + (m0 if name == "中心化" else 0)]
            ch, e_ad, nd, ng, dep = nuts(gfn, z0, 500, 1000, rng)
            chs.append(ch); nd_t += nd; ng_t += ng
        C = np.array(chs); lt = C[:, :, 1]
        th1 = C[:, :, 2] if name == "中心化" else C[:, :, 0] + np.exp(lt) * C[:, :, 2]
        dg = diag(lt); out[name] = (C, lt, th1)
        print(f"    {label}{name}：发散 {nd_t} / 4000，log τ 的 R̂ {dg['rhat']:.3f}、bulk-ESS {dg['bulk']:.0f}、tail-ESS {dg['tail']:.0f}；"
              f"每 1000 次梯度的 bulk-ESS {1000 * dg['bulk'] / ng_t:.1f}；τ 的 5% / 50% / 95% 分位 {np.exp(np.quantile(lt, [0.05, 0.5, 0.95]))}；θ₁ 后验均值 {th1.mean():.4f}")
    return out
hres = run_hier(y_obs, sig_j, 60, "")
C_nc, lt_nc, _ = hres["非中心化"]
print("    数据量放大 100 倍（σⱼ 缩小 10 倍，似然主导）：")
rng = np.random.default_rng(61); y_big = theta_true + sig_j / 10 * rng.standard_normal(J)
_ = run_hier(y_big, sig_j / 10, 62, "  ×100 ")

# =====================================================================
print("\n[7] 收敛诊断：分裂 R̂、秩归一化、bulk / tail ESS、MCSE")
c1 = np.array([0.2, 0.5, 0.9, 1.4]); c2 = np.array([1.1, 0.7, 1.3, 0.9]); C = np.vstack([c1, c2])
W = C.var(1, ddof=1).mean(); B = 4 * C.mean(1).var(ddof=1)
print(f"    算例（2 条链各 4 个值）：链均值 {C.mean(1)}，W = {W:.4f}，B = {B:.4f}，R̂ = {rhat_basic(C):.4f}")
Sp = split(C); Ws = Sp.var(1, ddof=1).mean(); Bs = 2 * Sp.mean(1).var(ddof=1)
print(f"    分裂成 4 条半链 {Sp.tolist()}：均值 {Sp.mean(1)}，W = {Ws:.4f}，B = {Bs:.4f}，分裂 R̂ = {rhat_basic(Sp):.4f}")
rho_ar = 0.9; N = 1000
print(f"    AR(1) 理论：ESS = N(1−ρ)/(1+ρ) = {N * (1 - rho_ar) / (1 + rho_ar):.1f}（ρ=0.9，N=1000），MCSE(均值) = 1/√ESS = {1 / np.sqrt(N * (1 - rho_ar) / (1 + rho_ar)):.4f}")
def ar1(rng, M, N, rho, scale=1.0, start=None):
    x = np.empty((M, N)); x[:, 0] = rng.standard_normal(M) if start is None else start
    e = rng.standard_normal((M, N)) * np.sqrt(1 - rho ** 2)
    for t in range(1, N): x[:, t] = rho * x[:, t - 1] + e[:, t]
    return x * scale
rng = np.random.default_rng(7)
ests = [ess(ar1(rng, 4, 1000, 0.9)) for _ in range(200)]
print(f"    4 条 AR(1) 链（ρ=0.9，各 1000）：ESS 估计的均值 {np.mean(ests):.1f}（理论 {4000 * 0.1 / 1.9:.1f}），2.5%–97.5% 分位 [{np.quantile(ests, 0.025):.0f}, {np.quantile(ests, 0.975):.0f}]")
cover = 0
for r in range(400):
    x = ar1(rng, 4, 1000, 0.9); m = x.mean(); se = x.std() / np.sqrt(ess(x))
    cover += abs(m) < 1.96 * se
print(f"    MCSE = sd/√ESS 的 95% 区间覆盖率（400 次）：{cover / 400:.3f}；若把样本当独立（sd/√4000）：区间只有正确宽度的 {np.sqrt(4000 * 0.1 / 1.9 / 4000):.3f} 倍")
print("    四种情形（4 条链 × 1000）：经典 R̂ / 分裂 R̂ / 秩归一化分裂 R̂ / bulk-ESS / tail-ESS")
rng = np.random.default_rng(71)
cases = {}
cases["混合良好"] = ar1(rng, 4, 1000, 0.5)
x = ar1(rng, 4, 1000, 0.5); x[3] += 2.0; cases["一条链在别处"] = x
x = ar1(rng, 4, 1000, 0.5); x += np.linspace(-1.5, 1.5, 1000) * np.array([1, -1, 1, -1])[:, None]; cases["链内漂移（方向相反）"] = x
x = rng.standard_cauchy((4, 1000)); x[0] *= 3; cases["柯西尾、一条链尺度 ×3"] = x
for k, x in cases.items():
    print(f"      {k:<16} {rhat_basic(x):.3f}  {rhat_basic(split(x)):.3f}  {rhat_rank(x):.3f}   {ess_bulk(x):7.0f}  {ess_tail(x):7.0f}")

# =====================================================================
print("\n[8] 变分推断：平均场高斯 vs 真实后验")
rho = 0.8
print(f"    二元标准正态 ρ={rho}：平均场最优 q 的方差 = 1/Λᵢᵢ = 1−ρ² = {1 - rho ** 2:.3f}（sd {np.sqrt(1 - rho ** 2):.3f}，真值 1）")
print(f"    KL(q‖p) 最小值 = −½ log(1−ρ²) = {-0.5 * np.log(1 - rho ** 2):.4f}；前向 KL(p‖q) 的最优 q 为边缘 N(0,1)，KL(p‖q) = −½ log(1−ρ²) = {-0.5 * np.log(1 - rho ** 2):.4f}")
m = np.array([2.0, -1.0]); Lam = np.linalg.inv(np.array([[1, rho], [rho, 1]]))
for it in range(6):
    m[0] = -Lam[0, 1] / Lam[0, 0] * m[1]; m[1] = -Lam[1, 0] / Lam[1, 1] * m[0]
    if it < 3: print(f"    CAVI 第 {it + 1} 轮：m = {m}")
print(f"    CAVI 每轮把均值乘以 ρ² = {rho ** 2:.2f}：第 6 轮 m = {m}")
# ADVI：平均场高斯，对非中心化的层次模型
gc, gn = make_models(y_obs, sig_j)
rng = np.random.default_rng(8); D = J + 2
mq = np.r_[m0, np.log(0.1), np.zeros(J)]; om = np.full(D, -1.0)     # q = N(mq, diag(e^{2ω}))
b1, b2, lr = 0.9, 0.999, 0.02; mm = np.zeros(2 * D); vv = np.zeros(2 * D); K = 8
for it in range(1, 6001):
    z = rng.standard_normal((K, D)); xs = mq + np.exp(om) * z
    gs = np.array([gn(x)[1] for x in xs])
    gm = gs.mean(0); go = (gs * z * np.exp(om)).mean(0) + 1.0      # 熵项 Σω 的梯度为 1
    gvec = np.r_[gm, go]; mm = b1 * mm + (1 - b1) * gvec; vv = b2 * vv + (1 - b2) * gvec ** 2
    step = lr * (mm / (1 - b1 ** it)) / (np.sqrt(vv / (1 - b2 ** it)) + 1e-8)
    mq += step[:D]; om += step[D:]
elbo = np.mean([gn(mq + np.exp(om) * rng.standard_normal(D))[0] for _ in range(4000)]) + np.sum(om) + 0.5 * D * (1 + np.log(2 * np.pi))
lt_all = lt_nc.ravel()
print(f"    ADVI（非中心化，平均场，6000 步 Adam，每步 {K} 个重参数化样本）：ELBO ≈ {elbo:.3f}")
print(f"      log τ：ADVI 均值 {mq[1]:.3f}、sd {np.exp(om[1]):.3f}；NUTS 均值 {lt_all.mean():.3f}、sd {lt_all.std():.3f}")
print(f"      τ 的 90% 区间：ADVI [{np.exp(mq[1] - 1.645 * np.exp(om[1])):.4f}, {np.exp(mq[1] + 1.645 * np.exp(om[1])):.4f}]；NUTS [{np.exp(np.quantile(lt_all, 0.05)):.4f}, {np.exp(np.quantile(lt_all, 0.95)):.4f}]")
mu_n = C_nc[:, :, 0].ravel()
print(f"      μ：ADVI 均值 {mq[0]:.4f}、sd {np.exp(om[0]):.4f}；NUTS 均值 {mu_n.mean():.4f}、sd {mu_n.std():.4f}")
# 重参数化 vs 得分函数梯度的方差：∂/∂m E_q[log p]，q = N(m, s²)，p = N(0,1)，在 m=1, s=1 处
rng = np.random.default_rng(81); z = rng.standard_normal(200000); xx = 1 + z
g_rep = -xx; g_sf = (-0.5 * xx ** 2) * z
print(f"    单样本梯度 ∂/∂m E_q[log p]（m=1, s=1, p=N(0,1)，真值 −1）：重参数化 均值 {g_rep.mean():.3f}、方差 {g_rep.var():.3f}；得分函数 均值 {g_sf.mean():.3f}、方差 {g_sf.var():.3f}")

# =====================================================================
print("\n[9] 重要性抽样与 PSIS：目标 N(0,1)，提议 N(0,s²)，估计 E[θ²]=1，S=4000")
print("    理论：s<1 时权重的尾指数 k = 1 − s²；s² ≤ 1/2（k ≥ 1/2）时权重方差无穷")
rg = np.random.default_rng(99)
for kt in [0.2, 0.5, 0.8]:                                      # 手写 GPD 拟合 vs scipy 极大似然
    xg = stats.genpareto.rvs(kt, scale=1, size=2000, random_state=rg)
    kz, sz = gpdfit(xg); c_, _, sc_ = stats.genpareto.fit(xg, floc=0)
    print(f"    GPD 对照 k={kt}：手写 Zhang–Stephens k̂={kz:.3f}、σ̂={sz:.3f}；scipy MLE k̂={c_:.3f}、σ̂={sc_:.3f}")
rng = np.random.default_rng(9)
for s in [0.4, 0.5, 0.6, 0.8, 1.2, 2.0]:
    ks, e_raw, e_ps = [], [], []
    for r in range(100):
        x = s * rng.standard_normal(4000); lw = stats.norm.logpdf(x) - stats.norm.logpdf(x, 0, s)
        w = np.exp(lw - lw.max()); e_raw.append(np.sum(w * x * x) / w.sum())
        lws, k = psis(lw); ws = np.exp(lws); e_ps.append(np.sum(ws * x * x) / ws.sum()); ks.append(k)
    kth = max(1 - s * s, 0)
    print(f"    s={s:<4} k̂ 中位数 {np.median(ks):+.3f}（理论 {f'{kth:.2f}' if s < 1 else '≤ 0'}）   RMSE：原始 IS {np.sqrt(np.mean((np.array(e_raw) - 1) ** 2)):.4f}，PSIS {np.sqrt(np.mean((np.array(e_ps) - 1) ** 2)):.4f}   原始 IS 均值 {np.mean(e_raw):.3f}")

# =====================================================================
print("\n[10] PSIS-LOO：贝叶斯线性回归（σ=1 已知，β ~ N(0, 10²I)），n=30，最后一个点是高杠杆离群点")
rng = np.random.default_rng(10); n = 30
xr = np.r_[rng.uniform(-1, 1, n - 1), 4.0]; X = np.c_[np.ones(n), xr]
yr = 0.5 + 1.0 * xr + rng.standard_normal(n); yr[-1] += 8.0
def post(X, y):
    V = np.linalg.inv(X.T @ X + np.eye(2) / 100); return V @ X.T @ y, V
mb, Vb = post(X, yr)
S = 4000; bs = rng.multivariate_normal(mb, Vb, S)
ll = stats.norm.logpdf(yr[None, :], bs @ X.T, 1.0)              # (S, n)
elpd_ps, kh, elpd_ex = np.empty(n), np.empty(n), np.empty(n)
for i in range(n):
    lws, kh[i] = psis(-ll[:, i])
    elpd_ps[i] = np.log(np.sum(np.exp(lws + ll[:, i]))) - np.log(np.sum(np.exp(lws)))
    msk = np.arange(n) != i; m_i, V_i = post(X[msk], yr[msk])
    elpd_ex[i] = stats.norm.logpdf(yr[i], X[i] @ m_i, np.sqrt(1 + X[i] @ V_i @ X[i]))
naive = np.log(np.mean(np.exp(ll), 0))
print(f"    elpd_loo：PSIS {elpd_ps.sum():.3f}，精确（逐点重拟合）{elpd_ex.sum():.3f}；样本内 lppd {naive.sum():.3f}（过于乐观）")
print(f"    k̂ 最大的 3 个点：{np.argsort(-kh)[:3]}，k̂ = {np.sort(kh)[::-1][:3]}；离群点（第 {n - 1} 个）：PSIS {elpd_ps[-1]:.3f}，精确 {elpd_ex[-1]:.3f}")
print(f"    其余 29 个点 |PSIS − 精确| 的最大值 {np.max(np.abs(elpd_ps[:-1] - elpd_ex[:-1])):.4f}；k̂ > 0.7 的点数 {np.sum(kh > 0.7)}")

# =====================================================================
print("\n[11] 模拟校准（SBC）：θ ~ N(0,1)，y₁..₁₀ | θ ~ N(θ,1)，每次 L=99 个后验抽样，1000 次模拟，20 个箱")
def sbc(kind, rng, R=1000, L=99):
    ranks = np.empty(R, int)
    for r in range(R):
        th = rng.standard_normal(); y = th + rng.standard_normal(10)
        pm, psd = y.sum() / 11, np.sqrt(1 / 11)
        if kind == "正确": d = pm + psd * rng.standard_normal(L)
        elif kind == "方差低估（sd×0.6）": d = pm + 0.6 * psd * rng.standard_normal(L)
        elif kind == "方差高估（sd×1.6）": d = pm + 1.6 * psd * rng.standard_normal(L)
        elif kind == "均值偏移（+0.5 sd）": d = pm + 0.5 * psd + psd * rng.standard_normal(L)
        else:                                              # 高度自相关的链（ρ=0.97），未稀释
            d = np.empty(L); d[0] = pm + psd * rng.standard_normal()
            for t in range(1, L): d[t] = pm + 0.97 * (d[t - 1] - pm) + psd * np.sqrt(1 - 0.97 ** 2) * rng.standard_normal()
        ranks[r] = np.sum(d < th)
    cnt = np.bincount(ranks // 5, minlength=20)
    return cnt, stats.chisquare(cnt).pvalue
rng = np.random.default_rng(11)
for kind in ["正确", "方差低估（sd×0.6）", "方差高估（sd×1.6）", "均值偏移（+0.5 sd）", "自相关链"]:
    cnt, pv = sbc(kind, rng)
    print(f"    {kind:<14} 两端 {cnt[:2]} … {cnt[-2:]}，中间 {cnt[9:11]}，p = {pv:.3g}")
print(f"\n总耗时 {time.time() - T0:.1f} 秒")
