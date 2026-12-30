"""D11 波动率曲面与波动率交易：曲面坐标与远期方差、静态无套利检查、风险中性密度、SVI 拟合、
局部波动率（Dupire）、Heston、SABR、delta 对冲损益、四种波动率交易、方差互换复制、做空波动率的仓位。

只用 numpy / scipy。场景：BTC 期权，以 USD 计价，利率取 0，远期价 F = 60 000，一年按 365 天。
所有报价和路径都是设定或模拟的，参数只取量级，不对应任何真实行情。
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq, least_squares
from scipy.special import gammaincc, ndtr

np.set_printoptions(precision=4, suppress=True)
Y, F = 365.0, 60000.0
T30, T60 = 30 / Y, 60 / Y
phi = lambda x: np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


# ---------------------------------------------------------------- 公用函数
def call_kw(k, w):
    """归一化看涨价格 C/F：只取决于 k = ln(K/F) 和总方差 w = σ²T。"""
    s = np.sqrt(w)
    return ndtr(-k / s + s / 2) - np.exp(k) * ndtr(-k / s - s / 2)


def total_var(c, k):
    """由归一化看涨价格反解总方差（二分法，可传数组）。"""
    k = np.asarray(k, float); c = np.asarray(c, float)
    lo, hi = np.full(np.broadcast(c, k).shape, 1e-10), np.full(np.broadcast(c, k).shape, 40.0)
    for _ in range(70):
        mid = (lo + hi) / 2; low = call_kw(k, mid) < c
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return (lo + hi) / 2


def svi(k, p):
    """raw SVI：w(k) = a + b{ρ(k−m) + √((k−m)² + ς²)}；返回 w, w', w''。"""
    a, b, rho, m, s = p
    y = k - m; q = np.sqrt(y * y + s * s)
    return a + b * (rho * y + q), b * (rho + y / q), b * s * s / q ** 3


def g_fun(k, w, w1, w2):
    """蝶式条件里的 g(k)；g < 0 就有套利。"""
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def log_density(k, w, g):
    """ln(S_T/F) 的风险中性密度 g(k)·φ(d2)/√w。"""
    return g * phi(-k / np.sqrt(w) - np.sqrt(w) / 2) / np.sqrt(w)


BASE = (0.022089, 0.05, -0.25, 0.0, 0.15)      # 本章的 30 天微笑
BASE60 = (0.0420986, 0.06, -0.25, 0.0, 0.22)   # 60 天的一条
iv30 = lambda k: np.sqrt(svi(k, BASE)[0] / T30)
iv60 = lambda k: np.sqrt(svi(k, BASE60)[0] / T60)

# ----------------------------------------------------------------
print("[1] 曲面的坐标、远期方差与三个报价")
for K, sig, days in [(66000, 0.60, 7), (66000, 0.60, 30), (66000, 0.60, 180)]:
    T = days / Y; k = np.log(K / F); w = sig ** 2 * T
    print(f"    K={K}，{days:>3} 天，IV 60%：k={k:.4f}，总方差 w={w:.6f}，k/√w={k / np.sqrt(w):.3f}，看涨 delta={ndtr(-k / np.sqrt(w) + np.sqrt(w) / 2):.3f}，C/F={call_kw(k, w):.5f}")
w1, w2 = 0.75 ** 2 * 7 / Y, 0.60 ** 2 * 30 / Y
fv = (w2 - w1) / (23 / Y)
print(f"    7 天 75%：w={w1:.6f}；30 天 60%：w={w2:.6f}；第 7 到 30 天的远期方差={fv:.5f}，远期波动率={np.sqrt(fv):.4f}")


def k_of_delta(d, p=BASE):
    f = lambda k: ndtr(-k / np.sqrt(svi(k, p)[0]) + np.sqrt(svi(k, p)[0]) / 2) - d
    return brentq(f, -2, 2)


kc, kp = k_of_delta(0.25), k_of_delta(0.75)    # 25Δ 看跌的 delta 是 −0.25，同行权价看涨是 0.75
sc, sp, s0 = iv30(kc), iv30(kp), iv30(0.0)
RR, BF = sc - sp, (sc + sp) / 2 - s0
print(f"    30 天微笑：ATM {s0:.4f}；25Δ 看涨 K={F * np.exp(kc):.0f}，IV {sc:.4f}；25Δ 看跌 K={F * np.exp(kp):.0f}，IV {sp:.4f}")
print(f"    风险反转 RR = {RR * 100:+.2f} 点，蝶式 BF = {BF * 100:+.2f} 点；还原：看涨 {s0 + BF + RR / 2:.4f}，看跌 {s0 + BF - RR / 2:.4f}")

print("    算例：报价为 ATM 60、RR −4、BF +2（单位：波动率点）")
for nm, sig, z in [("25Δ 看涨", 0.60 + 0.02 - 0.02, -0.67449), ("25Δ 看跌", 0.60 + 0.02 + 0.02, 0.67449)]:
    w = sig ** 2 * T30; k = w / 2 - z * np.sqrt(w)
    print(f"      {nm}：IV {sig:.2f}，w={w:.6f}，√w={np.sqrt(w):.5f}，k={k:+.4f}，K={F * np.exp(k):.0f}")

# ----------------------------------------------------------------
print("\n[2] 静态无套利检查")
Ks = np.array([60000, 65000, 70000.]); sig = np.array([0.60, 0.66, 0.60])
C = F * call_kw(np.log(Ks / F), sig ** 2 * T30)
print(f"    三个看涨报价：{C.round(2)}；买 1 份 60 000、卖 2 份 65 000、买 1 份 70 000 的成本 = {C[0] - 2 * C[1] + C[2]:.2f}（负数：先收钱）")
C6 = F * call_kw(np.log(Ks / F), 0.36 * T30)
print(f"    中间那档改回 60%：{C6.round(2)}，成本 = {C6[0] - 2 * C6[1] + C6[2]:.2f}")
wa, wb = 0.90 ** 2 * 7 / Y, 0.60 ** 2 * 14 / Y
print(f"    日历：7 天 90% 的 w={wa:.6f}，14 天 60% 的 w={wb:.6f}；平值看涨 {F * call_kw(0, wa):.2f} 与 {F * call_kw(0, wb):.2f}（近的反而贵）")
kk = np.linspace(-0.6, 0.6, 7); h = 1e-4
w, d1w, d2w = svi(kk, BASE); g = g_fun(kk, w, d1w, d2w)
c_num = lambda K: F * call_kw(np.log(K / F), svi(np.log(K / F), BASE)[0])
KK = F * np.exp(kk); dK = 5.0
q_num = (c_num(KK + dK) - 2 * c_num(KK) + c_num(KK - dK)) / dK ** 2
print(f"    k = {kk}")
print(f"    g(k)                       = {g}")
print(f"    密度：公式 g·φ(d2)/√w      = {log_density(kk, w, g)}")
print(f"    密度：对价格差分两次再乘 K = {KK * q_num}")

# ----------------------------------------------------------------
print("\n[3] 从微笑读密度：尾部不可靠")
fine = np.linspace(-4, 4, 160001); dx = fine[1] - fine[0]


def stats_of(w, d1, d2):
    p = log_density(fine, w, g_fun(fine, w, d1, d2)); m = np.sum(p) * dx
    mean = np.sum(p * fine) * dx; sd = np.sqrt(np.sum(p * (fine - mean) ** 2) * dx)
    sk = np.sum(p * (fine - mean) ** 3) * dx / sd ** 3; ku = np.sum(p * (fine - mean) ** 4) * dx / sd ** 4 - 3
    return m, np.sum(p * np.exp(fine)) * dx, sd, sk, ku, lambda K: np.sum(p[fine < np.log(K / F)]) * dx


def extrap_flat(k, p, lo, hi):
    """报价区间 [lo, hi] 之外让 IV 保持不变（一阶、二阶导为 0）。"""
    kc_ = np.clip(k, lo, hi); w, d1, d2 = svi(kc_, p); out = (k < lo) | (k > hi)
    return w, np.where(out, 0, d1), np.where(out, 0, d2)


flat = np.full_like(fine, 0.36 * T30)
for name, arrs in [("对数正态 60%", (flat, 0 * fine, 0 * fine)), ("30 天微笑    ", svi(fine, BASE))]:
    m, f1, sd, sk, ku, cdf = stats_of(*arrs)
    print(f"    {name}：总概率 {m:.5f}，E[S_T]/F {f1:.5f}，标准差 {sd:.4f}，偏度 {sk:+.3f}，超额峰度 {ku:.3f}；P(S_T<50 000)={cdf(50000):.4f}，P(S_T<40 000)={cdf(40000):.5f}")
lo = np.log(45000 / F)


def left_wing(slope):
    """45 000 以上用原来的微笑；以下让总方差按给定斜率直线上升。"""
    return lambda k: svi(np.maximum(k, lo), BASE)[0] + slope * np.maximum(lo - k, 0)


def put_usd(w_fun, K):
    k = np.log(K / F); return F * (call_kw(k, w_fun(k)) - (1 - np.exp(k)))


s_edge = -svi(lo, BASE)[1]
print(f"    报价只到 45 000（那里总方差的斜率是 {s_edge:.4f}）。更低的行权价用不同斜率接上，45 000 以上完全相同：")
k_left = np.linspace(-6, lo - 1e-9, 20001); g_left = lambda sl: g_fun(k_left, left_wing(sl)(k_left), -sl, 0.0)
for sl in (0.0, s_edge, 0.10, 0.15, 0.30):
    wf = left_wing(sl); d = 50.0; p30 = (put_usd(wf, 30000 + d) - put_usd(wf, 30000 - d)) / (2 * d)
    bfly = put_usd(wf, 44000.) - 2 * put_usd(wf, 45000.) + put_usd(wf, 46000.); neg = F * np.exp(k_left[g_left(sl) < 0])
    tag = "有套利：接口向下折" if bfly < 0 else f"有套利：K 在 {neg.min():.0f}–{neg.max():.0f} 之间密度为负" if len(neg) else "没有套利"
    print(f"      斜率 {sl:.3f}：K=30 000 的 IV {np.sqrt(wf(np.log(0.5)) / T30):.3f}，看跌价 {put_usd(wf, 30000.):7.2f}，P(S_T<30 000)={p30:.4f}；接口处蝶式（44/45/46 千）成本 {bfly:+.2f}；{tag}")
print(f"      斜率 0.300 时：看跌价 K=40 000 是 {put_usd(left_wing(0.30), 40000.):.1f}，K=45 000 是 {put_usd(left_wing(0.30), 45000.):.1f}（行权价低的反而贵）")
print(f"      没有套利的斜率范围：{s_edge:.3f} 到 {brentq(lambda q: g_left(q).min(), 0.1, 0.25):.3f}")
eps = 5.0
for step in (500, 1000, 2500, 5000):
    print(f"    报价误差 ±{eps:.0f} USD（标准差），行权价间隔 {step}：密度误差的标准差 √6·ε/ΔK² = {np.sqrt(6) * eps / step ** 2:.2e}；平值处真实密度 {q_num[3]:.2e}")

# ----------------------------------------------------------------
print("\n[4] SVI：参数含义、Lee 的上限、看着正常却有套利的一条")
a, b, r, m0, s_ = BASE
kmin = m0 - r * s_ / np.sqrt(1 - r * r)
print(f"    w(0)={svi(0.0, BASE)[0]:.6f}（IV {iv30(0.0):.4f}）；最低点 k*={kmin:.5f}，w={svi(kmin, BASE)[0]:.6f}，公式 a+bς√(1−ρ²)={a + b * s_ * np.sqrt(1 - r * r):.6f}")
print(f"    左翼斜率 b(1−ρ)={b * (1 - r):.4f}，数值 {-(svi(-50., BASE)[0] - svi(-51., BASE)[0]):.4f}；右翼 b(1+ρ)={b * (1 + r):.4f}，数值 {svi(51., BASE)[0] - svi(50., BASE)[0]:.4f}（上限 2）")
print("    总方差沿 w=βk 上升时，C/F 在 k→∞ 的去向：")
for beta in (1.0, 1.9, 2.0, 2.1, 3.0):
    ks_ = np.array([10., 50., 200., 600.]); print(f"      β={beta}：k=10、50、200、600 → {call_kw(ks_, beta * ks_).round(4)}")
VOGT = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
kv = np.linspace(-1.5, 1.5, 3001); gv = g_fun(kv, *svi(kv, VOGT))
print(f"    Vogt 的例子：总方差最小 {svi(kv, VOGT)[0].min():.4f}（为正），两翼斜率 {VOGT[1] * (1 - VOGT[2]):.3f}、{VOGT[1] * (1 + VOGT[2]):.3f}，但 g 在 k∈[{kv[gv < 0].min():.3f}, {kv[gv < 0].max():.3f}] 为负，最低 {gv.min():.4f}")


# ---------------------------------------------------------------- Heston 特征函数定价
def heston_cf(u, T, P):
    """E[exp(iu·ln(S_T/F))]，数值稳定的写法。P = (v0, κ, v̄, ξ, ρ)。"""
    v0, ka, th, xi, rho = P
    be = ka - 1j * rho * xi * u
    d = np.sqrt(be * be + xi * xi * (u * u + 1j * u))
    G = (be - d) / (be + d); e = np.exp(-d * T)
    D = (be - d) / xi ** 2 * (1 - e) / (1 - G * e)
    A = ka * th / xi ** 2 * ((be - d) * T - 2 * np.log((1 - G * e) / (1 - G)))
    return np.exp(A + D * v0)


def heston_cf_bad(u, T, P):
    """同一个数学式子的另一种写法（d 换成 −d）：期限长时 log 会跳到错误的分支。"""
    v0, ka, th, xi, rho = P
    be = ka - 1j * rho * xi * u
    d = np.sqrt(be * be + xi * xi * (u * u + 1j * u))
    G = (be + d) / (be - d); e = np.exp(d * T)
    D = (be + d) / xi ** 2 * (1 - e) / (1 - G * e)
    A = ka * th / xi ** 2 * ((be + d) * T - 2 * np.log((1 - G * e) / (1 - G)))
    return np.exp(A + D * v0)


XG, WG = np.polynomial.legendre.leggauss(400)


def cf_call(k, T, P, cf=heston_cf):
    """归一化看涨价格：C/F = 1 − e^{k/2}/π ∫₀^∞ Re[e^{−iuk} φ(u−i/2)]/(u²+1/4) du。"""
    U = min(3000.0, 60 / np.sqrt(0.3 * T)); u = (XG + 1) / 2 * U; wq = WG * U / 2
    k = np.atleast_1d(np.asarray(k, float)); f = cf(u - 0.5j, T, P)
    return 1 - np.exp(k / 2) / np.pi * (((np.exp(-1j * np.outer(k, u)) * f).real / (u * u + 0.25)) @ wq)


HP = (0.36, 4.0, 0.36, 2.0, -0.4)       # 本章的 Heston 参数：v0、κ、v̄、ξ、ρ
heston_w = lambda k, T, P=HP: total_var(cf_call(k, T, P), k)

# ----------------------------------------------------------------
print("\n[5] 把有噪声的报价拟合成一张曲面")
DAYS = [7, 14, 30, 60]; ZQ = np.array([-1.6, -1.1, -0.7, -0.35, 0, 0.35, 0.7, 1.1, 1.6]); kgrid = np.linspace(-1.0, 1.0, 101)
KQ = [ZQ * 0.6 * np.sqrt(d / Y) for d in DAYS]; TRUE = [np.sqrt(heston_w(k, d / Y) * Y / d) for k, d in zip(KQ, DAYS)]


def fit_slice(T, kq, ivq, prev=None, pen=0.0):
    """最小二乘拟合一条 raw SVI；pen > 0 时对「g < 0」和「低于上一条」加惩罚。"""
    def res(p):
        w = np.maximum(svi(kq, p)[0], 1e-8); out = [(np.sqrt(w / T) - ivq) * 100]
        if pen:
            W, D1, D2 = svi(kgrid, p); W = np.maximum(W, 1e-6)
            out.append(pen * np.minimum(g_fun(kgrid, W, D1, D2) - 0.02, 0))
            if prev is not None: out.append(pen * 100 * np.minimum(W - svi(kgrid, prev)[0], 0))
        return np.concatenate(out)
    w0 = np.interp(0, kq, ivq) ** 2 * T; best = None
    for s0_ in (0.05, 0.15, 0.3):
        f = least_squares(res, [w0 * 0.6, 0.4 * w0 / s0_, -0.2, 0.0, s0_], bounds=([-0.2, 1e-5, -0.95, -0.3, 0.02], [0.5, 1.0, 0.95, 0.3, 0.8]), max_nfev=400, x_scale=[w0, 0.05, 0.5, 0.1, 0.1])
        if best is None or f.cost < best.cost: best = f
    p = best.x; return p, np.sqrt(np.mean((np.sqrt(np.maximum(svi(kq, p)[0], 1e-8) / T) - ivq) ** 2)) * 100


def fit_all(ivs, pen):
    ps, rms, prev = [], [], None
    for d, k, q in zip(DAYS, KQ, ivs):
        p, rm = fit_slice(d / Y, k, q, prev, pen); ps.append(p); rms.append(rm); prev = p
    gm = [g_fun(kgrid, *svi(kgrid, p)).min() for p in ps]; cal = [np.min(svi(kgrid, b_)[0] - svi(kgrid, a_)[0]) for a_, b_ in zip(ps, ps[1:])]
    err = [np.sqrt(np.mean((np.sqrt(np.maximum(svi(k, p)[0], 1e-9) * Y / d) - t) ** 2)) * 100 for d, k, p, t in zip(DAYS, KQ, ps, TRUE)]
    return np.array(ps), np.array(rms), np.array(gm), np.array(cal), np.array(err)


print("    报价由 Heston 模型生成（参数见 [7]），每个期限 9 个行权价，再加标准差 1 个波动率点的噪声。30 组随机报价：")
rng = np.random.default_rng(5); SETS = [[t + 0.01 * rng.standard_normal(9) for t in TRUE] for _ in range(30)]
for tag, pen in [("各期限单独拟合", 0.0), ("加上两条无套利惩罚", 20.0)]:
    o = [fit_all(q, pen) for q in SETS]; bad_g = np.array([x[2].min() < -1e-3 for x in o]); bad_c = np.array([x[3].min() < -1e-4 for x in o])
    print(f"      {tag}：有蝶式套利 {bad_g.sum()} 组，有日历套利 {bad_c.sum()} 组；与报价的均方根误差（点）平均 {np.mean([x[1] for x in o]):.2f}，与真曲线 {np.mean([x[4] for x in o]):.2f}")
ps = o[0][0]; wm = (svi(kgrid, ps[1])[0] + svi(kgrid, ps[2])[0]) / 2; hk = kgrid[1] - kgrid[0]
gi = g_fun(kgrid[1:-1], wm[1:-1], (wm[2:] - wm[:-2]) / (2 * hk), (wm[2:] - 2 * wm[1:-1] + wm[:-2]) / hk ** 2)
print(f"      第 1 组：在 14 天与 30 天之间按总方差取中点，得到 22 天的平值 IV {np.sqrt(wm[50] * Y / 22):.4f}，g 的最小值 {gi.min():.3f}")

# ----------------------------------------------------------------
print("\n[6] 局部波动率：Dupire 公式与来回检验")
kg = np.linspace(-1.2, 1.2, 241); dk = kg[1] - kg[0]


def local_var(T, P=HP):
    """用总方差写的 Dupire 公式：σ_loc² = ∂_T w / g(k)。"""
    dT = 0.02 * T; w = heston_w(kg, T, P); wT = (heston_w(kg, T + dT, P) - heston_w(kg, T - dT, P)) / (2 * dT)
    w1 = np.gradient(w, dk); w2 = np.zeros_like(w); w2[1:-1] = (w[2:] - 2 * w[1:-1] + w[:-2]) / dk ** 2; w2[0], w2[-1] = w2[1], w2[-2]
    return np.clip(wT / g_fun(kg, w, w1, w2), 0.02, 6.0), w


Ts = np.array([1.5, 3, 5, 7, 10, 14, 20, 30, 45, 60, 90, 120, 150, 165, 180, 210]) / Y
LV = np.array([local_var(T)[0] for T in Ts])
W30 = local_var(T30)[1]; iv_h = lambda k: np.interp(k, kg, np.sqrt(W30 / T30))
i0 = [100, 110, 120, 130, 140]
print(f"    k = {kg[i0]}")
print(f"    30 天 IV     = {np.sqrt(W30[i0] / T30)}")
print(f"    30 天局部波动 = {np.sqrt(LV[7][i0])}（平值附近斜率约为 IV 的 {(np.sqrt(LV[7][125]) - np.sqrt(LV[7][115])) / (iv_h(.05) - iv_h(-.05)):.2f} 倍）")


def lv_smile(T0, T1, shift=0.0, n=150):
    """给定局部波动率表，从 T0 时价格恰在 F·e^shift 出发，正向解 ∂_T c = ½σ²(c_kk − c_k)，得到 T1 到期的全部价格。"""
    c = np.maximum(1 - np.exp(kg), 0); ts = T0 + (T1 - T0) * np.linspace(0, 1, n + 1) ** 2
    for t0, t1 in zip(ts[:-1], ts[1:]):
        tm, dt = (t0 + t1) / 2, t1 - t0
        j = np.clip(np.searchsorted(Ts, tm), 1, len(Ts) - 1); u = np.clip((tm - Ts[j - 1]) / (Ts[j] - Ts[j - 1]), 0, 1)
        s2 = np.interp(kg + shift, kg, (1 - u) * LV[j - 1] + u * LV[j])
        ab = np.zeros((3, len(kg)))
        ab[1] = 1 + dt * s2 / dk ** 2
        ab[0, 1:] = (-dt * 0.5 * s2 * (1 / dk ** 2 - 1 / (2 * dk)))[:-1]
        ab[2, :-1] = (-dt * 0.5 * s2 * (1 / dk ** 2 + 1 / (2 * dk)))[1:]
        ab[1, 0] = ab[1, -1] = 1; ab[0, 1] = ab[2, -2] = 0
        rhs = c.copy(); rhs[0], rhs[-1] = 1 - np.exp(kg[0]), 0
        c = solve_banded((1, 1), ab, rhs)
    return total_var(c, kg)


w_lv = lv_smile(0, T30)
print(f"    来回检验：局部波动率模型重新算出的 30 天 IV = {np.sqrt(w_lv[i0] / T30)}")
rng = np.random.default_rng(6)


def heston_paths(n, T, m, P, rng):
    """截断的 Euler 格式：方差为负时按 0 计。"""
    v0, ka, th, xi, rho = P; dt = T / m; x = np.zeros(n); v = np.full(n, v0); iv_ = np.zeros(n)
    for _ in range(m):
        vp = np.maximum(v, 0); z1 = rng.standard_normal(n); z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
        x += -0.5 * vp * dt + np.sqrt(vp * dt) * z1; iv_ += vp * dt; v = v + ka * (th - vp) * dt + xi * np.sqrt(vp * dt) * z2
    return x, np.maximum(v, 0), iv_


x, vT, IVar = heston_paths(300000, T30, 120, HP, rng)
ce = [vT[np.abs(x - k) < 0.01].mean() for k in kg[i0]]
print(f"    局部方差 = {LV[7][i0]}；蒙特卡洛的 E[v_T | S_T=K] = {np.array(ce)}")
Kshow = np.array([50000, 55000, 60000, 66000, 70000.])
for mv in (0.10, -0.10):
    sh = np.log(1 + mv); wl = np.sqrt(lv_smile(0, T30, sh) / T30); kn = np.log(Kshow / F) - sh
    v_new = HP[0] + HP[4] * HP[3] * mv; wh = np.sqrt(heston_w(kg, T30, (v_new,) + HP[1:]) / T30)
    print(f"    价格立刻变 {mv:+.0%}，K={Kshow.astype(int)}：原来 {iv_h(np.log(Kshow / F))}")
    print(f"      局部波动率模型 {np.interp(kn, kg, wl)}，新平值 {np.interp(0, kg, wl):.4f}")
    print(f"      Heston，方差不变 {iv_h(kn)}，新平值 {iv_h(0.):.4f}")
    print(f"      Heston，方差按平均关系变到 {v_new:.2f} {np.interp(kn, kg, wh)}，新平值 {np.interp(0, kg, wh):.4f}")
print("    行权价 60 000 的看涨，用价格 ±10% 的两个价值估 delta：")
def k60(mv, how):
    """价格变 mv 以后，行权价 60 000 的看涨价值。"""
    sh = np.log(1 + mv); v_new = HP[0] + (HP[4] * HP[3] * mv if how == "平均关系" else 0)
    w = np.interp(-sh, kg, lv_smile(0, T30, sh)) if how == "局部波动率" else heston_w(np.array([-sh]), T30, (v_new,) + HP[1:])[0]
    return F * (1 + mv) * call_kw(-sh, w)


for how, nm in [("局部波动率", "局部波动率模型"), ("平均关系", "Heston，方差按平均关系变"), ("不变", "Heston，方差不变")]:
    print(f"      {nm}：{(k60(0.1, how) - k60(-0.1, how)) / (0.2 * F):.3f}")
# 一天里平值 IV 的变化，有多少能由价格变化解释
r6 = np.random.default_rng(61); x1, v1, _ = heston_paths(20000, 1 / Y, 24, HP, r6)
vg = np.linspace(0.05, 1.2, 60); atm_v = np.array([np.sqrt(heston_w(np.array([0.]), T30, (q,) + HP[1:])[0] / T30) for q in vg])
iv1 = np.interp(v1, vg, atm_v); r1 = np.exp(x1) - 1; slope, icpt = np.polyfit(r1, iv1, 1); res = iv1 - icpt - slope * r1
lv1 = [np.sqrt(np.interp(0, kg, lv_smile(0, T30, np.log(1 + q))) / T30) for q in (0.01, -0.01)]
print(f"    模拟一天：平值 IV 对价格变化回归，Heston 里价格涨 1% 时 IV 变 {slope:+.2f} 点，价格只解释 {1 - res.var() / iv1.var():.0%} 的变动，残差标准差 {res.std() * 100:.1f} 点")
print(f"              局部波动率模型里价格涨 1% 时 IV 变 {(lv1[0] - lv1[1]) / 0.02:+.2f} 点，残差是 0（IV 完全由价格决定）")
wf = np.sqrt(lv_smile(150 / Y, 180 / Y) / T30)
shape = lambda f: ((f[100] - f[140]) * 100, ((f[100] + f[140]) / 2 - f[120]) * 100)
s1, s2_ = shape(np.sqrt(W30 / T30)), shape(wf)
print(f"    今天的 30 天微笑：左翼减右翼 {s1[0]:.1f} 点，两翼平均减平值 {s1[1]:.1f} 点（k=±0.2）")
print(f"    局部波动率模型里，150 天后的 30 天微笑：{s2_[0]:.1f} 点，{s2_[1]:.1f} 点")
x5, v5, _ = heston_paths(20000, 150 / Y, 600, HP, r6); q5 = np.quantile(v5[np.abs(x5) < 0.02], [0.1, 0.25, 0.5, 0.75, 0.9])
s5 = [np.sqrt(heston_w(np.array([-.2, 0, .2]), T30, (q,) + HP[1:]) / T30) for q in q5]
print(f"    同一时刻的 Heston 模型（价格回到原处，方差取 10%–90% 分位）：左翼减右翼 {min(a[0] - a[2] for a in s5) * 100:.1f} 到 {max(a[0] - a[2] for a in s5) * 100:.1f} 点")

# ----------------------------------------------------------------
print("\n[7] Heston：特征函数定价的核对，ρ 与 ξ 的作用")
kq = np.array([-0.3, -0.15, 0, 0.15, 0.3]); cc = cf_call(kq, T30, HP)
mc = np.maximum(np.exp(x)[:, None] - np.exp(kq), 0)
print(f"    特征函数 C/F = {cc}")
print(f"    蒙特卡洛 C/F = {mc.mean(0)} ± {1.96 * mc.std(0) / np.sqrt(len(x))}")
print(f"    φ(0) = {heston_cf(np.array([1e-12 + 0j]), T30, HP)[0].real:.6f}，E[S_T]/F = φ(−i) = {heston_cf(np.array([-1j]), T30, HP)[0].real:.6f}（都应为 1）")
P0 = (0.64, 4.0, 0.36, 1e-3, 0.0); avg = 0.36 + (0.64 - 0.36) * (1 - np.exp(-4 * T30)) / (4 * T30)
print(f"    ξ→0 的极限：方差变成确定的，平均方差 {avg:.5f}；Heston 反解 {heston_w(np.array([-.2, 0, .2]), T30, P0) / T30}")
P3 = (0.36, 1.5, 0.36, 2.0, -0.7)


def cf_ode(u, T, P):
    """不用闭式解：直接数值求解 D′ = ½ξ²D² − (κ−iρξu)D − ½(u²+iu)，A′ = κv̄D。"""
    v0, ka, th, xi, rho = P
    f = lambda t, y: [0.5 * xi * xi * y[0] ** 2 - (ka - 1j * rho * xi * u) * y[0] - 0.5 * (u * u + 1j * u), ka * th * y[0]]
    y = solve_ivp(f, (0, T), [0j, 0j], rtol=1e-10, atol=1e-12).y[:, -1]; return np.exp(y[1] + y[0] * v0)


for P_, T_, nm in [(HP, T30, "本章参数、30 天"), (P3, 3.0, "κ=1.5、ξ=2、ρ=−0.7、3 年")]:
    uu = np.array([1.0, 3.0]) - 0.5j
    print(f"    {nm}：u=1−i/2、3−i/2 处，解微分方程 {np.array([cf_ode(x_, T_, P_) for x_ in uu])}")
    print(f"      稳定写法 {heston_cf(uu, T_, P_)}，另一种写法 {heston_cf_bad(uu, T_, P_)}")
    print(f"      平值看涨 C/F：稳定写法 {cf_call(0., T_, P_)[0]:.5f}，另一种写法 {cf_call(0., T_, P_, heston_cf_bad)[0]:.5f}")
print("    30 天内方差碰到 0 的概率（2κv̄ = 2.88）。精确值来自平方 Bessel 过程首次到 0 的时间分布：")
for xi in (1.0, 2.0, 3.0):
    n_, m_ = 20000, 720; dt_ = T30 / m_; v_ = np.full(n_, 0.36); hit = np.zeros(n_, bool)
    for _ in range(m_):
        vp = np.maximum(v_, 0); v_ = v_ + 4 * (0.36 - vp) * dt_ + xi * np.sqrt(vp * dt_) * rng.standard_normal(n_); hit |= v_ <= 0
    nu_ = 1 - 2 * 4 * 0.36 / xi ** 2; s_t = xi ** 2 / 16 * (np.exp(4 * T30) - 1)      # nu_ ≤ 0 就是 Feller 条件成立
    print(f"      ξ={xi:.0f}（ξ²={xi * xi:.0f}）：精确 {gammaincc(nu_, 0.36 / (2 * s_t)) if nu_ > 0 else 0.0:.4f}，离散模拟 {hit.mean():.4f}")
wing = lambda P, T: (lambda s: ((s[0] - s[2]) * 100, ((s[0] + s[2]) / 2 - s[1]) * 100, s[1]))(np.sqrt(heston_w(np.array([-.2, 0, .2]), T, P) / T))
for rho in (-0.6, -0.4, 0.0, 0.4):
    r_ = wing((0.36, 4, 0.36, 2.0, rho), T30); print(f"    ξ=2，ρ={rho:+.1f}：平值 {r_[2]:.4f}，左翼减右翼 {r_[0]:+.1f} 点，两翼平均减平值 {r_[1]:.1f} 点")
for xi in (0.5, 1.0, 2.0, 3.0):
    r_ = wing((0.36, 4, 0.36, xi, 0.0), T30); print(f"    ρ=0，ξ={xi}：平值 {r_[2]:.4f}，两翼平均减平值 {r_[1]:.1f} 点")
for dd in (7, 30, 90, 365):
    r_ = wing(HP, dd / Y); print(f"    本章参数，{dd:>3} 天：平值 {r_[2]:.4f}，左翼减右翼 {r_[0]:.1f} 点，两翼平均减平值 {r_[1]:.1f} 点")
print("    标定不唯一：只给一条 30 天微笑（由本章参数生成），固定 κ，重新估计其余四个参数：")
ks_ = np.linspace(-0.35, 0.35, 15); tgt = np.sqrt(heston_w(ks_, T30) / T30)
for ka in (1.0, 2.0, 4.0, 8.0):
    un = lambda x_: (np.exp(x_[0]), ka, np.exp(x_[1]), np.exp(x_[2]), np.tanh(x_[3]))
    f = least_squares(lambda x_: np.sqrt(heston_w(ks_, T30, un(x_)) / T30) - tgt, [np.log(.36), np.log(.36), np.log(2), -.4], bounds=([-4, -4, -3, -3], [1.5, 1.5, 3, 3]))
    P_ = un(f.x); print(f"      κ={ka:.0f}：v0={P_[0]:.3f}，v̄={P_[2]:.3f}，ξ={P_[3]:.2f}，ρ={P_[4]:+.2f}；30 天均方根误差 {np.sqrt(np.mean(f.fun ** 2)) * 100:.4f} 点；推出的 365 天平值 IV {np.sqrt(heston_w(np.array([0.]), 1.0, P_)[0]):.3f}")

# ----------------------------------------------------------------
print("\n[8] SABR：Hagan 近似、蒙特卡洛核对、低行权价的负密度、β 与 delta")
def hagan(k, T, al, be, rho, nu):
    """Hagan 等（2002）的隐含波动率近似；价格以远期价为单位（F=1），K = e^k。"""
    L = -np.asarray(k, float); Kb = np.exp((1 - be) / 2 * -L)          # (F·K)^{(1−β)/2}
    z = nu / al * Kb * L
    X = np.log((np.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho))
    ratio = np.where(np.abs(z) < 1e-7, 1.0, z / np.where(np.abs(X) < 1e-14, 1.0, X))
    den = Kb * (1 + (1 - be) ** 2 / 24 * L ** 2 + (1 - be) ** 4 / 1920 * L ** 4)
    corr = (1 - be) ** 2 / 24 * al ** 2 / Kb ** 2 + rho * be * nu * al / (4 * Kb) + (2 - 3 * rho ** 2) / 24 * nu ** 2
    return al / den * ratio * (1 + corr * T)


def sabr_mc(kq, T, al, be, rho, nu, n, m, rng):
    """返回 (IV, 价格跌到 0 的比例)。β=1 时只模拟 α，价格在给定 α 路径时是对数正态，用 BS 公式取平均。
    β<1 时用 Euler 格式，碰到 0 就停在 0；价格是鞅（均值为 1），拿它作控制变量减小噪声。"""
    dt = T / m; sq = np.sqrt(dt); K = np.exp(kq); a = np.full(n, al)
    if be == 1:
        I = np.zeros(n)
        for _ in range(m):
            a1 = a * np.exp(nu * sq * rng.standard_normal(n) - nu * nu * dt / 2); I += 0.5 * (a * a + a1 * a1) * dt; a = a1
        x0 = rho * (a - al) / nu - 0.5 * rho ** 2 * I; w = (1 - rho ** 2) * I
        otm = [np.mean(np.exp(x0) * call_kw(k - x0, w) - (0 if k >= 0 else np.exp(x0) - np.exp(k))) for k in kq]
        return np.sqrt(total_var(np.array(otm) + np.where(kq < 0, 1 - K, 0), kq) / T), 0.0
    f = np.ones(n)
    for _ in range(m):
        z = rng.standard_normal(n); z2 = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
        f = np.where(f > 0, np.maximum(f + a * np.maximum(f, 0) ** be * sq * z2, 0), 0); a = a * np.exp(nu * sq * z - nu * nu * dt / 2)
    price_ = []
    for k, K_ in zip(kq, K):
        y = np.maximum(K_ - f, 0) if k < 0 else np.maximum(f - K_, 0); c = np.cov(y, f)
        price_.append(np.mean(y - c[0, 1] / c[1, 1] * (f - 1)) + (1 - K_ if k < 0 else 0))
    return np.sqrt(total_var(np.array(price_), kq) / T), np.mean(f <= 0)


rng = np.random.default_rng(8); kq = np.array([-0.4, -0.2, 0, 0.2, 0.4])
for T, nu in [(T30, 1.0), (T30, 2.0), (180 / Y, 1.5), (1.0, 1.5)]:
    iv_mc, _ = sabr_mc(kq, T, 0.6, 1.0, -0.2, nu, 200000, 150, rng); hv = hagan(kq, T, 0.6, 1.0, -0.2, nu)
    print(f"    β=1，{T * Y:.0f} 天，ν={nu}（ν²T={nu * nu * T:.2f}）：Hagan {hv}，蒙特卡洛 {iv_mc}，最大差 {np.max(np.abs(hv - iv_mc)) * 100:.1f} 点")


def hagan_density(k, T, pr, h=2e-4):
    wf = lambda q: hagan(q, T, *pr) ** 2 * T
    w = wf(k); d1, d2 = (wf(k + h) - wf(k - h)) / (2 * h), (wf(k + h) - 2 * w + wf(k - h)) / h ** 2
    g = g_fun(k, w, d1, d2); return g, log_density(k, w, g)


kl = np.linspace(-5, 0, 5001)
for days_, be, nu in [(30, 0.5, 2.0), (180, 0.5, 1.5), (365, 0.5, 1.0), (365, 1.0, 1.5)]:
    g, p = hagan_density(kl, days_ / Y, (0.6, be, -0.2, nu)); bad = kl[g < 0]
    _, zero = sabr_mc(np.array([0.0]), days_ / Y, 0.6, be, -0.2, nu, 100000, 200, rng)
    wh_ = lambda q: hagan(q, days_ / Y, 0.6, be, -0.2, nu) ** 2 * days_ / Y; steep = lambda q: -(wh_(q + 1e-4) - wh_(q - 1e-4)) / 2e-4
    print(f"    β={be}，{days_} 天，ν={nu}：" + (f"K/F < {np.exp(bad.max()):.3f} 时密度为负" if len(bad) else "没有负密度") + f"；蒙特卡洛里价格跌到 0 的比例 {zero:.4f}；总方差的斜率 k=−1、−2、−5 处：{np.array([steep(q) for q in (-1., -2., -5.)]).round(2)}")
kf = np.linspace(-0.35, 0.35, 15); target = iv30(kf)
def sabr_delta(al, be, rho, nu, follow, h=0.01):
    """平值看涨的 delta。价格从 1 变到 s；follow=True 时 α 按平均关系 ρν·dF/F^β 跟着变（Bartlett, 2006）。"""
    v = []
    for s in (1 + h, 1 - h):
        a_new = (al + (rho * nu * (s - 1) if follow else 0)) * s ** (be - 1)      # 换算成以新远期价为单位
        v.append(s * call_kw(np.log(1 / s), hagan(np.log(1 / s), T30, a_new, be, rho, nu) ** 2 * T30))
    return (v[0] - v[1]) / (2 * h)


print("    用三个不同的 β 拟合同一条 30 天微笑（α、ρ、ν 重新估计）：")
for be in (0.0, 0.5, 1.0):
    f = least_squares(lambda x: hagan(kf, T30, np.exp(x[0]), be, np.tanh(x[1]), np.exp(x[2])) - target, [np.log(.6), 0, .5]); al, rho, nu = np.exp(f.x[0]), np.tanh(f.x[1]), np.exp(f.x[2])
    print(f"      β={be}：α={al:.3f}，ρ={rho:+.3f}，ν={nu:.3f}，均方根误差 {np.sqrt(np.mean(f.fun ** 2)) * 100:.2f} 点；平值看涨的 delta：α 不动 {sabr_delta(al, be, rho, nu, False):.4f}，α 跟着动 {sabr_delta(al, be, rho, nu, True):.4f}")

# ----------------------------------------------------------------
print("\n[9] delta 对冲损益的积分式：逐条路径核对")
gm = phi(np.sqrt(0.36 * T30) / 2) / (F * np.sqrt(0.36 * T30)); half = 0.5 * gm * F * F
print(f"    单日算例：平值看涨 gamma={gm:.4e}，½ΓS²={half:.0f}；按 60% 每天付出 {half * 0.36 / Y:.2f}")
for mv in (0.01, 0.0314, 0.05): print(f"      当天变动 {mv:.2%}：得到 {half * mv * mv:.1f}，净 {half * mv * mv - half * 0.36 / Y:+.1f}")
rng = np.random.default_rng(9)
n, m = 4000, 30 * 144; dt = T30 / m; si, sr = 0.60, 0.75; K = F
hedges = (0.60, 0.675, 0.75); S = np.full(n, F); pnl = {h: np.zeros(n) for h in hedges}; integ = {h: np.zeros(n) for h in hedges}
bs_atm = lambda s: F * call_kw(0.0, s * s * T30)
for i in range(m):
    tau = T30 - i * dt; z = rng.standard_normal(n); Sn = S * np.exp(-0.5 * sr ** 2 * dt + sr * np.sqrt(dt) * z)
    for h in hedges:
        sq = h * np.sqrt(tau); d1 = np.log(S / K) / sq + sq / 2
        pnl[h] -= ndtr(d1) * (Sn - S); integ[h] += 0.5 * phi(d1) / (S * sq) * S * S * (sr ** 2 - h ** 2) * dt
    S = Sn
pay = np.maximum(S - K, 0)
print(f"    买入 30 天平值看涨，付 BS(60%) = {bs_atm(si):.2f}；价格按 75% 波动、没有漂移，每 10 分钟对冲一次；BS(75%) − BS(60%) = {bs_atm(sr) - bs_atm(si):.2f}")
for h in hedges:
    tot = pay + pnl[h] - bs_atm(si); th = bs_atm(h) - bs_atm(si) + integ[h]
    print(f"    用 {h:.1%} 算 delta：平均损益 {tot.mean():.0f}，标准差 {tot.std():.0f}，最小 {tot.min():.0f}，最大 {tot.max():.0f}；与公式逐条之差的均方根 {np.sqrt(np.mean((tot - th) ** 2)):.0f}")
tot = pay + pnl[0.60] - bs_atm(si)
for lo_, hi_ in [(0, 45000), (45000, 55000), (55000, 65000), (65000, 75000), (75000, 1e9)]:
    s = (S >= lo_) & (S < hi_); print(f"      用隐含对冲，到期价在 {lo_ / 1000:.0f}–{hi_ / 1000 if hi_ < 1e8 else float('inf'):.0f} 千：占 {s.mean():.3f}，平均损益 {tot[s].mean():.0f}")

# ----------------------------------------------------------------
print("\n[10] 四种波动率交易：同一条微笑，F=60 000")
def price(kind, K, S, T, sig):
    c = S * call_kw(np.log(K / S), np.maximum(sig, 1e-4) ** 2 * np.maximum(T, 1e-9)); return c if kind == "C" else c - (S - K)


def smile_iv(K, S, leg_T):
    return (iv30 if leg_T < 0.1 else iv60)(np.log(K / S))      # 「同一个 k 的 IV 不变」


TR = {"买入跨式": [("C", 60000, T30, 1), ("P", 60000, T30, 1)],
      "买入宽跨式": [("P", 54000, T30, 1), ("C", 68500, T30, 1)],
      "买入风险反转": [("C", 68500, T30, 1), ("P", 54000, T30, -1)],
      "买入日历价差": [("C", 60000, T60, 1), ("C", 60000, T30, -1)]}


def value(legs, S, d, bump=lambda T: 0.0, skew=0.0):
    v = 0.0
    for kd, K, T, q in legs:
        v += q * price(kd, K, S, T - d / Y, smile_iv(K, S, T) + bump(T) + skew * np.log(K / S))
    return v


def greeks(legs):
    out = np.zeros(6)
    for kd, K, T, q in legs:
        s = smile_iv(K, F, T); sq = s * np.sqrt(T); d1 = np.log(F / K) / sq + sq / 2; d2 = d1 - sq; ve = F * phi(d1) * np.sqrt(T)
        out += q * np.array([ndtr(d1) - (kd == "P"), phi(d1) / (F * sq) * 1000, ve / 100, -0.5 * s * F * phi(d1) / np.sqrt(T) / Y, -phi(d1) * d2 / s * F * 0.01 / 100, ve * d1 * d2 / s / 1e4])
    return out


print("    60 天平值 IV = %.4f；30 到 60 天的远期波动率 = %.4f" % (iv60(0.0), np.sqrt((svi(0., BASE60)[0] - svi(0., BASE)[0]) / T30)))
print("    vanna：价格每涨 1%，vega 变多少；volga：IV 每涨 1 点，vega 变多少（vega 的单位都是 USD/点）")
for nm, legs in TR.items():
    gk = greeks(legs)
    print(f"    {nm}：成本 {value(legs, F, 0):.0f}；delta {gk[0]:+.3f}，gamma {gk[1]:+.4f}/千，vega {gk[2]:+.1f}/点，theta {gk[3]:+.1f}/天，vanna {gk[4]:+.2f}，volga {gk[5]:+.3f}")
print("    10 天后重新估值的盈亏：价格不动｜+15%｜−15%｜价格不动、IV 全部 +10 点｜近月 +10 点、远月 +3 点")
for nm, legs in TR.items():
    v0_ = value(legs, F, 0); f10 = lambda T: 0.10; tilt = lambda T: 0.10 if T < 0.1 else 0.03
    print(f"      {nm}：" + "｜".join(f"{x:+.0f}" for x in [value(legs, F, 10) - v0_, value(legs, F * 1.15, 10) - v0_, value(legs, F * 0.85, 10) - v0_, value(legs, F, 10, f10) - v0_, value(legs, F, 10, tilt) - v0_]))
legs = TR["买入风险反转"]; d0 = greeks(legs)[0]
v0_ = value(legs, F, 0); rp = lambda S, sk: value(legs, S, 0, skew=sk) - v0_ - d0 * (S - F)
print(f"    风险反转 + 卖空 {d0:.3f} BTC：右翼相对左翼抬高（IV 加 0.1·k）时 {rp(F, 0.1):+.0f}；价格立刻 −20% 时 {rp(F * .8, 0):+.0f}，+20% 时 {rp(F * 1.2, 0):+.0f}")
sd = value(TR["买入跨式"], F, 0); print(f"    跨式盈亏平衡：{F - sd:.0f} 与 {F + sd:.0f}，即 ±{sd / F:.2%}；日内盈亏平衡 {iv30(0.) / np.sqrt(Y):.2%}")

# ----------------------------------------------------------------
print("\n[11] 用期权带复制方差互换")
def otm_price(K, w_fun=lambda k: svi(k, BASE)[0]):
    k = np.log(K / F); c = F * call_kw(k, w_fun(k)); return np.where(K < F, c - (F - K), c)


def strip(K, w_fun=lambda k: svi(k, BASE)[0]):
    dK = np.empty_like(K); dK[1:-1] = (K[2:] - K[:-2]) / 2; dK[0], dK[-1] = K[1] - K[0], K[-1] - K[-2]
    c = 2 / T30 * dK / K ** 2 * otm_price(K, w_fun); return c.sum(), c


flat60 = lambda k: 0 * k + 0.36 * T30
print(f"    IV 处处 60%，密集的期权带：{np.sqrt(strip(np.arange(1000., 600001, 20), flat60)[0]):.4f}（应为 0.6）")
full = strip(np.arange(1000., 1200001, 20))[0]
print(f"    30 天微笑，密集的期权带：方差 {full:.5f}，波动率 {np.sqrt(full):.4f}；平值 IV 只有 {iv30(0.):.4f}")
K5 = np.array([40000, 50000, 60000, 70000, 80000.]); tot5, c5 = strip(K5)
print(f"    五个行权价 {K5.astype(int)}：虚值期权价 {otm_price(K5).round(2)}")
print(f"      各项贡献 {c5.round(5)}，合计 {tot5:.5f}，开根号 {np.sqrt(tot5):.4f}")
for lo_, hi_, st in [(40000, 80000, 20), (40000, 80000, 5000), (40000, 80000, 2500), (40000, 80000, 1000), (50000, 70000, 1000), (30000, 120000, 1000), (20000, 200000, 1000)]:
    print(f"    行权价 {lo_ / 1000:.0f}–{hi_ / 1000:.0f} 千，间隔 {st:>5}：{np.sqrt(strip(np.arange(lo_, hi_ + 1., st))[0]):.4f}")
print("    跳跃：一次对数跳幅 J，已实现方差多 J²，期权带只复制 2(e^J − 1 − J)")
for J in (-0.3, -0.1, 0.1, 0.3): print(f"      J={J:+.1f}：{J * J:.5f} 对 {2 * (np.exp(J) - 1 - J):.5f}，差 {J * J - 2 * (np.exp(J) - 1 - J):+.5f}（−J³/3 = {-J ** 3 / 3:+.5f}）")
rng = np.random.default_rng(11); sg, lam_, mj, dj = 0.45, 5.0, -0.10, 0.12
n, m = 200000, 120; dt = T30 / m; xT = np.zeros(n); RVs = np.zeros(n); kb = np.exp(mj + dj ** 2 / 2) - 1
for _ in range(m):
    nj = rng.poisson(lam_ * dt, n); r_ = (-0.5 * sg ** 2 - lam_ * kb) * dt + sg * np.sqrt(dt) * rng.standard_normal(n) + nj * mj + np.sqrt(nj) * dj * rng.standard_normal(n)
    xT += r_; RVs += r_ * r_
sv = sg ** 2 + 2 * lam_ * (kb - mj); ev = sg ** 2 + lam_ * (mj ** 2 + dj ** 2)
print(f"    Merton 模型（每年平均跳 5 次，平均 −10%）：期权带 {np.sqrt(sv):.4f}（模拟 {np.sqrt(2 * np.mean(np.exp(xT) - 1 - xT) / T30):.4f}），平均已实现方差开根号 {np.sqrt(ev):.4f}（模拟 {np.sqrt(RVs.mean() / T30):.4f}）")
print("    方差互换与波动率互换：行权价 60%，每个波动率点 1 000 USD")
for rv in (0.3, 0.5, 0.6, 0.8, 1.2, 1.6):
    print(f"      已实现 {rv:.0%}：方差互换多头 {(rv ** 2 - 0.36) / (2 * 0.6) * 100 * 1000:+10.0f}，波动率互换多头 {(rv - 0.6) * 100 * 1000:+10.0f}")
_, _, IV30 = heston_paths(200000, T30, 120, HP, rng); RV = IV30 / T30
print(f"    Heston（本章参数）：√E[RV] = {np.sqrt(RV.mean()):.4f}，E[√RV] = {np.sqrt(RV).mean():.4f}，近似 √E − Var/(8E^1.5) = {np.sqrt(RV.mean()) - RV.var() / (8 * RV.mean() ** 1.5):.4f}；期权带 {np.sqrt(2 * np.mean(np.exp(x) - 1 - x) / T30):.4f}")
wA, wB = 0.62 ** 2 * 23 / Y, 0.60 ** 2 * 37 / Y; u = (37 - 30) / (37 - 23)
print(f"    30 天指数：23 天 62%、37 天 60%，按总方差插值 → {np.sqrt((u * wA + (1 - u) * wB) / T30):.4f}")

# ----------------------------------------------------------------
print("\n[12] 做空方差的仓位：收益看着稳，尾部很大")
rng = np.random.default_rng(12)
def short_var_months(n, months, rng, lam=1 / 3, mj=-0.25, dj=0.10, prem=0.05, ka=4.0, th=0.36, xi=1.0):
    """每月卖一张 30 天方差互换。返回每 1 元「最大收益额」N·K_var 的收益 1 − RV/K_var。"""
    dt = 1 / Y; v = rng.gamma(2 * ka * th / xi ** 2, xi ** 2 / 2 / ka, n); R = np.empty((n, months))
    for j in range(months):
        e = th + (np.maximum(v, 0) - th) * (1 - np.exp(-ka * T30)) / (ka * T30) + lam * (mj ** 2 + dj ** 2)
        Kv = (np.sqrt(e) + prem) ** 2; rv = np.zeros(n)
        for _ in range(30):
            vp = np.maximum(v, 1e-6); z = rng.standard_normal(n); nj = rng.poisson(lam * dt, n)
            r_ = np.sqrt(vp * dt) * z + nj * mj + np.sqrt(nj) * dj * rng.standard_normal(n)
            rv += r_ * r_; v = vp + ka * (th - vp) * dt + xi * np.sqrt(vp * dt) * (-0.3 * z + np.sqrt(0.91) * rng.standard_normal(n))
        R[:, j] = 1 - rv * Y / 30 / Kv
    return R


R = short_var_months(20000, 60, rng); r_ = R.ravel(); q1 = np.sort(r_)[:len(r_) // 100]
print(f"    每月收益（占最大收益额 N·K_var）：均值 {r_.mean():+.3f}，中位数 {np.median(r_):+.3f}，标准差 {r_.std():.3f}，胜率 {np.mean(r_ > 0):.3f}，偏度 {np.mean((r_ - r_.mean()) ** 3) / r_.std() ** 3:.1f}，最差 1% 的平均 {q1.mean():.2f}，年化夏普 {r_.mean() / r_.std() * np.sqrt(12):.2f}")
h24 = R[:, :24]; calm = (h24 > -1.5).all(1); sr24 = h24.mean(1) / h24.std(1, ddof=1) * np.sqrt(12); kel = h24.mean(1) / h24.var(1, ddof=1)
print(f"    只看 24 个月：{calm.mean():.1%} 的历史里没有出现亏损超过 1.5 的月份；这些历史的夏普中位数 {np.median(sr24[calm]):.2f}，按均值/方差算出的仓位中位数 {np.median(kel[calm]):.2f}")
print(f"      出现过的历史：夏普中位数 {np.median(sr24[~calm]):.2f}")
fs = np.linspace(0.005, 0.185, 37); RC = np.maximum(R, 1 - 6.25); gs = [np.log1p(f * RC).mean() * 12 for f in fs]
print(f"    给亏损设 2.5 倍波动率的上限后，每 1 元最大收益额最多亏 5.25：对数增长最大的仓位约 f={fs[int(np.argmax(gs))]:.3f}，年化对数增长 {max(gs):+.3f}；f ≥ {1 / 5.25:.3f} 时一个月就可能归零")
f_ = 0.20 / 5.25; A_ = f_ * 1e6
print(f"    算例：权益 1 000 000，最坏一个月只肯亏 20%：f = 0.20/5.25 = {f_:.4f}，每月的最大收益额 {A_:.0f}；K_var=65%² 时每个波动率点 {2 * A_ / 65:.0f} USD，平均每月赚 {RC.mean() * A_:.0f}（{RC.mean() * f_:.2%}）")
print("    仓位 f = 每月的最大收益额 / 权益，持续 60 个月：")
for cap in (None, 6.25):
    RR_ = R if cap is None else np.maximum(R, 1 - cap)
    for f in (0.03, 0.05, 0.08, 0.12, 0.18, 0.30, 0.60):
        w_ = 1 + f * RR_; ok = (w_ > 0).all(1); W = np.where(ok, np.prod(np.maximum(w_, 0), 1), 0.0)
        gr = "−∞" if (~ok).any() else f"{np.log(w_).mean() * 12:+.3f}"
        print(f"      {'无上限' if cap is None else '上限 2.5 倍'} f={f:.2f}：年化对数增长 {gr:>6}，期末财富中位数 {np.median(W):6.2f}，爆仓 {np.mean(~ok):.4f}，亏掉一半以上 {np.mean(W < 0.5):.3f}")

# ----------------------------------------------------------------
print("\n[13] 币本位期权的 delta")
for K in (54000, 60000, 68500):
    s = iv30(np.log(K / F)); c = price("C", K, F, T30, s); sq = s * np.sqrt(T30); d = ndtr(np.log(F / K) / sq + sq / 2)
    e = 1.0; fd = ((price("C", K, F + e, T30, s) / (F + e)) - (price("C", K, F - e, T30, s) / (F - e))) / (2 * e) * F
    print(f"    K={K} 看涨：BS delta {d:.4f}，权利金 {c / F:.4f} BTC，币本位 delta = {d - c / F:.4f}（差分 {fd:.4f}）")
