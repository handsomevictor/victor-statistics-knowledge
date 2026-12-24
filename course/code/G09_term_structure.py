"""G09 利率与期限结构：贴现因子 / 零息利率 / 远期利率 / 平价利率、自举法与远期的噪声放大、
Nelson–Siegel（载荷、轮廓最小二乘、加权）、PCA 看曲线变动、Vasicek 与 CIR（仿射债券价格：闭式 vs 常微分方程 vs 蒙特卡洛）、
久期与凸性（近似误差、久期对冲 vs 两因子对冲）、DeFi 利用率曲线的凸性与期限利率、「无风险利率」候选的风险、
组合：资金费率 OU（D03）→ 期货基差曲线（D02）→ 估计偏差与期限溢价。

只用 numpy / scipy / scikit-learn。全部数据由模拟生成，参数只取量级，不代表任何真实市场或某一天的行情。
约定：时间以年为单位（加密部分以天为单位时会注明），利率为连续复利年化，除非特别说明。
"""
import time
import numpy as np
from scipy import integrate, optimize, stats
from sklearn.decomposition import PCA

np.set_printoptions(precision=4, suppress=True)
T0 = time.time()


def ns_load(tau, lam):
    """Nelson–Siegel 载荷矩阵 [1, (1−e^{−x})/x, (1−e^{−x})/x − e^{−x}]，x = τ/λ（λ 为时间尺度，单位与 τ 相同）。"""
    tau = np.atleast_1d(np.asarray(tau, float))
    x = tau / lam
    l1 = np.where(x > 1e-8, -np.expm1(-x) / np.maximum(x, 1e-300), 1 - x / 2)
    return np.column_stack([np.ones_like(x), l1, l1 - np.exp(-x)])


def ns_yield(tau, b, lam):
    return ns_load(tau, lam) @ np.asarray(b)


def ns_fwd(tau, b, lam):
    x = np.asarray(tau, float) / lam
    return b[0] + b[1] * np.exp(-x) + b[2] * x * np.exp(-x)


def ns_fit(tau, y, w=None, lams=np.geomspace(0.01, 3.0, 160)):
    """轮廓最小二乘：对每个 λ 做（加权）线性最小二乘，取残差平方和最小的 λ。返回 (β, λ, 轮廓)。"""
    w = np.ones_like(y) if w is None else w
    sw = np.sqrt(w)
    best, prof = None, []
    for lam in lams:
        X = ns_load(tau, lam)
        b, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        sse = np.sum(w * (y - X @ b) ** 2)
        prof.append(sse)
        if best is None or sse < best[0]:
            best = (sse, b, lam)
    return best[1], best[2], np.array(prof)


# ---------------------------------------------------------------
print("[1] 曲线的四种表示（算例 1）")
T = np.array([1.0, 2.0, 3.0])
z = np.array([0.04, 0.05, 0.055])
P = np.exp(-z * T)
f1 = -np.diff(np.log(np.r_[1.0, P]))            # 1 年期远期 f(T−1, T)
par = np.array([(1 - P[k]) / P[: k + 1].sum() for k in range(3)])
print(f"    零息利率 z = {z}（连续复利）")
A6 = lambda a: "[" + ", ".join(f"{v:.6f}" for v in a) + "]"
print(f"    贴现因子 P(T) = e^(−zT) = {A6(P)}")
print(f"    1 年远期 f(0,1), f(1,2), f(2,3) = {A6(f1)}  （= T·z(T) 之差）")
print(f"    年付息平价利率 c(T) = (1−P(T)) / ΣP = {A6(par)}")
print(f"    检查：3 年平价债券价格 = c·ΣP + P(3) = {par[2] * P.sum() + P[2]:.10f}")
print(f"    3 年零息利率换算：年复利 {np.exp(z[2]) - 1:.6f}，半年复利 {2 * (np.exp(z[2] / 2) - 1):.6f}，连续 {z[2]}")
b_ns, lam_ns = np.array([0.06, -0.03, 0.02]), 1.0
for tau in [0.5, 2.0, 10.0]:
    avg = integrate.quad(lambda s: ns_fwd(s, b_ns, lam_ns), 0, tau)[0] / tau
    print(f"    NS 曲线 τ={tau:>4}：零息 {ns_yield(tau, b_ns, lam_ns)[0]:.8f}，瞬时远期的平均 (1/τ)∫f = {avg:.8f}")

# ---------------------------------------------------------------
print("\n[2] 自举法（算例 2）与远期的噪声放大")
parq = np.array([0.04, 0.045, 0.05, 0.0525, 0.055])
Pb = []
for c in parq:
    Pb.append((1 - c * sum(Pb)) / (1 + c))
Pb = np.array(Pb)
Tb = np.arange(1, 6.0)
zb = -np.log(Pb) / Tb
fb = -np.diff(np.log(np.r_[1.0, Pb]))
print(f"    平价利率（年付息）{parq}")
print(f"    自举贴现因子 {A6(Pb)}")
print(f"    零息利率（连续） {A6(zb)}")
print(f"    1 年远期        {A6(fb)}")
print(f"    重新定价误差 max|c·ΣP + P_n − 1| = {max(abs(parq[k] * Pb[: k + 1].sum() + Pb[k] - 1) for k in range(5)):.2e}")
rng = np.random.default_rng(2)
s = 0.0002                                     # 零息利率报价噪声 2bp
for name, grid in [("年度网格 1..10", np.arange(1, 11.0)), ("季度网格 0.25..10", np.arange(1, 41) / 4)]:
    eps = s * rng.standard_normal((20000, len(grid)))
    Tz = grid * eps                               # T·z 的误差
    fe = np.diff(np.c_[np.zeros(20000), Tz], axis=1) / np.diff(np.r_[0.0, grid])
    th = s * np.sqrt(grid ** 2 + np.r_[0.0, grid[:-1]] ** 2) / np.diff(np.r_[0.0, grid])
    print(f"    {name}：零息误差 sd 2.0bp；最后一段远期误差 sd 模拟 {fe[:, -1].std() * 1e4:.1f}bp，公式 {th[-1] * 1e4:.1f}bp")

# ---------------------------------------------------------------
print("\n[3] Nelson–Siegel：算例 3、曲率载荷的峰值、轮廓拟合与加权")
for tau in [0.5, 2.0]:
    L = ns_load(tau, 1.0)[0]
    print(f"    算例 3 τ={tau}：载荷 {A6(L)}，零息 {L @ b_ns:.6f}，瞬时远期 {ns_fwd(tau, b_ns, 1.0):.6f}")
xm = optimize.minimize_scalar(lambda x: -ns_load(x, 1.0)[0, 2], bounds=(0.1, 10), method="bounded").x
print(f"    曲率载荷在 x = τ/λ = {xm:.4f} 处最大，峰值 {ns_load(xm, 1.0)[0, 2]:.4f}")
print(f"    Diebold–Li 的衰减率 0.0609/月 ⇒ λ = {1 / 0.0609 / 12:.3f} 年，曲率峰值在 {xm / 0.0609:.1f} 个月")
days = np.array([7, 14, 30, 60, 91, 182, 273, 365.0])
tau_c = days / 365
b_true, lam_true = np.array([0.07, 0.05, -0.04]), 0.12
y_true = ns_yield(tau_c, b_true, lam_true)
print(f"    模拟的加密基差曲线（年化，连续）：{(y_true * 100).round(3)} %")
X0 = ns_load(tau_c, lam_true)
bh, lh, _ = ns_fit(tau_c, y_true)
print(f"    无噪声时轮廓拟合：β = {bh.round(5)}，λ = {lh:.4f}（真值 {b_true}, {lam_true}）")
fine = np.linspace(7, 365, 200) / 365
yf_true = ns_yield(fine, b_true, lam_true)
for delta_bp in [0.5, 1.0, 3.0]:
    err = {"OLS": [], "WLS": []}
    b0e = {"OLS": [], "WLS": []}
    for rep in range(150):
        yo = y_true + delta_bp * 1e-4 / tau_c * rng.standard_normal(len(tau_c))
        for nm, w in [("OLS", None), ("WLS", tau_c ** 2)]:
            b_, l_, _ = ns_fit(tau_c, yo, w, lams=np.geomspace(0.02, 1.5, 50))
            err[nm].append(np.sqrt(np.mean((ns_yield(fine, b_, l_) - yf_true) ** 2)))
            b0e[nm].append(b_[0] - b_true[0])
    print(f"    δ={delta_bp}bp：曲线 RMSE 中位数 OLS {np.median(err['OLS']) * 1e4:.1f}bp，"
          f"WLS(w=τ²) {np.median(err['WLS']) * 1e4:.1f}bp；β0 误差 sd OLS {np.std(b0e['OLS']) * 1e4:.0f}bp，WLS {np.std(b0e['WLS']) * 1e4:.0f}bp")
yo = y_true + 1e-4 / tau_c * np.random.default_rng(31).standard_normal(len(tau_c))
bw_, lw_, _ = ns_fit(tau_c, yo, tau_c ** 2)
res = optimize.least_squares(lambda p: (ns_yield(tau_c, p[:3], p[3]) - yo) * tau_c, x0=[0.05, 0.0, 0.0, 0.3],
                             bounds=([-1, -1, -1, 0.005], [1, 1, 1, 5]))
print(f"    同一组数据：轮廓 WLS β={bw_.round(4)}, λ={lw_:.4f}；scipy least_squares β={res.x[:3].round(4)}, λ={res.x[3]:.4f}")
for lam in [0.02, 0.12, 0.5, 3.0]:
    print(f"    λ={lam:<5}：设计矩阵条件数 {np.linalg.cond(ns_load(tau_c, lam)):.1f}")

# ---------------------------------------------------------------
print("\n[4] PCA 看曲线变动（B09 / A16 回顾）")
mats = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10.0])
Lm = ns_load(mats, 1.5)
fsd = np.array([6.0, 4.0, 5.0]) * 1e-4          # 水平 / 斜率 / 曲率的日变动 sd（量级假设）
n = 1500
dB = rng.standard_normal((n, 3)) * fsd
dY = dB @ Lm.T + 0.5e-4 * rng.standard_normal((n, len(mats)))
C = np.cov(dY, rowvar=False)
ev, V = np.linalg.eigh(C)
ev, V = ev[::-1], V[:, ::-1]
V = V * np.sign(V[-1])                         # 符号约定：长端为正
share = ev / ev.sum()
print(f"    日变动：前 6 个主成分解释比例 {share[:6].round(4)}，前 3 个合计 {share[:3].sum():.4f}")
sk = PCA(3).fit(dY)
print(f"    scikit-learn PCA 解释比例 {sk.explained_variance_ratio_.round(4)}（与手写 eigh 一致）")
sc = [int(np.sum(np.diff(np.sign(V[:, k])) != 0)) for k in range(3)]
print(f"    前 3 个载荷的变号次数 {sc}（水平 0、斜率 1、曲率 2）")
Q, _ = np.linalg.qr(V[:, :3])
proj = [np.linalg.norm(Q.T @ Lm[:, j]) / np.linalg.norm(Lm[:, j]) for j in range(3)]
print(f"    NS 载荷在前 3 个主成分空间内的投影比例 {np.round(proj, 4)}")
Bl = np.zeros((n, 3))
phi = np.array([0.998, 0.99, 0.98])
for t in range(1, n):
    Bl[t] = phi * Bl[t - 1] + dB[t]
Yl = np.array([0.04, -0.01, 0.01]) + Bl
lev = Yl @ Lm.T + 0.5e-4 * rng.standard_normal((n, len(mats)))
el = np.linalg.eigvalsh(np.cov(lev, rowvar=False))[::-1]
print(f"    水平（持续性 φ = {phi}）：前 3 个成分解释比例 {(el / el.sum())[:3].round(4)}")

# ---------------------------------------------------------------
print("\n[5] 短利率模型：Vasicek 与 CIR")


def vas_AB(tau, k, th, sg):
    B = -np.expm1(-k * tau) / k
    A = (th - sg ** 2 / (2 * k ** 2)) * (B - tau) - sg ** 2 * B ** 2 / (4 * k)
    return A, B


def cir_AB(tau, k, th, sg):
    g = np.sqrt(k * k + 2 * sg * sg)
    e = np.expm1(g * tau)
    den = (g + k) * e + 2 * g
    B = 2 * e / den
    A = 2 * k * th / sg ** 2 * (np.log(2 * g) + (k + g) * tau / 2 - np.log(den))
    return A, B


def riccati(tau, k, th, sg, model):
    def rhs(t, v):
        A, B = v
        if model == "vas":
            return [-k * th * B + 0.5 * sg ** 2 * B ** 2, 1 - k * B]
        return [-k * th * B, 1 - k * B - 0.5 * sg ** 2 * B ** 2]
    sol = integrate.solve_ivp(rhs, [0, tau], [0.0, 0.0], rtol=1e-11, atol=1e-13)
    return sol.y[0, -1], sol.y[1, -1]


k, th, sg, r0, tau = 0.5, 0.05, 0.01, 0.03, 2.0
A, B = vas_AB(tau, k, th, sg)
Pv = np.exp(A - B * r0)
print(f"    算例 4（Vasicek κ={k}, θ={th}, σ={sg}, r0={r0}, τ={tau}）：B={B:.6f}，A={A:.6f}，P={Pv:.6f}，收益率 {-np.log(Pv) / tau:.6f}")
Ao, Bo = riccati(tau, k, th, sg, "vas")
print(f"    Riccati 常微分方程数值解：A={Ao:.8f}，B={Bo:.8f}")
m_int = th * tau + (r0 - th) * B
v_int = sg ** 2 / k ** 2 * (tau - B - k * B ** 2 / 2)
print(f"    ∫r 的均值 {m_int:.6f}、方差 {v_int:.3e}；exp(−均值 + 方差/2) = {np.exp(-m_int + v_int / 2):.6f}")
npth, dt = 20000, 1 / 250
steps = int(tau / dt)
ph, sd_step = np.exp(-k * dt), sg * np.sqrt((1 - np.exp(-2 * k * dt)) / (2 * k))
r = np.full(npth, r0)
I = np.zeros(npth)
for _ in range(steps):
    rn = th + (r - th) * ph + sd_step * rng.standard_normal(npth)
    I += 0.5 * (r + rn) * dt
    r = rn
D = np.exp(-I)
print(f"    蒙特卡洛（{npth} 条路径，精确 OU 转移 + 梯形积分）：P = {D.mean():.6f} ± {D.std() / np.sqrt(npth):.6f}；Var(∫r) = {I.var():.3e}")
print(f"    长端极限 y∞ = θ − σ²/(2κ²) = {th - sg ** 2 / (2 * k ** 2):.6f}；τ=200 时的收益率 {-(vas_AB(200, k, th, sg)[0] - vas_AB(200, k, th, sg)[1] * r0) / 200:.6f}")
kc, thc, sc_ = 1.0, 0.05, 0.03
print(f"    Vasicek（κ={kc}, θ={thc}, σ={sc_}）平稳分布 N(θ, σ²/2κ)：P(r<0) = Φ(−θ/sd∞) = {stats.norm.cdf(-thc / (sc_ / np.sqrt(2 * kc))):.4%}")
sgc = sc_ / np.sqrt(thc)
print(f"    匹配 θ 处瞬时波动的 CIR：σ = σ_V/√θ = {sgc:.4f}；Feller 2κθ = {2 * kc * thc:.3f} vs σ² = {sgc ** 2:.4f}")
for sg_test in [sgc, 0.45]:
    rr = np.full(4000, thc)
    hit = np.zeros(4000, bool)
    for _ in range(5 * 1000):
        rp = np.maximum(rr, 0)
        rr = rr + kc * (thc - rp) * 1e-3 + sg_test * np.sqrt(rp * 1e-3) * rng.standard_normal(4000)
        hit |= rr <= 1e-5
    print(f"    CIR σ={sg_test:.3f}（Feller {'满足' if 2 * kc * thc >= sg_test ** 2 else '不满足'}）：5 年内触及 0 的路径比例 {hit.mean():.3f}（全截断 Euler，dt = 1/1000）")
k2, th2, sg2, r02 = 0.5, 0.05, 0.1, 0.03
Ac, Bc = cir_AB(tau, k2, th2, sg2)
Aco, Bco = riccati(tau, k2, th2, sg2, "cir")
rr = np.full(npth, r02)
I = np.zeros(npth)
dtc = 1 / 1000
for _ in range(int(tau / dtc)):
    rp = np.maximum(rr, 0)
    rn = rr + k2 * (th2 - rp) * dtc + sg2 * np.sqrt(rp * dtc) * rng.standard_normal(npth)
    I += 0.5 * (rp + np.maximum(rn, 0)) * dtc
    rr = rn
Dc = np.exp(-I)
print(f"    CIR（κ={k2}, θ={th2}, σ={sg2}, r0={r02}, τ=2）：闭式 P={np.exp(Ac - Bc * r02):.6f}；Riccati {np.exp(Aco - Bco * r02):.6f}；"
      f"蒙特卡洛 {Dc.mean():.6f} ± {Dc.std() / np.sqrt(npth):.6f}")
taus = np.linspace(0.05, 30, 600)
for r0s in [0.01, 0.045, 0.049, 0.09]:
    Av, Bv = vas_AB(taus, k, th, sg)
    yv = -(Av - Bv * r0s) / taus
    dy = np.diff(yv)
    shape = "单调上升" if np.all(dy > 0) else "单调下降" if np.all(dy < 0) else "先升后降（驼峰）" if dy[0] > 0 else "先降后升"
    print(f"    Vasicek r0={r0s:.3f}：{shape}，y(0.05)={yv[0]:.4f}，y(30)={yv[-1]:.4f}")

yinf = lambda k_, th_, s_: th_ - s_ ** 2 / (2 * k_ ** 2)
for (k_, th_, s_) in [(0.5, 0.05, 0.01), (0.5, 0.05, 0.05), (1.0, 0.05, 0.03)]:
    yi = yinf(k_, th_, s_)
    grid = yi + np.linspace(-0.01, 0.01, 2001)
    hump = []
    taus_h = np.geomspace(1e-4, 300, 800)          # 从极短期限搜到极长期限：区间两端的驼峰顶点分别趋于 τ→0 与 τ→∞
    Av, Bv = vas_AB(taus_h, k_, th_, s_)
    for r0s in grid:
        dy = np.diff(-(Av - Bv * r0s) / taus_h)
        if dy[0] > 0 and dy[-1] < 0:
            hump.append(r0s)
    print(f"    κ={k_}, θ={th_}, σ={s_}：y∞={yi:.5f}；驼峰出现在 r0 ∈ [{min(hump):.5f}, {max(hump):.5f}]，"
          f"即 y∞ − {yi - min(hump):.5f} 到 y∞ + {max(hump) - yi:.5f}（σ²/4κ² = {s_ ** 2 / (4 * k_ ** 2):.5f}，σ²/2κ² = {s_ ** 2 / (2 * k_ ** 2):.5f}）")

# ---------------------------------------------------------------
print("\n[6] 久期与凸性（算例 5）与对冲")
cf_t = np.array([1.0, 2.0, 3.0])
cf = np.array([5.0, 5.0, 105.0])
price = lambda y: np.sum(cf * np.exp(-y * cf_t))
y0 = 0.05
P0 = price(y0)
w = cf * np.exp(-y0 * cf_t) / P0
Dm, Cx = np.sum(w * cf_t), np.sum(w * cf_t ** 2)
print(f"    现金流现值 {(cf * np.exp(-y0 * cf_t)).round(6)}，价格 {P0:.6f}")
print(f"    久期 D = Σ t·w = {Dm:.6f}；凸性 C = Σ t²·w = {Cx:.6f}")
h = 1e-4
print(f"    数值差分：−P'/P = {-(price(y0 + h) - price(y0 - h)) / (2 * h) / P0:.6f}，P''/P = {(price(y0 + h) - 2 * P0 + price(y0 - h)) / h ** 2 / P0:.6f}")
for dy in [-0.03, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03]:
    ex = price(y0 + dy) / P0 - 1
    a1, a2 = -Dm * dy, -Dm * dy + 0.5 * Cx * dy ** 2
    print(f"    Δy={dy * 1e4:+5.0f}bp：精确 {ex:+.6f} | D 近似 {a1:+.6f}（精确−近似 {(ex - a1) * 1e4:+6.2f}bp）| "
          f"D+C 近似 {a2:+.6f}（{(ex - a2) * 1e4:+6.3f}bp）")
mh = np.array([2.0, 7.0, 10.0])
y_base = ns_yield(mh, [0.045, -0.01, 0.01], 1.5)
Pz = np.exp(-y_base * mh)
Lh = ns_load(mh, 1.5)
expo = -(mh * Pz)[:, None] * Lh                # 每单位因子变动的价格变化（零息债券，面值 1）
h_dur = -expo[1, 0] / expo[0, 0]               # 只用 2 年期，匹配平行移动（DV01）
hh = np.linalg.solve(expo[[0, 2]][:, :2].T, -expo[1, :2])   # 2 年 + 10 年，匹配水平与斜率
print(f"    多 1 单位 7 年零息（价格 {Pz[1]:.4f}）；久期对冲 2 年 {h_dur:+.4f}；两因子对冲 2 年 {hh[0]:+.4f}、10 年 {hh[1]:+.4f}")


def pnl_sd(sd_bp, nsim=20000, seed=6):
    g = np.random.default_rng(seed)
    dBs = g.standard_normal((nsim, 3)) * np.array(sd_bp) * 1e-4
    dyy = dBs @ Lh.T
    Pn = np.exp(-(y_base + dyy) * mh)
    dP = Pn - Pz
    un = dP[:, 1]
    du = dP[:, 1] + h_dur * dP[:, 0]
    tw = dP[:, 1] + hh[0] * dP[:, 0] + hh[1] * dP[:, 2]
    return un.std(), du.std(), tw.std()


for sdv in [(6, 0, 0), (6, 4, 0), (6, 4, 3), (6, 8, 3)]:
    u_, d_, t_ = pnl_sd(sdv)
    print(f"    因子日 sd (L,S,C)={sdv}bp：P&L sd×1e4 未对冲 {u_ * 1e4:.2f} | 久期 {d_ * 1e4:.2f}（{d_ / u_:.1%}）| "
          f"两因子 {t_ * 1e4:.2f}（{t_ / u_:.1%}）")
pcs = PCA(2).fit(dY).components_.T            # 用 [4] 的模拟历史估计的前 2 个主成分载荷
Lpc = np.array([np.interp(mh, mats, pcs[:, j]) for j in range(2)]).T
expo_pc = -(mh * Pz)[:, None] * Lpc
hp = np.linalg.solve(expo_pc[[0, 2]].T, -expo_pc[1])
print(f"    PCA 前 2 个载荷的两因子对冲：2 年 {hp[0]:+.4f}、10 年 {hp[1]:+.4f}")

# ---------------------------------------------------------------
print("\n[7] 加密市场的利率：DeFi 利用率曲线的凸性、「无风险利率」候选")


def rb(U, Uo=0.8, r0_=0.0, s1=0.04, s2=0.60):
    U = np.asarray(U, float)
    return np.where(U <= Uo, r0_ + s1 * U / Uo, r0_ + s1 + s2 * (U - Uo) / (1 - Uo))


print(f"    算例 6：r_b(0.7)={rb(0.7):.4f}，r_b(0.9)={rb(0.9):.4f}，两点平均 {(rb(0.7) + rb(0.9)) / 2:.4f}，而 r_b(0.8)={rb(0.8):.4f}")


def util_paths(g, n, days, U0, Ubar, sx, hl=5.0, sub=4):
    kx = np.log(2) / hl
    m = np.log(Ubar / (1 - Ubar))
    dtd = 1 / sub
    ph_ = np.exp(-kx * dtd)
    st = sx * np.sqrt(1 - ph_ ** 2)
    x = np.full(n, np.log(U0 / (1 - U0)))
    out = np.empty((days * sub, n))
    for t in range(days * sub):
        x = m + (x - m) * ph_ + st * g.standard_normal(n)
        out[t] = 1 / (1 + np.exp(-x))
    return out


g7 = np.random.default_rng(7)
for sx in [0.0, 0.5, 1.0]:
    U = util_paths(g7, 4000, 180, 0.75, 0.75, sx)
    for Td in [30, 180]:
        Ut = U[: Td * 4]
        term = rb(Ut).mean()
        plug = rb(Ut.mean(axis=1)).mean()
        print(f"    s_X={sx}, T={Td:>3}：R(T)={term:.4f} | 代入 E[U_t] {plug:.4f} | r_b(U0)={rb(0.75):.4f}")
# 「无风险利率」候选：1 年后的美元收益（全部为假设参数）
N = 20000
g8 = np.random.default_rng(8)
U = util_paths(g8, N, 365, 0.75, 0.75, 0.8, sub=1)
supply = (rb(U) * U * 0.9).mean(axis=0)          # 存款利率 = r_b·U·(1−RF)，RF = 10%
kf, thf, sdf = np.log(2) / 10, 0.10, 0.08
ff = np.full(N, thf)
acc = np.zeros(N)
for _ in range(365):
    ff = thf + (ff - thf) * np.exp(-kf) + sdf * np.sqrt(1 - np.exp(-2 * kf)) * g8.standard_normal(N)
    acc += ff / 365
for px, pd_ in [(0.0, 0.0), (0.02, 0.01)]:
    evx = g8.random(N) < px
    evd = g8.random(N) < pd_
    cands = {
        "稳定币存款（浮动）": np.where(evd, -0.3, supply),
        "期现套利（锁定 10%）": np.where(evx, -0.6, 0.10),
        "质押 + 永续空头": np.where(evx, -0.6, 0.03 + acc),
        "质押（美元计，未对冲）": 1.03 * np.exp(-0.7 ** 2 / 2 + 0.7 * g8.standard_normal(N)) - 1,
    }
    print(f"    交易所违约 {px:.0%}、协议事件 {pd_:.0%}：")
    for nm, v in cands.items():
        print(f"      {nm:<12} 均值 {v.mean():+.4f}  sd {v.std():.4f}  q1% {np.quantile(v, 0.01):+.4f}")

# ---------------------------------------------------------------
print("\n[8] 组合：资金费率 OU（D03）→ 期货基差曲线（D02）→ 估计偏差与期限溢价")


def basis_curve(Td, f0, th_, kd):
    """期望平均资金费率（年化）= θ + (f0 − θ)(1 − e^{−κT})/(κT)，T 以天计。"""
    x = kd * np.asarray(Td, float)
    return th_ + (f0 - th_) * (-np.expm1(-x)) / x


hl, thf, sdf, f0 = 10.0, 0.10, 0.08, 0.30
kd = np.log(2) / hl
print(f"    算例 7（θ=10%，f0=30%，半衰期 {hl:.0f} 天）：30 天 {basis_curve(30, f0, thf, kd):.4%}，90 天 {basis_curve(90, f0, thf, kd):.4%}")
print(f"    若估计的半衰期为 6 天：30 天 {basis_curve(30, f0, thf, np.log(2) / 6):.4%}，90 天 {basis_curve(90, f0, thf, np.log(2) / 6):.4%}")
g9 = np.random.default_rng(9)
M = 20000
ff = np.full(M, f0)
acc = np.zeros(M)
for _ in range(90):
    fn = thf + (ff - thf) * np.exp(-kd) + sdf * np.sqrt(1 - np.exp(-2 * kd)) * g9.standard_normal(M)
    acc += 0.5 * (ff + fn)
    ff = fn
print(f"    蒙特卡洛：90 天平均资金费率 {acc.mean() / 90:.4%} ± {acc.std() / 90 / np.sqrt(M):.4%}（公式 {basis_curve(90, f0, thf, kd):.4%}）")


def fit_ou(x):
    X = np.c_[np.ones(len(x) - 1), x[:-1]]
    c, ph_ = np.linalg.lstsq(X, x[1:], rcond=None)[0]
    ph_ = min(max(ph_, 1e-4), 0.9999)
    return -np.log(ph_), c / (1 - ph_)


prem = lambda Td: 0.03 * (1 - np.exp(-np.asarray(Td) / 60))   # 假设的期限溢价：90 天约 2.3%
print("    f0 = 30%；用过去 N 天日数据做 AR(1) 再代入基差公式：")
print("    样本长度 N 天 | κ̂/κ 均值（中位数） | 半衰期估计中位数 | 30 天隐含基差误差（均值, sd） | 90 天期限溢价估计（真值 "
      f"{prem(90):.2%}）")
for Nd in [60, 120, 365, 730]:
    kr, e30, pr = [], [], []
    for rep in range(400):
        x = np.empty(Nd + 1)
        x[0] = thf + sdf * g9.standard_normal()
        for t in range(Nd):
            x[t + 1] = thf + (x[t] - thf) * np.exp(-kd) + sdf * np.sqrt(1 - np.exp(-2 * kd)) * g9.standard_normal()
        kh, thh = fit_ou(x)
        kr.append(kh / kd)
        e30.append(basis_curve(30, f0, thh, kh) - basis_curve(30, f0, thf, kd))
        obs90 = basis_curve(90, f0, thf, kd) + prem(90)
        pr.append(obs90 - basis_curve(90, f0, thh, kh))
    kr = np.array(kr)
    print(f"    {Nd:>4} | {kr.mean():.2f}（{np.median(kr):.2f}） | {np.median(np.log(2) / (kr * kd)):.1f} 天 | "
          f"{np.mean(e30):+.4f}, {np.std(e30):.4f} | {np.mean(pr):+.4f}（sd {np.std(pr):.4f}）")

print(f"\n总运行时间 {time.time() - T0:.1f} 秒")
