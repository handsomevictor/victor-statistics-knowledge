"""E10 预测评估、打分规则与预测组合。

只用 numpy / scipy。场景：模拟的 BTC 日收益（GARCH(1,1) 条件方差 + 条件 t 分布），每天 24 个小时收益构成已实现方差 RV。
年化波动约 60%（日波动 ≈ 3.2%），持续性 α+β = 0.98，t 自由度 5——都是加密主流币常见的量级，不对应任何具体历史时期。
单位：收益用 %，方差用 %²。
"""
import numpy as np
from scipy import stats, optimize, integrate, special

rng = np.random.default_rng(10)
np.set_printoptions(precision=4, suppress=True)
Phi, phi = stats.norm.cdf, stats.norm.pdf

# ---------------------------------------------------------------
print("[1] 波动率损失的稳健性（Patton 2011）：代理 P = σ²·χ²_m/m，σ² = 1，预测 h = k·σ²")
def exp_losses(k, m):
    """各损失的期望减去 k=1 时的期望（解析 / 数值）。"""
    Fm, Fm2 = stats.chi2(m).cdf, stats.chi2(m + 2).cdf
    mae = lambda k: 1 - k + 2 * (k * Fm(m * k) - Fm2(m * k))            # E|X−k|，用 x·f_m(x) = m·f_{m+2}(x)
    c = np.sqrt(2 / m) * np.exp(special.gammaln((m + 1) / 2) - special.gammaln(m / 2))   # E√X
    elog = special.digamma(m / 2) + np.log(2 / m)                          # E log X
    return {"MSE": (k - 1) ** 2, "QLIKE": 1 / k + np.log(k) - 1, "MAE": mae(k) - mae(1),
            "MSE-sd": k - 1 - 2 * c * (np.sqrt(k) - 1), "MSE-log": np.log(k) ** 2 - 2 * np.log(k) * elog}
for m in [1, 24]:
    X = stats.chi2(m).rvs(400_000, random_state=rng) / m
    ana = exp_losses(0.5, m)
    mc = {"MSE": np.mean((X - .5) ** 2 - (X - 1) ** 2), "QLIKE": np.mean(X / .5 - np.log(X / .5) - X + np.log(X)),
          "MAE": np.mean(np.abs(X - .5) - np.abs(X - 1))}
    print(f"    m={m:>2}，k=0.5：" + "，".join(f"{n} {ana[n]:+.4f}（MC {mc[n]:+.4f}）" for n in mc))
    best = {n: optimize.minimize_scalar(lambda k: exp_losses(k, m)[n], bounds=(0.05, 3), method="bounded").x for n in ana}
    print(f"          使期望损失最小的 k：" + "，".join(f"{n} {v:.4f}" for n, v in best.items()))
print(f"    MAE 的最优 k = χ²_1 中位数 {stats.chi2(1).median():.4f}；MSE-log 的最优 k = exp(E log χ²_1) = {np.exp(special.digamma(.5) + np.log(2)):.4f}")

# ---------------------------------------------------------------
print("\n[2] 恰当打分规则：对数得分与 CRPS")
def crps_norm(mu, s, y):
    z = (y - mu) / s
    return s * (z * (2 * Phi(z) - 1) + 2 * phi(z) - 1 / np.sqrt(np.pi))
def crps_num(cdf, y, lo=-80, hi=80):
    f = lambda z: (cdf(z) - (z >= y)) ** 2
    return integrate.quad(f, lo, y, limit=200)[0] + integrate.quad(f, y, hi, limit=200)[0]
for s in [3.0, 5.0]:
    y = -6.0
    print(f"    预测 N(0, {s:.0f}²)，实现 y = −6%：CRPS 闭式 {crps_norm(0, s, y):.4f}，数值积分 {crps_num(stats.norm(0, s).cdf, y):.4f}，"
          f"对数得分 −log f = {-stats.norm(0, s).logpdf(y):.4f}")
Xs = rng.normal(0, 3, (2, 400_000))
print(f"    核形式 E|X−y| − ½E|X−X'|（MC）：{np.mean(np.abs(Xs[0] + 6)) - 0.5 * np.mean(np.abs(Xs[0] - Xs[1])):.4f}")
print(f"    CRPS = 2∫₀¹ pinball_τ(F⁻¹(τ), y) dτ：{2 * integrate.quad(lambda t: (t - (y < 3 * stats.norm.ppf(t))) * (y - 3 * stats.norm.ppf(t)), 0, 1, limit=200)[0]:.4f}")
# 期望得分随预测标准差 s 变化：真值 N(0,1) 或单位方差 t5
t5 = stats.t(5, scale=np.sqrt(3 / 5))
ss = np.linspace(0.3, 2.0, 341)
for name, G in [("真值 N(0,1)", stats.norm()), ("真值 t5（单位方差）", t5)]:
    ys = np.linspace(-15, 15, 6001); w = G.pdf(ys); w /= w.sum()
    els = [np.sum(w * -stats.norm(0, s).logpdf(ys)) for s in ss]
    ecr = [np.sum(w * crps_norm(0, s, ys)) for s in ss]
    lin = [np.sum(w * -stats.norm(0, s).pdf(ys)) for s in ss]
    print(f"    {name}：argmin_s 对数得分 {ss[np.argmin(els)]:.3f}，CRPS {ss[np.argmin(ecr)]:.3f}，线性得分 −f(y) {ss[np.argmin(lin)]:.3f}（网格下界 0.3）")

# ---------------------------------------------------------------
print("\n[3] 模拟 BTC：GARCH(1,1) + 条件 t5，日内 24 个小时收益 → RV")
T, m, nu = 3000, 24, 5
a_, b_ = 0.08, 0.90; vbar = 3.2 ** 2; om = (1 - a_ - b_) * vbar
sig2 = np.empty(T); r = np.empty(T); RV = np.empty(T); s2 = vbar
for t in range(T):
    sig2[t] = s2
    g = stats.invgamma(nu / 2, scale=(nu - 2) / 2).rvs(random_state=rng)       # 混合变量，均值 1：r | g ~ N(0, σ²g) ⇒ r/σ ~ 标准化 t5
    x = rng.normal(0, np.sqrt(s2 * g / m), m)                                   # 24 个小时收益
    r[t] = x.sum(); RV[t] = np.sum(x ** 2)
    s2 = om + a_ * r[t] ** 2 + b_ * s2
print(f"    年化波动 {np.sqrt(365 * r.var()):.1f}%，日收益峰度 {stats.kurtosis(r) + 3:.2f}，corr(RV, σ²) = {np.corrcoef(RV, sig2)[0, 1]:.3f}，corr(r², σ²) = {np.corrcoef(r ** 2, sig2)[0, 1]:.3f}")

def garch_filter(p, r, v0):
    w, a, b = p; h = np.empty(len(r)); h[0] = v0
    for t in range(1, len(r)): h[t] = w + a * r[t - 1] ** 2 + b * h[t - 1]
    return h
def garch_t_nll(th, r):
    w, a, b, v = np.exp(th[0]), special.expit(th[1]), special.expit(th[2]), 2.05 + np.exp(th[3])
    if a + b >= 0.9995: return 1e10
    h = garch_filter((w, a, b), r, r.var()); z2 = r ** 2 / (h * (v - 2) / v)
    return -np.sum(special.gammaln((v + 1) / 2) - special.gammaln(v / 2) - 0.5 * np.log(np.pi * v * h * (v - 2) / v) - (v + 1) / 2 * np.log1p(z2 / v))
def fit_garch_t(r):
    th = optimize.minimize(garch_t_nll, [np.log(0.2), special.logit(0.08), special.logit(0.9), np.log(4)], args=(r,), method="Nelder-Mead",
                           options={"maxiter": 3000, "xatol": 1e-6, "fatol": 1e-6}).x
    return np.exp(th[0]), special.expit(th[1]), special.expit(th[2]), 2.05 + np.exp(th[3])

T0, step = 1000, 250                      # 前 1000 天只用来估计；之后每 250 天用扩展窗口重估一次
fc = {k: np.full(T, np.nan) for k in ["GARCH", "EWMA", "Roll30", "HAR"]}; nu_hat = np.full(T, np.nan)
for s0 in range(T0, T, step):
    w, a, b, v = fit_garch_t(r[:s0])
    h = garch_filter((w, a, b), r[:min(s0 + step, T)], r[:s0].var())
    fc["GARCH"][s0:s0 + step] = h[s0:s0 + step]; nu_hat[s0:s0 + step] = v
    if s0 == T0: print(f"    第一次估计：ω̂={w:.3f}，α̂={a:.3f}，β̂={b:.3f}，ν̂={v:.2f}（真值 {om:.3f}, 0.08, 0.90, 5）")
    # HAR-RV（加密 7×24：日、周 7 天、月 30 天）
    lag = lambda k, t_: RV[t_ - k:t_].mean()
    idx = np.arange(30, s0)
    Xh = np.c_[np.ones(len(idx)), [RV[t_ - 1] for t_ in idx], [lag(7, t_) for t_ in idx], [lag(30, t_) for t_ in idx]]
    bh = np.linalg.lstsq(Xh, RV[idx], rcond=None)[0]
    for t_ in range(s0, min(s0 + step, T)):
        fc["HAR"][t_] = max(np.r_[1, RV[t_ - 1], lag(7, t_), lag(30, t_)] @ bh, 0.5)
e = np.empty(T); e[0] = r[:30].var()
for t in range(1, T): e[t] = 0.94 * e[t - 1] + 0.06 * r[t - 1] ** 2
fc["EWMA"] = e
fc["Roll30"][30:] = [np.mean(r[t - 30:t] ** 2) for t in range(30, T)]
oos = np.arange(T0, T)
qlike = lambda P, h: P / h - np.log(P / h) - 1
print("    样本外 2000 天的平均损失（代理 = RV / r²；真值 σ² 作为参照）：")
print("    模型      QLIKE(RV)  QLIKE(r²)  MSE(RV)   QLIKE(σ²)")
for k, h in fc.items():
    h = h[oos]
    print(f"    {k:<8} {qlike(RV[oos], h).mean():9.4f} {qlike(r[oos] ** 2 + 1e-8, h).mean():9.4f} {np.mean((RV[oos] - h) ** 2):9.2f} {qlike(sig2[oos], h).mean():9.4f}")

# ---------------------------------------------------------------
print("\n[4] 概率校准：PIT 与得分")
z_true = r[oos] / np.sqrt(fc["GARCH"][oos])
preds = {"GARCH-t": stats.t.cdf(z_true / np.sqrt((nu_hat[oos] - 2) / nu_hat[oos]), nu_hat[oos]),
         "GARCH-正态": Phi(z_true), "EWMA-正态": Phi(r[oos] / np.sqrt(fc["EWMA"][oos])),
         }
# 无条件 t（位置 0）：对每个 ν 用 EM 不动点求尺度的 MLE，再在 ν 网格上取似然最大者（只用前 1000 天）
def t_scale_mle(y, v, it=60):
    s2 = y.var()
    for _ in range(it): s2 = np.mean((v + 1) / (v + y * y / s2) * y * y)
    return np.sqrt(s2)
grid = np.arange(2.1, 12.01, 0.1)
ll = [np.sum(stats.t.logpdf(r[:T0] / t_scale_mle(r[:T0], g), g) - np.log(t_scale_mle(r[:T0], g))) for g in grid]
nu_u = grid[int(np.argmax(ll))]; sc_u = t_scale_mle(r[:T0], nu_u)
preds["无条件 t"] = stats.t.cdf(r[oos] / sc_u, nu_u)
print(f"    无条件 t：ν̂ = {nu_u:.1f}，尺度 {sc_u:.3f}%（样本标准差 {r[:T0].std():.3f}%）")
sd = {"GARCH-t": np.sqrt(fc["GARCH"][oos]), "GARCH-正态": np.sqrt(fc["GARCH"][oos]), "EWMA-正态": np.sqrt(fc["EWMA"][oos]), "无条件 t": None}
def crps_t(y, sc, v):                     # 位置 0、尺度 sc 的 t_v 的 CRPS 闭式（v > 1）
    z = y / sc
    B = lambda a, b: np.exp(special.betaln(a, b))
    return sc * (z * (2 * stats.t.cdf(z, v) - 1) + 2 * stats.t.pdf(z, v) * (v + z * z) / (v - 1) - 2 * np.sqrt(v) * B(.5, v - .5) / ((v - 1) * B(.5, v / 2) ** 2))
print(f"    t 分布 CRPS 闭式 vs 数值积分（y=−6, 标准差 3, v=5）：{crps_t(-6.0, 3 * np.sqrt(3 / 5), 5.0):.4f} vs {crps_num(stats.t(5, scale=3 * np.sqrt(3 / 5)).cdf, -6.0):.4f}")
print("    预测        χ²均匀性 p   (Φ⁻¹(u))² 滞后1自相关   平均对数得分   平均 CRPS")
for k, u in preds.items():
    cnt = np.histogram(u, bins=10, range=(0, 1))[0]
    p_u = stats.chisquare(cnt).pvalue
    zz = stats.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10)) ** 2; ac = np.corrcoef(zz[1:], zz[:-1])[0, 1]
    if k in ("GARCH-t", "无条件 t"):
        v = nu_hat[oos] if k == "GARCH-t" else nu_u; sc = sd[k] * np.sqrt((v - 2) / v) if k == "GARCH-t" else sc_u
        ls = -np.mean(stats.t.logpdf(r[oos] / sc, v) - np.log(sc)); cr = np.mean(crps_t(r[oos], sc, v))
    else:
        ls = -np.mean(stats.norm.logpdf(r[oos], 0, sd[k])); cr = np.mean(crps_norm(0, sd[k], r[oos]))
    print(f"    {k:<10} {p_u:9.3f}   {ac:+12.3f}           {ls:9.4f}   {cr:9.4f}")

# ---------------------------------------------------------------
print("\n[5] VaR（τ = 1%）：突破率、Kupiec、Christoffersen 与 pinball 损失")
tau = 0.01
def kupiec(I, p):
    n, x = len(I), I.sum(); ph = x / n
    l0 = (n - x) * np.log(1 - p) + x * np.log(p); l1 = (n - x) * np.log(1 - ph) + (x * np.log(ph) if x else 0)
    return stats.chi2.sf(-2 * (l0 - l1), 1)
def christoffersen(I):
    a, b = I[:-1], I[1:]
    n00, n01, n10, n11 = [np.sum((a == i) & (b == j)) for i in (0, 1) for j in (0, 1)]
    p01, p11, p1 = n01 / max(n00 + n01, 1), n11 / max(n10 + n11, 1), (n01 + n11) / (n00 + n01 + n10 + n11)
    L = lambda p, k0, k1: (k0 * np.log(1 - p) if k0 else 0) + (k1 * np.log(p) if k1 else 0)
    return stats.chi2.sf(-2 * (L(p1, n00 + n10, n01 + n11) - L(p01, n00, n01) - L(p11, n10, n11)), 1)
pin = lambda y, q, t: np.mean((y - q) * (t - (y < q)))
v = nu_hat[oos]
var_f = {"GARCH-t": np.sqrt(fc["GARCH"][oos] * (v - 2) / v) * stats.t.ppf(tau, v),
         "历史模拟 250 天": np.array([np.quantile(r[t - 250:t], tau) for t in oos]),
         "掷骰子": np.where(rng.random(len(oos)) < tau, 50.0, -50.0)}
for k, q in var_f.items():
    I = (r[oos] < q).astype(int)
    print(f"    {k:<12} 突破率 {I.mean():.4f}，Kupiec p = {kupiec(I, tau):.3f}，独立性 p = {christoffersen(I):.3f}，平均 pinball = {pin(r[oos], q, tau):.4f}")
print(f"    手算 pinball（τ=0.05，q=−4，y = −5, 1, 2）：{pin(np.array([-5., 1, 2]), -4.0, 0.05):.4f}")

# ---------------------------------------------------------------
print("\n[6] Diebold–Mariano 检验（HAC 方差）与 Giacomini–White")
def nw_lrv(d, L):
    d = d - d.mean(); n = len(d); s = d @ d / n
    for l in range(1, L + 1): s += 2 * (1 - l / (L + 1)) * (d[l:] @ d[:-l]) / n
    return s
def dm(d, L, h=1):
    n = len(d); stat = d.mean() / np.sqrt(nw_lrv(d, L) / n)
    hln = stat * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.norm.sf(abs(stat)), hln, 2 * stats.t.sf(abs(hln), n - 1)
d6 = np.array([0.8, -0.2, 1.1, 0.5, -0.4, 0.6])
print(f"    算例 6 天：d̄ = {d6.mean():.4f}，γ̂0 = {np.var(d6):.4f}，γ̂1 = {np.sum((d6[1:] - d6.mean()) * (d6[:-1] - d6.mean())) / 6:.4f}，"
      f"NW(L=1) 长期方差 = {nw_lrv(d6, 1):.4f}，DM = {dm(d6, 1)[0]:.4f}，朴素 t（γ̂0）= {d6.mean() / np.sqrt(np.var(d6) / 6):.4f}")
Lnw = int(4 * (len(oos) / 100) ** (2 / 9))
for A, B in [("EWMA", "GARCH"), ("Roll30", "GARCH"), ("HAR", "GARCH"), ("EWMA", "HAR")]:
    d = qlike(RV[oos], fc[A][oos]) - qlike(RV[oos], fc[B][oos])
    st, p, hl, ph = dm(d, Lnw)
    d2 = qlike(r[oos] ** 2 + 1e-8, fc[A][oos]) - qlike(r[oos] ** 2 + 1e-8, fc[B][oos])
    print(f"    {A} − {B}：d̄ = {d.mean():+.4f}，DM(NW, L={Lnw}) = {st:+.2f}，p = {p:.4f}，HLN p = {ph:.4f}；改用 r² 代理：DM = {dm(d2, Lnw)[0]:+.2f}")
# GW 条件检验：工具变量 (1, d_{t-1})，统计量 T·Z̄ᵀΩ̂⁻¹Z̄ ~ χ²_2（单步预测，Ω 用样本外积矩）
d = qlike(RV[oos], fc["EWMA"][oos]) - qlike(RV[oos], fc["GARCH"][oos])
Z = np.c_[np.ones(len(d) - 1), d[:-1]] * d[1:, None]
Zb = Z.mean(0); Om = (Z - 0).T @ Z / len(Z)
gw = len(Z) * Zb @ np.linalg.solve(Om, Zb)
print(f"    GW 条件检验 EWMA vs GARCH（工具 1, d_(t−1)）：统计量 {gw:.2f}，p = {stats.chi2.sf(gw, 2):.4f}")

# ---------------------------------------------------------------
print("\n[7] DM 检验的水平与功效：A = σ²·exp(0.2ε₁ − 0.02)，B = σ²·exp(δε₂ − δ²/2)；δ = 0.2 时两者一样好（400 次重复，T = 250）")
def dm_power(delta, proxy, loss, R=400, n=250):
    rej = 0
    for _ in range(R):
        s2 = vbar * np.exp(rng.normal(0, 0.5, n))
        ha = s2 * np.exp(0.2 * rng.normal(size=n) - 0.02); hb = s2 * np.exp(delta * rng.normal(size=n) - delta ** 2 / 2)
        P = s2 * (rng.chisquare(1, n) if proxy == "r2" else rng.chisquare(m, n) / m)
        L = (lambda h: qlike(P + 1e-8, h)) if loss == "QLIKE" else (lambda h: (P - h) ** 2)
        rej += dm(L(hb) - L(ha), 4)[1] < 0.05
    return rej / R
for delta in [0.2, 0.3, 0.4]:
    print(f"    δ={delta}：拒绝率 " + "，".join(f"{lo}+{px} {dm_power(delta, px, lo):.3f}" for lo in ["QLIKE", "MSE"] for px in ["r2", "RV"]))

# ---------------------------------------------------------------
print("\n[8] 模型置信集（MCS，Hansen–Lunde–Nason 2011；T_max 统计量，块自助法 B=500，块长 10）")
fc2 = dict(fc); fc2["EWMA0.97"] = np.empty(T); fc2["EWMA0.97"][0] = r[:30].var()
for t in range(1, T): fc2["EWMA0.97"][t] = 0.97 * fc2["EWMA0.97"][t - 1] + 0.03 * r[t - 1] ** 2
fc2["Roll90"] = np.full(T, np.nan); fc2["Roll90"][90:] = [np.mean(r[t - 90:t] ** 2) for t in range(90, T)]
fc2["常数"] = np.full(T, r[:T0].var())
names = list(fc2); Lmat = np.c_[[qlike(RV[oos], fc2[k][oos]) for k in names]].T
def mcs(Lm, alpha=0.1, B=500, bl=10, seed=1):
    R = np.random.default_rng(seed); n, k = Lm.shape; alive = list(range(k)); pv = {}; pmax = 0.0
    nb = int(np.ceil(n / bl)); idx = (R.integers(0, n - bl + 1, (B, nb))[:, :, None] + np.arange(bl)).reshape(B, -1)[:, :n]
    while len(alive) > 1:
        L = Lm[:, alive]; di = L - L.mean(1, keepdims=True); dbar = di.mean(0)
        boot = np.stack([di[ix].mean(0) for ix in idx]) - dbar                # 中心化的自助法均值
        se = boot.std(0); tst = dbar / se; Tmax = tst.max()
        p = np.mean((boot / se).max(1) >= Tmax); pmax = max(pmax, p)
        worst = alive[int(np.argmax(tst))]; pv[names[worst]] = pmax; alive.remove(worst)
    pv[names[alive[0]]] = 1.0
    return pv
pv = mcs(Lmat)
for k in names:
    print(f"    {k:<9} 平均 QLIKE {Lmat[:, names.index(k)].mean():.4f}   MCS p = {pv[k]:.3f}  {'∈ 90% MCS' if pv[k] >= 0.1 else ''}")

# ---------------------------------------------------------------
print("\n[9] 预测组合：最优权重、估计误差与「组合之谜」")
s1, s2_, rho = 1.0, 1.5, 0.5
D = s1 ** 2 + s2_ ** 2 - 2 * rho * s1 * s2_
w_opt = (s2_ ** 2 - rho * s1 * s2_) / D; vmin = s1 ** 2 * s2_ ** 2 * (1 - rho ** 2) / D
veq = 0.25 * s1 ** 2 + 0.25 * s2_ ** 2 + 0.5 * rho * s1 * s2_
print(f"    算例 σ1=1, σ2=1.5, ρ=0.5：w* = {w_opt:.4f}，最小方差 {vmin:.4f}，等权方差 {veq:.4f}，D = Var(e1−e2) = {D:.4f}")
print(f"    等权胜出的门槛 T* = σ_c²/((½−w*)²D) = {vmin / ((0.5 - w_opt) ** 2 * D):.2f}")
s1, s2_, rho = 1.0, 1.1, 0.6                                     # 两个水平相近、高度相关的预测（实务中常见）
D = s1 ** 2 + s2_ ** 2 - 2 * rho * s1 * s2_; w_opt = (s2_ ** 2 - rho * s1 * s2_) / D; vmin = s1 ** 2 * s2_ ** 2 * (1 - rho ** 2) / D
Tstar = vmin / ((0.5 - w_opt) ** 2 * D)
print(f"    σ1=1, σ2=1.1, ρ=0.6：w* = {w_opt:.4f}，T* = {Tstar:.1f}")
C = np.array([[s1 ** 2, rho * s1 * s2_], [rho * s1 * s2_, s2_ ** 2]]); Lc = np.linalg.cholesky(C)
for Tw in [20, 50, 200]:
    E = rng.standard_normal((20000, Tw + 1, 2)) @ Lc.T                 # 20000 次重复
    x, yv = E[:, :-1, 1] - E[:, :-1, 0], E[:, :-1, 1]                  # y − f2 = e2，f1 − f2 = e2 − e1
    wh = np.sum(x * yv, 1) / np.sum(x * x, 1)
    est = (wh * E[:, -1, 0] + (1 - wh) * E[:, -1, 1]) ** 2; eq = (0.5 * E[:, -1, 0] + 0.5 * E[:, -1, 1]) ** 2
    print(f"    T={Tw:>3}：估计权重的样本外 MSE {est.mean():.4f}（理论 σ_c²(1+1/(T−2)) = {vmin * (1 + 1 / (Tw - 2)):.4f}），等权 {eq.mean():.4f}（理论 {vmin + (0.5 - w_opt) ** 2 * D:.4f}）")
# BTC 波动率：GARCH、EWMA、HAR 的组合（滚动 250 天估计权重，权重和为 1，最小化 MSE）
keys = ["GARCH", "EWMA", "HAR"]; Fm_ = np.c_[[fc[k] for k in keys]].T
ev = oos[250:]                                                  # 前 250 个样本外日只用来估计第一组权重
comb = {"等权": Fm_[ev].mean(1), "估计权重": np.empty(len(ev)), "收缩(ψ=0.5)": np.empty(len(ev))}
for i, t in enumerate(ev):
    W = np.arange(t - 250, t)
    X_ = Fm_[W][:, :2] - Fm_[W][:, [2]]; y_ = RV[W] - Fm_[W][:, 2]      # 约束 Σw = 1：对 HAR 做差分后回归
    wv = np.linalg.lstsq(X_, y_, rcond=None)[0]; wfull = np.r_[wv, 1 - wv.sum()]
    comb["估计权重"][i] = Fm_[t] @ wfull; comb["收缩(ψ=0.5)"][i] = Fm_[t] @ (0.5 * wfull + 0.5 / 3)
for k in keys: comb[k] = fc[k][ev]
print(f"    最后一个窗口的估计权重（GARCH, EWMA, HAR）：{wfull}")
for k, h in comb.items():
    h = np.maximum(h, 0.3)
    print(f"    {k:<10} 样本外 MSE(RV) {np.mean((RV[ev] - h) ** 2):8.2f}   QLIKE(RV) {qlike(RV[ev], h).mean():.4f}")

# ---------------------------------------------------------------
print("\n[10] 数据窥探：K 个与基准一样好的预测中挑样本内 DM 统计量最大的一个")
for K in [1, 10, 50]:
    ins, out = [], []
    for _ in range(1000):
        c = rng.standard_normal(); zi = np.sqrt(0.5) * c + np.sqrt(0.5) * rng.standard_normal(K)   # 每个 DM 统计量 ~ N(0,1)，两两相关 0.5
        ins.append(zi.max()); out.append(rng.standard_normal())
    ins = np.array(ins)
    print(f"    K={K:>2}：样本内最大 DM 均值 {ins.mean():.3f}，样本内「显著」(>1.645) 比例 {np.mean(ins > 1.645):.3f}；样本外同一模型显著比例 {np.mean(np.array(out) > 1.645):.3f}")
