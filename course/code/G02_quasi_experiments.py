"""G02 准实验方法进阶：双重差分、合成控制与断点回归。

[1] 事件研究：预趋势检验的功效，以及「通过预检验」之后的条件偏差（Roth 2022）
[2] 交错处理的手算算例：2 组 3 期的 TWFE 负权重（FWL）与 Goodman-Bacon 分解
[3] 交错处理的模拟：Bacon 分解、Callaway–Sant'Anna、Sun–Abraham、动态 TWFE 的污染
[4] 合成控制：两对照闭式解、单纯形约束最小二乘、安慰剂（置换）推断、增广合成控制
[5] 断点回归：局部线性的偏差与方差、MSE 最优带宽、覆盖率、McCrary 密度检验、模糊断点
[6] 弱工具变量：Anderson–Rubin 区间（二次不等式反演）与 Wald 区间的覆盖率
[7] 组合：合成双重差分（SDID）vs DiD vs 合成控制

只用 numpy / scipy / scikit-learn；数据全部模拟，单位与量级只为说明方法。
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import integrate, optimize, stats
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(2024)
np.set_printoptions(precision=4, suppress=True)
Z975 = stats.norm.ppf(0.975)


def twoway_demean(A):
    """平衡面板上对单位、时间固定效应做残差化：A − 行均值 − 列均值 + 总均值。"""
    return A - A.mean(1, keepdims=True) - A.mean(0, keepdims=True) + A.mean()


# =====================================================================
print("[1] 事件研究：预趋势检验的功效（共同处理时点，两组）")
N1 = N0 = 20; sig = 2.0; T0 = T1 = 6; T = T0 + T1; delta = 0.15
s2 = sig ** 2 * (1 / N1 + 1 / N0)                      # 某一期两组均值之差的方差
tpre = np.arange(1, T0 + 1); Sxx = np.sum((tpre - tpre.mean()) ** 2)
se_slope = np.sqrt(s2 / Sxx); zz = delta / se_slope
pow_pre = stats.norm.cdf(zz - Z975) + stats.norm.cdf(-zz - Z975)
bias_did = delta * T / 2; se_did = np.sqrt(s2 * (1 / T0 + 1 / T1))
rej_did = stats.norm.cdf(bias_did / se_did - Z975) + stats.norm.cdf(-bias_did / se_did - Z975)
print(f"    算例：s² = σ²(1/N1+1/N0) = {s2:.3f}，Sxx = {Sxx:.1f}，斜率 SE = {se_slope:.4f}，z = {zz:.4f}")
print(f"    预趋势（斜率）检验的功效 = {pow_pre:.4f}")
print(f"    DiD 偏差 = δ·T/2 = {bias_did:.3f}，DiD 的 SE = {se_did:.4f}，真实效应为 0 时 DiD 检验的拒绝率 = {rej_did:.4f}")
print(f"    预检验要有 80% 功效需要 δ = {(Z975 + stats.norm.ppf(0.8)) * se_slope:.4f}，那时 DiD 偏差 = {(Z975 + stats.norm.ppf(0.8)) * se_slope * T / 2:.3f}")


def sim_panel(R, N1, N0, T0, T1, delta, tau, sig):
    """Y_it = α_i + λ_t + δ·G_i·(e+1) + τ·G_i·1{e≥0} + ε；e = t − T0 − 1 为相对时间。"""
    N = N1 + N0; T = T0 + T1
    G = np.r_[np.ones(N1), np.zeros(N0)]; e = np.arange(T) - T0
    a = R.normal(0, 1, N)[:, None]; lam = np.cumsum(R.normal(0.1, 0.5, T))[None, :]
    Y = a + lam + delta * G[:, None] * (e[None, :] + 1) + tau * G[:, None] * (e[None, :] >= 0) + sig * R.normal(size=(N, T))
    return Y, G, e


def event_study(Y, G, e):
    """以 e = −1 为基期的逐期 DiD；领先项的 Hotelling T² 联合检验（合并协方差，精确 F 分布）。"""
    base = np.where(e == -1)[0][0]; Dm = Y - Y[:, [base]]
    keep = e != -1; b = Dm[G == 1].mean(0) - Dm[G == 0].mean(0)
    lead = (e <= -2); K = lead.sum(); n1, n0 = (G == 1).sum(), (G == 0).sum()
    S = ((n1 - 1) * np.cov(Dm[G == 1][:, lead].T) + (n0 - 1) * np.cov(Dm[G == 0][:, lead].T)) / (n1 + n0 - 2)
    Sig = S * (1 / n1 + 1 / n0); T2 = b[lead] @ np.linalg.solve(Sig, b[lead])
    n = n1 + n0; Fst = (n - K - 1) / (K * (n - 2)) * T2
    return b, stats.f.sf(Fst, K, n - K - 1)


# 事件研究的逐期 DiD 与 TWFE 事件研究回归完全相同（共同处理时点）
Y, G, e = sim_panel(rng, N1, N0, T0, T1, 0.15, 1.0, sig)
b_es, _ = event_study(Y, G, e)
Dum = np.stack([G[:, None] * (e[None, :] == k) for k in e if k != -1], -1).reshape(-1, T - 1)
coef = np.linalg.lstsq(np.c_[np.stack([twoway_demean(Dum[:, j].reshape(N1 + N0, T)).ravel() for j in range(T - 1)], 1)],
                       twoway_demean(Y).ravel(), rcond=None)[0]
print(f"    逐期 DiD 与 TWFE 事件研究回归系数的最大差 = {np.max(np.abs(coef - b_es[e != -1])):.2e}")

R_ = 4000; rej_p = rej_d = 0
for r in range(R_):
    Y, G, e = sim_panel(rng, N1, N0, T0, T1, delta, 0.0, sig)
    slope = (Y[:, :T0] - Y[:, :T0].mean(1, keepdims=True)) @ (tpre - tpre.mean()) / Sxx
    rej_p += stats.ttest_ind(slope[G == 1], slope[G == 0]).pvalue < 0.05
    dd = Y[:, T0:].mean(1) - Y[:, :T0].mean(1)
    rej_d += stats.ttest_ind(dd[G == 1], dd[G == 0]).pvalue < 0.05
print(f"    蒙特卡洛 {R_} 次（t 检验，估计方差）：预趋势检验拒绝率 {rej_p / R_:.4f}，DiD 拒绝率 {rej_d / R_:.4f}")
print("    Roth 的条件偏差：以 e=−1 为基期，事后各期平均 β̂_post；真实效应 0")
for dl in [0.0, 0.1, 0.2, 0.3]:
    post_all, passed = [], []
    for r in range(2000):
        Y, G, e = sim_panel(rng, N1, N0, T0, T1, dl, 0.0, sig)
        b, p = event_study(Y, G, e)
        post_all.append(b[e >= 0].mean()); passed.append(p > 0.05)
    post_all, passed = np.array(post_all), np.array(passed)
    print(f"      δ={dl:.1f}：通过率 {passed.mean():.3f}；β̂_post 均值 全部 {post_all.mean():+.3f}，"
          f"通过者 {post_all[passed].mean():+.3f}（理论 {dl * (T1 + 1) / 2:.3f}）")

# =====================================================================
print("\n[2] 手算算例：2 组 3 期，早组 E 在第 2 期、晚组 L 在第 3 期开始处理")
D = np.array([[0, 1, 1], [0, 0, 1]], float)
Dt = twoway_demean(D); w = Dt / np.sum(Dt ** 2)
print(f"    两向去均值后的 D̃：E 行 {Dt[0]}，L 行 {Dt[1]}；Σ D̃² = {np.sum(Dt ** 2):.4f}")
print(f"    处理单元格的 TWFE 权重：E2 = {w[0, 1]:+.3f}，E3 = {w[0, 2]:+.3f}，L3 = {w[1, 2]:+.3f}（和 = {w[D == 1].sum():.3f}）")
tauM = np.array([[0, 1, 4], [0, 0, 1]], float)          # 效应随暴露时间增长：τ(0)=1，τ(1)=4
Y2 = np.array([[5.0], [3.0]]) + np.array([[0.0, 1.0, 2.0]]) + tauM * D
X = np.c_[np.ones(6), np.repeat([0, 1], 3), np.tile([0, 1, 0], 2), np.tile([0, 0, 1], 2), D.ravel()]
b_ols = np.linalg.lstsq(X, Y2.ravel(), rcond=None)[0]
print(f"    τ_E2 = 1，τ_E3 = 4，τ_L3 = 1：TWFE 回归 τ̂ = {b_ols[-1]:+.4f}；FWL 权重公式 Σ w·τ = {np.sum(w * tauM):+.4f}；真实平均 {tauM[D == 1].mean():.4f}")
b_el = (Y2[0, 1] - Y2[0, 0]) - (Y2[1, 1] - Y2[1, 0])
b_le = (Y2[1, 2] - Y2[1, 1]) - (Y2[0, 2] - Y2[0, 1])
print(f"    Bacon：早 vs 晚（晚作对照）= {b_el:+.3f}；晚 vs 早（早作对照）= {b_le:+.3f}；各占 0.5 → {0.5 * b_el + 0.5 * b_le:+.3f}")

# =====================================================================
print("\n[3] 交错处理模拟：3 批上线 + 从未上线，T = 12 期")


def stag_panel(R, sizes, gs, T, h, kappa, sig=1.0):
    """g = 上线期（1..T），np.inf 表示从未上线；τ_g(e) = h_g + κ·e（e ≥ 0）。"""
    g = np.concatenate([np.full(n, gg, float) for n, gg in zip(sizes, gs)])
    hh = np.concatenate([np.full(n, x, float) for n, x in zip(sizes, h)])
    t = np.arange(1, T + 1)[None, :]; ee = t - g[:, None]; Dm = (ee >= 0).astype(float)
    tau = np.where(Dm == 1, hh[:, None] + kappa * ee, 0.0)
    Y = R.normal(0, 1, len(g))[:, None] + 0.3 * t + R.normal(0, 0.5, T)[None, :].cumsum(1) + tau + sig * R.normal(size=(len(g), T))
    return Y, g, Dm, tau


def bacon(Y, g, T):
    t = np.arange(1, T + 1); never = ~np.isfinite(g); grp = sorted(set(g[~never]))
    n = {k: np.mean(g == k) for k in grp}; nU = never.mean(); Db = {k: (T - k + 1) / T for k in grp}
    Dm = (t[None, :] >= g[:, None]).astype(float); VD = np.mean(twoway_demean(Dm) ** 2)
    yb = lambda m, s: Y[m][:, s].mean()
    out = []
    for k in grp:
        if nU > 0:
            pre, post = t < k, t >= k
            b = (yb(g == k, post) - yb(g == k, pre)) - (yb(never, post) - yb(never, pre))
            s = (n[k] + nU) ** 2 * (n[k] / (n[k] + nU)) * (nU / (n[k] + nU)) * Db[k] * (1 - Db[k]) / VD
            out.append(("处理 vs 从未", k, np.inf, s, b))
    for i, k in enumerate(grp):
        for l in grp[i + 1:]:
            nkl = n[k] / (n[k] + n[l]); pre, mid, post = t < k, (t >= k) & (t < l), t >= l
            b1 = (yb(g == k, mid) - yb(g == k, pre)) - (yb(g == l, mid) - yb(g == l, pre))
            s1 = ((n[k] + n[l]) * (1 - Db[l])) ** 2 * nkl * (1 - nkl) * ((Db[k] - Db[l]) / (1 - Db[l])) * ((1 - Db[k]) / (1 - Db[l])) / VD
            b2 = (yb(g == l, post) - yb(g == l, mid)) - (yb(g == k, post) - yb(g == k, mid))
            s2 = ((n[k] + n[l]) * Db[k]) ** 2 * nkl * (1 - nkl) * (Db[l] / Db[k]) * ((Db[k] - Db[l]) / Db[k]) / VD
            out += [("早 vs 晚（晚作对照）", k, l, s1, b1), ("晚 vs 早（早作对照）", l, k, s2, b2)]
    return out


def cs_att(Y, g, T, control="never"):
    """Callaway–Sant'Anna 的 ATT(g,t)：基期 g−1，对照为从未处理或尚未处理的单位。"""
    never = ~np.isfinite(g); res = {}
    for k in sorted(set(g[~never])):
        k = int(k)
        for tt in range(1, T + 1):
            if tt == k - 1 or k - 1 < 1: continue
            C = never if control == "never" else (g > max(tt, k - 1))
            if C.sum() == 0: continue
            res[(k, tt)] = (Y[g == k, tt - 1] - Y[g == k, k - 2]).mean() - (Y[C, tt - 1] - Y[C, k - 2]).mean()
    return res


sizes, gs, T = [20, 20, 20, 30], [3, 6, 9, np.inf], 12
Y, g, Dm, tau = stag_panel(rng, sizes, gs, T, [1, 1, 1, 0], kappa=0.3)
Dtl = twoway_demean(Dm); tw = np.sum(Dtl * Y) / np.sum(Dtl ** 2)
tw_ols = np.linalg.lstsq(np.c_[np.eye(len(g)).repeat(T, 0), np.tile(np.eye(T)[:, 1:], (len(g), 1)), Dm.ravel()], Y.ravel(), rcond=None)[0][-1]
dec = bacon(Y, g, T)
wc = (Dtl / np.sum(Dtl ** 2))[Dm == 1]
print(f"    FWL 单元格权重：处理单元格 {wc.size} 个，其中负权重 {np.sum(wc < 0)} 个，负权重合计 {wc[wc < 0].sum():.4f}")
print(f"    τ_g(e) = 1 + 0.3e：真实 ATT（处理单元格平均）= {tau[Dm == 1].mean():.4f}")
print(f"    TWFE：FWL = {tw:.4f}，含全部虚拟变量的 OLS = {tw_ols:.4f}")
for typ, k, l, s, b in dec:
    print(f"      {typ:<12s} g={k:.0f} 对照={l:.0f}：权重 {s:.4f}，2×2 估计 {b:+.4f}")
print(f"    Σ权重 = {sum(d[3] for d in dec):.6f}；Σ权重×估计 = {sum(d[3] * d[4] for d in dec):.6f}（= TWFE）")
cs = cs_att(Y, g, T)
cells = [(k, tt) for (k, tt) in cs if tt >= k]
wts = np.array([sizes[gs.index(k)] for (k, tt) in cells], float)
att_cs = np.sum(wts * np.array([cs[c] for c in cells])) / wts.sum()
print(f"    Callaway–Sant'Anna（从未处理作对照，按单元格人数加权）ATT = {att_cs:.4f}")
# Sun–Abraham：cohort × 相对时间交互（除 e = −1），从未处理作对照；平衡面板上两向去均值后 OLS
cols, keys = [], []
for k in [3, 6, 9]:
    for ev in range(1 - k, T + 1 - k):
        if ev == -1: continue
        cols.append(twoway_demean(((g[:, None] == k) & (np.arange(1, T + 1)[None, :] - k == ev)).astype(float)).ravel()); keys.append((k, k + ev))
sa = np.linalg.lstsq(np.array(cols).T, twoway_demean(Y).ravel(), rcond=None)[0]
print(f"    Sun–Abraham 的 CATT 与 CS 的 ATT(g,t) 最大差 = {max(abs(sa[i] - cs[keys[i]]) for i in range(len(keys))):.2e}")
# 不同效应动态下的 TWFE
for kap in [-0.2, 0.0, 0.3, 0.6]:
    tws, trs, css = [], [], []
    for r in range(200):
        Y, g, Dm, tau = stag_panel(rng, [20, 20, 20, 0], [3, 6, 9, np.inf], T, [1, 1, 1, 0], kap)
        Dtl = twoway_demean(Dm); tws.append(np.sum(Dtl * Y) / np.sum(Dtl ** 2)); trs.append(tau[Dm == 1].mean())
        c = cs_att(Y, g, T, "notyet"); cc = [(k, tt) for (k, tt) in c if tt >= k]
        css.append([np.mean([c[x] for x in cc]), np.mean([1 + kap * (tt - k) for (k, tt) in cc])])
    css = np.mean(css, 0)
    print(f"    无从未处理组 κ={kap:+.1f}：TWFE {np.mean(tws):+.3f}，真实 ATT {np.mean(trs):.3f}；"
          f"CS（尚未处理作对照，t < 9 的单元格）{css[0]:+.3f}，其真值 {css[1]:+.3f}")
# 动态 TWFE（相对时间虚拟变量）在 cohort 异质时的污染
ev_all = list(range(-8, 10)); ev_all.remove(-1)
tw_dyn, true_th = [], None
for r in range(200):
    Y, g, Dm, tau = stag_panel(rng, [20, 20, 20, 30], [3, 6, 9, np.inf], T, [2.0, 1.0, 0.0, 0], 0.2)
    rel = np.arange(1, T + 1)[None, :] - g[:, None]
    Xe = np.array([twoway_demean((rel == ev).astype(float)).ravel() for ev in ev_all]).T
    tw_dyn.append(np.linalg.lstsq(Xe, twoway_demean(Y).ravel(), rcond=None)[0])
tw_dyn = np.mean(tw_dyn, 0)
print("    cohort 异质（h = 2, 1, 0，κ = 0.2）时动态 TWFE 的系数（200 次平均）与真实 θ(e)：")
for ev in [-5, -3, -2, 0, 2, 5, 8]:
    cs_ = [(k, 2.0 - (k - 3) / 3 + 0.2 * ev) for k in [3, 6, 9] if 1 <= k + ev <= T]
    th = np.mean([v for _, v in cs_]) if ev >= 0 else 0.0
    print(f"      e={ev:+d}：动态 TWFE {tw_dyn[ev_all.index(ev)]:+.3f}，真实 {th:+.3f}")

# =====================================================================
print("\n[4] 合成控制")
y0 = np.array([10.0, 12.0, 14.0]); yA = np.array([8.0, 10.0, 13.0]); yB = np.array([13.0, 15.0, 16.0])
wA = np.sum((y0 - yB) * (yA - yB)) / np.sum((yA - yB) ** 2); wA = np.clip(wA, 0, 1)
syn = yB + wA * (yA - yB); rm = np.sqrt(np.mean((y0 - syn) ** 2))
print(f"    算例：两个对照的闭式解 w_A = 36/59 = {wA:.4f}；处理前合成 = {syn}，RMSPE = {rm:.4f}")
print(f"    事后：处理币 20，A = 14，B = 17 → 合成 {17 - wA * 3:.4f}，τ̂ = {20 - (17 - wA * 3):.4f}")


def simplex_ls(X, y, ridge=0.0):
    """min ||Xw − y||² + ridge·||w||²，w ≥ 0，Σw = 1。用 NNLS + 一行大权重的等式约束。"""
    J = X.shape[1]; M = 1e3 * (1 + np.abs(X).max())
    A = np.vstack([X, np.sqrt(ridge) * np.eye(J), M * np.ones((1, J))]); bb = np.r_[y, np.zeros(J), M]
    return optimize.nnls(A, bb, maxiter=50 * J)[0]


def simplex_pg(X, y, iters=3000):
    """投影梯度（FISTA）+ 单纯形投影（Duchi 等 2008）；页面里的 JavaScript 用同一个算法。"""
    def proj(v):
        u = np.sort(v)[::-1]; css = np.cumsum(u); k = np.nonzero(u * np.arange(1, len(v) + 1) > css - 1)[0][-1]
        return np.maximum(v - (css[k] - 1) / (k + 1), 0)
    L = np.linalg.eigvalsh(X.T @ X).max(); J = X.shape[1]; w = np.ones(J) / J; z = w.copy(); tk = 1.0
    for _ in range(iters):
        wn = proj(z - X.T @ (X @ z - y) / L); tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
        z = wn + (tk - 1) / tn * (wn - w); w, tk = wn, tn
    return w


def factor_panel(R, J, T, c=0.0, sig=0.5):
    """Y_jt = α_j + μ_j·F_t + ε：F 为一个随机游走与一个周期因子；处理单位（第 0 行）的 (α, μ) =
    (1−c)×(三个对照的凸组合) + c×(1.3×对照的逐分量最大值)。c = 0 在凸包内，c = 1 在凸包外。"""
    F = np.c_[np.cumsum(R.normal(0, 1, T)), 3 * np.sin(np.arange(T) / 3)]
    P = np.c_[R.uniform(5, 15, J), R.uniform(0.2, 1.5, (J, 2))]
    idx = R.choice(J, 3, replace=False); wt = R.dirichlet(np.ones(3))
    p0 = (1 - c) * wt @ P[idx] + c * 1.3 * P.max(0)
    PP = np.vstack([p0, P]); Y = PP[:, :1] + PP[:, 1:] @ F.T + sig * R.normal(size=(J + 1, T))
    return Y


J, T0s, T1s = 20, 20, 10
Ysc = factor_panel(rng, J, T0s + T1s); Ysc[0, T0s:] += 3.0
w_nn = simplex_ls(Ysc[1:, :T0s].T, Ysc[0, :T0s]); w_pg = simplex_pg(Ysc[1:, :T0s].T, Ysc[0, :T0s])
cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
w_sq = optimize.minimize(lambda w: np.sum((Ysc[1:, :T0s].T @ w - Ysc[0, :T0s]) ** 2), np.ones(J) / J, bounds=[(0, 1)] * J,
                         constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500}).x
obj = lambda w: np.sum((Ysc[1:, :T0s].T @ w - Ysc[0, :T0s]) ** 2)
print(f"    J={J}，T0={T0s}：目标函数 NNLS {obj(w_nn):.5f}，投影梯度 {obj(w_pg):.5f}，SLSQP {obj(w_sq):.5f}；非零权重个数 {np.sum(w_nn > 1e-4)}")


def sc_ratio(Y, T0, j):
    don = [k for k in range(Y.shape[0]) if k != j]; w = simplex_ls(Y[don, :T0].T, Y[j, :T0]); gap = Y[j] - w @ Y[don]
    return np.sqrt(np.mean(gap[T0:] ** 2)) / np.sqrt(np.mean(gap[:T0] ** 2)), gap


ratios = np.array([sc_ratio(Ysc, T0s, j)[0] for j in range(J + 1)])
print(f"    τ = 3：事后平均差距 {sc_ratio(Ysc, T0s, 0)[1][T0s:].mean():.3f}；RMSPE 比 {ratios[0]:.2f}，排名 {1 + np.sum(ratios[1:] >= ratios[0])}/{J + 1}，"
      f"置换 p = {np.mean(ratios >= ratios[0]):.4f}")
rej = 0
for r in range(200):                                       # 可交换的单位 + 随机指定处理单位：检验的水平
    F = np.c_[np.cumsum(rng.normal(0, 1, 30)), 3 * np.sin(np.arange(30) / 3)]
    P = np.c_[rng.uniform(5, 15, J + 1), rng.uniform(0.2, 1.5, (J + 1, 2))]
    Yx = P[:, :1] + P[:, 1:] @ F.T + 0.5 * rng.normal(size=(J + 1, 30))
    rr = np.array([sc_ratio(Yx, 20, j)[0] for j in range(J + 1)]); rej += np.mean(rr >= rr[0]) <= 0.05
print(f"    τ = 0、单位可交换时置换检验（p ≤ 0.05）的拒绝率 {rej / 200:.3f}（理论 1/21 = {1 / 21:.3f}）")


def ascm(Y, T0, lam_grid=(0.1, 1, 10, 100, 1000)):
    """增广合成控制（Ben-Michael 等 2021）的岭回归版本：用对照单位拟合「事后结果 ~ 事前结果」，
    再用这个结果模型修正合成控制在处理前没拟合好的部分。λ 用留一交叉验证选。"""
    X0, X1 = Y[1:, :T0], Y[0, :T0]; w = simplex_ls(X0.T, X1)
    mu = X0.mean(0); Xc = X0 - mu; Yp = Y[1:, T0:]; ym = Yp.mean(0); K = Xc @ Xc.T; best = None
    for lam in lam_grid:
        H = K @ np.linalg.inv(K + lam * np.eye(len(K)))
        cv = np.mean(((Yp - ym) - H @ (Yp - ym)) ** 2 / (1 - np.diag(H))[:, None] ** 2)
        if best is None or cv < best[0]: best = (cv, lam)
    lam = best[1]; A = Xc.T @ np.linalg.solve(K + lam * np.eye(len(K)), Yp - ym)     # T0 × T1 的岭系数
    sc = Y[0, T0:] - w @ Yp; adj = (X1 - w @ X0) @ A
    return sc.mean(), (sc - adj).mean()


for c in [0.0, 0.5, 1.0]:
    bs = []
    for r in range(150):
        Yx = factor_panel(rng, J, 30, c)
        sc_, as_ = ascm(Yx, 20)
        did = (Yx[0, 20:].mean() - Yx[0, :20].mean()) - (Yx[1:, 20:].mean() - Yx[1:, :20].mean())
        bs.append([sc_, as_, did])
    bs = np.array(bs)
    print(f"    外推程度 c={c:.1f}（τ=0，150 次）：偏差 SC {bs[:, 0].mean():+.3f}，ASCM {bs[:, 1].mean():+.3f}，DiD {bs[:, 2].mean():+.3f}；"
          f"RMSE SC {np.sqrt(np.mean(bs[:, 0] ** 2)):.3f}，ASCM {np.sqrt(np.mean(bs[:, 1] ** 2)):.3f}，DiD {np.sqrt(np.mean(bs[:, 2] ** 2)):.3f}")

# =====================================================================
print("\n[5] 断点回归")
K = lambda u: 1 - u                                         # 三角核（单侧，u ∈ [0, 1]）
mu = [integrate.quad(lambda u: u ** j * K(u), 0, 1)[0] for j in range(5)]
Kstar = lambda u: (mu[2] - mu[1] * u) * K(u) / (mu[0] * mu[2] - mu[1] ** 2)
B = integrate.quad(lambda u: u * u * Kstar(u), 0, 1)[0]; V = integrate.quad(lambda u: Kstar(u) ** 2, 0, 1)[0]
CK = (V / B ** 2) ** 0.2
print(f"    三角核边界等价核：B = ∫u²K* = {B:.4f}，V = ∫K*² = {V:.4f}，C_K = (V/B²)^(1/5) = {CK:.4f}")
n, f0, sd, bm, bp, tau_rd = 2000, 0.5, 1.0, -0.5, 1.5, 1.0
dm2 = 2 * (bp - bm)
h_opt = CK * (2 * sd ** 2 / (f0 * dm2 ** 2)) ** 0.2 * n ** -0.2
ab = lambda h: h * h / 2 * B * dm2; av = lambda h: 2 * sd ** 2 * V / (n * f0 * h)
print(f"    算例：n={n}，f(c)={f0}，σ={sd}，m''₊−m''₋ = {dm2:.0f} → h_MSE = {h_opt:.4f}；"
      f"渐近偏差 {ab(h_opt):+.4f}，SD {np.sqrt(av(h_opt)):.4f}，常规 95% 区间覆盖率 {stats.norm.cdf(Z975 - abs(ab(h_opt)) / np.sqrt(av(h_opt))) - stats.norm.cdf(-Z975 - abs(ab(h_opt)) / np.sqrt(av(h_opt))):.4f}")


def loclin(x, y, h, side):
    """单侧三角核局部线性：返回截距、等价权重 ℓ（截距 = ℓ·y）与残差。"""
    m = (x >= 0) if side > 0 else (x < 0); m &= np.abs(x) < h
    xs, ys = x[m], y[m]; wk = 1 - np.abs(xs) / h
    S0, S1, S2 = wk.sum(), (wk * xs).sum(), (wk * xs * xs).sum()
    ell = wk * (S2 - S1 * xs) / (S0 * S2 - S1 ** 2); a = ell @ ys
    slope = ((wk * xs) @ ys * S0 - S1 * (wk @ ys)) / (S0 * S2 - S1 ** 2)
    return a, ell, ys - a - slope * xs, m


def rd_est(x, y, h):
    ap, lp, rp, _ = loclin(x, y, h, 1); am, lm, rm_, _ = loclin(x, y, h, -1)
    return ap - am, np.sqrt(np.sum(lp ** 2 * rp ** 2) + np.sum(lm ** 2 * rm_ ** 2))


def rd_dgp(R, n, tau=1.0):
    x = R.uniform(-1, 1, n); y = 0.5 * x + np.where(x >= 0, tau + bp * x * x, bm * x * x) + sd * R.normal(size=n)
    return x, y


print("    蒙特卡洛 2000 次：     h     偏差（模拟 / 渐近）   SD（模拟 / 渐近）   覆盖率")
for h in [0.15, 0.3, h_opt, 0.8, 1.0]:
    est = []
    for r in range(2000):
        x, y = rd_dgp(rng, n); est.append(rd_est(x, y, h))
    est = np.array(est); cov = np.mean(np.abs(est[:, 0] - tau_rd) <= Z975 * est[:, 1])
    print(f"      {h:.3f}   {est[:, 0].mean() - tau_rd:+.4f} / {ab(h):+.4f}     {est[:, 0].std():.4f} / {np.sqrt(av(h)):.4f}      {cov:.3f}")
x, y = rd_dgp(rng, n)
nb = np.abs(x) < 0.3
print(f"    对比：h=0.3 窗口内两侧均值之差 = {y[nb & (x >= 0)].mean() - y[nb & (x < 0)].mean():.3f}，局部线性 = {rd_est(x, y, 0.3)[0]:.3f}")


def mccrary(x, h, b=None):
    """McCrary (2008)：细直方图 + 两侧局部线性平滑，θ = ln f₊ − ln f₋，SE = sqrt((24/5)(1/f₊+1/f₋)/(n h))。"""
    n = len(x); b = b or 2 * x.std() * n ** -0.5
    lo, hi = np.floor(x.min() / b) * b, np.ceil(x.max() / b) * b
    edges = np.arange(lo, hi + b / 2, b); cnt = np.histogram(x, edges)[0]; mid = (edges[:-1] + edges[1:]) / 2
    yv = cnt / (n * b); fs = []
    for side in [1, -1]:
        m = (mid >= 0) if side > 0 else (mid < 0); m &= np.abs(mid) < h
        u = mid[m]; wk = 1 - np.abs(u) / h; Xm = np.c_[np.ones(m.sum()), u]
        fs.append(np.linalg.solve(Xm.T @ (wk[:, None] * Xm), Xm.T @ (wk * yv[m]))[0])
    th = np.log(fs[0]) - np.log(fs[1]); se = np.sqrt((24 / 5) * (1 / fs[0] + 1 / fs[1]) / (n * h))
    return th, se


def manip(R, n, p, d=0.1):
    x = R.uniform(-1, 1, n); mv = (x < 0) & (x >= -d) & (R.random(n) < p); x[mv] = R.uniform(0, d / 2, mv.sum()); return x


th0 = np.array([mccrary(rng.uniform(-1, 1, 5000), 0.3) for _ in range(1000)])
print(f"    McCrary（n=5000，h=0.3，无操纵，1000 次）：θ̂ 均值 {th0[:, 0].mean():+.4f}，θ̂ 的 SD {th0[:, 0].std():.4f}，公式 SE 平均 {th0[:, 1].mean():.4f}，"
      f"拒绝率 {np.mean(np.abs(th0[:, 0] / th0[:, 1]) > Z975):.3f}")
for p in [0.1, 0.3]:
    thp = np.array([mccrary(manip(rng, 5000, p), 0.3) for _ in range(500)])
    print(f"      操纵比例 {p:.1f}：θ̂ 均值 {thp[:, 0].mean():+.3f}，拒绝率 {np.mean(np.abs(thp[:, 0] / thp[:, 1]) > Z975):.3f}")


def fuzzy(R, n, jump, tau=2.0):
    """模糊断点：领取概率公式中门槛处的偏移 jump（截断到 [0,1] 之前）；领取意愿与未观测的活跃度 u 相关（自选择）。
    截断使 E[T|X] 在门槛处的真实跳跃 Δ_T 小于 jump，见 true_dT。"""
    x = R.uniform(-1, 1, n); u = R.normal(size=n)
    p = np.clip(0.15 + jump * (x >= 0) + 0.1 * x + 0.5 * u, 0, 1); Tt = (R.random(n) < p).astype(float)
    y = 0.5 * x + tau * Tt + u + 0.5 * R.normal(size=n); return x, Tt, y


def true_dT(d):
    """E[T | X→0+] − E[T | X→0−]：对 u ~ N(0,1) 数值积分截断后的概率。"""
    Ep = lambda a: integrate.quad(lambda u: np.clip(a + 0.5 * u, 0, 1) * stats.norm.pdf(u), -10, 10, points=[-2 * a, 2 * (1 - a)])[0]
    return Ep(0.15 + d) - Ep(0.15)


def fuzzy_est(x, Tt, y, h):
    ay_p, ly_p, ry_p, mp = loclin(x, y, h, 1); ay_m, ly_m, ry_m, mm = loclin(x, y, h, -1)
    at_p, _, rt_p, _ = loclin(x, Tt, h, 1); at_m, _, rt_m, _ = loclin(x, Tt, h, -1)
    dY, dT = ay_p - ay_m, at_p - at_m; tf = dY / dT
    vY = np.sum(ly_p ** 2 * ry_p ** 2) + np.sum(ly_m ** 2 * ry_m ** 2); vT = np.sum(ly_p ** 2 * rt_p ** 2) + np.sum(ly_m ** 2 * rt_m ** 2)
    cYT = np.sum(ly_p ** 2 * ry_p * rt_p) + np.sum(ly_m ** 2 * ry_m * rt_m)
    se = np.sqrt(vY - 2 * tf * cYT + tf ** 2 * vT) / abs(dT)
    return tf, se, dT, dT ** 2 / vT


x, Tt, y = fuzzy(rng, 4000, 0.6); m = np.abs(x) < 0.4
ols = LinearRegression().fit(np.c_[Tt[m], x[m]], y[m]).coef_[0]
print(f"    模糊断点（真效应 2）：窗口 |x| < 0.4 内 OLS = {ols:.3f}（自选择使其偏高）")
for jump in [0.6, 0.1]:
    res = np.array([fuzzy_est(*fuzzy(rng, 4000, jump), 0.4) for _ in range(500)])
    cov = np.mean(np.abs(res[:, 0] - 2) <= Z975 * res[:, 1])
    print(f"      门槛偏移 d={jump}（真实跳跃 Δ_T = {true_dT(jump):.3f}；n=4000，h=0.4，500 次）：第一阶段 F 中位数 {np.median(res[:, 3]):.1f}，"
          f"τ̂ 中位数 {np.median(res[:, 0]):.3f}，四分位距 [{np.percentile(res[:, 0], 25):.2f}, {np.percentile(res[:, 0], 75):.2f}]，Delta 区间覆盖率 {cov:.3f}")

# =====================================================================
print("\n[6] 弱工具变量：Anderson–Rubin 区间")


def ar_set(gam, pi, szz, syy, stt, syt, c):
    """{β0 : (γ̂ − β0 π̂)² Σz² ≤ c (σyy − 2β0 σyT + β0² σTT)} —— 关于 β0 的二次不等式 aβ0² + bβ0 + d ≤ 0。"""
    a = pi * pi * szz - c * stt; b = -2 * gam * pi * szz + 2 * c * syt; d = gam * gam * szz - c * syy
    disc = b * b - 4 * a * d
    if a > 0: return ("区间", (-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a))
    if disc > 0: return ("两条射线之并", (-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a))
    return ("整条实轴", -np.inf, np.inf)


def ar_str(r):
    return r[0] if r[0] == "整条实轴" else f"{r[0]} [{r[1]:.4f}, {r[2]:.4f}]" if r[0] == "区间" else f"{r[0]} (−∞, {r[1]:.4f}] ∪ [{r[2]:.4f}, ∞)"


gam, pi, szz, syy, stt, syt, c = 0.20, 0.25, 100.0, 1.2, 1.0, 0.5, 3.84
bh = gam / pi; suu = syy - 2 * bh * syt + bh ** 2 * stt; se_w = np.sqrt(suu / (pi ** 2 * szz))
print(f"    算例：第一阶段 F = π̂²Σz²/σ_TT = {pi ** 2 * szz / stt:.2f}；2SLS β̂ = γ̂/π̂ = {bh:.3f}，σ̂_uu(β̂) = {suu:.3f}，SE = {se_w:.4f}")
print(f"      Wald 区间 [{bh - 1.96 * se_w:.4f}, {bh + 1.96 * se_w:.4f}]；AR 集合：{ar_str(ar_set(gam, pi, szz, syy, stt, syt, c))}")
print(f"      若第一阶段 π̂ = 0.15（F = {0.15 ** 2 * szz / stt:.2f}）：AR 集合：{ar_str(ar_set(0.12, 0.15, szz, syy, stt, syt, c))}")


def iv_sample(R, n, pi, rho):
    z = R.normal(size=n); uv = R.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
    t = pi * z + uv[:, 1]; y = 0.0 * t + uv[:, 0]; return z - z.mean(), t - t.mean(), y - y.mean()


def iv_stats(z, t, y):
    szz = z @ z; pi = z @ t / szz; gam = z @ y / szz; rt = t - pi * z; ry = y - gam * z; n = len(z)
    return gam, pi, szz, ry @ ry / (n - 2), rt @ rt / (n - 2), ry @ rt / (n - 2)


n = 200; rho = 0.95
print(f"    覆盖率（n={n}，ρ={rho}，真 β = 0，各 2000 次）：")
for EF in [1.5, 3, 5, 10, 20, 50]:
    pi_ = np.sqrt((EF - 1) / n); cw = ca = unb = 0; Fs = []; bs = []
    for r in range(2000):
        gm, p_, sz, sy, st, syt_ = iv_stats(*iv_sample(rng, n, pi_, rho))
        bh = gm / p_; suu = sy - 2 * bh * syt_ + bh ** 2 * st; se = np.sqrt(suu / (p_ ** 2 * sz))
        cw += abs(bh) <= 1.96 * se; Fs.append(p_ ** 2 * sz / st); bs.append(bh)
        ca += (gm ** 2 * sz) <= 3.84 * sy                  # β0 = 0 是否在 AR 集合里
        unb += ar_set(gm, p_, sz, sy, st, syt_, 3.84)[0] != "区间"
    print(f"      E[F]≈{EF:>4}（F 中位数 {np.median(Fs):5.1f}）：Wald {cw / 2000:.3f}，AR {ca / 2000:.3f}，"
          f"AR 无界 {unb / 2000:.3f}，2SLS 中位数 {np.median(bs):+.3f}（OLS 极限 {rho / (1 + pi_ ** 2):.3f}）")

# =====================================================================
print("\n[7] 组合：合成双重差分（Arkhangelsky 等 2021）")


def sdid_weights(Y, Ntr, T0, zeta_mult=1.0):
    """单位权重：带截距、岭惩罚 ζ²T0||ω||² 的单纯形最小二乘；时间权重：带截距的单纯形最小二乘。"""
    Yc, Yt = Y[Ntr:], Y[:Ntr].mean(0)
    sig_ = np.std(np.diff(Yc[:, :T0], axis=1), ddof=1); T1_ = Y.shape[1] - T0
    zeta = zeta_mult * (Ntr * T1_) ** 0.25 * sig_
    Xu = Yc[:, :T0].T; Xu = Xu - Xu.mean(0); yu = Yt[:T0] - Yt[:T0].mean()          # 去时间均值 = 允许截距
    om = simplex_ls(Xu, yu, ridge=zeta ** 2 * T0)
    Xl = Yc[:, :T0]; Xl = Xl - Xl.mean(0); yl = Yc[:, T0:].mean(1); yl = yl - yl.mean()  # 去单位均值
    la = simplex_ls(Xl, yl, ridge=1e-6 * sig_ ** 2 * len(Yc))
    return om, la


def estimators(Y, Ntr, T0, zeta_mult=1.0):
    Yc, Yt = Y[Ntr:], Y[:Ntr].mean(0)
    did = (Yt[T0:].mean() - Yt[:T0].mean()) - (Yc[:, T0:].mean() - Yc[:, :T0].mean())
    w = simplex_ls(Yc[:, :T0].T, Yt[:T0]); sc = (Yt[T0:] - w @ Yc[:, T0:]).mean()
    om, la = sdid_weights(Y, Ntr, T0, zeta_mult)
    sd_ = (Yt[T0:].mean() - la @ Yt[:T0]) - om @ (Yc[:, T0:].mean(1) - Yc[:, :T0] @ la)
    return did, sc, sd_, om, la


def sdid_panel(R, Nco=30, Ntr=5, T0=20, T1=5, trend=0.0, level=0.0, tau=0.0, antic=0.0):
    """Y = α_i + γ_i·trend_t + η_i·cycle_t + ε。对照的 γ ~ U(0, 1)；处理组的 γ 均值高出 trend（破坏平行趋势），
    α 高出 level（处理组在水平上位于对照的凸包外）。antic = 处理前最后一期的预期效应。"""
    T = T0 + T1; t = np.arange(T)
    f1 = 0.15 * t + np.cumsum(R.normal(0, 0.3, T)); f2 = np.sin(t / 2.5)
    N = Nco + Ntr; tr = np.arange(N) < Ntr
    a = R.uniform(0, 5, N) + level * tr; gm = R.uniform(0, 1, N) + trend * tr * R.uniform(0.5, 1, N); et = R.uniform(0, 2, N)
    Y = a[:, None] + gm[:, None] * f1 + et[:, None] * f2 + 0.5 * R.normal(size=(N, T))
    Y[tr, T0:] += tau; Y[tr, T0 - 1] += antic
    return Y


for name, kw in [("平行趋势成立", {}), ("处理组趋势更陡 0.4", {"trend": 0.4}), ("处理组水平高 6（凸包外）", {"level": 6.0}),
                 ("两者都有", {"trend": 0.4, "level": 6.0})]:
    E = np.array([estimators(sdid_panel(rng, **kw), 5, 20)[:3] for _ in range(200)])
    print(f"    {name}：偏差 DiD {E[:, 0].mean():+.3f}，SC {E[:, 1].mean():+.3f}，SDID {E[:, 2].mean():+.3f}；"
          f"RMSE {np.sqrt(np.mean(E[:, 0] ** 2)):.3f} / {np.sqrt(np.mean(E[:, 1] ** 2)):.3f} / {np.sqrt(np.mean(E[:, 2] ** 2)):.3f}")
W = np.array([[*estimators(sdid_panel(rng, trend=0.4, level=6.0), 5, 20)[3:]] for _ in range(100)], dtype=object)
la_last = np.mean([w_[1][-1] for w_ in W]); la_last5 = np.mean([w_[1][-5:].sum() for w_ in W]); nz = np.mean([np.sum(w_[0] > 1e-4) for w_ in W])
print(f"    趋势 + 水平违反设定 100 次平均：λ 最后一期 {la_last:.3f}，最后 5 期 {la_last5:.3f}（均匀 0.05 / 0.25）；非零单位权重 {nz:.1f} / 30")
for zm in [0.0, 1.0, 1e3]:
    E = np.array([estimators(sdid_panel(rng, trend=0.4), 5, 20, zm)[2] for _ in range(150)])
    print(f"    ζ 倍数 {zm:g}：SDID 偏差 {E.mean():+.3f}，RMSE {np.sqrt(np.mean(E ** 2)):.3f}")
for ant in [0.0, 1.0]:
    E = np.array([estimators(sdid_panel(rng, antic=ant), 5, 20)[:3] for _ in range(200)])
    print(f"    预期效应 {ant}：偏差 DiD {E[:, 0].mean():+.3f}，SC {E[:, 1].mean():+.3f}，SDID {E[:, 2].mean():+.3f}")
W0 = [estimators(sdid_panel(rng), 5, 20)[4] for _ in range(100)]
print(f"    无违反设定（与预期效应实验相同）100 次平均：λ 最后一期 {np.mean([w_[-1] for w_ in W0]):.3f}，最后 5 期 {np.mean([w_[-5:].sum() for w_ in W0]):.3f}")
