"""C02 因果推断 II —— 倾向得分（IPW、匹配、双稳健）、双重差分、工具变量、断点回归、合成控制、敏感性分析。
运行：python C02_causal_2.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import LinearRegression, LogisticRegression

rng = np.random.default_rng(202)
sig = lambda z: 1 / (1 + np.exp(-z))

# ---------------------------------------------------------------- [1] 八位用户的 IPW（算例 1）
print("[1] 八位用户：大户 4 人（3 人参加），散户 4 人（1 人参加）；倾向得分取层内参加比例")
big = np.array([1, 1, 1, 1, 0, 0, 0, 0]); T = np.array([1, 1, 1, 0, 1, 0, 0, 0]); Y = np.array([12, 11, 13, 10, 4, 2, 3, 1], float)
e = np.where(big == 1, 0.75, 0.25)
naive = Y[T == 1].mean() - Y[T == 0].mean()
m1 = (T * Y / e).mean(); m0 = ((1 - T) * Y / (1 - e)).mean()
w1, w0 = T / e, (1 - T) / (1 - e)
hajek = (w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum()
strat = 0.5 * (Y[(big == 1) & (T == 1)].mean() - Y[(big == 1) & (T == 0)].mean()) + 0.5 * (Y[(big == 0) & (T == 1)].mean() - Y[(big == 0) & (T == 0)].mean())
print(f"    朴素差 {naive:.3f}；IPW：E[Y(1)] ≈ {m1:.3f}，E[Y(0)] ≈ {m0:.3f}，ATE ≈ {m1 - m0:.3f}；Hájek {hajek:.3f}；分层调整 {strat:.3f}")
print(f"    权重之和：处理组 {w1.sum():.1f}、对照组 {w0.sum():.1f}（都等于 n = 8）")

# ---------------------------------------------------------------- [2] 倾向得分：估计、平衡与各种估计量
print("[2] 5 000 位用户：x1 = log 资产，x2 = 机构账户，x3 = 活跃度；真实 ATE = 0.5，个体效应 0.5 + 0.3·x1")
def make(n, r):
    x1 = r.normal(size=n); x2 = (r.random(n) < 0.3).astype(float); x3 = r.normal(size=n)
    e = sig(-0.3 + 1.2 * x1 + 0.8 * x2 - 0.5 * x3)
    t = (r.random(n) < e).astype(float)
    y0 = 2 + 1.5 * x1 + 1.0 * x2 + 0.5 * x3 + r.normal(size=n)
    tau = 0.5 + 0.3 * x1
    return np.column_stack([x1, x2, x3]), t, y0 + t * tau, e, tau
X, t, y, e_true, tau = make(5000, rng)
def irls(Xd, t, iters=25):
    b = np.zeros(Xd.shape[1])
    for _ in range(iters):
        p = sig(Xd @ b); W = p * (1 - p)
        b = b + np.linalg.solve(Xd.T @ (Xd * W[:, None]), Xd.T @ (t - p))
    return b
Xd = np.column_stack([np.ones(len(t)), X])
b_own = irls(Xd, t)
lr = LogisticRegression(C=1e8, max_iter=2000).fit(X, t)
print(f"    逻辑回归系数（自写 IRLS）{np.round(b_own, 3).tolist()}；sklearn {np.round(np.r_[lr.intercept_, lr.coef_[0]], 3).tolist()}；真值 [-0.3, 1.2, 0.8, -0.5]")
eh = sig(Xd @ b_own)
def smd(x, t, w=None):
    w = np.ones_like(x) if w is None else w
    m1 = np.average(x[t == 1], weights=w[t == 1]); m0 = np.average(x[t == 0], weights=w[t == 0])
    s = np.sqrt((x[t == 1].var() + x[t == 0].var()) / 2)
    return (m1 - m0) / s
wt = np.where(t == 1, 1 / eh, 1 / (1 - eh))
print("    标准化均值差 SMD（加权前 → IPW 加权后）：" + "；".join(f"x{j + 1} {smd(X[:, j], t):+.3f} → {smd(X[:, j], t, wt):+.3f}" for j in range(3)))
ess = lambda w: w.sum() ** 2 / (w ** 2).sum()
print(f"    最大权重 {wt.max():.1f}；有效样本量（处理组 / 对照组）{ess(wt[t == 1]):.0f} / {ess(wt[t == 0]):.0f}，实际 {int(t.sum())} / {int((1 - t).sum())}")
naive2 = y[t == 1].mean() - y[t == 0].mean()
ipw_ht = np.mean(t * y / eh) - np.mean((1 - t) * y / (1 - eh))
ipw_h = np.average(y[t == 1], weights=1 / eh[t == 1]) - np.average(y[t == 0], weights=1 / (1 - eh[t == 0]))
r1 = LinearRegression().fit(X[t == 1], y[t == 1]); r0 = LinearRegression().fit(X[t == 0], y[t == 0])
mu1, mu0 = r1.predict(X), r0.predict(X)
reg = np.mean(mu1 - mu0)
aipw = np.mean(mu1 - mu0 + t * (y - mu1) / eh - (1 - t) * (y - mu0) / (1 - eh))
# 1 对 1 最近邻匹配（倾向得分的 logit，有放回），估计 ATT
lg = np.log(eh / (1 - eh)); ctrl = np.where(t == 0)[0]; trt = np.where(t == 1)[0]
order = np.argsort(lg[ctrl]); sl = lg[ctrl][order]
pos = np.clip(np.searchsorted(sl, lg[trt]), 1, len(sl) - 1)
nn = np.where(np.abs(sl[pos - 1] - lg[trt]) < np.abs(sl[pos] - lg[trt]), pos - 1, pos)
match_att = np.mean(y[trt] - y[ctrl[order[nn]]])
print(f"    朴素差 {naive2:.3f}；IPW（HT）{ipw_ht:.3f}；IPW（Hájek）{ipw_h:.3f}；回归调整 {reg:.3f}；AIPW {aipw:.3f}；真实 ATE {tau.mean():.3f}")
print(f"    最近邻匹配 ATT {match_att:.3f}；真实 ATT {tau[t == 1].mean():.3f}")

# ---------------------------------------------------------------- [3] 双稳健
print("[3] 双稳健：Y(0) = 1 + x + 0.8x² + ε，e(x) = σ(−0.5 + x + 0.5x²)，τ = 1；「错」的模型只用 x、遗漏 x²（各 300 次，n = 1 000）")
def dr_once(r, ps_ok, out_ok, n=1000):
    x = r.normal(size=n); ee = sig(-0.5 + x + 0.5 * x ** 2); tt = (r.random(n) < ee).astype(float)
    yy = 1 + x + 0.8 * x ** 2 + tt + r.normal(size=n)
    Fp = np.column_stack([np.ones(n), x, x ** 2]) if ps_ok else np.column_stack([np.ones(n), x])
    ph = np.clip(sig(Fp @ irls(Fp, tt)), 0.01, 0.99)
    Fo = np.column_stack([x, x ** 2]) if out_ok else x[:, None]
    a1 = LinearRegression().fit(Fo[tt == 1], yy[tt == 1]).predict(Fo); a0 = LinearRegression().fit(Fo[tt == 0], yy[tt == 0]).predict(Fo)
    reg = np.mean(a1 - a0)
    ipw = np.average(yy[tt == 1], weights=1 / ph[tt == 1]) - np.average(yy[tt == 0], weights=1 / (1 - ph[tt == 0]))
    aipw = np.mean(a1 - a0 + tt * (yy - a1) / ph - (1 - tt) * (yy - a0) / (1 - ph))
    return reg, ipw, aipw
for ps_ok, out_ok in [(True, True), (False, True), (True, False), (False, False)]:
    R = np.array([dr_once(rng, ps_ok, out_ok) for _ in range(300)])
    print(f"    倾向模型{'对' if ps_ok else '错'}、结果模型{'对' if out_ok else '错'}：偏差（标准差）回归 {R[:, 0].mean() - 1:+.3f}（{R[:, 0].std():.3f}）"
          f"  IPW {R[:, 1].mean() - 1:+.3f}（{R[:, 1].std():.3f}）  AIPW {R[:, 2].mean() - 1:+.3f}（{R[:, 2].std():.3f}）")

# ---------------------------------------------------------------- [4] 双重差分
print("[4] 双重差分。算例 2：交易所 A 下调手续费，B 不变；日均成交额（百万 USDT）A 50 → 68，B 40 → 48")
print(f"    事后比较 68 − 48 = 20；事前事后 68 − 50 = 18；DiD (68 − 50) − (48 − 40) = {(68 - 50) - (48 - 40)}")
J, Tm, t0, eff = 20, 24, 12, 5.0
treat = np.arange(J) < 10
def panel(r, slope_gap=0.0):
    a = r.normal(50, 8, J) + 6 * treat; g = np.cumsum(r.normal(0, 1, Tm)) + 0.5 * np.arange(Tm)
    Yp = a[:, None] + g[None, :] + slope_gap * treat[:, None] * np.arange(Tm)[None, :] + r.normal(0, 1.5, (J, Tm))
    Yp += eff * (treat[:, None] & (np.arange(Tm)[None, :] >= t0))
    return Yp
Yp = panel(rng)
did = (Yp[treat][:, t0:].mean() - Yp[treat][:, :t0].mean()) - (Yp[~treat][:, t0:].mean() - Yp[~treat][:, :t0].mean())
rows = [(j, s) for j in range(J) for s in range(Tm)]
D = np.zeros((len(rows), 1 + (J - 1) + (Tm - 1) + 1)); yv = np.zeros(len(rows))
for k, (j, s) in enumerate(rows):
    D[k, 0] = 1
    if j: D[k, j] = 1
    if s: D[k, J - 1 + s] = 1
    D[k, -1] = float(treat[j] and s >= t0); yv[k] = Yp[j, s]
twfe = np.linalg.lstsq(D, yv, rcond=None)[0][-1]
print(f"    面板（20 家 × 24 月，10 家在第 12 月处理，真实效应 5）：DiD {did:.3f}；双向固定效应回归 {twfe:.3f}（两者相等）")
biased = [((lambda P: (P[treat][:, t0:].mean() - P[treat][:, :t0].mean()) - (P[~treat][:, t0:].mean() - P[~treat][:, :t0].mean()))(panel(rng, 0.2))) for _ in range(200)]
print(f"    平行趋势被破坏（处理组每月多涨 0.2）：DiD 平均 {np.mean(biased):.3f}，偏差 ≈ 0.2 × 12 = 2.4（前后两段的平均月份相差 12）")

# ---------------------------------------------------------------- [5] 工具变量
print("[5] 工具变量：随机发营销邮件 Z；依从者 40%（效应 1.0）、总是参加者 20%（效应 2.0）、从不参加者 40%")
n5 = 200_000
typ = rng.choice(3, n5, p=[0.4, 0.2, 0.4])            # 0 依从者 1 总是 2 从不
U = rng.normal(size=n5) + 1.0 * (typ == 1) - 0.5 * (typ == 2)
Z = (rng.random(n5) < 0.5).astype(float)
Tz = np.where(typ == 1, 1.0, np.where(typ == 2, 0.0, Z))
tau_i = np.where(typ == 0, 1.0, np.where(typ == 1, 2.0, 0.5))
Y5 = 2 + tau_i * Tz + 2 * U + rng.normal(size=n5)
ols = np.polyfit(Tz, Y5, 1)[0]
itt = Y5[Z == 1].mean() - Y5[Z == 0].mean(); fs = Tz[Z == 1].mean() - Tz[Z == 0].mean()
Zd = np.column_stack([np.ones(n5), Z]); Td = np.column_stack([np.ones(n5), Tz])
b2sls = np.linalg.solve(Zd.T @ Td, Zd.T @ Y5)[1]
print(f"    OLS {ols:.3f}；ITT {itt:.3f}；第一阶段 {fs:.3f}；Wald = ITT / 第一阶段 = {itt / fs:.3f}；2SLS {b2sls:.3f}；LATE（依从者）= 1.0；ATE = {tau_i.mean():.3f}")
print("    算例 3：Z=1 组参加率 0.6、平均交易量 4.0；Z=0 组参加率 0.2、平均 3.6 → Wald = 0.4 / 0.4 = 1.0")
print("    弱工具变量（T = πZ + v，Y = 0·T + u，Corr(u, v) = 0.8，n = 500，各 2 000 次）：")
for pi in [0.5, 0.15, 0.05]:
    est, Fs = [], []
    for _ in range(2000):
        z = rng.normal(size=500); u, v = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 500).T
        tt = pi * z + v; yy = u
        est.append((z @ yy) / (z @ tt))
        bfs = (z @ tt) / (z @ z); res = tt - bfs * z; Fs.append(bfs ** 2 * (z @ z) / (res @ res / 498))
    est = np.array(est)
    print(f"      π = {pi}：平均第一阶段 F {np.mean(Fs):.1f}；2SLS 中位数 {np.median(est):+.3f}，四分位距 {np.subtract(*np.percentile(est, [75, 25])):.3f}（真值 0，OLS 的极限 0.8/(π²+1) = {0.8 / (pi ** 2 + 1):.3f}）")

# ---------------------------------------------------------------- [6] 断点回归
print("[6] 断点回归：上月交易量 x ≥ 100 万即升为 VIP（手续费更低），真实跳跃 τ = 8")
n6 = 3000
x6 = rng.uniform(40, 160, n6)
f6 = lambda x: 20 + 0.6 * x + 0.004 * (x - 100) ** 2 - 0.00003 * (x - 100) ** 3
y6 = f6(x6) + 8 * (x6 >= 100) + rng.normal(0, 6, n6)
def llr(x, y, c, h):
    def side(m):
        xs, ys = x[m] - c, y[m]; w = np.maximum(0, 1 - np.abs(xs) / h)
        A = np.column_stack([np.ones(len(xs)), xs]) * np.sqrt(w)[:, None]
        return np.linalg.lstsq(A, ys * np.sqrt(w), rcond=None)[0][0]
    return side((x >= c) & (x < c + h)) - side((x < c) & (x > c - h))
for h in [5, 10, 20, 40, 60]:
    print(f"    局部线性（三角核）带宽 h = {h}：跳跃估计 {llr(x6, y6, 100, h):.3f}")
glob = np.linalg.lstsq(np.column_stack([np.ones(n6), x6 >= 100, x6 - 100]), y6, rcond=None)[0][1]
print(f"    全局线性（两侧同斜率）{glob:.3f}：曲率被误当成跳跃")
print(f"    安慰剂断点 c = 80 / 120（h = 20）：{llr(x6, y6, 80, 20):.3f} / {llr(x6, y6, 120, 20):.3f}（应接近 0）")

# ---------------------------------------------------------------- [7] 合成控制
print("[7] 合成控制：某币在第 30 周上线大交易所（共 40 周），15 个未上线的币作为对照池，真实效应 +12")
J7, T7, T0 = 15, 40, 30
f1 = np.cumsum(rng.normal(0, 1, T7)); f2 = np.sin(np.arange(T7) / 4)
lam = rng.uniform(0.3, 1.5, (J7 + 1, 2)); mu = rng.uniform(40, 80, J7 + 1)
Yd = mu[:, None] + lam[:, :1] * 3 * f1[None, :] + lam[:, 1:] * 5 * f2[None, :] + rng.normal(0, 1, (J7 + 1, T7))
Yd[0] = 0.4 * Yd[1] + 0.35 * Yd[2] + 0.25 * Yd[3] + rng.normal(0, 1, T7)
Yd[0, T0:] += 12
def sc_weights(y1, Y0):
    k = Y0.shape[0]
    r = optimize.minimize(lambda w: np.sum((y1 - w @ Y0) ** 2), np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                          constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 500, "ftol": 1e-12})
    return r.x
w = sc_weights(Yd[0, :T0], Yd[1:, :T0])
gap = Yd[0] - w @ Yd[1:]
print(f"    权重最大的三个对照：" + "，".join(f"#{i + 1} {w[i]:.2f}" for i in np.argsort(-w)[:3]) + f"（构造时用的是 #1 0.40、#2 0.35、#3 0.25）")
print(f"    事前 RMSPE {np.sqrt(np.mean(gap[:T0] ** 2)):.2f}；事后平均差距 {gap[T0:].mean():.2f}（真值 12）")
ratios = []
for j in range(J7 + 1):
    others = [k for k in range(J7 + 1) if k != j and k != 0] if j else list(range(1, J7 + 1))
    wj = sc_weights(Yd[j, :T0], Yd[others, :T0]); gj = Yd[j] - wj @ Yd[others]
    ratios.append(np.sqrt(np.mean(gj[T0:] ** 2)) / np.sqrt(np.mean(gj[:T0] ** 2)))
rank = 1 + np.sum(np.array(ratios[1:]) >= ratios[0])
print(f"    安慰剂检验：处理单位的事后 / 事前 RMSPE 比 {ratios[0]:.1f}，在 16 个单位中排第 {rank}，p = {rank / 16:.4f}")

# ---------------------------------------------------------------- [8] 敏感性分析
print("[8] 敏感性：未观测的 U（二元）使 Y 增加 γ，处理组中 U = 1 的比例比对照组高 Δ → 调整后的估计仍偏 γΔ")
n8 = 200_000
U8 = (rng.random(n8) < 0.4).astype(float); x8 = rng.normal(size=n8)
t8 = (rng.random(n8) < sig(-0.5 + x8 + 1.2 * U8)).astype(float)
y8 = 1 + x8 + 0.5 * t8 + 1.5 * U8 + rng.normal(size=n8)
fit = LinearRegression().fit(np.column_stack([t8, x8]), y8).coef_[0]
fitU = LinearRegression().fit(np.column_stack([t8, x8, U8]), y8).coef_[0]
# 线性回归调整了 x 之后，偏差 = γ × (U 对 t 的偏回归系数)
dU = LinearRegression().fit(np.column_stack([t8, x8]), U8).coef_[0]
print(f"    只调整 x：{fit:.3f}；再调整 U：{fitU:.3f}（真值 0.5）；偏差 {fit - 0.5:.3f}；公式 γ × Δ = 1.5 × {dU:.3f} = {1.5 * dU:.3f}")
