"""C04 状态空间模型与卡尔曼滤波 —— 局部水平模型、一维与多维卡尔曼滤波、稳态增益与指数平滑、
RTS 平滑、预测误差分解似然与参数估计、缺失值、局部线性趋势预测、动态 β、离群值。
场景：一个交易稀少的币的「真实价格」只能通过有噪声的成交价观测。
运行：python C04_kalman.py   （Python 3.13+，numpy、scipy）
数据均为模拟，非真实数据。
"""
import numpy as np
from scipy import optimize

rng = np.random.default_rng(404)


def kf_local_level(y, q, r, m0=0.0, P0=1e7):
    """局部水平模型的卡尔曼滤波。y 中的 nan 视为缺失。返回预测与滤波的均值、方差、增益、对数似然。"""
    n = len(y)
    mp, Pp, mf, Pf, K = (np.empty(n) for _ in range(5))
    m, P, ll = m0, P0, 0.0
    for t in range(n):
        mp[t], Pp[t] = m, P + q                     # 预测：x_t | y_{1:t-1}
        if np.isnan(y[t]):
            m, P, K[t] = mp[t], Pp[t], 0.0
        else:
            S = Pp[t] + r
            K[t] = Pp[t] / S
            v = y[t] - mp[t]
            m, P = mp[t] + K[t] * v, (1 - K[t]) * Pp[t]
            if t > 0:                                # 第一期的扩散先验不计入似然
                ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
        mf[t], Pf[t] = m, P
    return mp, Pp, mf, Pf, K, ll


def rts(mp, Pp, mf, Pf):
    """局部水平模型（F = 1）的 Rauch–Tung–Striebel 平滑。"""
    n = len(mf)
    ms, Ps = mf.copy(), Pf.copy()
    for t in range(n - 2, -1, -1):
        J = Pf[t] / Pp[t + 1]
        ms[t] = mf[t] + J * (ms[t + 1] - mp[t + 1])
        Ps[t] = Pf[t] + J * J * (Ps[t + 1] - Pp[t + 1])
    return ms, Ps


def kf(y, F, H, Q, R, m0, P0):
    """一般的线性高斯卡尔曼滤波：x_t = F x_{t-1} + w，y_t = H x_t + v。"""
    m, P, out = m0, P0, []
    for yt in y:
        m, P = F @ m, F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        m = m + K @ (np.atleast_1d(yt) - H @ m)
        P = (np.eye(len(m)) - K @ H) @ P
        out.append((m.copy(), P.copy()))
    return out


# ---------------------------------------------------------------- [1] 手算算例
print("[1] 算例：m₀ = 100，P₀ = 4，q = 1，r = 4，观测 y = 103, 101, 106")
m, P = 100.0, 4.0
for t, yt in enumerate([103.0, 101.0, 106.0], 1):
    Pm = P + 1
    K = Pm / (Pm + 4)
    m_new = m + K * (yt - m)
    P_new = (1 - K) * Pm
    print(f"    t={t}：预测 m⁻ = {m:.4f}，P⁻ = {P:.4f} + 1 = {Pm:.4f}；K = {Pm:.4f}/({Pm:.4f}+4) = {K:.4f}；"
          f"新息 {yt - m:+.4f}；m = {m_new:.4f}，P = {P_new:.4f}")
    m, P = m_new, P_new
mp1, Pp1, mf1, Pf1, _, _ = kf_local_level(np.array([103.0, 101.0, 106.0]), 1.0, 4.0, m0=100.0, P0=4.0)
ms1, Ps1 = rts(mp1, Pp1, mf1, Pf1)
J2 = Pf1[1] / Pp1[2]
print(f"    RTS 平滑：t=3 平滑 = 滤波 = {ms1[2]:.4f}；t=2：J = P₂/P₃⁻ = {Pf1[1]:.4f}/{Pp1[2]:.4f} = {J2:.4f}，"
      f"m₂ˢ = {mf1[1]:.4f} + J({ms1[2]:.4f} − {mp1[2]:.4f}) = {ms1[1]:.4f}，P₂ˢ = {Ps1[1]:.4f}；t=1：m₁ˢ = {ms1[0]:.4f}，P₁ˢ = {Ps1[0]:.4f}")

# ---------------------------------------------------------------- [2] 模拟与稳态
print("[2] 局部水平模型：x_t = x_{t-1} + w（q = 0.5），y_t = x_t + v（r = 4），n = 300")
n, q, r = 300, 0.5, 4.0
x = 100 + np.cumsum(rng.normal(0, np.sqrt(q), n))
y = x + rng.normal(0, np.sqrt(r), n)
# 初值为了简单取 m₀ = y[0]、P₀ = r，第一个观测被用了两次：开头几期的方差偏小，几期后影响消失
mp, Pp, mf, Pf, K, ll = kf_local_level(y, q, r, m0=y[0], P0=r)
ms, Ps = rts(mp, Pp, mf, Pf)
rm = lambda a: np.sqrt(np.mean((a - x) ** 2))
print(f"    RMSE：直接用观测 {rm(y):.3f}；滤波 {rm(mf):.3f}；平滑 {rm(ms):.3f}")
print(f"    滤波 95% 区间覆盖率 {np.mean(np.abs(mf - x) <= 1.96 * np.sqrt(Pf)):.3f}；平滑 {np.mean(np.abs(ms - x) <= 1.96 * np.sqrt(Ps)):.3f}")
Pss = (q + np.sqrt(q * q + 4 * q * r)) / 2
Kss = Pss / (Pss + r)
print(f"    稳态：P⁻ = (q + √(q²+4qr))/2 = {Pss:.4f}，K = {Kss:.4f}；滤波最后一期 K = {K[-1]:.4f}")
ew = np.empty(n); ew[0] = y[0]
for t in range(1, n):
    ew[t] = ew[t - 1] + Kss * (y[t] - ew[t - 1])
print(f"    指数平滑（α = K_ss）与滤波均值在 t ≥ 50 的最大差 {np.max(np.abs(ew[50:] - mf[50:])):.2e}")
for ratio in [0.01, 0.1, 1, 10]:
    Pr = (ratio + np.sqrt(ratio * ratio + 4 * ratio)) / 2
    print(f"    信噪比 q/r = {ratio:<5}：稳态增益 K = {Pr / (Pr + 1):.4f}")
th = -(1 - Kss)
print(f"    等价 ARIMA(0,1,1)：θ = −(1 − K) = {th:.4f}；Δy 的一阶自相关 θ/(1+θ²) = {th / (1 + th * th):.4f}，"
      f"由模型 −r/(q+2r) = {-r / (q + 2 * r):.4f}")

# ---------------------------------------------------------------- [3] 一般卡尔曼滤波 = 联合高斯的条件期望
print("[3] 一般形式的滤波与「直接对联合高斯求条件分布」一致（T = 6）")
T6 = 6
F = np.array([[1.0]]); H = np.array([[1.0]]); Q = np.array([[q]]); R = np.array([[r]])
y6 = y[:T6]
out = kf(y6, F, H, Q, R, np.array([100.0]), np.array([[9.0]]))
# 联合分布：x_t = x_0 + Σ w，x_0 ~ N(100, 9)
idx = np.arange(1, T6 + 1)
Cx = 9.0 + q * np.minimum.outer(idx, idx)            # Cov(x_s, x_t)
Cy = Cx + r * np.eye(T6)
cond_mean = 100 + Cx[-1] @ np.linalg.solve(Cy, y6 - 100)
cond_var = Cx[-1, -1] - Cx[-1] @ np.linalg.solve(Cy, Cx[-1])
print(f"    滤波 E[x₆ | y₁:₆] = {out[-1][0][0]:.6f}，Var = {out[-1][1][0, 0]:.6f}")
print(f"    联合高斯条件分布 E = {cond_mean:.6f}，Var = {cond_var:.6f}")
mp6, Pp6, mf6, Pf6, _, _ = kf_local_level(y6, q, r, m0=100.0, P0=9.0)
ms6, Ps6 = rts(mp6, Pp6, mf6, Pf6)
sm_mean = 100 + Cx[2] @ np.linalg.solve(Cy, y6 - 100)
print(f"    RTS 平滑 E[x₃ | y₁:₆] = {ms6[2]:.6f}；联合高斯 = {sm_mean:.6f}")

# ---------------------------------------------------------------- [4] 极大似然估计 q、r
print("[4] 预测误差分解似然：对 (log q, log r) 最大化")
negll = lambda th: -kf_local_level(y, np.exp(th[0]), np.exp(th[1]), m0=y[0], P0=1e7)[5]
res = optimize.minimize(negll, x0=[0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
qh, rh = np.exp(res.x)
print(f"    MLE：q̂ = {qh:.3f}（真值 {q}），r̂ = {rh:.3f}（真值 {r}）；最大对数似然 {-res.fun:.2f}")
print(f"    在真值处的对数似然 {-negll(np.log([q, r])):.2f}；q 放大 10 倍 {-negll(np.log([10 * q, r])):.2f}；q 缩小 10 倍 {-negll(np.log([q / 10, r])):.2f}")
est = []
for _ in range(100):
    xx = 100 + np.cumsum(rng.normal(0, np.sqrt(q), n)); yy = xx + rng.normal(0, np.sqrt(r), n)
    f = lambda th: -kf_local_level(yy, np.exp(th[0]), np.exp(th[1]), m0=yy[0], P0=1e7)[5]
    est.append(np.exp(optimize.minimize(f, [0.0, 0.0], method="Nelder-Mead").x))
est = np.array(est)
print(f"    100 次重复（n = 300）：q̂ 中位数 {np.median(est[:, 0]):.3f}，四分位 [{np.quantile(est[:, 0], 0.25):.3f}, {np.quantile(est[:, 0], 0.75):.3f}]；"
      f"r̂ 中位数 {np.median(est[:, 1]):.3f}")

# ---------------------------------------------------------------- [5] 缺失值
print("[5] 缺失值：第 120–159 期没有成交（40 期缺失），另随机缺失 20%")
ym = y.copy(); ym[120:160] = np.nan
ym[rng.random(n) < 0.2] = np.nan
mp5, Pp5, mf5, Pf5, _, _ = kf_local_level(ym, q, r, m0=y[0], P0=r)
ms5, Ps5 = rts(mp5, Pp5, mf5, Pf5)
gap = slice(120, 160)
print(f"    缺口内滤波 sd 从 {np.sqrt(Pf5[119]):.3f} 增长到 {np.sqrt(Pf5[159]):.3f}（每期方差 +q）；平滑 sd 最大 {np.sqrt(Ps5[gap]).max():.3f}")
print(f"    缺口内 RMSE：滤波 {np.sqrt(np.mean((mf5[gap] - x[gap]) ** 2)):.3f}，平滑 {np.sqrt(np.mean((ms5[gap] - x[gap]) ** 2)):.3f}")

# ---------------------------------------------------------------- [6] 局部线性趋势与预测
print("[6] 局部线性趋势：水平 μ_t = μ_{t-1} + ν_{t-1} + w，斜率 ν_t = ν_{t-1} + ζ；预测区间随步长变宽")
F2 = np.array([[1.0, 1.0], [0.0, 1.0]]); H2 = np.array([[1.0, 0.0]])
Q2 = np.diag([0.2, 0.02 ** 2]); R2 = np.array([[2.0]])
mu, nu, ys = 50.0, 0.1, []
for t in range(150):
    mu, nu = mu + nu + rng.normal(0, np.sqrt(0.2)), nu + rng.normal(0, 0.02)
    ys.append(mu + rng.normal(0, np.sqrt(2.0)))
out2 = kf(ys, F2, H2, Q2, R2, np.array([ys[0], 0.0]), np.diag([10.0, 1.0]))
m2, P2 = out2[-1]
for h in [1, 10, 30]:
    Fh = np.linalg.matrix_power(F2, h); Ph = Fh @ P2 @ Fh.T
    for k in range(h):
        Fk = np.linalg.matrix_power(F2, k); Ph = Ph + Fk @ Q2 @ Fk.T
    print(f"    h = {h:>2}：预测均值 {(Fh @ m2)[0]:.2f}，95% 区间半宽 {1.96 * np.sqrt(Ph[0, 0] + 2.0):.2f}")
print(f"    最后一期的斜率估计 {m2[1]:.3f} ± {np.sqrt(P2[1, 1]):.3f}（真值 {nu:.3f}）")

# ---------------------------------------------------------------- [7] 动态 β
print("[7] 动态 β：山寨币收益 = β_t × BTC 收益 + 噪声；β 从 0.8 缓慢升到 1.2，第 350 天跳到 1.8")
N = 500
xb = rng.normal(0, 0.03, N)
beta = np.r_[np.linspace(0.8, 1.2, 350), np.full(150, 1.8)]
ya = beta * xb + rng.normal(0, 0.02, N)
def kf_beta(qb, rb):
    b, Pb, bk, ll = 1.0, 1.0, np.empty(N), 0.0
    for t in range(N):
        Pb += qb
        S = xb[t] ** 2 * Pb + rb
        v = ya[t] - xb[t] * b
        Kb = Pb * xb[t] / S
        b += Kb * v
        Pb -= Kb * xb[t] * Pb
        bk[t] = b
        if t >= 5:
            ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
    return bk, ll
resb = optimize.minimize(lambda th: -kf_beta(np.exp(th[0]), np.exp(th[1]))[1], [np.log(1e-3), np.log(4e-4)], method="Nelder-Mead")
qb, rb = np.exp(resb.x)
print(f"    极大似然：√q̂_β = {np.sqrt(qb):.4f}，√r̂ = {np.sqrt(rb):.4f}（真实噪声 sd 0.02）")
bk = kf_beta(qb, rb)[0]
def roll(w):
    out = np.full(N, np.nan)
    for t in range(w - 1, N):
        xs, ysl = xb[t - w + 1:t + 1], ya[t - w + 1:t + 1]
        out[t] = xs @ ysl / (xs @ xs)
    return out
rr = lambda a: np.sqrt(np.nanmean((a[90:] - beta[90:]) ** 2))
r30, r90 = roll(30), roll(90)
print(f"    RMSE（t ≥ 90）：卡尔曼（MLE 参数）{rr(bk):.3f}；滚动 30 天 OLS {rr(r30):.3f}；滚动 90 天 OLS {rr(r90):.3f}")
for sq in [0.005, 0.02, 0.05]:
    print(f"    卡尔曼 √q_β = {sq}：RMSE {rr(kf_beta(sq ** 2, rb)[0]):.3f}")
def lag_to(a, thr=1.6):
    k = np.argmax(a[350:] > thr)
    return k if a[350 + k] > thr else None
print(f"    跳变后 β 估计超过 1.6 所需天数：卡尔曼 {lag_to(bk)}，滚动 30 天 {lag_to(r30)}，滚动 90 天 {lag_to(r90)}")

# ---------------------------------------------------------------- [8] 离群值
print("[8] 离群值：第 100 期出现一笔错误成交（观测 +25）")
yo = y.copy(); yo[100] += 25
_, _, mfo, _, Ko, _ = kf_local_level(yo, q, r, m0=y[0], P0=r)
print(f"    第 100 期滤波均值被拉动 {mfo[100] - mf[100]:+.3f}（= K × 25 = {Kss * 25:.3f}），第 110 期仍偏 {mfo[110] - mf[110]:+.3f}")
# Huber 化的新息：|v| > c√S 时截断
c = 2.5
m, P, mh = y[0], r, np.empty(n)
for t in range(n):
    Pm = P + q; S = Pm + r; Kt = Pm / S; v = yo[t] - m
    v = np.clip(v, -c * np.sqrt(S), c * np.sqrt(S))
    m, P = m + Kt * v, (1 - Kt) * Pm
    mh[t] = m
print(f"    新息截断在 ±{c}√S 的稳健滤波：第 100 期偏 {mh[100] - mf[100]:+.3f}；整体 RMSE：普通 {rm(mfo):.3f}，稳健 {rm(mh):.3f}")
