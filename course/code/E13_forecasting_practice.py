"""E13 预测实务：基线与评分、STL、指数平滑（ETS）、日历与外部变量、间歇序列、层级预测（MinT）、成批预测。

只用 numpy / scipy。
STL、ETS、Holt–Winters、Croston、MinT 都从定义写起。数据全部模拟，全章共用四组设定：
  A 小时成交量（百万美元 / 小时）：日内 + 周内两重周期，中等市值的币平均每小时约 2；
  B 日活跃地址（万）：有趋势，一周一个来回，水平约 50；
  C 小币种每小时清算次数：大多数小时是 0；
  D 日成交量（百万美元 / 天）：24 个币 × 3 家交易所，最大的币约是最小的几百倍。
"""
import numpy as np
from scipy import optimize
from scipy.signal import lfilter

np.set_printoptions(precision=4, suppress=True, linewidth=150)
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
mae = lambda e: float(np.mean(np.abs(e)))


# ================================================================
# 数据 A：小时成交量。log V = 水平(随机游走) + 日内形状 + 周末效应 + AR(1) 噪声
def day_shape(h):
    return 0.35 * np.cos(2 * np.pi * (h - 15) / 24) + 0.12 * np.cos(4 * np.pi * (h - 15) / 24)


WEEK = np.array([0.08, 0.10, 0.10, 0.08, 0.04, -0.23, -0.17])          # 周一到周日，加起来是 0


def sim_hourly(rng, weeks=12, sig_lv=0.012, phi=0.7, sig_u=0.18):
    n = weeks * 168
    t = np.arange(n)
    lv = np.log(2.0) + np.cumsum(rng.normal(0, sig_lv, n))
    u = np.zeros(n)
    e = rng.normal(0, sig_u, n)
    u[0] = e[0] / np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        u[i] = phi * u[i - 1] + e[i]
    D, W = day_shape(t % 24), WEEK[(t // 24) % 7]
    return dict(y=np.exp(lv + D + W + u), lv=lv, D=D, W=W, u=u, t=t)


print("[1] 四条基线：40 个币的小时成交量，12 周，后 5 周做滚动起点评估（每天 0 点出发，预测未来 168 小时）")
rng = np.random.default_rng(1301)
A = [sim_hourly(rng) for _ in range(40)]
ORIG = np.arange(7 * 168, 11 * 168 + 1, 24)


def baselines(y, T, H):
    """y[:T] 是已知历史。返回五种基线的 H 步预测。"""
    h = np.arange(1, H + 1)
    past = y[:T]
    return {"历史平均": np.full(H, past[-28 * 24:].mean()), "朴素": np.full(H, past[-1]),
            "漂移": past[-1] + h * (past[-1] - past[0]) / (T - 1),
            "季节朴素24": past[T - 24 + (h - 1) % 24], "季节朴素168": past[T - 168 + (h - 1) % 168]}


buckets = [("1–6 小时", 0, 6), ("7–24 小时", 6, 24), ("第 2–7 天", 24, 168)]
acc = {}
for a in A:
    y = a["y"]
    scale = np.mean(np.abs(y[24:7 * 168] - y[:7 * 168 - 24]))              # MASE 的分母：训练期里「昨天同一小时」的平均绝对误差
    per = {}
    for T in ORIG:
        for k, f in baselines(y, T, 168).items():
            per.setdefault(k, []).append(np.abs(y[T:T + 168] - f) / scale)
    for k, v in per.items():
        v = np.mean(v, 0)
        acc.setdefault(k, []).append([v[a_:b_].mean() for _, a_, b_ in buckets])
print("    MASE（分母 = 前 7 周里季节朴素24 的平均绝对误差，m = 24），括号里是 40 个币之间的标准误")
print("    " + "方法".ljust(8) + "".join(b[0].rjust(16) for b in buckets))
for k, v in acc.items():
    v = np.array(v)
    print("    " + k.ljust(8) + "".join(f"{m:10.3f} ({s:.3f})" for m, s in zip(v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v)))))
df = np.array(acc["季节朴素24"]) - np.array(acc["季节朴素168"])                 # 同一个币上两种方法相减，再看 40 个差值
print("    逐币相减，季节朴素24 − 季节朴素168：" + "，".join(f"{b[0]} {m:.3f}（标准误 {s:.3f}）" for b, m, s in zip(buckets, df.mean(0), df.std(0, ddof=1) / np.sqrt(len(df)))))

# ================================================================
print("\n[2] 误差怎么记分")
tr, te, fc = np.array([10, 12, 9, 13, 11.]), np.array([14, 10.]), np.array([12, 12.])
q1, q2 = np.mean(np.abs(np.diff(tr))), np.mean(np.diff(tr) ** 2)
e = te - fc
print(f"    算例 1：分母 平均绝对差 {q1:.3f}、平均平方差 {q2:.3f}；MASE = {mae(e) / q1:.4f}，RMSSE = {np.sqrt(np.mean(e ** 2) / q2):.4f}，"
      f"MAPE = {np.mean(np.abs(e) / te) * 100:.2f}%（两天分别 {abs(e[0]) / te[0] * 100:.1f}%、{abs(e[1]) / te[1] * 100:.1f}%），sMAPE = {np.mean(200 * np.abs(e) / (te + fc)):.2f}%")
sg = 0.6
Z = np.random.default_rng(1302).normal(size=400_000)
Y = np.exp(sg * Z)                                                          # 中位数 1 的对数正态
ks = np.linspace(0.4, 2.2, 361)
Ysub = Y[:60_000]
best = {}
for nm, f in [("MSE", lambda k: np.mean((Ysub - k) ** 2)), ("MAE", lambda k: np.mean(np.abs(Ysub - k))),
              ("MAPE", lambda k: np.mean(np.abs(Ysub - k) / Ysub)), ("sMAPE", lambda k: np.mean(2 * np.abs(Ysub - k) / (Ysub + k)))]:
    best[nm] = ks[np.argmin([f(k) for k in ks])]
print(f"    对数正态（中位数 1，σ = {sg}）下，让各指标最小的常数预测：" + "，".join(f"{k} {v:.3f}" for k, v in best.items()))
print(f"    理论值：均值 e^(σ²/2) = {np.exp(sg ** 2 / 2):.3f}，中位数 1，MAPE 对应 e^(−σ²) = {np.exp(-sg ** 2):.3f}")
print(f"    实际值为 0 时 sMAPE：报 0.01 得 {200 * 0.01 / 0.01:.0f}%，报 100 也得 {200 * 100 / 100:.0f}%")


# ================================================================
def loess(y, q, xout=None, rw=None):
    """等距点 0..n−1 上的局部线性回归（三次方核），返回 xout 处的拟合值；rw 是稳健权重。"""
    n = len(y)
    xo = np.arange(n, dtype=float) if xout is None else np.asarray(xout, float)
    rw = np.ones(n) if rw is None else rw
    k = min(q, n)
    lo = np.clip(np.round(xo - (k - 1) / 2).astype(int), 0, n - k)
    idx = lo[:, None] + np.arange(k)[None, :]
    d = idx - xo[:, None]
    hmax = np.abs(d).max(1) * (1.0 if q <= n else q / n)                     # 窗口比数据还长时，把带宽按比例放大
    w = np.clip(1 - np.clip(np.abs(d) / (hmax[:, None] * 1.0001), 0, 1) ** 3, 0, None) ** 3 * rw[idx]
    yy = y[idx]
    s0, s1, s2 = w.sum(1), (w * d).sum(1), (w * d * d).sum(1)
    t0, t1 = (w * yy).sum(1), (w * d * yy).sum(1)
    det = s0 * s2 - s1 ** 2
    return np.where(det > 1e-10 * s0 ** 2, (s2 * t0 - s1 * t1) / np.where(det == 0, 1, det), t0 / np.where(s0 == 0, 1, s0))


ma = lambda x, k: np.convolve(x, np.ones(k) / k, "valid")
odd = lambda v: int(np.ceil(v)) | 1


def stl(y, m, n_s=7, n_t=None, n_i=2, n_o=0):
    """Cleveland 等 (1990) 的 STL。m：周期；n_s：季节窗口；n_t：趋势窗口；n_i / n_o：内 / 外循环次数。"""
    n = len(y)
    n_t = odd(1.5 * m / (1 - 1.5 / n_s)) if n_t is None else n_t
    n_l = odd(m)
    T, S, rw = np.zeros(n), np.zeros(n), np.ones(n)
    for outer in range(n_o + 1):
        for _ in range(n_i):
            det = y - T                                                         # 1 去趋势
            C = np.zeros(n + 2 * m)
            for j in range(m):                                                  # 2 每个「同一小时 / 同一星期几」单独平滑，两端各多外推一个周期
                ii = np.arange(j, n, m)
                C[j::m][:len(ii) + 2] = loess(det[ii], n_s, np.arange(-1, len(ii) + 1), rw[ii])
            L = loess(ma(ma(ma(C, m), m), 3), n_l)                              # 3 低通：三次移动平均 + 一次 LOESS
            S = C[m:m + n] - L                                                  # 4 减掉混进季节里的慢变部分
            T = loess(y - S, n_t, rw=rw)                                        # 5 去季节后平滑，得到趋势
        if outer < n_o:                                                         # 外循环：残差大的点降权（双平方）
            r = np.abs(y - T - S)
            rw = np.clip(1 - np.clip(r / (6 * np.median(r) + 1e-12), 0, 1) ** 2, 0, None) ** 2
    return T, S, y - T - S


def classical(y, m):
    """经典加法分解：2×m 居中移动平均 + 每个季节位置取平均。"""
    w = np.ones(m) / m if m % 2 else np.r_[0.5, np.ones(m - 1), 0.5] / m
    h = len(w) // 2
    T = np.full(len(y), np.nan)
    T[h:len(y) - h] = np.convolve(y, w, "valid")
    d = y - T
    s = np.array([np.nanmean(d[j::m]) for j in range(m)])
    s -= s.mean()
    S = s[np.arange(len(y)) % m]
    return T, S, y - T - S


def mstl(y, periods, n_s=(11, 15), iters=2, n_o=1):
    """Bandara 等 (2021) 的思路：从短周期到长周期轮流做 STL，每次先把别的周期拿掉。"""
    S = np.zeros((len(periods), len(y)))
    T = None
    for _ in range(iters):
        for i, m in enumerate(periods):
            z = y - S.sum(0) + S[i]
            T, S[i], _r = stl(z, m, n_s=n_s[i], n_o=n_o)
    return T, S, y - S.sum(0) - T


print("\n[3] 分解：经典分解、STL、多重季节 STL（在对数上做加法分解）")
t = np.arange(140)
exact = 3 + 0.02 * t + np.tile(WEEK, 20)
Tx, Sx, Rx = stl(exact, 7, n_s=7)
print(f"    直线趋势 + 严格周期：STL 残差最大 {np.abs(Rx).max():.1e}，趋势最大误差 {np.abs(Tx - 3 - 0.02 * t).max():.1e}")
rng = np.random.default_rng(1303)
out = {k: [] for k in ["经典", "STL", "稳健 STL"]}
for rep in range(200):                                                       # 日数据：周内形状慢慢变大，另有 4 个异常日
    amp = np.linspace(1, 2.2, 140)
    tru_S = amp * np.tile(WEEK, 20) * 1.5
    tru_T = 3 + 0.25 * np.sin(2 * np.pi * t / 140 * 1.3)
    y = tru_T + tru_S + rng.normal(0, 0.06, 140)
    bad = rng.choice(np.arange(10, 130), 4, replace=False)
    y[bad] += rng.choice([-1, 1], 4) * 1.0
    ok = np.ones(140, bool); ok[bad] = False; ok[:4] = ok[-4:] = False
    for k, (T_, S_, R_) in {"经典": classical(y, 7), "STL": stl(y, 7, n_s=9), "稳健 STL": stl(y, 7, n_s=9, n_o=6)}.items():
        out[k].append([rmse((S_ - tru_S)[ok]), rmse((T_ - tru_T)[ok])])
for k, v in out.items():
    v = np.mean(v, 0)
    print(f"    季节形状在变、有 4 个异常日（200 次平均）：{k:<6} 季节项 RMSE {v[0]:.4f}，趋势 RMSE {v[1]:.4f}")
ly = np.log(A[0]["y"])
Tm, Sm, Rm = mstl(ly, (24, 168))
T1, S1, R1 = stl(ly, 24, n_s=11, n_o=1)
a0 = A[0]
wkend = (a0["t"] // 24) % 7 >= 5
dip = lambda T: (T - a0["lv"])[wkend].mean() - (T - a0["lv"])[~wkend].mean()
print(f"    小时成交量（对数）：趋势项里周末比平日低多少（真实水平里没有这个差别）：只按 24 小时分解 {dip(T1):.3f}；24 + 168 小时 {dip(Tm):.3f}")
print(f"    日内项与真值的相关 {np.corrcoef(Sm[0], a0['D'])[0, 1]:.4f}，周内项 {np.corrcoef(Sm[1], a0['W'])[0, 1]:.4f}")
Fs = lambda R, S: max(0, 1 - R.var() / (R + S).var())
print(f"    季节强度 F = 1 − Var(R)/Var(S+R)：日内 {Fs(Rm, Sm[0]):.3f}，周内 {Fs(Rm, Sm[1]):.3f}")

# ================================================================
print("\n[4] 简单指数平滑 = ARIMA(0,1,1) = 稳态卡尔曼")


def ses(y, a, l0):
    l, f = l0, np.empty(len(y))
    for i, v in enumerate(y):
        f[i] = l
        l = l + a * (v - l)
    return f, l


ex = np.array([12, 10, 15.])
f, l = ses(ex, 0.5, 10.0)
print(f"    算例 2：一步预测 {f}，误差 {ex - f}，最后的水平 {l}")
wts = 0.5 * 0.5 ** np.arange(3)
print(f"    展开成加权和：权重 {wts}（最新在前）+ 起点 {0.5 ** 3}，结果 {wts @ ex[::-1] + 0.5 ** 3 * 10}")
rng = np.random.default_rng(1304)
al, n = 0.3, 4000
eps = rng.normal(size=n)
lev = 50 + np.r_[0, np.cumsum(al * eps[:-1])]
y = lev + eps


def css_ma1(theta, dy):
    """ARIMA(0,1,1) 的条件平方和：ε_t = Δy_t − θ ε_{t−1}（A14 的符号约定）。"""
    e, s = 0.0, 0.0
    for v in dy:
        e = v - theta * e
        s += e * e
    return s


dy = np.diff(y)
th = optimize.minimize_scalar(css_ma1, bounds=(-0.99, 0.5), args=(dy,), method="bounded").x
ah = optimize.minimize_scalar(lambda a: np.sum((y[1:] - ses(y[1:], a, y[0])[0]) ** 2), bounds=(0.01, 1.5), method="bounded").x
r1 = np.corrcoef(dy[1:], dy[:-1])[0, 1]
print(f"    α = 0.3 的数据：SES 估出 α = {ah:.4f}，ARIMA(0,1,1) 估出 θ = {th:.4f}，α − 1 = {ah - 1:.4f}")
print(f"    Δy 的一阶自相关：样本 {r1:.4f}，公式 θ/(1+θ²) = {-0.7 / (1 + 0.49):.4f}")
lam = 0.3 ** 2 / 0.7
K = (lam + np.sqrt(lam ** 2 + 4 * lam)) / 2
print(f"    C04 的稳态增益：α = 0.3 对应信噪比 q/r = α²/(1−α) = {lam:.4f}，代回公式 K = {K / (1 + K):.4f}")


# ================================================================
def init_states(y, m):
    """用前两个周期定起点：水平、斜率、季节。"""
    if m == 1:
        return y[0], (y[min(10, len(y) - 1)] - y[0]) / 10, None
    k = 2 * m
    s = np.array([np.mean([y[j] - y[:m].mean(), y[j + m] - y[m:k].mean()]) for j in range(m)])
    b0 = (y[m:k].mean() - y[:m].mean()) / m
    return y[:m].mean() - b0 * (m + 1) / 2, b0, s


def ets_filter(y, m, a, b, g, phi, l0, b0, s0):
    """加法误差 ETS 的误差修正写法，只有一个冲击 e。返回一步误差和最后的状态。"""
    l, bb = float(l0), float(b0)
    S = [float(v) for v in s0] if m > 1 else [0.0]
    E = np.empty(len(y))
    for i, v in enumerate(y.tolist()):
        j = i % m if m > 1 else 0
        mu = l + phi * bb
        e = v - mu - S[j]
        E[i] = e
        l = mu + a * e
        bb = phi * bb + b * e
        if m > 1:
            S[j] += g * e
    return E, l, bb, S


KINDS = {"SES": (0, 0), "Holt": (1, 0), "阻尼": (1, 1), "季节 SES": (0, 0), "Holt–Winters": (1, 0), "阻尼 HW": (1, 1)}


def fit_ets(y, m, kind):
    """最小化一步误差平方和。返回参数、状态、σ、AICc。季节项由 m>1 决定。"""
    tr, dm = KINDS[kind]
    l0, b0, s0 = init_states(y, m)
    b0 = b0 if tr else 0.0
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def unpack(z):
        a = sig(z[0]); i = 1
        b = 0.0; g = 0.0; ph = 1.0
        if tr:
            b = a * sig(z[i]); i += 1
        if m > 1:
            g = (1 - a) * sig(z[i]); i += 1
        if dm:
            ph = 0.8 + 0.18 * sig(z[i]); i += 1
        return a, b, g, ph

    def sse(z):
        a, b, g, ph = unpack(z)
        E, *_ = ets_filter(y, m, a, b, g, ph, l0, b0, s0)
        return np.sum(E ** 2)
    k = 1 + tr + (m > 1) + dm
    z0 = np.array([-1.0, -2.5, -2.0, 0.0])[:k] if tr else np.array([-1.0, -2.0])[:k]
    r = optimize.minimize(sse, z0, method="Nelder-Mead", options=dict(maxiter=160, xatol=1e-2, fatol=1e-6 * len(y) * y.var(),
                                                                      initial_simplex=np.vstack([z0, z0 + 0.8 * np.eye(k)])))
    p = unpack(r.x)
    E, l, bb, S = ets_filter(y, m, *p, l0, b0, s0)
    n = len(y)
    npar = k + 1 + tr + (m - 1 if m > 1 else 0) + 1
    aicc = n * np.log(np.mean(E ** 2)) + 2 * npar + 2 * npar * (npar + 1) / (n - npar - 1)
    return dict(p=p, l=l, b=bb, S=S, E=E, m=m, n=n, sig=np.sqrt(np.sum(E ** 2) / (n - k)), aicc=aicc)


def ets_coef(a, b, g, phi, m, H):
    """c_k：k 步之前的冲击对现在的影响，k = 1..H−1。"""
    k = np.arange(1, H)
    ph = np.cumsum(phi ** k)
    return a + b * ph + (g * (k % m == 0) if m > 1 else 0)


def ets_forecast(fit, H):
    a, b, g, phi = fit["p"]
    k = np.arange(1, H + 1)
    mu = fit["l"] + fit["b"] * np.cumsum(phi ** k)
    if fit["m"] > 1:
        mu = mu + np.array([fit["S"][(fit["n"] + i) % fit["m"]] for i in range(H)])
    c = ets_coef(a, b, g, phi, fit["m"], H)
    return mu, fit["sig"] * np.sqrt(np.r_[1, 1 + np.cumsum(c ** 2)])


print("\n[5] 日活跃地址（万）：趋势会不会停？滚动起点比较（每种世界 60 条序列，训练 120 天起，提前 1–28 天；m = 7，分母用前 120 天）")


def sim_daily(rng, n, fade, sig=1.2):
    """水平 50 万，每天约 +0.25；fade=True 时第 120 天前后斜率开始衰减。周内形状 ±3 万。"""
    l, b, y = 50.0, 0.25, np.empty(n)
    s = 20 * WEEK
    for i in range(n):
        e = rng.normal(0, sig)
        y[i] = l + b + s[i % 7] + e
        l = l + b + 0.25 * e
        b = b * (0.97 if fade and i > 110 else 1.0) + 0.004 * e
    return y


methods = ["季节 SES", "Holt–Winters", "阻尼 HW"]
for fade in [False, True]:
    rng = np.random.default_rng(1305)
    res = {k: [] for k in ["季节朴素7"] + methods + ["AICc 自选"]}
    for _ in range(60):
        y = sim_daily(rng, 190, fade)
        scale = np.mean((y[7:120] - y[:113]) ** 2)
        for T in (120, 134, 148, 162):
            yt, fu = y[:T], y[T:T + 28]
            res["季节朴素7"].append((fu - yt[T - 7 + np.arange(28) % 7]) ** 2 / scale)
            fits = {k: fit_ets(yt, 7, k) for k in methods}
            for k in methods:
                res[k].append((fu - ets_forecast(fits[k], 28)[0]) ** 2 / scale)
            res["AICc 自选"].append(res[min(methods, key=lambda k: fits[k]["aicc"])][-1])
    print(f"    {'斜率会衰减' if fade else '斜率基本不变'}：RMSSE（第 1 周 / 第 4 周） " + "；".join(
        f"{k} {np.sqrt(np.mean(np.array(v)[:, :7])):.3f} / {np.sqrt(np.mean(np.array(v)[:, 21:])):.3f}" for k, v in res.items()))

print("\n[6] 预测区间：公式与模拟")
v_ses = lambda a, h: 1 + (h - 1) * a ** 2
v_holt = lambda a, b, h: 1 + (h - 1) * (a ** 2 + a * b * h + b ** 2 * h * (2 * h - 1) / 6)
rng = np.random.default_rng(1306)
for nm, (a, b) in {"SES  α=0.3": (0.3, 0.0), "Holt α=0.3 β=0.1": (0.3, 0.1)}.items():
    H, R = 5, 400_000
    l, bb = np.zeros(R), np.zeros(R)
    for h in range(H):
        e = rng.normal(0, 4, R)
        yv = l + bb + e
        l, bb = l + bb + a * e, bb + b * e
    print(f"    {nm}，σ = 4，h = 5：公式方差 {16 * v_holt(a, b, 5):.2f}（标准差 {4 * np.sqrt(v_holt(a, b, 5)):.2f}），模拟 {yv.var():.2f}；"
          f"系数相加 {16 * (1 + np.sum(ets_coef(a, b, 0, 1, 1, 5) ** 2)):.2f}")
print(f"    算例 2 的区间：σ = 2、α = 0.5，h = 4 的方差 {4 * v_ses(0.5, 4):.2f}，标准差 {2 * np.sqrt(v_ses(0.5, 4)):.3f}，95% 半宽 {1.96 * 2 * np.sqrt(v_ses(0.5, 4)):.2f}；朴素法的方差是 {4 * 4}")
rng = np.random.default_rng(1307)
for n in (60, 180):
    for kind in ("季节 SES", "Holt–Winters"):
        cov = np.zeros(28); cnt = 0
        for _ in range(150):
            y = sim_daily(rng, n + 28, False)
            mu, sd = ets_forecast(fit_ets(y[:n], 7, kind), 28)
            cov += np.abs(y[n:] - mu) <= 1.96 * sd; cnt += 1
        cov /= cnt
        print(f"    95% 区间的实际覆盖率，{n:>3} 天历史，{kind:<12}：第 1 周 {cov[:7].mean():.3f}，第 4 周 {cov[21:].mean():.3f}")

# ================================================================
print("\n[7] 取对数再变回来：中位数和均值")
mu_, s_ = 3.0, 0.5
Zb = np.random.default_rng(1308).normal(mu_, s_, 1_000_000)
print(f"    算例 3：对数预测 3、σ = 0.5：直接取指数 {np.exp(mu_):.2f}，加上 σ²/2 {np.exp(mu_ + s_ ** 2 / 2):.2f}；模拟的中位数 {np.median(np.exp(Zb)):.2f}，均值 {np.exp(Zb).mean():.2f}")
lam_ = 0.3
w0, sw = 4.0, 0.8
inv = lambda w: (lam_ * w + 1) ** (1 / lam_)
W_ = np.random.default_rng(1309).normal(w0, sw, 1_000_000)
print(f"    Box–Cox λ = 0.3，w = 4，σ = 0.8：直接变回 {inv(w0):.2f}，二阶修正 {inv(w0) * (1 + sw ** 2 * (1 - lam_) / (2 * (lam_ * w0 + 1) ** 2)):.2f}，模拟均值 {inv(W_).mean():.2f}")


def fourier(t, m, K):
    return np.column_stack([f(2 * np.pi * k * t / m) for k in range(1, K + 1) for f in (np.cos, np.sin)])


def season_design(t, kind):
    if kind == "168 个虚拟变量":
        X = np.zeros((len(t), 168)); X[np.arange(len(t)), t % 168] = 1
        return X - 1 / 168
    return np.column_stack([fourier(t, 24, 3), fourier(t, 168, 3)])


def deseason_ses(ly, T, H, kind, L, a=0.1, ev=None):
    """对数上：季节用回归估，水平用 SES 跟踪，再加回去。L 是训练长度（小时）；ev 是事先知道日程的 0/1 事件。"""
    full = np.arange(T - L, T + H)
    D = season_design(full, kind) if ev is None else np.column_stack([season_design(full, kind), ev[full]])
    tt, D, Df = full[:L], D[:L], D[L:]
    X = np.column_stack([np.ones(L), (tt - T) / 168, D])
    b = np.linalg.lstsq(X, ly[tt], rcond=None)[0]
    s = X[:, 2:] @ b[2:]
    f, l = ses(ly[tt] - s, a, (ly[tt] - s)[:24].mean())
    sd = np.std((ly[tt] - s - f)[48:])
    return l + Df @ b[2:], sd * np.sqrt(1 + np.arange(H) * a * a)


MULT = ("直接取指数", "乘 e^(σ²/2)", "乘过去误差的平均倍数")


def sum7(rng, n_series, al=0.3, sig=0.35, n=120):
    """模型写对时：对数水平按 SES 走，预测未来 7 天合计。"""
    e = rng.normal(0, sig, (n_series, n + 7))
    y = np.log(20) + np.column_stack([np.zeros(n_series), np.cumsum(al * e, 1)[:, :-1]]) + e
    L_ = y - e                                                                 # 一步预测 = 水平
    sh = sig * np.sqrt(1 + np.arange(7) * al ** 2)
    pred = np.exp(L_[:, [n]])
    past = np.array([np.exp(y[:, n - 30 + h] - L_[:, n - 30]).mean() for h in range(7)])       # 30 天前出发的预测，各步的 实际/预测 平均
    act = np.exp(y[:, n:n + 7]).sum(1)
    return [(pred * w).sum() / act.sum() for w in (np.ones((1, 7)), np.exp(sh ** 2 / 2)[None], past[None])]


print("    未来 7 天合计，预测总和 / 实际总和（20 万条序列，模型写对，σ = 0.35）：" + "，".join(f"{k} {v:.3f}" for k, v in zip(MULT, sum7(np.random.default_rng(1315), 200_000))))
rat = np.zeros(3)
for a in A:
    ly, y = np.log(a["y"]), a["y"]
    for T in ORIG[::2]:
        m_, sd_ = deseason_ses(ly, T, 24, "傅里叶", 6 * 168)
        rat += [np.exp(m_).sum(), np.exp(m_ + sd_ ** 2 / 2).sum(), y[T:T + 24].sum()]
print(f"    数据 A，用小时预测加总出一天：{MULT[0]} {rat[0] / rat[2]:.3f}，{MULT[1]} {rat[1] / rat[2]:.3f}")

# ================================================================
print("\n[8] 日历与外部变量")
print("    季节项怎么估（对数 RMSE，提前 1–168 小时，40 个币）：历史长度 2 / 4 / 7 周")
for kind in ("傅里叶", "168 个虚拟变量", "季节朴素168"):
    row = []
    for wk in (2, 4, 7):
        er = []
        for a in A:
            ly = np.log(a["y"])
            for T in ORIG[::3]:
                f = baselines(ly, T, 168)["季节朴素168"] if kind == "季节朴素168" else deseason_ses(ly, T, 168, kind, wk * 168)[0]
                er.append(np.mean((ly[T:T + 168] - f) ** 2))
        row.append(np.sqrt(np.mean(er)))
    npar = {"傅里叶": 12, "168 个虚拟变量": 167, "季节朴素168": 0}[kind]
    print(f"      {kind:<10}（{npar:>3} 个季节参数） " + " / ".join(f"{v:.4f}" for v in row))

rng = np.random.default_rng(1314)
er = {"不告诉模型": np.zeros(4), "加一个 0/1 变量": np.zeros(4)}
for a in A[:30]:
    ev = np.zeros(12 * 168)
    for w in range(12):                                                         # 每周一次、日程提前公布的活动，持续 24 小时，成交量约多 80%
        d = rng.integers(0, 6) * 24
        ev[w * 168 + d:w * 168 + d + 24] = 1
    ly = np.log(a["y"]) + 0.6 * ev
    for T in ORIG[:-7:3]:
        for k, e_ in zip(er, (None, ev)):
            d2 = (ly[T:T + 168] - deseason_ses(ly, T, 168, "傅里叶", 6 * 168, ev=e_)[0]) ** 2
            on = ev[T:T + 168] > 0
            er[k] += [d2[on].sum(), on.sum(), d2[~on].sum(), (~on).sum()]
print("    日程已知的活动（对数 RMSE，活动时段 / 平时）：" + "；".join(f"{k} {np.sqrt(v[0] / v[1]):.3f} / {np.sqrt(v[2] / v[3]):.3f}" for k, v in er.items()))


def xreg_var(beta, rho, su, h):
    """y = βx + u，x 是方差为 1 的 AR(1)，u 是白噪声。三种做法的 h 步误差方差。"""
    s2, q, r = beta ** 2, beta ** 2 * (1 - rho ** 2), su ** 2
    c = q - r * (1 - rho ** 2)                                                  # 稳态：Pm = ρ²·Pm·r/(Pm+r) + q，解二次方程
    Pm = (c + np.sqrt(c * c + 4 * q * r)) / 2
    P = Pm * r / (Pm + r)
    return r, r + s2 * (1 - rho ** (2 * h)), r + s2 * (1 - rho ** (2 * h)) + rho ** (2 * h) * P


rng = np.random.default_rng(1310)
beta, rho, su, N_ = 0.4, 0.9, 0.2, 300_000
x = lfilter([np.sqrt(1 - rho ** 2)], [1, -rho], rng.normal(size=N_))
yx = beta * x + rng.normal(0, su, N_)
Kx = (xreg_var(beta, rho, su, 0)[2] - su ** 2) / su ** 2                        # h = 0 时多出来的就是 P，而 K = P/r
filt = lfilter([Kx], [1, -(1 - Kx) * rho], yx)                                 # 不用 x 时，只靠 y 自己的历史做稳态滤波
print("    未来的外部变量（y = 0.4x + u，σ_u = 0.2，x 的一阶自相关 0.9）：误差标准差  公式 / 模拟")
for h in (1, 6, 24):
    tgt = yx[1000 + h:]
    n_ = len(tgt)
    sims = [rmse(tgt - beta * x[1000 + h:]), rmse(tgt - beta * rho ** h * x[1000:1000 + n_]), rmse(tgt - rho ** h * filt[1000:1000 + n_])]
    print(f"      h = {h:>2}：" + "；".join(f"{nm} {np.sqrt(v):.3f} / {s:.3f}" for nm, v, s in zip(["偷看未来的 x", "先预测 x", "不用 x"], xreg_var(beta, rho, su, h), sims)))

# ================================================================
print("\n[9] 间歇序列：小币种每小时清算次数")


def croston(y, a, b=None):
    """Croston：非零的大小 z 和间隔 p 分开平滑，只在有事件的那一期更新。返回每期结束后的 (z, p)。"""
    z = p = None
    gap, out = 0, np.full((len(y), 2), np.nan)
    for i, v in enumerate(y):
        gap += 1
        if v > 0:
            z, p = (v, gap) if z is None else (z + a * (v - z), p + a * (gap - p))
            gap = 0
        if z is not None:
            out[i] = z, p
    return out


def tsb(y, a, b, q0=None):
    """TSB：每期都更新「有没有」的概率 q，只在有事件时更新大小 z。"""
    k = int(np.argmax(y > 0))
    z, q = y[k], 1 / (k + 1) if q0 is None else q0
    out = np.full((len(y), 2), np.nan)
    out[k] = z, q
    for i in range(k + 1, len(y)):
        q += b * ((y[i] > 0) - q)
        if y[i] > 0:
            z += a * (y[i] - z)
        out[i] = z, q
    return out


ex = np.array([0, 0, 3, 0, 0, 0, 1, 0, 2, 0.])
c, tb = croston(ex, 0.2)[-1], tsb(ex, 0.2, 0.2)[-1]
print(f"    算例 4（α = 0.2）：z = {c[0]:.3f}，p = {c[1]:.3f}；Croston {c[0] / c[1]:.4f}，SBA {0.9 * c[0] / c[1]:.4f}，TSB {tb[0]:.3f} × {tb[1]:.4f} = {tb[0] * tb[1]:.4f}；样本平均 {ex.mean()}")
rng = np.random.default_rng(1311)
print("    Croston 的偏差（每期平均 μ/p，事件大小的均值 μ = 2，40 万次事件）：模拟 / 公式 1 + α/(2−α)·(p−1)/p；乘上 SBA 因子之后")
for p_ in (1.5, 4, 10):
    for a_ in (0.1, 0.3):
        G = rng.geometric(1 / p_, 400_000).astype(float)
        zz = 1.0 + rng.poisson(1.0, 400_000)
        ph = lfilter([a_], [1, -(1 - a_)], G, zi=[(1 - a_) * p_])[0][200:]
        zh = lfilter([a_], [1, -(1 - a_)], zz, zi=[(1 - a_) * 2])[0][200:]
        r_ = np.mean(zh / ph) / (2 / p_)
        print(f"      p = {p_:>4}，α = {a_}：{r_:.4f} / {1 + a_ / (2 - a_) * (p_ - 1) / p_:.4f}；SBA {r_ * (1 - a_ / 2):.4f}（公式 1 − α/(2p) = {1 - a_ / (2 * p_):.4f}）")

rng = np.random.default_rng(1312)
C = []
for _ in range(60):                                                          # 60 个小币种，8 周，每小时有清算的概率 6%–30%
    q_ = rng.uniform(0.06, 0.30)
    C.append((rng.random(8 * 168) < q_) * (1 + rng.poisson(rng.uniform(0.5, 2.5), 8 * 168)).astype(float))
C = np.array(C)
print(f"    60 个小币种：每小时为 0 的比例 {np.mean(C == 0):.3f}；后 4 周每天 0 点出发，预测未来 24 小时（每小时同一个数）")
res = {}
for y in C:
    cr, tb_ = croston(y, 0.1), tsb(y, 0.1, 0.05)
    f1, _l = ses(y, 0.1, y[:24].mean())
    for T in range(4 * 168, 8 * 168, 24):
        fu, pa = y[T:T + 24], y[:T]
        z, p = cr[T - 1]
        for k, v in {"全报 0": 0.0, "朴素": pa[-1], "历史平均": pa.mean(), "SES": f1[T], "Croston": z / p, "SBA": 0.95 * z / p, "TSB": tb_[T - 1].prod()}.items():
            res.setdefault(k, []).append([np.abs(fu - v).mean(), np.square(fu - v).mean(), 24 * v, fu.sum()])
for k, v in res.items():
    v = np.array(v)
    print(f"      {k:<8} MAE {v[:, 0].mean():.4f}  RMSE {np.sqrt(v[:, 1].mean()):.4f}  一天合计的预测 / 实际 {v[:, 2].sum() / v[:, 3].sum():.3f}  一天合计的 RMSE {rmse(v[:, 2] - v[:, 3]):.3f}")
y = np.r_[C[0][:672], np.zeros(200)]
z, p = croston(y, 0.1)[-1]
tt_ = tsb(y, 0.1, 0.05)
print(f"    币种下架后又过了 200 小时（全是 0）：Croston 仍报每小时 {z / p:.3f}，TSB 从 {tt_[671].prod():.3f} 降到 {tt_[-1].prod():.6f}")

# ================================================================
print("\n[10] 层级预测：1 个总量 + 2 个分项")
S3 = np.array([[1, 1], [1, 0], [0, 1.]])
yh, W3 = np.array([100, 60, 30.]), np.diag([5, 4, 1.])


def mint(S, W):
    """G = (SᵀW⁻¹S)⁻¹SᵀW⁻¹。"""
    WiS = np.linalg.solve(W, S)
    return np.linalg.solve(S.T @ WiS, WiS.T)


G = mint(S3, W3)
print("    G =", np.array2string(G).replace("\n", " "), "  GS =", np.array2string(G @ S3).replace("\n", " "))
print(f"    对齐后 {S3 @ G @ yh}；分项的误差协方差 {np.array2string(np.linalg.inv(S3.T @ np.linalg.inv(W3) @ S3)).replace(chr(10), ' ')}；总量的方差 {(S3 @ G @ W3 @ G.T @ S3.T)[0, 0]:.2f}")
bu = np.array([[0, 1, 0], [0, 0, 1.]])
td = np.array([[0.6, 0, 0], [0.4, 0, 0]])
for nm, g in {"自下而上": bu, "自上而下 60/40": td, "OLS（W = I）": mint(S3, np.eye(3)), "MinT": G}.items():
    V = S3 @ g @ W3 @ g.T @ S3.T
    print(f"    {nm:<12} 结果 {S3 @ g @ yh}，满足 SGS = S：{np.allclose(S3 @ g @ S3, S3)}，误差方差（总、A、B）{np.diag(V)}，迹 {np.trace(V):.3f}")
W_inf = np.diag([1e8, 4, 1.])
print(f"    总量的方差取 1e8：G 变成 {np.array2string(mint(S3, W_inf), suppress_small=True).replace(chr(10), ' ')}，就是自下而上")
rng = np.random.default_rng(1313)
q_ = rng.normal(size=(3, 3)); Wr = q_ @ q_.T + 0.3 * np.eye(3)
Gs = mint(S3, Wr)
N3 = np.eye(3) - S3 @ Gs
worse = min(np.trace(S3 @ g @ Wr @ g.T @ S3.T) for g in (Gs + rng.normal(size=(2, 3)) @ N3 * 0.3 for _ in range(2000)))
print(f"    随机的 W 下，2000 个满足 GS = I 的 G：最小的迹 {worse:.4f}，MinT 的迹 {np.trace(S3 @ Gs @ Wr @ Gs.T @ S3.T):.4f}")
Lc = np.linalg.cholesky(Wr)
beta_gls = np.linalg.lstsq(np.linalg.solve(Lc, S3), np.linalg.solve(Lc, yh), rcond=None)[0]
print(f"    白化后做普通最小二乘 {beta_gls}，MinT 公式 {Gs @ yh}")


# ================================================================
def shrink_cov(E):
    """往对角阵收缩（Schäfer–Strimmer 2005）：相关系数乘以 1 − λ，方差不动。E: T×n 的一步残差（不去均值）。"""
    T = len(E)
    sd = np.sqrt(np.mean(E ** 2, 0))
    X = E / sd
    R = X.T @ X / T
    v = ((X ** 2).T @ (X ** 2) / T - R ** 2) / (T - 1)
    off = ~np.eye(len(R), dtype=bool)
    lam = min(1.0, v[off].sum() / (R[off] ** 2).sum())
    R = (1 - lam) * R
    np.fill_diagonal(R, 1)
    return R * np.outer(sd, sd), lam


print("\n[11] 时间上的层级：1 天 = 4 个 6 小时 = 24 个小时，三个层面各自预测，再对齐")
St = np.vstack([np.ones(24), np.kron(np.eye(4), np.ones(6)), np.eye(24)])


def level_ses(ly, X, T, H, L, a):
    """去季节（X 是季节虚拟变量）+ SES，对数上做，返回原单位的均值预测。"""
    tt = np.arange(T - L, T)
    b = np.linalg.lstsq(X[tt], ly[tt], rcond=None)[0]
    f, l = ses(ly[tt] - X[tt] @ b, a, 0.0)
    return np.exp(l + X[T:T + H] @ b + np.var((ly[tt] - X[tt] @ b - f)[H:]) / 2)


err = {k: [] for k in ("基础预测", "自下而上", "WLS 对齐", "MinT 收缩对齐")}
for a in A:
    y, ly = a["y"], np.log(a["y"])
    y6, y24 = y.reshape(-1, 6).sum(1), y.reshape(-1, 24).sum(1)
    d6, d24 = np.arange(len(y6)), np.arange(len(y24))
    X6 = np.column_stack([np.eye(4)[d6 % 4], np.eye(7)[(d6 // 4) % 7][:, 1:]])
    X24 = np.eye(7)[d24 % 7]
    hist = []
    for d in range(28, 84):
        m_, sd_ = deseason_ses(ly, d * 24, 24, "傅里叶", 4 * 168)
        base = np.r_[level_ses(np.log(y24), X24, d, 1, 28, 0.35), level_ses(np.log(y6), X6, 4 * d, 4, 112, 0.2), np.exp(m_ + sd_ ** 2 / 2)]
        act = St @ y[d * 24:d * 24 + 24]
        if d >= 49:
            Eh = np.array(hist)
            for k, f in zip(err, (base, St @ base[5:], St @ mint(St, np.diag(np.mean(Eh ** 2, 0))) @ base, St @ mint(St, shrink_cov(Eh)[0]) @ base)):
                err[k].append(((f - act) / np.repeat([y24.mean(), y6.mean(), y.mean()], [1, 4, 24])) ** 2)
        hist.append(act - base)
for k, v in err.items():
    v = np.mean(v, 0)
    print(f"    {k:<9} 相对误差的 RMSE：日 {np.sqrt(v[0]):.4f}，6 小时 {np.sqrt(v[1:5].mean()):.4f}，小时 {np.sqrt(v[5:].mean()):.4f}")

# ================================================================
print("\n[12] 成批预测，成交量层级：24 个币 × 3 家交易所 = 72 条底层序列，加上汇总共 100 条")
NC, NE, TD = 24, 3, 294
MKT = np.array([0.04, 0.06, 0.06, 0.05, 0.02, -0.13, -0.10])


def sim_panel(rng):
    """日成交量（百万美元）。返回 T×72。"""
    size = 900 / np.arange(1, NC + 1) ** 1.7
    share = np.array([0.6, 0.27, 0.13])
    ar = lambda phi, sd, k: lfilter([1.0], [1, -phi], rng.normal(0, sd, (TD + 200, k)), axis=0)[200:]
    mk = ar(0.96, 0.06, 1)                                                      # 全市场一起冷热
    co = ar(0.985, 0.07, NC)                                                    # 每个币自己的起落
    ex = np.cumsum(rng.normal(0, 0.012, (TD, NE)), 0) + np.arange(TD)[:, None] * np.array([-0.0006, 0.0, 0.003])   # 交易所份额漂移，第三家在扩张
    wk = MKT[np.arange(TD) % 7][:, None] * rng.uniform(0.6, 1.6, NC)
    noise = rng.normal(0, 1, (TD, NC, NE)) * (0.12 + 0.05 * np.arange(NC) / 6)[None, :, None] * np.array([1, 1.2, 1.5])
    cd = rng.normal(0, 0.12, (TD, NC))                                           # 某个币当天的消息，几家交易所一起放量
    lb = np.log(size)[None, :, None] + np.log(share)[None, None, :] + mk[:, :, None] + co[:, :, None] + ex[:, None, :] + wk[:, :, None] + cd[:, :, None] + noise
    return np.exp(lb).reshape(TD, -1)


S = np.vstack([np.ones(NC * NE), np.tile(np.eye(NE), NC), np.kron(np.eye(NC), np.ones(NE)), np.eye(NC * NE)])
LEVELS = {"总量": slice(0, 1), "交易所": slice(1, 4), "币": slice(4, 28), "币 × 交易所": slice(28, 100)}
GRID = np.array([(a, b * a, g * (1 - a), ph) for a in (0.1, 0.2, 0.35, 0.5, 0.7) for g in (0.02, 0.08, 0.2) for b, ph in ((0, 1.0), (0.1, 0.9))]).T


def panel_forecasts(Y, origins, H=7):
    """Y: T×n。返回 {方法: (n_origin, H, n)} 和 ETS 的一步残差（原始单位）。"""
    n, ly = Y.shape[1], np.log(Y)
    out = {k: np.zeros((len(origins), H, n)) for k in ("季节朴素", "STL + SES", "ETS", "全局线性")}
    # —— ETS：对数上的季节 SES / 阻尼 HW，30 组参数一起滤波，每个起点只按过去的误差选
    a, b, g, ph = (v[:, None] for v in GRID)
    ini = [init_states(ly[:, i], 7) for i in range(n)]
    l = np.tile([i[0] for i in ini], (GRID.shape[1], 1)); bb = np.zeros_like(l)
    Ss = [np.tile([i[2][j] for i in ini], (GRID.shape[1], 1)) for j in range(7)]
    E, snap = np.empty((origins[-1],) + l.shape), {}
    for i in range(origins[-1]):
        mu = l + ph * bb
        E[i] = ly[i] - mu - Ss[i % 7]
        l, bb = mu + a * E[i], ph * bb + b * E[i]
        Ss[i % 7] = Ss[i % 7] + g * E[i]
        if i + 1 in origins:
            snap[i + 1] = (l, bb, [s.copy() for s in Ss])
    resid = []
    col = np.arange(n)
    for oi, T in enumerate(origins):
        out["季节朴素"][oi] = Y[T - 7:T]
        pick = np.argmin(np.sum(E[14:T] ** 2, 0), 0)
        l, bb, Ss_ = (snap[T][0][pick, col], snap[T][1][pick, col], [s[pick, col] for s in snap[T][2]])
        sg = np.sqrt(np.mean(E[14:T][:, pick, col] ** 2, 0))
        fit1 = np.exp(ly[14:T] - E[14:T][:, pick, col] + sg ** 2 / 2)
        resid.append(Y[14:T] - fit1)
        pa, pb, pg, pp = GRID[:, pick]
        for h in range(H):
            cum = sum(pp ** j for j in range(1, h + 2))
            vh = sg ** 2 * (1 + sum((pa + pb * sum(pp ** j for j in range(1, q + 1))) ** 2 for q in range(1, h + 1)))
            out["ETS"][oi, h] = np.exp(l + bb * cum + Ss_[(T + h) % 7] + vh / 2)
        for i in range(n):                                                      # —— STL 去季节 + SES（α 固定 0.35）
            T_, S_, R_ = stl(ly[T - 84:T, i], 7, n_s=13)
            f, lv = ses(ly[T - 84:T, i] - S_, 0.35, ly[T - 84, i] - S_[0])
            s2 = np.var((ly[T - 84:T, i] - S_ - f)[7:])
            out["STL + SES"][oi, :, i] = np.exp(lv + S_[-7:] + s2 * (1 + np.arange(H) * 0.35 ** 2) / 2)
    # —— 全局线性：所有序列共用一套系数，输入是相对 28 天均值的滞后，每个步长一个回归
    m28 = np.array([ly[max(0, i - 28):i].mean(0) if i else ly[0] for i in range(len(ly) + 1)])
    lag = lambda i: np.stack([ly[i - j] - m28[i] for j in (1, 2, 3, 4, 5, 6, 7, 14)] + [ly[i - 7:i].mean(0) - m28[i]], -1)
    rows = {i: lag(i) for i in range(28, len(ly) + 1)}
    for oi, T in enumerate(origins):
        for h in range(H):
            use = np.arange(28, T - h)
            X = np.concatenate([np.column_stack([rows[i], np.tile(np.eye(7)[(i + h) % 7], (n, 1))]) for i in use])
            t_ = np.concatenate([ly[i + h] - m28[i] for i in use])
            be = np.linalg.solve(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ t_)
            s2 = np.mean((t_ - X @ be) ** 2)
            out["全局线性"][oi, h] = np.exp(np.column_stack([rows[T], np.tile(np.eye(7)[(T + h) % 7], (n, 1))]) @ be + m28[T] + s2 / 2)
    out["三种平均"] = np.mean([out[k] for k in ("STL + SES", "ETS", "全局线性")], 0)                 # 先剔掉明显差的基线，再等权
    return out, resid


def reconcile(f, resid, how, Yhist=None):
    if how == "基础预测（不对齐）":
        return f
    if how == "自下而上":
        return f[:, 28:] @ S.T
    if how == "自上而下":
        p = Yhist[-28:, 28:].sum(0) / Yhist[-28:, 0].sum()
        return np.outer(f[:, 0], p) @ S.T
    W = {"OLS（W = I）": lambda: np.eye(100), "WLS（只用方差）": lambda: np.diag(np.mean(resid ** 2, 0)),
         "MinT 样本协方差": lambda: resid.T @ resid / len(resid), "MinT 收缩": lambda: shrink_cov(resid)[0]}[how]()
    return f @ mint(S, W).T @ S.T


HOW = ["基础预测（不对齐）", "自下而上", "自上而下", "OLS（W = I）", "WLS（只用方差）", "MinT 样本协方差", "MinT 收缩"]
origins = list(range(182, 288, 7))
base_tab, rec_tab, short, gap, lams, sel, shared, corr, regime = {}, {}, {}, [], [], [], [], [], []
for rep in range(4):
    Yb = sim_panel(np.random.default_rng(1320 + rep))
    Y = Yb @ S.T
    scale = np.mean((Y[7:182] - Y[:175]) ** 2, 0)
    fc_, resid = panel_forecasts(Y, origins)
    act = np.stack([Y[T:T + 7] for T in origins])
    for k, f in fc_.items():
        base_tab.setdefault(k, []).append(np.mean((f - act) ** 2, (0, 1)) / scale)
    Q = np.stack([np.mean((fc_[k] - act) ** 2, 1) / scale for k in fc_])                   # (方法, 起点, 序列)，前 4 个是单个方法
    for nv in (1, 2, 8):                                                                  # 用第 8 个起点之前的 nv 个起点给每条序列挑方法，后 8 个起点检验
        va, te_ = Q[:4, 8 - nv:8].mean(1), Q[:, 8:].mean(1)
        pk, i_ = va.argmin(0), np.arange(100)
        sel.append([nv, te_[pk, i_].mean(), te_[va.mean(1).argmin()].mean(), te_[4].mean(), te_[:4].min(0).mean()])
        shared.append(list(fc_)[va.mean(1).argmin()])
    corr.append(np.corrcoef([((fc_[k] - act) / np.sqrt(scale)).ravel() for k in ("STL + SES", "ETS", "全局线性")])[np.triu_indices(3, 1)].mean())
    d7 = np.log(Y[7:]) - np.log(Y[:-7])                                                   # 检验期和训练期比：水平高多少，对数上的 7 日变化大多少
    per_lev = lambda r: np.mean([r[s].mean() for s in LEVELS.values()])
    regime.append([per_lev(Y[182:].mean(0) / Y[:182].mean(0)), per_lev(d7[175:].std(0) / d7[:175].std(0))])
    g_ = fc_["ETS"][:, :, 0] - fc_["ETS"][:, :, 28:].sum(-1)                              # 总量的预测 − 分项预测之和
    gap.append([np.mean(np.abs(g_) / fc_["ETS"][:, :, 0]), rmse(g_) / rmse(fc_["ETS"][:, :, 0] - act[:, :, 0])])
    for how in HOW:
        r_ = np.stack([reconcile(fc_["ETS"][o], resid[o], how, Y[:T]) for o, T in enumerate(origins)])
        rec_tab.setdefault(how, []).append(np.mean((r_ - act) ** 2, 1) / scale)            # (起点, 序列)
        if how.startswith(("MinT", "WLS")):
            r2 = np.stack([reconcile(fc_["ETS"][o], resid[o][-110:], how) for o, T in enumerate(origins)])
            short.setdefault(how, []).append(np.mean((r2 - act) ** 2, (0, 1)) / scale)
    lams.append(np.mean([shrink_cov(r)[1] for r in resid]))
print(f"    最大的币约是最小的 {np.median(Yb.reshape(TD, NC, NE).sum(2)[:, 0] / Yb.reshape(TD, NC, NE).sum(2)[:, -1]):.0f} 倍；4 份模拟，每份 {len(origins)} 个起点、提前 1–7 天；"
      f"ETS 的总量预测与 72 个分项预测之和平均差 {np.mean(gap, 0)[0] * 100:.1f}%，这个差的 RMS 是总量预测误差的 {np.mean(gap, 0)[1] * 100:.0f}%")
lev = lambda v: "  ".join(f"{np.sqrt(np.mean(np.array(v)[..., s])):.3f}" for s in LEVELS.values())
avg = lambda v: np.mean([np.sqrt(np.mean(np.array(v)[..., s])) for s in LEVELS.values()])
print(f"    检验期 ÷ 训练期（四层平均）：成交量水平 {np.mean(regime, 0)[0]:.2f}，对数 7 日变化的标准差 {np.mean(regime, 0)[1]:.2f}")
print("    [基础预测] RMSSE（m = 7，分母用前 182 天）：总量 / 交易所 / 币 / 币×交易所 ｜ 四层平均")
for k, v in base_tab.items():
    print(f"      {k:<14} {lev(v)} ｜ {avg(v):.3f}")
print(f"    STL + SES、ETS、全局线性，三者误差的两两相关平均 {np.mean(corr):.2f}")
sel = np.array(sel)
for nv in (1, 2, 8):
    r_ = np.sqrt(sel[sel[:, 0] == nv].mean(0))
    print(f"    [选模型] 用 {nv} 个起点挑，后 8 个起点检验（100 条序列平均的 RMSSE）：逐条各挑各的 {r_[1]:.3f}；全体共用一个 {r_[2]:.3f}；三种平均 {r_[3]:.3f}；事后才知道的逐条最优 {r_[4]:.3f}")
print(f"    全体共用时，{len(shared)} 次挑选选中的模型：{'、'.join(sorted(set(shared)))}")
z_ = np.random.default_rng(1330).normal(size=(200_000, 6))                                # 图 13 的设定：6 个候选，共同部分方差 1，各自部分的方差平均约 0.5
t2 = 0.5 * np.exp(0.5 * (np.arange(6) / 5 - 0.5) + 0.6 * z_ - 0.18)
eq = lambda r: np.sqrt(np.mean(1 + r * np.sqrt(t2).mean(1) ** 2 + (1 - r) * t2.sum(1) / 36))
print("    图 13 的设定，各模型自己那部分误差的相关 → 总误差的相关、等权平均的误差：" + "；".join(f"{r} → {(1 + r * 0.5) / 1.5:.2f}、{eq(r):.2f}" for r in (0.3, 0.5, 0.8, 0.9))
      + f"；共用最好的一个 {np.sqrt(1 + t2.mean(0).min()):.2f}")
print("\n[13] 对齐与评估")
print(f"    [对齐] 都以 ETS 为基础预测；W 用约 170–270 天的一步残差估计，平均收缩强度 {np.mean(lams):.2f}")
for k, v in rec_tab.items():
    v2 = np.array(v).mean(1)
    print(f"      {k:<14} {lev(v2)} ｜ {avg(v2):.3f}")
print("    [W 只用最近 110 天残差估计]")
for k, v in short.items():
    print(f"      {k:<14} {lev(v)} ｜ {avg(v):.3f}")
A_, B_ = np.array(rec_tab["基础预测（不对齐）"]), np.array(rec_tab["MinT 收缩"])
dd = np.mean([(A_ - B_)[..., s].mean(-1) for s in LEVELS.values()], 0).ravel()
print(f"    MinT 收缩比不对齐：四层平均的平方误差之差 {dd.mean():.4f}，按 {len(dd)} 个起点算标准误 {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}")
