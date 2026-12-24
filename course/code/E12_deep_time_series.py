"""E12 时间序列深度学习与预测基础模型：窗口化、局部 vs 全局、N-BEATS 基函数、patch 注意力、
DLinear 与线性基线、MLP（sklearn）、分位数头与混合分布头、Chronos 式分词、「迷你基础模型」零样本、
信噪比与可预测性（收益 vs 波动率）。

只用 numpy / scipy / scikit-learn，全部数据模拟。
"""
import numpy as np
from scipy import stats
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import QuantileRegressor

rng = np.random.default_rng(12)
np.set_printoptions(precision=4, suppress=True)


def lagmat(x, L, H=1):
    """把序列切成 (过去 L 个值, 未来 H 个值) 的样本；返回 X (n×L，最近的在最后一列) 与 Y (n×H)。"""
    n = len(x) - L - H + 1
    X = np.stack([x[i:i + L] for i in range(n)])
    Y = np.stack([x[i + L:i + L + H] for i in range(n)])
    return X, Y


def ridge(X, Y, lam=1e-6):
    """带截距的岭回归（截距不惩罚）。"""
    A = np.column_stack([np.ones(len(X)), X])
    P = lam * np.eye(A.shape[1]); P[0, 0] = 0
    return np.linalg.solve(A.T @ A + P, A.T @ Y)


def ridge_pred(W, X):
    return np.column_stack([np.ones(len(X)), X]) @ W


# ---------------------------------------------------------------
print("[1] Windowing: L=3, H=2 on an 8-point toy series")
x = np.array([3., 5, 4, 6, 8, 7, 9, 10])
X, Y = lagmat(x, 3, 2)
print(f"    samples = T-L-H+1 = 8-3-2+1 = {len(X)}")
for a, b in zip(X, Y):
    print(f"    input {a} -> target {b}")
# 直接法 vs 递推法：真实为 AR(2)，拟合 AR(p)
def ar2(n, rng, p1=0.5, p2=0.35):
    z = np.zeros(n + 200)
    for t in range(2, n + 200):
        z[t] = p1 * z[t - 1] + p2 * z[t - 2] + rng.standard_normal()
    return z[200:]
xs = ar2(6000, rng); tr, te = xs[:3000], xs[3000:]
for p in (1, 2):
    Xr, Yr = lagmat(tr, p, 1); W1 = ridge(Xr, Yr)
    Xd, Yd = lagmat(tr, p, 10); Wd = ridge(Xd, Yd)
    Xt, Yt = lagmat(te, p, 10)
    win = Xt.copy(); rec = []
    for h in range(10):
        f = ridge_pred(W1, win)[:, 0]; rec.append(f); win = np.column_stack([win[:, 1:], f])
    rec = np.array(rec).T; dirf = ridge_pred(Wd, Xt)
    mr = ((Yt - rec) ** 2).mean(0); md = ((Yt - dirf) ** 2).mean(0)
    print(f"    fit AR({p}): h=1 MSE rec {mr[0]:.3f} dir {md[0]:.3f} | h=5 rec {mr[4]:.3f} dir {md[4]:.3f} | h=10 rec {mr[9]:.3f} dir {md[9]:.3f}")

# ---------------------------------------------------------------
print("\n[2] Local vs global: M=50 AR(2) series, L=6 lags, relative 1-step MSE (oracle = 1)")
def make_panel(M, T, tau, rng):
    out = []
    for i in range(M):
        p1 = 0.5 + 0.3 * tau * rng.uniform(-1, 1); p2 = 0.3 - 0.2 * tau * rng.uniform(-1, 1)
        if p1 + p2 > 0.95: p2 = 0.95 - p1
        sig = np.exp(rng.normal(0, 0.7)); mu = rng.normal(0, 5)
        z = np.zeros(T + 500 + 200)
        for t in range(2, len(z)):
            z[t] = p1 * z[t - 1] + p2 * z[t - 2] + rng.standard_normal()
        out.append((mu + sig * z[200:], sig))
    return out

def local_global(panel, T, L=6):
    loc, glo, XX, YY, stats_ = [], [], [], [], []
    for s, sig in panel:
        tr = s[:T]; m, sd = tr.mean(), tr.std()
        stats_.append((m, sd))
        X, Y = lagmat((tr - m) / sd, L); XX.append(X); YY.append(Y)
    Wg = ridge(np.vstack(XX), np.vstack(YY))
    for (s, sig), (m, sd) in zip(panel, stats_):
        tr, te = s[:T], s[T - L:T + 500]
        Xt, Yt = lagmat(te, L)
        Wl = ridge(*lagmat(tr, L), lam=1e-3)
        loc.append(np.mean((Yt - ridge_pred(Wl, Xt)) ** 2) / sig ** 2)
        glo.append(np.mean((Yt - (m + sd * ridge_pred(Wg, (Xt - m) / sd))) ** 2) / sig ** 2)
    return np.mean(loc), np.mean(glo)

for tau in (0.0, 1.0):
    row = []
    for T in (30, 60, 120, 480):
        panel = make_panel(50, T, tau, rng)
        l, g = local_global(panel, T); row.append(f"T={T}: local {l:.3f} global {g:.3f}")
    print(f"    heterogeneity tau={tau}: " + " | ".join(row))

# 合并估计 = 局部估计的加权平均（无截距 AR(1) 的小例子）
A = np.array([1, 0.8, 0.9, 0.5]); B = np.array([2, 1.0, 0.4, 0.6])
fa = A[1:] @ A[:-1] / (A[:-1] @ A[:-1]); fb = B[1:] @ B[:-1] / (B[:-1] @ B[:-1])
fp = (A[1:] @ A[:-1] + B[1:] @ B[:-1]) / (A[:-1] @ A[:-1] + B[:-1] @ B[:-1])
print(f"    toy pooling: phi_A={fa:.4f}, phi_B={fb:.4f}, pooled={fp:.4f}, weight_A={(A[:-1] @ A[:-1]) / (A[:-1] @ A[:-1] + B[:-1] @ B[:-1]):.4f}")

# ---------------------------------------------------------------
print("\n[3] N-BEATS style basis expansion (linear theta = least-squares projection)")
xb = np.array([1., 2, 4, 5]); t = np.arange(4.); Bb = np.column_stack([np.ones(4), t])
theta = np.linalg.lstsq(Bb, xb, rcond=None)[0]
Bf = np.column_stack([np.ones(2), [4., 5]])
print(f"    toy: theta = {theta}, forecast t=4,5 -> {Bf @ theta}")
Wlin = Bf @ np.linalg.pinv(Bb)
print(f"    the same block as a linear filter, weights for t=4: {Wlin[0]}")

def basis(L, H, deg, K, per):
    tt = np.arange(-L, H, dtype=float)
    s = tt / L
    T = np.column_stack([s ** d for d in range(deg + 1)])
    S = np.column_stack([f(2 * np.pi * k * tt / per) for k in range(1, K + 1) for f in (np.sin, np.cos)]) if K else np.zeros((L + H, 0))
    return T[:L], T[L:], S[:L], S[L:]

def nbeats_linear(ctx, H, deg, K, per):
    L = len(ctx); Tb, Tf, Sb, Sf = basis(L, H, deg, K, per)
    th = np.linalg.lstsq(Tb, ctx, rcond=None)[0]           # 趋势块
    r1 = ctx - Tb @ th
    ts = np.linalg.lstsq(Sb, r1, rcond=None)[0] if K else np.zeros(0)   # 季节块作用在残差上
    r2 = r1 - (Sb @ ts if K else 0)
    return Tf @ th, (Sf @ ts if K else np.zeros(H)), ctx.var(), r1.var(), r2.var()

def activity(n, rng, per=24, slope=0.004):
    tt = np.arange(n); e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.6 * e[i - 1] + 0.3 * rng.standard_normal()
    return 5 + slope * tt + 0.6 * np.sin(2 * np.pi * tt / per) + 0.3 * np.cos(4 * np.pi * tt / per) + e

s = activity(4000, rng); L, H = 168, 24; res = {k: [] for k in ("naive", "snaive", "trend", "trend+season")}
var_b = []
for o in range(L, len(s) - H, 37):
    ctx, fut = s[o - L:o], s[o:o + H]
    ft, fs, v0, v1, v2 = nbeats_linear(ctx, H, 1, 3, 24); var_b.append((v0, v1, v2))
    res["naive"].append(np.mean((fut - ctx[-1]) ** 2)); res["snaive"].append(np.mean((fut - ctx[-24:]) ** 2))
    res["trend"].append(np.mean((fut - ft) ** 2)); res["trend+season"].append(np.mean((fut - ft - fs) ** 2))
vb = np.mean(var_b, 0)
print(f"    backcast variance: input {vb[0]:.3f} -> after trend block {vb[1]:.3f} -> after season block {vb[2]:.3f}")
print("    24-step MSE: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in res.items()))

# ---------------------------------------------------------------
print("\n[4] Patch tokens + (untrained) attention = analog forecasting; H=24, period 24")
def season_series(n, rng, per=24):
    tt = np.arange(n); e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.7 * e[i - 1] + 0.4 * rng.standard_normal()
    return np.sin(2 * np.pi * tt / per) + 0.5 * np.sin(4 * np.pi * tt / per + 1) + e

def patch_attn(x, L, P, H=24, temp=0.3, step=7):
    errs = []
    for o in range(L, len(x) - H, step):
        q = x[o - P:o]; qc = q - q.mean(); ks, vs = [], []
        for e in range(o - H, o - L + P - 1, -P):     # 键 = 回看窗口内的 patch，值 = 它后面的 H 个点
            k = x[e - P:e]; ks.append(k - k.mean()); vs.append(x[e:e + H] - k.mean())
        sc = -((np.array(ks) - qc) ** 2).mean(1) / temp
        w = np.exp(sc - sc.max()); w /= w.sum()
        errs.append(np.mean((x[o:o + H] - q.mean() - w @ np.array(vs)) ** 2))
    return np.mean(errs)

xp = season_series(3000, rng)
Ps = [1, 2, 4, 8, 12, 24, 48, 72]
for L in (96, 336):
    print(f"    L={L}: " + ", ".join(f"P={P}:{patch_attn(xp, L, P):.3f}" for P in Ps))
print(f"    tokens N=L/P for L=336: " + ", ".join(f"P={P}:{336 // P}" for P in Ps) + "  (attention cost ~ N^2)")

# ---------------------------------------------------------------
print("\n[5] DLinear decomposition and linear vs MLP")
x5 = np.array([10., 12, 11, 15, 14])
def mavg(x, k):
    pad = (k - 1) // 2; xp_ = np.concatenate([np.repeat(x[0], pad), x, np.repeat(x[-1], k - 1 - pad)])
    return np.convolve(xp_, np.ones(k) / k, mode="valid")
tr5 = mavg(x5, 3); rm5 = x5 - tr5
wT = np.array([0, 0, 0, -1, 2.]); wR = np.array([0, 0, 0, 0, -0.5])
print(f"    toy trend {tr5}, remainder {rm5}")
print(f"    forecast = wT.trend + wR.remainder = {wT @ tr5:.4f} + {wR @ rm5:.4f} = {wT @ tr5 + wR @ rm5:.4f}")

def gen(kind, n, rng, sig=0.5):
    z = np.zeros(n + 200); tt = np.arange(n + 200)
    for t in range(2, n + 200):
        e = sig * rng.standard_normal()
        if kind == "linear AR": z[t] = 0.6 * z[t - 1] + 0.25 * z[t - 2] + e
        elif kind == "nonlinear ExpAR": z[t] = (0.4 + 1.5 * np.exp(-z[t - 1] ** 2)) * z[t - 1] + e
        else: z[t] = 0.6 * z[t - 1] + e
    if kind == "seasonal": z = z + np.sin(2 * np.pi * tt / 24)
    return z[200:]

def dlinear_feats(X, k=7):
    T = np.stack([mavg(r, k) for r in X]); return np.column_stack([T, X - T])

for kind in ("linear AR", "nonlinear ExpAR", "seasonal"):
    out = []
    for n in (300, 3000):
        m = {"naive": [], "linear": [], "DLinear": [], "MLP": []}
        for rep in range(3):
            z = gen(kind, n + 2000, rng); L = 24 if kind == "seasonal" else 8
            X, Y = lagmat(z, L); Y = Y[:, 0]; Xtr, ytr, Xte, yte = X[:n], Y[:n], X[n:], Y[n:]
            m["naive"].append(np.mean((yte - Xte[:, -1]) ** 2))
            m["linear"].append(np.mean((yte - ridge_pred(ridge(Xtr, ytr), Xte)) ** 2))
            m["DLinear"].append(np.mean((yte - ridge_pred(ridge(dlinear_feats(Xtr), ytr, 1e-6), dlinear_feats(Xte))) ** 2))
            net = MLPRegressor(hidden_layer_sizes=(16,), activation="tanh", alpha=1e-3, learning_rate_init=0.01,
                               max_iter=1500, random_state=rep).fit(Xtr, ytr)
            m["MLP"].append(np.mean((yte - net.predict(Xte)) ** 2))
        out.append(f"n={n}: " + " ".join(f"{k} {np.mean(v):.3f}" for k, v in m.items()))
    print(f"    {kind:16s} (noise var 0.25) " + " | ".join(out))

# ---------------------------------------------------------------
print("\n[6] Probabilistic heads on GARCH(1,1) daily returns (alpha=0.10, beta=0.85, ~60% annual vol)")
def garch(n, rng, a=0.10, b=0.85, vol=0.6 / np.sqrt(365)):
    w = vol ** 2 * (1 - a - b); r = np.zeros(n); s2 = np.full(n, vol ** 2)
    for t in range(1, n):
        s2[t] = w + a * r[t - 1] ** 2 + b * s2[t - 1]; r[t] = np.sqrt(s2[t]) * rng.standard_normal()
    return r, s2

r, s2 = garch(8000, rng)
ew = np.zeros_like(r); ew[0] = r[:250].var()
for t in range(1, len(r)):
    ew[t] = 0.94 * ew[t - 1] + 0.06 * r[t - 1] ** 2          # ew[t] 只用到 t-1 及以前
sh = np.sqrt(ew); ntr = 4000
taus = [0.05, 0.25, 0.5, 0.75, 0.95]

def wquantile(v, w, tau):
    o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum(); return v[o][np.searchsorted(cw, tau)]

hi = sh[ntr:] > np.quantile(sh[ntr:], 2 / 3); lo = sh[ntr:] < np.quantile(sh[ntr:], 1 / 3)
for tau in (0.05, 0.95):
    c = np.quantile(r[:ntr], tau); b_ = wquantile(r[:ntr] / sh[:ntr], sh[:ntr], tau)
    qr = QuantileRegressor(quantile=tau, alpha=0, fit_intercept=False, solver="highs").fit(sh[:ntr, None], r[:ntr])
    yt = r[ntr:]; cc = yt < c; cb = yt < b_ * sh[ntr:]
    print(f"    tau={tau}: b_tau={b_:.4f} (sklearn QuantileRegressor {qr.coef_[0]:.4f}); hit rate const {cc.mean():.3f} "
          f"[low-vol {cc[lo].mean():.3f}, high-vol {cc[hi].mean():.3f}] | cond {cb.mean():.3f} [low {cb[lo].mean():.3f}, high {cb[hi].mean():.3f}]")

def em_gmm(x, K, it=300, seed=0):
    g = np.random.default_rng(seed); pi = np.full(K, 1 / K); mu = g.choice(x, K); sd = np.full(K, x.std()) * np.linspace(0.5, 2, K)
    for _ in range(it):
        d = pi * stats.norm.pdf(x[:, None], mu, sd); g_ = d / d.sum(1, keepdims=True); nk = g_.sum(0)
        pi = nk / len(x); mu = (g_ * x[:, None]).sum(0) / nk; sd = np.sqrt((g_ * (x[:, None] - mu) ** 2).sum(0) / nk) + 1e-9
    return pi, mu, sd

def jumpy(n, rng):
    j = rng.random(n) < 0.05
    return np.where(j, rng.normal(0, 0.08, n), rng.normal(0.0005, 0.025, n))

xtr, xte = jumpy(5000, rng), jumpy(5000, rng)
for K in (1, 2, 3):
    pi, mu, sd = em_gmm(xtr, K)
    nll = -np.mean(np.log((pi * stats.norm.pdf(xte[:, None], mu, sd)).sum(1)))
    tail = (pi * 2 * stats.norm.sf(0.1, np.abs(mu), sd)).sum()
    print(f"    mixture K={K}: test NLL {nll:.4f}, model P(|r|>10%) {tail:.4f}")
print(f"    empirical P(|r|>10%) on test {np.mean(np.abs(xte) > 0.1):.4f}")

# ---------------------------------------------------------------
print("\n[7] Chronos-style tokenization: mean-abs scaling + uniform bins on [-c, c]")
ctx = np.array([96., 120, 84, 100]); sc = np.mean(np.abs(ctx)); z = ctx / sc
cent = np.linspace(-5, 5, 101); tok = np.abs(z[:, None] - cent).argmin(1)
print(f"    scale s={sc:.1f}, scaled {z}, token ids {tok}, decoded {cent[tok] * sc}")
spike = np.r_[np.full(30, 100.) + rng.normal(0, 2, 30), 2000.]
for name, v in (("no spike", spike[:-1]), ("with spike", spike)):
    sc_ = np.mean(np.abs(v)); rec = np.linspace(-5, 5, 101)[np.abs(v[:30, None] / sc_ - np.linspace(-5, 5, 101)).argmin(1)] * sc_
    print(f"    {name}: s={sc_:.1f}, reconstruction RMSE of the 30 normal points = {np.sqrt(np.mean((rec - v[:30]) ** 2)):.2f}")

# ---------------------------------------------------------------
print("\n[8] A mini 'foundation model': pretrain one global ridge (L=48, H=24) on 300 synthetic series, use zero-shot")
def synth(kind, n, rng):
    tt = np.arange(n); e = np.zeros(n); phi = rng.uniform(0.3, 0.95)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.standard_normal()
    if kind == "ar": return e
    if kind == "season": return e * 0.5 + rng.uniform(1, 3) * np.sin(2 * np.pi * tt / 24 + rng.uniform(0, 6.3))
    if kind == "trend": return np.cumsum(rng.normal(rng.uniform(-0.2, 0.2), 0.5, n)) + 0.3 * e
    if kind == "weekly": return e * 0.5 + 2 * np.sin(2 * np.pi * tt / 168 + rng.uniform(0, 6.3)) + 0.5 * np.sin(2 * np.pi * tt / 24)

def norm_win(X, Y=None):
    m = X.mean(1, keepdims=True); s = X.std(1, keepdims=True) + 1e-8
    return ((X - m) / s, None if Y is None else (Y - m) / s, m, s)

Lz, Hz = 48, 24; XX, YY = [], []
for i in range(300):
    X, Y = lagmat(synth(("ar", "season", "trend")[i % 3], 400, rng), Lz, Hz)
    Xn, Yn, _, _ = norm_win(X, Y); XX.append(Xn); YY.append(Yn)
Wz = ridge(np.vstack(XX), np.vstack(YY), lam=1.0)

def eval_target(kind, nhs=(100, 200, 400, 1000), reps=40):
    """同一段测试期；本地模型只能用测试期之前的 nh 个点。"""
    out = {k: {nh: [] for nh in nhs} for k in ("zero-shot", "local", "seasonal naive")}
    for _ in range(reps):
        s = synth(kind, 1500, rng); Xt, Yt = lagmat(s[1200 - Lz:], Lz, Hz)
        Xn, _, m, sd = norm_win(Xt)
        zs = np.mean((Yt - (m + sd * ridge_pred(Wz, Xn))) ** 2); sn = np.mean((Yt - Xt[:, -24:]) ** 2)
        for nh in nhs:
            Xh, Yh = lagmat(s[1200 - nh:1200], Lz, Hz)
            out["local"][nh].append(np.mean((Yt - ridge_pred(ridge(Xh, Yh, lam=10.0), Xt)) ** 2))
            out["zero-shot"][nh].append(zs); out["seasonal naive"][nh].append(sn)
    for nh in nhs:
        print(f"    target={kind:6s} history={nh:4d}: " + ", ".join(f"{k} {np.mean(v[nh]):.3f}" for k, v in out.items()))

for kind in ("season", "weekly"):
    eval_target(kind)

# ---------------------------------------------------------------
print("\n[9] Signal-to-noise: expected out-of-sample R^2 = R^2 - (1-R^2) p/(n-p-1)")
R2, p, n = 0.01, 20, 1000
print(f"    worked example: R2={R2}, p={p}, n={n}: {R2 - (1 - R2) * p / (n - p - 1):.4f}")
oos = []
for rep in range(400):
    Xp = rng.standard_normal((n, p)); beta = np.zeros(p); beta[0] = np.sqrt(R2 / (1 - R2))
    y = Xp @ beta + rng.standard_normal(n); bh = np.linalg.lstsq(Xp, y, rcond=None)[0]
    oos.append(1 - ((bh - beta) @ (bh - beta) + 1) / (beta @ beta + 1))
print(f"    Monte Carlo (400 reps): mean OOS R2 {np.mean(oos):.4f}, P(OOS R2 > 0) = {np.mean(np.array(oos) > 0):.3f}")

def r2_oos(y, f, ytr): return 1 - np.mean((y - f) ** 2) / np.mean((y - ytr.mean()) ** 2)

a_, b_ = 0.10, 0.85; m2 = 1.0 / (1 - a_ - b_); E4 = (1 + 2 * (a_ + b_) * m2) / (1 - 3 * a_ ** 2 - 2 * a_ * b_ - b_ ** 2)
print(f"    GARCH theory: best possible 1-step R2 for r^2 = Var(sigma^2)/Var(r^2) = {(E4 - m2 ** 2) / (3 * E4 - m2 ** 2):.4f}")
res = {"return": [], "r^2": [], "5d RV": [], "log volume": [], "return MLP": []}
for rep in range(3):
    r, s2 = garch(6000, rng); n0 = 3000; L = 20
    X, Y = lagmat(r, L); y = Y[:, 0]
    res["return"].append(r2_oos(y[n0:], ridge_pred(ridge(X[:n0], y[:n0]), X[n0:]), y[:n0]))
    net = MLPRegressor(hidden_layer_sizes=(16,), activation="tanh", alpha=1e-3, max_iter=800, random_state=rep).fit(X[:n0] / 0.03, y[:n0] / 0.03)
    res["return MLP"].append(r2_oos(y[n0:], 0.03 * net.predict(X[n0:] / 0.03), y[:n0]))
    q = r ** 2; X, Y = lagmat(q, L); y = Y[:, 0]
    res["r^2"].append(r2_oos(y[n0:], ridge_pred(ridge(X[:n0], y[:n0]), X[n0:]), y[:n0]))
    X, Y = lagmat(q, L, 5); y = Y.sum(1)
    res["5d RV"].append(r2_oos(y[n0:], ridge_pred(ridge(X[:n0], y[:n0]), X[n0:]), y[:n0]))
    lv = activity(6000, rng, slope=0.0); X, Y = lagmat(lv, 48); y = Y[:, 0]
    res["log volume"].append(r2_oos(y[n0:], ridge_pred(ridge(X[:n0], y[:n0]), X[n0:]), y[:n0]))
print("    OOS R2 (3 reps, mean [min, max]): " + "; ".join(f"{k} {np.mean(v):.4f} [{min(v):.4f}, {max(v):.4f}]" for k, v in res.items()))
