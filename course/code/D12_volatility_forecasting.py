"""D12 波动率预测：代理、双幂变差、周期、GARCH 多期预测、HAR、对数修正、HARQ、损失与 Mincer–Zarnowitz、
滚动样本外比较（含机器学习）、隐含方差、VaR 与目标波动率仓位。

只用 numpy / scipy / scikit-learn。全章共用一个模拟的 24 小时市场，真实方差已知：
  · 平均日方差 10（%²），日波动率约 3.2%，年化约 60%，是加密主流币常见的量级，不对应任何历史时期；
  · ln(连续方差) = 常数 + 快 + 中 + 慢，三个成分都是 AR(1)，半衰期约 1.4 天、13.5 天、138 天；
    连续方差指价格不跳时的方差，不含跳跃；
  · 昨天跌，今天方差升高（成分的冲击与昨天的标准化收益相关 −0.4）；平均 10 天一次跳跃，跳幅标准差 3%，约占总方差 9%；
  · 一天里的小时形状与 D06 相同；周末的波动率是工作日的 0.8 倍。
单位：收益用 %，方差用 %²（每天）。
"""
import math
import os
import warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")               # 矩阵都很小，单线程反而更快
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
np.set_printoptions(precision=3, suppress=True)
M = 288                                                       # 一天 288 个 5 分钟收益
PHI, VX = np.array([0.60, 0.95, 0.995]), np.array([0.15, 0.15, 0.25])
RHO, LAM, SJ, CBAR, WK = 0.4, 0.1, 3.0, 9.1, 0.8
SX = np.sqrt(VX * (1 - PHI ** 2))                             # 三个 AR(1) 的冲击标准差
CX = RHO ** 2 * np.outer(SX, SX) / (1 - np.outer(PHI, PHI))   # 三个成分共用昨天的涨跌，所以彼此有一点相关
CX[np.diag_indices(3)] = VX
MU = math.log(CBAR) - CX.sum() / 2                            # 让连续方差的平均等于 CBAR
hrs = np.arange(24)
f_hour = 1 + 0.35 * np.cos(2 * np.pi * (hrs - 15) / 24) + 0.4 * np.isin(hrs, [0, 8, 16])
f_hour /= np.sqrt(np.mean(f_hour ** 2))
wk7 = np.where(np.arange(7) >= 5, WK, 1.0) ** 2
wk7 /= wk7.mean()                                             # 周内因子（方差），平均为 1


def simulate(T, rng, burn=602, inter=0.0):
    """返回 T 天的 5 分钟收益 r、真实方差 V = C + λσ_J²、最优预测 opt（知道昨天的全部状态）等。burn 是 7 的倍数，第 0 天是周一。
    inter > 0 时多一条规则（只在 [11] 末尾用）：高波动时期跌了更乱，低波动时期涨了更乱。"""
    N = T + burn
    share = np.repeat(f_hour ** 2, M // 24) / M               # 每个 5 分钟占全天方差的比例，合计 1
    Z = rng.standard_normal((N, M))
    zday = Z @ np.sqrt(share)                                 # 当天的标准化收益，N(0, 1)
    e = rng.standard_normal((N, 3))
    X, x, z, extra = np.zeros((N, 3)), np.zeros(3), 0.0, np.zeros(N)
    for t in range(N):
        x = PHI * x + SX * (-RHO * z + math.sqrt(1 - RHO ** 2) * e[t])
        extra[t] = -inter * z * np.sign(x[1] + x[2])
        X[t], z = x, zday[t]
    w = wk7[np.arange(N) % 7]
    C = np.exp(MU + X.sum(1) + extra) * w
    r = Z * np.sqrt(C[:, None] * share)
    J2 = np.zeros(N)
    for t in range(N):
        for _ in range(rng.poisson(LAM)):
            j = rng.normal(0, SJ)
            r[t, rng.integers(M)] += j
            J2[t] += j * j
    k = slice(burn, None)
    D = dict(r=r[k], C=C[k], V=C[k] + LAM * SJ ** 2, J2=J2[k], w=w[k], X=X[k], z=zday[k])
    D["opt"] = np.r_[np.nan, expected_path(D["X"][:-1], D["z"][:-1], [1])[:, 0] * w[k][1:] + LAM * SJ ** 2]
    return D


def expected_path(X, z, ks):
    """站在当天收盘（知道 X、z）时，k 天后连续方差的条件期望（对数正态的均值公式），不含周内因子。"""
    own = lambda n: (1 - RHO ** 2) * np.sum((SX * PHI ** n) ** 2)            # 各成分自己的冲击
    common = lambda n: RHO ** 2 * np.sum(SX * PHI ** n) ** 2                 # 涨跌带来的共同冲击；明天要用的那次已经知道
    out = []
    for k in ks:
        m = MU + (X * PHI ** k).sum(1) - RHO * z * (SX * PHI ** (k - 1)).sum()
        v = sum(own(n) for n in range(k)) + sum(common(n) for n in range(k - 1))
        out.append(np.exp(m + v / 2))
    return np.stack(out, 1)


def daily_measures(r):
    """日收益、RV、双幂变差 BV、已实现四次方 RQ。"""
    m, a = r.shape[1], np.abs(r)
    return r.sum(1), (r ** 2).sum(1), np.pi / 2 * m / (m - 1) * (a[:, 1:] * a[:, :-1]).sum(1), m / 3 * (r ** 4).sum(1)


def coarsen(r, m):
    return r.reshape(len(r), m, -1).sum(2)


def past_mean(x, k):
    """out[t] = x[t−k..t−1] 的平均；长度 len(x)+1，最后一个是「明天」要用的。"""
    c = np.r_[0, np.cumsum(x)]
    out = np.full(len(x) + 1, np.nan)
    out[k:] = (c[k:] - c[:-k]) / k
    return out


def har_x(x):
    """HAR 的四列：常数、过去 1 天、7 天、30 天的平均。第 t 行只用到第 t−1 天。"""
    return np.c_[np.ones(len(x) + 1), past_mean(x, 1), past_mean(x, 7), past_mean(x, 30)]


ols = lambda X, y: np.linalg.lstsq(X, y, rcond=None)[0]
qlike = lambda P, h: P / h - np.log(P / h) - 1                # 与 E10 的定义相同


def acf(x, lags):
    x = x - x.mean()
    return np.array([np.mean(x[l:] * x[:len(x) - l]) for l in lags]) / np.mean(x * x)


def dm(d, L=None):
    """Diebold–Mariano 统计量，Newey–West 长期方差（E10）。"""
    n, c = len(d), d - d.mean()
    L = int(4 * (n / 100) ** (2 / 9)) if L is None else L
    s = np.mean(c * c) + 2 * sum((1 - l / (L + 1)) * np.sum(c[l:] * c[:-l]) / n for l in range(1, L + 1))
    return d.mean() / math.sqrt(s / n)


D = simulate(4000, np.random.default_rng(12))
r5, V, w = D["r"], D["V"], D["w"]
R, RV, BV, RQ = daily_measures(r5)

# ---------------------------------------------------------------
print("[1] 模拟市场：4000 天，每天 288 个 5 分钟收益")
print(f"    平均真实方差 {V.mean():.2f}，平均 RV {RV.mean():.2f}，年化波动率 {math.sqrt(365 * V.mean()):.1f}%；跳跃占 RV 的 {D['J2'].mean() / RV.mean():.1%}")
print(f"    日收益峰度 {np.mean(R ** 4) / np.mean(R ** 2) ** 2:.2f}（正态是 3）；ln RV 的标准差 {np.log(RV).std():.2f}")
L_ = [1, 7, 30, 60]
for nm, x in [("日收益 r", R), ("平方收益 r²", R ** 2), ("ln RV", np.log(RV))]:
    print(f"    {nm:<8} 的自相关，滞后 1、7、30、60 天：" + "  ".join(f"{v:+.3f}" for v in acf(x, L_)))
lw = np.log(RV / w)
print("    昨天的收益与今天 ln RV 的相关 " + f"{np.corrcoef(R[:-1], lw[1:])[0, 1]:+.3f}；反过来，昨天的 ln RV 与今天收益的相关 {np.corrcoef(lw[:-1], R[1:])[0, 1]:+.3f}")

# ---------------------------------------------------------------
print("\n[2] 拿什么当答案：代理的噪声，以及「完美预测」能拿到的 R²")
rng = np.random.default_rng(2)
n = 40_000
path = np.cumsum(rng.standard_normal((n, M)) / math.sqrt(M), 1)
rngd = np.maximum(path.max(1), 0) - np.minimum(path.min(1), 0)
print("    单日代理 ÷ 真实方差（当天波动率不变、没有跳跃）：均值与标准差")
print(f"      r²            均值 {np.mean(path[:, -1] ** 2):.3f}  标准差 {np.std(path[:, -1] ** 2):.3f}（理论 √2 = 1.414）")
pk = rngd ** 2 / (4 * math.log(2))
print(f"      极差 Parkinson 均值 {pk.mean():.3f}  标准差 {pk.std():.3f}（连续观测的理论 0.638）")
ret = np.diff(np.c_[np.zeros(n), path], axis=1)
for m in [24, 96, 288]:
    rv = (coarsen(ret, m) ** 2).sum(1)
    print(f"      RV，m = {m:>3}    均值 {rv.mean():.3f}  标准差 {rv.std():.3f}（理论 √(2/m) = {math.sqrt(2 / m):.3f}）")
om2, v0 = 0.02 ** 2, 10.0                                      # 每个价格带 2 bp 的噪声；日方差 10（公式来自 D06）
print("    采样太密时噪声抬高 RV（噪声 2 bp，日方差 10）：" + "；".join(
    f"m = {m}，偏差 {2 * m * om2 / v0:+.1%}，标准差 {math.sqrt(2 / m + 8 * om2 / v0 + 12 * m * om2 ** 2 / v0 ** 2):.1%}" for m in [24, 288, 1440, 86400]))
print("    算例 1：真实方差一半时候是 4，一半是 16；预测者每天都报对，对代理做回归的 R² = Var V /(Var V + 2E[V²]/m)")
v2 = rng.choice([4.0, 16.0], 400_000)
for m in [1, 24, 288]:
    P = v2 * rng.gamma(m / 2, 2 / m, len(v2))
    print(f"      m = {m:>3}：公式 {36 / (36 + 2 * 136 / m):.3f}，模拟 {np.corrcoef(P, v2)[0, 1] ** 2:.3f}")
print("    模拟市场里，每天都报出真实方差 V 的人，R² 是：" + "，".join(
    f"{nm} {np.corrcoef(p, V)[0, 1] ** 2:.3f}" for nm, p in [("r²", R ** 2), ("1 小时 RV", (coarsen(r5, 24) ** 2).sum(1)), ("5 分钟 RV", RV)]))

# ---------------------------------------------------------------
print("\n[3] 双幂变差")
z = rng.standard_normal((2, 1_000_000))
print(f"    E|Z| = {np.mean(np.abs(z[0])):.4f}（√(2/π) = {math.sqrt(2 / np.pi):.4f}）；E|Z₁||Z₂| = {np.mean(np.abs(z[0] * z[1])):.4f}（2/π = {2 / np.pi:.4f}）；π/2 = {np.pi / 2:.4f}")
print("    算例 2：连续方差 9（日波动 3%），当天有一次 5% 的跳跃。RV 与 BV 平均各多出多少")
print("      更准的式子：m/(m−1)·|J|σ√(2π/m) − 2σ²/(m−1)，减掉的是被跳跃顶替的两个正常乘积")
for m in [24, 288, 1440]:
    x = rng.standard_normal((20_000, m)) * 3 / math.sqrt(m)
    x[np.arange(len(x)), rng.integers(1, m - 1, len(x))] += -5
    _, rv, bv, _ = daily_measures(x)
    print(f"      m = {m:>4}：RV 多 {rv.mean() - 9:.2f}；BV 多 {bv.mean() - 9:.2f}（近似 |J|σ√(2π/m) = {15 * math.sqrt(2 * np.pi / m):.2f}，更准 {15 * math.sqrt(2 * np.pi / m) * m / (m - 1) - 18 / (m - 1):.2f}）")
x = rng.standard_normal((60_000, M)) / math.sqrt(M)
_, rv, bv, _ = daily_measures(x)
print(f"    没有跳跃时，m·Var：RV {M * rv.var():.2f}（理论 2），BV {M * bv.var():.2f}（理论 π²/4 + π − 3 = {np.pi ** 2 / 4 + np.pi - 3:.3f}）")
Jhat, jd = np.maximum(RV - BV, 0), D["J2"] > 0
print(f"    模拟市场：平均连续方差 {D['C'].mean():.2f}，平均 BV {BV.mean():.2f}；有跳跃的日子 {jd.mean():.1%}")
print(f"      估计的跳跃部分 max(RV−BV, 0) 与真实跳跃平方和的相关 {np.corrcoef(Jhat, D['J2'])[0, 1]:.3f}；没有跳跃的日子，它平均也有 {Jhat[~jd].mean():.2f}")

# ---------------------------------------------------------------
print("\n[4] 周期：先除掉，再建模（因子只用前 1000 天估计）")
W0 = 1000
hour_rv = (r5.reshape(len(r5), 24, -1) ** 2).sum(2)
fh = np.mean(hour_rv[:W0] / RV[:W0, None], 0) * 24            # 每小时占全天的份额，乘 24 后平均为 1（方差）


def week_factor(rv):
    """每天的 RV 除以以它为中心的 7 天平均，再按星期几取平均。"""
    t = np.arange(3, len(rv) - 3)
    ratio = rv[t] / np.array([rv[i - 3:i + 4].mean() for i in t])
    f = np.array([ratio[t % 7 == d].mean() for d in range(7)])
    return f / f.mean()


wh = week_factor(RV[:W0])
print(f"    小时因子（波动率）：最高 {math.sqrt(fh.max()):.2f}，最低 {math.sqrt(fh.min()):.2f}；真值 {f_hour.max():.2f} 与 {f_hour.min():.2f}；与真值的相关 {np.corrcoef(np.sqrt(fh), f_hour)[0, 1]:.3f}")
print(f"    周内因子（方差）：估计工作日平均 {wh[:5].mean():.2f}、周末平均 {wh[5:].mean():.2f}；真值 {wk7[0]:.2f}、{wk7[6]:.2f}")
wd = np.resize(wh, len(RV))
te, tr = np.arange(W0, len(RV)), np.arange(30, W0)


def har_fixed(x, scale):
    b = ols(har_x(x)[tr], x[tr])
    return np.maximum(har_x(x)[te] @ b, x[tr].min()) * scale[te]


for nm, h in [("不处理周末", har_fixed(RV, np.ones(len(RV)))), ("先除掉再乘回", har_fixed(RV / wd, wd))]:
    print(f"    日频 HAR，{nm}：样本外 QLIKE（对真实方差）{np.mean(qlike(V[te], h)):.4f}")
hv = hour_rv[:3000].ravel()                                   # 逐小时：预测下一小时的方差
true_h = ((D["C"][:3000, None] * f_hour ** 2 + LAM * SJ ** 2) / 24).ravel()
fac = np.tile(fh, 3000) * np.repeat(np.resize(wh, 3000), 24)
ew = lambda x, lam: np.r_[np.nan, lfilter([1 - lam], [1, -lam], x, zi=[lam * x[:200].mean()])[0][:-1]]
kk = slice(W0 * 24, None)
for lam in [0.80, 0.94]:
    a, b = ew(hv, lam), ew(hv / fac, lam) * fac
    print(f"    逐小时 EWMA（λ = {lam:.2f}）：直接用 {np.mean(qlike(true_h, a)[kk]):.4f}，先除周期 {np.mean(qlike(true_h, b)[kk]):.4f}")
ah, bh = np.log(hv + 1e-6), np.log(hv / fac + 1e-6)
print("    小时 ln RV 的自相关，滞后 12、24、36 小时：原始 " + " ".join(f"{v:.3f}" for v in acf(ah, [12, 24, 36])) + "；除掉周期 " + " ".join(f"{v:.3f}" for v in acf(bh, [12, 24, 36])))

# ---------------------------------------------------------------
print("\n[5] GARCH 的多期预测（逐天的公式在 A15 的 3.3 推过，这里用它的 H 天之和）")
p, vb, v1, H = 0.97, 10.0, 25.0, 30
ks = np.arange(1, H + 1)
path_k = vb + p ** (ks - 1) * (v1 - vb)
closed = H * vb + (v1 - vb) * (1 - p ** H) / (1 - p)
print(f"    算例 3：长期方差 10，持续性 0.97，明天的方差 25。第 2、10、30 天 {path_k[1]:.2f}、{path_k[9]:.2f}、{path_k[29]:.2f}；半衰期 {math.log(0.5) / math.log(p):.1f} 天")
print(f"      30 天累积方差：逐天相加 {path_k.sum():.1f}，公式 {closed:.1f}；平均每天 {closed / H:.2f}，年化 {math.sqrt(365 * closed / H):.1f}%；用 √30 规则年化 {math.sqrt(365 * v1):.1f}%")
al, be, om, npath = 0.10, 0.87, 0.3, 200_000
s2, acc, rs = np.full(npath, v1), np.zeros(npath), np.zeros(npath)
for _ in range(H):
    rr = np.sqrt(s2) * rng.standard_normal(npath)
    acc += rr ** 2; rs += rr
    s2 = om + al * rr ** 2 + be * s2
print(f"      模拟 20 万条路径（α = 0.10，β = 0.87）：第 31 天的平均方差 {s2.mean():.2f}（公式 {vb + p ** 30 * 15:.2f}），30 天收益的方差 {rs.var():.1f}")


def garch_filter(th, r2, neg, v0):
    """返回 σ²_{t+1}（用到第 t 天为止）。th = (ω, α, β, γ)，γ 只在下跌日起作用（GJR）。"""
    o, a, b, g = th
    return lfilter([1.0], [1.0, -b], o + a * r2 + g * r2 * neg, zi=[b * v0])[0]


def fit_garch(R, gjr=False):
    r2, neg, v0 = R ** 2, (R < 0).astype(float), np.mean(R ** 2)

    def unpack(q):
        s = 1 / (1 + math.exp(-q[0]))                         # 持续性在 (0, 1)
        a = s * (1 / (1 + math.exp(-q[1])))                   # 分给「反应」的部分
        g = 2 * a * (1 / (1 + math.exp(-q[2]))) if gjr else 0.0   # 反应里归「只对下跌」的部分
        return v0 * math.exp(q[-1]) * (1 - s), a - g / 2, s - a, g

    def nll(q):
        h = np.r_[v0, garch_filter(unpack(q), r2, neg, v0)[:-1]]
        return 0.5 * np.sum(np.log(h) + r2 / h)
    q0 = [3.5, -2.2] + ([-0.5] if gjr else []) + [0.0]
    res = minimize(nll, q0, method="Nelder-Mead", options=dict(maxiter=900, xatol=1e-3, fatol=1e-3))
    return unpack(res.x), res.fun


def egarch_filter(q, R, v0):
    """ln σ²_{t+1} = ω + β ln σ²_t + a(|z_t| − √(2/π)) + g z_t；返回 ln σ²_{t+1} 序列。"""
    o, b, a, g = q
    l, out, c = math.log(v0), [], math.sqrt(2 / math.pi)
    for x in R:
        zt = x * math.exp(-0.5 * l)
        l = min(max(o + b * l + a * (abs(zt) - c) + g * zt, -5.0), 9.0)
        out.append(l)
    return np.array(out)


def fit_egarch(R):
    v0, r2, Rl = np.mean(R ** 2), R ** 2, R.tolist()

    def nll(q):
        if not 0 < q[1] < 0.9999:
            return 1e10
        l = np.r_[math.log(v0), egarch_filter(q, Rl, v0)[:-1]]
        return 0.5 * np.sum(l + r2 * np.exp(-l))
    res = minimize(nll, [0.05 * math.log(v0), 0.95, 0.2, -0.05], method="Nelder-Mead", options=dict(maxiter=500, xatol=1e-3, fatol=1e-2))
    return res.x, res.fun


Rw = R / np.sqrt(wd)                                          # 除掉周内因子的收益
(gp, gl), (jp, jl), (ep, el) = fit_garch(Rw[:2000]), fit_garch(Rw[:2000], True), fit_egarch(Rw[:2000])
hl = lambda s: math.log(0.5) / math.log(s)
print("    对模拟市场的前 2000 天做极大似然：")
print(f"      GARCH  α {gp[1]:.3f}  β {gp[2]:.3f}         持续性 {gp[1] + gp[2]:.3f}，半衰期 {hl(gp[1] + gp[2]):.0f} 天")
print(f"      GJR    α {jp[1]:.3f}  β {jp[2]:.3f}  γ {jp[3]:.3f}  持续性 {jp[1] + jp[2] + jp[3] / 2:.3f}，对数似然比 GARCH 高 {gl - jl:.1f}")
print(f"      EGARCH β {ep[1]:.3f}  |z| 的系数 {ep[2]:.3f}  z 的系数 {ep[3]:.3f}，对数似然比 GARCH 高 {gl - el:.1f}")
mc = lambda x1, x3: expected_path(np.array([[x1, 0, x3]]), np.zeros(1), range(1, 121))[0] + LAM * SJ ** 2
print(f"      GJR 往后推时漏掉 γ/2：持续性变成 {jp[1] + jp[2]:.3f}，半衰期从 {hl(jp[1] + jp[2] + jp[3] / 2):.0f} 天变成 {hl(jp[1] + jp[2]):.0f} 天")


def egarch_gap(a, g, be, k):
    """EGARCH 往后第 k 天：真正的条件平均 ÷「把以后的冲击都当成 0」直接推的结果（z 为标准正态）。"""
    N, out = stats.norm.cdf, 1.0
    for i in range(k - 1):
        u, v = be ** i * (a + g), be ** i * (a - g)
        out *= math.exp(-be ** i * a * math.sqrt(2 / math.pi)) * (math.exp(u * u / 2) * N(u) + math.exp(v * v / 2) * N(v))
    return out


print("      EGARCH 直接推的偏差：第 2、10、30 天，真正的平均是它的 " + "、".join(f"{egarch_gap(ep[2], ep[3], ep[1], k):.3f}" for k in (2, 10, 30)) + " 倍")
print("    同样预测明天的方差是 25，来路不同，真实的条件期望在第 1、10、30、120 天：")
need = math.log(25 - LAM * SJ ** 2) - math.log(mc(0, 0)[0] - LAM * SJ ** 2)       # ln C 明天要比平时高出多少
for nm, a, b in [("只有快成分升高", need / PHI[0], 0.0), ("只有慢成分升高", 0.0, need / PHI[2])]:
    q = mc(a, b)
    print(f"      {nm}：{q[0]:.1f}、{q[9]:.1f}、{q[29]:.1f}、{q[119]:.1f}")

# ---------------------------------------------------------------
print("\n[6] HAR：三个平均怎样近似长记忆")
b_ex = np.array([0.5, 0.35, 0.35, 0.25])
phi = lambda b: np.r_[b[1] + b[2] / 7 + b[3] / 30, np.full(6, b[2] / 7 + b[3] / 30), np.full(23, b[3] / 30)]
print(f"    算例 4：昨天 25、近 7 天平均 16、近 30 天平均 10，系数 0.5、0.35、0.35、0.25 → 明天 {b_ex @ [1, 25, 16, 10]:.2f}")
ph = phi(b_ex)
print(f"      写成 AR(30)：第 1 个系数 {ph[0]:.4f}，第 2–7 个 {ph[1]:.4f}，第 8–30 个 {ph[7]:.4f}，合计 {ph.sum():.2f}；长期平均 {0.5 / (1 - ph.sum()):.1f}")
RVa = RV / wd
bh_ = ols(har_x(RVa)[tr], RVa[tr]); bl_ = ols(har_x(np.log(RVa))[tr], np.log(RVa)[tr])
print(f"    前 1000 天的 OLS：RV 的系数（日、周、月）{bh_[1:]}，ln RV 的系数 {bl_[1:]}")


def har_population(rho, blocks):
    """已知自相关 rho 时，HAR 的总体系数（正规方程），再写成 AR(30)。"""
    B = np.array([np.r_[np.full(n, 1 / n), np.zeros(30 - n)] for n in blocks])
    G = rho[np.abs(np.subtract.outer(np.arange(30), np.arange(30)))]
    b = np.linalg.solve(B @ G @ B.T, B @ rho[1:31])
    return b, b @ B


def implied_acf(ph, K):
    """AR(30) 的自相关：前 30 个解 Yule–Walker 方程，之后按递推。"""
    P_ = len(ph); A, c = np.eye(P_), ph.copy()
    for k in range(1, P_ + 1):
        for j in range(1, P_ + 1):
            if j != k:
                A[k - 1, abs(k - j) - 1] -= ph[j - 1]
    rho = [1.0, *np.linalg.solve(A, c)]
    for k in range(P_ + 1, K + 1):
        rho.append(sum(ph[j] * rho[k - 1 - j] for j in range(P_)))
    return np.array(rho)


lag = np.arange(301)
NOISE = 0.05                                                  # ln RV 里测量误差的方差（量级）
rho3 = (CX.sum(1) * PHI ** lag[:, None]).sum(1) / (CX.sum() + NOISE); rho3[0] = 1
d = 0.4
rhod = np.exp(np.array([math.lgamma(k + d) + math.lgamma(1 - d) - math.lgamma(k - d + 1) - math.lgamma(d) for k in lag]))
show = [1, 7, 30, 100]
for nm, rho in [("三个成分的市场", rho3), ("幂律衰减（分数差分，d = 0.4）", rhod)]:
    print(f"    {nm}：真实自相关在滞后 1、7、30、100 天 " + " ".join(f"{v:.3f}" for v in rho[show]))
    for bl in [(1,), (1, 7), (1, 7, 30)]:
        b, ph = har_population(rho, bl)
        root = np.abs(np.roots(np.r_[1, -ph])).max()
        print(f"      只用 {str(bl):<11} 天的平均：系数 {b}，模型的自相关 " + " ".join(f"{v:.3f}" for v in implied_acf(ph, 100)[show]) + f"，最终半衰期 {hl(root):.0f} 天")

# ---------------------------------------------------------------
print("\n[7] 往后看很多天：直接与迭代，对数与修正（目标是未来 H 天的平均方差，参数用前 1500 天估计）")
Va = V / w
S0 = 1500


def future_mean(x, H):
    """y[t] = x[t..t+H−1] 的平均（第 t 天预测时，过去只到 t−1）。"""
    c = np.r_[0, np.cumsum(x)]
    return np.r_[(c[H:] - c[:-H]) / H, np.full(H - 1, np.nan)]


def iterate_har(b, hist, H):
    """把 HAR 当 AR(30) 逐天往前推；hist[:, 0] 是昨天。"""
    ph, h, out = phi(b), hist.copy(), []
    for _ in range(H):
        f = b[0] + h @ ph
        out.append(f); h = np.c_[f, h[:, :-1]]
    return np.mean(out, 0)


lags30 = lambda x, idx: np.stack([x[idx - 1 - j] for j in range(30)], 1)
lRV, Xl, Xr = np.log(RVa), har_x(np.log(RVa)), har_x(RVa)
print("      H   直接 HAR       迭代 HAR       对数，直接取指数   对数，加偏差修正     （每格：平均预测/平均真值，QLIKE）；残差标准差：训练期 / 检验期")
for H in [1, 5, 10, 30]:
    y, yv = future_mean(RVa, H), future_mean(Va, H)
    a = np.arange(30, S0 - H + 1); q = np.arange(S0, len(RVa) - H + 1)     # 估计时，目标必须在第 S0 天之前走完
    f1 = np.maximum(Xr[q] @ ols(Xr[a], y[a]), RVa[a].min())
    f2 = np.maximum(iterate_har(ols(Xr[30:S0], RVa[30:S0]), lags30(RVa, q), H), RVa[a].min())
    bl = ols(Xl[a], np.log(y[a])); res = np.log(y[a]) - Xl[a] @ bl
    f3 = np.exp(Xl[q] @ bl); f4 = f3 * np.mean(np.exp(res)); out_ = np.log(y[q]) - Xl[q] @ bl
    print(f"    {H:>3} " + "".join(f"  {f.mean() / yv[q].mean():.3f} {np.mean(qlike(yv[q], f)):.4f}  " for f in (f1, f2, f3, f4)) + f"  修正倍数 {np.mean(np.exp(res)):.3f}，e^(s²/2) = {math.exp(res.var() / 2):.3f}；{res.std():.3f} / {out_.std():.3f}，检验期残差给出的倍数 {np.mean(np.exp(out_ - out_.mean())):.3f}")

# ---------------------------------------------------------------
print("\n[8] 测量误差让系数变小，HARQ 怎样修正")
rng = np.random.default_rng(8)
n = 300_000                                                   # 先看最简单的情形：V 是 AR(1) 型的对数正态，RV = V·χ²_m/m
lx = lfilter([1], [1, -0.9], rng.standard_normal(n) * math.sqrt(0.5 * (1 - 0.81)))
Vs = 10 * np.exp(lx - 0.25)
true_b = np.cov(Vs[1:], Vs[:-1])[0, 1] / np.var(Vs[:-1])
print(f"    真实方差对昨天真实方差的斜率 {true_b:.3f}")
for m in [6, 24, 96, 288]:
    rv = Vs * rng.gamma(m / 2, 2 / m, n)
    kap = np.var(Vs) / (np.var(Vs) + 2 / m * np.mean(Vs ** 2))
    print(f"      m = {m:>3}：可靠性 κ = {kap:.3f}，斜率 κ·β = {kap * true_b:.3f}，回归估出 {np.cov(rv[1:], rv[:-1])[0, 1] / np.var(rv[:-1]):.3f}")
ev2, vv = 100 * math.exp(0.5), 100 * (math.exp(0.5) - 1)       # 对数正态：均值 10，ln V 的方差 0.5
print(f"    算例 5：E[V²] = {ev2:.1f}，Var V = {vv:.1f}，m = 24 → κ = {vv / (vv + 2 * ev2 / 24):.3f}；真斜率 {(math.exp(0.45) - 1) / (math.exp(0.5) - 1):.3f}，回归会得到 {(math.exp(0.45) - 1) / (math.exp(0.5) - 1) * vv / (vv + 2 * ev2 / 24):.3f}")
print("    模拟市场（全样本拟合，只看形状）：把日子按昨天的 RV 分组，比较今天的平均 RV 与两种模型的平均预测")
for m in [24, 288]:
    _, rv, _, rq = daily_measures(coarsen(r5, m) / np.sqrt(wd)[:, None])
    X_, y1, sel = har_x(rv), np.r_[np.nan, rv[:-1]], np.arange(30, len(rv))
    XQ = np.c_[X_[:-1], np.r_[np.nan, np.sqrt(rq[:-1])] * y1]
    b1, b2 = ols(X_[sel], rv[sel]), ols(XQ[sel], rv[sel])
    print(f"      m = {m:>3}：HAR 的日系数 {b1[1]:.3f}；HARQ 的日系数 {b2[1]:.3f} {b2[4]:+.5f}·√RQ")
    qs = np.nanquantile(y1[sel], [0, 0.5, 0.9, 0.99, 1])
    for lo_, hi_, nm in [(qs[0], qs[1], "昨天 RV 在后一半"), (qs[2], qs[3], "最高的 1%–10%  "), (qs[3], qs[4] + 1, "最高的 1%      ")]:
        i = sel[(y1[sel] >= lo_) & (y1[sel] < hi_)]
        print(f"        {nm}：昨天平均 {y1[i].mean():6.2f}，今天实际 {rv[i].mean():6.2f}，HAR {(X_[i] @ b1).mean():6.2f}，HARQ {(XQ[i] @ b2).mean():6.2f}")

W, STEP, T = 1000, 200, len(RV)


def harq_gain(V, rv, sq):
    """单变量情形：今天的 RV 对昨天的 RV 做回归，再加一项 √RQ·RV。返回 β_Q 和两者对真实方差的 QLIKE。"""
    x, y, lo, hi = rv[:-1], rv[1:], rv.min(), rv.max()
    X2 = np.c_[np.ones(len(x)), x, sq[:-1] * x]
    b1, b2 = ols(X2[:, :2], y), ols(X2, y)
    f = lambda h: np.mean(qlike(V[1:], np.where((h < lo) | (h > hi), rv.mean(), h)))
    return b2[2], f(X2[:, :2] @ b1), f(X2 @ b2)


print("    HARQ 的改进从哪里来？先看算例 5 的单变量情形，每档 20 万天")
rng, n = np.random.default_rng(88), 200_000
lx = lfilter([1], [1, -0.9], rng.standard_normal(n) * math.sqrt(0.5 * 0.19)); Vb = 10 * np.exp(lx - 0.25)      # E[V_t | V_{t−1}] ∝ V_{t−1}^0.9，是弯的
sl_, s_e, Vl = (math.exp(0.45) - 1) / (math.exp(0.5) - 1), math.sqrt(0.5 * 0.19), np.full(n, 10.0)
eps = np.exp(s_e * rng.standard_normal(n) - s_e ** 2 / 2)
for t in range(1, n):
    Vl[t] = (10 * (1 - sl_) + sl_ * Vl[t - 1]) * eps[t]       # 斜率相同，但条件平均是直线
for nm, x in [("真实关系是弯的", Vb), ("真实关系是直线", Vl)]:
    for m in [0, 288, 24]:
        if m == 0:
            rv, sq = x, x                                     # 没有测量误差：RV = V，√RQ = V
        else:
            rv, sq = np.empty(n), np.empty(n)
            for i in range(0, n, 20_000):
                y_ = rng.standard_normal((20_000, m)) * np.sqrt(x[i:i + 20_000, None] / m)
                rv[i:i + 20_000], sq[i:i + 20_000] = (y_ ** 2).sum(1), np.sqrt(m / 3 * (y_ ** 4).sum(1))
        bq, q1_, q2_ = harq_gain(x, rv, sq)
        ex = np.polyfit(np.log(rv[:-1]), np.log(rv[1:]), 1)[0]
        print(f"      {nm}，{'没有测量误差' if m == 0 else f'm = {m}'}：β_Q {bq:+.5f}，QLIKE {q1_:.4f} → {q2_:.4f}（改进 {1 - q2_ / q1_:.1%}）；ln RV 对昨天 ln RV 的斜率 {ex:.2f}")


def har_pair(RV, RQ, V):
    """滚动样本外：HAR 与 HARQ 对真实方差的 QLIKE。"""
    X, out = har_x(RV), np.full((2, len(RV)), np.nan)
    Xs = [X, np.c_[X, np.r_[np.nan, np.sqrt(RQ) * RV]]]
    for t0 in range(W, len(RV), STEP):
        te, tr, past = np.arange(t0, min(t0 + STEP, len(RV))), np.arange(t0 - W + 30, t0), RV[t0 - W:t0]
        for i, Z in enumerate(Xs):
            h = Z[te] @ ols(Z[tr], RV[tr])
            out[i, te] = np.where((h < past.min()) | (h > past.max()), RV[tr].mean(), h)
    return [np.mean(qlike(V[W:], h[W:])) for h in out]


share5, acc_ = np.repeat(f_hour ** 2, M // 24) / M, []
for s in range(80):
    Dk = simulate(3000, np.random.default_rng(2000 + s)); Ck = Dk["C"] / Dk["w"]
    a = daily_measures(Dk["r"] / np.sqrt(Dk["w"])[:, None])
    b = daily_measures(np.random.default_rng(7000 + s).standard_normal((3000, M)) * np.sqrt(Ck[:, None] * share5))
    acc_.append([har_pair(a[1], a[3], Ck + LAM * SJ ** 2), har_pair(b[1], b[3], Ck), har_pair(Ck, Ck ** 2, Ck)])
print("    本章的市场，80 条路径、滚动样本外，HAR → HARQ 的 QLIKE（对真实方差，周末因子已除掉）：")
for nm, (q1_, q2_) in zip(["有跳跃，5 分钟抽样", "没有跳跃，5 分钟抽样", "没有跳跃，也没有测量误差"], np.mean(acc_, 0)):
    print(f"      {nm}：{q1_:.4f} → {q2_:.4f}，改进 {1 - q2_ / q1_:.1%}")

# ---------------------------------------------------------------


def ew_next(x, lam):
    """第 t 天的预测，只用到第 t−1 天。"""
    return np.r_[np.nan, lfilter([1 - lam], [1, -lam], x, zi=[lam * x[:30].mean()])[0]][:len(x)]


def roll(r, methods, eg=True):
    """滚动样本外：每 STEP 天用最近 W 天重估全部参数（含周内因子），再预测接下来 STEP 天。返回原始尺度的预测。"""
    R, RV, BV, RQ = daily_measures(r)
    T = len(RV); F = {k: np.full(T, np.nan) for k in methods}
    for t0 in range(W, T, STEP):
        te, w7 = np.arange(t0, min(t0 + STEP, T)), week_factor(RV[t0 - W:t0])
        wd = w7[(np.arange(T) - (t0 - W)) % 7]
        rv, r1 = RV / wd, R / np.sqrt(wd)
        c = np.minimum(BV, RV) / wd; j = rv - c
        r2, zs, lrv = r1 ** 2, r1 / np.sqrt(rv), np.log(rv)
        one, tr = (lambda x: np.r_[np.nan, x]), np.arange(t0 - W + 30, t0)
        lo, hi = rv[t0 - W:t0].min(), rv[t0 - W:t0].max()
        XH, XL = har_x(rv), har_x(lrv)
        linear = {"HAR": (XH, rv), "HAR（只用 r²）": (har_x(r2), r2), "HARQ": (np.c_[XH, one(np.sqrt(RQ) / wd) * one(rv)], rv),
                  "HAR-CJ": (np.c_[har_x(c), one(j)], rv)}
        for k, (X, y) in linear.items():
            if k in F:
                h = X[te] @ ols(X[tr], y[tr])
                F[k][te] = np.where((h < lo) | (h > hi), y[tr].mean(), h) * wd[te]
        XJ = np.c_[har_x(np.log(c)), one(np.log1p(j)), one(np.minimum(zs, 0)), one(np.maximum(zs, 0))]
        for k, X in {"对数 HAR": XL, "对数 HAR + 跳跃 + 涨跌": XJ}.items():
            if k in F:
                b = ols(X[tr], lrv[tr])
                F[k][te] = np.exp(X[te] @ b) * np.mean(np.exp(lrv[tr] - X[tr] @ b)) * wd[te]
        # 机器学习：同一批过去的信息，共 15 列；预测 ln RV，超参数在训练窗口最后 1/4 上挑
        X = np.c_[XL[:, 1:], XJ[:, 1:3], XJ[:, 4:], past_mean(zs, 7), *[np.r_[np.full(q, np.nan), lrv[:T + 1 - q]] for q in range(2, 8)]]
        X = (X - X[tr].mean(0)) / X[tr].std(0)
        cut = len(tr) * 3 // 4; a, v = tr[:cut], tr[cut:]
        gbm = lambda it: HistGradientBoostingRegressor(max_iter=it, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=20, random_state=0)
        for k, make, grid in [("岭回归", lambda g: Ridge(alpha=g), [1, 10, 100, 1000]), ("梯度提升树", gbm, [40, 80, 160])]:
            if k in F:
                err = [lrv[v] - make(g).fit(X[a], lrv[a]).predict(X[v]) for g in grid]
                i = int(np.argmin([np.mean(e ** 2) for e in err]))
                F[k][te] = np.exp(make(grid[i]).fit(X[tr], lrv[tr]).predict(X[te])) * np.mean(np.exp(err[i] - err[i].mean())) * wd[te]
        for k, x in {"EWMA（r²）": r2, "EWMA（RV）": rv}.items():
            if k in F:
                lam = min(np.arange(0.5, 0.99, 0.02), key=lambda l: np.mean(qlike(rv[tr], ew_next(x[:t0], l)[tr])))
                F[k][te] = ew_next(x, lam)[te] * wd[te]
        s, e_ = t0 - W, te[-1]                                # GARCH 类：在训练窗口里估计，再接着往后滤波
        for k, gj in [("GARCH", False), ("GJR", True)]:
            if k in F:
                th, _ = fit_garch(r1[s:t0], gj)
                F[k][te] = garch_filter(th, r2[s:e_], (r1[s:e_] < 0) * 1.0, r2[s:t0].mean())[te - s - 1] * wd[te]
        if "EGARCH" in F:
            q, _ = fit_egarch(r1[s:t0])
            F["EGARCH"][te] = np.exp(egarch_filter(q, r1[s:e_].tolist(), r2[s:t0].mean()))[te - s - 1] * wd[te]
        for k, x in {"近 30 天平均 RV": rv}.items():
            if k in F:
                F[k][te] = past_mean(x, 30)[te] * wd[te]
    return F


names = ["EWMA（r²）", "GARCH", "GJR", "EGARCH", "HAR（只用 r²）", "近 30 天平均 RV", "EWMA（RV）", "HAR", "HARQ", "HAR-CJ", "对数 HAR", "对数 HAR + 跳跃 + 涨跌", "岭回归", "梯度提升树"]
F = roll(r5, names)
F["最优预测"] = D["opt"]
ev = np.arange(W, T)
r2p = R ** 2 + 1e-6

print("\n[9] 哪种损失会排错名次：同一批预测，三种「答案」（第 1001–4000 天）")
cand = {"最优预测": F["最优预测"], "HAR": F["HAR"], "GARCH": F["GARCH"], "最优 × 0.6": 0.6 * F["最优预测"]}
LS = {"MSE": lambda P, h: (P - h) ** 2, "QLIKE": qlike, "MAE": lambda P, h: np.abs(P - h)}
for ln, lf in LS.items():
    for pn, P in [("真实方差 V", V), ("5 分钟 RV", RV), ("r²", r2p)]:
        s = {k: np.mean(lf(P[ev], h[ev])) for k, h in cand.items()}
        order = sorted(s, key=s.get)
        print(f"    {ln:<5} 答案用 {pn:<8}：" + "，".join(f"{k} {s[k]:.3f}" for k in cand) + f"   第一名：{order[0]}")

# ---------------------------------------------------------------
print("\n[10] Mincer–Zarnowitz 回归：答案 = a + b × 预测")
mzc = {"最优预测": F["最优预测"], "HAR": F["HAR"], "GARCH": F["GARCH"], "昨天的 RV": np.r_[np.nan, RVa[:-1]] * wd, "最优 × 0.6": 0.6 * F["最优预测"]}


def mz_joint(P, h, L=8):
    """a = 0 且 b = 1 的联合检验：Newey–West 协方差的 Wald 统计量，返回 p 值。"""
    X = np.c_[np.ones(len(h)), h]; b = ols(X, P); g = X * (P - X @ b)[:, None]
    S = g.T @ g + sum((1 - l / (L + 1)) * (g[l:].T @ g[:-l] + g[:-l].T @ g[l:]) for l in range(1, L + 1))
    A = np.linalg.inv(X.T @ X); d = b - [0, 1]
    return stats.chi2.sf(d @ np.linalg.solve(A @ S @ A, d), 2)


for k, h in mzc.items():
    out = []
    for P in (V, RV, r2p):
        (a, b), R2 = ols(np.c_[np.ones(len(ev)), h[ev]], P[ev]), np.corrcoef(P[ev], h[ev])[0, 1] ** 2
        out.append(f"a {a:+.2f} b {b:.2f} R² {R2:.3f}")
    print(f"    {k:<7} V：{out[0]}  |  RV：{out[1]}  |  r²：{out[2]}  |  联合检验 p（RV）{mz_joint(RV[ev], h[ev]):.3f}")

# ---------------------------------------------------------------
print("\n[11] 滚动样本外比较：窗口 1000 天，每 200 天重估，样本外 3000 天")
print("    方法                       QLIKE(V)  QLIKE(RV)  QLIKE(r²)   MSE(V)   MSE(RV)   DM（对 HAR，QLIKE，RV）")
for k in ["最优预测"] + names:
    h = F[k][ev]
    q = qlike(RV[ev], h)
    s = "" if k == "HAR" else f"{dm(q - qlike(RV[ev], F['HAR'][ev])):+.2f}"
    print(f"    {k:<14}" + "\t" + f"{np.mean(qlike(V[ev], h)):.4f}    {q.mean():.4f}     {np.mean(qlike(r2p[ev], h)):.4f}    {np.mean((V[ev] - h) ** 2):6.2f}   {np.mean((RV[ev] - h) ** 2):6.2f}    {s}")
print("    换 6 条新路径（每条 3000 天，样本外 2000 天），QLIKE（对真实方差）：")
few = ["HAR", "对数 HAR", "对数 HAR + 跳跃 + 涨跌", "岭回归", "梯度提升树"]
tab, keep = [], []
for s in range(6):
    Dk = simulate(3000, np.random.default_rng(100 + s)); Fk = roll(Dk["r"], few); q = np.arange(W, 3000)
    keep.append((Dk["V"][q], Fk["HAR"][q], Fk["对数 HAR + 跳跃 + 涨跌"][q]))
    tab.append([np.mean(qlike(Dk["V"][q], Fk[k][q])) for k in few])
tab = np.array(tab)
for i, k in enumerate(few):
    print(f"      {k:<14}\t平均 {tab[:, i].mean():.4f}   各条路径 {tab[:, i]}")
print(f"      梯度提升树胜过对数 HAR 的路径：{np.sum(tab[:, 4] < tab[:, 1])} / 6；胜过岭回归的：{np.sum(tab[:, 4] < tab[:, 3])} / 6")

print("    再换一种市场：昨天的涨跌怎样影响今天，取决于当时波动率高还是低（3 条路径的平均 QLIKE）")
tab2 = []
for s in range(3):
    Dk = simulate(3000, np.random.default_rng(700 + s), inter=0.6); Fk = roll(Dk["r"], few); q = np.arange(W, 3000)
    tab2.append([np.mean(qlike(Dk["V"][q], Fk[k][q])) for k in few])
print("      " + "，".join(f"{k} {v:.4f}" for k, v in zip(few, np.mean(tab2, 0))) + f"；梯度提升树胜过岭回归 {np.sum(np.array(tab2)[:, 4] < np.array(tab2)[:, 3])} / 3")

# ---------------------------------------------------------------
print("\n[12] 隐含方差作预测：目标是未来 30 天的平均方差")
H12 = 30


def implied_experiment(D, rng, sd):
    """隐含方差 = 知道全部状态的条件期望 × 溢价；溢价平均 1.2 倍，它的对数是标准差 sd、半衰期约 23 天的 AR(1)。"""
    R, RV, _, _ = daily_measures(D["r"]); T = len(RV)
    E = np.r_[np.nan, (expected_path(D["X"][:-1], D["z"][:-1], range(1, H12 + 1)) + LAM * SJ ** 2).mean(1)]   # 第 t 行只用到第 t−1 天
    u = lfilter([1], [1, -0.97], rng.standard_normal(T) * sd * math.sqrt(1 - 0.97 ** 2))
    iv = E * np.exp(math.log(1.2) - sd ** 2 / 2 + u + 0.03 * rng.standard_normal(T))
    y, yv = future_mean(RV, H12), future_mean(D["V"], H12)
    X = har_x(np.log(RV / np.resize(week_factor(RV[:W]), T)))[:T]
    P = {k: np.full(T, np.nan) for k in ["隐含，直接用", "隐含 ÷ 平均溢价", "对数 HAR", "对数 HAR + 隐含"]}
    for t0 in range(1300, T - H12 + 1, 100):
        q, a = np.arange(t0, min(t0 + 100, T - H12 + 1)), np.arange(max(31, t0 - 1000), t0 - H12 + 1)      # 目标在 t0 之前走完的才能用
        P["隐含，直接用"][q], P["隐含 ÷ 平均溢价"][q] = iv[q], iv[q] * y[a].mean() / iv[a].mean()
        for k, Z in [("对数 HAR", X), ("对数 HAR + 隐含", np.c_[X, np.log(iv)])]:
            b = ols(Z[a], np.log(y[a]))
            P[k][q] = np.exp(Z[q] @ b) * np.mean(np.exp(np.log(y[a]) - Z[a] @ b))
    return P, iv, y, yv, X, np.arange(1300, T - H12 + 1)


P12, IV2, y, yv, XH, q = implied_experiment(D, np.random.default_rng(120), 0.2)
print(f"    主路径，溢价的波动 0.2：平均隐含方差 {IV2[q].mean():.2f}，平均真实方差 {yv[q].mean():.2f}；折成年化波动率 {math.sqrt(365 * IV2[q].mean()):.1f}% 对 {math.sqrt(365 * yv[q].mean()):.1f}%")
b = ols(np.c_[np.ones(len(q)), IV2[q]], y[q])
print(f"    Mincer–Zarnowitz（答案用 RV，只作描述）：a = {b[0]:+.2f}，b = {b[1]:.2f}，R² = {np.corrcoef(IV2[q], y[q])[0, 1] ** 2:.3f}；对数 HAR 的 R² = {np.corrcoef(P12['对数 HAR'][q], y[q])[0, 1] ** 2:.3f}")
b = ols(np.c_[XH[q], np.log(IV2[q])], np.log(y[q]))
print(f"    放在一起的对数回归：日 {b[1]:.3f}  周 {b[2]:.3f}  月 {b[3]:.3f}  隐含 {b[4]:.3f}")
print("    8 条新路径的平均 QLIKE（对真实方差；每条 3000 天，样本外约 1700 天）：")
print("      溢价的波动      " + "    ".join(P12))
sims = [simulate(3000, np.random.default_rng(300 + s)) for s in range(8)]
for sd in [0.05, 0.2, 0.3]:
    t_ = []
    for s, Dk in enumerate(sims):
        Pk, _, _, yk, _, qk = implied_experiment(Dk, np.random.default_rng(400 + s), sd)
        t_.append([np.mean(qlike(yk[qk], h[qk])) for h in Pk.values()])
    print(f"      {sd:.2f}            " + "         ".join(f"{v:.4f}" for v in np.mean(t_, 0)))

# ---------------------------------------------------------------
print("\n[13] 预测 → VaR 与目标波动率仓位")


def kupiec(I, p):
    n, x = len(I), I.sum(); ph = x / n
    return stats.chi2.sf(-2 * ((n - x) * math.log((1 - p) / (1 - ph)) + x * math.log(p / ph)), 1)


print("    99% VaR = 过去 1000 天标准化收益的 1% 分位数 × 今天的预测波动率；样本外 2000 天")
q = np.arange(W + 1000, T)
print("    动荡期 = 最优预测最高的 20% 天。按事前就知道的预测分组；按事后的真实方差分组，会把碰巧大亏的日子都分进动荡期")
print("    方法             突破率   Kupiec p   动荡期突破率   平静期突破率   平均 pinball")
hot = D["opt"][q] > np.quantile(D["opt"][q], 0.8)
use = {"固定波动率": np.full(T, np.mean(R[:W] ** 2)), "GARCH": F["GARCH"], "HAR": F["HAR"], "对数 HAR + 跳跃 + 涨跌": F["对数 HAR + 跳跃 + 涨跌"], "最优预测": F["最优预测"]}
for k, h in use.items():
    z = R / np.sqrt(h)
    qz = np.array([np.quantile(z[t - 1000:t], 0.01) for t in q])
    var = qz * np.sqrt(h[q]); I = (R[q] < var).astype(float)
    pin = np.mean((R[q] - var) * (0.01 - I))
    print(f"    {k:<12}\t{I.mean():.4f}   {kupiec(I, 0.01):.3f}      {I[hot].mean():.4f}         {I[~hot].mean():.4f}         {pin:.4f}")
print("    目标波动率：仓位 = 目标 ÷ 预测波动率。夏普恒定时，满 Kelly 的年化对数增长 = SR²·E[√(V/h) − V/(2h)]")
print("    （SR = 1，单位：百分点/年；「少赚」都是和完美预测、零成本相比；成本按每换手 1 倍本金 5 bp）")
print("    方法                      QLIKE(V)  少赚    近似 100·QLIKE/4   年换手   扣成本后少赚   加 15% 缓冲带：年换手   扣成本后少赚")


def follow(target, band):
    """只有目标仓位离现有仓位超过 band（比例）时才调整。"""
    out, cur = [], target[0]
    for x in target:
        if abs(x / cur - 1) > band:
            cur = x
        out.append(cur)
    return np.array(out)


def economics(v, h, bands=(0.0, 0.15)):
    """每个缓冲带：（不计成本时每年少赚几个百分点，年换手）。预测原样使用，不用事后的数据校准。"""
    ideal, res = 100 / np.sqrt(365 * h), []                   # 满 Kelly：目标年化波动率 = SR = 100%
    for band in bands:
        pos = follow(ideal, band)
        s_ = pos * np.sqrt(365 * v) / 100                     # 组合当天的年化波动率，完美预测时恒为 1
        res += [100 * (0.5 - np.mean(s_ - s_ ** 2 / 2)), np.mean(np.abs(np.diff(pos))) * 365]
    return res


for k in ["EWMA（r²）", "GARCH", "EWMA（RV）", "HAR", "对数 HAR", "对数 HAR + 跳跃 + 涨跌", "岭回归", "最优预测"]:
    h = F[k][ev]; res = economics(V[ev], h)
    ql_ = np.mean(qlike(V[ev], h))
    print(f"    {k:<12}\t{ql_:.4f}   {res[0]:.2f}       {25 * ql_:.2f}            {res[1]:5.0f}      {res[0] + res[1] * 0.05:.2f}             {res[3]:5.0f}              {res[2] + res[3] * 0.05:.2f}")


def break_even(v, h1, h2):
    """成本到多少个基点时，更准的 h2 和 h1 打平（不加缓冲带）。"""
    a, b = economics(v, h1), economics(v, h2)
    return 100 * (a[0] - b[0]) / (b[1] - a[1]), a[1], b[1]


h1, h2 = F["HAR"][ev], F["对数 HAR + 跳跃 + 涨跌"][ev]
print(f"    HAR 与「对数 HAR + 跳跃 + 涨跌」的打平成本：主路径 {break_even(V[ev], h1, h2)[0]:.1f} 个基点；[11] 的 6 条新路径 " + "、".join(f"{break_even(*x)[0]:.1f}" for x in keep))
wt = np.resize(wk7, T)[ev]
be0 = break_even(V[ev] / wt, h1 / wt, h2 / wt)
print(f"    同一条路径去掉周末：年换手 {be0[1]:.0f} 对 {be0[2]:.0f}，打平成本 {be0[0]:.1f} 个基点")
h = F["HAR"][ev]; u = V[ev] / h
print("    只下一半仓位，损失会减半吗？和同样仓位比例的完美预测相比：")
for bias in [1.0, 0.8]:                                       # 预测平均不偏时正好减半；预测偏低两成就不是
    loss = [100 * (np.mean(f * (1 - np.sqrt(u / u.mean() / bias)) + f * f * (u / u.mean() / bias - 1) / 2)) for f in (1.0, 0.5)]
    print(f"      HAR，平均的 V/h 调成 {1 / bias:.2f}：满仓位少赚 {loss[0]:.2f}，半仓位少赚 {loss[1]:.2f}")
