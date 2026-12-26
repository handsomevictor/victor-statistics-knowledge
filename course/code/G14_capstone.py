"""G14 综合案例：一个加密策略从数据到上线。

一个连贯的模拟数据集贯穿全部步骤：6 个币 × 5 家交易所、720 天的小时快照（含坏点、陈旧报价、缺失、
体制切换），前 480 天为研究期，后 240 天为「上线」期（第 500 天资金费率整体上移，第 570 天起全部信号失效）。
工作流：数据清洗与参考价格 → 特征筛选 → 模型与时序交叉验证 → 预测评估 → 回测与过拟合检验 →
仓位与风险预算 → 上线后的漂移与绩效监控 → 把常见错误叠加起来。

随机数：本脚本逐位移植了页面 common.js 的 SC.rng（mulberry32 + 极坐标法正态），
同一个种子在页面与 Python 中生成完全相同的数据集（种子 1 是正文引用的那一份）。
只用 numpy / scipy / scikit-learn。参数量级：BTC 类年化波动 40–120%（体制而定），
跨交易所报价离散度几个 bp，单边交易成本 2–5 bp。
"""
import warnings
import numpy as np
from scipy import signal, stats
from math import comb

np.set_printoptions(precision=4, suppress=True)
warnings.simplefilter('ignore', RuntimeWarning)


# ======================= 随机数：SC.rng 的精确移植 =======================
def _imul(a, b):
    return (a.astype(np.uint64) * b.astype(np.uint64) & 0xffffffff).astype(np.uint32)


def uniforms(seed, n, start=0):
    """SC.rng(seed).random() 的第 start+1…start+n 个输出。mulberry32 的状态只是一个计数器，可以向量化。"""
    a0 = np.uint64((int(seed) & 0xffffffff) or 1)
    k = np.arange(start + 1, start + n + 1, dtype=np.uint64)
    a = ((a0 + k * np.uint64(0x6d2b79f5)) & np.uint64(0xffffffff)).astype(np.uint32)
    t = _imul(a ^ (a >> np.uint32(15)), np.uint32(1) | a)
    t = ((t.astype(np.uint64) + _imul(t ^ (t >> np.uint32(7)), np.uint32(61) | t).astype(np.uint64))
         & 0xffffffff).astype(np.uint32) ^ t
    return (t ^ (t >> np.uint32(14))).astype(np.float64) / 4294967296.0


def normals(seed, n):
    """SC.rng(seed).normal() 连续调用 n 次（极坐标法：接受的一对 (u,v) 依次给出 u·m、v·m）"""
    out, start, m = [], 0, int(n / 2 / 0.78) + 64
    got = 0
    while got < n:
        u = uniforms(seed, 2 * m, start); start += 2 * m
        uu, vv = 2 * u[0::2] - 1, 2 * u[1::2] - 1
        s = uu * uu + vv * vv; ok = (s < 1) & (s != 0)
        uu, vv, s = uu[ok], vv[ok], s[ok]
        mm = np.sqrt((-2 * np.log(s)) / s)
        pr = np.empty(2 * uu.size); pr[0::2] = uu * mm; pr[1::2] = vv * mm
        out.append(pr); got += pr.size
    return np.concatenate(out)[:n]


def sd(S, j):
    return (S * 1000 + j) & 0xffffffff


# ======================= 数据集：常数 =======================
K, E, D, HPD = 6, 5, 720, 24                 # 币、交易所、天数、每天小时数
T = D * HPD; T1 = T + 1
DR = 480; TR = DR * HPD                       # 研究期 480 天
T_SHIFT, T_DEATH = 500 * HPD, 570 * HPD       # 资金费率上移、信号失效
P0 = np.array([30000, 2000, 150, 25, 2.5, 0.4])
BETA = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
SIGE = np.array([0.0025, 0.0035, 0.0045, 0.0055, 0.0065, 0.0075])   # 特质波动（每小时）
REG = [(0, 1), (120, 2), (170, 0), (330, 1), (420, 0), (480, 1)]    # (起始日, 体制)：0 平静 1 正常 2 压力
SM = np.array([0.0040, 0.0060, 0.0120]); GI = np.array([0.8, 1.0, 1.6])
PARS = dict(a1=0.025, a4=0.02, a2=0.065, gam=0.5, shift=0.6, death=1.0)
RHO_F, RHO_FI, RHO_FL = 0.998, 0.995, 0.95
NRHO = [0.0, 0.5, 0.9, 0.97, 0.99, 0.995, 0.999]
EXW = np.array([0.34, 0.26, 0.18, 0.13, 0.09]); PREM = np.array([0, 0, 0, 0, 0.0010]); QSD = 0.0003
P_BAD, P_MISS, P_STALE = 0.0015, 0.004, 0.003
CT = np.sqrt((1 - 0.02 * 9) / 0.98)           # 尾部混合：2% 概率 ×3，其余 ×CT，方差为 1
LAM, LAML = 0.5 ** (1 / 24), 0.5 ** (1 / 168)
NNOISE = 22; P = 8 + NNOISE
FN = ['OFI', 'FLOW', 'FUND', 'FEXT', 'REV1', 'MOM24', 'MOM168', 'RVOL'] + [f'N{j + 1:02d}' for j in range(NNOISE)]
T0, BLK = 168, 30
COST = 0.0003


def ar1(z, rho):
    if rho == 0:
        return z.copy()
    x = np.empty_like(z); x[..., 0] = z[..., 0]
    y, _ = signal.lfilter([np.sqrt(1 - rho * rho)], [1, -rho], z[..., 1:], axis=-1, zi=rho * z[..., 0:1])
    x[..., 1:] = y
    return x


def regime_hours():
    reg = np.zeros(T1, dtype=int); day = np.minimum(np.arange(T1) // HPD, D - 1)
    for s, r in REG:
        reg[day >= s] = r
    return reg


def gen_world(S, pars=PARS):
    n1 = normals(sd(S, 1), (2 + 5 * K) * T1); o = [0]
    def take(n):
        v = n1[o[0]:o[0] + n]; o[0] += n; return v
    zm = take(T1); ze = take(K * T1).reshape(K, T1); ofi = take(K * T1).reshape(K, T1)
    xi = take(K * T1).reshape(K, T1); zF = take(T1); zf = take(K * T1).reshape(K, T1); zfl = take(K * T1).reshape(K, T1)
    u1 = uniforms(sd(S, 2), (1 + K) * T1)
    w = dict(S=S, reg=regime_hours(), zm=zm, ze=ze, ofi=ofi, xi=xi, um=u1[:T1], ue=u1[T1:].reshape(K, T1),
             fund0=0.6 * ar1(zF, RHO_F)[None, :] + 0.8 * ar1(zf, RHO_FI), flow=ar1(zfl, RHO_FL))
    returns(w, pars); quotes(w)
    return w


def returns(w, pars):
    reg = w['reg']; sm = SM[reg]; g = GI[reg]
    fund = w['fund0'] + pars['shift'] * (np.arange(T1) >= T_SHIFT)[None, :]
    fext = np.sign(fund) * np.maximum(np.abs(fund) - 1, 0)
    tm = np.where(w['um'] < 0.02, 3.0, CT); te = np.where(w['ue'] < 0.02, 3.0, CT)
    sig = np.sqrt(BETA[:, None] ** 2 * sm[None, :] ** 2 + SIGE[:, None] ** 2 * g[None, :] ** 2)
    m = sm * tm * w['zm']
    v = 1 + 0.5 * np.maximum(np.abs(fund[:, :-1]) - 1, 0)
    e = SIGE[:, None] * g[None, 1:] * (pars['gam'] * w['ofi'][:, 1:]
                                       + np.sqrt(1 - pars['gam'] ** 2) * te[:, 1:] * v * w['ze'][:, 1:])
    keep = np.where(np.arange(1, T1) > T_DEATH, 1 - pars['death'], 1.0)     # 第 570 天起所有信号失效
    mu = keep * sig[:, 1:] * (pars['a1'] * w['ofi'][:, :-1] + pars['a4'] * w['flow'][:, :-1] - pars['a2'] * fext[:, :-1])
    r = np.zeros((K, T1)); r[:, 1:] = mu + BETA[:, None] * m[None, 1:] + e
    w.update(fund=fund, fext=fext, sig=sig, r=r, X=np.log(P0)[:, None] + np.cumsum(r, axis=1))


def quotes(w):
    S = w['S']
    z = normals(sd(S, 3), E * K * T1).reshape(E, K, T1)
    u = uniforms(sd(S, 4), 4 * E * K * T1).reshape(4, E, K, T1)
    q = w['X'][None] + PREM[:, None, None] + QSD * z
    bad = u[0] < P_BAD; bad[..., 0] = False
    sgn = np.where(u[1] < 0.5, 1.0, -1.0); size = 0.02 + 0.12 * np.where(u[1] < 0.5, u[1], u[1] - 0.5)
    q = q + np.where(bad, sgn * size, 0.0)
    stale = np.zeros_like(bad); st = u[3] < P_STALE; st[..., 0] = False
    for e_ in range(E):
        for i in range(K):
            until = -1
            for t in np.nonzero(st[e_, i])[0]:
                if t <= until:
                    continue
                end = min(t + 2 + int(10 * u[3, e_, i, t] / P_STALE) - 1, T)
                q[e_, i, t:end + 1] = q[e_, i, t - 1]; stale[e_, i, t:end + 1] = True; until = end
    miss = u[2] < P_MISS; miss[..., 0] = False
    q[miss] = np.nan
    w.update(q=q, bad=bad & ~stale & ~miss, stale=stale, miss=miss)


def locf(y):
    y = y.copy()
    for t in range(1, y.shape[-1]):
        m = np.isnan(y[..., t]); y[..., t][m] = y[..., t - 1][m]
    return y


def robust_ref(q, prev):
    """一个快照的清洗：去陈旧 → 稳健 z（E09 3.2 节的方法；本章取 s_min=5 bp、k=5，E09 流水线用 3 bp）→ 加权（下）中位数。q、prev: (E, ...)"""
    avail = ~np.isnan(q); stl = avail & (q == prev)
    cand = avail & ~stl
    cand = np.where((cand.sum(0) < 3)[None], avail, cand)
    qc = np.where(cand, q, np.nan)
    med = np.nanmedian(qc, axis=0)
    x = 1e4 * (qc - med[None]); mx = np.nanmedian(x, axis=0)
    s = np.maximum(1.4826 * np.nanmedian(np.abs(x - mx[None]), axis=0), 5.0)
    z = (x - mx[None]) / s[None]
    keep = cand & (np.abs(np.nan_to_num(z, nan=1e9)) <= 5)
    qk = np.where(keep, q, np.inf); order = np.argsort(qk, axis=0, kind='stable')
    qs = np.take_along_axis(qk, order, 0)
    cw = np.cumsum(np.take_along_axis(np.where(keep, EXW.reshape((E,) + (1,) * (q.ndim - 1)), 0.0), order, 0), axis=0)
    idx = np.argmax(cw >= cw[-1][None] / 2 - 1e-12, axis=0)
    y = np.take_along_axis(qs, idx[None], 0)[0]; y[cw[-1] == 0] = np.nan
    return y, z, keep, stl


def ref_price(w, method):
    q = w['q']
    if method == 'single':
        return locf(q[0])
    if method == 'mean':
        return locf(np.nanmean(q, axis=0))
    prev = np.concatenate([np.full((E, K, 1), np.nan), q[:, :, :-1]], axis=2)
    return locf(robust_ref(q, prev)[0])


def ewma_var(r, lam, init=1e-4):
    y, _ = signal.lfilter([1.0], [1, -lam], (1 - lam) * r[:, 1:] ** 2, axis=-1, zi=lam * init * np.ones((r.shape[0], 1)))
    v = np.empty_like(r); v[:, 0] = init; v[:, 1:] = y
    return v


NOISE_CACHE = {}


def noise_feat(S, j):
    if (S, j) not in NOISE_CACHE:
        NOISE_CACHE[(S, j)] = ar1(normals(sd(S, 100 + j), K * T1).reshape(K, T1), NRHO[j % len(NRHO)])
    return NOISE_CACHE[(S, j)]


def features(w, Y, tau=0.0):
    r = np.zeros_like(Y); r[:, 1:] = np.diff(Y, axis=1)
    v = ewma_var(r, LAM); vl = ewma_var(r, LAML); sg = np.sqrt(v)
    Fm = np.zeros((P, K, T1)); ofi = w['ofi']
    if tau > 0:   # 时间戳错位：特征窗口伸进下一小时 tau（小时）——布朗桥分解小时内的订单流
        Wt = tau * ofi + np.sqrt(tau * (1 - tau)) * w['xi']
        ofi = ofi.copy(); ofi[:, :-1] = w['ofi'][:, :-1] - Wt[:, :-1] + Wt[:, 1:]
    Fm[0], Fm[1], Fm[2], Fm[3] = ofi, w['flow'], w['fund'], w['fext']
    Fm[4] = -r / sg
    for lag, k in ((24, 5), (168, 6)):
        mo = np.zeros_like(Y); mo[:, lag:] = Y[:, lag:] - Y[:, :-lag]; Fm[k] = mo / (sg * np.sqrt(lag))
    Fm[7] = 0.5 * np.log(v / vl)
    for j in range(NNOISE):
        Fm[8 + j] = noise_feat(w['S'], j)
    return Fm, r, sg


def target(Y, sg, h):
    y = np.full_like(Y, np.nan); y[:, :-h] = (Y[:, h:] - Y[:, :-h]) / (sg[:, :-h] * np.sqrt(h))
    return y


def rows_mask(t0, t1, h):
    m = np.zeros(T1, bool); m[max(t0, T0):min(t1, T - h + 1)] = True
    return m


# ---------------- 单变量统计：每小时的充分统计量 → IC、朴素 t、HAC t ----------------
def hour_sums(Fm, y, h, feats=None):
    feats = range(P) if feats is None else feats
    m = rows_mask(0, T1, h)
    X = np.stack([Fm[k] for k in feats]); yy = np.where(m, np.nan_to_num(y), 0.0); Xm = np.where(m, X, 0.0)
    return dict(Sx=Xm.sum(1), Sxx=(Xm * Xm).sum(1), Sxy=(Xm * yy).sum(1), Sy=yy.sum(0), Syy=(yy * yy).sum(0), n=m * K)


def hac_stats(s, t0, t1, L=12):
    """窗口 [t0,t1) 内的单变量回归 y ~ x：IC、朴素 OLS t、HAC t（每小时跨币求和 = 按小时聚类；Bartlett 权重 NW 滞后 L）"""
    sl = slice(t0, t1)
    n = s['n'][sl]; N = n.sum(); Sx, Sxx, Sxy = s['Sx'][:, sl], s['Sxx'][:, sl], s['Sxy'][:, sl]
    Sy, Syy = s['Sy'][sl], s['Syy'][sl]
    xb = Sx.sum(1) / N; yb = Sy.sum() / N
    sxx = Sxx.sum(1) - N * xb ** 2; sxy = Sxy.sum(1) - N * xb * yb; syy = Syy.sum() - N * yb ** 2
    b = sxy / sxx
    g = Sxy - xb[:, None] * Sy[None] - yb * Sx + n[None] * xb[:, None] * yb - b[:, None] * (Sxx - 2 * xb[:, None] * Sx + n[None] * xb[:, None] ** 2)
    lrv = (g * g).sum(1)
    for l in range(1, L + 1):
        lrv += 2 * (1 - l / (L + 1)) * (g[:, l:] * g[:, :-l]).sum(1)
    t_naive = b / np.sqrt((syy - b * sxy) / (N - 2) / sxx)
    return sxy / np.sqrt(sxx * syy), t_naive, b * sxx / np.sqrt(lrv)


def pvals(t):
    return 2 * stats.norm.sf(np.abs(t))


def mi_binned(x, y, kb=8):
    """等频分箱的插值互信息（奈特）与 G 检验 p 值：独立时 2n·Î ≈ χ²_{(kb-1)^2}，偏差约 (kb-1)^2/(2n)"""
    n = x.size
    bx = (np.argsort(np.argsort(x, kind='stable'), kind='stable') * kb) // n
    by = (np.argsort(np.argsort(y, kind='stable'), kind='stable') * kb) // n
    c = np.zeros((kb, kb)); np.add.at(c, (bx, by), 1)
    pxy = c / n; px = pxy.sum(1, keepdims=True); py = pxy.sum(0, keepdims=True); nz = pxy > 0
    I = (pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum()
    return I, stats.chi2.sf(2 * n * I, (kb - 1) ** 2)


def bh(p, q):
    m = len(p); o = np.argsort(p, kind='stable'); ok = np.nonzero(p[o] <= q * np.arange(1, m + 1) / m)[0]
    return np.sort(o[:ok[-1] + 1]) if ok.size else np.array([], int)


# ---------------- 岭回归、（嵌套选择的）前推验证、策略 ----------------
def day_xprod(Fm, y, h, feats=None):
    feats = list(range(P)) if feats is None else list(feats)
    p = len(feats) + 1
    X = np.concatenate([Fm[feats], np.ones((1, K, T1))], axis=0)
    valid = rows_mask(0, T1, h)
    Xv = np.where(valid, X, 0.0); yv = np.where(valid, np.nan_to_num(y), 0.0)
    Xd = Xv[:, :, 1:].reshape(p, K, D, HPD).transpose(2, 1, 3, 0).reshape(D, K * HPD, p)
    yd = yv[:, 1:].reshape(K, D, HPD).transpose(1, 0, 2).reshape(D, K * HPD)
    return np.cumsum(np.einsum('dnp,dnq->dpq', Xd, Xd), 0), np.cumsum(np.einsum('dnp,dn->dp', Xd, yd), 0)


def ridge(cX, cy, d, cols, lam=5000.0):
    """用第 0…d 天的累计 X'X、X'y 拟合（cols 为特征下标，截距在最后一列，不惩罚）"""
    idx = list(cols) + [cX.shape[1] - 1]
    A = cX[d][np.ix_(idx, idx)].copy(); A[np.arange(len(cols)), np.arange(len(cols))] += lam
    return np.linalg.solve(A, cy[d][idx])


def predict(Fm, cols, beta, t0, t1):
    """预测只用斜率：截距（训练期的平均漂移）不进入仓位，否则所有模型都押同一个方向的大盘"""
    out = np.zeros((K, t1 - t0))
    for i, c in enumerate(cols):
        out += beta[i] * Fm[c][:, t0:t1]
    return out


def dcut_of(b):
    return (DR if b * BLK >= DR else b * BLK) - 2


TSEL = 24 * (DR - 2) + 1   # 上线模型的特征选择窗口：与前推最后一次重估相同（止于第 478 天）


def walk_forward(Fm, xp, cols=None, sums=None, q=0.10, insample=False):
    """每 30 天重估一次，训练数据止于块起点前 2 天（清洗 + 禁区）；上线期（第 480 天起）冻结研究期末的模型。
    cols=None 时在每次重估的训练窗口内用 BH（HAC p 值）重新选特征（嵌套选择）。"""
    cX, cy = xp
    pred = np.full((K, T1), np.nan); chosen = []
    for b in range(2, D // BLK):
        d = dcut_of(b); t0, t1 = b * BLK * HPD, (b + 1) * BLK * HPD
        d_fit = DR - 2 if insample else d   # 样本内拟合：系数用全部研究数据；特征选择仍是嵌套的
        cb = cols if cols is not None else list(bh(pvals(hac_stats(sums, T0, 24 * d + 1)[2]), q))
        chosen.append(cb)
        pred[:, t0:t1] = predict(Fm, cb, ridge(cX, cy, d_fit - 1, cb), t0, t1) if len(cb) else 0.0
    return pred, chosen


def strategy(pred, sg, Ypnl, hl, cost, t_start=2 * BLK * HPD):
    a = 0.5 ** (1 / hl)
    s = np.zeros_like(pred); x = pred[:, t_start:T]
    y, _ = signal.lfilter([1 - a], [1, -a], x[:, 1:], axis=-1, zi=a * x[:, 0:1])
    s[:, t_start] = x[:, 0]; s[:, t_start + 1:T] = y
    wp = np.zeros_like(pred); wp[:, t_start:T] = s[:, t_start:T] / sg[:, t_start:T]
    rr = np.zeros_like(Ypnl); rr[:, 1:] = np.diff(Ypnl, axis=1)
    gross = np.zeros(T1); gross[1:] = (wp[:, :-1] * rr[:, 1:]).sum(0)
    turn = np.zeros(T1); turn[1:] = np.abs(np.diff(wp, axis=1)).sum(0)
    return gross - cost * turn, gross, turn


def daily(x):
    return x[1:].reshape(D, HPD).sum(1)


def sr(dl, d0, d1):
    v = dl[d0:d1]
    return v.mean() / v.std(ddof=1) * np.sqrt(365)


def ff(cols):
    return '{' + ', '.join(FN[c] for c in cols) + '}'


def ic_of(pr, y, t0, t1):
    a, b = pr[:, t0:t1].ravel(), y[:, t0:t1].ravel(); ok = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


HL = 8
OOS0, OOS1 = 2 * BLK * HPD, TR - 1        # 研究期的前推样本外：第 60–480 天


# ======================= 主流程 =======================
S0 = 1
w = gen_world(S0)
Yc, Ys, Ym = ref_price(w, 'clean'), ref_price(w, 'single'), ref_price(w, 'mean')
Fc, rc, sgc = features(w, Yc); yc = target(Yc, sgc, 1)

print("[1] 数据集（种子 1）")
print(f"    {K} 币 × {E} 交易所 × {T} 小时；研究 {DR} 天，上线 {D - DR} 天")
print(f"    坏点 {w['bad'].sum()}，陈旧 {w['stale'].sum()}，缺失 {w['miss'].sum()}")
for nm, Y in (('单一交易所', Ys), ('五家均值', Ym), ('稳健加权中位数', Yc)):
    err = 1e4 * (Y - w['X'])
    print(f"    {nm}：RMSE {np.sqrt(np.mean(err ** 2)):.2f} bp，|误差|>50 bp {np.sum(np.abs(err) > 50)} 个")
AH = np.sqrt(24 * 365)
print("    币 A 年化波动：" + "，".join(f"{nm} {np.std(rc[0][1:][w['reg'][1:] == k]) * AH:.0%}" for k, nm in ((0, '平静'), (1, '正常'), (2, '压力'))))

# ---------------------------------------------------------------
print("\n[2] 坏点制造的反转 alpha：只按 REV1 交易（第 60–480 天，无成本）")


def rev1_test(Y):
    """REV1 在价格序列 Y 上的 IC、按 Y 自己结算的夏普、按真实价格（稳健参考价）结算的夏普"""
    F_, r_, sg_ = features(w, Y)
    ic = hac_stats(hour_sums(F_, target(Y, sg_, 1), 1, [4]), T0, TR)[0][0]
    own = sr(daily(strategy(F_[4].copy(), sg_, Y, 1e-9, 0.0)[0]), 60, DR)
    true_ = sr(daily(strategy(F_[4].copy(), sg_, Yc, 1e-9, 0.0)[0]), 60, DR)
    return ic, own, true_


for nm, Y in (('单一交易所', Ys), ('五家均值', Ym), ('稳健加权中位数', Yc)):
    ic, own, true_ = rev1_test(Y)
    print(f"    {nm}：IC {ic:+.4f}，回测夏普 {own:+.2f}，按真实价格 {true_:+.2f}")

# ---------------------------------------------------------------
print("\n[3] 算例 1：含坏点的快照（币 C）")
prev_all = np.concatenate([np.full((E, K, 1), np.nan), w['q'][:, :, :-1]], axis=2)
tex = [t for t in range(T0, TR) if w['bad'][:, 2, t].sum() == 1 and not np.isnan(w['q'][:, 2, t]).any()
       and not (w['q'][:, 2, t] == prev_all[:, 2, t]).any()][0]
qq = w['q'][:, 2, tex]; yy, zz, kk, _ = robust_ref(qq[:, None], prev_all[:, 2, tex][:, None])
med = np.median(qq); xe = 1e4 * (qq - med); mad = np.median(np.abs(xe - np.median(xe)))
print(f"    t = {tex}，真实价格 {np.exp(w['X'][2, tex]):.3f}")
for e_ in range(E):
    print(f"    交易所 {e_ + 1}：{np.exp(qq[e_]):.3f}，w {EXW[e_]:.2f}，x {xe[e_]:+.1f} bp，z {zz[e_, 0]:+.2f}，{'保留' if kk[e_, 0] else '剔除'}")
print(f"    中位数 {np.exp(med):.3f}，MAD {mad:.2f} bp，尺度 {max(1.4826 * mad, 5):.2f} bp")
print(f"    加权中位数 {np.exp(yy[0]):.3f}（{1e4 * (yy[0] - w['X'][2, tex]):+.1f} bp）；"
      f"均值 {np.exp(qq.mean()):.3f}（{1e4 * (qq.mean() - w['X'][2, tex]):+.1f} bp）")

# ---------------------------------------------------------------
print("\n[4] 特征筛选（研究期；互信息 kb = 8）")
sums = hour_sums(Fc, yc, 1)
icR, tnR, thR = hac_stats(sums, T0, TR)
pR = pvals(thR); pN = pvals(tnR)
mR = rows_mask(T0, TR, 1)
yraw = np.full_like(Yc, np.nan); yraw[:, :-1] = Yc[:, 1:] - Yc[:, :-1]
miz = np.array([mi_binned(Fc[k][:, mR].ravel(), yc[:, mR].ravel()) for k in range(P)])
mir = np.array([mi_binned(Fc[k][:, mR].ravel(), yraw[:, mR].ravel()) for k in range(P)])
n_mi = mR.sum() * K
print(f"    n = {n_mi}；MI 偏差 (kb-1)^2/(2n) = {49 / (2 * n_mi) * 1e4:.2f}e-4")
print("    特征     IC       朴素t   HAC t   p(HAC)   MI·标准化(e-4, p)   MI·原始(e-4, p)")
for k in range(P):
    if k < 8 or pR[k] < 0.05 or miz[k, 1] < 0.05:
        print(f"    {FN[k]:7s} {icR[k]:+.4f}  {tnR[k]:+6.2f}  {thR[k]:+6.2f}  {pR[k]:.4f}   {1e4 * miz[k, 0]:6.2f} ({miz[k, 1]:.3f})          {1e4 * mir[k, 0]:7.2f} ({mir[k, 1]:.3f})")
selF = bh(pR, 0.10); o = np.argsort(pR, kind='stable')
print("    算例 2：BH（q = 0.10，m = 30）")
for i in range(6):
    k = o[i]; print(f"      {i + 1}. {FN[k]:6s} |t| = {abs(thR[k]):.2f}  p = {pR[k]:.5f}  门槛 {0.10 * (i + 1) / P:.5f}  {'≤' if pR[k] <= 0.10 * (i + 1) / P else '>'}")
print(f"    BH 选中：{ff(selF)}")
print(f"    p < 0.05：朴素 {np.sum(pN < 0.05)}，HAC {np.sum(pR < 0.05)}；噪声中：朴素 {np.sum(pN[8:] < 0.05)}，HAC {np.sum(pR[8:] < 0.05)}")
top8 = list(np.sort(np.argsort(-np.abs(tnR), kind='stable')[:8]))
print(f"    全样本 |t| 前 8：{ff(top8)}")

# ---------------------------------------------------------------
print("\n[5] 岭回归 λ = 5000，30 天重估，禁区 2 天")
xpc = day_xprod(Fc, yc, 1)
pred, chosen = walk_forward(Fc, xpc, sums=sums)
print("    嵌套选择（研究期 14 次重估）：")
for b, cb in enumerate(chosen[:14]):
    if b % 2 == 0:
        print(f"      {(b + 2) * BLK}: {ff(cb)}" + (f"；{(b + 3) * BLK}: {ff(chosen[b + 1])}" if b + 1 < 14 else ''))
print(f"    前推 OOS IC {ic_of(pred, yc, OOS0, OOS1):.4f}")
bF = ridge(*xpc, DR - 3, list(selF))
print("    上线系数：" + "，".join(f"{FN[c]} {bF[i]:+.4f}" for i, c in enumerate(selF)) + f"，截距 {bF[-1]:+.5f}")


def grid_model(xa, xb, y, train, test, G):
    """高容量模型：两个持续性特征的 G×G 分箱均值（按 N(0,1) 分位数切箱，向 0 收缩 n/(n+20)）"""
    edges = stats.norm.ppf(np.arange(1, G) / G)
    cell = np.searchsorted(edges, xa) * G + np.searchsorted(edges, xb)
    s = np.bincount(cell[train], weights=y[train], minlength=G * G); n = np.bincount(cell[train], minlength=G * G)
    return (s / (n + 20.0))[cell[test]]


def cv_compare(Fm, Y, sg, h, G, cols, seed):
    y = target(Y, sg, h); m = rows_mask(T0, TR, h)
    tt = np.tile(np.arange(T1), (K, 1))[:, m].ravel()
    yv = y[:, m].ravel(); xa = Fm[2][:, m].ravel(); xb = Fm[1][:, m].ravel()
    XR = np.stack([Fm[c][:, m].ravel() for c in cols] + [np.ones(yv.size)], 1)
    fold_r = (uniforms(sd(seed, 7), yv.size) * 5).astype(int)
    bounds = np.linspace(T0, TR - h + 1, 6).astype(int)
    fold_b = np.searchsorted(bounds, tt, side='right') - 1
    out = {}
    for scheme in ('random', 'purged', 'walk'):
        pg, pr_, yy_ = [], [], []
        for f in range(5):
            if scheme == 'random':
                te = fold_r == f; tr = ~te
            elif scheme == 'purged':
                te = fold_b == f; tr = (tt < bounds[f] - h - 24) | (tt >= bounds[f + 1] + h + 24)
            else:
                if f == 0:
                    continue
                te = fold_b == f; tr = tt < bounds[f] - h - 24
            pg.append(grid_model(xa, xb, yv, tr, te, G))
            pen = np.full(XR.shape[1], 5000.0); pen[-1] = 0
            bb = np.linalg.solve(XR[tr].T @ XR[tr] + np.diag(pen), XR[tr].T @ yv[tr])
            pr_.append(XR[te] @ bb); yy_.append(yv[te])
        pg, pr_, yy_ = map(np.concatenate, (pg, pr_, yy_))
        out[scheme] = (np.corrcoef(pg, yy_)[0, 1], np.corrcoef(pr_, yy_)[0, 1])
    return out


print("    三种 CV 的 OOS IC（分箱 = FUND×FLOW 20×20 格；岭 = BH 特征）")
for h in (1, 8, 24):
    res = cv_compare(Fc, Yc, sgc, h, 20, list(selF), S0)
    print(f"    h = {h:2d}：分箱 随机 {res['random'][0]:+.4f} 清洗 {res['purged'][0]:+.4f} 前推 {res['walk'][0]:+.4f}"
          f" | 岭 {res['random'][1]:+.4f} {res['purged'][1]:+.4f} {res['walk'][1]:+.4f}")

# ---------------------------------------------------------------
print("\n[6] 时间戳错位 τ 分钟（研究用错位 OFI，上线用正确 OFI）")
for mins in (0, 5, 10, 30):
    Fl = features(w, Yc, tau=mins / 60)[0]
    sl_ = hour_sums(Fl, yc, 1); xpl = day_xprod(Fl, yc, 1)
    prl, chl = walk_forward(Fl, xpl, sums=sl_)
    cl = list(bh(pvals(hac_stats(sl_, T0, TSEL)[2]), 0.10)); bl = ridge(*xpl, DR - 3, cl)
    prl[:, TR:T] = predict(Fc, cl, bl, TR, T)
    res = []
    for c in (0.0, COST):
        dl = daily(strategy(prl, sgc, Yc, HL, c)[0]); res.append((sr(dl, 60, DR), sr(dl, DR, 570)))
    print(f"    τ = {mins:2d}：OFI t {hac_stats(sl_, T0, TR)[2][0]:+6.2f}，IC {ic_of(prl, yc, OOS0, OOS1):.4f}，"
          f"回测 毛 {res[0][0]:.2f} / 净 {res[1][0]:.2f}；上线 {res[1][1]:.2f}")

# ---------------------------------------------------------------
def nw_lrv(d, L):
    d = d - d.mean(); v = (d * d).sum() / d.size
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (d[l:] * d[:-l]).sum() / d.size
    return v


def dm_test(pr, y, h, t0, t1, L):
    """损失差 d_t = Σ_i [y² − (y − ŷ)²]（零预测减模型，每小时一个）；DM = d̄ / sqrt(LRV/n)"""
    yy, pp = y[:, t0:t1], pr[:, t0:t1]
    d = (yy ** 2 - (yy - pp) ** 2).sum(0)
    return d.mean(), d.mean() / np.sqrt(nw_lrv(d, L) / d.size), d


print("\n[7] DM 检验：模型 vs 零预测（第 60–480 天）")
for h in (1, 24):
    yh = target(Yc, sgc, h); sh = hour_sums(Fc, yh, h); xph = day_xprod(Fc, yh, h)
    prh = walk_forward(Fc, xph, sums=sh)[0]
    out = []
    for L in (0, 5, h + 11, 48):
        dbar, dm, d = dm_test(prh, yh, h, OOS0, TR - h, L); out.append(f"L={L}: {dm:+.2f}")
    acf1 = np.corrcoef(d[1:], d[:-1])[0, 1]
    print(f"    h = {h:2d}：d̄ = {dbar * 1e3:+.3f}e-3，acf1 {acf1:+.3f}；DM " + "，".join(out))
d1 = dm_test(pred, yc, 1, OOS0, OOS1, 3)[2]
g0 = np.mean((d1 - d1.mean()) ** 2); gl = [np.mean((d1[l:] - d1.mean()) * (d1[:-l] - d1.mean())) for l in (1, 2, 3)]
print(f"    算例 3：n = {d1.size}，d̄ = {d1.mean() * 1e3:.4f}e-3，γ0 = {g0:.5f}，γ1 = {gl[0]:+.6f}，γ2 = {gl[1]:+.6f}，γ3 = {gl[2]:+.6f}")
lrv3 = g0 + 2 * (0.75 * gl[0] + 0.5 * gl[1] + 0.25 * gl[2])
print(f"      LRV = γ0 + 2(¾γ1 + ½γ2 + ¼γ3) = {lrv3:.5f}，DM = {d1.mean() / np.sqrt(lrv3 / d1.size):.3f}（L = 0 时 {d1.mean() / np.sqrt(g0 / d1.size):.3f}）")
zz_ = (Yc[:, OOS0 + 1:TR] - Yc[:, OOS0:TR - 1]) / sgc[:, OOS0:TR - 1]
for nm, u in (('正态', stats.norm.cdf(zz_.ravel())), ('t(ν=4)', stats.t.cdf(zz_.ravel() * np.sqrt(2), 4))):
    hcount = np.histogram(u, bins=10, range=(0, 1))[0] / u.size
    print(f"    PIT {nm}：" + " ".join(f"{v:.3f}" for v in hcount) + f"；KS {stats.kstest(u, 'uniform').statistic:.4f}")
print(f"    z 的超额峰度 {stats.kurtosis(zz_.ravel()):.2f}，P(|z|>4) {np.mean(np.abs(zz_) > 4):.4f}（正态 {2 * stats.norm.sf(4):.5f}）")

# ---------------------------------------------------------------
print("\n[8] 回测：成本、平滑、过拟合")
for hl in (1, 4, 8, 24, 72):
    net, gross, turn = strategy(pred, sgc, Yc, hl, COST)
    dg, dn = daily(gross), daily(net)
    print(f"    hl = {hl:2d}：毛 {sr(dg, 60, DR):.2f}，净 {sr(dn, 60, DR):.2f}，成本占比 {daily(turn)[60:DR].sum() * COST / dg[60:DR].sum():.0%}")
netH, grossH, turnH = strategy(pred, sgc, Yc, HL, COST)
dH = daily(netH)
print(f"    设计的策略：研究 {sr(dH, 60, DR):.2f}；"
      f"第 480–570 天 {sr(dH, DR, 570):.2f}，第 570–720 天 {sr(dH, 570, D):.2f}")

HLS = [4, 8, 24, 72, 168]


def variants(S, nvar, pool):
    """随机变体：从特征池 pool 里随机取 2–6 个特征 + 随机平滑半衰期（每个变体固定消耗 32 个均匀数）"""
    u = uniforms(sd(S, 6), 32 * nvar).reshape(nvar, 32); out = []
    for v in range(nvar):
        size = 2 + int(5 * u[v, 0]); keys = u[v, 1:1 + len(pool)]
        cols = sorted(pool[i] for i in np.argsort(keys, kind='stable')[:size])
        out.append((cols, HLS[int(5 * u[v, 31])]))
    return out


def variant_returns(Fm, xp, Ypnl, sg, var, cost, insample=False):
    R = np.zeros((len(var), D))
    for j, (cols, hl) in enumerate(var):
        R[j] = daily(strategy(walk_forward(Fm, xp, cols=cols, insample=insample)[0], sg, Ypnl, hl, cost)[0])
    return R


def cscv_pbo(R, S=8):
    from itertools import combinations
    Tn = R.shape[1] // S * S; R = R[:, :Tn]; blocks = np.split(np.arange(Tn), S); lam = []
    for c in combinations(range(S), S // 2):
        ins = np.concatenate([blocks[i] for i in c]); oos = np.setdiff1d(np.arange(Tn), ins)
        si = R[:, ins].mean(1) / R[:, ins].std(1, ddof=1); so = R[:, oos].mean(1) / R[:, oos].std(1, ddof=1)
        best = np.argmax(si); om = ((so < so[best]).sum() + 1) / (R.shape[0] + 1)
        lam.append(np.log(om / (1 - om)))
    lam = np.array(lam)
    return np.mean(lam <= 0), lam


GAMMA_E = 0.5772156649


def emax_sr(N, T_):
    return np.sqrt(1 / T_) * ((1 - GAMMA_E) * stats.norm.ppf(1 - 1 / N) + GAMMA_E * stats.norm.ppf(1 - 1 / (N * np.e)))


def dsr(x, N):
    srh = x.mean() / x.std(ddof=1); g3 = stats.skew(x); g4 = stats.kurtosis(x, fisher=False); T_ = x.size
    sr0 = emax_sr(N, T_) if N > 1 else 0.0
    return stats.norm.cdf((srh - sr0) * np.sqrt(T_ - 1) / np.sqrt(1 - g3 * srh + (g4 - 1) / 4 * srh ** 2)), srh, sr0, g3, g4


NV = 100
d0, d1_, dm_ = 60, 476, 268          # CSCV 用第 60–476 天（8 段 × 52 天）；前后半段以第 268 天为界
def ann_sr(R, a, b):
    return R[:, a:b].mean(1) / R[:, a:b].std(1, ddof=1) * np.sqrt(365)
for mode, pool in (('全部候选', list(range(P))), ('剩余候选', [k for k in range(P) if k not in selF])):
    var = variants(S0, NV, pool)
    Rall = variant_returns(Fc, xpc, Yc, sgc, var, COST)
    sa, sb, sf, sl = ann_sr(Rall, d0, dm_), ann_sr(Rall, dm_, d1_), ann_sr(Rall, d0, d1_), ann_sr(Rall, DR, 570)
    jb = int(np.argmax(sa)); pbo, lam = cscv_pbo(Rall[:, d0:d1_])
    print(f"    {mode}：前半段最佳 {ff(var[jb][0])}，hl {var[jb][1]}")
    print(f"      {sa[jb]:.2f} → {sb[jb]:.2f} → 上线 {sl[jb]:.2f}；相关 {np.corrcoef(sa, sb)[0, 1]:+.2f}；"
          f"后半段中位数 {np.median(sb):.2f}；PBO = {pbo:.3f}")
    jf = int(np.argmax(sf)); dv = dsr(Rall[jf, d0:d1_], NV); d1v = dsr(Rall[jf, d0:d1_], 1)
    print(f"      全期最佳：SR {dv[1]:.4f}（年化 {dv[1] * np.sqrt(365):.2f}），偏度 {dv[3]:+.3f}，峰度 {dv[4]:.2f}，T = {d1_ - d0}；"
          f"SR0 = {dv[2]:.4f}（{dv[2] * np.sqrt(365):.2f}），DSR = {dv[0]:.3f}，PSR = {d1v[0]:.3f}")
    if mode.startswith('剩余'):
        DSR_EX = (dv, d1v, jf, var[jf])
dv0 = dsr(dH[d0:d1_], 1)
print(f"    设计的策略：SR {dv0[1]:.4f}（{dv0[1] * np.sqrt(365):.2f}），PSR = {dv0[0]:.4f}")


# ---------------- 把常见错误叠加起来的流水线（第 2 节、图 1；第 6 步的 Kelly 也用到它的回测夏普） ----------------
PCACHE = {}


def pipeline(dirty=False, leak=False, fullsel=False, insample=False, nocost=False, mine=False, nmine=50, cfg=None):
    """返回 (回测夏普, 上线前 90 天净夏普, 上线模型特征, 半衰期, 上线日收益)。上线：按真实价格、真实成本结算，特征时间戳正确
    （dirty 时上线特征仍由单一交易所价格构造）。cfg = (cols, hl) 时只评估这一个配置。"""
    Y = Ys if dirty else Yc
    key = (dirty, leak)
    if key not in PCACHE:
        F_, r_, sg_ = features(w, Y, tau=10 / 60 if leak else 0.0); y_ = target(Y, sg_, 1)
        PCACHE[key] = (F_, sg_, hour_sums(F_, y_, 1), day_xprod(F_, y_, 1), features(w, Y)[0] if leak else F_)
    F_, sg_, s_, xp_, Flive = PCACHE[key]
    if fullsel:
        cols = list(np.sort(np.argsort(-np.abs(hac_stats(s_, T0, TR)[1]), kind='stable')[:8]))
    else:
        cols = None
    cfgs = [(cols, HL)]
    if mine:
        cfgs += [(c, hl) for c, hl in variants(S0, nmine, list(range(P)))]
    if cfg is not None:
        cfgs = [cfg]
    best = None
    for cb, hl in cfgs:
        pr, ch = walk_forward(F_, xp_, cols=cb, sums=s_, insample=insample)
        cl = cb if cb is not None else list(bh(pvals(hac_stats(s_, T0, TSEL)[2]), 0.10))
        pr[:, TR:T] = predict(Flive, cl, ridge(*xp_, DR - 3, cl), TR, T)
        bt = daily(strategy(pr, sg_, Y, hl, 0.0 if nocost else COST)[0])
        sbt = sr(bt, 60, DR)
        if best is None or sbt > best[0]:
            best = (sbt, pr, cl, hl)
    sbt, pr, cl, hl = best
    live = daily(strategy(pr, sgc, Yc, hl, COST)[0])
    return sbt, sr(live, DR, 570), cl, hl, live


NAIVE = pipeline(True, True, True, True, True, True)
HON = pipeline()

# ---------------------------------------------------------------
print("\n[9] Kelly：g = SR²(2c−c²)/2，腰斩概率 0.5^(2/c−1)")
SRh, SRn = sr(dH, 60, DR), NAIVE[0]
Ty = (DR - 60) / 365


def kelly_stats(c_eff, sr_true, T_=1.0, x=0.5):
    """（仅对 sr_true > 0 有意义；诚实夏普不为正时不应加杠杆。）真实夏普 sr_true、实际 Kelly 分数 c_eff：年化对数增长 g、波动 s；曾跌到初值 x 倍的概率；T_ 年内跌到 x 倍的概率（首达公式）"""
    g = sr_true ** 2 / 2 * (2 * c_eff - c_eff ** 2); s = c_eff * sr_true; b = -np.log(x)
    ever = x ** (2 / c_eff - 1) if c_eff < 2 else 1.0
    fin = stats.norm.cdf((-b - g * T_) / (s * np.sqrt(T_))) + np.exp(-2 * g * b / s ** 2) * stats.norm.cdf((-b + g * T_) / (s * np.sqrt(T_)))
    return g, s, ever, min(1.0, fin)


print(f"    诚实夏普 {SRh:.2f}，错误叠加 {SRn:.2f}；T = {Ty:.2f} 年，c* = {Ty * SRh ** 2 / (1 + Ty * SRh ** 2):.3f}")
print(f"    腰斩概率 ≤ 1% ⇒ c ≤ {2 / (1 + np.log(0.01) / np.log(0.5)):.3f}")
for nm, srhat, c in (('¼ Kelly·诚实', SRh, 0.25), ('½ Kelly·诚实', SRh, 0.5), ('¼ Kelly·错误', SRn, 0.25), ('½ Kelly·错误', SRn, 0.5)):
    ce = c * srhat / SRh; g_, s_, ev, fi = kelly_stats(ce, SRh)
    print(f"    {nm}：波动 {c * srhat:.0%}，实际分数 {ce:.2f}，g {g_:+.2f}，"
          f"曾腰斩 {ev:.4f}，一年内 {fi:.4f}")
Zs = normals(sd(S0, 9), 2000 * 365).reshape(2000, 365)
for c in (0.5, 1.25, 2.5):
    g_, s_, ev, fi = kelly_stats(c, SRh)
    lw = np.cumsum(g_ / 365 + s_ / np.sqrt(365) * Zs, axis=1)
    print(f"    模拟 c = {c}：g {lw[:, -1].mean():+.3f}（公式 {g_:+.3f}），"
          f"一年内腰斩 {np.mean(lw.min(1) <= np.log(0.5)):.3f}（公式 {fi:.3f}）")
xs = dH / dH[60:DR].std(ddof=1)
for nm, vol in (('¼ Kelly·诚实', 0.25 * SRh), ('¼ Kelly·错误', 0.25 * SRn)):
    wl = np.cumprod(np.maximum(1 + xs[DR:] * vol / np.sqrt(365), 1e-6))
    print(f"    上线期 {nm}（波动 {vol:.0%}）：第 570 天 {wl[89]:.3f}，第 720 天 {wl[-1]:.3f}，最大回撤 {1 - (wl / np.maximum.accumulate(wl)).min():.0%}")

# ---------------------------------------------------------------
print("\n[10] 小时 VaR 回测（第 90–720 天）")
pnl = netH / np.std(netH[OOS0:TR]); lamv = 0.5 ** (1 / 72)
v_ = np.empty(T1); v_[:OOS0 + 1] = 1.0
for t in range(OOS0 + 1, T1):
    v_[t] = lamv * v_[t - 1] + (1 - lamv) * pnl[t - 1] ** 2      # v_[t] 只用到 t−1 及以前
sgv = np.sqrt(v_); eps = pnl / sgv
t90 = 90 * HPD + 1
nu_fit = 4 + 6 / stats.kurtosis(eps[OOS0 + 1:t90])
print(f"    第 60–90 天 ν = 4 + 6/κ = {nu_fit:.1f}；全期超额峰度 {stats.kurtosis(eps[t90:]):.2f}")


def kupiec(x, n, p):
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p); ll1 = (n - x) * np.log(1 - ph) + (x * np.log(ph) if x > 0 else 0)
    lr = -2 * (ll0 - ll1)
    return lr, stats.chi2.sf(lr, 1)


VAR_LEVELS = (0.99, 0.999)
res10 = {}
for a in VAR_LEVELS:
    qn = stats.norm.ppf(1 - a); qt = stats.t.ppf(1 - a, 5) * np.sqrt(3 / 5)
    ex = {'正态': 0, 't(ν=5)': 0, 'FHS': 0}; n = 0
    for d in range(90, D):
        if (d - 90) % 7 == 0:
            qf = np.quantile(eps[OOS0 + 1:d * HPD + 1], 1 - a)     # 过滤历史模拟：已实现的标准化残差的经验分位数（每周更新）
        sl = slice(d * HPD + 1, (d + 1) * HPD + 1)
        ex['正态'] += np.sum(eps[sl] < qn); ex['t(ν=5)'] += np.sum(eps[sl] < qt); ex['FHS'] += np.sum(eps[sl] < qf)
        n += HPD
    res10[a] = ex
    print(f"    {a:.1%}：期望 {n * (1 - a):.1f}（n = {n}）；" + "，".join(f"{k} {v}（p = {kupiec(v, n, 1 - a)[1]:.3g}）" for k, v in ex.items()))

# ---------------------------------------------------------------
def w1(a, b):
    """一维 Wasserstein-1：∫|F_a − F_b|（F09 3.3 节），合并排序后逐段累加"""
    a, b = np.sort(a), np.sort(b); allv = np.sort(np.concatenate([a, b]))
    Fa = np.searchsorted(a, allv[:-1], side='right') / a.size; Fb = np.searchsorted(b, allv[:-1], side='right') / b.size
    return np.sum(np.abs(Fa - Fb) * np.diff(allv))


print("\n[11] 每周 W1 vs 参考期；阈值：iid 自助 / 历史 95% 分位")
ref0, ref1 = 420 * HPD + 1, DR * HPD + 1
DRIFT = {}
for k in (0, 1, 2, 7):
    ref = Fc[k][:, ref0:ref1].ravel(); m = 168 * K
    ub = uniforms(sd(S0, 8) + k, 200 * m)
    boot = np.array([w1(ref[(ub[i * m:(i + 1) * m] * ref.size).astype(int)], ref) for i in range(200)])
    th_iid = np.quantile(boot, 0.95)
    wins = [(s7, w1(Fc[k][:, s7 * HPD + 1:(s7 + 7) * HPD + 1].ravel(), ref)) for s7 in range(7, D - 6, 7)]
    hist_w = np.array([v for s7, v in wins if s7 + 7 <= 413]); th_cal = np.quantile(hist_w, 0.95)
    res_ = np.array([v for s7, v in wins if 7 <= s7 and s7 + 7 <= 413])
    live_pre = np.array([v for s7, v in wins if DR <= s7 and s7 + 7 <= 500]); live_post = np.array([v for s7, v in wins if s7 >= 500])
    DRIFT[k] = (th_iid, th_cal)
    print(f"    {FN[k]:5s}：阈值 {th_iid:.3f} / {th_cal:.3f}；研究期超阈 {np.mean(res_ > th_iid):.2f} / {np.mean(res_ > th_cal):.2f}；"
          f"第 500 天后超历史阈 {np.mean(live_post > th_cal):.2f}（中位数 {np.median(live_post):.3f}）")

# ---------------------------------------------------------------
print("\n[12] 监控（上线第 90 天信号失效）")


def monitors(z, dlt, H=8.0, alpha=0.05, tau=0.15):
    """三种报警（z 已按回测期标准化）：CUSUM（检测均值下降 δ，参考值 k = δ/2，阈值 H）；
    正态混合置信序列（F04）的上界 < 0；每天重做一次的单边 t 检验（反复偷看）"""
    C, tc, tcs, tt_ = 0.0, None, None, None
    for t in range(1, z.size + 1):
        C = max(0.0, C - z[t - 1] - dlt / 2)
        if tc is None and C >= H:
            tc = t
        zb = z[:t].mean()
        if tcs is None and zb + np.sqrt((t + 1 / tau ** 2) * (2 * np.log(1 / alpha) + np.log(1 + t * tau ** 2))) / t < 0:
            tcs = t
        if tt_ is None and t >= 10:
            se = z[:t].std(ddof=1) / np.sqrt(t)
            if zb / se < stats.t.ppf(alpha, t - 1):
                tt_ = t
    return tc, tcs, tt_


def cusum_mc(Z, dlt, H, t_change=None):
    """Z: (路径, 天) 的 N(0,1)；t_change 起均值下降 δ。返回每条路径的报警日（无报警 = 0）"""
    zz = Z - (dlt * (np.arange(Z.shape[1]) >= t_change) if t_change is not None else 0.0)
    C = np.zeros(Z.shape[0]); ta = np.zeros(Z.shape[0], int)
    for t in range(Z.shape[1]):
        C = np.maximum(0.0, C - zz[:, t] - dlt / 2); hit = (C >= H) & (ta == 0); ta[hit] = t + 1
    return ta


usig = daily(np.nan_to_num(pred * yc).sum(0))              # 信号层：每天 Σ_小时 Σ_币 ŷ·y（预测 × 实现）
MON = {}
for nm, x in (('净收益', dH), ('信号 ŷ·y', usig)):
    m_, s_ = x[60:DR].mean(), x[60:DR].std(ddof=1); dl_ = m_ / s_; z_ = (x[DR:] - m_) / s_
    MON[nm] = (dl_, z_)
    print(f"    {nm}：δ = {dl_:.4f}，acf1 {np.corrcoef(x[61:DR], x[60:DR - 1])[0, 1]:+.3f}，超额峰度 {stats.kurtosis(x[60:DR]):.2f}")
Z12 = normals(sd(S0, 12), 800 * 240).reshape(800, 240)
for nm, Hs in (('净收益', (8.0, 12.0, 16.0, 24.0)), ('信号 ŷ·y', (4.0, 6.0, 8.0, 12.0))):
    dl_, z_ = MON[nm]
    for H in Hs:
        fa = cusum_mc(Z12[:400], dl_, H); dd = cusum_mc(Z12[400:], dl_, H, 90)
        det = dd > 90; al = monitors(z_, dl_, H)[0]
        print(f"    {nm} H = {H:4.1f}：误报 {np.mean(fa > 0):.3f}，检测率 {np.mean(det):.2f}，"
              f"延迟 {np.median(dd[det] - 90) if det.any() else np.nan:.0f} 天；报警日 {al}")
dl_, z_ = MON['净收益']
al = monitors(z_, dl_, 16.0)
fa_t = np.mean([monitors(Z12[i], dl_)[2] is not None for i in range(200)])
fa_c = np.mean([monitors(Z12[i], dl_)[1] is not None for i in range(200)])
dd_c = [monitors(np.where(np.arange(240) >= 90, Z12[i] - dl_, Z12[i]), dl_)[1] for i in range(400, 600)]
print(f"    净收益：每天 t 检验 报警日 {al[2]}，误报 {fa_t:.3f}；"
      f"置信序列 报警日 {al[1]}，误报 {fa_c:.3f}，检测率 {np.mean([x is not None and x > 90 for x in dd_c]):.2f}")

# ---------------------------------------------------------------
print("\n[13] 错误叠加：回测 vs 上线前 90 天")
steps = [('诚实', {}), ('+单一交易所', dict(dirty=True)), ('+错位', dict(dirty=True, leak=True)),
         ('+全样本选', dict(dirty=True, leak=True, fullsel=True)), ('+样本内', dict(dirty=True, leak=True, fullsel=True, insample=True)),
         ('+无成本', dict(dirty=True, leak=True, fullsel=True, insample=True, nocost=True)),
         ('+挑变体', dict(dirty=True, leak=True, fullsel=True, insample=True, nocost=True, mine=True))]
FUN = []
for nm, kw in steps:
    r_ = pipeline(**kw); FUN.append(r_)
    print(f"    {nm:8s}：回测 {r_[0]:5.2f}，上线 {r_[1]:5.2f}；{ff(r_[2])}，hl {r_[3]}")
print("    单独一个错误：")
for nm, kw in (('单一交易所', dict(dirty=True)), ('时间戳错位', dict(leak=True)), ('全样本挑特征', dict(fullsel=True)),
               ('样本内拟合', dict(insample=True)), ('不计成本', dict(nocost=True)), ('挑最好的变体', dict(mine=True))):
    r_ = pipeline(**kw)
    print(f"      {nm}：回测 {r_[0]:5.2f}（{r_[0] - HON[0]:+.2f}），上线 {r_[1]:5.2f}")
ALL6 = dict(dirty=True, leak=True, fullsel=True, insample=True, nocost=True, mine=True)
print("    留一法（全部错误中去掉一个）：")
for nm, k in (('单一交易所', 'dirty'), ('时间戳错位', 'leak'), ('全样本挑特征', 'fullsel'), ('样本内拟合', 'insample'),
              ('不计成本', 'nocost'), ('挑最好的变体', 'mine')):
    r_ = pipeline(**{**ALL6, k: False})
    print(f"      −{nm}：回测 {r_[0]:5.2f}（{r_[0] - NAIVE[0]:+.2f}），上线 {r_[1]:5.2f}")
econ = [c for c in NAIVE[2] if c < 8]
r_ = pipeline(**{**ALL6, 'mine': False}, cfg=(econ, NAIVE[3]))
print(f"    赢家只留经济特征 {ff(econ)}，hl {NAIVE[3]}：回测 {r_[0]:5.2f}，上线 {r_[1]:5.2f}")

# ---------------------------------------------------------------
print("\n[14] scikit-learn 对照")
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.covariance import LedoitWolf
cut = 300 * HPD
mtr, mte = rows_mask(T0, cut - 47, 1), rows_mask(cut, TR, 1)
Xtr = np.stack([Fc[k][:, mtr].ravel() for k in range(P)], 1); ytr = yc[:, mtr].ravel()
Xte = np.stack([Fc[k][:, mte].ravel() for k in range(P)], 1); yte = yc[:, mte].ravel()
cl6 = list(selF)
A = Xtr[:, cl6]; A1 = np.c_[A, np.ones(len(A))]; pen = np.full(len(cl6) + 1, 5000.0); pen[-1] = 0
br = np.linalg.solve(A1.T @ A1 + np.diag(pen), A1.T @ ytr); pr_r = Xte[:, cl6] @ br[:-1]
gbm = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, random_state=0).fit(Xtr, ytr)
mlp = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True, max_iter=60, random_state=0).fit(Xtr, ytr)
prs = {'岭回归': pr_r, '梯度提升': gbm.predict(Xte), '神经网络': mlp.predict(Xte)}
nh = mte.sum()
for nm, p_ in prs.items():
    d = (yte ** 2 - (yte - p_) ** 2).reshape(K, nh).sum(0)
    print(f"    {nm}：IC {np.corrcoef(p_, yte)[0, 1]:+.4f}，"
          f"MSE 改进 {d.mean() * 1e3:+.2f}e-3（DM {d.mean() / np.sqrt(nw_lrv(d, 12) / d.size):+.2f}）")
idx = np.argsort(uniforms(sd(S0, 14), mR.sum() * K), kind='stable')[:6000]      # 无放回抽 6000 行（重复行会让 KSG 失效）
for k in (0, 1, 2, 3, 7, 8):
    xk = Fc[k][:, mR].ravel()[idx]; yk = yc[:, mR].ravel()[idx]
    print(f"    {FN[k]:5s}：KSG {mutual_info_regression(xk[:, None], yk, n_neighbors=3, random_state=0)[0] * 1e4:6.1f}e-4；"
          f"分箱 {mi_binned(xk, yk)[0] * 1e4:6.1f}e-4，减偏差 {(mi_binned(xk, yk)[0] - 49 / 12000) * 1e4:+6.1f}e-4")
rd = np.diff(Yc[:, ::HPD], axis=1)[:, DR - 30:DR].T            # 研究期最后 30 天的日收益（30 × 6）
wv = (pred[:, TR - 1] / sgc[:, TR - 1]); wv = wv / np.abs(wv).sum()
for nm, Sg in (('样本协方差', np.cov(rd.T)), ('Ledoit–Wolf', LedoitWolf().fit(rd).covariance_)):
    rc_ = wv * (Sg @ wv) / (wv @ Sg @ wv)
    print(f"    {nm}：条件数 {np.linalg.cond(Sg):7.1f}；风险贡献 " + " ".join(f"{v:+.2f}" for v in rc_))
