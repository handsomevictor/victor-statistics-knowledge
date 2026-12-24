"""G12 大模型与智能体的统计评测：基准准确率的抽样误差（二项 / 聚类标准误）、多次采样的方差分解、
配对比较（McNemar、配对 bootstrap）与功效、pass@k 的无偏估计、多模型排行榜的赢家诅咒与模型置信集、
数据污染的影响与检测、Bradley–Terry 极大似然与排名不确定性、大模型评审的长度偏差、Cohen κ、
预测驱动推断（PPI / PPI++）、智能体多步任务的成功率、评估预算的最优分配，以及一个组合案例。

不调用任何外部 API，所有「模型」「题目」「评审」都是模拟的；只用 numpy / scipy / scikit-learn。
"""
import numpy as np
from scipy import stats, special, integrate
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

rng = np.random.default_rng(20261211)
sig = special.expit
Z975 = stats.norm.ppf(0.975)


def pop_acc(a, s):
    """题目难度 z ~ N(0, s²) 时，能力 a 的模型在题库总体上的期望准确率 E[σ(a − z)]。"""
    return integrate.quad(lambda z: sig(a - z) * stats.norm.pdf(z, 0, s), -12 * s - 5, 12 * s + 5)[0]


def cluster_var(y, g):
    """均值的聚类稳健方差 (1/n²) Σ_g (Σ_{i∈g} (y_i − ȳ))²（不加小样本修正）。"""
    r = y - y.mean()
    sums = np.bincount(g, weights=r)
    return (sums ** 2).sum() / len(y) ** 2


# ======================================================================
print("[1] 聚类标准误：同一文档的题目不独立")
y = np.array([1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0], float)
g = np.repeat(np.arange(4), 3)
p = y.mean()
v_iid = p * (1 - p) / len(y)
v_cr = cluster_var(y, g)
print(f"  算例：12 题 / 4 篇文档，p̂ = {p:.3f}；iid SE = {np.sqrt(v_iid):.4f}，聚类 SE = {np.sqrt(v_cr):.4f}，"
      f"乘 G/(G−1) 后 {np.sqrt(v_cr * 4 / 3):.4f}；设计效应 = {v_cr / v_iid:.3f}")
a, su, se_ = 1.0, 1.0, 1.5
truth = pop_acc(a, np.hypot(su, se_))
for G, m in [(50, 1), (50, 10), (20, 20)]:
    R = 4000
    u = rng.normal(0, su, (R, G, 1))
    d = u + rng.normal(0, se_, (R, G, m))
    Y = (rng.random((R, G, m)) < sig(a - d)).astype(float).reshape(R, -1)
    gg = np.repeat(np.arange(G), m)
    ph = Y.mean(1)
    si = np.sqrt(ph * (1 - ph) / (G * m))
    sc = np.sqrt(np.array([cluster_var(Y[r], gg) for r in range(R)]) * G / (G - 1))
    ci = lambda s: np.mean(np.abs(ph - truth) <= Z975 * s)
    print(f"  G={G:3d} 篇 × m={m:2d} 题：总体准确率 {truth:.4f}，SD(p̂) = {ph.std():.4f}；"
          f"iid SE 均值 {si.mean():.4f}（覆盖率 {ci(si):.3f}），聚类 SE 均值 {sc.mean():.4f}（覆盖率 {ci(sc):.3f}）")

# ======================================================================
print("\n[2] 多次采样（温度 / 种子）的方差分解：Var = σ_b²/n + σ_w²/(nK)")
n, a2 = 500, 0.5
dq = rng.normal(0, 2, n)
for T in [0.1, 0.5, 1.0, 2.0]:
    pi = sig((a2 - dq) / T)
    sb2, sw2 = pi.var(), np.mean(pi * (1 - pi))
    for K in [1, 5]:
        reruns = (rng.random((2000, K, n)) < pi).mean((1, 2))
        print(f"  T={T:3.1f} K={K}：p̄={pi.mean():.3f}，σ_b²={sb2:.4f}，σ_w²={sw2:.4f}（和 = p̄(1−p̄) = {pi.mean() * (1 - pi.mean()):.4f}）；"
              f"重跑 SD 理论 {np.sqrt(sw2 / (n * K)):.4f} / 模拟 {reruns.std():.4f}；总 SE {np.sqrt(sb2 / n + sw2 / (n * K)):.4f}")

# ======================================================================
print("\n[3] 配对比较：McNemar 与功效")
n10, n01, nn = 40, 60, 500
pA, pB = 350 / nn, 370 / nn
se_pair = np.sqrt((n10 + n01) - (n01 - n10) ** 2 / nn) / nn
se_unp = np.sqrt(pA * (1 - pA) / nn + pB * (1 - pB) / nn)
z_mc = (n01 - n10) / np.sqrt(n10 + n01)
p_exact = stats.binomtest(n01, n10 + n01, 0.5).pvalue
print(f"  算例：差 {pB - pA:.3f}；配对 SE {se_pair:.5f}（z = {(pB - pA) / se_pair:.3f}）；McNemar z = {z_mc:.3f}，"
      f"p = {2 * stats.norm.sf(z_mc):.4f}，精确二项 p = {p_exact:.4f}；不配对 SE {se_unp:.5f}（z = {(pB - pA) / se_unp:.3f}，"
      f"p = {2 * stats.norm.sf((pB - pA) / se_unp):.4f}）")


def pair_moments(aA, aB, s):
    f = lambda h: integrate.quad(lambda z: h(z) * stats.norm.pdf(z, 0, s), -12 * s - 5, 12 * s + 5)[0]
    pa, pb = f(lambda z: sig(aA - z)), f(lambda z: sig(aB - z))
    p10 = f(lambda z: sig(aA - z) * (1 - sig(aB - z)))
    p01 = f(lambda z: sig(aB - z) * (1 - sig(aA - z)))
    return pa, pb, p10, p01


for s in [0.5, 2.0, 3.0]:
    pa, pb, p10, p01 = pair_moments(0.8, 1.0, s)
    vp, vu = p10 + p01 - (p01 - p10) ** 2, pa * (1 - pa) + pb * (1 - pb)
    cov = (pa - p10) - pa * pb      # P(两者都对) − pA pB
    corr = cov / np.sqrt(pa * (1 - pa) * pb * (1 - pb))
    n80 = lambda v: (Z975 + stats.norm.ppf(0.8)) ** 2 * v / (pb - pa) ** 2
    print(f"  难度 SD s={s}：pA={pa:.3f}，pB={pb:.3f}，对错相关 {corr:.3f}；80% 功效所需题数：配对 {n80(vp):.0f}，不配对 {n80(vu):.0f}（比 {vu / vp:.2f}）")
s = 2.0
for nq in [500, 1000, 2000]:
    R = 3000
    d = rng.normal(0, s, (R, nq))
    A = rng.random((R, nq)) < sig(0.8 - d)
    B = rng.random((R, nq)) < sig(1.0 - d)
    b_, c_ = (A & ~B).sum(1), (~A & B).sum(1)
    zp = (c_ - b_) / np.sqrt(np.maximum(b_ + c_, 1))
    ha, hb = A.mean(1), B.mean(1)
    zu = (hb - ha) / np.sqrt(ha * (1 - ha) / nq + hb * (1 - hb) / nq)
    print(f"  n={nq}：功效（双侧 5%）McNemar {np.mean(np.abs(zp) > Z975):.3f}，不配对 {np.mean(np.abs(zu) > Z975):.3f}")
# 配对 bootstrap
d = rng.normal(0, s, 1000)
A = (rng.random(1000) < sig(0.8 - d)).astype(float)
B = (rng.random(1000) < sig(1.0 - d)).astype(float)
idx = rng.integers(0, 1000, (4000, 1000))
idx2 = rng.integers(0, 1000, (4000, 1000))
bp = B[idx].mean(1) - A[idx].mean(1)
bu = B[idx].mean(1) - A[idx2].mean(1)
print(f"  一次 1000 题的模拟：差 {B.mean() - A.mean():.3f}；配对 bootstrap SE {bp.std():.4f}，不配对 bootstrap SE {bu.std():.4f}；"
      f"配对公式 SE {np.sqrt(np.var(B - A, ddof=1) / 1000):.4f}")

# ======================================================================
print("\n[4] pass@k：无偏估计 1 − C(n−c,k)/C(n,k) 与朴素估计 1 − (1 − c/n)^k")


def passk_unb(c, n, k):
    c = np.asarray(c)
    out = np.ones_like(c, float)
    ok = n - c >= k
    out[ok] = 1 - np.exp(special.gammaln(n - c[ok] + 1) - special.gammaln(n - c[ok] - k + 1)
                         - special.gammaln(n + 1) + special.gammaln(n - k + 1))
    return out


print(f"  算例 n=5,c=2,k=2：无偏 {passk_unb(np.array([2]), 5, 2)[0]:.4f}，朴素 {1 - (1 - 2 / 5) ** 2:.4f}")
pp = 0.4
cs = np.arange(6)
w = stats.binom.pmf(cs, 5, pp)
print(f"  p=0.4 时真值 1−0.6² = {1 - 0.6 ** 2:.4f}；E[无偏] = {np.sum(w * passk_unb(cs, 5, 2)):.4f}，E[朴素] = {np.sum(w * (1 - (1 - cs / 5) ** 2)):.4f}"
      f"（= 1 − (1−p)² − p(1−p)/n = {1 - 0.36 - 0.4 * 0.6 / 5:.4f}）")
al, be, P_, nS = 0.3, 0.7, 200, 10
for k in [1, 5, 10]:
    tru = 1 - np.exp(special.betaln(al, be + k) - special.betaln(al, be))
    R = 3000
    pi = rng.beta(al, be, (R, P_))
    c = rng.binomial(nS, pi)
    unb = passk_unb(c.ravel(), nS, k).reshape(R, P_).mean(1)
    nai = (1 - (1 - c / nS) ** k).mean(1)
    pool = 1 - (1 - c.mean(1) / nS) ** k
    print(f"  Beta({al},{be}) 题库，{P_} 题 × n={nS} 次采样，k={k:2d}：真值 {tru:.4f}；无偏 {unb.mean():.4f}（SD {unb.std():.4f}），"
          f"朴素 {nai.mean():.4f}，先合并再算 {pool.mean():.4f}")

# ======================================================================
print("\n[5] 多模型排行榜：赢家诅咒与模型置信集（MCS）")
M, gap, s5 = 12, 0.3, 2.0
ab = 1.0 + gap * np.arange(M) / (M - 1)
tacc = np.array([pop_acc(x, s5) for x in ab])
print(f"  12 个模型，能力 1.0–1.3，总体准确率 {tacc[0]:.3f}–{tacc[-1]:.3f}（相邻差约 {np.diff(tacc).mean():.4f}）")
for N in [500, 2000, 10000]:
    R = 600
    hit, curse = 0, []
    for r in range(R):
        d = rng.normal(0, s5, N)
        Y = rng.random((M, N)) < sig(ab[:, None] - d)
        acc = Y.mean(1)
        j = acc.argmax()
        hit += j == M - 1
        curse.append(acc[j] - tacc[j])
    print(f"  N={N:5d} 题：观测第一 = 真第一的概率 {hit / R:.3f}；第一名的观测准确率比其总体准确率平均高 {np.mean(curse):.4f}")


def mcs(Y, alpha=0.1, B=500, rng=rng):
    """Hansen–Lunde–Nason 的 T_max 版 MCS；损失 = 1 − 答对；题目独立，用 iid bootstrap。"""
    L = 1 - Y.astype(float)
    N = L.shape[1]
    idx = rng.integers(0, N, (B, N))
    Lb = np.stack([L[:, ii].mean(1) for ii in idx])           # B × M 的 bootstrap 平均损失
    keep, pmax = list(range(L.shape[0])), 0.0
    while len(keep) > 1:
        Lk = L[keep]
        d = Lk.mean(1) - Lk.mean()
        db = Lb[:, keep] - Lb[:, keep].mean(1, keepdims=True)
        se = db.std(0)
        t = d / se
        tb = ((db - d) / se).max(1)
        pv = np.mean(tb >= t.max())
        pmax = max(pmax, pv)
        if pmax >= alpha:
            break
        keep.pop(int(t.argmax()))
    return keep


for N in [2000, 10000]:
    d = rng.normal(0, s5, N)
    Y = rng.random((M, N)) < sig(ab[:, None] - d)
    print(f"  一次 N={N} 的 90% MCS：{[k + 1 for k in mcs(Y)]}（模型编号 1–12，12 最好）")

# ======================================================================
print("\n[6] 数据污染：偏差与「原题 vs 改写题」的检测")
n6, aT, aR, s6 = 1000, 1.0, 1.2, 2.0
for delta, lam in [(0.3, 0.7)]:
    for cfrac in [0.0, 0.05, 0.1, 0.2]:
        R = 1500
        d = rng.normal(0, s6, (R, n6))
        leak = rng.random((R, n6)) < cfrac
        pT = sig(aT - d)
        pTo = np.where(leak, pT + lam * (1 - pT), pT)
        To = rng.random((R, n6)) < pTo
        Tp = rng.random((R, n6)) < sig(aT - d - delta)
        Ro = rng.random((R, n6)) < sig(aR - d)
        Rp = rng.random((R, n6)) < sig(aR - d - delta)
        D1 = To.astype(float) - Tp
        D2 = D1 - (Ro.astype(float) - Rp)
        z1 = D1.mean(1) / (D1.std(1, ddof=1) / np.sqrt(n6))
        z2 = D2.mean(1) / (D2.std(1, ddof=1) / np.sqrt(n6))
        bias = To.mean(1).mean() - pop_acc(aT, s6)
        print(f"  改写难度 +{delta}、记忆强度 λ={lam}、污染比例 c={cfrac:.2f}：原题准确率偏高 {bias:+.4f}；"
              f"拒绝率（单侧 5%）只比原题 vs 改写 {np.mean(z1 > 1.645):.3f}，双重差分（减去干净参照） {np.mean(z2 > 1.645):.3f}")
rx = np.random.default_rng(606)   # 独立的随机流，不影响后面各段
for aR2 in [2.0, 3.0]:   # 平行趋势不成立：参照模型比被测模型强很多，c = 0
    R = 1500
    d = rx.normal(0, s6, (R, n6))
    D2 = ((rx.random((R, n6)) < sig(aT - d)).astype(float) - (rx.random((R, n6)) < sig(aT - d - 0.3))
          - (rx.random((R, n6)) < sig(aR2 - d)) + (rx.random((R, n6)) < sig(aR2 - d - 0.3)))
    z2 = D2.mean(1) / (D2.std(1, ddof=1) / np.sqrt(n6))
    print(f"  无污染、参照能力 {aR2}（被测 1.0）：δ_T − δ_R 均值 {D2.mean():+.4f}，双重差分拒绝率 {np.mean(z2 > 1.645):.3f}")
lam, delta = 0.7, 0.0
print(f"  理论偏差 c·λ·E[1−p] = c × {lam * (1 - pop_acc(aT, s6)):.4f}")

# ======================================================================
print("\n[7] Bradley–Terry：极大似然、Fisher 信息与排名不确定性")
ck = np.log(10) / 400
el = np.array([0, 30, 60, 90, 120, 150, 180, 210], float)
th = el * ck
Km = len(th)


def bt_fit(i, j, yw, K, iters=50):
    """Newton 法；约束 Σθ = 0；返回 θ̂ 与 Fisher 信息的伪逆（协方差）。"""
    t = np.zeros(K)
    for _ in range(iters):
        pr = sig(t[i] - t[j])
        gvec = np.bincount(i, yw - pr, K) - np.bincount(j, yw - pr, K)
        wv = pr * (1 - pr)
        H = np.zeros((K, K))
        np.add.at(H, (i, i), wv); np.add.at(H, (j, j), wv)
        np.add.at(H, (i, j), -wv); np.add.at(H, (j, i), -wv)
        J = np.ones((K, K)) / K
        Hp = np.linalg.inv(H + J) - J
        step = Hp @ gvec
        t = t + step
        t -= t.mean()
        if np.abs(step).max() < 1e-12:
            break
    return t, Hp


print(f"  算例：A 胜 B 60/100：θ̂ = logit(0.6) = {special.logit(0.6):.4f}，SE = 1/√(n p(1−p)) = {1 / np.sqrt(100 * 0.24):.4f}；"
      f"Elo 单位 {special.logit(0.6) / ck:.1f} ± {Z975 / np.sqrt(24) / ck:.1f}")
Nb = 2000
i = rng.integers(0, Km, Nb); j = (i + rng.integers(1, Km, Nb)) % Km
yw = (rng.random(Nb) < sig(th[i] - th[j])).astype(float)
t_hat, Cov = bt_fit(i, j, yw, Km)
X = np.zeros((Nb, Km)); X[np.arange(Nb), i] = 1; X[np.arange(Nb), j] = -1
lr = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-12, max_iter=2000).fit(X[:, 1:], yw)
t_sk = np.r_[0, lr.coef_[0]]; t_sk -= t_sk.mean()
print(f"  {Nb} 场随机配对：手写 Newton 与 sklearn 逻辑回归最大差 {np.abs(t_hat - t_sk).max():.2e}")
print("  θ̂（Elo 单位，中心化）：", np.round(t_hat / ck, 1), " 真值：", np.round((th - th.mean()) / ck, 1))
print("  Fisher SE（Elo 单位）：", np.round(np.sqrt(np.diag(Cov)) / ck, 1))
R = 600
est, cover, allright = [], 0, 0
for r in range(R):
    i = rng.integers(0, Km, Nb); j = (i + rng.integers(1, Km, Nb)) % Km
    yw = (rng.random(Nb) < sig(th[i] - th[j])).astype(float)
    t, C = bt_fit(i, j, yw, Km, 30)
    est.append(t)
    cover += np.mean(np.abs(t - (th - th.mean())) <= Z975 * np.sqrt(np.diag(C)))
    allright += np.all(np.argsort(t) == np.arange(Km))
est = np.array(est)
print(f"  {R} 次重复：模拟 SD（Elo）{np.round(est.std(0) / ck, 1)}；Fisher 95% 区间平均覆盖率 {cover / R:.3f}；"
      f"8 个模型排序完全正确的概率 {allright / R:.3f}")
ranks = np.argsort(np.argsort(-est, 1), 1)
print("  P(模型名次 = 真名次)：", np.round([(ranks[:, m] == Km - 1 - m).mean() for m in range(Km)], 3))
# Elo 的顺序依赖（C14）
fin = []
for perm in range(60):
    o = rng.permutation(Nb)
    Rt = np.full(Km, 1000.0)
    for b in o:
        Ea = 1 / (1 + 10 ** ((Rt[j[b]] - Rt[i[b]]) / 400))
        Rt[i[b]] += 32 * (yw[b] - Ea); Rt[j[b]] -= 32 * (yw[b] - Ea)
    fin.append(Rt - Rt.mean())
fin = np.array(fin)
print(f"  同一组对局换 60 种顺序，Elo（K=32）最强模型评分的 SD = {fin[:, -1].std():.1f}（BT 只有一个值，Fisher SE {np.sqrt(C[-1, -1]) / ck:.1f}）")

# ======================================================================
print("\n[8] 评审的长度偏差与长度控制")
n8 = 4000
for bq in [0.0, 0.5]:
    R, raw, lc, tw = 300, [], [], []
    for r in range(R):
        dL = rng.normal(1.0, 1.0, n8)
        dlt = 0.2 + bq * dL + rng.normal(0, 1, n8)
        v = (rng.random(n8) < sig(dlt + 0.5 * dL)).astype(float)
        tw.append(sig(dlt).mean())
        raw.append(v.mean())
        m = LogisticRegression(C=np.inf).fit(dL[:, None], v)
        lc.append(sig(m.intercept_[0]))
    eq = integrate.quad(lambda e: sig(0.2 + e) * stats.norm.pdf(e), -10, 10)[0]
    print(f"  质量–长度关联 β_q={bq}：人类真实胜率 {np.mean(tw):.4f}；评审原始胜率 {np.mean(raw):.4f}；长度控制胜率 {np.mean(lc):.4f}"
          f"（「等长时」的真实胜率 {eq:.4f}）")

# ======================================================================
print("\n[9] Cohen κ 与患病率悖论")
tab = np.array([[45, 5], [15, 35]])   # 行：人类 通过 / 不通过；列：评审 通过 / 不通过
po = np.trace(tab) / tab.sum()
ph_, pj_ = tab.sum(1)[0] / 100, tab.sum(0)[0] / 100
pe = ph_ * pj_ + (1 - ph_) * (1 - pj_)
hum = np.r_[np.ones(50), np.zeros(50)]
jud = np.r_[np.ones(45), np.zeros(5), np.ones(15), np.zeros(35)]
print(f"  算例：p_o = {po:.3f}，p_e = {pe:.3f}，κ = {(po - pe) / (1 - pe):.4f}；sklearn cohen_kappa_score = {cohen_kappa_score(hum, jud):.4f}")
for pi_ in [0.5, 0.9, 0.98]:
    Se = Sp = 0.9
    jr = pi_ * Se + (1 - pi_) * (1 - Sp)
    po_ = pi_ * Se + (1 - pi_) * Sp
    pe_ = pi_ * jr + (1 - pi_) * (1 - jr)
    print(f"  Se = Sp = 0.9，人类通过率 π = {pi_}：p_o = {po_:.3f}，p_e = {pe_:.4f}，κ = {(po_ - pe_) / (1 - pe_):.4f}")

# ======================================================================
print("\n[10] 预测驱动推断（PPI）：少量人工标注 + 大量评审打分")
Yl = np.r_[np.ones(50), np.zeros(50)]   # 与 [9] 同一张表：人类标签
fl = jud.copy()                          # 评审标签
Nu, fu_mean = 2000, 0.60
rect = (Yl - fl).mean()
th_pp = fu_mean + rect
v_pp = fu_mean * (1 - fu_mean) / Nu + np.var(Yl - fl) / 100     # 算例用分母 n 的样本方差
v_cl = np.var(Yl) / 100
cyf = np.mean(Yl * fl) - Yl.mean() * fl.mean()
lam = cyf / (np.var(fl) * (1 + 100 / Nu))
print(f"  算例：评审在 {Nu} 条未标注上的通过率 {fu_mean:.2f}，标注集上评审通过率 {fl.mean():.2f}、人工 {Yl.mean():.2f}，Y−f 的均值 {rect:.2f}，"
      f"方差 {np.var(Yl - fl):.4f} → θ̂_PP = {th_pp:.3f}；SE_PP = {np.sqrt(v_pp):.4f}，只用人工 SE = {np.sqrt(v_cl):.4f}；"
      f"等效标注量 {100 * v_cl / v_pp:.1f}；PPI++ 的 λ̂ = {lam:.4f}，其 SE = {np.sqrt(lam ** 2 * np.var(fl) / Nu + np.var(Yl - lam * fl) / 100):.4f}")
th0, Se, Sp, nL, NU = 0.6, 0.9, 0.8, 200, 5000
R = 3000
res = {k: [] for k in ["只用人工", "只用评审", "PPI", "PPI++"]}
for r in range(R):
    Y = rng.random(nL) < th0
    f = np.where(Y, rng.random(nL) < Se, rng.random(nL) < 1 - Sp).astype(float)
    Yu = rng.random(NU) < th0
    fu = np.where(Yu, rng.random(NU) < Se, rng.random(NU) < 1 - Sp).astype(float)
    Y = Y.astype(float)
    res["只用人工"].append((Y.mean(), np.sqrt(Y.var(ddof=1) / nL)))
    res["只用评审"].append((fu.mean(), np.sqrt(fu.var(ddof=1) / NU)))
    res["PPI"].append((fu.mean() + (Y - f).mean(), np.sqrt(fu.var(ddof=1) / NU + (Y - f).var(ddof=1) / nL)))
    lm = np.cov(Y, f)[0, 1] / (f.var(ddof=1) * (1 + nL / NU))
    res["PPI++"].append((lm * fu.mean() + (Y - lm * f).mean(), np.sqrt(lm ** 2 * fu.var(ddof=1) / NU + (Y - lm * f).var(ddof=1) / nL)))
print(f"  模拟：真通过率 {th0}，评审 Se={Se}、Sp={Sp}（评审通过率 {th0 * Se + (1 - th0) * (1 - Sp):.2f}），{nL} 条人工 + {NU} 条评审，{R} 次：")
for k, v in res.items():
    v = np.array(v)
    print(f"    {k:5s}：均值 {v[:, 0].mean():.4f}，SD {v[:, 0].std():.4f}，平均 SE {v[:, 1].mean():.4f}，95% 覆盖率 {np.mean(np.abs(v[:, 0] - th0) <= Z975 * v[:, 1]):.3f}")

# ======================================================================
print("\n[11] 智能体：多步任务的成功率")
for p_, L in [(0.95, 20), (0.99, 20), (0.95, 50)]:
    print(f"  每步 p={p_}，{L} 步：p^L = {p_ ** L:.4f}；∂lnP/∂p = L/p = {L / p_:.1f}，即每步提高 0.01 使成功率相对提高约 {0.01 * L / p_:.3f}")
mu, kap, L = 0.95, 20, 20
a_, b_ = mu * kap, (1 - mu) * kap
Ehet = np.prod((a_ + np.arange(L)) / (a_ + b_ + np.arange(L)))
ps = rng.beta(a_, b_, 200000)
print(f"  每个任务的步成功率 ~ Beta(均值 {mu}, 集中度 {kap})：E[p^L] = {Ehet:.4f}（模拟 {np.mean(ps ** L):.4f}），而 (E p)^L = {mu ** L:.4f}")
r_ = 0.5
pr_ = 0.95 + 0.05 * r_ * 0.95
print(f"  失败能被发现并重试一次（概率 r={r_}）：有效步成功率 {pr_:.4f}，20 步成功率 {pr_ ** 20:.4f}")


def passhat_unb(c, n, k):
    """pass^k（k 次全部成功）的无偏估计 C(c,k)/C(n,k)。"""
    c = np.asarray(c)
    out = np.zeros_like(c, float)
    ok = c >= k
    out[ok] = np.exp(special.gammaln(c[ok] + 1) - special.gammaln(c[ok] - k + 1) - special.gammaln(n + 1) + special.gammaln(n - k + 1))
    return out


q = rng.beta(a_, b_, (2000, 300)) ** L
c = rng.binomial(8, q)
for k in [1, 4, 8]:
    print(f"  300 个任务 × 8 次试验，k={k}：pass@k 真值 {1 - np.mean((1 - q) ** k):.4f} / 无偏估计 {passk_unb(c.ravel(), 8, k).mean():.4f}；"
          f"pass^k 真值 {np.mean(q ** k):.4f} / 无偏估计 {passhat_unb(c.ravel(), 8, k).mean():.4f}")

# ======================================================================
print("\n[12] 评估预算：任务数 n 与每个任务的重复次数 K")
mq, phi = 0.45, 2.0                       # 任务成功率 q_t ~ Beta(均值 0.45, 集中度 φ = α + β = 2)
sb2, sw2 = mq * (1 - mq) / (phi + 1), mq * (1 - mq) * phi / (phi + 1)
qs = rng.beta(mq * phi, (1 - mq) * phi, 400000)
print(f"  σ_b² = m(1−m)/(φ+1) = {sb2:.4f}（模拟 {qs.var():.4f}），σ_w² = m(1−m)φ/(φ+1) = {sw2:.4f}（模拟 {np.mean(qs * (1 - qs)):.4f}）")
for c0, c1 in [(5.0, 1.0), (40.0, 1.0)]:
    Kst = np.sqrt(c0 * sw2 / (c1 * sb2))
    Cb = 2000.0
    for K in sorted({1, max(1, int(round(Kst))), 8}):
        nT = int(Cb // (c0 + K * c1))
        V = sb2 / nT + sw2 / (nT * K)
        qq = rng.beta(mq * phi, (1 - mq) * phi, (4000, nT))
        sims = rng.binomial(K, qq).sum(1) / (nT * K)
        print(f"  c0={c0:2.0f}, c1={c1:.0f}, 预算 {Cb:.0f}：K* = {Kst:.2f}；K={K}：n={nT}，SE 理论 {np.sqrt(V):.4f} / 模拟 {np.std(sims):.4f}，"
              f"最小可检测差（80% 功效、两个独立智能体）{(Z975 + stats.norm.ppf(0.8)) * np.sqrt(2 * V):.4f}")

print("\n[13] 组合：配对 + 聚类 + PPI，评审偏爱新智能体、提升随任务族变化时")
G, m, su, se13, aA, dA, sv = 60, 10, 1.0, 1.0, 0.3, 0.3, 0.8
Dtrue = integrate.dblquad(lambda v, z: (sig(aA + dA + v - z) - sig(aA - z)) * stats.norm.pdf(z, 0, np.hypot(su, se13)) * stats.norm.pdf(v, 0, sv),
                          -10, 10, -10, 10)[0]
Se13, Sp13, bias_B, GL = 0.9, 0.85, 0.15, 15
gid = np.repeat(np.arange(G), m)


def combo(R, nonrandom=False):
    out = {k: [] for k in ["只用评审（iid）", "只用人工（聚类）", "PPI（iid SE）", "PPI（聚类 SE）"]}
    for r in range(R):
        u = rng.normal(0, su, (G, 1))
        d = u + rng.normal(0, se13, (G, m))
        v = rng.normal(0, sv, (G, 1))
        YA = (rng.random((G, m)) < sig(aA - d)).astype(float).ravel()
        YB = (rng.random((G, m)) < sig(aA + dA + v - d)).astype(float).ravel()
        fA = np.where(YA == 1, rng.random(G * m) < Se13, rng.random(G * m) < 1 - Sp13).astype(float)
        fB = np.where(YB == 1, rng.random(G * m) < Se13, rng.random(G * m) < 1 - Sp13 + bias_B).astype(float)
        yd, fd = YB - YA, fB - fA
        if nonrandom:   # 只标注「评审认为新智能体退步最多」的族
            lab = np.argsort(np.bincount(gid, fd))[:GL]
        else:
            lab = rng.permutation(G)[:GL]
        isL = np.isin(gid, lab)
        gL = np.unique(gid[isL], return_inverse=True)[1]
        gU = np.unique(gid[~isL], return_inverse=True)[1]
        out["只用评审（iid）"].append((fd.mean(), np.sqrt(fd.var(ddof=1) / len(fd))))
        out["只用人工（聚类）"].append((yd[isL].mean(), np.sqrt(cluster_var(yd[isL], gL) * GL / (GL - 1))))
        est_ = fd[~isL].mean() + (yd - fd)[isL].mean()
        v_i = fd[~isL].var(ddof=1) / (~isL).sum() + (yd - fd)[isL].var(ddof=1) / isL.sum()
        v_c = cluster_var(fd[~isL], gU) * (G - GL) / (G - GL - 1) + cluster_var((yd - fd)[isL], gL) * GL / (GL - 1)
        out["PPI（iid SE）"].append((est_, np.sqrt(v_i)))
        out["PPI（聚类 SE）"].append((est_, np.sqrt(v_c)))
    return out


print(f"  {G} 个任务族 × {m} 个任务，提升的族间 SD {sv}（logit），真实提升 Δ = {Dtrue:.4f}；评审对新智能体额外宽松 {bias_B}；人工标注 {GL} 个族：")
for lab_, nr in [("随机挑族标注", False), ("只标注评审判为退步最多的族", True)]:
    print(f"   {lab_}：")
    for k, v in combo(2000, nr).items():
        v = np.array(v)
        print(f"    {k:10s}：均值 {v[:, 0].mean():.4f}，SD {v[:, 0].std():.4f}，平均 SE {v[:, 1].mean():.4f}，"
              f"95% 覆盖率 {np.mean(np.abs(v[:, 0] - Dtrue) <= Z975 * v[:, 1]):.3f}")
