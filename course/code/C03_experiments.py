"""C03 实验设计与 A/B 测试 —— 功效与样本量、A/A 与 SRM、CUPED 与分层、比率指标的 Delta 方法、
聚类随机化、偷看问题、成组序贯（Pocock / O'Brien–Fleming）、mSPRT 始终有效 p 值、新奇效应。
场景：交易所测试新的入金引导页。
运行：python C03_experiments.py   （Python 3.13+，numpy、scipy）
数据均为模拟，非真实数据。
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(303)
za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.8)

# ---------------------------------------------------------------- [1] 样本量
print("[1] 样本量：首充转化率 10% → 11%（绝对提升 1 个百分点），α = 0.05 双侧，功效 80%")
p1, p2 = 0.10, 0.11
d = p2 - p1
n_simple = 2 * (za + zb) ** 2 * p1 * (1 - p1) / d ** 2
pb = (p1 + p2) / 2
n_exact = (za * np.sqrt(2 * pb * (1 - pb)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / d ** 2
print(f"    (z_α/2 + z_β)² = ({za:.4f} + {zb:.4f})² = {(za + zb) ** 2:.4f}")
print(f"    简化公式 n = 2(z_α/2+z_β)² p(1−p)/δ² = {n_simple:.0f} 人 / 组；合并方差公式 {n_exact:.0f} 人 / 组")
n = int(np.ceil(n_exact))
S = 4000
x1 = rng.binomial(n, p1, S) / n; x2 = rng.binomial(n, p2, S) / n
pp = (x1 + x2) / 2
z = (x2 - x1) / np.sqrt(2 * pp * (1 - pp) / n)
print(f"    模拟 {S} 次（每组 {n} 人）：拒绝比例 {np.mean(np.abs(z) > za):.3f}（目标 0.80）")
for mde in [0.005, 0.01, 0.02]:
    print(f"    MDE {mde * 100:.1f} pp → 每组 {2 * (za + zb) ** 2 * p1 * (1 - p1) / mde ** 2:,.0f} 人（MDE 减半，样本量 × 4）")
# 厚尾指标：人均交易量（对数正态）
mu, s = 0.0, 1.5
vol = rng.lognormal(mu, s, 2_000_000)
cv = vol.std() / vol.mean()
w = np.minimum(vol, np.quantile(vol, 0.99))
cvw = w.std() / w.mean()
print(f"    人均交易量 ~ LogNormal(0, 1.5)：变异系数 σ/μ = {cv:.2f}（理论 √(e^(s²)−1) = {np.sqrt(np.exp(s * s) - 1):.2f}）")
print(f"    检出 2% 的相对提升需要每组 n = 2(z_α/2+z_β)²(σ/μ)²/0.02² = {2 * (za + zb) ** 2 * cv ** 2 / 0.02 ** 2:,.0f} 人；"
      f"在 99% 分位数处缩尾后 σ/μ = {cvw:.2f}，n = {2 * (za + zb) ** 2 * cvw ** 2 / 0.02 ** 2:,.0f} 人")

# ---------------------------------------------------------------- [2] A/A 测试与 SRM
print("[2] A/A 测试：1 000 次两组都无变化的实验，p 值应服从 U(0,1)")
pv = []
for _ in range(1000):
    a = rng.binomial(1, 0.1, 5000); b = rng.binomial(1, 0.1, 5000)
    pv.append(stats.ttest_ind(a, b).pvalue)
pv = np.array(pv)
print(f"    p < 0.05 的比例 {np.mean(pv < 0.05):.3f}；KS 检验（对 U(0,1)）p = {stats.kstest(pv, 'uniform').pvalue:.3f}")
nA, nB = 50_000, 49_000
chi = stats.chisquare([nA, nB])
print(f"    SRM 检查：设计 50/50，实际 {nA} vs {nB}；χ² = (50000−49500)²/49500 × 2 = {chi.statistic:.3f}，p = {chi.pvalue:.5f}")

# ---------------------------------------------------------------- [3] CUPED 与分层
print("[3] CUPED：用实验前 4 周的交易量 X 调整实验期的交易量 Y")
for rho in [0.0, 0.5, 0.7, 0.9]:
    est_raw, est_cu, n3 = [], [], 2000
    for _ in range(1500):
        X = rng.normal(size=2 * n3)
        Y = rho * X + np.sqrt(1 - rho ** 2) * rng.normal(size=2 * n3)
        T = np.repeat([0, 1], n3); rng.shuffle(T)
        Y = Y + 0.05 * T
        theta = np.cov(X, Y)[0, 1] / X.var(ddof=1)
        Yc = Y - theta * (X - X.mean())
        est_raw.append(Y[T == 1].mean() - Y[T == 0].mean())
        est_cu.append(Yc[T == 1].mean() - Yc[T == 0].mean())
    r = np.var(est_cu) / np.var(est_raw)
    print(f"    ρ = {rho:.1f}：Var(CUPED) / Var(原始) = {r:.3f}（理论 1 − ρ² = {1 - rho ** 2:.3f}）；两者均值 {np.mean(est_raw):.4f} / {np.mean(est_cu):.4f}（真值 0.05）")
print("    算例：ρ = 0.7 → 方差 × 0.51，同样功效需要的样本量也 × 0.51")
# 分层随机化 vs 简单随机化：大户（10%）交易量远高于散户
print("    分层随机化：10% 大户（均值 50，sd 10），90% 散户（均值 5，sd 2），每次 400 人，真实效应 0")
simp, strat = [], []
for _ in range(5000):
    big = np.r_[np.ones(40), np.zeros(360)].astype(bool)
    y = np.where(big, rng.normal(50, 10, 400), rng.normal(5, 2, 400))
    T = np.zeros(400, int); T[rng.permutation(400)[:200]] = 1
    simp.append(y[T == 1].mean() - y[T == 0].mean())
    T = np.zeros(400, int)
    T[rng.permutation(np.where(big)[0])[:20]] = 1; T[rng.permutation(np.where(~big)[0])[:180]] = 1
    strat.append(y[T == 1].mean() - y[T == 0].mean())
print(f"    简单随机化估计的标准差 {np.std(simp):.3f}；分层随机化 {np.std(strat):.3f}；方差比 {np.var(strat) / np.var(simp):.3f}")

# ---------------------------------------------------------------- [4] 比率指标：Delta 方法
print("[4] 比率指标「每笔订单的手续费」= Σ手续费 / Σ订单数；随机化单位是用户，订单之间不独立")
def ratio_sim(n_users, R):
    out_naive, out_delta = [], []
    for _ in range(R):
        ests, vn, vd = [], [], []
        for arm in range(2):
            k = rng.poisson(rng.gamma(0.5, 10, n_users)) + 1             # 每个用户的订单数，强异质
            u = rng.normal(0, 0.8, n_users)                               # 用户自己的「费率水平」
            uid = np.repeat(np.arange(n_users), k)
            order_fee = 1 + u[uid] + 0.5 * rng.normal(size=uid.size)      # 订单级数据
            fees = np.bincount(uid, order_fee, n_users)                   # 用户级汇总
            Rt = fees.sum() / k.sum()
            ests.append(Rt)
            vn.append(order_fee.var(ddof=1) / order_fee.size)             # 朴素：订单当独立样本
            mx = k.mean()
            vd.append((fees.var(ddof=1) - 2 * Rt * np.cov(k, fees)[0, 1] + Rt ** 2 * k.var(ddof=1)) / (mx ** 2 * n_users))
        diff = ests[1] - ests[0]
        out_naive.append(abs(diff) / np.sqrt(vn[0] + vn[1]) > za)
        out_delta.append(abs(diff) / np.sqrt(vd[0] + vd[1]) > za)
    return np.mean(out_naive), np.mean(out_delta)
fn, fd = ratio_sim(400, 2000)
print(f"    A/A 测试 2 000 次（每组 400 用户）：把订单当独立样本的假阳性率 {fn:.3f}；Delta 方法 {fd:.3f}（名义 0.05）")
print("    Delta 方法：Var(Ȳ/X̄) ≈ [Var(Y) − 2R Cov(X,Y) + R² Var(X)] / (n X̄²)，其中 X、Y 为每个用户的订单数与手续费")

# ---------------------------------------------------------------- [5] 聚类随机化
print("[5] 聚类随机化：按「邀请人」整组分配，每组 m 人，组内相关 ICC")
for m, icc in [(50, 0.02), (50, 0.1), (10, 0.1)]:
    de = 1 + (m - 1) * icc
    fp_naive, fp_cl = [], []
    for _ in range(2000):
        K = 40
        a = rng.normal(0, np.sqrt(icc), K)
        y = a[:, None] + rng.normal(0, np.sqrt(1 - icc), (K, m))
        T = np.zeros(K, int); T[rng.permutation(K)[:K // 2]] = 1
        y1, y0 = y[T == 1].ravel(), y[T == 0].ravel()
        fp_naive.append(stats.ttest_ind(y1, y0).pvalue < 0.05)
        fp_cl.append(stats.ttest_ind(y[T == 1].mean(1), y[T == 0].mean(1)).pvalue < 0.05)
    print(f"    m = {m}, ICC = {icc}：设计效应 1 + (m−1)ICC = {de:.2f}；把个人当独立样本的假阳性率 {np.mean(fp_naive):.3f}；按组均值检验 {np.mean(fp_cl):.3f}")

# ---------------------------------------------------------------- [6] 偷看
print("[6] 偷看：零假设成立，每看一次就做一次 α = 0.05 的 z 检验，显著就停")
S6 = 20000
inc = rng.normal(size=(S6, 100))
path = np.cumsum(inc, 1) / np.sqrt(np.arange(1, 101))
for K in [1, 2, 5, 10, 20, 100]:
    looks = np.unique(np.round(np.linspace(100 / K, 100, K)).astype(int)) - 1
    print(f"    均匀地看 {K:>3} 次：假阳性率 {np.mean((np.abs(path[:, looks]) > za).any(1)):.3f}")

# ---------------------------------------------------------------- [7] 成组序贯
print("[7] 成组序贯检验：K = 5 次等间隔的期中分析，总 α = 0.05（双侧）")
K = 5
S7 = 400_000
Z = np.cumsum(rng.normal(size=(S7, K)), 1) / np.sqrt(np.arange(1, K + 1))
t = np.arange(1, K + 1) / K
def find_c(fn):
    lo, hi = 1.5, 5.0
    for _ in range(50):
        c = (lo + hi) / 2
        if (np.abs(Z) >= fn(c)).any(1).mean() > 0.05: lo = c
        else: hi = c
    return (lo + hi) / 2
cP = find_c(lambda c: np.full(K, c))
cO = find_c(lambda c: c / np.sqrt(t))
print(f"    Pocock：每次 |Z| ≥ {cP:.3f}（文献值 2.413）")
print(f"    O'Brien–Fleming：|Z_k| ≥ c/√t_k，c = {cO:.3f}（文献值 2.040）；各次界值 {np.round(cO / np.sqrt(t), 3).tolist()}")
# 功效与期望样本量：δ 使固定样本设计的功效为 80%
drift = za + zb            # 全部样本时 Z 的均值
Z1 = np.cumsum(rng.normal(size=(S7, K)) + drift / np.sqrt(K), 1) / np.sqrt(np.arange(1, K + 1))
for name, bnd in [("固定样本", np.r_[np.full(K - 1, np.inf), za]), ("Pocock", np.full(K, cP)), ("O'Brien–Fleming", cO / np.sqrt(t))]:
    rej0 = (np.abs(Z) >= bnd)
    rej1 = (np.abs(Z1) >= bnd)
    stop1 = np.where(rej1.any(1), rej1.argmax(1) + 1, K)
    print(f"    {name:<16}：α = {rej0.any(1).mean():.4f}，功效 {rej1.any(1).mean():.3f}，H1 下的期望样本量 {stop1.mean() / K:.3f} × N")

# ---------------------------------------------------------------- [8] mSPRT
print("[8] mSPRT（正态混合，τ = 0.1，σ = 1）：随时看、随时停，假阳性率 ≤ α")
def msprt_run(delta, n_max, tau=0.1, R=4000, alpha=0.05):
    rej, stop = 0, []
    for _ in range(R):
        dd = rng.normal(delta, np.sqrt(2), n_max)                    # 每一对用户（处理 − 对照）的差，方差 2σ²
        cs = np.cumsum(dd); nn = np.arange(1, n_max + 1)
        V = 2 / nn; m = cs / nn
        lam = np.sqrt(V / (V + tau ** 2)) * np.exp(tau ** 2 * m ** 2 / (2 * V * (V + tau ** 2)))
        hit = np.nonzero(lam >= 1 / alpha)[0]
        if hit.size: rej += 1; stop.append(hit[0] + 1)
        else: stop.append(n_max)
    return rej / R, np.median(stop)
f0, _ = msprt_run(0.0, 5000)
print(f"    H0（δ = 0），连续监测 5 000 对：假阳性率 {f0:.3f}")
for dl in [0.1, 0.2]:
    nfix = 2 * (za + zb) ** 2 / dl ** 2
    pw, med = msprt_run(dl, 5000)
    print(f"    δ = {dl}：功效 {pw:.3f}，停止时间中位数 {med:.0f} 对（固定样本 80% 功效需要 {nfix:.0f} 对）")

# ---------------------------------------------------------------- [9] 新奇效应
print("[9] 新奇效应：真实长期效应 0.5，新功能前几天额外 +2 并以每天 30% 的速度衰减")
days = np.arange(1, 29)
daily = 0.5 + 2 * 0.7 ** (days - 1)
cum = np.cumsum(daily) / days
for dd in [3, 7, 14, 28]:
    print(f"    运行 {dd:>2} 天：累计平均效应 {cum[dd - 1]:.3f}；第 {dd} 天当天 {daily[dd - 1]:.3f}")
