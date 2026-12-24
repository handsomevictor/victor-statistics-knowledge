"""G13 模拟研究设计、元分析与可重复研究：ADEMP 框架与蒙特卡洛标准误（MCSE）、共同随机数、
「k 次重新采样的范围」、固定 / 随机效应元分析（逆方差加权、DerSimonian–Laird、Q 与 I²、预测区间、
HKSJ）、随机效应区间覆盖率的模拟研究、发表偏倚（漏斗图、Egger、PET、修剪填补）、p-hacking 与分叉路径、
多分析师问题，以及「多篇回测研究报告的同一个因子」的元分析。

只用 numpy / scipy；所有数据都是模拟的。
"""
import math
import numpy as np
from scipy import optimize, stats

Z975 = stats.norm.ppf(0.975)


# ---------------------------------------------------------------- 通用：MCSE 公式
def mcse_bias(est):
    """偏差的 MCSE = 估计值的样本标准差 / √n_sim。"""
    return est.std(ddof=1) / math.sqrt(len(est))


def mcse_prop(p, n):
    """覆盖率 / 功效 / 第一类错误率（比例）的 MCSE = √(p(1−p)/n_sim)。"""
    return math.sqrt(p * (1 - p) / n)


def mcse_empse(est):
    """经验标准误的 MCSE ≈ EmpSE / √(2(n_sim−1))（正态近似）。"""
    return est.std(ddof=1) / math.sqrt(2 * (len(est) - 1))


def t_unitvar(rng, nu, size):
    """方差为 1 的 Student t（nu = inf 时为标准正态）。"""
    if np.isinf(nu):
        return rng.standard_normal(size)
    return rng.standard_t(nu, size) * math.sqrt((nu - 2) / nu)


# ---------------------------------------------------------------- 元分析
def meta_fe_dl(y, v):
    """y, v: (..., k)。返回固定效应、Q、DL 的 τ²、I²、随机效应估计与标准误、HKSJ 标准误。"""
    w = 1 / v
    k = y.shape[-1]
    S1, S2 = w.sum(-1), (w ** 2).sum(-1)
    fe = (w * y).sum(-1) / S1
    Q = (w * (y - fe[..., None]) ** 2).sum(-1)
    C = S1 - S2 / S1
    tau2 = np.maximum(0, (Q - (k - 1)) / C)
    I2 = np.where(Q > 0, np.maximum(0, (Q - (k - 1)) / np.where(Q > 0, Q, 1)), 0)
    ws = 1 / (v + tau2[..., None])
    re = (ws * y).sum(-1) / ws.sum(-1)
    se_re = np.sqrt(1 / ws.sum(-1))
    q_hk = (ws * (y - re[..., None]) ** 2).sum(-1) / (k - 1)
    se_hk = np.sqrt(q_hk / ws.sum(-1))
    return dict(fe=fe, se_fe=np.sqrt(1 / S1), Q=Q, C=C, tau2=tau2, I2=I2, re=re, se_re=se_re, se_hk=se_hk)


def egger(y, se):
    """Egger 检验：OLS 回归 y/se = b0 + b1·(1/se)；b0 为不对称性，b1 即 PET 估计（se→0 处的效应）。"""
    zz, prec = y / se, 1 / se
    X = np.column_stack([np.ones_like(prec), prec])
    beta, *_ = np.linalg.lstsq(X, zz, rcond=None)
    res = zz - X @ beta
    k = len(y)
    s2 = res @ res / (k - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    t0 = beta[0] / math.sqrt(cov[0, 0])
    return beta[0], 2 * stats.t.sf(abs(t0), k - 2), beta[1], math.sqrt(cov[1, 1])


def peese(y, se):
    """PEESE：加权最小二乘 y = b0 + b1·se²（权重 1/se²），截距 b0 为 se→0 处的效应。"""
    X = np.column_stack([np.ones_like(se), se ** 2]) / se[:, None]
    beta, *_ = np.linalg.lstsq(X, y / se, rcond=None)
    return beta[0]


def trim_fill(y, se, iters=30):
    """Duval & Tweedie（2000）修剪填补，L0 估计量，假设缺失的研究在左侧；中心用固定效应估计。"""
    v = se ** 2
    k = len(y)
    order = np.argsort(y)
    L0 = 0
    for _ in range(iters):
        keep = order[: k - L0]
        c = (y[keep] / v[keep]).sum() / (1 / v[keep]).sum()
        d = y - c
        r = stats.rankdata(np.abs(d))
        Tn = r[d > 0].sum()
        new = max(0, int(round((4 * Tn - k * (k + 1)) / (2 * k - 1))))
        new = min(new, k - 2)
        if new == L0:
            break
        L0 = new
    keep = order[: k - L0]
    c = (y[keep] / v[keep]).sum() / (1 / v[keep]).sum()
    yf = np.concatenate([y, 2 * c - y[order[k - L0:]]])
    vf = np.concatenate([v, v[order[k - L0:]]])
    out = meta_fe_dl(yf, vf)
    return L0, out["fe"], out["re"]


# ================================================================= [1]
print("[1] ADEMP 一例：夏普比率的 95% 区间（月度收益，T = 60，单位方差的 t_ν 噪声，n_sim = 4000）")
print("    方法 A：Lo（2002）iid 正态 SE = √((1+SR²/2)/T)；方法 B：偏度 / 峰度修正 SE = √((1−γ₃SR+(γ₄−1)SR²/4)/T)")
print("      ν    真实SR   偏差(MCSE)        EmpSE(MCSE)       平均SE_A  平均SE_B   覆盖率A(MCSE)     覆盖率B(MCSE)")
rng = np.random.default_rng(13)
T, NS = 60, 4000
for nu in [np.inf, 8, 5, 3]:
    for sr in [0.0, 0.5]:
        r = sr + t_unitvar(rng, nu, (NS, T))
        m, s = r.mean(1), r.std(1, ddof=1)
        h = m / s
        c = r - m[:, None]
        m2 = (c ** 2).mean(1)
        g3 = (c ** 3).mean(1) / m2 ** 1.5
        g4 = (c ** 4).mean(1) / m2 ** 2
        seA = np.sqrt((1 + h ** 2 / 2) / T)
        seB = np.sqrt(np.maximum(1 - g3 * h + (g4 - 1) / 4 * h ** 2, 1e-12) / T)
        cA = (np.abs(h - sr) <= Z975 * seA).mean()
        cB = (np.abs(h - sr) <= Z975 * seB).mean()
        print(f"    {('∞' if np.isinf(nu) else int(nu)):>3}    {sr:.1f}     {h.mean() - sr:+.4f}({mcse_bias(h):.4f})   "
              f"{h.std(ddof=1):.4f}({mcse_empse(h):.4f})   {seA.mean():.4f}    {seB.mean():.4f}    "
              f"{cA:.4f}({mcse_prop(cA, NS):.4f})   {cB:.4f}({mcse_prop(cB, NS):.4f})")
print("    手算 1：1000 次中覆盖 932 次 → MCSE = √(0.932×0.068/1000) = %.5f；区间 [%.4f, %.4f]"
      % (mcse_prop(0.932, 1000), 0.932 - Z975 * mcse_prop(0.932, 1000), 0.932 + Z975 * mcse_prop(0.932, 1000)))
for p, tgt in [(0.95, 0.005), (0.5, 0.005), (0.95, 0.002)]:
    print(f"    要让 p = {p} 时 MCSE ≤ {tgt}：n_sim ≥ p(1−p)/MCSE² = {p * (1 - p) / tgt ** 2:.0f}")

# ================================================================= [2]
print("\n[2] MCSE 公式的检验：500 个独立的「模拟研究」，每个 n_sim = 1000；数据 n = 5 个 N(0,1)，精确 t 区间")
rng = np.random.default_rng(23)
NST, NS, n = 500, 1000, 5
x = rng.standard_normal((NST, NS, n))
xb, sd = x.mean(2), x.std(2, ddof=1)
tq = stats.t.ppf(0.975, n - 1)
cov = (np.abs(xb) <= tq * sd / math.sqrt(n)).mean(1)
bias = xb.mean(1)
emp = xb.std(1, ddof=1)
print(f"    覆盖率估计：均值 {cov.mean():.4f}，标准差 {cov.std(ddof=1):.5f}；公式 √(0.95×0.05/1000) = {mcse_prop(0.95, NS):.5f}")
print(f"    偏差估计：标准差 {bias.std(ddof=1):.5f}；公式 √(Var θ̂ / n_sim) = √(0.2/1000) = {math.sqrt(0.2 / NS):.5f}")
print(f"    EmpSE 估计：标准差 {emp.std(ddof=1):.5f}；公式 EmpSE/√(2(n_sim−1)) = {math.sqrt(0.2) / math.sqrt(2 * (NS - 1)):.5f}")
inside = np.mean(np.abs(cov - 0.95) <= Z975 * np.sqrt(cov * (1 - cov) / NS))
print(f"    「估计 ± 1.96 MCSE」覆盖真值 0.95 的比例：{inside:.3f}")

# ================================================================= [3]
print("\n[3] 共同随机数：均值 vs 中位数估计 t_ν 的中心（n = 50，n_sim = 2000）；MSE 差的 MCSE，配对 vs 独立")
rng = np.random.default_rng(33)
NS, n = 2000, 50
print("      ν     MSE(均值)  MSE(中位数)  相对效率   Corr(估计)  Corr(损失)  MCSE(差)配对   MCSE(差)独立   独立要多跑几倍")
for nu in [3, 5, 30]:
    xa = rng.standard_t(nu, (NS, n))
    xb2 = rng.standard_t(nu, (NS, n))
    e1, e2 = xa.mean(1) ** 2, np.median(xa, 1) ** 2
    e2i = np.median(xb2, 1) ** 2
    d_p, d_i = e1 - e2, e1 - e2i
    mp, mi = d_p.std(ddof=1) / math.sqrt(NS), d_i.std(ddof=1) / math.sqrt(NS)
    print(f"    {nu:>3}    {e1.mean():.5f}    {e2.mean():.5f}     {e1.mean() / e2.mean():.3f}    "
          f"{np.corrcoef(xa.mean(1), np.median(xa, 1))[0, 1]:.3f}       {np.corrcoef(e1, e2)[0, 1]:.3f}      {mp:.6f}       {mi:.6f}       {(mi / mp) ** 2:.1f}")
f0 = lambda nu: math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(nu * math.pi)
for nu in [3, 4, 5, 30]:
    print(f"    渐近：ν = {nu:>2}，Var(均值)·n = {nu / (nu - 2):.3f}，Var(中位数)·n = 1/(4f(0)²) = {1 / (4 * f0(nu) ** 2):.3f}")
print(f"    正态极限：相对效率 2/π = {2 / math.pi:.4f}，Corr(均值, 中位数) → √(2/π) = {math.sqrt(2 / math.pi):.4f}")

# ================================================================= [4]
print("\n[4] 「你应该看到」的范围：k 次重新采样的 [最小, 最大]，下一位读者落在范围外的概率 = 2/(k+1)")
rng = np.random.default_rng(43)
print("      k    理论 2/(k+1)   模拟（对数正态）   理论 1/(k+1)（新值 ≥ 最好值）   模拟")
for k in [3, 6, 10, 20, 40]:
    S = rng.lognormal(0, 0.6, (40000, k + 1))
    lo, hi = S[:, :k].min(1), S[:, :k].max(1)
    out = np.mean((S[:, k] < lo) | (S[:, k] > hi))
    best = np.mean(S[:, k] >= hi)
    print(f"    {k:>3}      {2 / (k + 1):.4f}          {out:.4f}                      {1 / (k + 1):.4f}                    {best:.4f}")

# ================================================================= [5]
print("\n[5] 手算元分析：同一个手续费返还方案在 5 个地区的 A/B 测试，对 30 天交易量的提升（%）")
y = np.array([9.0, 3.0, 6.0, 14.0, 2.0])
se = np.array([3.0, 2.0, 2.5, 5.0, 1.5])
v = se ** 2
o = meta_fe_dl(y, v)
k = len(y)
w = 1 / v
print(f"    权重 w = 1/se² = {np.round(w, 4)}，Σw = {w.sum():.4f}")
print(f"    固定效应 θ̂_FE = {o['fe']:.4f}，SE = {o['se_fe']:.4f}，95% 区间 [{o['fe'] - Z975 * o['se_fe']:.3f}, {o['fe'] + Z975 * o['se_fe']:.3f}]")
print(f"    Q = {o['Q']:.4f}（df = {k - 1}，p = {stats.chi2.sf(o['Q'], k - 1):.4f}），C = Σw − Σw²/Σw = {o['C']:.4f}")
print(f"    DL：τ̂² = {o['tau2']:.4f}（τ̂ = {math.sqrt(o['tau2']):.4f}），I² = {o['I2']:.4f}，H² = Q/(k−1) = {o['Q'] / (k - 1):.4f}")
ws = 1 / (v + o["tau2"])
print(f"    随机效应权重 = {np.round(ws, 4)}（相对：{np.round(ws / ws.sum(), 3)}，固定效应相对：{np.round(w / w.sum(), 3)}）")
print(f"    θ̂_RE = {o['re']:.4f}，SE = {o['se_re']:.4f}，Wald 区间 [{o['re'] - Z975 * o['se_re']:.3f}, {o['re'] + Z975 * o['se_re']:.3f}]")
t4 = stats.t.ppf(0.975, k - 1)
print(f"    HKSJ：SE = {o['se_hk']:.4f}，t_4 = {t4:.4f}，区间 [{o['re'] - t4 * o['se_hk']:.3f}, {o['re'] + t4 * o['se_hk']:.3f}]")
t3 = stats.t.ppf(0.975, k - 2)
hw = t3 * math.sqrt(o["tau2"] + o["se_re"] ** 2)
print(f"    预测区间：θ̂_RE ± t_3·√(τ̂²+SE²)，t_3 = {t3:.4f} → [{o['re'] - hw:.3f}, {o['re'] + hw:.3f}]")


def negll(t2, reml):
    ww = 1 / (v + t2)
    mu = (ww * y).sum() / ww.sum()
    val = 0.5 * (np.log(v + t2).sum() + (ww * (y - mu) ** 2).sum())
    return val + (0.5 * math.log(ww.sum()) if reml else 0)


ml = optimize.minimize_scalar(lambda t: negll(t, False), bounds=(0, 200), method="bounded", options={"xatol": 1e-10}).x
rm = optimize.minimize_scalar(lambda t: negll(t, True), bounds=(0, 200), method="bounded", options={"xatol": 1e-10}).x
print(f"    同一数据：τ̂²_ML = {ml:.4f}，τ̂²_REML = {rm:.4f}，τ̂²_DL = {o['tau2']:.4f}（REML 即 G01 的单因素随机效应模型，σ_j 已知）")
mu_reml = ((y / (v + rm)).sum() / (1 / (v + rm)).sum())
print(f"    REML 下 θ̂ = {mu_reml:.4f}；BLUP（各地区真实效应的收缩估计）= {np.round(mu_reml + rm / (rm + v) * (y - mu_reml), 3)}")


def fixed_point(reml):          # 对照：令似然导数为 0 的不动点迭代
    t2 = o["tau2"]
    for _ in range(500):
        ww = 1 / (v + t2)
        mu = (ww * y).sum() / ww.sum()
        t2 = max(0.0, (ww ** 2 * ((y - mu) ** 2 - v)).sum() / (ww ** 2).sum() + (1 / ww.sum() if reml else 0))
    return t2


lr = stats.linregress(1 / se, y / se)
b0, p0, pet, pse = egger(y, se)
print(f"    对照：不动点迭代 τ̂²_ML = {fixed_point(False):.4f}，τ̂²_REML = {fixed_point(True):.4f}；"
      f"Egger 截距 {b0:.4f}（SE {math.sqrt(((y / se - b0 - pet / se) ** 2).sum() / 3 * (1 / 5 + (1 / se).mean() ** 2 / ((1 / se - (1 / se).mean()) ** 2).sum())):.4f}）"
      f" vs scipy.linregress {lr.intercept:.4f}（SE {lr.intercept_stderr:.4f}），PET {pet:.4f} vs {lr.slope:.4f}")

# ================================================================= [6]
print("\n[6] 模拟研究：随机效应总效应 95% 区间的覆盖率（n_sim = 4000；研究 SE ~ U(0.1, 0.5)；θ = 0）")
rng = np.random.default_rng(63)
NS = 4000
print("    τ²/0.3²    k     FE-z      DL-z      HKSJ      预测区间（新研究的真实效应）   [MCSE ≤ 0.008]")
for ratio in [0.0, 0.5, 2.0]:
    for k in [3, 5, 10, 20, 40]:
        se = rng.uniform(0.1, 0.5, (NS, k))
        v = se ** 2
        tau2 = ratio * (0.3 ** 2)
        th = math.sqrt(tau2) * rng.standard_normal((NS, k))
        y = th + se * rng.standard_normal((NS, k))
        o = meta_fe_dl(y, v)
        c_fe = np.mean(np.abs(o["fe"]) <= Z975 * o["se_fe"])
        c_dl = np.mean(np.abs(o["re"]) <= Z975 * o["se_re"])
        c_hk = np.mean(np.abs(o["re"]) <= stats.t.ppf(0.975, k - 1) * o["se_hk"])
        if k >= 3:
            thn = math.sqrt(tau2) * rng.standard_normal(NS)
            hw = stats.t.ppf(0.975, k - 2) * np.sqrt(o["tau2"] + o["se_re"] ** 2)
            c_pi = np.mean(np.abs(thn - o["re"]) <= hw)
        print(f"     {ratio:.1f}      {k:>3}    {c_fe:.3f}     {c_dl:.3f}     {c_hk:.3f}     {c_pi:.3f}")

# ================================================================= [7]
print("\n[7] 发表偏倚：真实效应 θ = 0（τ = 0），研究 SE ~ U(0.05, 0.5)；z > 1.96 必发表，否则以概率 π 发表；每次 30 篇")
rng = np.random.default_rng(73)


def published(rng, k, theta, tau, pi_pub):
    ys, ss = [], []
    while len(ys) < k:
        s = rng.uniform(0.05, 0.5)
        yy = theta + tau * rng.standard_normal() + s * rng.standard_normal()
        if yy / s > Z975 or rng.random() < pi_pub:
            ys.append(yy)
            ss.append(s)
    return np.array(ys), np.array(ss)


print("      π     朴素 RE    PET      修剪填补(RE)  平均 L0   Egger 拒绝率(5%)   全部研究(含未发表)RE")
for pi_pub in [1.0, 0.5, 0.2, 0.05]:
    res = []
    for rep in range(300):
        yy, ss = published(rng, 30, 0.0, 0.0, pi_pub)
        o = meta_fe_dl(yy, ss ** 2)
        b0, p0, pet, _ = egger(yy, ss)
        L0, tf_fe, tf_re = trim_fill(yy, ss)
        res.append([o["re"], pet, tf_re, L0, p0 < 0.05])
    res = np.array(res, float)
    print(f"    {pi_pub:4.2f}    {res[:, 0].mean():.4f}   {res[:, 1].mean():+.4f}   {res[:, 2].mean():.4f}        "
          f"{res[:, 3].mean():5.2f}     {res[:, 4].mean():.3f}               0（无偏，按构造）")

# ================================================================= [8]
print("\n[8] p-hacking：零假设为真；m 个分叉（检验统计量两两相关 ρ），顺序尝试、一显著就停（双侧 α = 0.05）")
rng = np.random.default_rng(83)
NS = 200000


def hack(rng, m, rho, d=0.0):
    z0 = rng.standard_normal((NS, 1))
    Z = d + math.sqrt(rho) * z0 + math.sqrt(1 - rho) * rng.standard_normal((NS, m))
    P = 2 * stats.norm.sf(np.abs(Z))
    sig = P < 0.05
    first = np.where(sig.any(1), sig.argmax(1), m - 1)
    return P[np.arange(NS), first]


print("      m     ρ     假阳性率   理论 1−0.95^m（ρ=0）   显著 p 中 (0.04,0.05] 的比例   (0,0.01] 的比例")
for m, rho in [(1, 0), (5, 0), (5, 0.8), (20, 0), (20, 0.8), (20, 0.95)]:
    p = hack(rng, m, rho)
    s = p[p < 0.05]
    print(f"    {m:>3}   {rho:.2f}    {np.mean(p < 0.05):.4f}       {1 - 0.95 ** m:.4f}                {np.mean(s > 0.04):.3f}                      {np.mean(s <= 0.01):.3f}")
p = hack(rng, 1, 0, d=2.5)
s = p[p < 0.05]
print(f"    真实效应（z 的均值 2.5，不 hack）：功效 {np.mean(p < 0.05):.3f}，显著 p 中 (0.04,0.05] {np.mean(s > 0.04):.3f}，(0,0.01] {np.mean(s <= 0.01):.3f}")
# 可选停止：每 10 个观测看一次，n 从 20 到 200
X = rng.standard_normal((40000, 200))
cs = np.cumsum(X, 1)
looks = np.arange(20, 201, 10)
Zl = cs[:, looks - 1] / np.sqrt(looks)
print(f"    可选停止（n = 20, 30, …, 200 共 {len(looks)} 次查看，已知 σ 的 z 检验）：假阳性率 {np.mean((np.abs(Zl) > Z975).any(1)):.4f}")

# ================================================================= [9]
print("\n[9] 多分析师：同一份日度数据，36 条「合理」的分析流程估计同一个信号的预测系数（bp / 1 个标准差信号）")


def make_data(rng, n):
    s = rng.standard_normal(n)
    mkt = 0.6 * s + 0.8 * rng.standard_normal(n)              # 市场收益与信号相关
    beta = np.where(np.arange(n) < n // 2, 8.0, 3.0)          # 体制变化：前半段信号更有效
    eps = 40 * rng.standard_t(3, n) / math.sqrt(3)            # 厚尾噪声（日收益 bp 量级）
    r = beta * s + 15 * mkt + eps
    return s, mkt, r


def pipelines(s, mkt, r):
    n = len(r)
    out = []
    for win in ["全部", "后半", "前半"]:
        idx = np.arange(n) if win == "全部" else (np.arange(n // 2, n) if win == "后半" else np.arange(n // 2))
        for ctrl in [False, True]:
            for outl in ["无", "缩尾1%", "剔除|z|>4"]:
                for wt in ["OLS", "WLS"]:
                    ss, mm, rr = s[idx], mkt[idx], r[idx].copy()
                    keep = np.ones(len(rr), bool)
                    if outl == "缩尾1%":
                        lo, hi = np.quantile(rr, [0.01, 0.99])
                        rr = np.clip(rr, lo, hi)
                    elif outl == "剔除|z|>4":
                        zz = (rr - np.median(rr)) / (1.4826 * np.median(np.abs(rr - np.median(rr))))
                        keep = np.abs(zz) <= 4
                    X = np.column_stack([np.ones(keep.sum()), ss[keep]] + ([mm[keep]] if ctrl else []))
                    yy = rr[keep]
                    ww = np.ones(keep.sum()) if wt == "OLS" else 1 / (1 + ss[keep] ** 2)
                    Xw = X * np.sqrt(ww)[:, None]
                    yw = yy * np.sqrt(ww)
                    b, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
                    e = yw - Xw @ b
                    s2 = e @ e / (len(yw) - X.shape[1])
                    out.append((b[1], math.sqrt(s2 * np.linalg.inv(Xw.T @ Xw)[1, 1])))
    return np.array(out)


rng = np.random.default_rng(93)
est = pipelines(*make_data(rng, 2000))
print(f"    n = 2000：36 个估计的范围 [{est[:, 0].min():.2f}, {est[:, 0].max():.2f}]，中位数 {np.median(est[:, 0]):.2f}；"
      f"平均 SE {est[:, 1].mean():.2f}，跨流程标准差（非标准误差）{est[:, 0].std(ddof=1):.2f}")
print(f"    其中显著（|t| > 1.96）的流程 {np.mean(np.abs(est[:, 0] / est[:, 1]) > Z975) * 36:.0f} / 36")
print("        n      平均 SE   非标准误差   比值（20 个数据集平均）")
for n in [500, 1000, 2000, 5000, 20000]:
    a = np.array([[pp[:, 1].mean(), pp[:, 0].std(ddof=1)] for pp in (pipelines(*make_data(rng, n)) for _ in range(20))])
    print(f"    {n:>6}     {a[:, 0].mean():6.2f}     {a[:, 1].mean():6.2f}       {a[:, 1].mean() / a[:, 0].mean():.2f}")

# ================================================================= [10]
print("\n[10] 组合：20 篇已发表回测的同一个因子（年化夏普）。真实 θ = 0.3，τ = 0.2；回测 Y ~ U(2, 8) 年，se = 1/√Y")
print("     每篇在 N 个规格（误差两两相关 0.5）中报告最好的一个；t > 2 才发表。300 次元分析")


def emax(N, reps=200000, seed=7):
    g = np.random.default_rng(seed)
    return g.standard_normal((reps, N)).max(1).mean()


def factor_meta(rng, N, thr, theta=0.3, tau=0.2, rho_s=0.5, overlap=0.0, k=20):
    """overlap = a：所有回测截止于同一天，研究 i 用最近 Y_i 年（嵌套时间窗）。
    e_i = √a·B(Y_i)/Y_i + √(1−a)·s_i·(规格选择后的误差)，B 为从截止日往回走的布朗运动，
    于是 Var(e_i) = s_i²，Cov(e_i, e_j) = a·min(s_i², s_j²)。"""
    ys, ss = [], []
    path = np.cumsum(rng.standard_normal(800) * 0.1) if overlap > 0 else None   # 步长 0.01 年
    while len(ys) < k:
        Y = rng.uniform(2, 8)
        s = 1 / math.sqrt(Y)
        th = theta + tau * rng.standard_normal()
        spec = math.sqrt(rho_s) * rng.standard_normal() + math.sqrt(1 - rho_s) * rng.standard_normal(N)
        own = s * (spec.max() if N > 1 else spec[0])
        e = own if path is None else math.sqrt(overlap) * path[int(round(Y * 100)) - 1] / Y + math.sqrt(1 - overlap) * own
        yy = th + e
        if thr is None or yy / s > thr:
            ys.append(yy)
            ss.append(s)
    return np.array(ys), np.array(ss)


rng = np.random.default_rng(103)
gap = 0.0
print("      N    门槛    朴素RE(覆盖)      PET(覆盖)         PEESE    紧缩RE(覆盖)      [估计 MCSE ≤ 0.02]")
for N, thr in [(1, None), (1, 2.0), (20, None), (20, 2.0), (20, 3.0)]:
    em = math.sqrt(0.5) * emax(N) if N > 1 else 0.0
    R = []
    for rep in range(300):
        yy, ss = factor_meta(rng, N, thr)
        o = meta_fe_dl(yy, ss ** 2)
        b0, p0, pet, pse = egger(yy, ss)
        yd = yy - ss * em                                         # 按 E[max] 紧缩（B18 的思路）
        od = meta_fe_dl(yd, ss ** 2)
        _, _, petd, _ = egger(yd, ss)
        gap = max(gap, abs(petd - pet))
        tq = stats.t.ppf(0.975, len(yy) - 2)
        R.append([o["re"], abs(o["re"] - 0.3) <= Z975 * o["se_re"], pet, abs(pet - 0.3) <= tq * pse, peese(yy, ss),
                  od["re"], abs(od["re"] - 0.3) <= Z975 * od["se_re"]])
    R = np.array(R, float)
    lab = "无" if thr is None else f"t>{thr:.0f}"
    print(f"    {N:>3}    {lab:<4}  " + "  ".join(f"{R[:, j].mean():.3f}({R[:, j + 1].mean():.2f})    " for j in [0, 2])
          + f"  {R[:, 4].mean():.3f}    {R[:, 5].mean():.3f}({R[:, 6].mean():.2f})")
print(f"    紧缩只改变 z = y/s 对 1/s 回归的截距（s 的系数），PET（斜率）不变：紧缩前后 PET 的最大差 {gap:.1e}")
print(f"    E[max of 20 个相关 0.5 的标准正态] = √0.5·E[max of 20 iid] = {math.sqrt(0.5) * emax(20):.4f}")
A_OV = 0.6
Yp = np.random.default_rng(1).uniform(2, 8, (2, 200000))
print(f"    样本重叠：嵌套时间窗，a = {A_OV}（研究间误差平均相关 {A_OV * np.mean(np.sqrt(Yp.min(0) / Yp.max(0))):.2f}），"
      "紧缩常数 m_N = √((1−a)·0.5)·E[max]；300 次")
print("      N    门槛    朴素RE(覆盖)     PET(覆盖)       Egger 拒绝率   紧缩RE(覆盖)")
for N, thr in [(1, None), (20, None), (20, 2.0)]:
    em = math.sqrt((1 - A_OV) * 0.5) * emax(N) if N > 1 else 0.0
    R = []
    for rep in range(300):
        yy, ss = factor_meta(rng, N, thr, overlap=A_OV)
        o = meta_fe_dl(yy, ss ** 2)
        b0, p0, pet, pse = egger(yy, ss)
        od = meta_fe_dl(yy - ss * em, ss ** 2)
        tq = stats.t.ppf(0.975, len(yy) - 2)
        R.append([o["re"], abs(o["re"] - 0.3) <= Z975 * o["se_re"], pet, abs(pet - 0.3) <= tq * pse, p0 < 0.05,
                  od["re"], abs(od["re"] - 0.3) <= Z975 * od["se_re"]])
    R = np.array(R, float)
    lab = "无" if thr is None else f"t>{thr:.0f}"
    print(f"    {N:>3}    {lab:<4}  {R[:, 0].mean():.3f}({R[:, 1].mean():.2f})    {R[:, 2].mean():.3f}({R[:, 3].mean():.2f})"
          f"      {R[:, 4].mean():.3f}        {R[:, 5].mean():.3f}({R[:, 6].mean():.2f})")

# ================================================================= [11]
print("\n[11] 可重复性：种子、并行流与浮点求和顺序")
a = np.random.default_rng(2024).standard_normal(3)
b = np.random.default_rng(2024).standard_normal(3)
print(f"    同一种子两次：{np.round(a, 6)} == {np.round(b, 6)} → {np.array_equal(a, b)}")
kids = np.random.SeedSequence(2024).spawn(3)
print("    SeedSequence.spawn 给 3 个并行任务的独立流（首个数）：" + "，".join(f"{np.random.default_rng(s).random():.6f}" for s in kids))
xs = np.random.default_rng(5).standard_normal(1_000_000) * 1e3
s1, s2, s3 = float(np.sum(xs)), float(np.sum(np.sort(xs))), math.fsum(xs.tolist())
print(f"    同样 100 万个数，np.sum（成对求和）{s1!r}，先排序再求和 {s2!r}，math.fsum（精确舍入）{s3!r}")
print(f"    差异 {abs(s1 - s3):.2e}、{abs(s2 - s3):.2e}")
print(f"    numpy {np.__version__}")
