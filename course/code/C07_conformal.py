"""C07 共形预测：分裂共形、覆盖率的分布、CQR、分类预测集、协变量漂移与加权共形、时间序列的自适应共形（ACI）。

只用 numpy / scipy / sklearn。
"""
import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

rng = np.random.default_rng(7)
np.set_printoptions(precision=4, suppress=True)

def conf_q(scores, alpha):
    """分裂共形的分位数：第 k = ceil((n+1)(1-α)) 小的分数（k>n 时为 +∞）。"""
    n = len(scores); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(scores)[k - 1]

def gen(n, rng, shift=0.0):
    x = rng.uniform(-3, 3, n) + shift
    sd = 0.2 + 0.6 * np.abs(x) / 3            # 异方差：两端噪声大
    y = np.sin(1.5 * x) + 0.3 * x + sd * rng.standard_normal(n)
    return x, y, sd

# ---------------------------------------------------------------
print("[1] 手算：9 个校准残差，α = 0.2")
s = np.array([0.31, 0.08, 0.52, 0.15, 0.90, 0.44, 0.27, 0.61, 0.19])
k = int(np.ceil((9 + 1) * 0.8))
print(f"    排序：{np.sort(s)}；k = ceil(10×0.8) = {k}；q̂ = 第 {k} 小 = {conf_q(s, 0.2)}")
print(f"    对比：np.quantile(s, 0.8)（线性插值、不做 n+1 修正）= {np.quantile(s, 0.8):.3f}，比 q̂ 小")
print(f"    α = 0.1 时 k = ceil(10×0.9) = 9：q̂ = 最大值 {conf_q(s, 0.1)}；α = 0.05 时 k = 10 > 9：q̂ = {conf_q(s, 0.05)}（校准集太小）")

# ---------------------------------------------------------------
print("\n[2] 分裂共形的覆盖率（回归，多项式岭回归，α = 0.1）")
model = make_pipeline(PolynomialFeatures(5), Ridge(alpha=1.0))
xtr, ytr, _ = gen(500, rng); model.fit(xtr[:, None], ytr)
alpha = 0.1
for n_cal in [19, 50, 200, 1000]:
    covs = []
    for r in range(2000):
        xc, yc, _ = gen(n_cal, rng); xt, yt, _ = gen(500, rng)
        q = conf_q(np.abs(yc - model.predict(xc[:, None])), alpha)
        covs.append(np.mean(np.abs(yt - model.predict(xt[:, None])) <= q))
    covs = np.array(covs); kk = int(np.ceil((n_cal + 1) * (1 - alpha)))
    a_, b_ = kk, n_cal + 1 - kk
    print(f"    n_cal={n_cal:>4}：平均覆盖 {covs.mean():.4f}（理论 k/(n+1) = {kk / (n_cal + 1):.4f}），"
          f"覆盖率标准差 {covs.std():.4f}（Beta({a_},{b_}) 理论 {stats.beta.std(a_, b_):.4f}），"
          f"加上 500 个测试点的二项噪声后 {np.sqrt(stats.beta.var(a_, b_) + 0.09 / 500):.4f}，覆盖 < 0.85 的比例 {np.mean(covs < 0.85):.3f}")
print(f"    n_cal 达到多少才保证 P(覆盖 ≥ 0.88) ≥ 0.95？")
for n_cal in [100, 300, 600, 1000, 2000]:
    kk = int(np.ceil((n_cal + 1) * (1 - alpha)))
    print(f"      n={n_cal:>4}：P(覆盖 ≥ 0.88) = {stats.beta.sf(0.88, kk, n_cal + 1 - kk):.3f}")

# ---------------------------------------------------------------
print("\n[3] 异方差：常数宽度 vs 归一化残差 vs CQR（n_tr = 1000, n_cal = 1000）")
xtr, ytr, _ = gen(1000, rng); xc, yc, _ = gen(1000, rng); xt, yt, sdt = gen(5000, rng)
Xtr, Xc, Xt = xtr[:, None], xc[:, None], xt[:, None]
mu = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0).fit(Xtr, ytr)
# 归一化：再拟合 |残差| 的模型 σ̂(x)
res_tr = np.abs(ytr - mu.predict(Xtr))
sg = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0).fit(Xtr, res_tr)
lo_m = GradientBoostingRegressor(loss="quantile", alpha=alpha / 2, n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0).fit(Xtr, ytr)
hi_m = GradientBoostingRegressor(loss="quantile", alpha=1 - alpha / 2, n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0).fit(Xtr, ytr)
q_abs = conf_q(np.abs(yc - mu.predict(Xc)), alpha)
sc_c = np.maximum(sg.predict(Xc), 0.05); q_nrm = conf_q(np.abs(yc - mu.predict(Xc)) / sc_c, alpha)
e_c = np.maximum(lo_m.predict(Xc) - yc, yc - hi_m.predict(Xc)); q_cqr = conf_q(e_c, alpha)
mt = mu.predict(Xt); st = np.maximum(sg.predict(Xt), 0.05)
ints = {
    "常数宽度（绝对残差）": (mt - q_abs, mt + q_abs),
    "归一化残差": (mt - q_nrm * st, mt + q_nrm * st),
    "CQR": (lo_m.predict(Xt) - q_cqr, hi_m.predict(Xt) + q_cqr),
    "未校准的分位数回归": (lo_m.predict(Xt), hi_m.predict(Xt)),
}
bins = [(-3, -2), (-1, 1), (2, 3)]
print(f"    共形分位数：绝对残差 q̂={q_abs:.3f}；归一化 q̂={q_nrm:.3f}；CQR 修正 q̂={q_cqr:+.3f}")
print("    方法                     总覆盖   平均宽度   x∈[-3,-2]  x∈[-1,1]  x∈[2,3]")
for k_, (lo, hi) in ints.items():
    cov = (yt >= lo) & (yt <= hi); w = hi - lo
    bc = [cov[(xt >= a) & (xt <= b)].mean() for a, b in bins]
    print(f"    {k_:<20} {cov.mean():.3f}   {w.mean():.3f}     {bc[0]:.3f}     {bc[1]:.3f}    {bc[2]:.3f}")
ideal = 2 * stats.norm.ppf(1 - alpha / 2) * sdt
print(f"    （理想的条件区间平均宽度 = {ideal.mean():.3f}）")

# ---------------------------------------------------------------
print("\n[4] 分类：LAC（1 − p̂_y）与 APS 预测集，α = 0.1")
def gen_cls(n, rng):
    y = rng.integers(0, 3, n)
    centers = np.array([[0, 0], [1.6, 0.4], [0.8, 1.6]])
    X = centers[y] + rng.standard_normal((n, 2)) * np.array([0.9, 0.9])
    return X, y
Xtr, ytr = gen_cls(2000, rng); Xc, yc = gen_cls(1000, rng); Xt, yt = gen_cls(5000, rng)
clf = LogisticRegression().fit(Xtr, ytr)
Pc, Pt = clf.predict_proba(Xc), clf.predict_proba(Xt)
print(f"    分类器的测试准确率 {np.mean(Pt.argmax(1) == yt):.3f}")
q_lac = conf_q(1 - Pc[np.arange(len(yc)), yc], alpha)
S_lac = Pt >= 1 - q_lac
def aps_score(P, y, U):
    o = np.argsort(-P, axis=1); Ps = np.take_along_axis(P, o, 1); cs = np.cumsum(Ps, 1)
    r = np.argmax(o == y[:, None], axis=1)
    return cs[np.arange(len(y)), r] - U * Ps[np.arange(len(y)), r]
Uc = rng.uniform(size=len(yc)); q_aps = conf_q(aps_score(Pc, yc, Uc), alpha)
Ut = rng.uniform(size=len(yt))
S_aps = np.zeros_like(Pt, dtype=bool)
for c in range(3):
    S_aps[:, c] = aps_score(Pt, np.full(len(yt), c), Ut) <= q_aps
for nm, S in [("LAC", S_lac), ("APS", S_aps)]:
    cov = S[np.arange(len(yt)), yt]; sz = S.sum(1)
    print(f"    {nm}：覆盖 {cov.mean():.3f}，平均集合大小 {sz.mean():.3f}，大小分布 {[float(round(np.mean(sz == j), 3)) for j in range(4)]}，"
          f"各类覆盖 {[float(round(cov[yt == c].mean(), 3)) for c in range(3)]}")
# 按「难易」分组的条件覆盖：最大概率 < 0.6 的样本
hard = Pt.max(1) < 0.6
for nm, S in [("LAC", S_lac), ("APS", S_aps)]:
    cov = S[np.arange(len(yt)), yt]
    print(f"    {nm}：困难样本（max p̂ < 0.6，占 {hard.mean():.2f}）覆盖 {cov[hard].mean():.3f}，容易样本覆盖 {cov[~hard].mean():.3f}")

# ---------------------------------------------------------------
print("\n[5] 协变量漂移：校准集 x ~ U(-3,3)，测试集 x ~ N(2, 0.6²)（截断到 [-3,3]），集中在噪声大的右端")
def wq(scores, w_cal, w_test, alpha):
    """加权共形分位数（Tibshirani et al. 2019）：校准点权重 w_i、测试点权重 w_test（放在 +∞ 处）。"""
    o = np.argsort(scores); s_ = scores[o]; w_ = w_cal[o]
    p = w_ / (w_.sum() + w_test)
    cs = np.cumsum(p); idx = np.searchsorted(cs, 1 - alpha)
    return np.inf if idx >= len(s_) else s_[idx]
lr = lambda x: stats.norm.pdf(x, 2, 0.6) / (1 / 6)          # 似然比 p_test / p_cal（截断常数不影响）
xtr, ytr, _ = gen(1000, rng)
mu = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0).fit(xtr[:, None], ytr)
covs_u, covs_w, wid_u, wid_w = [], [], [], []
for r in range(200):
    xc, yc, _ = gen(500, rng)
    xt = rng.normal(2, 0.6, 400); xt = xt[(xt > -3) & (xt < 3)][:200]
    yt = np.sin(1.5 * xt) + 0.3 * xt + (0.2 + 0.6 * np.abs(xt) / 3) * rng.standard_normal(len(xt))
    sc_ = np.abs(yc - mu.predict(xc[:, None])); rt = np.abs(yt - mu.predict(xt[:, None]))
    q_u = conf_q(sc_, alpha); covs_u.append(np.mean(rt <= q_u)); wid_u.append(2 * q_u)
    w_c = lr(xc); q_w = np.array([wq(sc_, w_c, lr(x_), alpha) for x_ in xt])
    covs_w.append(np.mean(rt <= q_w)); wid_w.append(np.mean(2 * q_w))
print(f"    普通分裂共形：平均覆盖 {np.mean(covs_u):.3f}，平均宽度 {np.mean(wid_u):.3f}")
print(f"    加权共形    ：平均覆盖 {np.mean(covs_w):.3f}，平均宽度 {np.mean(wid_w):.3f}")
w_ = lr(rng.uniform(-3, 3, 500)); print(f"    有效样本量 (Σw)²/Σw² = {w_.sum() ** 2 / (w_ ** 2).sum():.0f}（名义 500）")

# ---------------------------------------------------------------
print("\n[6] 时间序列：波动率体制变化下的自适应共形推断（ACI, Gibbs & Candès 2021）")
T = 3000
vol = np.where((np.arange(T) // 500) % 2 == 0, 1.0, 3.0)   # 每 500 天切换一次波动率
r = vol * rng.standard_normal(T)
W, gamma = 250, 0.005
cov_fix, cov_aci, wid_fix, wid_aci = [], [], [], []
a_t = alpha; a_hist = []
for t in range(W, T):
    sc_ = np.abs(r[t - W:t])                 # 预测值取 0，分数 = |r|
    q_f = conf_q(sc_, alpha)
    q_a = np.inf if a_t <= 0 else (0.0 if a_t >= 1 else conf_q(sc_, a_t))
    e_f = abs(r[t]) > q_f; e_a = abs(r[t]) > q_a
    cov_fix.append(1 - e_f); cov_aci.append(1 - e_a); wid_fix.append(2 * q_f); wid_aci.append(2 * min(q_a, 50))
    a_t = a_t + gamma * (alpha - e_a); a_hist.append(a_t)
cov_fix, cov_aci = np.array(cov_fix), np.array(cov_aci)
print(f"    固定 α（滚动 {W} 天分裂共形）：总覆盖 {cov_fix.mean():.3f}；ACI（γ={gamma}）：总覆盖 {cov_aci.mean():.3f}")
seg = lambda c, idx: [float(round(c[i:i + 100].mean(), 3)) for i in idx]   # 数组下标 i 对应第 t = i + 250 天
print(f"    高波动段（t=500,1500,2500）开始后 100 天的覆盖：固定 {seg(cov_fix, [250, 1250, 2250])}，ACI {seg(cov_aci, [250, 1250, 2250])}")
print(f"    低波动段（t=1000,2000）开始后 100 天的覆盖：  固定 {seg(cov_fix, [750, 1750])}，ACI {seg(cov_aci, [750, 1750])}")
print(f"    平均宽度：固定 {np.mean(wid_fix):.2f}，ACI {np.mean(wid_aci):.2f}")
print(f"    α_t 的范围 [{min(a_hist):.3f}, {max(a_hist):.3f}]")
print(f"    ACI 的长期保证：|平均误差 − α| ≤ (max(α₁,1−α₁)+γ)/(γT) = {(max(alpha, 1 - alpha) + gamma) / (gamma * (T - W)):.4f}；实际 |{1 - cov_aci.mean():.4f} − 0.1| = {abs(1 - cov_aci.mean() - alpha):.4f}")
