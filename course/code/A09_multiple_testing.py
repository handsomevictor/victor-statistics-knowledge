"""A09 多重检验与常见陷阱 —— Bonferroni、Holm、BH（FDR）、可选停止、回测选择偏差、赢家诅咒、辛普森悖论。
运行：python A09_multiple_testing.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats, integrate

rng = np.random.default_rng(9)


def bh(p, q):
    """Benjamini–Hochberg：返回被拒绝的布尔数组。"""
    m = len(p)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    return rej


def holm(p, a):
    m = len(p)
    order = np.argsort(p)
    rej = np.zeros(m, bool)
    for i, j in enumerate(order):
        if p[j] > a / (m - i):
            break
        rej[j] = True
    return rej


def tstats(sr_ann, years, m):
    """m 个策略、每个 years 年日收益的 t 统计量；t = SR̂·√years 的精确抽样：用均值与方差的充分统计量。"""
    n = int(252 * years)
    mu = np.asarray(sr_ann) / np.sqrt(252)
    xbar = mu + rng.standard_normal(m) / np.sqrt(n)
    s = np.sqrt(rng.chisquare(n - 1, m) / (n - 1))
    return xbar / (s / np.sqrt(n)), n


# ---------- 1. 1000 个毫无优势的策略 ----------
t, n = tstats(np.zeros(1000), 3, 1000)
p = 2 * stats.t.sf(np.abs(t), n - 1)
print(f"[1] 1000 个真实 SR = 0 的策略（3 年）：p<0.05 的有 {np.sum(p < 0.05)} 个；"
      f"Bonferroni 拒绝 {np.sum(p < 0.05 / 1000)} 个；BH(q=0.05) 拒绝 {bh(p, 0.05).sum()} 个；最大年化 SR̂ = {t.max() / np.sqrt(3):.2f}")

# ---------- 2. 混合：900 个无效 + 100 个 SR = 1，5 年；重复 300 次 ----------
m, m1, reps = 1000, 100, 300
truth = np.r_[np.zeros(m - m1), np.ones(m1)].astype(bool)
res = {k: [] for k in ["不校正", "Bonferroni", "Holm", "BH"]}
for _ in range(reps):
    t, n = tstats(np.where(truth, 1.0, 0.0), 5, m)
    p = 2 * stats.t.sf(np.abs(t), n - 1)
    for k, rej in [("不校正", p < 0.05), ("Bonferroni", p < 0.05 / m), ("Holm", holm(p, 0.05)), ("BH", bh(p, 0.05))]:
        V, R = np.sum(rej & ~truth), rej.sum()
        res[k].append((V > 0, V / max(R, 1), np.sum(rej & truth) / m1))
print(f"[2] {m - m1} 个无效 + {m1} 个 SR=1 的策略（5 年），{reps} 次重复的平均：")
for k, v in res.items():
    v = np.array(v)
    print(f"    {k:<10} FWER {v[:, 0].mean():.3f}   FDR {v[:, 1].mean():.3f}   功效 {v[:, 2].mean():.3f}")

# ---------- 3. 可选停止：每天看一次 p 值，一旦 < 0.05 就宣布成功 ----------
reps, days = 20_000, 252
x = rng.standard_normal((reps, days))
cs = np.cumsum(x, axis=1)
z = cs / np.sqrt(np.arange(1, days + 1))
for start in [1, 20]:
    hit = np.any(np.abs(z[:, start - 1:]) > 1.96, axis=1).mean()
    print(f"[3] 零假设下每天检验（从第 {start:>2} 天起看，共 252 天）：至少一次 p<0.05 的概率 = {hit:.3f}")

# ---------- 4. 回测 N 个策略取最好：最大夏普的期望 ----------
years = 3
for N in [1, 10, 100, 1000]:
    t, n = tstats(np.zeros((2000, N)).ravel(), years, 2000 * N)
    best = (t.reshape(2000, N) / np.sqrt(years)).max(axis=1)
    e_max = integrate.quad(lambda x: x * N * stats.norm.pdf(x) * stats.norm.cdf(x) ** (N - 1), -10, 10)[0]
    print(f"[4] N = {N:>4} 个无效策略取最大：E[max SR̂] 模拟 {best.mean():.3f}   理论 E[max Z]/√年数 = {e_max / np.sqrt(years):.3f}")

# ---------- 5. 赢家诅咒：样本内最好的 50 个策略，样本外表现 ----------
m = 1000
true_sr = rng.normal(0, 0.3, m)                      # 真实夏普：多数接近 0
t_in, _ = tstats(true_sr, 3, m)
t_out, _ = tstats(true_sr, 3, m)
sr_in, sr_out = t_in / np.sqrt(3), t_out / np.sqrt(3)
top = np.argsort(sr_in)[-50:]
shrink = 0.3**2 / (0.3**2 + 1 / 3)                    # 正态–正态收缩系数 τ²/(τ² + 1/T)
print(f"[5] 样本内前 50 名：样本内 SR̂ 均值 {sr_in[top].mean():.2f}   样本外 {sr_out[top].mean():.2f}   "
      f"真实 SR 均值 {true_sr[top].mean():.2f}   收缩预测 {shrink * sr_in[top].mean():.2f}")

# ---------- 6. 辛普森悖论：分组内负相关，合并后正相关 ----------
k, n = 3, 200
g = np.repeat(np.arange(k), n)
centers = np.array([0.0, 2.0, 4.0])
x = centers[g] + rng.standard_normal(k * n)
y = 1.5 * centers[g] - 0.8 * (x - centers[g]) + 0.5 * rng.standard_normal(k * n)
pooled = np.polyfit(x, y, 1)[0]
X = np.c_[x, np.eye(k)[g]]                           # 组固定效应
within = np.linalg.lstsq(X, y, rcond=None)[0][0]
print(f"[6] 辛普森悖论：合并斜率 {pooled:+.3f}   组内（固定效应）斜率 {within:+.3f}（真值 −0.8）")

# ---------- 7. Holm 一致地优于 Bonferroni ----------
p = np.sort(rng.uniform(0, 0.02, 20))
print(f"[7] 20 个 p 值（均匀于 [0, 0.02]）：Bonferroni 拒绝 {np.sum(p < 0.05 / 20)}，Holm 拒绝 {holm(p, 0.05).sum()}，BH 拒绝 {bh(p, 0.05).sum()}")
