"""B18 金融中的机器学习 —— 重叠标签下随机 K 折的泄漏 vs 前推验证 / 清洗 + 禁区 K 折、
四种常见的回测泄漏（前视、全样本特征筛选、全样本标准化、幸存者偏差）、非平稳性（滚动重训、对抗验证）、
回测过拟合（参数网格的样本内 vs 样本外、CSCV 回测过拟合概率 PBO、Deflated Sharpe Ratio）。
运行：python B18_finance_ml.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据均为模拟，非真实数据。
"""
from itertools import combinations
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_predict
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(118)
sharpe = lambda r: np.sqrt(252) * r.mean() / r.std()
ic = lambda a, b: np.corrcoef(a, b)[0, 1]                                         # 信息系数：预测与实际的相关系数

# ---------- 1. 重叠标签：随机 K 折为什么会泄漏 ----------
T, h = 2000, 20
r = 0.01 * rng.normal(size=T + h)                                                 # 日收益：纯噪声，没有任何可预测性
fwd = np.array([r[t + 1:t + 1 + h].sum() for t in range(T)])                       # 标签：未来 h 日累计收益（相邻样本共享 h−1 天）
csum = np.r_[0, np.cumsum(r)]
X = np.c_[[csum[t + 1] - csum[max(t + 1 - 60, 0)] for t in range(T)],               # 特征：过去 60 日、20 日动量与 20 日波动率（都很持续）
          [csum[t + 1] - csum[max(t + 1 - 20, 0)] for t in range(T)],
          [r[max(t - 19, 0):t + 1].std() for t in range(T)]]
rf = lambda: RandomForestRegressor(200, min_samples_leaf=5, random_state=0, n_jobs=-1)
def purged_kfold(T, k, h, emb):
    """按时间分成 k 段；训练集去掉标签区间 [t, t+h] 与测试段标签区间 [a, b+h] 重叠的样本（清洗），再去掉其后 emb 个样本（禁区）"""
    for te in np.array_split(np.arange(T), k):
        a, b = te[0], te[-1]; tr = np.arange(T)
        yield tr[((tr + h < a) | (tr > b + h + emb))], te
def cv_ic(splits):
    pred = np.full(T, np.nan)
    for tr, te in splits:
        pred[te] = rf().fit(X[tr], fwd[tr]).predict(X[te])
    ok = ~np.isnan(pred); return ic(pred[ok], fwd[ok])
shuf = cv_ic(KFold(5, shuffle=True, random_state=0).split(X))
blk = cv_ic(KFold(5, shuffle=False).split(X))
pur = cv_ic(purged_kfold(T, 5, h, 20))
wf = cv_ic(((tr[:-h] if len(tr) > h else tr), te) for tr, te in TimeSeriesSplit(5).split(X))
print(f"[1] 纯噪声收益、标签为未来 {h} 日收益（真实 IC = 0）。随机森林的交叉验证 IC：")
print(f"    随机打乱 5 折 {shuf:.3f}；按时间分块 5 折（不清洗）{blk:.3f}；清洗 + 禁区 5 折 {pur:.3f}；前推验证（扩展窗口，去掉最后 h 个训练样本）{wf:.3f}")
res = []
for s_ in range(6):                                                               # 换几个随机种子，看随机 K 折的偏差是否稳定
    rr = np.random.default_rng(100 + s_); r_ = 0.01 * rr.normal(size=T + h); f_ = np.array([r_[t + 1:t + 1 + h].sum() for t in range(T)]); c_ = np.r_[0, np.cumsum(r_)]
    X_ = np.c_[[c_[t + 1] - c_[max(t + 1 - 60, 0)] for t in range(T)], [c_[t + 1] - c_[max(t + 1 - 20, 0)] for t in range(T)], [r_[max(t - 19, 0):t + 1].std() for t in range(T)]]
    p1 = cross_val_predict(rf(), X_, f_, cv=KFold(5, shuffle=True, random_state=0)); res.append(ic(p1, f_))
print(f"    6 条独立的噪声路径上，随机打乱 5 折的 IC：{' '.join(f'{v:.2f}' for v in res)}（均值 {np.mean(res):.2f}）")

# ---------- 2. 四种回测泄漏 ----------
print("[2] 回测泄漏（所有数据都是纯噪声，真实夏普 = 0）：")
T2 = 2520; r2 = 0.01 * rng.normal(size=T2)
sig_look = np.sign(r2)                                                            # (a) 前视：用当天收益决定当天仓位
sig_ok = np.r_[0, np.sign(r2[:-1])]                                               #     正确：用昨天的信息决定今天的仓位
print(f"    (a) 前视一天：泄漏 {sharpe(sig_look * r2):.1f}，正确滞后 {sharpe(sig_ok * r2):.2f}")
F = rng.normal(size=(T2, 200))                                                    # (b) 200 个无用特征，用全样本挑出与次日收益相关最高的 5 个
y_next = np.r_[r2[1:], 0]
half = T2 // 2
def backtest_sel(sel_rows, fit_rows, test_rows):
    cors = np.array([ic(F[sel_rows, j], y_next[sel_rows]) for j in range(200)]); top = np.argsort(-np.abs(cors))[:5]
    m = LinearRegression().fit(F[fit_rows][:, top], y_next[fit_rows]); pos = np.sign(m.predict(F[test_rows][:, top]))
    return sharpe(pos * y_next[test_rows])
tr_rows, te_rows = np.arange(half), np.arange(half, T2 - 1)
print(f"    (b) 特征筛选：用全样本筛选、前半段拟合、后半段回测 {backtest_sel(np.arange(T2 - 1), tr_rows, te_rows):.2f}；"
      f"只用前半段筛选与拟合 {backtest_sel(tr_rows, tr_rows, te_rows):.2f}")
z = rng.normal(size=T2).cumsum() * 0.01; px = 100 * np.exp(z)                     # (c) 全样本标准化：用整段的均值 / 标准差把价格变成 z 分数，做均值回归
zf = (px - px.mean()) / px.std(); pos_c = -np.sign(zf[:-1]); rr2 = np.diff(np.log(px))
mu_e = np.array([px[:t + 1].mean() for t in range(T2)]); sd_e = np.array([px[:t + 1].std() + 1e-9 for t in range(T2)])
pos_e = -np.sign((px - mu_e) / sd_e)[:-1]
print(f"    (c) 均值回归信号：全样本均值标准化 {sharpe(pos_c * rr2):.2f}，只用过去数据（扩展窗口）标准化 {sharpe(pos_e[60:] * rr2[60:]):.2f}")
n_s = 500; ret = 0.0 + 0.02 * rng.normal(size=(T2, n_s)); path = np.cumsum(ret, 0)  # (d) 幸存者偏差：500 只零漂移股票，跌去 60% 即退市
dead = (path < np.log(0.4)).any(0)
print(f"    (d) {dead.sum()} / {n_s} 只股票退市；只用幸存者的等权组合年化收益 {252 * ret[:, ~dead].mean():.3f}，全体（含退市前）{252 * ret.mean():.3f}"
      f"（幸存者的夏普 {sharpe(ret[:, ~dead].mean(1)):.2f}）")

# ---------- 3. 非平稳性 ----------
T3 = 3000; x3 = rng.normal(size=T3); beta = np.where(np.arange(T3) < 1500, 0.15, -0.15)  # 第 1 500 天起，信号的方向反转
y3 = beta * x3 + rng.normal(size=T3)
static = Ridge(1.0).fit(x3[:1000, None], y3[:1000]); test = np.arange(1000, T3)
p_static = static.predict(x3[test, None])
def rolling(W):
    return np.array([Ridge(1.0).fit(x3[t - W:t, None], y3[t - W:t]).coef_[0] * x3[t] for t in test])
print(f"[3] 信号在第 1 500 天反转：测试期（1 000–3 000）后半段的 IC：只训练一次 {ic(p_static[500:], y3[1500:]):.3f}，"
      f"滚动 250 天重训 {ic(rolling(250)[500:], y3[1500:]):.3f}，扩展窗口 {ic(np.array([Ridge(1.0).fit(x3[:t, None], y3[:t]).coef_[0] * x3[t] for t in test])[500:], y3[1500:]):.3f}")
def adv_auc(A, B):                                                                # 对抗验证：分类器能否区分「训练期」与「测试期」的特征
    Xa = np.r_[A, B]; ya = np.r_[np.zeros(len(A)), np.ones(len(B))]
    p = cross_val_predict(GradientBoostingClassifier(random_state=0), Xa, ya, cv=KFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(ya, p)
vol = np.where(np.arange(T3) < 1500, 0.01, 0.025); feats = np.c_[rng.normal(size=T3) * vol, rng.normal(size=T3)]   # 波动率在后半段上升
print(f"    对抗验证 AUC：同一时期内随机分两半 {adv_auc(feats[:750], feats[750:1500]):.3f}；前后两个时期 {adv_auc(feats[:1500], feats[1500:]):.3f}（0.5 = 分不开 = 分布相同）")

# ---------- 4. 回测过拟合 ----------
T4 = 2520; r4 = 0.01 * rng.normal(size=T4); p4 = np.cumsum(r4)
grid = [(f, s) for f in range(2, 60, 3) for s in range(10, 250, 10) if s > f]      # 均线交叉的参数网格
def ma(x, w):
    c = np.r_[0, np.cumsum(x)]; out = np.full(len(x), np.nan); out[w - 1:] = (c[w:] - c[:-w]) / w; return out
R = np.array([np.r_[0, np.sign(ma(p4, f) - ma(p4, s))[:-1]] * r4 for f, s in grid]).T   # 每列一个策略的日收益（昨天的信号）
R = np.nan_to_num(R)[250:]; isr, oos = R[: len(R) // 2], R[len(R) // 2:]
sr_is, sr_oos = np.array([sharpe(c) for c in isr.T]), np.array([sharpe(c) for c in oos.T]); best = sr_is.argmax()
print(f"[4] {len(grid)} 个均线交叉策略（纯噪声价格）：样本内最佳夏普 {sr_is[best]:.2f}（参数 {grid[best]}），它的样本外夏普 {sr_oos[best]:.2f}；"
      f"样本内与样本外夏普的相关系数 {ic(sr_is, sr_oos):.2f}")
def pbo(M, S=12):
    """组合对称交叉验证（CSCV；Bailey et al. 2017）：把时间分成 S 段，每次取一半作样本内、另一半作样本外，
    看样本内最佳的策略在样本外排名是否低于中位数"""
    blocks = np.array_split(np.arange(len(M)), S); lam = []
    for J in combinations(range(S), S // 2):
        ins = np.concatenate([blocks[j] for j in J]); out = np.concatenate([blocks[j] for j in range(S) if j not in J])
        b = np.argmax(M[ins].mean(0) / M[ins].std(0)); so = M[out].mean(0) / M[out].std(0)
        w = (stats.rankdata(so)[b]) / (M.shape[1] + 1); lam.append(np.log(w / (1 - w)))
    return np.mean(np.array(lam) <= 0)
print(f"    CSCV 回测过拟合概率 PBO（S = 12，924 种划分）：纯噪声策略 {pbo(R):.2f}", end="")
r_sig = r4 + 0.0004 * np.r_[0, np.nan_to_num(np.sign(ma(p4, 20) - ma(p4, 100)))[:-1]]  # 均线开头的空值按 0（空仓）处理；给 (20, 100) 这一个策略加入真实的 alpha
p_sig = np.cumsum(r_sig)
R2 = np.nan_to_num(np.array([np.r_[0, np.sign(ma(p_sig, f) - ma(p_sig, s))[:-1]] * r_sig for f, s in grid]).T)[250:]
print(f"；其中一个参数有真实 alpha 时 {pbo(R2):.2f}")
def dsr(ret_best, srs, Tn):
    """Deflated Sharpe Ratio（Bailey & López de Prado 2014）：以 N 次试验中最大夏普的期望为基准，并修正偏度与峰度"""
    sr = ret_best.mean() / ret_best.std(); g3 = stats.skew(ret_best); g4 = stats.kurtosis(ret_best, fisher=False)
    N = len(srs); v = np.var(srs / np.sqrt(252)); em = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    return stats.norm.cdf((sr - sr0) * np.sqrt(Tn - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)), sr0 * np.sqrt(252)
d, sr0 = dsr(isr[:, best], sr_is, len(isr))
print(f"    样本内最佳策略：未折减时 t 检验 p 值 {2 * stats.norm.sf(sr_is[best] * np.sqrt(len(isr) / 252)):.3f}；"
      f"{len(grid)} 次试验下期望的最大夏普 {sr0:.2f}，Deflated Sharpe Ratio = {d:.2f}（< 0.95：不显著）")
