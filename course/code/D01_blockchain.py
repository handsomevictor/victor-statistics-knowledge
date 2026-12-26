"""D01 区块链协议中的概率：工作量证明的几何 / 指数分布、生日界、出块的泊松过程与检验悖论、
难度调整的反馈、矿池与收益方差、双花攻击（Nakamoto 泊松版 vs Rosenfeld 负二项精确版）、
确认数的决策、自私挖矿（Eyal–Sirer）、孤块率。

只用 numpy / scipy 与标准库 hashlib。[1] 用真实的 SHA-256 做低难度的工作量证明；其余数据全部模拟。
比特币协议参数（10 分钟目标、每 2016 块调整、单次调整不超过 4 倍）只作为量级依据。
"""
import hashlib
import math
import numpy as np
from scipy import stats

rng = np.random.default_rng(2009)
np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------
print("[1] 工作量证明 = 反复抽签：真实 SHA-256，目标 = 前 10 个比特为 0（p = 2^-10）")
bits = 10
p = 2.0 ** -bits
target = 1 << (256 - bits)                     # 哈希值（看作 256 位整数）< target 即成功
attempts, nonce, first_bytes = [], 0, []
for blk in range(3000):
    header = f"block-{blk}|prev".encode()
    k = 0
    while True:
        h = hashlib.sha256(hashlib.sha256(header + nonce.to_bytes(8, "little")).digest()).digest()   # 比特币用两次 SHA-256
        nonce += 1; k += 1
        if len(first_bytes) < 200000: first_bytes.append(h[0])
        if int.from_bytes(h, "big") < target: break
    attempts.append(k)
attempts = np.array(attempts)
print(f"    3000 个区块的尝试次数：均值 {attempts.mean():.1f}（几何分布 1/p = {1 / p:.0f}），标准差 {attempts.std(ddof=1):.1f}（理论 √(1−p)/p = {math.sqrt(1 - p) / p:.1f}）")
print(f"    P(尝试 > 2048 次)：经验 {np.mean(attempts > 2048):.4f}，几何 (1−p)^2048 = {(1 - p) ** 2048:.4f}，指数极限 e^-2 = {math.exp(-2):.4f}")
fb = np.bincount(first_bytes, minlength=256)
chi2 = ((fb - fb.mean()) ** 2 / fb.mean()).sum()
print(f"    首字节在 200000 次哈希中的均匀性：χ² = {chi2:.1f}（自由度 255，p = {stats.chi2.sf(chi2, 255):.3f}）")
ks = stats.kstest(attempts * p, "expon")
print(f"    尝试次数 × p 与 Exp(1) 的 KS 检验：D = {ks.statistic:.4f}，p = {ks.pvalue:.3f}")
H = 5e20                                       # 假设全网算力 5×10^20 次 / 秒（数百 EH/s 的量级）
p_btc = 1 / (H * 600)
print(f"    比特币量级：若算力 H = 5e20 次/秒、目标 600 秒，则每次哈希成功概率 p = 1/(600H) = {p_btc:.2e}")

# ---------------------------------------------------------------
print("\n[2] 生日问题与哈希碰撞")
def p_coll_exact(k, N):
    i = np.arange(k)
    return 1 - np.exp(np.sum(np.log1p(-i / N)))
def p_coll_approx(k, N): return 1 - math.exp(-k * (k - 1) / (2 * N))
N32 = 2.0 ** 32
print(f"    32 位校验和、k = 100000 个对象：精确 {p_coll_exact(100000, N32):.4f}，近似 1−exp(−k(k−1)/2N) = {p_coll_approx(100000, N32):.4f}，期望碰撞对数 k(k−1)/2N = {100000 * 99999 / 2 / N32:.3f}")
for b in [32, 64, 128, 160, 256]:
    print(f"    {b:>3} 位：50% 碰撞所需 k ≈ √(2 ln2 · 2^{b}) = {math.sqrt(2 * math.log(2)) * 2 ** (b / 2):.3e}")
k_big = 1e31
print(f"    256 位、k = 1e31 次哈希（每秒 1e21 次连续算 300 多年的量级）：P ≈ k²/2N = {k_big ** 2 / 2 / 2.0 ** 256:.2e}")
hs = [int.from_bytes(hashlib.sha256(str(i).encode()).digest()[:3], "big") for i in range(20000)]   # 截断到 24 位
pairs = sum(c * (c - 1) // 2 for c in np.bincount(hs) if c > 1)
print(f"    真实 SHA-256 截断到 24 位，20000 个输入：碰撞对数 {pairs}，期望 C(20000,2)/2^24 = {20000 * 19999 / 2 / 2 ** 24:.2f}")
N20 = 2 ** 20; firsts = []
for r in range(2000):
    seen = set(); k = 0
    for v in rng.integers(0, N20, 6000):
        k += 1
        if v in seen: break
        seen.add(v)
    firsts.append(k)
print(f"    N = 2^20 时第一次碰撞出现在第几个：模拟均值 {np.mean(firsts):.1f}，理论 ≈ √(πN/2) = {math.sqrt(math.pi * N20 / 2):.1f}")

# ---------------------------------------------------------------
print("\n[3] 靓号地址：前缀匹配 = 几何分布")
for m in [4, 6, 8]:
    mu = 16.0 ** m
    print(f"    十六进制前缀 {m} 位：期望 {mu:.3e} 次，中位数 {math.log(2) * mu:.3e}，95% 分位 {-math.log(0.05) * mu:.3e}；每秒 1e6 次时期望 {mu / 1e6 / 3600:.3g} 小时")
g = rng.geometric(16.0 ** -3, 100000)
print(f"    模拟 3 位前缀 100000 次：平均尝试 {g.mean():.1f}（理论 4096），中位数 {np.median(g):.0f}（理论 ⌈ln2/p⌉ ≈ {math.ceil(math.log(0.5) / math.log(1 - 16.0 ** -3))}）")

# ---------------------------------------------------------------
print("\n[4] 出块时间：泊松过程、一天的出块数、检验悖论")
mu = 600.0
T = rng.exponential(mu, 52560 * 20)            # 20 年的区块间隔（秒）
t_cum = np.cumsum(T)
print(f"    间隔均值 {T.mean():.1f} 秒，标准差 {T.std():.1f}（指数分布均值 = 标准差 = 600）；中位数 {np.median(T):.1f}（理论 600·ln2 = {600 * math.log(2):.1f}）")
print(f"    P(间隔 > 30 分钟)：模拟 {np.mean(T > 1800):.4f}，理论 e^-3 = {math.exp(-3):.4f}；已等 30 分钟后的平均剩余等待 {np.mean(T[T > 1800] - 1800):.1f} 秒（无记忆）")
days = np.floor(t_cum / 86400).astype(int)
cnt = np.bincount(days)[:-1]
print(f"    每天出块数：均值 {cnt.mean():.2f}，方差 {cnt.var():.2f}（泊松：均值 = 方差 = 144）")
ex = stats.poisson.cdf(130, 144)
na = stats.norm.cdf((130 - 144) / 12); cc = stats.norm.cdf((130.5 - 144) / 12)
print(f"    P(一天 ≤ 130 块)：泊松精确 {ex:.4f}，正态（无连续性修正）{na:.4f}，正态（连续性修正 130.5）{cc:.4f}，模拟 {np.mean(cnt <= 130):.4f}")
print(f"    P(一天 ≥ 160 块)：泊松精确 {stats.poisson.sf(159, 144):.4f}，正态（修正）{stats.norm.sf((159.5 - 144) / 12):.4f}")
obs = rng.uniform(0, t_cum[-1], 100000)
idx = np.searchsorted(t_cum, obs)
seen_len = T[idx]; resid = t_cum[idx] - obs
print(f"    随机时刻到达的观察者：所在区间平均长度 {seen_len.mean():.1f} 秒（理论 E[T²]/E[T] = 2μ = 1200），剩余等待平均 {resid.mean():.1f} 秒（= μ）")
miss = 0.01
gap = 12 * rng.geometric(1 - miss, 200000)
print(f"    以太坊 PoS：12 秒时隙、漏块率 {miss}：出块间隔均值 {gap.mean():.3f} 秒（理论 12/(1−m) = {12 / (1 - miss):.3f}），P(间隔 = 12 秒) = {np.mean(gap == 12):.4f}")

# ---------------------------------------------------------------
print("\n[5] 难度调整：每 2016 块按实际耗时调整（单次不超过 4 倍）")
n_ep = 2016; target_ep = n_ep * 600
eps = rng.gamma(n_ep, 600, 20000)              # 算力恒定且难度准确时，一个周期的耗时 ~ Gamma(2016, 600)
print(f"    周期耗时 / 目标：均值 {np.mean(eps / target_ep):.5f}，标准差 {np.std(eps / target_ep):.5f}（理论 1/√2016 = {1 / math.sqrt(n_ep):.5f}）")
fac = target_ep / eps
print(f"    新难度 / 旧难度 = 目标 / 实际：均值 {fac.mean():.5f}（理论 2016/2015 = {n_ep / (n_ep - 1):.5f}，有轻微上偏），95% 区间 [{np.quantile(fac, 0.025):.4f}, {np.quantile(fac, 0.975):.4f}]")
def simulate_difficulty(g_year, n_epochs, rng, shock=None):
    """连续时间模拟：算力 H(t) = exp(g t)（t 以年计），难度 D 以「算力 1 时的期望出块秒数」/600 计。
    每块的耗时：在当前算力下 ~ Exp(600 D / H)；块内算力变化很小，取块开始时的算力。"""
    t = 0.0; D = 1.0; out = []
    for e in range(n_epochs):
        t0 = t
        for b in range(n_ep):
            Hn = math.exp(g_year * t / (365 * 86400))
            if shock and t >= shock[0]: Hn *= shock[1]
            t += rng.exponential(600 * D / Hn)
        span = t - t0
        out.append(span / n_ep)
        D *= min(4.0, max(0.25, target_ep / span))
    return np.array(out)
for g_year in [0.0, math.log(2), math.log(4)]:
    iv = simulate_difficulty(g_year, 52, np.random.default_rng(5))
    r_ep = math.exp(g_year * 14 / 365) - 1
    print(f"    算力年增长 ×{math.exp(g_year):.0f}：第 3–52 周期平均间隔 {iv[2:].mean():.1f} 秒（近似公式 600/(1+r)，r = 每两周增长 {r_ep:.4f} → {600 / (1 + r_ep):.1f}）")
iv = simulate_difficulty(0.0, 6, np.random.default_rng(6), shock=(2.5 * target_ep, 0.5))
print(f"    算力在第 3 个周期中途突然减半：各周期平均间隔 {np.round(iv, 1)} 秒")
iv = simulate_difficulty(0.0, 300, np.random.default_rng(7))
print(f"    稳态：周期平均间隔 / 600 的标准差 {np.std(iv[1:] / 600):.4f}（理论 √2/√2016 = {math.sqrt(2 / n_ep):.4f}）")

# ---------------------------------------------------------------
print("\n[6] 矿池与收益方差：每天 144 块，区块奖励记为 R（下面以 1 为单位）")
for a in [1e-6, 1e-4, 1e-2]:
    lam_y = 52560 * a
    print(f"    占比 {a:g}：年期望出块 λ = {lam_y:.4g}，单挖 CV = 1/√λ = {1 / math.sqrt(lam_y):.3g}，P(一年 0 块) = {math.exp(-lam_y):.4f}")
a, A, fee = 1e-6, 0.2, 0.02
blocks_solo = rng.poisson(52560 * a, 100000)
pool_blocks = rng.poisson(52560 * A, 100000)
prop = pool_blocks * (a / A) * (1 - fee)
share_rate = 52560 * a * 2 ** 20               # 份额难度为区块难度的 2^-20：每个区块对应约 100 万份份额
pps = rng.poisson(share_rate, 100000) / 2 ** 20 * (1 - fee)
for nm, x in [("单挖", blocks_solo), ("按比例分配（矿池占 20%）", prop), ("PPS（按份额付固定价）", pps)]:
    print(f"    {nm}：年收益均值 {x.mean():.5f}，标准差 {x.std():.5f}，CV {x.std() / x.mean():.4f}")

# ---------------------------------------------------------------
print("\n[7] 双花攻击：攻击者算力占比 q，商家等 z 个确认")
def nakamoto(z, q):
    """Nakamoto：攻击者进展 K ~ Poisson(zq/p)；落后 z−K 块时追上的概率 (q/p)^(z−K)。写成两部分之和避免 1 − (≈1) 的抵消。"""
    p_ = 1 - q
    if q >= p_: return 1.0
    k = np.arange(z + 1)
    return float(np.sum(stats.poisson.pmf(k, z * q / p_) * (q / p_) ** (z - k)) + stats.poisson.sf(z, z * q / p_))
def rosenfeld(z, q):
    """Rosenfeld：诚实方挖出 z 块时攻击者的块数 M ~ 负二项（z 次「成功」前的「失败」数，成功概率 p）。"""
    p_ = 1 - q
    if q >= p_: return 1.0
    if z == 0: return 1.0
    m = np.arange(z + 1)
    return float(np.sum(stats.nbinom.pmf(m, z, p_) * (q / p_) ** (z - m)) + stats.nbinom.sf(z, z, p_))
def mc_double_spend(z, q, n, rng, cap=60):
    wins = 0
    for _ in range(n):
        h = a_ = 0
        while h < z:                          # 诚实链挖出 z 块期间，攻击者挖出的块数
            if rng.random() < q: a_ += 1
            else: h += 1
        d = z - a_                            # 落后的块数（预挖一块：追平即成功）
        while 0 < d < cap:
            d += -1 if rng.random() < q else 1
        wins += d <= 0
    return wins / n
print("    q=0.10：  z    Nakamoto(泊松)    Rosenfeld(负二项)")
for z in [0, 1, 2, 3, 4, 5, 6, 8, 10]:
    print(f"            {z:>2}    {nakamoto(z, 0.1):.7f}        {rosenfeld(z, 0.1) if z else 1.0:.7f}")
print(f"    手算 z=2：泊松 λ = 2·0.1/0.9 = {2 * 0.1 / 0.9:.4f}，成功概率 {nakamoto(2, 0.1):.5f}；负二项闭式 1−(p−q)(1+2pq) = {1 - 0.8 * (1 + 2 * 0.9 * 0.1):.5f}")
r2 = np.random.default_rng(77)
for z, q in [(2, 0.1), (6, 0.1), (6, 0.3)]:
    print(f"    蒙特卡洛 z={z}, q={q}（200000 次）：{mc_double_spend(z, q, 200000, r2):.5f}；Rosenfeld {rosenfeld(z, q):.5f}；Nakamoto {nakamoto(z, q):.5f}")
print("    使成功概率 < 0.1% 的最小 z：")
for q in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:
    zn = next(z for z in range(1, 5000) if nakamoto(z, q) < 1e-3)
    zr = next(z for z in range(1, 5000) if rosenfeld(z, q) < 1e-3)
    print(f"      q={q:.2f}：Nakamoto z = {zn:>4}，Rosenfeld z = {zr:>4}")
print("    每多一个确认成功概率乘以多少（z=40 → 41）：")
for q in [0.1, 0.3, 0.45]:
    p_ = 1 - q
    print(f"      q={q}：Rosenfeld 比值 {rosenfeld(41, q) / rosenfeld(40, q):.4f}（极限 4pq = {4 * p_ * q:.4f}）；Nakamoto 比值 {nakamoto(41, q) / nakamoto(40, q):.4f}（极限 (q/p)e^(1−q/p) = {q / p_ * math.exp(1 - q / p_):.4f}）")

# ---------------------------------------------------------------
print("\n[8] 确认数的决策：期望损失 = V·r(z, q) + c·z（c = 每多等一个区块的成本）")
c = 1.0
for q in [0.1, 0.25]:
    for V in [10, 1e3, 1e5, 1e7]:
        L = [V * rosenfeld(z, q) + c * z for z in range(1, 400)]
        zs = int(np.argmin(L)) + 1
        print(f"    q={q}，V/c = {V:>9.0f}：z* = {zs:>3}，r(z*) = {rosenfeld(zs, q):.2e}")

# ---------------------------------------------------------------
print("\n[9] 自私挖矿（Eyal–Sirer）：马尔可夫链的平稳分布 vs 模拟")
def selfish_formula(a, gam):
    return (a * (1 - a) ** 2 * (4 * a + gam * (1 - 2 * a)) - a ** 3) / (1 - a * (1 + (2 - a) * a))
def selfish_chain(a, gam, K=200):
    """状态 0, 0'(记为 -1), 1, 2, ..., K。返回平稳分布下自私矿工的收益占比。"""
    S = [-1] + list(range(K + 1)); ix = {s: i for i, s in enumerate(S)}; n = len(S)
    P = np.zeros((n, n)); rs = np.zeros((n, n)); rh = np.zeros((n, n))
    def add(s, t, pr, sel, hon):
        P[ix[s], ix[t]] += pr; rs[ix[s], ix[t]] += pr * sel; rh[ix[s], ix[t]] += pr * hon
    b = 1 - a
    add(0, 1, a, 0, 0); add(0, 0, b, 0, 1)
    add(-1, 0, a, 2, 0); add(-1, 0, b * gam, 1, 1); add(-1, 0, b * (1 - gam), 0, 2)
    add(1, 2, a, 0, 0); add(1, -1, b, 0, 0)
    add(2, 3, a, 0, 0); add(2, 0, b, 2, 0)
    for s in range(3, K + 1):
        add(s, min(s + 1, K), a, 0, 0); add(s, s - 1, b, 1, 0)
    w, v = np.linalg.eig(P.T); pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi /= pi.sum()
    sel = pi @ rs.sum(1); hon = pi @ rh.sum(1)
    return sel / (sel + hon), pi[ix[0]], pi[ix[-1]], pi[ix[1]]
def selfish_sim(a, gam, n, rng):
    st = 0; sel = hon = 0
    u = rng.random(n); u2 = rng.random(n)
    for i in range(n):
        if st == 0:
            if u[i] < a: st = 1
            else: hon += 1
        elif st == -1:
            if u[i] < a: sel += 2
            elif u2[i] < gam: sel += 1; hon += 1
            else: hon += 2
            st = 0
        elif st == 1:
            st = 2 if u[i] < a else -1
        elif st == 2:
            if u[i] < a: st = 3
            else: sel += 2; st = 0
        else:
            if u[i] < a: st += 1
            else: sel += 1; st -= 1
    return sel / (sel + hon)
r3 = np.random.default_rng(31)
for a, gam in [(0.25, 0.0), (0.35, 0.0), (0.25, 0.5), (0.35, 0.5), (0.2, 1.0)]:
    ch, p0, p0p, p1 = selfish_chain(a, gam)
    print(f"    α={a}, γ={gam}：公式 {selfish_formula(a, gam):.4f} | 链 {ch:.4f} | 模拟 {selfish_sim(a, gam, 400000, r3):.4f}；π(0)={p0:.4f}, π(0')={p0p:.4f}, π(1)={p1:.4f}")
for gam in [0.0, 0.5, 1.0]:
    print(f"    γ={gam}：盈利阈值 α > (1−γ)/(3−2γ) = {(1 - gam) / (3 - 2 * gam):.4f}")

# ---------------------------------------------------------------
print("\n[10] 孤块率：传播延迟 d 内另一个矿工也挖出区块的概率 ≈ 1 − e^{−d/μ}")
for mu_, d in [(600, 2), (600, 10), (15, 2), (15, 10)]:
    tt = rng.exponential(mu_, 400000)
    print(f"    μ = {mu_:>3} 秒、d = {d:>2} 秒：模拟 {np.mean(tt < d):.4f}，公式 {1 - math.exp(-d / mu_):.4f}")
