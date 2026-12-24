"""E04 区块链是怎么运作的：哈希的雪崩效应与通用攻击代价、Merkle 树与包含证明、
玩具群上的 Schnorr 签名（含 nonce 重用泄露私钥）与离散对数的 BSGS 代价、UTXO 与账户模型、
并行执行的冲突概率、带传播延迟的最长链分叉模拟、BFT 法定人数交集、攻击成本、
轻客户端委员会抽样、rollup 的欺诈证明与数据可用性抽样。

只用 numpy / scipy 与标准库 hashlib。所有密码学参数都是玩具规模，完全不安全，只用来演示结构。
协议参数（比特币 80 字节区块头、以太坊 12 秒时隙 / 32 时隙一个周期 / 同步委员会 512 人）只作量级参考，
均以写作时的公开规范为例，可能随升级改变。
"""
import hashlib
import math
import numpy as np
from scipy import stats

rng = np.random.default_rng(2024)
np.set_printoptions(precision=4, suppress=True)
sha = lambda b: hashlib.sha256(b).digest()

# ---------------------------------------------------------------
print("[1] 雪崩效应（真实 SHA-256）")
print(f"    SHA-256('abc') = {sha(b'abc').hex()[:32]}…")
m1 = b"Alice pays Bob 1 BTC"; m2 = b"Alice pays Bob 3 BTC"
diff_in = sum(bin(a ^ b).count("1") for a, b in zip(m1, m2))
h1, h2 = sha(m1), sha(m2)
ham = sum(bin(a ^ b).count("1") for a, b in zip(h1, h2))
print(f"    m1 = {m1.decode()!r} → {h1.hex()[:16]}…")
print(f"    m2 = {m2.decode()!r} → {h2.hex()[:16]}…")
print(f"    输入差 {diff_in} 比特，输出差 {ham} 位")
# 大量单比特翻转：汉明距离应 ~ Binomial(256, 1/2)：均值 128，标准差 8
d = []
for i in range(4000):
    msg = bytearray(rng.integers(0, 256, 32, dtype=np.uint8).tobytes())
    j = int(rng.integers(0, 256)); h0 = sha(bytes(msg)); msg[j >> 3] ^= 0x80 >> (j & 7)
    d.append(sum(bin(a ^ b).count("1") for a, b in zip(h0, sha(bytes(msg)))))
d = np.array(d)
print(f"    4000 次单比特翻转：汉明距离均值 {d.mean():.2f}（128），sd {d.std(ddof=1):.2f}（8）")
lo, hi = 112, 144
print(f"    [{lo}, {hi}] 内比例 {np.mean((d >= lo) & (d <= hi)):.4f}，二项 {stats.binom.cdf(hi, 256, .5) - stats.binom.cdf(lo - 1, 256, .5):.4f}")

# ---------------------------------------------------------------
print("\n[2] 截断 SHA-256 的原像 vs 碰撞（手算例 1，b = 16）")
b = 16; N = 2 ** b
print(f"    原像：E = 2^b = {N}；(1−2^-b)^10000 = {(1 - 1 / N) ** 10000:.4f}，找到 {1 - (1 - 1 / N) ** 10000:.4f}")
print(f"    碰撞：k_1/2 = {math.sqrt(2 * math.log(2) * N):.1f}；期望位置 √(πN/2) = {math.sqrt(math.pi * N / 2):.1f}")
trunc = lambda x: int.from_bytes(sha(x)[:4], "big") >> (32 - b)
pre = []
for t in range(100):
    target = trunc(f"target-{t}".encode()); k = 0
    while True:
        k += 1
        if trunc(f"try-{t}-{k}".encode()) == target: break
    pre.append(k)
col = []
for t in range(1000):
    seen = set(); k = 0
    while True:
        k += 1; v = trunc(f"c-{t}-{k}".encode())
        if v in seen: break
        seen.add(v)
    col.append(k)
print(f"    100 次原像：均值 {np.mean(pre):.0f}（SE {np.std(pre, ddof=1) / math.sqrt(100):.0f}）；1000 次碰撞：均值 {np.mean(col):.1f}，中位数 {np.median(col):.0f}")
print(f"    比值 {np.mean(pre) / np.mean(col):.0f}，理论 2^b / √(πN/2) = {N / math.sqrt(math.pi * N / 2):.0f}")

# ---------------------------------------------------------------
print("\n[3] Merkle 证明（手算例 2；单次 SHA-256）")
def merkle_levels(leaves):
    lv = [[sha(x) for x in leaves]]
    while len(lv[-1]) > 1:
        cur = lv[-1]
        if len(cur) % 2: cur = cur + [cur[-1]]          # 奇数个时复制最后一个（比特币的做法）
        lv.append([sha(cur[i] + cur[i + 1]) for i in range(0, len(cur), 2)])
    return lv
def proof(lv, idx):
    pf = []
    for cur in lv[:-1]:
        if len(cur) % 2: cur = cur + [cur[-1]]
        sib = idx ^ 1; pf.append((cur[sib], "右" if sib > idx else "左")); idx //= 2
    return pf
def verify(leaf, pf, root):
    h = sha(leaf)
    for s, side in pf: h = sha(h + s) if side == "右" else sha(s + h)
    return h == root
txs = [f"tx{i}".encode() for i in range(8)]
lv = merkle_levels(txs); root = lv[-1][0]
print("    叶子：" + " ".join(h.hex()[:8] for h in lv[0]))
print("    层1：" + " ".join(h.hex()[:8] for h in lv[1]) + "；层2：" + " ".join(h.hex()[:8] for h in lv[2]))
print(f"    Merkle 根：{root.hex()[:8]}")
pf = proof(lv, 5)
print("    tx5 的证明：" + "，".join(f"{s.hex()[:8]}({side})" for s, side in pf))
print(f"    验证 tx5：{verify(b'tx5', pf, root)}；tx5!：{verify(b'tx5!', pf, root)}")
for n in [1000, 10 ** 6]:
    L = math.ceil(math.log2(n))
    print(f"    n = {n:>7}：证明 {L:>2} 个哈希 = {32 * L:>4} 字节；全部交易 ≈ {n * 250 / 1e3:,.0f} KB")
lens = [len(proof(merkle_levels([str(i).encode() for i in range(n)]), n - 1)) for n in range(1, 70)]
print(f"    n = 1..69 证明长度 = ⌈log2 n⌉：{all(l == math.ceil(math.log2(n)) for n, l in zip(range(1, 70), lens))}")

# ---------------------------------------------------------------
print("\n[4] 玩具 Schnorr（不安全的小参数）")
def H_int(R, m, q): return int.from_bytes(sha(f"{R}|{m}".encode()), "big") % q
def schnorr(p, q, g, x, k, m):
    R = pow(g, k, p); e = H_int(R, m, q); s = (k + x * e) % q
    return R, e, s
def sverify(p, q, g, y, m, R, s):
    e = H_int(R, m, q); return pow(g, s, p) == R * pow(y, e, p) % p
p, q, g = 23, 11, 4                                   # g = 4 在模 23 下的阶是 11
x, k, m = 3, 5, "pay 1"
y = pow(g, x, p)
R, e, s = schnorr(p, q, g, x, k, m)
print(f"    p = {p}，q = {q}，g = {g}（g^q mod p = {pow(g, q, p)}）；x = {x}，y = {y}")
print(f"    签名 '{m}'，k = {k}：R = {R}，e = {e}，s = {s}")
print(f"    验证：g^s = {pow(g, s, p)}，R·y^e = {R * pow(y, e, p) % p}，{sverify(p, q, g, y, m, R, s)}")
print(f"    改成 'pay 9'：{sverify(p, q, g, y, 'pay 9', R, s)}")
m2_ = "pay 2"; R2, e2, s2 = schnorr(p, q, g, x, k, m2_)
xr = (s - s2) * pow(e - e2, -1, q) % q if e != e2 else None
print(f"    nonce 重用签 '{m2_}'：e' = {e2}，s' = {s2} → x = {xr}")
P2, Q2, G2 = 2039, 1019, 4
xs = rng.integers(1, Q2, 200); ok = 0; bad = 0
for xx in xs:
    yy = pow(G2, int(xx), P2); kk = int(rng.integers(1, Q2)); mm = f"msg{int(xx)}"
    RR, ee, ss = schnorr(P2, Q2, G2, int(xx), kk, mm)
    ok += sverify(P2, Q2, G2, yy, mm, RR, ss); bad += sverify(P2, Q2, G2, yy, mm + "x", RR, ss)
print(f"    p = 2039：200 个签名通过 {ok}；篡改后通过 {bad}（期望 {200 / Q2:.2f}）")

def bsgs(g, y, p, n):
    m_ = math.isqrt(n) + 1; table = {}; cur = 1
    for j in range(m_):
        table.setdefault(cur, j); cur = cur * g % p
    f = pow(g, -m_, p); gam = y; steps = m_
    for i in range(m_):
        steps += 1
        if gam in table: return i * m_ + table[gam], steps
        gam = gam * f % p
    return None, steps
def is_prime(n):
    if n < 2: return False
    for d_ in range(2, math.isqrt(n) + 1):
        if n % d_ == 0: return False
    return True
print("    离散对数：BSGS vs 逐个试")
for bits in [12, 16, 20, 24]:
    pp = (1 << bits) - 1
    while not is_prime(pp): pp -= 2
    gg = 3 if pow(3, (pp - 1) // 2, pp) != 1 else 5
    xx = int(rng.integers(1, pp - 1)); yy = pow(gg, xx, pp)
    xb, st = bsgs(gg, yy, pp, pp - 1)
    brute = None
    if bits <= 20:
        cur = 1
        for t in range(pp):
            if cur == yy: brute = t; break
            cur = cur * gg % pp
    print(f"      {bits} 位 p = {pp}：BSGS {pow(gg, xb, pp) == yy}，{st} 步（2√p = {2 * math.sqrt(pp):.0f}）；逐个试 {brute if brute is not None else '—'} 步（p/2 = {pp / 2:.0f}）")

# ---------------------------------------------------------------
print("\n[5] UTXO 与账户模型")
utxo = {("tx0", 0): ("alice", 5.0), ("tx0", 1): ("alice", 3.0)}
def apply_utxo(utxo, txid, ins, outs):
    if any(i not in utxo for i in ins): return False, "输入不存在或已花费"
    vin = sum(utxo[i][1] for i in ins); vout = sum(v for _, v in outs)
    if vout > vin: return False, "输出大于输入"
    for i in ins: del utxo[i]
    for j, o in enumerate(outs): utxo[(txid, j)] = o
    return True, f"手续费 {vin - vout:.2f}"
print("    tx1 花 (tx0,0)，付 4 找零 0.9 →", apply_utxo(utxo, "tx1", [("tx0", 0)], [("bob", 4.0), ("alice", 0.9)]))
print("    tx2 再花 (tx0,0) →", apply_utxo(utxo, "tx2", [("tx0", 0)], [("carol", 5.0)]))
print(f"    alice 余额 = {sum(v for (o, v) in utxo.values() if o == 'alice'):.2f}")
acct = {"alice": [8.0, 0], "bob": [0.0, 0]}
def apply_acct(acct, frm, to, amt, fee, nonce):
    bal, n_ = acct[frm]
    if nonce != n_: return False, f"nonce 应为 {n_}"
    if bal < amt + fee: return False, "余额不足"
    acct[frm] = [bal - amt - fee, n_ + 1]; acct.setdefault(to, [0.0, 0]); acct[to][0] += amt
    return True, "ok"
print("    账户 nonce 0 →", apply_acct(acct, "alice", "bob", 4, .1, 0), "；重放 →", apply_acct(acct, "alice", "bob", 4, .1, 0), f"；状态 {acct}")

print("    冲突概率（每笔 2 个账户，Zipf 流行度）")
def conflict_mc(k, Nacc, s, R=3000):
    w = 1 / np.arange(1, Nacc + 1) ** s; w /= w.sum(); hit = 0
    for _ in range(R):
        a = rng.choice(Nacc, size=(k, 2), p=w)
        flat = a.ravel(); own = np.repeat(np.arange(k), 2)
        # 冲突：同一账户出现在两笔不同交易中
        order = np.argsort(flat, kind="stable"); f_, o_ = flat[order], own[order]
        same = (f_[1:] == f_[:-1]) & (o_[1:] != o_[:-1])
        hit += same.any()
    return hit / R, (w ** 2).sum()
for k_, Nacc, s_ in [(20, 10000, 0.0), (50, 10000, 0.0), (20, 10000, 1.0), (50, 10000, 1.0)]:
    pm, s2_ = conflict_mc(k_, Nacc, s_)
    mu = k_ * (k_ - 1) / 2 * 4 * s2_
    print(f"      k = {k_}，N = {Nacc}，s = {s_}：Σp² = {s2_:.2e}，μ = {mu:.3f}，1−e^-μ = {1 - math.exp(-mu):.3f}，模拟 {pm:.3f}")

# ---------------------------------------------------------------
print("\n[6] 两组矿工的分叉模拟")
def fork_sim(alpha, dT, nblk, rng):
    # 区块：parent, height, group, time；每组的视图：tip；对方区块延迟 dT 才可见
    par = [-1]; hgt = [0]; grp = [-1]; tm = [0.0]; tip = [0, 0]; pending = [[], []]   # pending[g]：待送达 g 的 (到达时间, 区块)
    reorgs = []; t = 0.0; children_first = {}
    sib = 0
    def anc_at(b, h):
        while hgt[b] > h: b = par[b]
        return b
    def receive(g, bid):
        cur = tip[g]
        if hgt[bid] > hgt[cur]:
            lca_h = hgt[cur]
            a, c = anc_at(bid, hgt[cur]), cur
            while a != c: a, c = par[a], par[c]
            depth = hgt[cur] - hgt[a]
            if depth > 0: reorgs.append(depth)
            tip[g] = bid
    for i in range(nblk):
        t += rng.exponential(1.0)
        g = 0 if rng.random() < alpha else 1
        while pending[g] and pending[g][0][0] <= t:
            receive(g, pending[g].pop(0)[1])
        pa = tip[g]
        if pa in children_first: sib += 1
        else: children_first[pa] = len(par)
        par.append(pa); hgt.append(hgt[pa] + 1); grp.append(g); tm.append(t)
        bid = len(par) - 1; tip[g] = bid; pending[1 - g].append((t + dT, bid))
    for g in (0, 1):
        for _, bid in pending[g]: receive(g, bid)
    best = tip[0] if hgt[tip[0]] >= hgt[tip[1]] else tip[1]
    main = set(); b_ = best
    while b_ > 0: main.add(b_); b_ = par[b_]
    stale = nblk - len(main)
    return sib / nblk, stale / nblk, np.array(reorgs)
for alpha, dT in [(0.5, 0.02), (0.5, 0.1), (0.3, 0.1), (0.5, 0.3)]:
    sr, st_, rg = fork_sim(alpha, dT, 40000, rng)
    approx = alpha * (1 - math.exp(-(1 - alpha) * dT)) + (1 - alpha) * (1 - math.exp(-alpha * dT))
    tail = [np.sum(rg >= kk) / 40000 * 1000 for kk in (1, 2, 3)]
    print(f"    α = {alpha}，Δ/T = {dT}：分叉起点 {sr:.4f}（近似 {approx:.4f}，一阶 {2 * alpha * (1 - alpha) * dT:.4f}），孤块率 {st_:.4f}；"
          f"每千块重组 ≥1/≥2/≥3 {tail[0]:.1f}/{tail[1]:.2f}/{tail[2]:.3f}")

# ---------------------------------------------------------------
print("\n[7] 法定人数交集")
from itertools import combinations
for n_, Q in [(4, 3), (5, 4), (7, 5), (6, 4)]:
    nodes = range(n_); mn = min(len(set(a) & set(b_)) for a in combinations(nodes, Q) for b_ in combinations(nodes, Q))
    print(f"    n = {n_}，Q = {Q}：枚举最小交集 {mn}，2Q−n = {2 * Q - n_}")
for n_ in [4, 6, 7, 10, 100]:
    fmax = max(f for f in range(n_) if math.ceil((n_ + f + 1) / 2) <= n_ - f)
    print(f"      n = {n_:>3}：最大 f = {fmax}（⌊(n−1)/3⌋ = {(n_ - 1) // 3}），Q = {math.ceil((n_ + fmax + 1) / 2)}")

# ---------------------------------------------------------------
print("\n[8] Rosenfeld 双花概率（D01）与攻击成本")
def rosenfeld(z, q):
    p_ = 1 - q
    if q >= p_: return 1.0
    return 1 - sum(math.comb(m_ + z - 1, m_) * (p_ ** z * q ** m_ - p_ ** m_ * q ** z) for m_ in range(z + 1))
for q_ in [0.1, 0.25, 0.3]:
    print(f"    q = {q_}：" + "，".join(f"z={z}: {rosenfeld(z, q_):.2e}" for z in [1, 3, 6, 12]))
for z in [1, 6, 30]:
    print(f"      z = {z:>2}：PoW 租用成本 ≳ a·zR ≥ {z}R")

# ---------------------------------------------------------------
print("\n[9] 委员会恶意 ≥ 2/3 的概率（手算例 5）")
c, beta = 10, 0.3
kmin = math.ceil(2 * c / 3)
terms = [math.comb(c, k_) * beta ** k_ * (1 - beta) ** (c - k_) for k_ in range(kmin, c + 1)]
print(f"    c = {c}，β = {beta}：X ≥ {kmin}： " + " + ".join(f"{t_:.3e}" for t_ in terms) + f" = {sum(terms):.4f}")
print(f"    scipy：binom.sf({kmin - 1}, {c}, {beta}) = {stats.binom.sf(kmin - 1, c, beta):.4f}")
def kl(a, b_): return a * math.log(a / b_) + (1 - a) * math.log((1 - a) / (1 - b_))
for c in [10, 64, 128, 512]:
    kmin = math.ceil(2 * c / 3)
    ex = stats.binom.sf(kmin - 1, c, beta); hy = stats.hypergeom.sf(kmin - 1, 10000, int(10000 * beta), c)
    print(f"    c = {c:>3}：二项 {ex:.3e}，超几何(N=1e4) {hy:.3e}，Chernoff {math.exp(-c * kl(2 / 3, beta)):.3e}")
sims = rng.binomial(16, beta, 400000)
print(f"    MC c = 16：P(X ≥ {math.ceil(2 * 16 / 3)}) = {np.mean(sims >= math.ceil(2 * 16 / 3)):.2e}，二项 {stats.binom.sf(math.ceil(2 * 16 / 3) - 1, 16, beta):.2e}")

# ---------------------------------------------------------------
print("\n[10] rollup：欺诈漏网与数据可用性抽样")
for m_, h_ in [(1, 0.9), (5, 0.5), (20, 0.2)]:
    print(f"    {m_} 个验证者、h = {h_}：(1−h)^m = {(1 - h_) ** m_:.4f}")
s_ = 20; K = 256
print(f"      s = 20，纠删码：≤ (1/2)^s = {0.5 ** s_:.2e}")
print(f"      无纠删码、K = {K} 扣 1 块：(1−1/K)^s = {(1 - 1 / K) ** s_:.4f}")
mc = np.mean(np.all(rng.random((400000, 10)) >= 0.5, axis=1))
print(f"      MC（s = 10）：{mc:.2e}，理论 (1/2)^10 = {0.5 ** 10:.2e}")
