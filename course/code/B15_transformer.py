"""B15 Transformer —— 缩放点积注意力（与逐元素循环对照）、√d 缩放、正弦位置编码的「相对位置 = 旋转」性质、
多头注意力的前向 / 反向传播（有限差分检查）、numpy 手写训练一个单层 Transformer 完成「统计每个字符出现次数」任务
（权重导出给网页的交互热力图）、GPT-2 的参数量、Chinchilla 缩放律、温度采样。
运行：python B15_transformer.py   （Python 3.13+，numpy；环境中没有 PyTorch，见 QUESTIONS.md）
数据均为模拟，非真实数据。
"""
import json, pathlib
import numpy as np

rng = np.random.default_rng(115)
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(a + b)

def softmax(S, axis=-1):
    S = S - S.max(axis, keepdims=True); E = np.exp(S); return E / E.sum(axis, keepdims=True)

# ---------- 1. 缩放点积注意力 ----------
def attention(Q, K, V, causal=False):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        S = S + np.triu(np.full(S.shape, -np.inf), 1)                                 # 因果掩码：位置 i 只能看 j ≤ i
    A = softmax(S); return A @ V, A
n, dk, dv = 6, 4, 3
Q, K, V = rng.normal(size=(n, dk)), rng.normal(size=(n, dk)), rng.normal(size=(n, dv))
O, A = attention(Q, K, V)
O_loop = np.array([sum(np.exp(Q[i] @ K[j] / 2) * V[j] for j in range(n)) / sum(np.exp(Q[i] @ K[j] / 2) for j in range(n)) for i in range(n)])
Oc, Ac = attention(Q, K, V, causal=True)
print(f"[1] 注意力 = softmax(QKᵀ/√d)V：与逐元素循环的最大差 {np.abs(O - O_loop).max():.1e}；每行权重之和 {A.sum(1).min():.6f}–{A.sum(1).max():.6f}；"
      f"因果掩码后上三角权重最大值 {np.triu(Ac, 1).max():.1e}，第 1 个位置的输出 = V₁（差 {np.abs(Oc[0] - V[0]).max():.1e}）")
P = rng.permutation(n)
print(f"    没有位置编码时注意力是置换等变的：f(PX) = P f(X)，最大差 {np.abs(attention(Q[P], K[P], V[P])[0] - O[P]).max():.1e}")

# ---------- 2. 为什么要除以 √d ----------
print("[2] q、k 各分量独立 N(0,1)：q·k 的方差 ≈ d；softmax（16 个键）的最大权重的平均值：不缩放 / 除以 √d")
for d in [4, 64, 512]:
    qs = rng.normal(size=(2000, d)); ks = rng.normal(size=(2000, 16, d)); s = np.einsum("nd,nkd->nk", qs, ks)
    print(f"    d = {d:<4}：Var(q·k) = {s.var():7.1f}   最大权重 {softmax(s).max(1).mean():.3f} / {softmax(s / np.sqrt(d)).max(1).mean():.3f}")

# ---------- 3. 正弦位置编码：相对位置是一个旋转 ----------
def sinusoid(T, d, base=10000.0):
    pos = np.arange(T)[:, None]; i = np.arange(d // 2)[None, :]; ang = pos / base ** (2 * i / d)
    PE = np.zeros((T, d)); PE[:, 0::2] = np.sin(ang); PE[:, 1::2] = np.cos(ang); return PE
PE = sinusoid(100, 32); k = 7; w = 1 / 10000 ** (2 * np.arange(16) / 32)
Mk = np.zeros((32, 32))
for i, om in enumerate(w):                                                             # 每对 (sin, cos) 维做一个 2×2 旋转
    c, s_ = np.cos(om * k), np.sin(om * k); Mk[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, s_], [-s_, c]]
G = PE @ PE.T
print(f"[3] 正弦位置编码：PE(p+{k}) = M_{k}·PE(p) 对所有 p 成立（最大差 {np.abs(PE[k:] - PE[:-k] @ Mk.T).max():.1e}，M_k 与 p 无关）；"
      f"内积只依赖于距离：PE(10)·PE(17) = {G[10, 17]:.4f}，PE(50)·PE(57) = {G[50, 57]:.4f}")

# ---------- 4. 多头注意力的前向与反向传播 ----------
def mha_forward(X, Wq, Wk, Wv, Wo, h):
    n, d = X.shape; dh = d // h; Q, K, V = X @ Wq, X @ Wk, X @ Wv; heads, cache = [], []
    for j in range(h):
        sl = slice(j * dh, (j + 1) * dh); S = Q[:, sl] @ K[:, sl].T / np.sqrt(dh); A = softmax(S)
        heads.append(A @ V[:, sl]); cache.append(A)
    Hc = np.concatenate(heads, 1); return Hc @ Wo, (X, Q, K, V, cache, Hc)
def mha_backward(dY, Wq, Wk, Wv, Wo, h, cache):
    X, Q, K, V, As, Hc = cache; n, d = X.shape; dh = d // h
    dWo = Hc.T @ dY; dHc = dY @ Wo.T; dQ, dK, dV = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
    for j in range(h):
        sl = slice(j * dh, (j + 1) * dh); A = As[j]; dO = dHc[:, sl]
        dV[:, sl] = A.T @ dO; dA = dO @ V[:, sl].T
        dS = A * (dA - (dA * A).sum(1, keepdims=True))                                # softmax 的雅可比：diag(a) − aaᵀ
        dQ[:, sl] = dS @ K[:, sl] / np.sqrt(dh); dK[:, sl] = dS.T @ Q[:, sl] / np.sqrt(dh)
    dX = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    return dX, X.T @ dQ, X.T @ dK, X.T @ dV, dWo
d, h = 8, 2
X = rng.normal(size=(5, d)); Ws = [rng.normal(0, 0.5, (d, d)) for _ in range(4)]; U = rng.normal(size=(5, d))
Y, cache = mha_forward(X, *Ws, h); grads = mha_backward(U, *Ws, h, cache)
def num_grad(Pm, f, eps=1e-6):
    g = np.zeros_like(Pm)
    for idx in np.ndindex(Pm.shape):
        o = Pm[idx]; Pm[idx] = o + eps; lp = f(); Pm[idx] = o - eps; lm = f(); Pm[idx] = o; g[idx] = (lp - lm) / (2 * eps)
    return g
L = lambda: np.sum(mha_forward(X, *Ws, h)[0] * U)
print(f"[4] 多头注意力（2 头）反向传播 vs 有限差分 相对误差：∂/∂X {rel(grads[0], num_grad(X, L)):.1e}，∂/∂W_Q {rel(grads[1], num_grad(Ws[0], L)):.1e}，"
      f"∂/∂W_K {rel(grads[2], num_grad(Ws[1], L)):.1e}，∂/∂W_V {rel(grads[3], num_grad(Ws[2], L)):.1e}")

# ---------- 5. 训练一个单层 Transformer：统计每个字符在句子中出现的次数 ----------
ALPHA = "abcdefghijklmnopqrstuvwxyz "; BOS = len(ALPHA); VOC = len(ALPHA) + 1; C = 10    # 输出类别：次数 1, 2, …, 9, ≥10
def batch(r, nb, length):
    seqs = []
    for _ in range(nb):
        sub = r.choice(VOC - 1, r.integers(2, 9), replace=False)                         # 每句只用少数几个字符，制造重复
        seqs.append(r.choice(sub, length))
    S = np.array(seqs); cnt = np.array([[np.minimum((s == t).sum(), C) for t in s] for s in S]) - 1
    return np.c_[np.full(nb, BOS), S], cnt
dm, dk_, dhid = 32, 16, 64
r = np.random.default_rng(0)
Pm = {"E": r.normal(0, 1, (VOC, dm)), "Wq": r.normal(0, dm ** -0.5, (dm, dk_)), "Wk": r.normal(0, dm ** -0.5, (dm, dk_)), "Wv": r.normal(0, dm ** -0.5, (dm, dk_)),
      "W1": r.normal(0, (dm + dk_) ** -0.5, (dm + dk_, dhid)), "b1": np.zeros(dhid), "W2": r.normal(0, dhid ** -0.5, (dhid, C)), "b2": np.zeros(C)}
def model(tok, Pm, grad_y=None):
    """单头注意力（无位置编码：计数与顺序无关）→ [x, 注意力输出] → MLP → 次数类别"""
    X = Pm["E"][tok]; Q, K, V = X @ Pm["Wq"], X @ Pm["Wk"], X @ Pm["Wv"]
    A = softmax(np.einsum("bid,bjd->bij", Q, K) / np.sqrt(dk_)); O = A @ V
    F = np.concatenate([X, O], -1)[:, 1:]; Hh = np.maximum(F @ Pm["W1"] + Pm["b1"], 0); logit = Hh @ Pm["W2"] + Pm["b2"]
    if grad_y is None:
        return logit, A
    nb, T = grad_y.shape; pr = softmax(logit); dl = pr.copy(); np.put_along_axis(dl, grad_y[..., None], np.take_along_axis(dl, grad_y[..., None], -1) - 1, -1); dl /= nb * T
    g = {"W2": np.einsum("bth,btc->hc", Hh, dl), "b2": dl.sum((0, 1))}; dH = dl @ Pm["W2"].T * (Hh > 0)
    g["W1"] = np.einsum("btf,bth->fh", F, dH); g["b1"] = dH.sum((0, 1)); dF = dH @ Pm["W1"].T
    dX = np.zeros_like(X); dO = np.zeros_like(O); dX[:, 1:] += dF[..., :dm]; dO[:, 1:] = dF[..., dm:]
    dV = np.einsum("bij,bid->bjd", A, dO); dA = dO @ V.transpose(0, 2, 1); dS = A * (dA - (dA * A).sum(-1, keepdims=True)) / np.sqrt(dk_)
    dQ = dS @ K; dK = dS.transpose(0, 2, 1) @ Q
    for nm, dM, M_ in [("Wq", dQ, Q), ("Wk", dK, K), ("Wv", dV, V)]:
        g[nm] = np.einsum("btd,bte->de", X, dM); dX += dM @ Pm[nm].T
    g["E"] = np.zeros_like(Pm["E"]); np.add.at(g["E"], tok, dX)
    return -np.mean(np.log(np.take_along_axis(pr, grad_y[..., None], -1))), g
tok_c, y_c = batch(np.random.default_rng(1), 3, 6)
lossf = lambda: model(tok_c, Pm, y_c)[0]; _, gc = model(tok_c, Pm, y_c)
print(f"[5] 单层 Transformer 的手写反向传播 vs 有限差分：W_Q {rel(gc['Wq'], num_grad(Pm['Wq'], lossf)):.1e}，嵌入 E {rel(gc['E'], num_grad(Pm['E'], lossf)):.1e}")
Mo = {k_: np.zeros_like(v_) for k_, v_ in Pm.items()}; Vo = {k_: np.zeros_like(v_) for k_, v_ in Pm.items()}
for t in range(1, 4001):
    tok, y = batch(r, 64, int(r.integers(4, 21)))
    loss, g = model(tok, Pm, y); lr = 3e-3 if t < 3000 else 1e-3
    for k_ in Pm:
        Mo[k_] = 0.9 * Mo[k_] + 0.1 * g[k_]; Vo[k_] = 0.999 * Vo[k_] + 0.001 * g[k_] ** 2
        Pm[k_] -= lr * (Mo[k_] / (1 - 0.9 ** t)) / (np.sqrt(Vo[k_] / (1 - 0.999 ** t)) + 1e-8)
    if t in (500, 4000):
        tok, y = batch(np.random.default_rng(7), 500, 16); acc = np.mean(model(tok, Pm)[0].argmax(-1) == y)
        print(f"    Adam 第 {t} 步：训练损失 {loss:.3f}，测试（长度 16 的 500 句）逐字符准确率 {acc:.3f}")
for L_ in [8, 24, 32]:                                                                  # 训练时最长 20：考察长度外推
    tok, y = batch(np.random.default_rng(8), 300, L_); print(f"    长度 {L_} 的句子：准确率 {np.mean(model(tok, Pm)[0].argmax(-1) == y):.3f}", end="")
print()
demo = "hello world"; tok = np.array([[BOS] + [ALPHA.index(ch) for ch in demo]]); logit, A = model(tok, Pm)
print(f"    「{demo}」：预测次数 {''.join(str(min(c + 1, 9)) for c in logit[0].argmax(-1))}；'l' 对其他 'l' 与 BOS 的注意力 {A[0, 3, [3, 4, 10]].round(3)} / {A[0, 3, 0]:.3f}")
out = pathlib.Path(__file__).with_name("B15_counter_weights.json"); Pr = {k_: np.round(v_, 5) for k_, v_ in Pm.items()}   # 网页用舍入后的权重，校验值也用它计算
out.write_text(json.dumps({k_: v_.tolist() for k_, v_ in Pr.items()} | {"alphabet": ALPHA, "check": {"text": demo, "logit": np.round(model(tok, Pr)[0][0], 6).tolist()}}))
print(f"    权重已写入 {out.name}（网页图 4 使用同一组权重）")

# ---------- 6. 参数量：GPT-2 small ----------
Lr, dmod, Vv, ctx = 12, 768, 50257, 1024
total = Lr * (12 * dmod * dmod + 13 * dmod) + Vv * dmod + ctx * dmod + 2 * dmod
print(f"[6] GPT-2 small（12 层，d=768，词表 50257，上下文 1024）：12·L·d² = {12 * Lr * dmod ** 2 / 1e6:.1f}M，词嵌入 {Vv * dmod / 1e6:.1f}M，位置嵌入 {ctx * dmod / 1e6:.2f}M，"
      f"合计（含偏置与 LayerNorm）{total / 1e6:.1f}M")

# ---------- 7. Chinchilla 缩放律：给定算力的最优模型大小 ----------
E_, A_, B_, al, be = 1.69, 406.4, 410.7, 0.34, 0.28                                        # Hoffmann et al. (2022) 的参数化拟合
Lfit = lambda N, D: E_ + A_ / N ** al + B_ / D ** be
print("[7] Chinchilla：L(N, D) = E + A/N^α + B/D^β，算力 C ≈ 6ND。给定 C 时使 L 最小的 N 与 D：")
for Cc in [1e21, 1e23, 1e25]:
    Ns = np.logspace(7, 13, 4000); Ls = Lfit(Ns, Cc / (6 * Ns)); i = Ls.argmin()
    print(f"    C = {Cc:.0e} FLOPs：N* = {Ns[i]:.2e} 参数，D* = {Cc / 6 / Ns[i]:.2e} token（每参数 {Cc / 6 / Ns[i] ** 2:.0f} 个 token），损失 {Ls[i]:.3f}")

# ---------- 8. 温度与 top-k 采样 ----------
logits = np.array([3.0, 2.5, 1.0, 0.5, 0.0, -1.0, -2.0])
ent = lambda p: -(p * np.log(p + 1e-300)).sum()
print("[8] 温度 T：p ∝ exp(logit/T)；熵（nats）：" + "，".join(f"T={T}: {ent(softmax(logits / T)):.3f}" for T in [0.1, 0.5, 1.0, 2.0, 10.0]) + f"（上限 ln7 = {np.log(7):.3f}）")
