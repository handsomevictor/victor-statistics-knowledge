"""B14 序列模型 —— 简单 RNN 与随时间反向传播（BPTT，梯度检查）、梯度消失 / 爆炸、LSTM 与 GRU（numpy 手写，梯度检查）、
长程记忆任务上 RNN 与 LSTM 的对比、GARCH(1,1) 就是一个线性 RNN（BPTT 求梯度做极大似然，与 scipy 优化对照）、截断 BPTT。
运行：python B14_rnn.py   （Python 3.13+，numpy、scipy；环境中没有 PyTorch，见 QUESTIONS.md）
数据均为模拟，非真实数据。
"""
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(114)
sig = lambda z: 1 / (1 + np.exp(-z))
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(a + b)

def num_grad(P, f, eps=1e-6):
    g = np.zeros_like(P)
    for idx in np.ndindex(P.shape):
        o = P[idx]; P[idx] = o + eps; lp = f(); P[idx] = o - eps; lm = f(); P[idx] = o; g[idx] = (lp - lm) / (2 * eps)
    return g

# ---------- 1. 简单 RNN：前向与 BPTT ----------
def rnn_forward(X, Wx, Wh, b, h0):
    """X: (T, n, d)。h_t = tanh(x_t Wx + h_{t-1} Wh + b)"""
    H = [h0]
    for x in X:
        H.append(np.tanh(x @ Wx + H[-1] @ Wh + b))
    return H
def rnn_bptt(X, H, Wx, Wh, dH_last, dH_all=None):
    """从最后一步往回传：dh_{t-1} = (dh_t ⊙ (1-h_t²)) Whᵀ（再加上第 t-1 步自己损失的梯度）"""
    gWx, gWh, gb = np.zeros_like(Wx), np.zeros_like(Wh), np.zeros(Wh.shape[0]); dh = dH_last.copy(); norms = []
    for t in range(len(X), 0, -1):
        if dH_all is not None:
            dh = dh + dH_all[t - 1]
        norms.append(np.linalg.norm(dh))
        dz = dh * (1 - H[t] ** 2)
        gWx += X[t - 1].T @ dz; gWh += H[t - 1].T @ dz; gb += dz.sum(0)
        dh = dz @ Wh.T
    return gWx, gWh, gb, norms[::-1]
T, n, d, m = 12, 5, 3, 6
X = rng.normal(size=(T, n, d)); Wx = rng.normal(0, 0.5, (d, m)); Wh = rng.normal(0, 0.4, (m, m)); b = np.zeros(m); v = rng.normal(size=m); y = rng.normal(size=n)
loss = lambda: 0.5 * np.sum((rnn_forward(X, Wx, Wh, b, np.zeros((n, m)))[-1] @ v - y) ** 2)
H = rnn_forward(X, Wx, Wh, b, np.zeros((n, m))); r = H[-1] @ v - y
gWx, gWh, gb, _ = rnn_bptt(X, H, Wx, Wh, np.outer(r, v))
print(f"[1] 简单 RNN（T={T}，隐藏 {m}）：BPTT vs 有限差分 相对误差 ∂L/∂Wh {rel(gWh, num_grad(Wh, loss)):.1e}，∂L/∂Wx {rel(gWx, num_grad(Wx, loss)):.1e}")

# ---------- 2. 梯度消失 / 爆炸：‖∂L/∂h_t‖ 随 T−t 的变化 ----------
print("[2] 隐藏 64 维的 tanh RNN，T=100，Wh = ρ·正交矩阵：‖∂L/∂h_t‖ / ‖∂L/∂h_T‖ 在 T−t = 10 / 50 / 99 时")
Q, _ = np.linalg.qr(rng.normal(size=(64, 64)))
X2 = rng.normal(0, 1, (100, 32, 8)); Wx2 = rng.normal(0, 0.1, (8, 64))
for rho in [0.8, 1.0, 1.5, 3.0]:
    H2 = rnn_forward(X2, Wx2, rho * Q, np.zeros(64), np.zeros((32, 64)))
    nr = rnn_bptt(X2, H2, Wx2, rho * Q, rng.normal(size=(32, 64)))[3]
    sat = np.mean(np.abs(H2[-1]) > 0.99)
    print(f"    ρ = {rho:<4}：{nr[89] / nr[99]:.1e} / {nr[49] / nr[99]:.1e} / {nr[0] / nr[99]:.1e}   （|h|>0.99 的饱和比例 {sat:.2f}）")

# ---------- 3. LSTM 与 GRU：前向、BPTT 与梯度检查 ----------
def lstm_forward(X, W, b, m):
    """W: (d+m, 4m)，门的顺序 [f, i, g, o]；c_t = f⊙c_{t-1} + i⊙g，h_t = o⊙tanh(c_t)"""
    n = X.shape[1]; h = np.zeros((n, m)); c = np.zeros((n, m)); cache = []
    for x in X:
        z = np.c_[x, h] @ W + b
        f, i, g, o = sig(z[:, :m]), sig(z[:, m:2 * m]), np.tanh(z[:, 2 * m:3 * m]), sig(z[:, 3 * m:])
        c_new = f * c + i * g; h_new = o * np.tanh(c_new)
        cache.append((x, h, c, f, i, g, o, c_new)); h, c = h_new, c_new
    return h, cache
def lstm_bptt(cache, W, m, dh_last):
    gW = np.zeros_like(W); gb = np.zeros(W.shape[1]); dh = dh_last; dc = np.zeros_like(dh); cnorm = []
    for x, h_prev, c_prev, f, i, g, o, c in reversed(cache):
        tc = np.tanh(c); do = dh * tc; dc = dc + dh * o * (1 - tc ** 2); cnorm.append(np.linalg.norm(dc))
        df, di, dg = dc * c_prev, dc * g, dc * i
        dz = np.c_[df * f * (1 - f), di * i * (1 - i), dg * (1 - g ** 2), do * o * (1 - o)]
        gW += np.c_[x, h_prev].T @ dz; gb += dz.sum(0)
        dxh = dz @ W.T; dh = dxh[:, x.shape[1]:]; dc = dc * f                       # 细胞状态的梯度只乘以遗忘门：「常数误差传送带」
    return gW, gb, cnorm[::-1]
Wl = rng.normal(0, 0.3, (d + m, 4 * m)); bl = rng.normal(0, 0.1, 4 * m)
lossL = lambda: 0.5 * np.sum((lstm_forward(X, Wl, bl, m)[0] @ v - y) ** 2)
hL, cache = lstm_forward(X, Wl, bl, m); gWl, gbl, _ = lstm_bptt(cache, Wl, m, np.outer(hL @ v - y, v))
print(f"[3] LSTM（T={T}，隐藏 {m}）：BPTT vs 有限差分 相对误差 ∂L/∂W {rel(gWl, num_grad(Wl, lossL)):.1e}，∂L/∂b {rel(gbl, num_grad(bl, lossL)):.1e}")
def gru_forward(X, W, U, b, m):
    """z = σ(·)（更新门），r = σ(·)（重置门），h̃ = tanh(x Wh + (r⊙h) Uh)，h_t = (1−z)⊙h_{t−1} + z⊙h̃"""
    h = np.zeros((X.shape[1], m))
    for x in X:
        zr = sig(x @ W[:, :2 * m] + h @ U[:, :2 * m] + b[:2 * m]); z, r = zr[:, :m], zr[:, m:]
        h = (1 - z) * h + z * np.tanh(x @ W[:, 2 * m:] + (r * h) @ U[:, 2 * m:] + b[2 * m:])
    return h
Wg = rng.normal(0, 0.3, (d, 3 * m)); Ug = rng.normal(0, 0.3, (m, 3 * m)); bg = np.zeros(3 * m)
lossG = lambda: 0.5 * np.sum((gru_forward(X, Wg, Ug, bg, m) @ v - y) ** 2)
print(f"    GRU：参数 {Wg.size + Ug.size + bg.size}（LSTM {Wl.size + bl.size}，简单 RNN {Wx.size + Wh.size + b.size}）；有限差分梯度的范数 {np.linalg.norm(num_grad(Ug, lossG)):.3f}（GRU 的 BPTT 与 LSTM 同理，这里从略）")

# ---------- 4. 长程记忆任务：记住第一个符号 ----------
def make_task(T, n, r):
    """x_1 = ±1（要记住的符号），之后 T−1 步都是 N(0, 1) 噪声；在最后一步预测 x_1 的符号"""
    X = r.normal(0, 1, (T, n, 1)); s = r.choice([-1.0, 1.0], n); X[0, :, 0] = s
    return X, (s > 0).astype(float)
def train(kind, T, steps=1500, m=16, lr=0.01, seed=0):
    r = np.random.default_rng(seed)
    if kind == "RNN":
        P = [r.normal(0, 1, (1, m)), np.linalg.qr(r.normal(size=(m, m)))[0] * 0.9, np.zeros(m), r.normal(0, 1 / np.sqrt(m), m), np.zeros(1)]
    else:
        b0 = np.zeros(4 * m); b0[:m] = 1.0                                            # 遗忘门偏置初始化为 1（常用技巧）
        P = [r.normal(0, 1 / np.sqrt(1 + m), (1 + m, 4 * m)), b0, r.normal(0, 1 / np.sqrt(m), m), np.zeros(1)]
    M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        Xb, yb = make_task(T, 64, r)
        if kind == "RNN":
            H = rnn_forward(Xb, P[0], P[1], P[2], np.zeros((64, m))); hT = H[-1]
        else:
            hT, cache = lstm_forward(Xb, P[0], P[1], m)
        p = sig(hT @ P[-2] + P[-1]); dlog = (p - yb) / 64
        dh = np.outer(dlog, P[-2]); gv = hT.T @ dlog; gc = np.array([dlog.sum()])
        if kind == "RNN":
            gWx, gWh, gb, _ = rnn_bptt(Xb, H, P[0], P[1], dh); G = [gWx, gWh, gb, gv, gc]
        else:
            gW, gb, _ = lstm_bptt(cache, P[0], m, dh); G = [gW, gb, gv, gc]
        G = [np.clip(g, -1, 1) for g in G]                                             # 梯度裁剪
        for k, g in enumerate(G):
            M[k] = 0.9 * M[k] + 0.1 * g; V[k] = 0.999 * V[k] + 0.001 * g * g
            P[k] -= lr * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)
    Xt, yt = make_task(T, 2000, np.random.default_rng(99))
    hT = rnn_forward(Xt, P[0], P[1], P[2], np.zeros((2000, m)))[-1] if kind == "RNN" else lstm_forward(Xt, P[0], P[1], m)[0]
    return np.mean((sig(hT @ P[-2] + P[-1]) > 0.5) == yt)
print("[4] 「记住第一个符号」任务（隐藏 16，Adam，1500 步，梯度裁剪），测试准确率：")
for T in [5, 20, 50]:
    print(f"    T = {T:<3}：简单 RNN {train('RNN', T):.3f}   LSTM {train('LSTM', T):.3f}")

# ---------- 5. GARCH(1,1) 是一个线性 RNN：BPTT 求似然梯度 ----------
def garch_sim(Tn, w, a, bb, r):
    s2 = w / (1 - a - bb); ret = np.zeros(Tn)
    for t in range(Tn):
        ret[t] = np.sqrt(s2) * r.standard_t(6) / np.sqrt(1.5); s2 = w + a * ret[t] ** 2 + bb * s2
    return ret
ret = garch_sim(3000, 0.02, 0.08, 0.90, rng)
def garch_nll(theta, ret, grad=False):
    """隐藏状态 σ²_t，输入 r²_{t−1}：σ²_t = ω + α r²_{t−1} + β σ²_{t−1}（线性 RNN），输出层是高斯负对数似然"""
    w, a, bb = theta; s2 = np.empty(len(ret)); s2[0] = ret.var()
    for t in range(1, len(ret)):
        s2[t] = w + a * ret[t - 1] ** 2 + bb * s2[t - 1]
    nll = 0.5 * np.sum(np.log(s2) + ret ** 2 / s2)
    if not grad:
        return nll
    ds = 0.5 * (1 / s2 - ret ** 2 / s2 ** 2); g = np.zeros(3); carry = 0.0                 # BPTT：∂L/∂σ²_t 往回传，每步乘以 β
    for t in range(len(ret) - 1, 0, -1):
        carry = ds[t] + carry
        g += carry * np.array([1, ret[t - 1] ** 2, s2[t - 1]]); carry *= bb
    return nll, g
th = np.array([0.05, 0.1, 0.8])
print(f"[5] GARCH(1,1) = 线性 RNN：BPTT 梯度 vs 有限差分 相对误差 {rel(garch_nll(th, ret, True)[1], num_grad(th_c := th.copy(), lambda: garch_nll(th_c, ret))):.1e}")
res_b = minimize(lambda t: garch_nll(t, ret, True), th, jac=True, method="L-BFGS-B", bounds=[(1e-6, None), (0, 1), (0, 1)])
res_n = minimize(lambda t: garch_nll(t, ret), th, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
print(f"    极大似然（BPTT 梯度 + L-BFGS-B）：ω={res_b.x[0]:.4f} α={res_b.x[1]:.4f} β={res_b.x[2]:.4f}；无梯度 Nelder–Mead：ω={res_n.x[0]:.4f} α={res_n.x[1]:.4f} β={res_n.x[2]:.4f}（真值 0.02 / 0.08 / 0.90）")
print(f"    持续性 α+β = {res_b.x[1] + res_b.x[2]:.3f}：冲击的半衰期 ln0.5/ln(α+β) = {np.log(0.5) / np.log(res_b.x[1] + res_b.x[2]):.1f} 天（= 这个 RNN 的「记忆长度」）")

# ---------- 6. 截断 BPTT ----------
def lin_grad(w, x, yv, K=None):
    """h_t = w h_{t−1} + x_t，L = ½Σ(h_t − y_t)²；∂L/∂w 只回传 K 步（K=None 为完整 BPTT）"""
    h = np.zeros(len(x) + 1)
    for t in range(len(x)):
        h[t + 1] = w * h[t] + x[t]
    e = h[1:] - yv; g = 0.0
    for t in range(len(x)):
        for j in range(0, t + 1 if K is None else min(t + 1, K)):                       # ∂h_t/∂w = Σ_j w^j h_{t−1−j}
            g += e[t] * w ** j * h[t - j]
    return g
xs = rng.normal(size=300); ys = rng.normal(size=300)
print("[6] 截断 BPTT（线性 RNN，T=300）：截断 K 步的梯度相对误差 " + "；".join(
    f"w={w}: " + ", ".join(f"K={K} {abs(lin_grad(w, xs, ys, K) / lin_grad(w, xs, ys) - 1):.1e}" for K in [5, 20, 80]) for w in [0.5, 0.9, 0.99]))
