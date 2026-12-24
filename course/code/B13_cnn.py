"""B13 卷积神经网络 —— 卷积（循环实现 / im2col，与 scipy 对照）、输出尺寸与感受野、卷积层的反向传播（梯度检查）、
平移等变性、参数量对比、numpy 手写小型 CNN 在 sklearn digits 上训练（与 MLP、逻辑回归对比，并做「打乱像素」实验）、一维因果卷积。
运行：python B13_cnn.py   （Python 3.13+，numpy、scipy、scikit-learn；环境中没有 PyTorch，见 QUESTIONS.md）
数据：sklearn 自带的 digits（8×8 手写数字，1797 张）；其余为模拟数据。
"""
import numpy as np
from scipy.signal import correlate2d, convolve2d
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

rng = np.random.default_rng(113)

# ---------- 1. 二维卷积（实为互相关）：循环 vs im2col vs scipy ----------
def conv2d_loop(X, K, stride=1, pad=0):
    X = np.pad(X, pad); k = K.shape[0]; H = (X.shape[0] - k) // stride + 1; W = (X.shape[1] - k) // stride + 1
    out = np.zeros((H, W))
    for i in range(H):
        for j in range(W):
            out[i, j] = np.sum(X[i * stride:i * stride + k, j * stride:j * stride + k] * K)
    return out

def im2col(X, k, stride=1):
    """把每个 k×k 窗口拉成一行：卷积变成一次矩阵乘法（深度学习框架的常用实现）。X: (n, C, H, W)"""
    n, C, H, W = X.shape; Ho = (H - k) // stride + 1; Wo = (W - k) // stride + 1
    i0 = np.repeat(np.arange(k), k); j0 = np.tile(np.arange(k), k)
    i = i0[None, :] + stride * np.repeat(np.arange(Ho), Wo)[:, None]; j = j0[None, :] + stride * np.tile(np.arange(Wo), Ho)[:, None]
    cols = X[:, :, i, j]                                   # (n, C, Ho*Wo, k*k)
    return cols.transpose(0, 2, 1, 3).reshape(n, Ho * Wo, C * k * k), Ho, Wo

X = rng.normal(size=(9, 9)); K = rng.normal(size=(3, 3))
a = conv2d_loop(X, K); b = correlate2d(X, K, mode="valid"); c = convolve2d(X, K[::-1, ::-1], mode="valid")
cols, Ho, Wo = im2col(X[None, None], 3); d = (cols @ K.ravel()).reshape(Ho, Wo)
print(f"[1] 9×9 输入、3×3 核：循环实现 vs scipy.correlate2d 最大差 {np.abs(a - b).max():.1e}；"
      f"vs convolve2d(翻转核) {np.abs(a - c).max():.1e}；im2col 矩阵乘法 {np.abs(a - d).max():.1e}")
print(f"    输出尺寸 ⌊(n+2p−k)/s⌋+1：n=9,k=3 → {a.shape[0]}；p=1 → {conv2d_loop(X, K, pad=1).shape[0]}；s=2 → {conv2d_loop(X, K, stride=2).shape[0]}；p=1,s=2 → {conv2d_loop(X, K, 2, 1).shape[0]}")

# ---------- 2. 感受野：公式 vs 「冲激响应」实测 ----------
def rf_formula(layers):
    r, j = 1, 1                                            # r：感受野；j：累计步长（输出相邻单元在输入上的间距）
    for k, s, dil in layers:
        r += (k - 1) * dil * j; j *= s
    return r
def rf_empirical(layers):
    """从最后一层的一个单元往回追踪：它依赖上一层的哪些位置，再上一层……直到输入（数出依赖集合的大小）。"""
    dep = np.ones(1)
    for k, s, dil in layers[::-1]:
        new = np.zeros((len(dep) - 1) * s + (k - 1) * dil + 1)
        for idx in np.nonzero(dep)[0]:
            for t in range(k):
                new[idx * s + t * dil] = 1
        dep = new
    return int(dep.sum())
cases = {"3 层 3×3": [(3, 1, 1)] * 3, "5×5 一层": [(5, 1, 1)], "3×3 + 2×2 池化(s=2) 交替两次": [(3, 1, 1), (2, 2, 1), (3, 1, 1), (2, 2, 1)],
         "膨胀卷积 d=1,2,4,8（k=2，WaveNet）": [(2, 1, 1), (2, 1, 2), (2, 1, 4), (2, 1, 8)]}
print("[2] 感受野：" + "；".join(f"{name}：公式 {rf_formula(L)}，实测 {rf_empirical(L)}" for name, L in cases.items()))

# ---------- 3. 卷积层的反向传播与梯度检查 ----------
def conv_forward(X, W, b):
    """X: (n, C, H, W)，W: (F, C, k, k) → (n, F, Ho, Wo)"""
    F, C, k, _ = W.shape; cols, Ho, Wo = im2col(X, k)
    out = cols @ W.reshape(F, -1).T + b                    # (n, Ho*Wo, F)
    return out.transpose(0, 2, 1).reshape(len(X), F, Ho, Wo), cols
def conv_backward(dOut, X, W, cols):
    n, F, Ho, Wo = dOut.shape; k = W.shape[2]
    d = dOut.reshape(n, F, -1).transpose(0, 2, 1)          # (n, Ho*Wo, F)
    dW = np.einsum("npf,npq->fq", d, cols).reshape(W.shape); db = d.sum((0, 1))
    dcols = d @ W.reshape(F, -1)                           # (n, Ho*Wo, C*k*k)：再「折回」到输入位置（col2im）
    dX = np.zeros_like(X); C = X.shape[1]
    dcols = dcols.reshape(n, Ho, Wo, C, k, k)
    for i in range(k):
        for j in range(k):
            dX[:, :, i:i + Ho, j:j + Wo] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dX, dW, db
Xc = rng.normal(size=(2, 3, 7, 7)); Wc = rng.normal(size=(4, 3, 3, 3)); bc = rng.normal(size=4); U = rng.normal(size=(2, 4, 5, 5))
out, cols = conv_forward(Xc, Wc, bc); dX, dW, db = conv_backward(U, Xc, Wc, cols)
def num_grad(P, f, eps=1e-6):
    g = np.zeros_like(P)
    for idx in np.ndindex(P.shape):
        o = P[idx]; P[idx] = o + eps; lp = f(); P[idx] = o - eps; lm = f(); P[idx] = o; g[idx] = (lp - lm) / (2 * eps)
    return g
L = lambda: np.sum(conv_forward(Xc, Wc, bc)[0] * U)
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(a + b)
print(f"[3] 卷积层反向传播 vs 有限差分：∂L/∂W 相对误差 {rel(dW, num_grad(Wc, L)):.1e}，∂L/∂X {rel(dX, num_grad(Xc, L)):.1e}")
print(f"    ∂L/∂X 等于「上游梯度与核的 full 卷积（卷积会自动翻转核）」：最大差 {np.abs(dX[0, 0] - sum(convolve2d(U[0, f], Wc[f, 0], mode='full') for f in range(4))).max():.1e}")

# ---------- 4. 平移等变与池化的（近似）不变 ----------
img = np.zeros((16, 16)); img[5:8, 4:10] = 1; img[8:11, 6:8] = 1
Ksob = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float)
f0 = correlate2d(img, Ksob, mode="same"); f1 = correlate2d(np.roll(img, (2, 3), (0, 1)), Ksob, mode="same")
mp = lambda A: A.reshape(8, 2, 8, 2).max((1, 3))
print(f"[4] 平移等变：conv(平移(x)) 与 平移(conv(x)) 的最大差 {np.abs(f1 - np.roll(f0, (2, 3), (0, 1))).max():.1e}；"
      f"全局最大池化后的特征差 {abs(np.maximum(f1, 0).max() - np.maximum(f0, 0).max()):.1e}（完全不变）")
f2 = correlate2d(np.roll(img, (1, 1), (0, 1)), Ksob, mode="same")
print(f"    2×2 最大池化：平移 2 像素后池化图 = 平移 1 格（差 {np.abs(mp(np.maximum(f1 * 0 + correlate2d(np.roll(img, (2, 2), (0, 1)), Ksob, mode='same'), 0)) - np.roll(mp(np.maximum(f0, 0)), (1, 1), (0, 1))).max():.1e}）；"
      f"平移 1 像素时池化图不是简单平移（差 {np.abs(mp(np.maximum(f2, 0)) - mp(np.maximum(f0, 0))).max():.2f}）：池化只带来局部、近似的不变性")

# ---------- 5. 参数量：全连接 vs 卷积 ----------
dense = 28 * 28 * 32 * 28 * 28 + 32 * 28 * 28; conv = 3 * 3 * 1 * 32 + 32
print(f"[5] 28×28 灰度图 → 32 个 28×28 特征图：全连接 {dense:,} 个参数，3×3 卷积 {conv} 个（共享权重 + 局部连接）")
C = 64
print(f"    C={C} 通道：两层 3×3（感受野 5）{2 * 9 * C * C:,} vs 一层 5×5 {25 * C * C:,}；三层 3×3（感受野 7）{3 * 9 * C * C:,} vs 一层 7×7 {49 * C * C:,}（VGG 的论点）")

# ---------- 6. 手写小型 CNN（numpy）vs MLP、逻辑回归：随机平移的数字与「打乱像素」实验 ----------
D = load_digits(); yd = D.target; N = len(yd)
def place(imgs, shifts):                                                               # 把 8×8 数字放进 14×14 画布的 (dy, dx) 位置
    out = np.zeros((len(imgs), 14, 14))
    for t, (im, (dy, dx)) in enumerate(zip(imgs, shifts)):
        out[t, dy:dy + 8, dx:dx + 8] = im / 16.0
    return out
X_center = place(D.images, [(3, 3)] * N); X_shift = place(D.images, rng.integers(0, 7, (N, 2)))
pix = rng.permutation(196)                                                             # 固定的像素置换（对所有图片相同）
X_perm = X_shift.reshape(N, -1)[:, pix].reshape(N, 14, 14)
order = rng.permutation(N); tr, te = order[:1200], order[1200:]

def train_cnn(Xi, y, Xt, yt, F1=8, F2=16, epochs=25, lr=0.01, bs=32, seed=0):
    """14×14 → conv3×3(F1, same) → ReLU → 2×2 最大池化 → 7×7×F1 → conv3×3(F2, same) → ReLU → 全局平均池化 → 全连接 10"""
    r = np.random.default_rng(seed)
    P = [r.normal(0, np.sqrt(2 / 9), (F1, 1, 3, 3)), np.zeros(F1), r.normal(0, np.sqrt(2 / (9 * F1)), (F2, F1, 3, 3)), np.zeros(F2),
         r.normal(0, np.sqrt(1 / F2), (F2, 10)), np.zeros(10)]
    m = [np.zeros_like(q) for q in P]; v = [np.zeros_like(q) for q in P]; t = 0
    pad = lambda A: np.pad(A, ((0, 0), (0, 0), (1, 1), (1, 1)))
    def fwd(Xb):
        n = len(Xb); X0 = pad(Xb[:, None]); Z1, c1 = conv_forward(X0, P[0], P[1]); A1 = np.maximum(Z1, 0)
        Ar = A1.reshape(n, F1, 7, 2, 7, 2); P1 = Ar.max((3, 5)); mask = Ar == P1[:, :, :, None, :, None]
        X1 = pad(P1); Z2, c2 = conv_forward(X1, P[2], P[3]); A2 = np.maximum(Z2, 0); g = A2.mean((2, 3))
        return dict(X0=X0, Z1=Z1, c1=c1, mask=mask, X1=X1, Z2=Z2, c2=c2, g=g, logits=g @ P[4] + P[5])
    for ep in range(epochs):
        for s0 in range(0, len(y), bs):
            idx = np.arange(s0, min(s0 + bs, len(y)))                                  # 每个 epoch 末尾重新打乱顺序
            n = len(idx); c = fwd(Xi[idx])
            pr = np.exp(c["logits"] - c["logits"].max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
            d = pr; d[np.arange(n), y[idx]] -= 1; d /= n                                # softmax + 交叉熵
            gW3 = c["g"].T @ d; gb3 = d.sum(0)
            dA2 = np.broadcast_to((d @ P[4].T)[:, :, None, None] / 49, c["Z2"].shape)     # 全局平均池化：梯度均分到 7×7
            dX1, gW2, gb2 = conv_backward(dA2 * (c["Z2"] > 0), c["X1"], P[2], c["c2"])
            dP1 = dX1[:, :, 1:-1, 1:-1]
            dA1 = (c["mask"] * dP1[:, :, :, None, :, None]).reshape(n, F1, 14, 14)      # 最大池化：梯度只回到窗口最大值
            _, gW1, gb1 = conv_backward(dA1 * (c["Z1"] > 0), c["X0"], P[0], c["c1"])
            t += 1
            for k, g in enumerate([gW1, gb1, gW2, gb2, gW3, gb3]):
                m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g
                P[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        perm = r.permutation(len(y)); Xi, y = Xi[perm], y[perm]
    return np.mean(fwd(Xt)["logits"].argmax(1) == yt), sum(q.size for q in P)

print("[6] digits 放进 14×14 画布（1200 训练 / 597 测试），测试准确率：      居中      随机平移   随机平移 + 打乱像素")
for name in ["CNN", "MLP", "逻辑回归"]:
    row = []
    for Xi in [X_center, X_shift, X_perm]:
        if name == "CNN":
            a_te, npar = train_cnn(Xi[tr], yd[tr], Xi[te], yd[te])
        else:
            mdl = MLPClassifier(hidden_layer_sizes=(64,), max_iter=800, random_state=0) if name == "MLP" else LogisticRegression(max_iter=3000)
            mdl.fit(Xi[tr].reshape(len(tr), -1), yd[tr]); a_te = mdl.score(Xi[te].reshape(len(te), -1), yd[te])
            npar = sum(c.size for c in mdl.coefs_) + sum(c.size for c in mdl.intercepts_) if name == "MLP" else mdl.coef_.size + mdl.intercept_.size
        row.append(a_te)
    print(f"    {name:<6}（{npar:>6} 个参数）                              {row[0]:.3f}     {row[1]:.3f}      {row[2]:.3f}")

# ---------- 7. 一维卷积：技术指标就是固定的卷积核；因果与膨胀 ----------
p = np.cumsum(rng.normal(0, 1, 300)) + 100
ma = np.convolve(p, np.ones(10) / 10, mode="valid")
ma_loop = np.array([p[t - 9:t + 1].mean() for t in range(9, 300)])
mom = np.convolve(p, np.r_[1, np.zeros(9), -1], mode="valid")                          # 动量 p_t − p_{t−10}（numpy 的 convolve 会翻转核）
print(f"[7] 10 日均线 = 与 [1/10]*10 卷积（与逐日平均的差 {np.abs(ma - ma_loop).max():.1e}）；10 日动量 = 与 [1,0,…,0,−1] 卷积（差 {np.abs(mom - (p[10:] - p[:-10])).max():.1e}）")
print(f"    因果膨胀卷积（k=2，d=1,2,…,2^(L−1)）：L 层的感受野 = 2^L，" + "，".join(f"L={L}: {rf_formula([(2, 1, 2 ** i) for i in range(L)])}" for L in [4, 6, 8, 10]) + "（参数随层数线性增长）")
