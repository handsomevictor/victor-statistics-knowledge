"""B12 神经网络基础 —— 感知机、MLP 的前向 / 反向传播（numpy 手写，梯度用有限差分检查，并与 scikit-learn MLPClassifier
逐步对照）、激活函数与初始化（Xavier / He）、梯度消失、BatchNorm（手写前向 / 反向）、Dropout、万能逼近。
运行：python B12_nn.py   （Python 3.13+，numpy、scikit-learn；环境中没有 PyTorch，见 QUESTIONS.md）
数据均为模拟，非真实数据。
"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier, MLPRegressor

rng = np.random.default_rng(112)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# ---------- 1. 感知机 ----------
def perceptron(X, y, epochs=100):
    w = np.zeros(X.shape[1] + 1); mistakes = 0
    for _ in range(epochs):
        err = 0
        for xi, yi in zip(np.c_[X, np.ones(len(X))], y):
            if yi * (w @ xi) <= 0:
                w += yi * xi; err += 1
        mistakes += err
        if err == 0:
            return w, mistakes, True
    return w, mistakes, False
X = rng.normal(size=(200, 2)); y = np.where(X @ [1, -1] + 0.3 > 0, 1, -1)
keep = np.abs(X @ [1, -1] + 0.3) / np.sqrt(2) > 0.1; X, y = X[keep], y[keep]      # 留出间隔
Xa = np.c_[X, np.ones(len(X))]; R2 = (Xa ** 2).sum(1).max()
w_opt = np.array([1, -1, 0.3]); gamma = (y * (Xa @ w_opt)).min() / np.linalg.norm(w_opt)
w, m, ok = perceptron(X, y)
print(f"[1] 感知机（可分数据，n={len(X)}）：收敛 {ok}，总错误次数 {m} ≤ Novikoff 上界 R²/γ² = {R2 / gamma ** 2:.0f}")
Xx = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); yx = np.array([-1, 1, 1, -1])
print(f"    XOR：100 个 epoch 后收敛 {perceptron(Xx, yx)[2]}（线性不可分）")


# ---------- 2. MLP：前向、反向与梯度检查 ----------
def init(sizes, scheme="xavier", r=rng):
    Ws, bs = [], []
    for a, b in zip(sizes[:-1], sizes[1:]):
        s = {"xavier": np.sqrt(2 / (a + b)), "he": np.sqrt(2 / a), "std1": 1.0, "small": 0.01}[scheme]
        Ws.append(r.normal(0, s, (a, b))); bs.append(np.zeros(b))
    return Ws, bs

def forward(Ws, bs, X, act="tanh"):
    f = {"tanh": np.tanh, "relu": lambda z: np.maximum(z, 0), "sigmoid": sigmoid}[act]
    H = [X]; Z = []
    for l, (W, b) in enumerate(zip(Ws, bs)):
        z = H[-1] @ W + b; Z.append(z)
        H.append(sigmoid(z) if l == len(Ws) - 1 else f(z))
    return H, Z

def backward(Ws, bs, H, Z, y, act="tanh"):
    df = {"tanh": lambda z, h: 1 - h ** 2, "relu": lambda z, h: (z > 0).astype(float), "sigmoid": lambda z, h: h * (1 - h)}[act]
    n = len(y); d = (H[-1] - y[:, None]) / n                              # ∂L/∂z（输出层：sigmoid + 交叉熵）
    gW, gb = [None] * len(Ws), [None] * len(Ws)
    for l in range(len(Ws) - 1, -1, -1):
        gW[l] = H[l].T @ d; gb[l] = d.sum(0)
        if l:
            d = (d @ Ws[l].T) * df(Z[l - 1], H[l])                          # 链式法则：先乘 Wᵀ，再乘激活函数的导数
    return gW, gb

def loss(Ws, bs, X, y, act="tanh"):
    p = forward(Ws, bs, X, act)[0][-1][:, 0]
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

Xm, ym = make_moons(300, noise=0.2, random_state=0)
Ws, bs = init([2, 16, 16, 1])
H, Z = forward(Ws, bs, Xm); gW, gb = backward(Ws, bs, H, Z, ym)
num = np.zeros_like(Ws[1]); eps = 1e-6
for i in range(Ws[1].shape[0]):
    for j in range(Ws[1].shape[1]):
        Ws[1][i, j] += eps; lp = loss(Ws, bs, Xm, ym); Ws[1][i, j] -= 2 * eps; lm = loss(Ws, bs, Xm, ym); Ws[1][i, j] += eps
        num[i, j] = (lp - lm) / (2 * eps)
print(f"[2] 2-16-16-1 MLP（tanh）：反向传播梯度与有限差分的相对误差 {np.linalg.norm(gW[1] - num) / np.linalg.norm(gW[1] + num):.1e}（第 2 层 256 个权重）")

# ---------- 3. 与 scikit-learn MLPClassifier 逐步对照（全批量 SGD，无动量、无正则） ----------
Ws, bs = init([2, 8, 1]); lr = 0.5
sk = MLPClassifier((8,), activation="tanh", solver="sgd", learning_rate_init=lr, momentum=0, alpha=0, batch_size=len(Xm), shuffle=False, max_iter=1)
sk.partial_fit(Xm, ym, classes=[0, 1])
sk.coefs_ = [W.copy() for W in Ws]; sk.intercepts_ = [b.copy() for b in bs]
for _ in range(200):
    H, Z = forward(Ws, bs, Xm); gW, gb = backward(Ws, bs, H, Z, ym)
    Ws = [W - lr * g for W, g in zip(Ws, gW)]; bs = [b - lr * g for b, g in zip(bs, gb)]
    sk.partial_fit(Xm, ym)
diff = max(np.abs(a - b).max() for a, b in zip(Ws + bs, sk.coefs_ + sk.intercepts_))
print(f"[3] 手写全批量梯度下降 200 步 vs sklearn MLPClassifier（solver='sgd'）：参数最大差 {diff:.1e}   训练准确率 手写 {np.mean((forward(Ws, bs, Xm)[0][-1][:, 0] > 0.5) == ym):.3f}  sklearn {sk.score(Xm, ym):.3f}")


# ---------- 4. 初始化与激活函数：深层网络各层激活的标准差 ----------
print("[4] 10 层、每层 256 个单元，输入 N(0,1)：各层激活的标准差（第 1 / 5 / 10 层）与第 1 层梯度范数 / 第 10 层梯度范数")
Xd = rng.normal(size=(500, 256)); yd = (rng.random(500) < 0.5).astype(float)
for act, scheme in [("tanh", "std1"), ("tanh", "small"), ("tanh", "xavier"), ("relu", "xavier"), ("relu", "he"), ("sigmoid", "xavier")]:
    Ws, bs = init([256] * 11 + [1], scheme, np.random.default_rng(0))
    H, Z = forward(Ws, bs, Xd, act); gW, _ = backward(Ws, bs, H, Z, yd, act)
    sd = [H[l].std() for l in (1, 5, 10)]
    print(f"    {act:<7} + {scheme:<6}：激活标准差 {sd[0]:.3g} / {sd[1]:.3g} / {sd[2]:.3g}   梯度范数比（第 1 层 / 第 10 层）{np.linalg.norm(gW[0]) / np.linalg.norm(gW[9]):.3g}")


# ---------- 5. BatchNorm：手写前向 / 反向，梯度检查 ----------
def bn_forward(Zl, g, b, eps=1e-5):
    mu = Zl.mean(0); var = Zl.var(0); xh = (Zl - mu) / np.sqrt(var + eps)
    return g * xh + b, (xh, var, eps)
def bn_backward(dY, g, cache):
    xh, var, eps = cache; n = len(dY); dxh = dY * g
    return (n * dxh - dxh.sum(0) - xh * (dxh * xh).sum(0)) / (n * np.sqrt(var + eps)), (dY * xh).sum(0), dY.sum(0)
Zb = rng.normal(2, 3, (64, 5)); gm = rng.normal(size=5); bt = rng.normal(size=5); Up = rng.normal(size=(64, 5))
out, cache = bn_forward(Zb, gm, bt); dZ, dg, db = bn_backward(Up, gm, cache)
num = np.zeros_like(Zb)
for i in range(64):
    for j in range(5):
        Zb[i, j] += 1e-6; lp = (bn_forward(Zb, gm, bt)[0] * Up).sum(); Zb[i, j] -= 2e-6; lm = (bn_forward(Zb, gm, bt)[0] * Up).sum(); Zb[i, j] += 1e-6
        num[i, j] = (lp - lm) / 2e-6
print(f"[5] BatchNorm 反向传播 vs 有限差分：相对误差 {np.linalg.norm(dZ - num) / np.linalg.norm(dZ + num):.1e}   输出每列均值 {np.abs(out.mean(0) - bt).max():.1e}（= β）、标准差 = |γ| 偏差 {np.abs(out.std(0) - np.abs(gm)).max():.1e}")


# ---------- 6. Dropout 与过拟合（手写 Adam 训练） ----------
def train(X, y, Xt, yt, sizes, drop=0.0, l2=0.0, epochs=2000, lr=0.01, seed=0):
    r = np.random.default_rng(seed); Ws, bs = init(sizes, "he", r); P = Ws + bs
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    for t in range(1, epochs + 1):
        H = [X]; Z = []; masks = []
        for l, (W, b) in enumerate(zip(Ws, bs)):
            z = H[-1] @ W + b; Z.append(z)
            if l == len(Ws) - 1:
                H.append(sigmoid(z))
            else:
                h = np.maximum(z, 0); mk = (r.random(h.shape) > drop) / (1 - drop); masks.append(mk); H.append(h * mk)   # 反向 dropout
        d = (H[-1] - y[:, None]) / len(y); grads = [None] * (2 * len(Ws))
        for l in range(len(Ws) - 1, -1, -1):
            grads[l] = H[l].T @ d + l2 * Ws[l]; grads[len(Ws) + l] = d.sum(0)
            if l:
                d = (d @ Ws[l].T) * masks[l - 1] * (Z[l - 1] > 0)
        for i, (p, g) in enumerate(zip(P, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g
            p -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    acc = lambda A, b: np.mean((forward(Ws, bs, A, "relu")[0][-1][:, 0] > 0.5) == b)
    return acc(X, y), acc(Xt, yt)
Xtr, ytr = make_moons(60, noise=0.3, random_state=1); Xte, yte = make_moons(2000, noise=0.3, random_state=2)
print("[6] 小样本（n=60）双月数据，2-128-128-1 ReLU 网络，Adam 2000 步：")
for drop, l2 in [(0, 0), (0.5, 0), (0, 1e-2)]:
    res = np.mean([train(Xtr, ytr, Xte, yte, [2, 128, 128, 1], drop, l2, seed=s) for s in range(3)], 0)
    print(f"    dropout p={drop:<3} L2={l2:<5}：训练准确率 {res[0]:.3f}   测试准确率 {res[1]:.3f}")

# ---------- 7. 万能逼近：单隐层网络拟合 sin ----------
xs = np.linspace(-np.pi, np.pi, 200)[:, None]; ys = np.sin(2 * xs[:, 0]) + 0.5 * np.cos(5 * xs[:, 0])
print("[7] 单隐层 tanh 网络拟合 sin(2x)+0.5cos(5x)（sklearn MLPRegressor，L-BFGS）：" + "   ".join(
    f"宽度 {h}: MSE {np.mean((MLPRegressor(hidden_layer_sizes=(h,), activation='tanh', solver='lbfgs', max_iter=5000, tol=1e-10, random_state=0).fit(xs, ys).predict(xs) - ys) ** 2):.1e}"
    for h in [2, 5, 10, 20, 50]))
