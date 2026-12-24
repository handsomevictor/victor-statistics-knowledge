"""B16 生成模型 —— 线性高斯隐变量模型的 ELBO 与 KL 间隙、重参数化 vs 得分函数梯度的方差、
numpy 手写训练的 VAE（8×8 手写数字，2 维隐空间；解码器权重导出给网页的隐空间插值图）、
一维 GAN（非饱和损失 vs 极小极大损失）、扩散模型（前向闭式、Tweedie 公式、用解析得分做 DDPM / DDIM 采样、记忆化）。
运行：python B16_generative.py   （Python 3.13+，numpy、scikit-learn；环境中没有 PyTorch，见 QUESTIONS.md）
数据：sklearn 自带的 digits；其余为模拟数据。
"""
import json, pathlib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(116)
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(a + b)

# ---------- 1. 线性高斯隐变量模型：ELBO = log p(x) − KL(q ‖ p(z|x)) ----------
w, s2, x = 2.0, 0.5, 1.5                                                         # z ~ N(0,1)，x | z ~ N(wz, σ²)
logpx = -0.5 * np.log(2 * np.pi * (w**2 + s2)) - x**2 / (2 * (w**2 + s2))         # 边缘分布 x ~ N(0, w² + σ²)
post_v = 1 / (1 + w**2 / s2); post_m = post_v * w * x / s2                         # 后验 z | x ~ N(m*, v*)
def elbo(m, v):
    return -0.5 * np.log(2 * np.pi * s2) - ((x - w * m) ** 2 + w**2 * v) / (2 * s2) - 0.5 * (m**2 + v - 1 - np.log(v))
kl_post = lambda m, v: 0.5 * (v / post_v + (m - post_m) ** 2 / post_v - 1 - np.log(v / post_v))
z = 0.3 + np.sqrt(0.4) * rng.normal(size=400_000)                                  # 蒙特卡罗 ELBO（q = N(0.3, 0.4)）
mc = np.mean(-0.5 * np.log(2 * np.pi * s2) - (x - w * z) ** 2 / (2 * s2) - 0.5 * np.log(2 * np.pi) - z**2 / 2
             + 0.5 * np.log(2 * np.pi * 0.4) + (z - 0.3) ** 2 / (2 * 0.4))
print(f"[1] 线性高斯模型（w={w}, σ²={s2}, x={x}）：log p(x) = {logpx:.4f}；后验 N({post_m:.4f}, {post_v:.4f})")
print(f"    q = 后验时 ELBO = {elbo(post_m, post_v):.4f}（等于 log p(x)）；q = N(0.3, 0.4) 时 ELBO = {elbo(0.3, 0.4):.4f}，"
      f"蒙特卡罗 {mc:.4f}，log p(x) − ELBO = {logpx - elbo(0.3, 0.4):.4f} = KL(q‖后验) {kl_post(0.3, 0.4):.4f}")

# ---------- 2. 梯度估计：∂/∂μ E_{z~N(μ,1)}[z²] = 2μ ----------
mu, n = 1.0, 100_000
e = rng.normal(size=n); zz = mu + e
g_rep = 2 * zz                                                                    # 重参数化：z = μ + ε，对 μ 求导
g_sf = zz**2 * (zz - mu)                                                          # 得分函数（REINFORCE）：f(z) ∂log q/∂μ
g_sfb = (zz**2 - np.mean(zz**2)) * (zz - mu)                                      # 加基线（减去 f 的均值）
print(f"[2] ∂/∂μ E[z²] 的真值 {2 * mu:.1f}；均值：重参数化 {g_rep.mean():.3f}，得分函数 {g_sf.mean():.3f}，带基线 {g_sfb.mean():.3f}")
print(f"    单样本方差：重参数化 {g_rep.var():.2f}，得分函数 {g_sf.var():.2f}，带基线 {g_sfb.var():.2f}")

# ---------- 3. VAE：8×8 手写数字，2 维隐空间 ----------
D = load_digits(); Xd = D.data / 16.0; yd = D.target                               # 像素缩放到 [0, 1]，用伯努利（交叉熵）似然
dx, dh, dz = 64, 128, 2
sig = lambda a: 1 / (1 + np.exp(-a))
def init(r):
    g = lambda a, b: r.normal(0, a ** -0.5, (a, b))
    return {"W1": g(dx, dh), "b1": np.zeros(dh), "Wm": g(dh, dz), "bm": np.zeros(dz), "Wv": 0.1 * g(dh, dz), "bv": np.zeros(dz),
            "W3": g(dz, dh), "b3": np.zeros(dh), "W4": g(dh, dx), "b4": np.zeros(dx)}
def vae(P, X, eps, grad=True):
    """返回 −ELBO（每张图平均）、重构项、KL 与梯度。编码器 64→128(ReLU)→(μ, log σ²)，解码器 2→128(ReLU)→64(sigmoid)"""
    H = np.maximum(X @ P["W1"] + P["b1"], 0); m = H @ P["Wm"] + P["bm"]; lv = H @ P["Wv"] + P["bv"]
    sd = np.exp(0.5 * lv); Z = m + sd * eps                                         # 重参数化
    H2 = np.maximum(Z @ P["W3"] + P["b3"], 0); L = H2 @ P["W4"] + P["b4"]
    rec = np.sum(np.logaddexp(0, L) - X * L, 1)                                      # 伯努利负对数似然 = 带 logits 的交叉熵
    kl = 0.5 * np.sum(m**2 + sd**2 - 1 - lv, 1)                                      # KL(N(μ, σ²) ‖ N(0, I)) 闭式
    nb = len(X); loss = np.mean(rec + kl)
    if not grad:
        return loss, rec.mean(), kl.mean()
    dL = (sig(L) - X) / nb; g = {"W4": H2.T @ dL, "b4": dL.sum(0)}; dH2 = dL @ P["W4"].T * (H2 > 0)
    g["W3"] = Z.T @ dH2; g["b3"] = dH2.sum(0); dZ = dH2 @ P["W3"].T
    dm = dZ + m / nb; dlv = dZ * eps * sd * 0.5 + 0.5 * (sd**2 - 1) / nb             # 重构项经 Z 回传，KL 项直接求导
    g["Wm"] = H.T @ dm; g["bm"] = dm.sum(0); g["Wv"] = H.T @ dlv; g["bv"] = dlv.sum(0)
    dH = (dm @ P["Wm"].T + dlv @ P["Wv"].T) * (H > 0); g["W1"] = X.T @ dH; g["b1"] = dH.sum(0)
    return loss, g
def num_grad(A, f, eps=1e-6):
    gr = np.zeros_like(A)
    for idx in np.ndindex(A.shape):
        o = A[idx]; A[idx] = o + eps; lp = f(); A[idx] = o - eps; lm = f(); A[idx] = o; gr[idx] = (lp - lm) / (2 * eps)
    return gr
r = np.random.default_rng(0); P = init(r)
Xc, ec = Xd[:5], r.normal(size=(5, dz)); _, gc = vae(P, Xc, ec); f = lambda: vae(P, Xc, ec, grad=False)[0]
print(f"[3] VAE 手写反向传播 vs 有限差分：W_μ {rel(gc['Wm'], num_grad(P['Wm'], f)):.1e}，W_logσ² {rel(gc['Wv'], num_grad(P['Wv'], f)):.1e}，"
      f"b₃ {rel(gc['b3'], num_grad(P['b3'], f)):.1e}")
M_ = {k: np.zeros_like(v) for k, v in P.items()}; V_ = {k: np.zeros_like(v) for k, v in P.items()}
for t in range(1, 6001):
    idx = r.integers(0, len(Xd), 128); loss, g = vae(P, Xd[idx], r.normal(size=(128, dz)))
    for k in P:
        M_[k] = 0.9 * M_[k] + 0.1 * g[k]; V_[k] = 0.999 * V_[k] + 0.001 * g[k] ** 2
        P[k] -= 2e-3 * (M_[k] / (1 - 0.9**t)) / (np.sqrt(V_[k] / (1 - 0.999**t)) + 1e-8)
    if t in (200, 6000):
        lo, re_, kl_ = vae(P, Xd, np.random.default_rng(3).normal(size=(len(Xd), dz)), grad=False)
        print(f"    Adam 第 {t} 步：全数据 −ELBO = {lo:.2f}（重构 {re_:.2f} + KL {kl_:.2f}）每张图")
mu_z = np.maximum(Xd @ P["W1"] + P["b1"], 0) @ P["Wm"] + P["bm"]                  # 编码器均值作为二维表示
dec = lambda Z: sig(np.maximum(Z @ P["W3"] + P["b3"], 0) @ P["W4"] + P["b4"])
pca = PCA(2).fit(Xd); Zp = pca.transform(Xd)
mse_v, mse_p = np.mean((dec(mu_z) - Xd) ** 2), np.mean((pca.inverse_transform(Zp) - Xd) ** 2)
knn = lambda Z_: cross_val_score(KNeighborsClassifier(5), Z_, yd, cv=5).mean()
print(f"    二维表示的重构均方误差：VAE {mse_v:.4f}，PCA {mse_p:.4f}；5-近邻分类准确率（5 折）：VAE 隐空间 {knn(mu_z):.3f}，PCA 前两维 {knn(Zp):.3f}")
i0, i1 = np.where(yd == 0)[0][0], np.where(yd == 1)[0][0]                          # 一个 0 与一个 1 之间插值
pr_ = np.random.default_rng(4).integers(0, len(Xd), (300, 2)); pr_ = pr_[yd[pr_[:, 0]] != yd[pr_[:, 1]]]    # 不同数字之间的随机配对
nn_d = lambda A: np.sqrt(((A[:, None] - Xd[None]) ** 2).sum(-1)).min(1)          # 到最近一张真实图像的距离：衡量「像不像一张数字」
mid_pix = 0.5 * (Xd[pr_[:, 0]] + Xd[pr_[:, 1]]); mid_lat = dec(0.5 * (mu_z[pr_[:, 0]] + mu_z[pr_[:, 1]]))
print(f"    {len(pr_)} 对不同数字的插值中点到最近真实图像的平均距离：像素空间 {nn_d(mid_pix).mean():.2f}（两张图叠加的重影），"
      f"隐空间 {nn_d(mid_lat).mean():.2f}；作为参照，VAE 重构训练图像 {nn_d(dec(mu_z[:300])).mean():.2f}")
z_prior = np.random.default_rng(5).normal(size=(2000, dz))
print(f"    从先验 N(0, I) 采样 2000 张：与最近训练图像的平均距离 {nn_d(dec(z_prior)).mean():.2f}（训练图像自身重构 {nn_d(dec(mu_z[:2000])).mean():.2f}）")
sel = np.random.default_rng(6).choice(len(Xd), 600, replace=False)
out = pathlib.Path(__file__).with_name("B16_vae_weights.json"); Pr = {k: np.round(P[k], 5) for k in ["W3", "b3", "W4", "b4"]}
zc = np.array([[0.5, -1.0]]); chk = sig(np.maximum(zc @ Pr["W3"] + Pr["b3"], 0) @ Pr["W4"] + Pr["b4"])[0]
out.write_text(json.dumps({k: v.tolist() for k, v in Pr.items()} | {"mu": np.round(mu_z[sel], 3).tolist(), "y": yd[sel].tolist(),
               "img": "".join(chr(97 + int(v)) for v in D.data[sel].ravel()), "check": {"z": zc[0].tolist(), "x": np.round(chk, 6).tolist()}}))
print(f"    解码器权重与 600 张图的隐变量已写入 {out.name}（网页图 3、图 4 使用）")

# ---------- 4. 一维 GAN ----------
def mixture(r, n, modes=(-2.0, 2.0), s=0.5):                                      # 真实分布：等权高斯混合
    return r.choice(modes, n) + s * r.normal(size=n)
def gan(seed, loss="ns", modes=(-2.0, 2.0), s=0.5, steps=3000, nb=128):
    r = np.random.default_rng(seed); h = 16
    G = {"A": r.normal(0, 1, (1, h)), "a": np.zeros(h), "B": r.normal(0, h**-0.5, (h, 1)), "b": np.zeros(1)}
    Dn = {"A": r.normal(0, 1, (1, 32)), "a": np.zeros(32), "B": r.normal(0, 32**-0.5, (32, 1)), "b": np.zeros(1)}
    def fwd(N, x):
        Hh = np.tanh(x @ N["A"] + N["a"]); return Hh, Hh @ N["B"] + N["b"]
    def back(N, x, Hh, dout):                                                     # 两层 tanh 网络的反向传播
        g = {"B": Hh.T @ dout, "b": dout.sum(0)}; dH = dout @ N["B"].T * (1 - Hh**2); g["A"] = x.T @ dH; g["a"] = dH.sum(0)
        return g, dH @ N["A"].T
    opt = {id(N): ({k: np.zeros_like(v) for k, v in N.items()}, {k: np.zeros_like(v) for k, v in N.items()}) for N in (G, Dn)}
    def adam(N, g, t, lr=2e-3):
        Mo, Vo = opt[id(N)]
        for k in N:
            Mo[k] = 0.5 * Mo[k] + 0.5 * g[k]; Vo[k] = 0.999 * Vo[k] + 0.001 * g[k] ** 2
            N[k] -= lr * (Mo[k] / (1 - 0.5**t)) / (np.sqrt(Vo[k] / (1 - 0.999**t)) + 1e-8)
    for t in range(1, steps + 1):
        z = r.normal(size=(nb, 1)); Hg, xf = fwd(G, z); xr = mixture(r, nb, modes, s)[:, None]
        Hr, lr_ = fwd(Dn, xr); Hf, lf = fwd(Dn, xf)                                 # D 最大化 log D(x) + log(1 − D(G(z)))
        gr, _ = back(Dn, xr, Hr, (sig(lr_) - 1) / nb); gf, _ = back(Dn, xf, Hf, sig(lf) / nb)
        adam(Dn, {k: gr[k] + gf[k] for k in gr}, t)
        Hf, lf = fwd(Dn, xf)
        dl = -(1 - sig(lf)) / nb if loss == "ns" else -sig(lf) / nb                  # 非饱和：−log D(G(z))；极小极大：log(1 − D(G(z)))
        _, dx_ = back(Dn, xf, Hf, dl); gG, _ = back(G, z, Hg, dx_); adam(G, gG, t)
    xs = fwd(G, np.random.default_rng(99).normal(size=(20000, 1)))[1].ravel()
    return np.array([np.mean(np.abs(xs - m) < 3 * s) for m in modes])           # 每个峰 ±3σ 内的生成样本比例
print("[4] 一维 GAN（生成器 1→16→1，判别器 1→32→1，tanh，Adam）；生成样本落在各个峰 ±3σ 内的比例，「覆盖」= 至少 10%：")
for modes, s_ in [((-2.0, 2.0), 0.5), ((-4.0, -2.0, 0.0, 2.0, 4.0), 0.25)]:
    for lo_ in ["ns", "mm"]:
        fr = np.array([gan(sd, lo_, modes, s_, steps=4000) for sd in range(6)]); cov = (fr >= 0.1).sum(1)
        print(f"    {len(modes)} 个峰，{'非饱和损失' if lo_ == 'ns' else '极小极大损失'}（6 个种子）：覆盖的峰数 {' '.join(map(str, cov))}；"
              f"落在峰内的样本比例 {fr.sum(1).mean():.2f}（真实约 0.997）")
d_ = np.array([1e-4, 1e-2, 0.5])                                                  # 判别器对假样本的输出 D(G(z))
print(f"    D(G(z)) = {d_}：∂/∂logit 的大小，极小极大 log(1 − D) 为 {d_.round(4)}，非饱和 −log D 为 {(1 - d_).round(4)}（训练初期 D 很自信时前者几乎为 0）")

# ---------- 5. 扩散模型 ----------
T = 200; beta = np.linspace(1e-4, 0.06, T); alpha = 1 - beta; abar = np.cumprod(alpha)
x0 = np.array([1.0, -0.5]); xs = np.tile(x0, (100_000, 1))
for t in range(60):                                                               # 逐步加噪 60 步
    xs = np.sqrt(alpha[t]) * xs + np.sqrt(beta[t]) * rng.normal(size=xs.shape)
print(f"[5] 前向过程 q(x_t | x_0) = N(√ᾱ_t x_0, (1 − ᾱ_t) I)：t = 60 时模拟均值 {xs.mean(0).round(4)}，闭式 {(np.sqrt(abar[59]) * x0).round(4)}；"
      f"模拟方差 {xs.var(0).mean():.4f}，闭式 {1 - abar[59]:.4f}；ᾱ_T = {abar[-1]:.4f}")
# Tweedie：E[x_0 | x_t] = (x_t + (1 − ᾱ) ∇log p_t(x_t)) / √ᾱ（一维两峰数据，蒙特卡罗分箱对照）
tt = 40; a_ = abar[tt]; x0s = mixture(rng, 6_000_000); xt = np.sqrt(a_) * x0s + np.sqrt(1 - a_) * rng.normal(size=x0s.size)
def score1d(x, a, mus=(-2, 2), s=0.5):
    v = a * s**2 + 1 - a; lw = np.array([-(x - np.sqrt(a) * m) ** 2 / (2 * v) for m in mus]); wgt = np.exp(lw - lw.max(0)); wgt /= wgt.sum(0)
    return sum(wgt[k] * (np.sqrt(a) * mus[k] - x) / v for k in range(len(mus)))
for q in [-1.0, 0.8, 1.5]:
    msk = np.abs(xt - q) < 0.005
    print(f"    Tweedie（t = {tt}, x_t = {q:+.1f}）：蒙特卡罗 E[x_0 | x_t] = {x0s[msk].mean():+.4f}，公式 {(q + (1 - a_) * score1d(q, a_)) / np.sqrt(a_):+.4f}")
# 二维螺旋数据：用「训练集 + 高斯平滑 σ_d」的解析得分代替神经网络
def spiral(r, n):
    u = np.sqrt(r.random(n)); th = 3.5 * np.pi * u
    return np.c_[u * np.cos(th), u * np.sin(th)] * 1.6 + 0.04 * r.normal(size=(n, 2))
train = spiral(np.random.default_rng(11), 300)
def eps_hat(x, t, sd):
    """ε̂(x_t) = −√(1 − ᾱ_t) ∇log p_t(x_t)，p_t = 训练点高斯混合加噪后的分布（解析）"""
    a = abar[t]; v = a * sd**2 + 1 - a; d = np.sqrt(a) * train[None] - x[:, None]
    lw = -(d**2).sum(-1) / (2 * v); wgt = np.exp(lw - lw.max(1, keepdims=True)); wgt /= wgt.sum(1, keepdims=True)
    return -np.sqrt(1 - a) * (wgt[..., None] * d).sum(1) / v
def sample(n, sd, mode="ddpm", steps=T, seed=0):
    r = np.random.default_rng(seed); x = r.normal(size=(n, 2)); ts = np.linspace(T - 1, 0, steps).round().astype(int)
    for i, t in enumerate(ts):
        e_ = eps_hat(x, t, sd)
        if mode == "ddpm":
            x = (x - beta[t] / np.sqrt(1 - abar[t]) * e_) / np.sqrt(alpha[t]) + (np.sqrt(beta[t]) * r.normal(size=x.shape) if t > 0 else 0)
        else:                                                                     # DDIM（η = 0，确定性），可以跳步
            ap = abar[ts[i + 1]] if i + 1 < len(ts) else 1.0; x0h = (x - np.sqrt(1 - abar[t]) * e_) / np.sqrt(abar[t])
            x = np.sqrt(ap) * x0h + np.sqrt(1 - ap) * e_
    return x
def energy(A, B):                                                                 # 能量距离：两个分布相同时为 0
    dd = lambda U, W: np.sqrt(((U[:, None] - W[None]) ** 2).sum(-1)).mean()
    return 2 * dd(A, B) - dd(A, A) - dd(B, B)
fresh = spiral(np.random.default_rng(12), 600); nnt = lambda A: np.sqrt(((A[:, None] - train[None]) ** 2).sum(-1)).min(1)
print(f"    二维螺旋（300 个训练点）；新抽的真实样本到最近训练点的中位距离 {np.median(nnt(fresh)):.3f}，与真实分布的能量距离 {energy(fresh, spiral(np.random.default_rng(13), 600)):.4f}")
for sd, mode, steps in [(0.001, "ddpm", 200), (0.08, "ddpm", 200), (0.08, "ddim", 200), (0.08, "ddim", 20), (0.08, "ddim", 5)]:
    smp = sample(600, sd, mode, steps)
    print(f"    σ_d = {sd:<5} {mode.upper():4} {steps:3d} 步：到最近训练点的中位距离 {np.median(nnt(smp)):.3f}，能量距离 {energy(smp, fresh):.4f}")
