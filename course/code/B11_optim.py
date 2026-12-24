"""B11 优化方法 —— 梯度下降的收敛速度与条件数、动量 / Nesterov、SGD 与学习率调度、AdaGrad / RMSProp / Adam
（手写 vs scikit-learn 内部的优化器实现）、Rosenbrock 函数上的比较、牛顿法与 L-BFGS、鞍点。
运行：python B11_optim.py   （Python 3.13+，numpy、scipy、scikit-learn）
数据：scikit-learn 自带的乳腺癌数据（load_breast_cancer，569 × 30）与模拟函数。
"""
import numpy as np
from scipy.optimize import minimize, rosen, rosen_der
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer, SGDOptimizer
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(111)

# ---------- 1. 二次函数上的梯度下降：条件数决定速度 ----------
def gd_quad(lam, eta, x0, iters, beta=0.0, nesterov=False):
    x = x0.copy(); v = np.zeros_like(x); hist = [0.5 * np.sum(lam * x ** 2)]
    for _ in range(iters):
        g = lam * (x + beta * v) if nesterov else lam * x
        v = beta * v - eta * g; x = x + v; hist.append(0.5 * np.sum(lam * x ** 2))
    return np.array(hist)
print("[1] f(x) = ½ Σ λ_i x_i²，λ ∈ [1, κ]（50 维），步长 η = 2/(L+μ)：")
for kappa in [10, 100, 1000]:
    lam = np.linspace(1, kappa, 50); x0 = np.ones(50)
    h = gd_quad(lam, 2 / (kappa + 1), x0, 20000)
    rate_obs = (h[200] / h[100]) ** (1 / 100)                                  # f 的每步缩减 = 速率²
    print(f"    κ={kappa:<5} 理论 ‖x‖ 每步收缩 (κ−1)/(κ+1) = {(kappa - 1) / (kappa + 1):.4f}   实测 {np.sqrt(rate_obs):.4f}   "
          f"到 f < 1e-6·f₀ 需 {np.argmax(h < 1e-6 * h[0])} 步")

# ---------- 2. 动量：最优参数下速率 (√κ−1)/(√κ+1) ----------
print("[2] 重球动量（Polyak）与 Nesterov，κ = 100：")
kappa = 100; lam = np.linspace(1, kappa, 50); x0 = np.ones(50)
eta_hb = 4 / (np.sqrt(kappa) + 1) ** 2; beta_hb = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2
for name, h in [("GD η=2/(L+μ)", gd_quad(lam, 2 / (kappa + 1), x0, 400)),
                ("重球（最优 η, β）", gd_quad(lam, eta_hb, x0, 400, beta_hb)),
                ("Nesterov η=1/L, β=(√κ−1)/(√κ+1)", gd_quad(lam, 1 / kappa, x0, 400, (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1), True))]:
    print(f"    {name:<34} 到 f < 1e-6·f₀ 需 {np.argmax(h < 1e-6 * h[0])} 步")
print(f"    理论收缩：GD {(kappa - 1) / (kappa + 1):.4f}/步（约 {np.log(1e-3) / np.log((kappa - 1) / (kappa + 1)):.0f} 步使 ‖x‖ 缩小 1000 倍），"
      f"动量 {(np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1):.4f}/步（约 {np.log(1e-3) / np.log((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)):.0f} 步）")

# ---------- 3. 逻辑回归：GD、SGD 与学习率调度 ----------
X, y = load_breast_cancer(return_X_y=True); X = StandardScaler().fit_transform(X); X = np.c_[np.ones(len(X)), X]; n, p = X.shape
lam_reg = 1e-2
loss = lambda w: np.mean(np.logaddexp(0, X @ w) - y * (X @ w)) + 0.5 * lam_reg * w[1:] @ w[1:]
def grad(w, idx=None):
    Xi, yi = (X, y) if idx is None else (X[idx], y[idx])
    g = Xi.T @ (1 / (1 + np.exp(-Xi @ w)) - yi) / len(yi); g[1:] += lam_reg * w[1:]; return g
sk = LogisticRegression(C=1 / (lam_reg * n), tol=1e-12, max_iter=10000).fit(X[:, 1:], y)
w_star = np.r_[sk.intercept_, sk.coef_.ravel()]; f_star = loss(w_star)
r = minimize(loss, np.zeros(p), jac=grad, method="L-BFGS-B", options={"gtol": 1e-12, "maxiter": 5000})
print(f"[3] 乳腺癌逻辑回归（L2，λ={lam_reg}）：sklearn 最优损失 {f_star:.8f}   scipy L-BFGS {r.fun:.8f}（{r.nit} 次迭代）")

def run_sgd(eta0, batch, epochs, sched, seed=0):
    r_ = np.random.default_rng(seed); w = np.zeros(p); t = 0; T = epochs * (n // batch); out = []
    for ep in range(epochs):
        perm = r_.permutation(n)
        for b in range(n // batch):
            eta = {"常数": eta0, "1/t": eta0 / (1 + t / (n // batch)), "余弦": 0.5 * eta0 * (1 + np.cos(np.pi * t / T)),
                   "阶梯": eta0 * 0.1 ** (ep // (epochs // 3))}[sched]
            w -= eta * grad(w, perm[b * batch:(b + 1) * batch]); t += 1
        out.append(loss(w) - f_star)
    return np.array(out)
gd = [np.zeros(p)]
for _ in range(300):
    gd.append(gd[-1] - 0.5 * grad(gd[-1]))
print(f"    全批量 GD（η=0.5）300 步后损失差 {loss(gd[-1]) - f_star:.2e}")
for sched in ["常数", "1/t", "阶梯", "余弦"]:
    res = np.mean([run_sgd(0.5, 16, 30, sched, s) for s in range(5)], 0)
    print(f"    SGD 批量 16，η₀=0.5，{sched:<3}：第 5 / 15 / 30 个 epoch 后平均损失差 {res[4]:.2e} / {res[14]:.2e} / {res[29]:.2e}")
for B in [4, 32, 256]:
    res = np.mean([run_sgd(0.1, B, 30, "常数", s) for s in range(5)], 0)
    print(f"    SGD 常数 η=0.1，批量 {B:<3}：30 个 epoch 后损失差 {res[-1]:.2e}（每个 epoch {n // B} 次更新）")


# ---------- 4. 自适应方法：手写 vs scikit-learn 的 Adam / SGD(Nesterov) 实现 ----------
def adam_hand(w, gfun, steps, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m = np.zeros_like(w); v = np.zeros_like(w); w = w.copy(); traj = []
    for t in range(1, steps + 1):
        g = gfun(w); m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        w -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps); traj.append(w.copy())
    return np.array(traj)
w0 = rng.normal(size=p) * 0.1
traj = adam_hand(w0, grad, 200, lr=0.05)
ws = [w0.copy()]; opt = AdamOptimizer(ws, learning_rate_init=0.05); sk_traj = []
for _ in range(200):
    opt.update_params(ws, [grad(ws[0])]); sk_traj.append(ws[0].copy())
print(f"[4] 手写 Adam vs sklearn AdamOptimizer（200 步）：轨迹最大差 {np.abs(traj - np.array(sk_traj)).max():.1e}   最终损失差 {loss(traj[-1]) - f_star:.2e}")
wn = [w0.copy()]; optn = SGDOptimizer(wn, learning_rate_init=0.1, momentum=0.9, nesterov=True); w_h = w0.copy(); vel = np.zeros(p)
for _ in range(200):
    optn.update_params(wn, [grad(wn[0])])
    g = grad(w_h); vel = 0.9 * vel - 0.1 * g; w_h = w_h + 0.9 * vel - 0.1 * g          # sklearn 的 Nesterov 形式
print(f"    手写 Nesterov（sklearn 的「先走动量再修正」形式）vs sklearn SGDOptimizer：最大差 {np.abs(w_h - wn[0]).max():.1e}")


# ---------- 5. Rosenbrock 函数 ----------
def optimize(name, x0, steps, lr):
    x = np.array(x0, float); m = np.zeros(2); v = np.zeros(2); G = np.zeros(2); hist = [rosen(x)]
    for t in range(1, steps + 1):
        g = rosen_der(x)
        if name == "GD":
            x -= lr * g
        elif name == "动量":
            m = 0.9 * m - lr * g; x += m
        elif name == "Nesterov":
            g = rosen_der(x + 0.9 * m); m = 0.9 * m - lr * g; x += m
        elif name == "AdaGrad":
            G += g * g; x -= lr * g / (np.sqrt(G) + 1e-8)
        elif name == "RMSProp":
            v = 0.9 * v + 0.1 * g * g; x -= lr * g / (np.sqrt(v) + 1e-8)
        elif name == "Adam":
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g; x -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        hist.append(rosen(x))
        if not np.isfinite(hist[-1]):
            break
    return x, np.array(hist)
print("[5] Rosenbrock f=(1−x)²+100(y−x²)²，起点 (−1.5, 2)，最小值 (1,1)：")
for name, lr in [("GD", 1e-3), ("动量", 2e-4), ("Nesterov", 2e-4), ("AdaGrad", 0.5), ("RMSProp", 1e-2), ("Adam", 5e-2)]:
    xf, h = optimize(name, [-1.5, 2], 5000, lr)
    hit = np.argmax(h < 1e-6) if np.any(h < 1e-6) else None
    print(f"    {name:<8}（η={lr:g}）：5000 步后 f={h[-1]:.2e}，x=({xf[0]:.4f}, {xf[1]:.4f})   过程中最小 f={h.min():.1e}   f<1e-6 用了 {hit if hit else '>5000'} 步")
from scipy.optimize import rosen_hess
for meth in ["BFGS", "trust-exact"]:
    rr = minimize(rosen, [-1.5, 2], jac=rosen_der, hess=rosen_hess if meth == "trust-exact" else None, method=meth)
    print(f"    {meth:<11}（{'拟牛顿' if meth == 'BFGS' else '牛顿 + 信赖域'}）：{rr.nit} 次迭代，f={rr.fun:.2e}，梯度计算 {rr.njev} 次")

# ---------- 6. 鞍点：f = x² − y² + y⁴/4 ----------
print("[6] 鞍点 f=x²−y²+y⁴/4（原点为鞍点，极小值在 y=±√2）：从 (1, 1e-8) 出发，GD η=0.05：")
for noise in [0.0, 1e-3]:
    r_ = np.random.default_rng(0); z = np.array([1.0, 1e-8]); esc = None
    for t in range(2000):
        g = np.array([2 * z[0], -2 * z[1] + z[1] ** 3]) + noise * r_.normal(size=2); z -= 0.05 * g
        if esc is None and abs(z[1]) > 1:
            esc = t
    print(f"    梯度噪声 σ={noise:g}：{'第 ' + str(esc) + ' 步离开鞍点' if esc else '2000 步内未离开'}，最终 (x, y)=({z[0]:.3f}, {z[1]:.3f})")
