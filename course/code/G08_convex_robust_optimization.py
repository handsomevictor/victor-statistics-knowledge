"""G08 凸优化、对偶与鲁棒组合：凸性与条件数、拉格朗日对偶与 Slater 条件、KKT 与影子价格、
近端算子与 ISTA / FISTA、ADMM、鲁棒优化（盒 / 椭球不确定集）、Wasserstein 分布鲁棒优化与正则化的等价、
组合：Ledoit–Wolf + 鲁棒均值 + 约束的样本外比较，以及在回测上调参的陷阱。

只用 numpy / scipy / scikit-learn。场景：带杠杆上限与流动性上限的加密组合、因子筛选的 Lasso。
全部数据由模拟生成，参数只给量级（如年化波动 50–80%），数值只说明方法，不代表任何真实市场。
"""
import time
import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import Lasso
from sklearn.covariance import LedoitWolf

np.set_printoptions(precision=4, suppress=True)
T0 = time.process_time()


# ---------------------------------------------------------------- 通用小工具
def soft(v, t):
    """软阈值 = t‖·‖₁ 的近端算子。"""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def proj_capped_simplex(v, u, s=1.0):
    """投影到 {w : 1ᵀw = s, 0 ≤ w ≤ u}：h(τ)=Σclip(v−τ,0,u) 分段线性单调，在断点上找 h(τ)=s 再线性插值。"""
    bp = np.sort(np.concatenate([v - u, v]))
    H = np.clip(v[None, :] - bp[:, None], 0.0, u).sum(1)          # 随 τ 不增
    k = int(np.searchsorted(-H, -s))                                # 第一个 H ≤ s 的位置
    if k == 0:
        tau = bp[0]
    else:
        h0, h1 = H[k - 1], H[k]
        tau = bp[k - 1] + (h0 - s) * (bp[k] - bp[k - 1]) / max(h0 - h1, 1e-300)
    return np.clip(v - tau, 0.0, u)


def proj_box_l1(v, u, L):
    """投影到 {z : |z_i| ≤ u_i, ‖z‖₁ ≤ L}（流动性上限 ∩ 总杠杆上限）：z_i = sign(v_i)·clip(|v_i|−τ, 0, u_i)，τ ≥ 0 二分。"""
    a = np.abs(v)
    if np.minimum(a, u).sum() <= L:
        return np.sign(v) * np.minimum(a, u)
    lo, hi = 0.0, a.max()
    for _ in range(80):
        t = 0.5 * (lo + hi)
        if np.clip(a - t, 0, u).sum() > L:
            lo = t
        else:
            hi = t
    return np.sign(v) * np.clip(a - hi, 0, u)


def mv_util(w, mu, S, gam):
    return w @ mu - 0.5 * gam * w @ S @ w


print("[1] 凸性、强凸与条件数")
rng = np.random.default_rng(801)
funcs = {"x²": lambda x: x ** 2, "|x|": np.abs, "log(1+eˣ)": lambda x: np.logaddexp(0, x),
         "Huber(δ=1)": lambda x: np.where(np.abs(x) <= 1, 0.5 * x ** 2, np.abs(x) - 0.5),
         "−√x (x>0)": lambda x: -np.sqrt(np.abs(x)), "x⁴−2x²": lambda x: x ** 4 - 2 * x ** 2}
a, b, th = rng.uniform(-2, 2, 200000), rng.uniform(-2, 2, 200000), rng.uniform(0, 1, 200000)
print("    20 万条随机弦：弦低于函数的比例 / 最小间隙")
for nm, f in funcs.items():
    aa, bb = (np.abs(a), np.abs(b)) if nm.startswith("−√") else (a, b)
    gap = th * f(aa) + (1 - th) * f(bb) - f(th * aa + (1 - th) * bb)
    print(f"    {nm:12s} {np.mean(gap < -1e-12):.4f} / {gap.min():+.4f}")
mu2 = np.array([0.20, 0.36]); sd2 = np.array([0.5, 0.8]); gam2 = 0.5
print("    两币均值–方差 w* = Σ⁻¹μ/γ（μ=(0.20,0.36)，σ=(0.5,0.8)，γ=0.5），μ 受 N(0,0.05²) 扰动 2000 次：")
for rho in [0.0, 0.5, 0.9, 0.98]:
    S = np.outer(sd2, sd2) * np.array([[1, rho], [rho, 1]])
    ev = np.linalg.eigvalsh(S); kap = ev[-1] / ev[0]
    w0 = np.linalg.solve(S, mu2) / gam2
    dm = rng.normal(0, 0.05, (2000, 2)); dw = np.linalg.solve(S, dm.T).T / gam2
    amp = (np.linalg.norm(dw, axis=1) / np.linalg.norm(w0)) / (np.linalg.norm(dm, axis=1) / np.linalg.norm(mu2))
    print(f"    ρ={rho:4.2f}：κ(Σ)={kap:7.2f}，w*=({w0[0]:+.3f},{w0[1]:+.3f})，w 的标准差 ({dw[:, 0].std():.3f},{dw[:, 1].std():.3f})，"
          f"相对误差放大倍数最大 {amp.max():6.2f} ≤ κ")

print("\n[2] 拉格朗日对偶、弱 / 强对偶与 Slater 条件")
# 凸例：min (x−2)² s.t. x² ≤ r；g(λ) = 4λ/(1+λ) − λr
for r in [1.0, 0.25]:
    lam = 2 / np.sqrt(r) - 1
    p = (2 - np.sqrt(r)) ** 2
    d = 4 * lam / (1 + lam) - lam * r
    print(f"    r={r}：p*=(2−√r)²={p:.4f}，λ*=2/√r−1={lam:.4f}，d*=g(λ*)={d:.4f}，dp*/dr（差分）={((2 - np.sqrt(r + 1e-6)) ** 2 - p) / 1e-6:+.4f} = −λ*")
print("    r=0（Slater 不成立，可行集只有 x=0）：p*=4；g(λ)=4λ/(1+λ)：", ", ".join(f"g({l:g})={4 * l / (1 + l):.4f}" for l in [1, 10, 100, 1000]), "→ 4 但取不到")
# 非凸例：min f(x)=(x²−1)²+0.4x s.t. x ≥ b（g(x)=b−x ≤ 0）
fnc = lambda x: (x ** 2 - 1) ** 2 + 0.4 * x
xs = np.linspace(-3, 3, 60001)
for bb in [-0.5, 0.3, 0.8]:
    p = fnc(xs[xs >= bb]).min()
    lams = np.linspace(0, 6, 6001)
    gl = np.array([np.min(fnc(xs) + l * (bb - xs)) for l in lams[::10]])
    d = gl.max()
    print(f"    非凸例 f=(x²−1)²+0.4x，约束 x ≥ {bb:+.1f}：p*={p:.4f}，d*={d:.4f}，对偶间隙 {p - d:.4f}")
# Boyd & Vandenberghe（2004）第 5 章的间隙例子：min e^{−x} s.t. x²/y ≤ 0（y>0），满足凸性但不满足 Slater
print("    min e^{−x} s.t. x²/y ≤ 0（y>0）：p*=1（只有 x=0 可行）；沿 y=x³ 取 L(x,y,λ=1)=e^{−x}+1/x：",
      ", ".join(f"x={x}: {np.exp(-x) + 1 / x:.4f}" for x in [5, 20, 100, 1000]), "→ g(1)=0，d*=0，间隙 1")

print("\n[3] KKT 与影子价格：算例 1、算例 2（两币 + 稳定币，杠杆上限 L、SOL 流动性上限 u₂）")
S2 = np.outer(sd2, sd2) * np.array([[1, 0.5], [0.5, 1]])
Si = np.linalg.inv(S2); one = np.ones(2)
print("    Σ =", S2.tolist(), "，Σ⁻¹ =", np.round(Si, 4).tolist())
w_un = Si @ mu2 / gam2
print(f"    第 1 步 无约束 w = Σ⁻¹μ/γ = {w_un}，1ᵀw = {w_un.sum():.4f} > L=1.5，w₂ > 0.6：两个约束都被违反")
lamL = (one @ Si @ mu2 - gam2 * 1.5) / (one @ Si @ one)
w_L = Si @ (mu2 - lamL * one) / gam2
print(f"    第 2 步 只让杠杆约束起作用：λ = {lamL:.5f}，w = {w_L}：w₂ = {w_L[1]:.4f} 仍 > 0.6")
w_kkt = np.array([0.9, 0.6]); gr = mu2 - gam2 * S2 @ w_kkt
print(f"    第 3 步 两个都起作用：w = (0.9, 0.6)，μ − γΣw = {gr} ⇒ λ = {gr[0]:.4f}，η = {gr[1] - gr[0]:.4f}（都 ≥ 0，KKT 成立）")
U0 = mv_util(w_kkt, mu2, S2, gam2)
print(f"    最优效用 U* = {U0:.6f}（无约束时 {mv_util(w_un, mu2, S2, gam2):.6f}）")
w_sc = w_un * min(1.5 / w_un.sum(), 0.6 / w_un[1]); w_cl = np.array([w_un[0], 0.6]); w_cl = w_cl * 1.5 / w_cl.sum()
print(f"    朴素做法：同比例缩小 {w_sc} 效用 {mv_util(w_sc, mu2, S2, gam2):.5f}；先截断再缩放 {w_cl} 效用 {mv_util(w_cl, mu2, S2, gam2):.5f}")


def solve2(L, u2, short=False):
    cons = [{"type": "ineq", "fun": lambda w: L - np.abs(w).sum()}, {"type": "ineq", "fun": lambda w: u2 - np.abs(w[1])}]
    best = None
    for x0 in ([0.3, 0.3], [0.8, 0.2], [0.1, 0.5]):
        r = optimize.minimize(lambda w: -mv_util(w, mu2, S2, gam2), x0, constraints=cons,
                              bounds=None if short else [(0, None)] * 2, method="SLSQP", options={"ftol": 1e-15, "maxiter": 500})
        if best is None or r.fun < best.fun:
            best = r
    return -best.fun, best.x


Us, ws = solve2(1.5, 0.6)
print(f"    scipy SLSQP：w = {ws}，U* = {Us:.6f}")
for d in [0.1, 0.01, 0.001]:
    print(f"    差分 Δ={d:<6}：[U*(L+Δ)−U*(L)]/Δ = {(solve2(1.5 + d, 0.6)[0] - Us) / d:.5f}（λ = 0.0275），"
          f"[U*(u₂+Δ)−U*(u₂)]/Δ = {(solve2(1.5, 0.6 + d)[0] - Us) / d:.5f}（η = 0.0505）")
print(f"    二阶修正：U*(L) 沿 L 的二阶导 = −γΣ₁₁ = {-gam2 * S2[0, 0]}，所以 Δ=0.1 的差分 ≈ λ − 0.0625·0.1 = {0.0275 - 0.0625 * 0.1:.5f}")

print("\n[4] 近端算子、ISTA 与 FISTA")
Q = np.array([[1.0, 0.5], [0.5, 1.0]]); c = np.array([1.0, 0.2]); lam = 0.3; Lq = np.linalg.eigvalsh(Q)[-1]
x = np.zeros(2); print(f"    算例 3：f(b)=½bᵀQb−cᵀb+0.3‖b‖₁，L=λ_max(Q)={Lq}，步长 1/L，阈值 λ/L={lam / Lq:.4f}")
for k in range(1, 6):
    g = Q @ x - c; z = x - g / Lq; x = soft(z, lam / Lq)
    print(f"      ISTA k={k}：∇f {g}，梯度步 {z}，b = {x}，‖b−b*‖ {np.linalg.norm(x - [0.7, 0]):.5f}")
x = np.zeros(2); xp = x.copy(); y = x.copy(); t = 1.0
for k in range(1, 6):
    xn = soft(y - (Q @ y - c) / Lq, lam / Lq); tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
    y = xn + (t - 1) / tn * (xn - x); x, t = xn, tn
    print(f"      FISTA k={k}：b = {x}，(t_k−1)/t_(k+1) = {(t - 1) / ((1 + np.sqrt(1 + 4 * t * t)) / 2):.4f}，‖b−b*‖ {np.linalg.norm(x - [0.7, 0]):.5f}")
Lc = np.linalg.cholesky(Q).T            # Q = XᵀX，X = Lcᵀ 的转置形式
Xd = Lc; yd = np.linalg.solve(Xd.T, c)  # Xᵀy = c
sk = Lasso(alpha=lam / 2, fit_intercept=False, tol=1e-14, max_iter=100000).fit(Xd, yd)
print(f"    sklearn Lasso（目标 ‖y−Xb‖²/(2n)+α‖b‖₁，n=2，α=λ/n）：b = {sk.coef_}")


def lasso_obj(X, y, b, lam):
    r = y - X @ b
    return 0.5 * r @ r + lam * np.abs(b).sum()


def ista(X, y, lam, iters, fista=False, restart=False):
    L = np.linalg.eigvalsh(X.T @ X)[-1]; b = np.zeros(X.shape[1]); z = b.copy(); t = 1.0; f = []
    for _ in range(iters):
        bn = soft(z - X.T @ (X @ z - y) / L, lam / L)
        if fista:
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
            if restart and (z - bn) @ (bn - b) > 0:
                tn, t = 1.0, 1.0
            z = bn + (t - 1) / tn * (bn - b); t = tn
        else:
            z = bn
        b = bn; f.append(lasso_obj(X, y, b, lam))
    return b, np.array(f), L


n, p = 300, 60
print(f"    因子筛选：n={n} 天、p={p} 个候选因子（AR(1) 相关 ρ），6 个真因子；λ = 0.1·λ_max")
for rho in [0.0, 0.8, 0.95]:
    r2 = np.random.default_rng(42)
    Z = r2.normal(size=(n, p)); X = np.empty_like(Z); X[:, 0] = Z[:, 0]
    for j in range(1, p):
        X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho ** 2) * Z[:, j]
    beta = np.zeros(p); beta[[3, 11, 19, 27, 35, 43]] = [1.0, -0.8, 0.6, 0.5, -0.4, 0.3]
    y = X @ beta + r2.normal(size=n)
    lam_l = 0.1 * np.abs(X.T @ y).max()
    bs, _, _ = ista(X, y, lam_l, 8000, fista=True, restart=True); fs = lasso_obj(X, y, bs, lam_l)
    sk = Lasso(alpha=lam_l / n, fit_intercept=False, tol=1e-12, max_iter=200000).fit(X, y)
    ev = np.linalg.eigvalsh(X.T @ X)
    its = []
    for kind in [(False, False), (True, False), (True, True)]:
        _, f, L = ista(X, y, lam_l, 6000, *kind)
        gap = (f - fs) / fs; hit = np.argmax(gap < 1e-8) + 1 if (gap < 1e-8).any() else ">6000"
        its.append(hit)
    _, fI, L = ista(X, y, lam_l, 200); _, fF, _ = ista(X, y, lam_l, 200, True)
    k = np.arange(1, 201); R2 = bs @ bs
    okI = np.all(fI - fs <= L * R2 / (2 * k) + 1e-9); okF = np.all(fF - fs <= 2 * L * R2 / (k + 1) ** 2 + 1e-9)
    print(f"    ρ={rho:4.2f}：κ(XᵀX)={ev[-1] / ev[0]:8.1f}；相对误差 < 1e-8 所需步数 ISTA {its[0]}，FISTA {its[1]}，FISTA+重启 {its[2]}；"
          f"与 sklearn 最大差 {np.abs(sk.coef_ - bs).max():.1e}；非零 {np.sum(np.abs(bs) > 1e-8)} 个；O(1/k)、O(1/k²) 界成立 {okI}/{okF}")

print("\n[5] ADMM")
x = z = u = 0.0
print("    算例 4：min ½(x−3)² + |z| s.t. x = z，ρ = 1（缩放形式）")
for k in range(1, 7):
    x = (3 + (z - u)) / 2; z = float(soft(x + u, 1.0)); u = u + x - z
    print(f"      k={k}：x = {x:.4f}，z = {z:.4f}，u = {u:.4f}，|x−z| = {abs(x - z):.4f}")
print("      解析解：x* = S₁(3) = 2，对偶 y* = ρu* = 1 = −(x*−3)")

rng = np.random.default_rng(808)
N = 12
beta_m = rng.uniform(0.8, 1.4, N); idio = rng.uniform(0.4, 0.8, N)
Bf = np.zeros((N, 4)); Bf[:, 0] = 0.6 * beta_m
for i in range(N):
    Bf[i, 1 + i // 4] = 0.3
SigU = Bf @ Bf.T + np.diag(idio ** 2); muU = 0.10 + rng.normal(0, 0.10, N)
capU = np.array([0.35] * 2 + [0.2] * 6 + [0.1] * 4); gU, LevU = 3.0, 1.5


def admm_port(mu, S, gam, cap, L, rho, iters=3000, tol=1e-7):
    """max μᵀw − γ/2 wᵀΣw s.t. 1ᵀw = 1，|w_i| ≤ cap_i，‖w‖₁ ≤ L。x 步：带预算的二次型（线性方程）；z 步：投影。"""
    n = len(mu); K = np.zeros((n + 1, n + 1)); K[:n, :n] = gam * S + rho * np.eye(n); K[:n, n] = K[n, :n] = 1.0
    Ki = np.linalg.inv(K); z = np.ones(n) / n; uu = np.zeros(n); hist = []
    for k in range(iters):
        x = (Ki @ np.concatenate([mu + rho * (z - uu), [1.0]]))[:n]
        zo = z; z = proj_box_l1(x + uu, cap, L); uu = uu + x - z
        rp, rd = np.linalg.norm(x - z), rho * np.linalg.norm(z - zo); hist.append((rp, rd))
        if rp < tol and rd < tol:
            break
    return z, k + 1, hist


cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, {"type": "ineq", "fun": lambda w: LevU - np.abs(w).sum()}]
ref = optimize.minimize(lambda w: -mv_util(w, muU, SigU, gU), np.ones(N) / N, constraints=cons,
                        bounds=[(-c_, c_) for c_ in capU], method="SLSQP", options={"ftol": 1e-15, "maxiter": 1000})
print(f"    12 币组合（γ=3，预算 1ᵀw=1，|wᵢ| ≤ 0.35/0.20/0.10，总杠杆 ‖w‖₁ ≤ 1.5）：SLSQP 效用 {-ref.fun:.6f}")
for rho in [0.1, 1.0, 10.0, 100.0]:
    wz, it, _ = admm_port(muU, SigU, gU, capU, LevU, rho)
    print(f"    ρ={rho:6.1f}：ADMM {it:5d} 步达到残差 < 1e-7，效用 {mv_util(wz, muU, SigU, gU):.6f}，与 SLSQP 权重最大差 {np.abs(wz - ref.x).max():.1e}，"
          f"‖w‖₁={np.abs(wz).sum():.4f}")
wz, _, _ = admm_port(muU, SigU, gU, capU, LevU, 1.0)
print("    最优权重（ρ=1）：", np.round(wz, 3), "；顶到上限的币：", np.where(np.abs(np.abs(wz) - capU) < 1e-6)[0].tolist())

print("\n[6] 鲁棒优化：盒与椭球不确定集")
w5 = np.array([0.5, 0.5]); Ty = 4.0; Om = S2 / Ty; kap5 = 1.0
dl = kap5 * sd2 / np.sqrt(Ty)
wb = mu2 @ w5 - dl @ np.abs(w5)
verts = [mu2 + dl * np.array(s_) for s_ in [(1, 1), (1, -1), (-1, 1), (-1, -1)]]
print(f"    算例 5：w=(0.5,0.5)，μ̂=(0.20,0.36)，T=4 年，Ω=Σ/T，δ=1")
print(f"      盒：δᵢ=δσᵢ/√T={dl}，最坏 μᵀw = μ̂ᵀw − δᵀ|w| = {wb:.4f}；四个顶点上的 μᵀw 最小值 {min(v @ w5 for v in verts):.4f}")
sw = np.sqrt(w5 @ Om @ w5); we = mu2 @ w5 - kap5 * sw; mu_w = mu2 - kap5 * Om @ w5 / sw
th_ = np.linspace(0, 2 * np.pi, 200001); Lc2 = np.linalg.cholesky(Om)
bd = mu2[:, None] + kap5 * Lc2 @ np.vstack([np.cos(th_), np.sin(th_)])
print(f"      椭球：√(wᵀΩw)={sw:.4f}，最坏 μᵀw = μ̂ᵀw − δ√(wᵀΩw) = {we:.4f}，最坏点 μ = {mu_w}；边界 20 万点搜索最小值 {(w5 @ bd).min():.4f}")
# 椭球 ∝ Σ 时的闭式：w_rob = w_nom·(1 − δ/(Ŝ√T))₊
Shat = np.sqrt(mu2 @ Si @ mu2)
print(f"      估计夏普 Ŝ = √(μ̂ᵀΣ⁻¹μ̂) = {Shat:.4f}；名义解 w_nom = {w_un}")
for kap, T_ in [(1.0, 4.0), (0.5, 4.0), (1.0, 16.0), (2.0, 16.0)]:
    OmT = S2 / T_
    f = lambda w: -(mu2 @ w - kap * np.sqrt(w @ OmT @ w + 1e-300) - 0.5 * gam2 * w @ S2 @ w)
    r = optimize.minimize(f, np.array([0.3, 0.2]), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 20000})
    print(f"      δ={kap}，T={T_:.0f} 年：Ŝ√T = {Shat * np.sqrt(T_):.4f}，闭式 w_rob = w_nom·(1−δ/(Ŝ√T))₊ = {w_un * max(0, 1 - kap / (Shat * np.sqrt(T_)))}，数值优化 {r.x}")
# 蒙特卡洛：μ̂ ~ N(μ, Σ/T)，Σ 已知
print("    蒙特卡洛（两币，Σ 已知，μ̂~N(μ,Σ/T)，μ=(0.20,0.36)，γ=0.5，不加预算约束、剩余放稳定币，2 万次）：")
for T_ in [1.0, 4.0]:
    E = np.random.default_rng(66).multivariate_normal(np.zeros(2), S2 / T_, 20000); MU = mu2 + E
    Wn = MU @ Si.T / gam2; Sh = np.sqrt(np.einsum("ij,jk,ik->i", MU, Si, MU))
    row = []
    for kap in [0.0, 1.0, 2.0, np.sqrt(stats.chi2.ppf(0.95, 2))]:
        Wr = Wn * np.maximum(0, 1 - kap / (Sh * np.sqrt(T_)))[:, None]
        Ut = Wr @ mu2 - 0.5 * gam2 * np.einsum("ij,jk,ik->i", Wr, S2, Wr)
        cov = np.mean(np.einsum("ij,jk,ik->i", E, np.linalg.inv(S2 / T_), E) <= kap ** 2)
        row.append(f"δ={kap:.2f}: {Ut.mean():+.4f} / {np.mean(Sh * np.sqrt(T_) <= kap):.3f} / {cov:.3f}")
    print(f"      T={T_:.0f} 年（最优效用 {0.5 * mu2 @ Si @ mu2 / gam2:.4f}；真实效用均值 / 不投资比例 / 覆盖率）：" + "；".join(row))

print("\n[7] Wasserstein 分布鲁棒（DRO）与正则化")
rng = np.random.default_rng(77)
xi = rng.normal(0.001, 0.03, (6, 2)); wd = np.array([0.7, -0.4]); eps = 0.01; nA = len(xi)
# LP：每个原子 ξ_i 移动 δ_i，‖δ_i‖_∞ ≤ t_i，平均运输成本 Σt_i/n ≤ ε；最大化平均损失 −wᵀ(ξ_i+δ_i)
cvec = np.concatenate([np.tile(wd, nA) / nA, np.zeros(nA)])               # 最小化 wᵀδ 的平均 ⇔ 最大化损失
A, bvec = [], []
for i in range(nA):
    for j in range(2):
        for sgn in (1, -1):
            row = np.zeros(3 * nA); row[2 * i + j] = sgn; row[2 * nA + i] = -1; A.append(row); bvec.append(0)
row = np.zeros(3 * nA); row[2 * nA:] = 1 / nA; A.append(row); bvec.append(eps)
lp = optimize.linprog(cvec, A_ub=np.array(A), b_ub=bvec, bounds=[(None, None)] * (2 * nA) + [(0, None)] * nA, method="highs")
base = np.mean(-xi @ wd)
print(f"    6 个经验样本，w=(0.7,−0.4)，ε=0.01，ℓ∞ 运输成本：线性规划求得最坏期望损失 {base - lp.fun:.6f}，"
      f"公式 E_P̂[−wᵀξ]+ε‖w‖₁ = {base + eps * np.abs(wd).sum():.6f}；该约束的对偶变量（影子价格）{-lp.ineqlin.marginals[-1]:.4f} = ‖w‖₁")
shift = -eps * wd / np.linalg.norm(wd)
print(f"    ℓ2 成本：把所有样本平移 −εw/‖w‖₂（运输成本恰为 ε）后的期望损失 {np.mean(-(xi + shift) @ wd):.6f} = "
      f"E_P̂[−wᵀξ]+ε‖w‖₂ = {base + eps * np.linalg.norm(wd):.6f}")


def dro_port(mu, S, gam, eps, norm, rho=1.0, iters=4000, tol=1e-7, longonly=False):
    """min −μ̂ᵀw + ε‖w‖ + γ/2 wᵀΣw s.t. 1ᵀw = 1（允许做空）；ADMM，z 步为 ℓ1 软阈值或 ℓ2 块收缩。"""
    n = len(mu); K = np.zeros((n + 1, n + 1)); K[:n, :n] = gam * S + rho * np.eye(n); K[:n, n] = K[n, :n] = 1.0
    Ki = np.linalg.inv(K); z = np.ones(n) / n; uu = np.zeros(n)
    for k in range(iters):
        x = (Ki @ np.concatenate([mu + rho * (z - uu), [1.0]]))[:n]; v = x + uu; zo = z
        if longonly:
            z = np.maximum(v - eps / rho, 0.0)          # ε‖z‖₁ + 1{z ≥ 0} 的近端算子
        elif norm == 1:
            z = soft(v, eps / rho)
        else:
            nv = np.linalg.norm(v); z = max(0.0, 1 - eps / rho / max(nv, 1e-300)) * v
        uu = uu + x - z
        if np.linalg.norm(x - z) < tol and rho * np.linalg.norm(z - zo) < tol:
            break
    return z


Tw = 365; draws = 16; eps_grid = [0.0, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5]
res = {1: np.zeros(len(eps_grid)), 2: np.zeros(len(eps_grid))}; gross = {1: np.zeros(len(eps_grid)), 2: np.zeros(len(eps_grid))}
Lch = np.linalg.cholesky(SigU / 365)
for dr in range(draws):
    R = np.random.default_rng(1000 + dr).standard_normal((Tw, N)) @ Lch.T + muU / 365
    mh, Sh_ = R.mean(0) * 365, np.cov(R.T) * 365
    for nm in (1, 2):
        for k, e in enumerate(eps_grid):
            w = dro_port(mh, Sh_, gU, e, nm)
            res[nm][k] += mv_util(w, muU, SigU, gU) / draws; gross[nm][k] += np.abs(w).sum() / draws
wo = np.linalg.solve(np.block([[gU * SigU, np.ones((N, 1))], [np.ones((1, N)), np.zeros((1, 1))]]), np.concatenate([muU, [1]]))[:N]
print(f"    12 币（真实参数同 [5]），1 年日数据估计 μ̂、Σ̂，γ=3，允许做空，{draws} 次重抽样的真实效用均值（真参数下的最优 {mv_util(wo, muU, SigU, gU):.4f}，1/N {mv_util(np.ones(N) / N, muU, SigU, gU):.4f}）：")
for nm in (1, 2):
    print(f"      {'ℓ∞ 成本 → ε‖w‖₁' if nm == 1 else 'ℓ2 成本 → ε‖w‖₂'}：" + "，".join(f"ε={e}: {u_:+.4f}（‖w‖₁={g_:.2f}）" for e, u_, g_ in zip(eps_grid, res[nm], gross[nm])))
# 只做多：1ᵀw=1、w≥0 时 ‖w‖₁ ≡ 1，ε‖w‖₁ 是常数，解不变（ADMM 的 z 步换成 ε‖·‖₁ + 非负约束的近端算子）
R = np.random.default_rng(1000).standard_normal((Tw, N)) @ Lch.T + muU / 365
mh, Sh_ = R.mean(0) * 365, np.cov(R.T) * 365
w0_ = dro_port(mh, Sh_, gU, 0.0, 1, longonly=True, tol=1e-10, iters=20000)
diffs = [np.abs(dro_port(mh, Sh_, gU, e, 1, longonly=True, tol=1e-10, iters=20000) - w0_).max() for e in [0.1, 1.0]]
print(f"    只做多（1ᵀw=1, w≥0）时 ‖w‖₁≡1：ε=0.1、1.0 的 ℓ∞-DRO 解与 ε=0 的最大差 {max(diffs):.1e}（惩罚只是常数）")

print("\n[8] 组合：Ledoit–Wolf + 鲁棒均值 + 约束（20 币、滚动样本外）")
NC, D = 20, 365


def make_market(rng, s_alpha):
    beta = rng.uniform(0.7, 1.5, NC); idv = rng.uniform(0.4, 0.9, NC)
    B = np.zeros((NC, 5)); B[:, 0] = 0.6 * beta
    for i in range(NC):
        B[i, 1 + i % 4] = 0.3
    mu = 0.10 + rng.normal(0, s_alpha, NC)
    return B, idv, B @ B.T + np.diag(idv ** 2), mu


def sim_returns(rng, B, idv, mu, T, nu=4):
    sc = np.sqrt((nu - 2) / nu)
    F = rng.standard_t(nu, (T, B.shape[1])) * sc; E = rng.standard_t(nu, (T, NC)) * sc
    return mu / D + (F @ B.T + E * idv) / np.sqrt(D)


def lw_cov(X):
    """Ledoit–Wolf（目标 νI），与 D05 3.6 的公式相同。"""
    T, n = X.shape; Y = X - X.mean(0); S = Y.T @ Y / T; nu_ = np.trace(S) / n
    d2 = ((S - nu_ * np.eye(n)) ** 2).sum() / n
    b2 = (((Y ** 2).sum(1) ** 2).sum() - T * (S ** 2).sum()) / n / T ** 2
    dl = min(b2, d2) / d2
    return dl * nu_ * np.eye(n) + (1 - dl) * S, dl


def solve_c(mu, S, gam, cap, kap=0.0, Om=None, w0=None, it=80):
    """max μᵀw − δ√(wᵀΩw) − γ/2 wᵀΣw s.t. 1ᵀw=1, 0≤w≤cap：FISTA + 投影（带回溯）。"""
    n = len(mu)
    def fval(w):
        return -mu @ w + 0.5 * gam * w @ S @ w + (kap * np.sqrt(w @ Om @ w) if kap > 0 else 0.0)
    def grad(w):
        g = -mu + gam * S @ w
        return g + kap * Om @ w / np.sqrt(w @ Om @ w) if kap > 0 else g
    w = proj_capped_simplex(np.ones(n) / n if w0 is None else w0, cap); y = w.copy(); t = 1.0
    L = gam * np.linalg.eigvalsh(S)[-1]
    for _ in range(it):
        g = grad(y); fy = fval(y)
        while True:
            wn = proj_capped_simplex(y - g / L, cap); d = wn - y
            if fval(wn) <= fy + g @ d + 0.5 * L * d @ d + 1e-15:
                break
            L *= 2
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; y = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    return w


cap20 = np.array([0.30] * 3 + [0.15] * 9 + [0.06] * 8)
STR = ["1/N", "样本MV(无约束)", "样本MV(杠杆≤1.5)", "样本GMV(无约束)", "LW-GMV(无约束)", "样本MV+约束", "LW+约束", "LW+鲁棒+约束", "LW-GMV+约束"]
BIG = np.full(NC, 10.0)


def max_sharpe(mu, Sig, cap):
    """真参数下、只做多 + 上限 cap + 满仓时的最大夏普（SLSQP）。"""
    r = optimize.minimize(lambda w: -(w @ mu) / np.sqrt(w @ Sig @ w), np.ones(NC) / NC, method="SLSQP",
                          bounds=[(0, c) for c in cap], constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                          options={"ftol": 1e-12, "maxiter": 500})
    return -r.fun


def backtest(seed, T, s_alpha, kap=2.0, gam=3.0, H=360, reb=30, cap=cap20):
    rng = np.random.default_rng(seed)
    B, idv, Sig, mu = make_market(rng, s_alpha)
    X = sim_returns(rng, B, idv, mu, T + H)
    out = {k: [] for k in STR}; to = {k: 0.0 for k in STR}; prev = {k: None for k in STR}; neff = {k: [] for k in STR}; lev = []
    one = np.ones(NC)
    for t0 in range(T, T + H, reb):
        W = X[t0 - T:t0]; m = W.mean(0) * D; S = np.cov(W.T, bias=True) * D; Sl = lw_cov(W)[0] * D
        Si_ = np.linalg.inv(S); lam_ = (one @ Si_ @ m - gam) / (one @ Si_ @ one)
        Sli = np.linalg.inv(Sl)
        ws = {"1/N": one / NC, "样本MV(无约束)": Si_ @ (m - lam_ * one) / gam,
              "样本MV(杠杆≤1.5)": admm_port(m, S, gam, BIG, 1.5, 1.0, iters=2000, tol=1e-6)[0],
              "样本GMV(无约束)": Si_ @ one / (one @ Si_ @ one), "LW-GMV(无约束)": Sli @ one / (one @ Sli @ one),
              "样本MV+约束": solve_c(m, S, gam, cap, w0=prev["样本MV+约束"]), "LW+约束": solve_c(m, Sl, gam, cap, w0=prev["LW+约束"]),
              "LW+鲁棒+约束": solve_c(m, Sl, gam, cap, kap, Sl / (T / D), w0=prev["LW+鲁棒+约束"]),
              "LW-GMV+约束": solve_c(np.zeros(NC), Sl, gam, cap, w0=prev["LW-GMV+约束"])}
        lev.append(np.abs(ws["样本MV(无约束)"]).sum())
        for k, w in ws.items():
            out[k].append((w @ mu) / np.sqrt(w @ Sig @ w)); neff[k].append(1 / np.sum(w ** 2))
            if prev[k] is not None:
                to[k] += np.abs(w - prev[k]).sum() / 2
            prev[k] = w
    nreb = len(range(T, T + H, reb))
    wor = solve_c(mu, Sig, gam, cap, it=600); out["oracle"] = [(wor @ mu) / np.sqrt(wor @ Sig @ wor)]
    out["ms_cap"] = [max_sharpe(mu, Sig, cap)]; out["ms_lo"] = [max_sharpe(mu, Sig, np.ones(NC))]
    return ({k: np.mean(v) for k, v in out.items()}, {k: v / (nreb - 1) for k, v in to.items()},
            {k: np.mean(v) for k, v in neff.items()}, np.sqrt(mu @ np.linalg.solve(Sig, mu)), lev)


# 手写 LW 与 sklearn 对照
Xc = sim_returns(np.random.default_rng(5), *make_market(np.random.default_rng(5), 0.1)[:2], np.zeros(NC), 180)
Sl_, dl_ = lw_cov(Xc); sl = LedoitWolf().fit(Xc)
print(f"    手写 Ledoit–Wolf 收缩强度 {dl_:.5f}，sklearn {sl.shrinkage_:.5f}，矩阵最大差 {np.abs(Sl_ - sl.covariance_).max():.1e}")
MK = 6
print("    策略编号：" + "，".join(f"{chr(65 + i)}={k}" for i, k in enumerate(STR)) + "（单边换手，不计成本）")
for s_alpha in [0.10, 0.25]:
    for T in [90, 365, 1095]:
        acc = np.zeros((MK, len(STR))); tos = np.zeros((MK, len(STR))); nes = np.zeros((MK, len(STR))); opt = []; orc = []; mlo = []; mcap = []; levs = []
        for mk in range(MK):
            sh, to_, ne, o, lv = backtest(900 + mk, T, s_alpha)
            acc[mk] = [sh[k] for k in STR]; tos[mk] = [to_[k] for k in STR]; nes[mk] = [ne[k] for k in STR]; opt.append(o); orc.append(sh["oracle"])
            mlo.append(sh["ms_lo"]); mcap.append(sh["ms_cap"]); levs += lv
        if T == 90:
            print(f"    sα={s_alpha:.2f}（{MK} 个市场 × 12 次调仓）真参数最大夏普：无约束 {np.mean(opt):.3f}，只做多 {np.mean(mlo):.3f}，"
                  f"只做多+上限 {np.mean(mcap):.3f}（γ=3 效用最优 {np.mean(orc):.3f}）")
        print(f"    T={T:4d} 天：B 的杠杆 ‖w‖₁ 中位数 {np.median(levs):.1f}（{np.min(levs):.1f}–{np.max(levs):.1f}）")
        print("      夏普 " + " ".join(f"{chr(65 + i)} {v:.3f}" for i, v in enumerate(acc.mean(0))))
        print("      换手 " + " ".join(f"{chr(65 + i)} {v:.2f}" for i, v in enumerate(tos.mean(0))))
        print("      1/Σw² " + " ".join(f"{chr(65 + i)} {v:.1f}" for i, v in enumerate(nes.mean(0))))

print("\n    在回测上调 δ 与上限的陷阱（用第 1 年回测的已实现夏普在 9 个配置中选最好的，再看它第 2 年的真实夏普；α 离散度 0.10，T=365）：")
KAPS = [0.0, 1.0, 3.0]; CAPS = [0.06, 0.15, 1.0]
MT = 8; sel_bt, sel_tr, all_bt, all_tr, best_tr, rk = [], [], [], [], [], []
for mk in range(MT):
    rng = np.random.default_rng(1200 + mk)
    B, idv, Sig, mu = make_market(rng, 0.10); T = 365
    X = sim_returns(rng, B, idv, mu, T + 720)
    cfg = [(k_, c_) for k_ in KAPS for c_ in CAPS]; bt = np.zeros(len(cfg)); tr = np.zeros(len(cfg))
    for ci, (k_, c_) in enumerate(cfg):
        cap = np.full(NC, c_); rets = []; trs = []; w = None
        for t0 in range(T, T + 720, 30):
            W = X[t0 - T:t0]; Sl = lw_cov(W)[0] * D
            w = solve_c(W.mean(0) * D, Sl, 3.0, cap, k_, Sl / (T / D), w0=w, it=60)
            if t0 < T + 360:
                rets.append(X[t0:t0 + 30] @ w)
            else:
                trs.append((w @ mu) / np.sqrt(w @ Sig @ w))
        r1 = np.concatenate(rets); bt[ci] = r1.mean() / r1.std() * np.sqrt(D); tr[ci] = np.mean(trs)
    b = int(np.argmax(bt))
    sel_bt.append(bt[b]); sel_tr.append(tr[b]); all_bt.append(bt.mean()); all_tr.append(tr.mean()); best_tr.append(tr.max())
    rk.append(stats.spearmanr(bt, tr)[0])
print(f"      {MT} 个市场平均：选中配置的回测夏普 {np.mean(sel_bt):.3f}，它第 2 年的真实夏普 {np.mean(sel_tr):.3f}；"
      f"9 个配置平均：回测 {np.mean(all_bt):.3f}、真实 {np.mean(all_tr):.3f}；事后最好的配置真实 {np.mean(best_tr):.3f}")
print(f"      选中配置回测夏普 − 9 个配置平均回测夏普 = {np.mean(np.array(sel_bt) - np.array(all_bt)):+.3f}（选择偏差）；"
      f"选中配置「回测 − 真实」平均 {np.mean(np.array(sel_bt) - np.array(sel_tr)):+.3f}；回测夏普与真实夏普的秩相关（各市场）"
      + "，".join(f"{v:+.2f}" for v in rk))

print(f"\n总 CPU 时间 {time.process_time() - T0:.1f} 秒")
