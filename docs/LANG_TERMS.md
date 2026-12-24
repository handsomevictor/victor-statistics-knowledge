# 术语的大白话说法（全站统一）

用法：某个术语或缩写在一章里第一次出现时，用这里的说法解释它（可以按上下文调整语气和例子，但意思不能矛盾）。名字沿用这一章原来的叫法：有的章写 Bootstrap，有的章写自助法，不用统一，第一次出现时把中英文都带上就行。最后一列是主讲它的章节，引用前先确认那一章真的讲了你要引用的那一点。这里没有的术语，按 `LANG_GUIDE.md` 2.2 自己写，先说它是什么、有什么用。

**同一个缩写，在不同章里可能是两样东西。** 写的时候一定带中文名，并先确认这一章指的是哪一个：

- **AR**：自回归；G02 里是 Anderson–Rubin 检验。
- **CE**：E01、E02 是相关均衡；G05 是交叉熵方法；E07 是确定性等价。
- **CI**：置信区间；F05 的「CI 检验」是条件独立检验。
- **CS**：F04 是置信序列；G02 是 Callaway–Sant'Anna 估计量。
- **CV**：多数章是交叉验证；D01、E09、F10、C15 是变异系数（标准差除以均值）；G05 是控制变量。
- **DR**：F07、F10 是双稳健；G10 是组合违约率；D05 是分散化比率。
- **ES**：全站只指期望损失（expected shortfall）；事件研究写全称，不缩写。
- **ESS**：多数章是有效样本量；A11 是回归平方和；E01 是演化稳定策略。
- **GBM**：多数章是几何布朗运动；B17 是梯度提升。
- **GMM**：多数章是高斯混合模型；D07、G01 是广义矩估计。
- **IC**：B18、G14、F02 是信息系数；E03 是激励相容。
- **IF**：D09、F10 是影响函数；G06 是孤立森林。
- **IS**：G05、F08 是重要性抽样；D06 是实施缺口；E10 是区间得分。
- **IV**：D04 是隐含波动率；C02、G02、F10 是工具变量；D06 是积分方差。
- **LP**：D02、E05、E08 是流动性提供者；D09、E01、E02、F09、G11 是线性规划。
- **LR**：似然比。D02、E11 公式里的 $LR$ 是杠杆乘收益，A06 的下标 LR 指长期方差。
- **MI**：C09 是多重插补；F01、G14 是互信息。
- **MM**：D09 是 MM 估计（一种稳健回归）；G07、G08、G11、G12 是优化–最小化算法；D02 是维持保证金；F01 是 Miller–Madow 修正。
- **NB**：A02、A04 是负二项分布；B04 是朴素贝叶斯。
- **NW**：D07、E10、G14 是 Newey–West；C10 是 Nadaraya–Watson。
- **PD**：多数章是违约概率；B17 是部分依赖。
- **RE**：G01、G13 是随机效应；G05 是相对误差。
- **RF**：E06、G09 是储备因子，不是随机森林。
- **RV**：D06、E10 是已实现方差；D04 两种用法都有，看公式里开没开根号。
- **SC**：G02 是合成控制；D09 是敏感度曲线。
- **SR**：夏普比率；D10 里是 Shiryaev–Roberts。
- **VAR / VaR**：VAR 是向量自回归，VaR 是在险价值。
- **VI**：F01、F08 是变分推断；C12 是值迭代。

**同一个中文词，在不同章里也可能是两个意思。** 下面这些词，表里已经写明差别，改写时按本章的意思来：得分函数、自举、聚类、固定效应、长期方差、对偶、条件数、秩、稀疏、校准、困惑度、漂移、冲击、风险函数、选择偏差、控制变量、可交换、重叠、带宽、期望损失、价差、清算、预言机、价值函数。

## 1. 估计

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 估计量 | estimator | 从样本算出来、用来猜真值的那个公式。换一批样本，结果就会变，所以它自己也是随机的 | A07 |
| 独立同分布 | independent and identically distributed, i.i.d. | 每个数据都从同一个分布里抽出来，而且互不影响。很多公式靠它成立，而金融时间序列常常不满足 | A06 |
| 无偏 | unbiased | 同样的实验重复很多次，估计值的平均正好等于真值 | A07 |
| 相合（一致） | consistent | 样本越来越多，估计值越来越靠近真值。「一致收敛」里的「一致」是另一个意思：整条曲线处处同时靠近 | A07 |
| 标准误 | standard error, SE | 估计值自己的标准差：换一批样本，估计值大概会晃多少 | A07 |
| 均方误差 | mean squared error, MSE | 估计值和真值之差的平方，取平均。它等于偏差的平方加上方差。用来评价预测时，还要再加一份去不掉的噪声 | A07、B01 |
| 效率（有效） | efficiency / efficient | 同样多的数据，谁的估计方差更小，谁就更有效率。数据是正态时，中位数相对均值的效率约 64%：中位数要用约 1.57 倍的数据，才能和均值一样准 | A07、D09 |
| 似然 | likelihood | 数据固定，把参数当变量：看每个参数取值下，手上这批数据出现的可能性有多大 | A07 |
| 最大似然估计 | maximum likelihood estimation, MLE | 在所有参数取值里，选让手上这批数据出现的可能性最大的那个 | A07 |
| argmax / sup / inf | argument of the maximum / supremum / infimum | argmax 是让目标达到最大的那个取值，不是最大值本身。sup、inf 可以当作最大值、最小值来读，区别只是那个值不一定真能取到 | A07、C10 |
| 最大后验估计 | maximum a posteriori, MAP | 在似然上再乘先验（看数据之前对参数的判断），选乘积最大的那个参数值 | A07 |
| 矩估计 | method of moments | 让理论上的均值、方差等于样本的均值、方差，反过来解出参数 | A07 |
| 得分函数 | score | 对数似然对参数的导数。在最大似然估计处等于 0。扩散模型（B16）里的「得分」不一样：是对数密度对数据 x 的导数，指向更像真实数据的方向 | A07、B16 |
| Fisher 信息 | Fisher information | 对数似然在最高点附近有多尖。越尖，数据对参数的约束越强，估得越准 | A07、F02 |
| Cramér–Rao 下界 | Cramér–Rao bound | 无偏估计的方差再小也有个底：不会低于 Fisher 信息的倒数 | A07 |
| 充分统计量 | sufficient statistic | 把一批数据压缩成几个数，关于参数的信息一点没丢。例如方差已知的正态分布，留下样本均值就够了 | F01、C09 |
| 指数族 | exponential family | 一大类分布的统一写法，正态、二项、泊松、Gamma 都在里面。写成这个样子后，很多结论推一次就都能用 | A12 |
| 收缩 | shrinkage | 把不太可靠的估计往一个共同的中心（例如 0 或总平均）拉一拉。多一点偏差，换来小得多的方差 | A13、B03、D05 |
| 影响函数 | influence function | 往数据里掺进一点点某个数值，估计值会变多少（按掺进去的比例折算） | D09、F10 |
| 泛函 | functional | 输入是一整个分布、输出是一个数的函数。均值、中位数、方差都是 | D09、F10 |
| 崩溃点 | breakdown point | 数据里坏掉多大比例，估计值就可以被带到任意远。均值是 0，中位数是 50% | D09 |
| 自由度 | degrees of freedom | 估完参数之后，数据里还剩几个能自由变动的数。每估一个参数就用掉一个，所以常见 n−1、n−p。正则化模型的「有效自由度」反过来数：模型实际用掉了几个参数 | A08、A11、B03 |
| nuisance（扰动参数、冗余参数） | nuisance parameter | 我们不关心、但不估计它就算不出目标的那些量 | F02、F10 |

## 2. 检验与区间

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 原假设 / 备择假设 | null / alternative hypothesis | 原假设（也叫零假设）是默认成立、等着被数据推翻的说法，通常是「没有差别」。备择假设是和它对立的说法，例如「有差别」 | A08 |
| 显著性水平 / 临界值 | significance level, α / critical value | 显著性水平是事先定好、能接受的误报概率，通常取 5%。临界值是统计量要越过的那条线，例如 1.96 | A08 |
| 置信区间 | confidence interval, CI | 以 95% 为例：用同样的办法重复做很多次，约 95% 的区间会套住真值。不是说「真值有 95% 的概率在这一个区间里」 | A08 |
| 覆盖率 | coverage | 重复很多次，区间套住真值的比例。方法用错了，号称 95% 的区间，实际覆盖率可能低得多 | A08 |
| p 值 | p-value | 假设原假设是真的，出现「像现在这样极端，或者更极端」的数据的概率。它不是原假设为真的概率 | A08 |
| 第一类错误 | type I error | 误报：本来没有效应，却说有。它的概率也叫假阳性率 | A08 |
| 第二类错误 | type II error | 漏报：本来有效应，却没查出来 | A08 |
| 功效 | power | 真的有效应时，能把它查出来的概率 | A08 |
| 似然比 | likelihood ratio, LR | 同一批数据，在一种假设下出现的可能性，除以在另一种假设下的。大于 1，说明数据更支持前一种 | A01、A08 |
| 似然比检验 | likelihood ratio test, LRT | 比较「加约束」（原假设）和「不加约束」两种情况下，数据的最大似然差多少。差得多，说明约束不合理 | A08 |
| Wald 检验 | Wald test | 看估计值离假设的值有几个标准误 | A08 |
| score 检验（得分检验） | score test | 站在假设的参数值上看对数似然的坡度。坡很陡，说明最高点在别处，假设不对 | A08 |
| 枢轴量 | pivot | 分布不依赖未知参数的量，例如 t 统计量。有了它就能反过来得到置信区间 | A08 |
| 族错误率 | family-wise error rate, FWER | 做一批检验，至少误报一个的概率 | A09 |
| 错误发现率 | false discovery rate, FDR | 你宣布的「发现」里，平均有多大比例是误报 | A09 |
| BH 方法 | Benjamini–Hochberg | 控制错误发现率的标准做法。把 m 个 p 值从小到大排好，第 k 个和 kq/m 比，q 是你能接受的误报比例。找到最后一个没超过这条线的，它和排在它前面的全算发现 | A09 |
| BY 方法 | Benjamini–Yekutieli | BH 的保守版本。检验之间怎么相关都成立，代价是门槛严得多 | A09、F04 |
| PRDS | positive regression dependence on a subset | 一种「正相关」条件：大致说，一个检验统计量偏大时，别的也倾向于偏大。满足它，BH 仍然有效 | F04 |
| Bootstrap（自助法） | bootstrap | 从手上的样本里有放回地重抽很多次，用重抽结果的波动，代替「换一批样本」的波动。C12 的「自举」和 G09 的「自举法」不是它：前者拿自己的估计当学习目标，后者由短到长逐段解出利率曲线 | A10 |
| BCa | bias-corrected and accelerated | 修正了偏差和偏斜的自助法区间 | A10 |
| 置换检验 | permutation test | 如果两组没有差别，标签就可以随便换。反复打乱标签，看真实的差值在打乱后的结果里排在哪里 | A10 |
| Jackknife（刀切法） | jackknife | 每次去掉一个观测重算一遍，看结果变多少 | A10 |
| 序贯概率比检验 | sequential probability ratio test, SPRT | 每来一个数据，就更新一次似然比（备择假设比原假设）。高过上线就拒绝原假设，低过下线就接受原假设，在两条线之间就继续收数据 | C03 |
| e 值 | e-value | 一种证据的度量：原假设成立时平均不超过 1。像一场公平赌局的本金倍数，越大越说明原假设不对。C02 提到的 E 值是另一个东西：未观测的混杂至少要多强，才能推翻结论 | F04 |
| 选择后推断 | post-selection inference | 先用数据挑变量，再用同一份数据做检验，p 值会偏小。这类方法把「挑过」这件事算进去 | F03 |
| 效应量 | effect size | 差别有多大，而不是显不显著。常用「差值除以标准差」来量 | A08、F09 |

## 3. 回归

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 最小二乘 | ordinary least squares, OLS | 找一条线，让所有点到线的竖直距离的平方和最小 | A11 |
| 残差 | residual | 观测值减去模型的拟合值，也就是模型没解释掉的部分 | A11 |
| BLUE | best linear unbiased estimator | 最优线性无偏估计：在「对 y 加权求和、而且平均不偏」的办法里，方差最小的那个 | A11 |
| 设计矩阵 | design matrix | 把所有解释变量排成一张表：一行一个观测，一列一个变量 | A11 |
| 帽子矩阵 | hat matrix | 把观测值 y 变成拟合值 ŷ 的那个矩阵 | A11 |
| 杠杆值 | leverage | 一个点对它自己的拟合值有多大影响，在 0 到 1 之间。横坐标离中心越远，杠杆越大 | A11 |
| Cook 距离 | Cook's distance | 删掉一个点，所有拟合值一共会变多少 | A11 |
| 方差膨胀因子 | variance inflation factor, VIF | 因为解释变量之间相关，系数的方差被放大了多少倍 | A11 |
| 异方差 | heteroskedasticity | 各个观测的噪声大小不一样 | A11 |
| HC 标准误 | heteroskedasticity-consistent | 允许噪声大小不一的标准误。HC0 是最早的版本，HC3 在小样本里更可靠 | A11 |
| HAC / Newey–West | heteroskedasticity and autocorrelation consistent | 既允许噪声大小不一，又允许前后几期相关的标准误。它估的是「长期方差」：把各期之间的相关也算进去的方差。GARCH 里的「长期方差」是另一个意思：波动最终回到的平均水平 | D07、A06 |
| 聚类标准误 | cluster-robust standard error | 允许同一组里的误差相关。这时真正的样本量更接近组数，而不是行数。「聚类」在这里指数据天然成组，和 B08 的聚类算法无关 | D07、G01 |
| 三明治方差 | sandwich variance | 「面包 × 肉 × 面包」形状的方差公式：两边是假设噪声均匀时就有的部分，中间换成从残差估出来的真实噪声 | A11 |
| FWL 定理 | Frisch–Waugh–Lovell | 多元回归里某个变量的系数，等于先从两边剔除其他变量的影响，再做一元回归得到的系数 | A11 |
| 内生性 | endogeneity | 解释变量和误差有关系，例如漏了一个共同原因。这时样本再多，系数也估不对 | A11、C02 |
| 广义线性模型 | generalized linear model, GLM | 把线性回归推广到 0/1、计数这类结果：先算一个线性组合，再用一个函数把它变成概率或均值 | A12 |
| 逻辑回归 / 对数几率 | logistic regression / log-odds, logit | 预测「是或否」的概率。概率 p 除以 1−p 再取对数，叫对数几率。逻辑回归假设它是各个变量的加权和，再用 S 形曲线变回 0 到 1 之间的概率 | A12、B04 |
| 连接函数 | link function | 把均值（例如 0 到 1 之间的概率）拉到整条数轴上的函数，这样才能用线性组合来表示 | A12 |
| 迭代（重）加权最小二乘 | iteratively reweighted least squares, IRLS | 把没有现成公式的拟合问题，变成一轮又一轮的加权最小二乘，每轮按上一轮的结果重新定权重。广义线性模型和稳健回归都用它 | A12、D09 |
| 偏差 | deviance | 模型离「完美拟合」有多远，用对数似然来量，作用和残差平方和一样。注意它和估计的「偏差（bias）」是两回事 | A12 |
| 分位数回归 | quantile regression | 不预测平均值，而是预测「有 5% 的可能比它更低」这样的分位数 | D09 |
| 固定效应 / 随机效应 | fixed / random effects | 面板数据里，固定效应是给每个单位单独一个常数；随机效应是把各组的差别看成从同一个分布里抽出来的，组与组可以互相借信息。「固定效应」还有两种用法：混合模型里指各组共用的系数，元分析（G13）里指假设所有研究的真实效应相同 | G01、G13 |
| 部分池化 | partial pooling | 每组的估计 = 自己的平均和总平均的加权平均。自己的数据越少，越靠近总平均。A13 叫「部分汇总」 | G01、A13 |
| REML | restricted maximum likelihood | 限制极大似然：先扣掉估计均值用掉的自由度，再估方差，避免把方差估小 | G01 |
| 组内相关系数 | intraclass correlation, ICC | 总波动里，有多大比例来自「组和组不一样」 | G01、C03 |

## 4. 概率与极限

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 密度函数 / 分布函数 | probability density function, PDF / cumulative distribution function, CDF | 密度函数越高的地方，数值越容易出现；一段区间的概率是曲线下的面积。分布函数 F(x) 是「不超过 x」的概率，从 0 升到 1 | A03 |
| 分位数 | quantile | 5% 分位数，就是有 5% 的可能比它更低的那个数。中位数是 50% 分位数 | A03 |
| $\Phi$ / $\varphi$ | standard normal CDF / PDF | 标准正态（均值 0、方差 1）的分布函数和密度函数。例如 $\Phi(1.96)\approx0.975$。$\Phi^{-1}$ 反过来，由概率查数值 | A03 |
| 卡方分布 / t 分布 | chi-squared, $\chi^2$ / Student's t | k 个独立的标准正态，各自平方再加起来，就是自由度为 k 的卡方分布。t 分布像正态但尾巴更厚，自由度越小越厚；标准差也要从数据里估时用它 | A03 |
| 矩 / 偏度 / 峰度 | moment / skewness / kurtosis | X 的 k 次方的平均叫 k 阶矩，一阶矩就是均值。偏度看分布往哪边歪。峰度看极端值多不多：正态是 3，减去 3 叫超额峰度 | A05 |
| 条件期望 | conditional expectation | 知道 X 之后，Y 平均是多少，记作 $\E[Y\mid X]$。X 不同，答案也不同，所以它是 X 的函数 | A01 |
| 指示函数 | indicator function | 记作 $\ind\{\cdot\}$：括号里的条件成立就是 1，不成立就是 0。对它取平均，得到的就是条件成立的概率 | C11 |
| Jensen 不等式 | Jensen's inequality | 对碗形（凸）的函数，「先代入再平均」不会小于「先平均再代入」。例如 1 和 3：平方的平均是 5，平均的平方是 4。对倒扣的碗（凹），方向相反 | A05 |
| 蒙特卡洛 | Monte Carlo, MC | 算不出来的概率或平均值，就让计算机随机模拟很多次，用模拟结果的平均当答案。模拟次数有限带来的误差，叫蒙特卡洛标准误（MCSE） | G05 |
| 大数定律 | law of large numbers, LLN | 样本越多，样本均值越靠近真正的均值 | A06 |
| 中心极限定理 | central limit theorem, CLT | 很多个独立的量加起来，不管单个长什么样，总和都接近正态分布（前提是方差有限） | A06 |
| 几乎必然 | almost surely | 概率为 1 地发生。例外不是没有，而是概率为 0 | A06 |
| 依概率收敛 | convergence in probability | 偏离超过任何一个固定小量的概率，随样本增多趋于 0 | A06 |
| 依分布收敛 | convergence in distribution | 不是说数值靠近，而是说直方图的形状越来越像 | A06 |
| Delta 方法 | delta method | 估计值近似正态，套上一个光滑函数后仍近似正态，方差乘以导数的平方 | A06 |
| Slutsky 定理 | Slutsky's theorem | 一个量收敛到正态，另一个收敛到常数，相乘相加时可以把那个常数直接代进去 | A06 |
| 矩母函数 | moment generating function, MGF | 把 $e^{tX}$ 取平均，得到 t 的一个函数 $\E e^{tX}$。对 t 求 k 次导、再令 t=0，就得到 X 的 k 阶矩 | A05 |
| 特征函数 | characteristic function | 矩母函数的替代品：把 $e^{tX}$ 换成复数的 $e^{itX}$。好处是任何分布都有 | A05 |
| 累积量 | cumulant | 矩母函数取对数，在 0 处求导得到的数。前两个就是均值和方差；独立变量相加时，累积量直接相加 | A05 |
| 概率积分变换 | probability integral transform, PIT | 把一个连续随机变量代进它自己的分布函数，得到 0 到 1 之间的均匀分布。反过来，代进预测分布后不均匀，就说明预测分布不对 | A03、C10、E10 |
| 支撑 | support | 一个分布可能取到的所有值的范围 | A03 |
| 厚尾 | heavy tail | 极端值出现得比正态分布预计的多得多 | A03、C06 |
| 渐近 | asymptotic | 样本量趋于无穷时成立；样本有限时只是近似 | A06 |
| $O(\cdot)$ 记号 | big-O | 只看变化的快慢，不管前面的常数。例如 $O(n^2)$：n 变成 2 倍，它大约变成 4 倍 | B11 |
| $O_p(1)$ / $o_p(1)$ | big / little o in probability | $O_p(1)$：随机，但大小受控，不会跑到无穷。$o_p(1)$：随机，但越来越接近 0。$o_p(n^{-1/2})$：比 $1/\sqrt n$ 更快地接近 0 | F10 |
| Glivenko–Cantelli 定理 | — | 样本越来越多时，经验分布函数整条曲线都贴近真正的分布函数 | C10 |
| Donsker 定理 | — | 步数越来越多、每步越来越小的随机游走，整条路径会趋近布朗运动（D03）。经验分布函数和真分布函数之差放大 $\sqrt n$ 倍后，也趋近一条随机曲线，叫布朗桥（C10）。它是中心极限定理的「整条曲线」版本 | D03、C10 |
| DKW 不等式 | Dvoretzky–Kiefer–Wolfowitz | 给经验分布函数画一条有保证的误差带，不需要知道真分布是什么 | C10 |

## 5. 线性代数与优化

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 协方差矩阵 | covariance matrix, $\Sigma$ | 把多个变量的波动和联动排成一张表：对角线上是各自的方差，其余位置是两两之间的协方差。任何组合的方差都能用它算出来 | A16 |
| 半正定 | positive semidefinite, PSD | 矩阵 A 对任何向量 x 都有 $x\T Ax\ge0$。协方差矩阵都是这样，因为任何组合的方差都不会是负数 | B05、D05 |
| 秩 | rank | 两个意思。矩阵的秩（G07、C13）：真正独立的行或列有几个，秩低说明数据背后只有几个来源。数据的秩（C10）：从小到大排第几名，秩检验只看名次、不看数值 | G07、C10 |
| 迹 | trace | 对角线上的数加起来。常用性质是 tr(AB)=tr(BA) | A11 |
| 投影 | projection | 从一个点向一条线或一个平面作垂线，垂足就是投影，也就是面上离它最近的点 | A11 |
| 特征值 / 特征向量 | eigenvalue / eigenvector | 矩阵只拉伸、不转向的那些方向叫特征向量，拉伸的倍数叫特征值。对协方差矩阵，它们是数据散布的主方向和沿该方向的方差 | A16 |
| 奇异值分解 | singular value decomposition, SVD | 任何矩阵都能拆成三步：旋转、沿坐标轴拉伸、再旋转。拉伸的倍数叫奇异值 | G07、B03 |
| Cholesky 分解 | Cholesky decomposition | 把正定矩阵写成「下三角矩阵 × 它的转置」，相当于给矩阵开平方。用来解方程，也用来生成相关的随机数 | A16、B10 |
| Schur 补 | Schur complement | 原来的方差减去被已知变量解释掉的部分，也就是剩下的不确定性 | A16 |
| 白化 | whitening | 做一次线性变换，让各个变量方差都是 1、彼此不相关 | F06 |
| 条件数 | condition number | 矩阵最大和最小奇异值之比（协方差矩阵用特征值算）。越大，输入的小误差会被放大得越厉害。在优化里，它是最陡和最平两个方向的弯曲程度之比，越大，梯度下降走得越慢 | B11、G08 |
| 雅可比 | Jacobian | 一阶导数排成的矩阵。做变量替换时，它的行列式是体积放大的倍数 | A05 |
| 梯度 | gradient | 函数对每个参数分别求导，排成一个向量。它指向上升最快的方向，所以求最小值要往反方向走 | B11 |
| Hessian（海森矩阵） | Hessian | 二阶导数排成的矩阵，描述曲面在各个方向上弯得多厉害 | B11、B04 |
| 凸 | convex | 碗的形状：任意两点连线都在曲面上方。好处是没有「假的」最低点 | G08 |
| 拉格朗日乘子 | Lagrange multiplier | 给约束定的价格：约束放松一点点，目标能改善多少 | G08、B05 |
| KKT 条件 | Karush–Kuhn–Tucker | 带约束的最优点必须满足的一组条件。核心是：每个约束要么刚好卡住，要么它的价格（乘子）是 0 | G08、B05 |
| 对偶问题 | dual problem | 换一个角度看同一个优化问题：以求最小值为例，不直接找最优解，而是找最好的下界。凸问题里两边通常相等。G05 的「对偶变量（antithetic variates）」是另一回事：成对使用方向相反的随机数，让误差互相抵消 | G08、B05 |
| 次梯度 | subgradient | 函数有尖角、没有导数时的替代品：尖角处所有「不穿过曲线的切线」的斜率 | B03 |
| 范数 L1 / L2 | L1 / L2 norm | 量一个向量有多大的两种办法：L1 是各分量绝对值之和，L2 是平方和开根号 | B03 |
| 稀疏 | sparse | 绝大部分是 0，只有少数几个不是。G04 的「稀疏化（thinning）」是另一回事：从候选事件里随机删掉一部分 | B03、G07 |
| 核范数 | nuclear norm | 奇异值之和。约束它，矩阵的秩就会变低，就像 L1 让系数变稀疏 | G07 |
| 不动点 | fixed point | 代进规则再算一遍，结果还是它自己的那个点。博弈的均衡、清算级联最终的跌幅，都是不动点 | E01、E06 |

## 6. 贝叶斯

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 先验 / 后验 | prior / posterior | 先验是看数据之前的判断，后验是看完数据之后的判断 | A13 |
| 共轭 | conjugate | 先验和后验属于同一种分布，更新时只要改几个参数 | A13 |
| 边际似然 | marginal likelihood, evidence | 把参数按先验平均掉之后，这批数据出现的可能性。用来比较模型 | B10、F02 |
| 马尔可夫链蒙特卡洛 | Markov chain Monte Carlo, MCMC | 让一个点按规则随机走动，使它在每个位置停留的时间正比于后验概率，再用走过的这串点（叫一条链）代替后验 | A13 |
| $\hat R$ | R-hat | 同时跑几条互不相干的链，比较「不同链之间的差别」和「每条链自己的波动」。接近 1，说明各条链走到了同一片地方 | A13、F08 |
| 有效样本量 | effective sample size, ESS | N 个互相关联、或权重不均的样本，抵得上多少个独立等权的样本 | A13、C02、F08 |
| 哈密顿蒙特卡洛 | Hamiltonian Monte Carlo, HMC | 把参数看成一个在山谷里滑动的小球，借助坡度一次走得很远，又不容易被拒绝 | F08 |
| NUTS | no-U-turn sampler | 自动决定小球滑多远的 HMC：一旦开始往回走就停 | F08 |
| 发散 | divergence | 小球的模拟误差突然变得很大，说明那里的形状太陡太窄，采样结果不可信 | F08 |
| 变分推断 | variational inference, VI | 用一个简单的分布去贴近复杂的后验，把「算积分」换成「做优化」 | B16、F08 |
| 证据下界 | evidence lower bound, ELBO | 数据对数似然的一个下界。把它往上推，近似分布就越来越像真正的后验 | B16、F08 |

## 7. 机器学习

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 经验风险最小化 | empirical risk minimization, ERM | 选在训练数据上平均损失最小的模型 | B01 |
| 过拟合 | overfitting | 把训练数据里的噪声也学进去了，换一批数据就不灵 | B01 |
| 偏差–方差权衡 | bias–variance tradeoff | 模型太简单，学不到规律；太复杂，跟着噪声跑。总误差最小的点通常在中间 | B01 |
| 正则化 | regularization | 在损失后面加一项惩罚，不让参数太大或太多，防止过拟合。岭回归和 Lasso 都属于这一类 | B03 |
| 交叉验证 | cross-validation, CV | 把数据分成几份，轮流留一份当考题，其余用来学。常用来挑超参数：惩罚有多强、树有多深这类要事先定好的设置 | B02 |
| 样本内 / 样本外 | in-sample / out-of-sample | 样本内是拿来估参数、挑模型的数据，样本外是模型没见过的数据。只有样本外的成绩才说明模型有用 | B02、B18 |
| 召回率 / 真正例率 | recall / true positive rate, TPR | 真正的正例里，抓到了多少 | B02 |
| 假正例率（假阳性率） | false positive rate, FPR | 真正的负例里，误报了多少。在检验和实验的章节里，它就是第一类错误的概率 | B02、C03 |
| 精确率 | precision | 报出来的里面，有多少是真的 | B02 |
| ROC / AUC | receiver operating characteristic / area under curve | ROC 是门槛从严到松时，抓到率对误报率的曲线。AUC 是曲线下的面积，等于随机挑一个正例和一个负例，正例打分更高的概率 | B02 |
| 校准 | calibration | 说 70% 的那些事，真的有七成发生。共形预测（C07）的「校准集」是另一回事：不参与训练、专门用来定区间宽度的数据 | B02 |
| 岭回归 | ridge | 最小二乘加上系数平方和的惩罚。所有系数一起变小，但不会变成 0 | B03 |
| Lasso | least absolute shrinkage and selection operator | 最小二乘加上系数绝对值之和的惩罚。一部分系数会正好变成 0，等于顺便选了变量 | B03 |
| 核技巧 | kernel trick | 不用真的算出高维特征，只用一个函数，就直接得到两个点在高维空间里的内积，也就是相似程度 | B05 |
| 支持向量机 | support vector machine, SVM | 在两类点之间找一条最宽的街道，街道边上的点决定了它的位置 | B05 |
| 随机森林 | random forest | 用重抽的数据和随机的一部分特征种很多棵树，再取平均 | B07 |
| 梯度提升树 | gradient boosted decision trees, GBDT | 一棵一棵地加小树，每棵新树专门修正前面剩下的误差 | B07 |
| 主成分分析 | principal component analysis, PCA | 找数据散布最大的几个方向，用它们代替原来的很多变量 | A16、B09 |
| k 近邻 | k-nearest neighbors, KNN | 看最近的 k 个样本是什么，就猜什么 | B04 |
| EM 算法 | expectation–maximization | 有些东西（隐变量）看不见时的估计办法：先按当前参数猜它，再按猜的结果更新参数，来回交替 | B08、C09 |
| 高斯混合模型 | Gaussian mixture model, GMM | 假设数据来自几个正态分布的混合，估计每个分布的位置和每个点属于谁 | B08 |
| 高斯过程 | Gaussian process, GP | 给「未知函数」定一个分布：靠得近的点，函数值也相近。看到几个点后，别处的预测和不确定性都能算出来 | B10 |
| 随机梯度下降 | stochastic gradient descent, SGD | 每次只用一小批数据算下坡方向，走一小步 | B11 |
| 反向传播 | backpropagation | 用链式法则从输出往回一层层算梯度，每个中间结果只算一次 | B12 |
| 多层感知机 | multilayer perceptron, MLP | 最基本的神经网络：一层线性变换、一层非线性，反复叠起来 | B12 |
| 卷积神经网络 | convolutional neural network, CNN | 用同一个小窗口扫过整张图，在每个位置找同样的局部花纹 | B13 |
| 循环神经网络 | recurrent neural network, RNN | 一步一步读序列，每读一步更新一次「记忆」 | B14 |
| LSTM | long short-term memory | 给记忆装上门的循环网络，自己决定留什么、忘什么，能记得更久 | B14 |
| 注意力 | attention | 每个词去看其他所有词，按相关程度取加权平均 | B15 |
| softmax | — | 把一组任意的打分变成加起来等于 1 的概率，打分高的占得多 | B04、B15 |
| 变分自编码器 | variational autoencoder, VAE | 把数据压缩成一个带随机性的小向量，再从小向量还原，学会后就能生成新数据 | B16 |
| 生成对抗网络 | generative adversarial network, GAN | 一个网络造假，一个网络辨假，互相逼着进步 | B16 |
| 扩散模型 | diffusion model | 先学会一步步去掉噪声，再从纯噪声出发，一步步还原出一张图 | B16 |
| 平均不纯度下降 | mean decrease in impurity, MDI | 每个特征在树的分裂里一共贡献了多少，把它当作重要性 | B06、B17 |
| 部分依赖图 | partial dependence plot, PDP | 把一个特征强行设成某个值，看所有样本的平均预测是多少 | B17 |
| SHAP | Shapley additive explanations | 把一次预测拆成各个特征的贡献，用的是博弈论里「公平分账」的办法 | B17 |
| 回测 | backtest | 把策略放到历史数据上，假装当时就在交易，看它会赚多少。「VaR 回测」（C06）是另一件事：检查亏损超过 VaR 的天数对不对 | B18、C06 |
| 前推验证 | walk-forward validation | 永远用过去训练、用未来检验，一段一段往前推 | B18 |
| 数据泄漏 | data leakage | 训练时不小心用到了预测那一刻还不知道的信息 | B18 |
| 信息系数 | information coefficient, IC | 预测值和实际收益的相关系数。B18 和 G14 用普通相关系数算，业界也常用排名来算 | B18、G14 |

## 8. 信息论与分布距离

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 熵 | entropy | 平均来说，结果有多难猜 | F01 |
| 交叉熵 | cross-entropy | 真实分布是 p，你却按 q 来下注，平均要付出多少代价 | F01 |
| KL 散度 | Kullback–Leibler divergence | 用 q 代替 p 要多付出的代价。只有两者相同时才是 0；交换 p 和 q，结果不一样 | F01 |
| 互信息 | mutual information | 知道 X 之后，Y 的不确定性减少了多少 | F01 |
| JS 散度 | Jensen–Shannon divergence | KL 的对称版本：两个分布各自和它们的平均比 | B16、F09 |
| Wasserstein 距离 | Wasserstein / earth mover's distance | 把一堆沙子从一个形状搬成另一个形状，最少要花多少力气（搬的量乘以搬的距离） | F09 |
| MMD | maximum mean discrepancy | 比较两组样本「组内的相似」和「组间的相似」。两组来自同一个分布时，它接近 0 | F09 |
| AIC / BIC | Akaike / Bayesian information criterion | 给模型打分，越小越好：拟合得好就减分，参数多就加分。BIC 对参数罚得更重，倾向选更简单的模型 | F02、A14 |

## 9. 时间序列与状态空间

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 平稳 | stationary | 统计规律不随时间变：均值、方差、前后的相关性都保持不变 | A14 |
| 冲击 / 新息 | shock / innovation | 这一期新出现、用过去的信息预测不到的那部分变动。和「价格冲击」（自己的单子推动价格）不是一回事 | A14、C04 |
| 自相关函数 | autocorrelation function, ACF | 序列和它自己 k 期之前（叫滞后 k 期）的相关系数 | A14 |
| 偏自相关函数 | partial autocorrelation function, PACF | 扣掉中间几期的影响后，还剩下的相关 | A14 |
| AR 模型 | autoregressive | 用自己过去的值预测现在 | A14 |
| MA 模型 | moving average | 现在的值 = 平均水平 + 这一期和过去几期冲击的加权和。和画图用的移动平均线不是一回事 | A14 |
| 半衰期 | half-life | 偏离平均水平之后，平均要过多久，偏离才缩小一半 | A14、D03、D08 |
| 单位根 | unit root | 冲击的影响永远不消失，序列像随机游走一样到处漂 | A14 |
| ADF 检验 | augmented Dickey–Fuller | 检验有没有单位根。原假设是「有」，拒绝了才说明序列会往回走 | A14 |
| KPSS 检验 | Kwiatkowski–Phillips–Schmidt–Shin | 和 ADF 反过来，原假设是「平稳」 | A14 |
| 协整 | cointegration | 两个序列各自到处漂，但它们的某个组合不漂，像醉汉和他牵着的狗 | A15、D08 |
| 波动率聚集 | volatility clustering | 大涨大跌的日子后面，往往还是大涨大跌；平静的日子后面，往往还是平静 | A15 |
| GARCH | generalized autoregressive conditional heteroskedasticity | 今天的波动由三部分决定：一个保底常数、昨天的涨跌幅、昨天的波动 | A15 |
| EWMA | exponentially weighted moving average | 指数加权平均：越近的数据权重越大，权重按固定比例往回递减 | A15 |
| VAR 模型 | vector autoregression | 几个序列一起，用大家的过去预测每一个。注意和 VaR（在险价值）区分 | A15 |
| HAR 模型 | heterogeneous autoregressive | 用过去一天、一周、一个月三个尺度的波动率，预测明天的波动率 | E10、B14 |
| 已实现波动率 | realized volatility, RV | 把一天切成很多小段，各段收益的平方加起来叫已实现方差，再开根号就是这一天的已实现波动率 | D06、D04 |
| 卡尔曼滤波 | Kalman filter | 真值看不见、观测有噪声时，每来一个观测，就在「预测」和「观测」之间按可信度取折中 | C04 |
| 隐马尔可夫模型 | hidden Markov model, HMM | 背后有个看不见的状态在切换（例如平静和动荡），我们只能从表面的数据去猜它。这种市场状态也叫体制（regime） | C05 |
| 漂移 | drift | 两个意思。随机过程里（D03）：除去随机波动，平均每单位时间往哪边走多少。机器学习里（B18、F09）：数据的分布随时间变了，旧模型不再合适 | D03、B18 |
| CUSUM | cumulative sum | 把每次偏离正常值的量累加起来，低于 0 就归零重来，累到一定高度就报警 | D10 |
| 平均运行长度 | average run length, ARL | 从开始监控到报警，平均要等多少步。没有变化时越长越好，有变化时越短越好 | D10 |
| 粒子滤波 | particle filter / sequential Monte Carlo, SMC | 用一大群带权重的「猜测」去跟踪看不见的状态，猜得准的多复制，猜得差的淘汰 | D10 |

## 10. 随机过程

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 马尔可夫链 | Markov chain | 一步步变化的状态，下一步去哪里只取决于现在在哪里，和更早的历史无关。走久了，停在各个状态的时间比例通常会稳定下来，叫平稳分布 | C05、A13 |
| 布朗运动 | Brownian motion | 连续时间的随机游走：随机地上下走，每一小段怎么走和以前无关，方差和时间长度成正比 | D03 |
| 几何布朗运动 | geometric Brownian motion, GBM | 对数价格做布朗运动，所以价格不会变成负数 | D03 |
| OU 过程 | Ornstein–Uhlenbeck | 带弹簧的随机游走：离均值越远，往回拉得越狠 | D03 |
| 信息流（滤子）$\mathcal F_t$ | filtration | 到时刻 t 为止知道的全部信息。写成 $\E[\cdot\mid\mathcal F_t]$，就是只用这些信息做预测 | D03 |
| 鞅 | martingale | 公平赌局：根据目前知道的一切，下一步的平均值就等于现在的值 | D03 |
| 停时 | stopping time | 一个「什么时候停」的规则。停不停，只能看到目前为止的信息，不能偷看未来 | E07、F04 |
| 二次变差 | quadratic variation | 把路径切成很细的小段，各段变动的平方和。布朗运动的二次变差正好等于时间 | D03 |
| Itô 引理 | Itô's lemma | 随机过程的链式法则，比普通的多出一个二阶项，因为随机波动的平方和时间一个量级 | D03 |
| 风险中性测度 | risk-neutral measure | 一套调整过的概率：在它下面，所有资产的平均收益都等于无风险利率。用它算平均、再折现，就得到无套利价格，也就是没有人能空手赚到钱的价格 | D04 |
| 泊松过程 | Poisson process | 事件一个个独立地到来，平均速率固定 | A04、G04 |
| 强度 | intensity | 「下一瞬间发生事件」的速率，可以随时间变 | G04 |
| Hawkes 过程 | Hawkes process | 会自我激发的事件流：每发生一次，短时间内再发生的可能性就升高 | D06、G04 |
| 风险函数 | hazard function | 到现在还没发生的条件下，下一瞬间发生的速率。F02 的「风险函数（risk function）」是另一个东西：真值给定时，一个估计方法平均损失多少 | C08 |

## 11. 因果与实验

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 潜在结果 | potential outcome | 同一个人「接受处理」（例如拿到返佣）和「不接受」两种情况下各自的结果。我们只能看到其中一个 | C01 |
| 平均处理效应 | average treatment effect, ATE | 让所有人都接受处理，和都不接受，平均差多少 | C01 |
| ATT | average treatment effect on the treated | 只看实际接受了处理的那些人，处理对他们的平均效果 | C01 |
| CATE | conditional average treatment effect | 某一类人的平均效果，例如「小户」和「大户」分开看 | F07 |
| SUTVA | stable unit treatment value assumption | 两条假设：你的结果只和你自己有没有被处理有关，和别人无关；处理只有一个版本 | C01 |
| 选择偏差 | selection bias | 两个意思。因果推断里（C01）：两组人在处理之前就不一样，直接相比会把这份差别算成效果。回测和多重检验里（A09）：从很多结果里挑最好的，它的成绩多半偏高 | C01、A09 |
| 混杂 | confounding | 有一个共同原因，既影响谁被处理，又影响结果 | C01 |
| 协变量 / 控制变量 | covariate / control variable | 除了处理和结果之外、事先测到的特征，例如账户规模。把它放进模型，是为了拿同一类人来比。G05、C12、C14、G12 的「控制变量（control variate）」是另一回事：一个均值已知的相关量，用来抵消随机误差 | C01、G05 |
| 可交换 | exchangeable | 两个意思。因果推断里（C01）：两组人在处理之前没有系统差别，对调分组也一样。共形预测和置换检验里（C07、A10）：把数据的顺序打乱，分布不变 | C01、C07 |
| 重叠 | overlap / positivity | 每一类人里，被处理的和没被处理的都有，这样才有得比。B18、D07 的「重叠」是另一回事：相邻几天的多日收益共用了同一段时间 | C01、C02 |
| 有向无环图 | directed acyclic graph, DAG | 用箭头画出谁影响谁，而且不会绕回自己 | C01 |
| 对撞点 | collider | 两个箭头同时指向的变量。按它筛选样本，会让两个本来无关的原因看起来相关 | C01 |
| 倾向得分 | propensity score | 按一个人的特征，他被处理的概率 | C02 |
| 逆概率加权 | inverse probability weighting, IPW | 每个人的权重，是「他进入实际那一组的概率」的倒数。本来不太可能被处理却被处理了的人，权重就大一些，两组重新可比 | C02 |
| 双稳健估计 | augmented IPW, AIPW | 同时用结果模型（预测结果的回归）和倾向得分，两个里只要有一个对，估计就对 | C02 |
| 双重机器学习 | double / debiased machine learning, DML | 用机器学习扣掉协变量的影响，再估计处理效应，并且专门设计成不怕机器学习的小误差 | C02、F10 |
| 双重差分 | difference-in-differences, DiD | 处理组的前后变化，减去对照组的前后变化 | C02 |
| 平行趋势 | parallel trends | 没有处理的话，两组本来会同步变化 | C02 |
| 双向固定效应 | two-way fixed effects, TWFE | 回归里同时给每个个体和每个时间各一个常数 | G02、C02 |
| 工具变量 | instrumental variable, IV | 只通过影响「处理」来影响结果的外部推力，用它来分离出真正的因果效应 | C02 |
| 两阶段最小二乘 | two-stage least squares, 2SLS | 第一步用工具变量预测处理，第二步用预测出来的处理去解释结果 | C02 |
| 断点回归 | regression discontinuity design, RDD | 比较刚过线和差一点过线的人，他们几乎一样，差别就是处理的效果 | C02 |
| 合成控制 | synthetic control | 用几个没受影响的对象加权拼出一个「替身」，当作没有处理时的样子 | C02 |
| CUPED | controlled-experiment using pre-experiment data | 用实验前的数据扣掉每个人本来的差别，让实验结果的波动更小 | C03 |
| 最小可检测效应 | minimum detectable effect, MDE | 在给定样本量下，有把握查出来的最小差别 | C03 |

## 12. 缺失、生存、极值、非参数

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| MCAR | missing completely at random | 完全随机缺失：谁缺和任何东西都无关 | C09 |
| MAR | missing at random | 随机缺失：谁缺只和已经看到的数据有关 | C09 |
| MNAR | missing not at random | 非随机缺失：谁缺和没看到的那个值本身有关 | C09 |
| 删失 | censoring | 只知道「到这时还没发生」，不知道什么时候发生 | C08 |
| Kaplan–Meier 估计 | KM | 每到一个事件时刻，用「还在的人里有多少没出事」连乘，得到存活曲线 | C08 |
| 在险价值（C06 叫风险价值） | Value at Risk, VaR | 在 95% 的日子里，亏损不会超过的那个数 | C06 |
| 期望损失 | expected shortfall, ES / CVaR | 亏损超过 VaR 的那些日子，平均亏多少。注意：G10、G03、E10、D01 等章里的「期望损失」大多是 expected loss，也就是损失的平均值，写的时候带上英文 | C06 |
| GEV | generalized extreme value | 广义极值分布：每一段时间的最大值，标准化后大致服从的分布 | C06 |
| GPD | generalized Pareto distribution | 广义帕累托分布：超过一个很高门槛的部分，大致服从的分布 | C06 |
| 尾部相依（A16 叫尾部依赖） | tail dependence | 一个资产出现极端情况时，另一个也极端的概率 | A16、G03 |
| Copula | — | 去掉各个变量自己的分布之后，剩下的「怎么一起动」 | A16、G03 |
| 经验分布函数 | empirical CDF, ECDF | 每个数值以下的样本占多大比例，画成一级一级的台阶 | C10 |
| KS 距离 | Kolmogorov–Smirnov | 两条分布函数曲线之间，竖直方向差得最远的地方差多少 | C10 |
| 核密度估计 | kernel density estimation, KDE | 在每个数据点上放一个小山包，加起来就是平滑的直方图 | C10 |
| 带宽 | bandwidth | 小山包有多宽。太窄全是毛刺，太宽细节都糊掉。局部回归和断点回归里（C10、C02），指用目标点附近多大范围的数据；Newey–West 里（D07），指往前算几期的相关 | C10、C02、D07 |

## 13. 预测评估

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 共形预测 | conformal prediction | 留出一批数据，看模型通常错多少，再按这个幅度给新的预测画区间。不用假设误差服从什么分布，只要求数据可交换 | C07 |
| 恰当打分规则 | proper scoring rule | 让人说实话最划算的打分办法：报出你真正相信的概率，平均成绩最好。E10 里分数越小越好 | E10 |
| CRPS | continuous ranked probability score | 给「整个预测分布」打分，越小越好。预测只有一个点时，它就是绝对误差 | E10 |
| QLIKE | quasi-likelihood loss | 评价方差预测的损失。低估波动受的惩罚，比高估更重 | E10 |
| pinball 损失 | pinball / quantile loss | 评价分位数预测的损失：报低和报高的代价不一样，按分位数的比例来。例如预测 95% 分位数，报低 1 单位的代价是报高 1 单位的 19 倍 | D09、E10 |
| DM 检验 | Diebold–Mariano | 检验两个预测的损失之差，平均来说是不是 0 | E10 |
| 模型置信集 | model confidence set, MCS | 从一堆模型里逐个淘汰明显差的，留下一组「分不出高下」的 | E10 |

## 14. 金融与加密市场

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 基点 | basis point, bp | 万分之一，0.01% | D06 |
| 对数收益 | log return | 两个价格之比取对数。好处是多期收益可以直接相加。涨跌很小时，它和普通收益率几乎一样 | D02 |
| 年化 | annualized | 把短期的数换算成一年的，方便比较。收益乘以一年的期数（不算复利），波动率乘以期数的平方根：日波动 3%，按一年 365 天算，年化约 57% | D02 |
| 横截面 | cross-section | 同一个时点、不同资产之间的比较。和它相对的是时间序列：同一个资产、不同时点 | D07 |
| 敞口（暴露） | exposure | 你的盈亏有多少系在某个风险上。D07 用 β 来量：因子动 1%，你跟着动多少。G10 里是对方违约那一刻还欠你多少 | D07、G10 |
| 夏普比率 | Sharpe ratio, SR | 每承担一份波动，换来多少超额收益：超额收益的平均除以它的标准差 | D05、A06 |
| CAPM | capital asset pricing model | 资本资产定价模型：一个资产该给多少回报，只看它跟着大盘动多少（β） | D07 |
| α / β | alpha / beta | β 是跟着市场动的那部分；α 是扣掉市场之后还剩的收益 | D07 |
| 最大回撤 | maximum drawdown | 从最高点跌到之后最低点的最大跌幅 | E11 |
| 永续合约 | perpetual swap | 没有到期日的期货，靠资金费率把价格拉回现货附近 | D02 |
| 资金费率 | funding rate | 多头和空头定期互相付的钱。合约比现货贵时，多头付给空头 | D02 |
| 基差 | basis | 期货或合约价格和现货价格之差 | D02 |
| 保证金 / 杠杆 | margin / leverage | 用一小笔押金撑起一个大得多的仓位，倍数就是杠杆 | D02 |
| 强平 / 清算 | liquidation | 亏到押金快不够时，仓位被系统强行平掉。链上借贷（E06）里叫清算：任何人都可以替你还一部分债，再打折拿走抵押品。G11 的「清算向量（clearing）」是另一回事：互相欠债的各家，最后各自实际付多少 | D02、E06 |
| 标记价格 | mark price | 用来判断要不要强平的参考价，通常由几家交易所的价格合成，防止一家的价格瞬间乱跳（俗称插针）造成误伤 | D02、E11 |
| U 本位 / 币本位 | linear / inverse contract | U 本位用稳定币做押金和结算；币本位用币本身，币价跌时押金也跟着缩水 | D02、D04 |
| 中心化交易所 | centralized exchange, CEX | 公司运营的交易所，用订单簿撮合 | D06 |
| 去中心化交易所 | decentralized exchange, DEX | 跑在链上的交易所，多数没有订单簿，由资金池报价 | D02 |
| 自动做市商 | automated market maker, AMM | 按一条公式自动报价的资金池，买得越多价格越高 | D02 |
| 流动性提供者 | liquidity provider, LP | 往资金池里存两种币、赚手续费的人 | D02 |
| 无常损失 | impermanent loss, IL | 把币存进资金池，和自己拿着不动相比，少赚的那部分（还没算手续费收入） | D02 |
| LVR | loss-versus-rebalancing | 资金池总按旧价成交，被套利者赚走的那部分 | E05 |
| MEV | maximal extractable value | 谁能决定交易的先后顺序，谁就能多赚的那部分钱 | E05 |
| gas / gwei | — | gas 是链上操作的工作量单位；gwei 是报价单位，十亿分之一个 ETH | E05 |
| 内存池 | mempool | 已经发出、还没被打包的交易排队的地方，谁都能看见 | E05 |
| 预言机 | oracle | 把链外的价格送到链上的服务。D01、E04 的「随机预言机」是另一回事：把哈希函数当成理想的随机数生成器 | E06、E05 |
| 健康因子 | health factor, HF | 抵押品按折扣算的价值除以欠款。低于 1 就可以被清算 | E06 |
| LTV | loan-to-value | 开仓时最多能借到抵押品价值的百分之几。例如 80%：抵押 100 美元的币，最多借 80 美元 | E06 |
| 稳定币 | stablecoin | 设计成始终值 1 美元的币 | E06 |
| 订单簿 | limit order book | 所有挂着没成交的买单和卖单，按价格排队 | D06 |
| 买卖价差 | bid–ask spread | 最低卖价减最高买价，马上成交要付的代价。D08、E07、A15 单说「价差（spread）」时是另一个意思：两个资产的价格之差，配对交易赌它会回归 | D06、D08 |
| 滑点 | slippage | 实际成交价比下单时看到的价差了多少 | D02 |
| 价格冲击 | market impact | 你自己的单子把价格推动了多少 | D06 |
| 订单流不平衡 | order flow imbalance, OFI | 一段时间里，买方的压力比卖方大多少 | G14、E08 |
| 逆向选择 | adverse selection | 愿意和你成交的，往往是比你知道得多的人 | E08 |
| TWAP / VWAP | time- / volume-weighted average price | 按时间平均、按成交量平均的价格，也指照这个节奏拆单的执行方法 | D06、E09 |
| 隐含波动率 | implied volatility, IV | 把期权的市场价代回公式，反推出来的波动率 | D04 |
| Black–Scholes 公式 | BS | 假设价格做几何布朗运动时的期权定价公式 | D04 |
| delta 对冲 | delta hedging | 持有期权的同时买卖现货，让小幅涨跌基本不赚不亏 | D04 |
| Ledoit–Wolf 收缩 | LW | 把样本协方差矩阵往一个简单的目标拉一拉，减少估计误差 | D05 |
| Marchenko–Pastur 分布 | MP | 数据全是噪声时，样本协方差的特征值会落在哪个范围。超出这个范围的才可能是真信号 | A16、D05 |
| 因子 | factor | 能同时解释很多资产涨跌的共同来源，例如市场、规模、动量 | D07 |
| Fama–MacBeth 回归 | FM | 每一期在不同资产之间做一次回归（横截面回归），再把各期的系数当作样本求平均和标准误 | D07 |
| Kelly 准则（凯利） | Kelly criterion | 让长期财富增长最快的下注比例 | E11 |
| CRRA 效用 | constant relative risk aversion | 不管有多少钱，都愿意拿同样比例去冒险的偏好 | E07、E11 |
| 违约概率 | probability of default, PD | 在一段时间内还不上钱的概率 | G10 |

## 15. 博弈、控制与强化学习

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| 纳什均衡 | Nash equilibrium | 谁也不想单独改变做法的局面 | E01 |
| 混合策略 | mixed strategy | 按一定概率随机选择动作 | E01 |
| 子博弈完美均衡 | subgame perfect equilibrium | 走到任何一步，剩下的做法仍然是均衡，不靠说得出、做不到的威胁 | E01 |
| 后悔 / 遗憾 | regret | 和事后看来最好的固定做法相比，少赚了多少 | C11、E02 |
| 拜占庭容错 | Byzantine fault tolerance, BFT | 一部分节点作恶或出错，系统仍能达成一致 | E04 |
| 工作量证明 / 权益证明 | proof of work, PoW / proof of stake, PoS | PoW 靠算力争记账权，PoS 靠质押的币 | E04 |
| 马尔可夫决策过程 | Markov decision process, MDP | 用「状态、动作、奖励、转移概率」描述一步步做决定的问题 | C12 |
| 价值函数（值函数） | value function | 从某个状态出发，一直按某种做法走下去，平均能拿到的总奖励。B17 讲 Shapley 值时的「价值函数」是另一回事：只知道一部分特征时的预测 | C12、E07 |
| 贝尔曼方程 | Bellman equation | 现在的价值 = 这一步的奖励 + 下一步的价值（乘上折现因子，打个折） | C12、E07 |
| HJB 方程 | Hamilton–Jacobi–Bellman | 连续时间版本的贝尔曼方程 | E07 |
| UCB | upper confidence bound | 对不熟悉的选项乐观一点：平均值加上一个「了解得越少就越大」的奖励 | C11 |
| Thompson 采样 | Thompson sampling | 从每个选项的后验里各随机抽一个值，选抽到的值最大的那个。越可能是最好的选项，被选中得越多 | C11 |
| 策略梯度 | policy gradient | 直接调整做决定的规则：拿到高奖励的动作，以后更常做 | C12 |

## 16. 大语言模型与图

| 术语 | 英文 / 全称 | 大白话 | 主讲 |
|---|---|---|---|
| token | — | 模型读写的最小单位，大约是一个词或词的一部分 | C13 |
| 字节对编码 | byte pair encoding, BPE | 从单个字符开始，反复把最常挨在一起的两块合成一块，得到词表 | C13 |
| 困惑度 | perplexity | 模型平均在多少个候选里犹豫，越小越好。t-SNE（B09）的困惑度是要自己设的参数，大致是每个点看几个邻居，没有越小越好的说法 | C13、B09 |
| 监督微调 | supervised fine-tuning, SFT | 用「问题 + 标准回答」继续训练，让模型学会按要求回答 | C13 |
| LoRA | low-rank adaptation | 不动原来的大矩阵，只训练两个很窄的小矩阵，把它们的乘积加上去 | C13 |
| RLHF | reinforcement learning from human feedback | 先从人的偏好里学一个打分器，再训练模型去拿高分 | C14 |
| DPO | direct preference optimization | 跳过打分器，直接用成对的「更好 / 更差」回答训练模型 | C14 |
| embedding（嵌入向量） | embedding | 用一串数字表示一个词、一句话或一张图，意思相近的，向量也靠近 | C15 |
| InfoNCE | — | 对比学习的损失：从一堆候选里认出哪个是配对的 | C15 |
| 近似最近邻 | approximate nearest neighbor, ANN | 不逐个比较，用索引快速找到「差不多最近」的向量 | C15 |
| 检索增强生成 | retrieval-augmented generation, RAG | 先查资料，再把资料和问题一起交给模型回答 | C15 |
| 图卷积网络 | graph convolutional network, GCN | 每个节点反复和邻居取平均，再做一次变换 | C16 |
| 过平滑 | over-smoothing | 平均的次数太多，所有节点变得一模一样 | C16 |
