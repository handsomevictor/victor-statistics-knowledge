/* =========================================================================
   统计学 & 机器学习交互式教程 —— 共享工具（全局命名空间 SC）
   依赖（各页面通过 CDN 引入）：KaTeX + auto-render、Plotly、highlight.js、（可选）D3
   用法见 P1-template.html。
   ========================================================================= */
(function () {
  'use strict';
  const SC = (window.SC = window.SC || {});

  /* ---------------------------------------------------------------------
   * 1. 章节注册表 —— 全站唯一来源（导航、目录页都读这里）
   *    DONE：已通过自检并勾选的章节 id。每完成一章在此追加。
   * ------------------------------------------------------------------- */
  SC.CHAPTERS = [
    { id: 'P1', part: 'P', file: 'P1-template.html', title: '样板章节：组件演示', topics: '公式框、滑块图表、动画、折叠习题、代码块' },
    { id: 'A00', part: 'A', file: 'A00-linear-algebra.html', title: '线性代数与矩阵求导', topics: '向量与投影、矩阵乘法、秩与逆、特征值、正定、SVD、梯度与 Hessian、拉格朗日乘子' },
    { id: 'A01', part: 'A', file: 'A01-probability.html', title: '概率基础', topics: '样本空间、条件概率、贝叶斯定理、独立性、期望、方差、协方差、全期望 / 全方差' },
    { id: 'A02', part: 'A', file: 'A02-discrete-distributions.html', title: '离散分布', topics: '伯努利、二项、泊松、几何、负二项、超几何' },
    { id: 'A03', part: 'A', file: 'A03-continuous-distributions.html', title: '连续分布', topics: '均匀、正态、指数、Gamma、Beta、对数正态、t、χ²、F、柯西、帕累托' },
    { id: 'A04', part: 'A', file: 'A04-distribution-map.html', title: '分布关系图谱', topics: '变换、极限关系、共轭关系' },
    { id: 'A05', part: 'A', file: 'A05-transformations-moments.html', title: '随机变量变换与矩', topics: '变量变换公式、MGF、特征函数、偏度、峰度' },
    { id: 'A06', part: 'A', file: 'A06-limit-theorems.html', title: '极限定理', topics: '大数定律、中心极限定理、Delta 方法、厚尾时 CLT 失效' },
    { id: 'A07', part: 'A', file: 'A07-point-estimation.html', title: '点估计', topics: '矩估计、MLE、MAP、无偏 / 一致 / 有效、Fisher 信息、Cramér–Rao 下界' },
    { id: 'A08', part: 'A', file: 'A08-interval-testing.html', title: '区间估计与假设检验', topics: '置信区间、两类错误、p 值、功效、z / t / χ² / F 检验' },
    { id: 'A09', part: 'A', file: 'A09-multiple-testing.html', title: '多重检验与常见陷阱', topics: 'Bonferroni、FDR、p-hacking、辛普森悖论' },
    { id: 'A10', part: 'A', file: 'A10-resampling.html', title: '重抽样方法', topics: 'Bootstrap、置换检验、Jackknife' },
    { id: 'A11', part: 'A', file: 'A11-linear-regression.html', title: '线性回归', topics: 'OLS 投影几何、高斯-马尔可夫、推断、诊断、共线性、异方差' },
    { id: 'A12', part: 'A', file: 'A12-glm.html', title: '广义线性模型', topics: '指数族、连接函数、逻辑回归、泊松回归' },
    { id: 'A13', part: 'A', file: 'A13-bayesian.html', title: '贝叶斯统计', topics: '共轭先验、后验预测、MCMC、层次模型' },
    { id: 'A14', part: 'A', file: 'A14-time-series-1.html', title: '时间序列 I', topics: '平稳性、ACF / PACF、AR / MA / ARIMA、单位根检验' },
    { id: 'A15', part: 'A', file: 'A15-time-series-2.html', title: '时间序列 II', topics: 'ARCH / GARCH、协整、VAR' },
    { id: 'A16', part: 'A', file: 'A16-multivariate.html', title: '多元统计', topics: '多元正态、马氏距离、PCA、因子模型、Copula' },
    { id: 'B01', part: 'B', file: 'B01-learning-framework.html', title: '学习框架', topics: '监督 / 无监督、损失函数、ERM、偏差-方差分解' },
    { id: 'B02', part: 'B', file: 'B02-model-evaluation.html', title: '模型评估', topics: '交叉验证、混淆矩阵、ROC / AUC、PR、校准、回归指标' },
    { id: 'B03', part: 'B', file: 'B03-regularization.html', title: '正则化线性模型', topics: 'Ridge、Lasso、ElasticNet' },
    { id: 'B04', part: 'B', file: 'B04-classification.html', title: '分类基础', topics: '逻辑回归、KNN、朴素贝叶斯、LDA / QDA' },
    { id: 'B05', part: 'B', file: 'B05-svm-kernels.html', title: '支持向量机与核方法', topics: '最大间隔、软间隔、对偶、核技巧' },
    { id: 'B06', part: 'B', file: 'B06-decision-trees.html', title: '决策树', topics: '信息增益、基尼系数、剪枝' },
    { id: 'B07', part: 'B', file: 'B07-ensembles.html', title: '集成学习', topics: 'Bagging、随机森林、AdaBoost、梯度提升、XGBoost / LightGBM' },
    { id: 'B08', part: 'B', file: 'B08-clustering.html', title: '聚类', topics: 'k-means、GMM 与 EM、层次聚类、DBSCAN' },
    { id: 'B09', part: 'B', file: 'B09-dimensionality-reduction.html', title: '降维', topics: 'PCA、核 PCA、t-SNE、UMAP 及其误导' },
    { id: 'B10', part: 'B', file: 'B10-gaussian-processes.html', title: '高斯过程与贝叶斯优化', topics: 'GP 回归、核函数、采集函数' },
    { id: 'B11', part: 'B', file: 'B11-optimization.html', title: '优化方法', topics: 'GD、SGD、动量、RMSProp、Adam、学习率调度' },
    { id: 'B12', part: 'B', file: 'B12-neural-networks.html', title: '神经网络基础', topics: '感知机、MLP、激活、反向传播、初始化、BatchNorm、Dropout' },
    { id: 'B13', part: 'B', file: 'B13-cnn.html', title: '卷积神经网络', topics: '卷积、池化、感受野、经典架构' },
    { id: 'B14', part: 'B', file: 'B14-sequence-models.html', title: '序列模型', topics: 'RNN、LSTM、GRU、梯度消失' },
    { id: 'B15', part: 'B', file: 'B15-transformer.html', title: 'Transformer', topics: '注意力、多头、位置编码、LLM 基础' },
    { id: 'B16', part: 'B', file: 'B16-generative-models.html', title: '生成模型', topics: 'VAE、GAN、扩散模型' },
    { id: 'B17', part: 'B', file: 'B17-interpretability.html', title: '可解释性', topics: '特征重要性、PDP / ICE、SHAP、LIME' },
    { id: 'B18', part: 'B', file: 'B18-finance-ml.html', title: '金融中的机器学习', topics: '时序交叉验证、数据泄漏、非平稳性、回测过拟合' },
    { id: 'C01', part: 'C', file: 'C01-causal-inference-1.html', title: '因果推断 I', topics: '潜在结果、随机化、混杂、因果图（DAG）、后门准则、碰撞偏倚' },
    { id: 'C02', part: 'C', file: 'C02-causal-inference-2.html', title: '因果推断 II', topics: '倾向得分、IPW 与双稳健、双重差分、工具变量、断点回归、合成控制' },
    { id: 'C03', part: 'C', file: 'C03-experiment-design.html', title: '实验设计与 A/B 测试', topics: '功效与样本量、CUPED、聚类随机化、偷看问题、序贯检验' },
    { id: 'C04', part: 'C', file: 'C04-state-space-kalman.html', title: '状态空间模型与卡尔曼滤波', topics: '局部水平模型、卡尔曼滤波、平滑、参数估计、动态 β' },
    { id: 'C05', part: 'C', file: 'C05-hmm-regimes.html', title: '隐马尔可夫模型与体制切换', topics: '前向–后向、Viterbi、Baum–Welch、Hamilton 体制切换' },
    { id: 'C06', part: 'C', file: 'C06-extreme-value.html', title: '极值理论与尾部风险', topics: 'GEV、GPD 与超阈值、Hill 估计、VaR / ES 与回测' },
    { id: 'C07', part: 'C', file: 'C07-conformal-prediction.html', title: '共形预测', topics: '交换性、分裂共形、CQR、预测集、自适应共形' },
    { id: 'C08', part: 'C', file: 'C08-survival-analysis.html', title: '生存分析', topics: '删失、风险函数、Kaplan–Meier、对数秩检验、Cox 模型' },
    { id: 'C09', part: 'C', file: 'C09-missing-data.html', title: '缺失数据', topics: 'MCAR / MAR / MNAR、多重插补与 Rubin 规则、EM' },
    { id: 'C10', part: 'C', file: 'C10-nonparametric.html', title: '非参数统计', topics: 'KS 检验、秩检验、核密度估计、局部回归' },
    { id: 'C11', part: 'C', file: 'C11-bandits.html', title: '多臂老虎机', topics: 'ε-greedy、UCB、Thompson 采样、遗憾、LinUCB' },
    { id: 'C12', part: 'C', file: 'C12-reinforcement-learning.html', title: '强化学习', topics: 'MDP、贝尔曼方程、TD、Q-learning、策略梯度、PPO' },
    { id: 'C13', part: 'C', file: 'C13-llm-training-1.html', title: '大语言模型训练 I', topics: 'BPE 分词、困惑度、预训练与缩放、SFT、LoRA' },
    { id: 'C14', part: 'C', file: 'C14-llm-training-2.html', title: '大语言模型训练 II', topics: '奖励模型、RLHF、DPO、LLM 评估' },
    { id: 'C15', part: 'C', file: 'C15-representation-retrieval.html', title: '表示学习与检索', topics: '对比学习、InfoNCE、embedding、向量检索、RAG' },
    { id: 'C16', part: 'C', file: 'C16-graph-neural-networks.html', title: '图神经网络', topics: '消息传递、GCN、GraphSAGE / GAT、过平滑' },
    { id: 'D01', part: 'D', file: 'D01-blockchain-probability.html', title: '区块链协议中的概率', topics: '哈希与生日界、出块的泊松过程、难度调整、双花攻击概率、确认数' },
    { id: 'D02', part: 'D', file: 'D02-crypto-trading-math.html', title: '加密交易机制的数学', topics: '收益与复利、APR / APY、基差、永续资金费率、强平价格、AMM、无常损失' },
    { id: 'D03', part: 'D', file: 'D03-stochastic-calculus.html', title: '随机过程与随机微积分', topics: '布朗运动、二次变差、Itô 引理、GBM、OU 过程、跳扩散' },
    { id: 'D04', part: 'D', file: 'D04-options-volatility.html', title: '期权定价与波动率', topics: '二叉树、风险中性、Black–Scholes、希腊字母、delta 对冲、隐含波动率' },
    { id: 'D05', part: 'D', file: 'D05-portfolio-covariance.html', title: '投资组合与协方差估计', topics: '均值–方差、估计误差、Ledoit–Wolf、随机矩阵、风险平价、Black–Litterman' },
    { id: 'D06', part: 'D', file: 'D06-microstructure.html', title: '市场微观结构与高频数据', topics: '订单簿、Roll 价差、已实现波动率与噪声、Epps 效应、Hawkes、最优执行' },
    { id: 'D07', part: 'D', file: 'D07-asset-pricing.html', title: '资产定价实证与因子模型', topics: 'CAPM、多因子、Fama–MacBeth、Newey–West、GRS、因子动物园' },
    { id: 'D08', part: 'D', file: 'D08-statistical-arbitrage.html', title: '统计套利与配对交易', topics: '协整、OU 半衰期、交易阈值、交易成本、动态对冲比率' },
    { id: 'D09', part: 'D', file: 'D09-robust-quantile.html', title: '稳健统计与分位数回归', topics: '影响函数、崩溃点、M 估计、MAD、MCD、分位数回归' },
    { id: 'D10', part: 'D', file: 'D10-changepoint-smc.html', title: '变点检测与序贯蒙特卡洛', topics: 'CUSUM、平均运行长度、BOCPD、粒子滤波、随机波动率' },
    { id: 'D11', part: 'D', file: 'D11-volatility-surface.html', title: '波动率曲面与波动率交易', topics: '曲面坐标、无套利条件、SVI、局部波动率、Heston、SABR、delta 对冲损益、方差互换' },
    { id: 'D12', part: 'D', file: 'D12-volatility-forecasting.html', title: '波动率预测', topics: '已实现方差、跳跃、EWMA 与 GARCH 的多期预测、HAR、日内季节性、QLIKE、隐含波动率作预测' },
    { id: 'E01', part: 'E', file: 'E01-game-theory-1.html', title: '博弈论 I：均衡与零和博弈', topics: '纳什均衡、混合策略、不动点、零和与线性规划对偶、相关均衡、重复博弈' },
    { id: 'E02', part: 'E', file: 'E02-game-theory-2.html', title: '博弈论 II：信息、挤兑与学习', topics: '贝叶斯博弈、信号、全局博弈与挤兑、虚拟对弈、后悔匹配、乘性权重' },
    { id: 'E03', part: 'E', file: 'E03-auctions-mechanism.html', title: '拍卖与机制设计', topics: '显示原理、VCG、收益等价、Myerson 最优拍卖、赢家诅咒、从出价估计估值' },
    { id: 'E04', part: 'E', file: 'E04-blockchain-internals.html', title: '区块链是怎么运作的', topics: '哈希、Merkle 树、数字签名、UTXO 与账户、PoW / PoS / BFT、法定人数、最终性' },
    { id: 'E05', part: 'E', file: 'E05-crypto-mechanisms.html', title: '区块链的博弈与机制', topics: 'EIP-1559、gas 拍卖与 MEV、PBS、质押激励、AMM 的 LP 博弈与 LVR' },
    { id: 'E06', part: 'E', file: 'E06-defi-lending.html', title: 'DeFi 借贷、清算与稳定币', topics: '健康因子、利率曲线、清算级联、预言机风险、稳定币脱锚、Merton 违约模型' },
    { id: 'E07', part: 'E', file: 'E07-optimal-control.html', title: '动态规划、最优停止与随机控制', topics: '贝尔曼方程、最优停止、秘书问题、美式期权、HJB、Merton 组合问题' },
    { id: 'E08', part: 'E', file: 'E08-market-making.html', title: '做市与信息博弈', topics: 'Glosten–Milgrom、Kyle 模型、Avellaneda–Stoikov、库存风险、逆向选择、拥挤交易' },
    { id: 'E09', part: 'E', file: 'E09-market-data-quality.html', title: '市场数据质量与参考价格', topics: '刷量检测、Benford、跨交易所一致性、加权中位数、VWAP、坏报价与陈旧价格' },
    { id: 'E10', part: 'E', file: 'E10-forecast-evaluation.html', title: '预测评估与预测组合', topics: '打分规则、CRPS、pinball 损失、PIT 校准、Diebold–Mariano、MCS、预测组合' },
    { id: 'E11', part: 'E', file: 'E11-position-sizing.html', title: '仓位管理：Kelly、回撤与风险预算', topics: 'Kelly 与分数 Kelly、参数不确定性、回撤分布、波动率目标、风险预算' },
    { id: 'E12', part: 'E', file: 'E12-deep-time-series.html', title: '时间序列深度学习与预测基础模型', topics: 'N-BEATS、时序 Transformer、Patch、全局模型、基础模型、金融上的局限' },
    { id: 'E13', part: 'E', file: 'E13-forecasting-practice.html', title: '预测实务：从单条序列到成批预测', topics: '基线、季节分解与 STL、指数平滑与 ETS、日历效应、间歇需求、层级预测与 MinT、MASE' },
    { id: 'F01', part: 'F', file: 'F01-information-theory-1.html', title: '信息论 I：熵、KL 与互信息', topics: '熵、交叉熵与对数损失、KL、互信息、数据处理不等式、编码与压缩、最大熵、熵与互信息的估计' },
    { id: 'F02', part: 'F', file: 'F02-information-theory-2.html', title: '信息论 II：Fisher 信息、下界与模型选择', topics: 'Fisher 信息与 KL 的局部展开、Cramér–Rao、Le Cam 两点法与 Fano 极小极大下界、AIC 推导、BIC 与 MDL' },
    { id: 'F03', part: 'F', file: 'F03-high-dim-inference-1.html', title: '高维推断 I：选择后推断与去偏 Lasso', topics: '选择性推断的问题、样本分割、多面体引理与截断正态、去偏 Lasso、后双重选择' },
    { id: 'F04', part: 'F', file: 'F04-high-dim-inference-2.html', title: '高维推断 II：Knockoffs、e 值与随时有效推断', topics: 'FDR 回顾、model-X knockoffs、e 值与 e-BH、检验鞅与 Ville 不等式、置信序列、连续监控' },
    { id: 'F05', part: 'F', file: 'F05-causal-discovery-1.html', title: '因果发现 I：图模型与约束型算法', topics: '马尔可夫条件与忠实性、d 分离、马尔可夫等价与 CPDAG、PC 算法、条件独立检验、潜在混杂与 FCI' },
    { id: 'F06', part: 'F', file: 'F06-causal-discovery-2.html', title: '因果发现 II：函数因果模型、得分搜索与时序因果', topics: 'LiNGAM、加性噪声模型、GES 与 BIC 得分、NOTEARS、可变排序陷阱、Granger 到 PCMCI、传递熵' },
    { id: 'F07', part: 'F', file: 'F07-heterogeneous-effects.html', title: '异质处理效应与策略学习', topics: 'CATE、S/T/X/R/DR 元学习器、因果森林、异质性的检验与校准、uplift 评估、双稳健策略学习' },
    { id: 'F08', part: 'F', file: 'F08-bayesian-computation.html', title: '贝叶斯计算进阶：HMC、诊断与变分推断', topics: '哈密顿蒙特卡洛与蛙跳、NUTS 思想、漏斗与非中心化、R̂ 与 ESS、变分推断、PSIS 与 LOO、SBC' },
    { id: 'F09', part: 'F', file: 'F09-optimal-transport.html', title: '分布距离、最优传输与双样本检验', topics: 'f 散度与积分概率度量、Wasserstein 与一维分位数公式、Sinkhorn、MMD、能量距离、漂移检测' },
    { id: 'F10', part: 'F', file: 'F10-influence-functions.html', title: '影响函数与半参数效率', topics: '影响函数与 von Mises 展开、广义 delta 方法、有效影响函数与效率界、单步估计、TMLE、Neyman 正交与交叉拟合' },
    { id: 'G01', part: 'G', file: 'G01-mixed-models.html', title: '混合效应与分层模型', topics: '随机效应与部分池化、REML、GLMM、面板数据的固定效应 vs 随机效应与 Hausman 检验、跨币种 / 跨交易所的收缩' },
    { id: 'G02', part: 'G', file: 'G02-quasi-experiments.html', title: '准实验方法进阶：双重差分、合成控制与断点回归', topics: '平行趋势与事件研究、交错处理下 TWFE 的偏差与新估计量、合成控制与安慰剂推断、断点回归的带宽与操纵检验、弱工具变量' },
    { id: 'G03', part: 'G', file: 'G03-copulas.html', title: 'Copula 与尾部相依', topics: 'Sklar 定理、高斯 / t / 阿基米德 copula、尾部相依系数、伪观测与估计、vine copula、组合尾部风险' },
    { id: 'G04', part: 'G', file: 'G04-point-processes.html', title: '点过程与 Hawkes 过程', topics: '泊松与非齐次泊松、条件强度、Hawkes 自激与分支比、极大似然与 EM、时间重标定检验、订单流与清算级联' },
    { id: 'G05', part: 'G', file: 'G05-monte-carlo.html', title: '蒙特卡洛方法：方差缩减与稀有事件', topics: '蒙特卡洛误差、对偶变量与控制变量、分层抽样、重要性抽样与指数倾斜、拟蒙特卡洛、稀有事件与尾部概率' },
    { id: 'G06', part: 'G', file: 'G06-anomaly-detection.html', title: '异常检测与市场操纵识别', topics: '异常的类型、稳健距离与密度方法、Isolation Forest、自编码器重构误差、无标签评估、洗售交易与拉盘砸盘的识别' },
    { id: 'G07', part: 'G', file: 'G07-low-rank.html', title: '低秩方法：矩阵补全、推荐与压缩感知', topics: 'SVD 与 Eckart–Young、核范数与矩阵补全、协同过滤与隐因子、鲁棒 PCA、压缩感知与 RIP' },
    { id: 'G08', part: 'G', file: 'G08-convex-robust-optimization.html', title: '凸优化、对偶与鲁棒组合', topics: '凸集与凸函数、拉格朗日对偶与 KKT、近端方法与 ADMM、鲁棒优化与不确定集、分布鲁棒优化、估计误差下的组合' },
    { id: 'G09', part: 'G', file: 'G09-term-structure.html', title: '利率与期限结构', topics: '零息曲线与远期、Nelson–Siegel、短利率模型（Vasicek、CIR）、久期与凸性、资金费率与 DeFi 借贷利率的期限结构' },
    { id: 'G10', part: 'G', file: 'G10-credit-risk.html', title: '信用与违约风险', topics: 'Merton 结构模型、违约强度与生存函数、违约相关与单因子模型、信用利差分解、交易对手与平台风险' },
    { id: 'G11', part: 'G', file: 'G11-network-risk.html', title: '网络分析与系统性风险', topics: '图的统计量与中心性、社区发现、传染与级联模型、系统性风险度量（CoVaR、MES）、链上交易网络与地址聚类' },
    { id: 'G12', part: 'G', file: 'G12-llm-evaluation.html', title: '大模型与智能体的统计评测', topics: '基准测试的抽样误差与配对比较、数据污染、Bradley–Terry 与 Elo、大模型评审的偏差、智能体多步任务的成功率与方差' },
    { id: 'G13', part: 'G', file: 'G13-simulation-meta-analysis.html', title: '模拟研究设计、元分析与可重复研究', topics: '模拟研究的 ADEMP 框架与蒙特卡洛标准误、固定 / 随机效应元分析、异质性 I²、发表偏倚与漏斗图、可重复性与预注册' },
    { id: 'G14', part: 'G', file: 'G14-capstone.html', title: '综合案例：一个加密策略从数据到上线', topics: '数据清洗与参考价格、特征与因子筛选、模型与时序验证、预测评估、仓位与风险预算、上线后的漂移与持续监控' },
    { id: 'Z1', part: 'Z', file: 'Z1-model-selection.html', title: '模型选择总览', topics: '交互式决策树：数据类型 → 样本量 → 可解释性 → 推荐模型' },
    { id: 'Z2', part: 'Z', file: 'Z2-formula-sheet.html', title: '公式速查表', topics: '按章节分组、可搜索' },
    { id: 'Z3', part: 'Z', file: 'Z3-glossary.html', title: '术语表与索引', topics: '各章术语汇总：中 / 英 / 一句话 / 首次出现章节，可搜索' },
  ];
  SC.DONE = ['P1', 'A00', 'A01', 'A02', 'A03', 'A04', 'A05', 'A06', 'A07', 'A08', 'A09', 'A10', 'A11', 'A12', 'A13', 'A14', 'A15', 'A16', 'B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B09', 'B10', 'B11', 'B12', 'B13', 'B14', 'B15', 'B16', 'B17', 'B18', 'Z1', 'Z2', 'C01', 'C02', 'C03', 'C04', 'C05', 'C06', 'C07', 'C08', 'C09', 'C10', 'C11', 'C13', 'C12', 'C16', 'C14', 'C15', 'D06', 'D04', 'D03', 'D02', 'D10', 'D01', 'D07', 'D08', 'D09', 'D05', 'E03', 'E05', 'E01', 'E04', 'E02', 'E08', 'E12', 'E09', 'E11', 'E10', 'E07', 'E06', 'F01', 'F02', 'F07', 'F05', 'F08', 'F10', 'F09', 'F03', 'F04', 'F06', 'G03', 'G07', 'G06', 'G04', 'G02', 'G01', 'G10', 'G09', 'G05', 'G12', 'G11', 'G13', 'G08', 'G14', 'Z3', 'D11', 'D12', 'E13'];
  SC.PARTS = { P: '准备', A: 'Part A · 统计学', B: 'Part B · 机器学习', C: 'Part C · 进阶专题', D: 'Part D · 量化金融', E: 'Part E · 博弈、机制与交易实务', F: 'Part F · 统计方法进阶', G: 'Part G · 综合与拔高', Z: '收尾' };

  SC.isDone = (id) => SC.DONE.includes(id);
  SC.chapter = (id) => SC.CHAPTERS.find((c) => c.id === id);

  /* ---------------------------------------------------------------------
   * 2. 主题（亮 / 暗）
   * ------------------------------------------------------------------- */
  const THEME_KEY = 'sc-theme';
  const PALETTE = {
    light: {
      mode: 'light', plane: '#f9f9f9', surface: '#ffffff', surface2: '#f3f4f6',
      ink: '#191919', ink2: '#666666', grid: '#e7e7e7', axis: '#c2c2c2',
      c: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'],
      seq: ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'],
      divNeg: '#257de0', divMid: '#efefef', divPos: '#ec4647',
      good: '#0aac23', warning: '#fbb315', serious: '#f18a59', critical: '#dc3c3d',
    },
    dark: {
      mode: 'dark', plane: '#0b0b0b', surface: '#191919', surface2: '#222222',
      ink: '#efefef', ink2: '#9c9c9c', grid: '#303030', axis: '#474747',
      c: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'],
      seq: ['#0e3d7e', '#1757ac', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7', '#cce3fd'],
      divNeg: '#338ced', divMid: '#383838', divPos: '#eb6263',
      good: '#0aac23', warning: '#fbb315', serious: '#f18a59', critical: '#dc3c3d',
    },
  };
  SC.themeMode = function () {
    const forced = document.documentElement.getAttribute('data-theme');
    if (forced === 'light' || forced === 'dark') return forced;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  };
  /** 当前主题调色板（图表绘制函数的参数 P） */
  SC.theme = () => PALETTE[SC.themeMode()];
  /** 带透明度的颜色 */
  SC.alpha = function (hex, a) {
    const h = hex.replace('#', '');
    const n = parseInt(h.length === 3 ? h.split('').map((x) => x + x).join('') : h, 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  };
  /** 发散色阶（Plotly colorscale） */
  SC.divergingScale = (P) => [[0, P.divNeg], [0.5, P.divMid], [1, P.divPos]];
  SC.sequentialScale = (P) => P.seq.map((c, i) => [i / (P.seq.length - 1), c]);

  (function applyStoredTheme() {
    try {
      const t = localStorage.getItem(THEME_KEY);
      if (t === 'light' || t === 'dark') document.documentElement.setAttribute('data-theme', t);
    } catch (e) { /* file:// 下某些浏览器禁用 localStorage，忽略 */ }
  })();

  const themeListeners = [];
  SC.onTheme = (fn) => themeListeners.push(fn);
  function fireTheme() { themeListeners.forEach((fn) => { try { fn(SC.theme()); } catch (e) { console.error(e); } }); }
  SC.setTheme = function (mode) {
    document.documentElement.setAttribute('data-theme', mode);
    try { localStorage.setItem(THEME_KEY, mode); } catch (e) { /* ignore */ }
    fireTheme();
  };
  SC.toggleTheme = () => SC.setTheme(SC.themeMode() === 'dark' ? 'light' : 'dark');
  if (window.matchMedia) {
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
      if (!document.documentElement.hasAttribute('data-theme')) fireTheme();
    });
  }

  /* ---------------------------------------------------------------------
   * 3. 可复现随机数（mulberry32）+ 常用分布采样
   * ------------------------------------------------------------------- */
  SC.rng = function (seed) {
    let a = (seed >>> 0) || 1;
    const R = {};
    R.seed = seed;
    R.random = function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    R.uniform = (lo = 0, hi = 1) => lo + (hi - lo) * R.random();
    let spare = null;
    R.normal = function (mu = 0, sd = 1) {
      if (spare !== null) { const z = spare; spare = null; return mu + sd * z; }
      let u, v, s;
      do { u = 2 * R.random() - 1; v = 2 * R.random() - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
      const m = Math.sqrt((-2 * Math.log(s)) / s);
      spare = v * m;
      return mu + sd * u * m;
    };
    R.exponential = (lambda = 1) => -Math.log(1 - R.random()) / lambda;
    R.int = (n) => Math.floor(R.random() * n);              // {0,…,n-1}
    R.bernoulli = (p) => (R.random() < p ? 1 : 0);
    R.binomial = function (n, p) { let k = 0; for (let i = 0; i < n; i++) k += R.random() < p ? 1 : 0; return k; };
    R.poisson = function (lambda) {                            // λ<10：Knuth 乘积法；λ≥10：PTRS（Hörmann 1993，与 numpy 相同），均为精确采样
      if (lambda <= 0) return 0;
      if (lambda >= 10) {
        const slam = Math.sqrt(lambda), loglam = Math.log(lambda), b = 0.931 + 2.53 * slam, a = -0.059 + 0.02483 * b;
        const invalpha = 1.1239 + 1.1328 / (b - 3.4), vr = 0.9277 - 3.6224 / (b - 2);
        for (;;) {
          const U = R.random() - 0.5, V = R.random(), us = 0.5 - Math.abs(U);
          const k = Math.floor((2 * a / us + b) * U + lambda + 0.43);
          if (us >= 0.07 && V <= vr) return k;
          if (k < 0 || (us < 0.013 && V > us)) continue;
          if (Math.log(V) + Math.log(invalpha) - Math.log(a / (us * us) + b) <= -lambda + k * loglam - M.lgamma(k + 1)) return k;
        }
      }
      const L = Math.exp(-lambda); let k = 0, p = 1;
      do { k++; p *= R.random(); } while (p > L);
      return k - 1;
    };
    R.gamma = function (shape, scale = 1) {                    // Marsaglia–Tsang
      if (shape < 1) return R.gamma(shape + 1, scale) * Math.pow(R.random(), 1 / shape);
      const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
      for (;;) {
        let x, v;
        do { x = R.normal(); v = 1 + c * x; } while (v <= 0);
        v = v * v * v; const u = R.random();
        if (u < 1 - 0.0331 * x * x * x * x) return d * v * scale;
        if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v * scale;
      }
    };
    R.geometric = (p) => Math.max(1, Math.ceil(Math.log(1 - R.random()) / Math.log1p(-p)));   // 试验次数 ≥ 1
    R.negbinom = (r, p) => R.poisson(R.gamma(r, (1 - p) / p));                                  // Gamma–Poisson 混合
    R.hypergeom = function (N, K, n) { let good = K, total = N, k = 0; for (let i = 0; i < n; i++) { if (R.random() < good / total) { k++; good--; } total--; } return k; };
    R.beta = function (a, b) { const x = R.gamma(a), y = R.gamma(b); return x / (x + y); };
    R.studentT = function (nu) { return R.normal() / Math.sqrt(R.gamma(nu / 2, 2) / nu); };
    R.cauchy = () => Math.tan(Math.PI * (R.random() - 0.5));
    R.shuffle = function (arr) { const a2 = arr.slice(); for (let i = a2.length - 1; i > 0; i--) { const j = R.int(i + 1); [a2[i], a2[j]] = [a2[j], a2[i]]; } return a2; };
    R.choice = (arr) => arr[R.int(arr.length)];
    R.sample = (n, f) => Array.from({ length: n }, () => f(R));
    return R;
  };
  SC.randomSeed = () => Math.floor(Math.random() * 1e6);

  /* ---------------------------------------------------------------------
   * 4. 数值 / 统计小工具
   * ------------------------------------------------------------------- */
  const M = (SC.math = {});
  M.linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
  M.range = (a, b, step = 1) => { const r = []; for (let x = a; step > 0 ? x < b : x > b; x += step) r.push(x); return r; };
  M.sum = (xs) => xs.reduce((s, x) => s + x, 0);
  M.mean = (xs) => M.sum(xs) / xs.length;
  M.variance = (xs, ddof = 1) => { const m = M.mean(xs); return xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - ddof); };
  M.sd = (xs, ddof = 1) => Math.sqrt(M.variance(xs, ddof));
  M.cov = (xs, ys, ddof = 1) => { const mx = M.mean(xs), my = M.mean(ys); let s = 0; for (let i = 0; i < xs.length; i++) s += (xs[i] - mx) * (ys[i] - my); return s / (xs.length - ddof); };
  M.corr = (xs, ys) => M.cov(xs, ys) / (M.sd(xs) * M.sd(ys));
  M.quantile = (xs, q) => { const s = xs.slice().sort((a, b) => a - b); const pos = (s.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos); return s[lo] + (s[hi] - s[lo]) * (pos - lo); };
  M.clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  M.cumsum = (xs) => { let s = 0; return xs.map((x) => (s += x)); };
  M.erf = function (x) { // Abramowitz–Stegun 7.1.26 的高精度替代：用 erfc 连分式/级数（误差 < 1e-12）
    const sign = x < 0 ? -1 : 1; x = Math.abs(x);
    if (x < 2.5) { // Taylor 级数
      let sum = x, term = x, n = 0;
      while (Math.abs(term) > 1e-16 * Math.abs(sum)) { n++; term *= (-x * x) / n; sum += term / (2 * n + 1); if (n > 200) break; }
      return sign * (2 / Math.sqrt(Math.PI)) * sum;
    }
    // 连分式（Lentz）求 erfc
    let f, C, D, delta, b = x * x + 0.5; const tiny = 1e-300;
    f = b; C = b; D = 0;
    for (let i = 1; i < 300; i++) {
      const an = -i * (i - 0.5); b += 2;
      D = b + an * D; if (Math.abs(D) < tiny) D = tiny; D = 1 / D;
      C = b + an / C; if (Math.abs(C) < tiny) C = tiny;
      delta = C * D; f *= delta; if (Math.abs(delta - 1) < 1e-15) break;
    }
    const erfc = (x * Math.exp(-x * x)) / (Math.sqrt(Math.PI) * f);
    return sign * (1 - erfc);
  };
  M.normPdf = (x, mu = 0, sd = 1) => Math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI));
  M.normCdf = (x, mu = 0, sd = 1) => 0.5 * (1 + M.erf((x - mu) / (sd * Math.SQRT2)));
  M.normInv = function (p) { // Acklam 有理逼近 + 一步牛顿修正
    if (p <= 0) return -Infinity; if (p >= 1) return Infinity;
    const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
    const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    const pl = 0.02425; let q, r, x;
    if (p < pl) { q = Math.sqrt(-2 * Math.log(p)); x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else if (p <= 1 - pl) { q = p - 0.5; r = q * q; x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
    else { q = Math.sqrt(-2 * Math.log(1 - p)); x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    const e = M.normCdf(x) - p; const u = e * Math.sqrt(2 * Math.PI) * Math.exp((x * x) / 2);
    return x - u / (1 + (x * u) / 2);
  };
  M.lgamma = function (x) { // Lanczos (g=7, n=9)
    const g = 7, cf = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - M.lgamma(1 - x);
    x -= 1; let a = cf[0]; const t = x + g + 0.5;
    for (let i = 1; i < g + 2; i++) a += cf[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  };
  M.gamma = (x) => (x > 0 ? Math.exp(M.lgamma(x)) : Math.PI / (Math.sin(Math.PI * x) * Math.exp(M.lgamma(1 - x))));
  M.lchoose = (n, k) => M.lgamma(n + 1) - M.lgamma(k + 1) - M.lgamma(n - k + 1);
  M.digamma = function (x) { // 递推到 x≥10 后用渐近展开
    let r = 0;
    while (x < 10) { r -= 1 / x; x += 1; }
    const f = 1 / (x * x);
    return r + Math.log(x) - 0.5 / x - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))));
  };
  M.trigamma = function (x) {
    let r = 0;
    while (x < 10) { r += 1 / (x * x); x += 1; }
    const f = 1 / (x * x);
    return r + 1 / x + f / 2 + (1 / (6 * x * x * x)) * (1 - f * (1 / 5 - f * (1 / 7 - f * (1 / 5 - f * 5 / 11))));
  };
  M.choose = (n, k) => (k < 0 || k > n ? 0 : Math.round(Math.exp(M.lchoose(n, k))));
  M.binomPmf = (k, n, p) => (k < 0 || k > n ? 0 : Math.exp(M.lchoose(n, k) + k * Math.log(p) + (n - k) * Math.log1p(-p)));
  M.poisPmf = (k, lam) => (k < 0 ? 0 : Math.exp(k * Math.log(lam) - lam - M.lgamma(k + 1)));
  M.bernPmf = (k, p) => (k === 1 ? p : k === 0 ? 1 - p : 0);
  /** 几何分布：首次成功所需的试验次数 k ∈ {1,2,…} */
  M.geomPmf = (k, p) => (k < 1 ? 0 : Math.exp((k - 1) * Math.log1p(-p) + Math.log(p)));
  /** 负二项：第 r 次成功前的失败次数 k ∈ {0,1,…}（与 scipy.stats.nbinom 相同）；r 可为非整数 */
  M.nbinomPmf = (k, r, p) => (k < 0 ? 0 : Math.exp(M.lgamma(k + r) - M.lgamma(r) - M.lgamma(k + 1) + r * Math.log(p) + k * Math.log1p(-p)));
  /** 超几何：总体 N 中有 K 个「成功」，无放回抽 n 个，恰有 k 个成功 */
  M.hypergeomPmf = (k, N, K, n) => (k < Math.max(0, n - (N - K)) || k > Math.min(n, K) ? 0 : Math.exp(M.lchoose(K, k) + M.lchoose(N - K, n - k) - M.lchoose(N, n)));
  /** 离散分布的总变差距离 ½Σ|p−q| */
  M.tvDistance = (p, q) => 0.5 * p.reduce((s, v, i) => s + Math.abs(v - (q[i] || 0)), 0);
  M.betaPdf = (x, a, b) => (x <= 0 || x >= 1 ? 0 : Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log1p(-x) - (M.lgamma(a) + M.lgamma(b) - M.lgamma(a + b))));
  M.gammaPdf = (x, k, theta = 1) => (x <= 0 ? 0 : Math.exp((k - 1) * Math.log(x) - x / theta - M.lgamma(k) - k * Math.log(theta)));
  M.tPdf = (x, nu) => Math.exp(M.lgamma((nu + 1) / 2) - M.lgamma(nu / 2) - 0.5 * Math.log(nu * Math.PI) - ((nu + 1) / 2) * Math.log1p((x * x) / nu));
  M.cauchyPdf = (x, x0 = 0, g = 1) => 1 / (Math.PI * g * (1 + ((x - x0) / g) ** 2));

  /* ---- 特殊函数（Numerical Recipes 第 6 章的标准算法，相对精度约 1e-14） ---- */
  const FPMIN = 1e-300, EPS = 3e-16;
  /** 正则化下不完全 Gamma 函数 P(a, x) = γ(a,x)/Γ(a) */
  M.gammaP = function (a, x) {
    if (x <= 0) return 0;
    const lpre = -x + a * Math.log(x) - M.lgamma(a);
    if (x < a + 1) {                                   // 级数
      let ap = a, sum = 1 / a, del = sum;
      for (let n = 0; n < 1000; n++) { ap += 1; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * EPS) break; }
      return sum * Math.exp(lpre);
    }
    let b = x + 1 - a, c = 1 / FPMIN, d = 1 / b, h = d;   // 连分式（Lentz）求 Q
    for (let i = 1; i < 1000; i++) {
      const an = -i * (i - a); b += 2;
      d = an * d + b; if (Math.abs(d) < FPMIN) d = FPMIN;
      c = b + an / c; if (Math.abs(c) < FPMIN) c = FPMIN;
      d = 1 / d; const del = d * c; h *= del; if (Math.abs(del - 1) < EPS) break;
    }
    return 1 - Math.exp(lpre) * h;
  };
  function betacf(a, b, x) {
    const qab = a + b, qap = a + 1, qam = a - 1;
    let c = 1, d = 1 - (qab * x) / qap; if (Math.abs(d) < FPMIN) d = FPMIN; d = 1 / d; let h = d;
    for (let m = 1; m < 1000; m++) {
      const m2 = 2 * m;
      let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN; c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN; d = 1 / d; h *= d * c;
      aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
      d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN; c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN; d = 1 / d;
      const del = d * c; h *= del; if (Math.abs(del - 1) < EPS) break;
    }
    return h;
  }
  /** 正则化不完全 Beta 函数 I_x(a, b) */
  M.betaI = function (a, b, x) {
    if (x <= 0) return 0; if (x >= 1) return 1;
    const lbt = M.lgamma(a + b) - M.lgamma(a) - M.lgamma(b) + a * Math.log(x) + b * Math.log1p(-x);
    if (x < (a + 1) / (a + b + 2)) return (Math.exp(lbt) * betacf(a, b, x)) / a;
    return 1 - (Math.exp(lbt) * betacf(b, a, 1 - x)) / b;
  };
  M.gammaCdf = (x, k, theta = 1) => (x <= 0 ? 0 : M.gammaP(k, x / theta));
  M.betaCdf = (x, a, b) => M.betaI(a, b, x);
  M.chi2Pdf = (x, k) => M.gammaPdf(x, k / 2, 2);
  M.chi2Cdf = (x, k) => M.gammaCdf(x, k / 2, 2);
  M.tCdf = function (x, nu) { const ib = M.betaI(nu / 2, 0.5, nu / (nu + x * x)); return x >= 0 ? 1 - 0.5 * ib : 0.5 * ib; };
  M.fPdf = (x, d1, d2) => (x <= 0 ? 0 : Math.exp(0.5 * (d1 * Math.log(d1 * x) + d2 * Math.log(d2) - (d1 + d2) * Math.log(d1 * x + d2)) - Math.log(x) - (M.lgamma(d1 / 2) + M.lgamma(d2 / 2) - M.lgamma((d1 + d2) / 2))));
  M.fCdf = (x, d1, d2) => (x <= 0 ? 0 : M.betaI(d1 / 2, d2 / 2, (d1 * x) / (d1 * x + d2)));
  /** 通用分位数：对单调 CDF 二分（自动扩张区间） */
  M.quantile_ = function (cdf, p, lo = -1, hi = 1) {
    while (cdf(lo) > p) lo = lo < 0 ? lo * 2 : lo - 1;
    while (cdf(hi) < p) hi = hi > 0 ? hi * 2 : hi + 1;
    for (let i = 0; i < 200; i++) { const mid = (lo + hi) / 2; if (cdf(mid) < p) lo = mid; else hi = mid; if (hi - lo < 1e-13 * Math.max(1, Math.abs(mid))) break; }
    return (lo + hi) / 2;
  };
  M.tInv = (p, nu) => M.quantile_((x) => M.tCdf(x, nu), p);
  M.chi2Inv = (p, k) => M.quantile_((x) => M.chi2Cdf(x, k), p, 0, Math.max(1, k));
  M.fInv = (p, d1, d2) => M.quantile_((x) => M.fCdf(x, d1, d2), p, 0, 1);
  /** 直方图：返回 {centers, counts, density, width} */
  M.histogram = function (xs, lo, hi, nbins) {
    const w = (hi - lo) / nbins, counts = new Array(nbins).fill(0);
    for (const x of xs) { const i = Math.floor((x - lo) / w); if (i >= 0 && i < nbins) counts[i]++; else if (x === hi) counts[nbins - 1]++; }
    const centers = counts.map((_, i) => lo + (i + 0.5) * w);
    return { centers, counts, density: counts.map((c) => c / (xs.length * w)), width: w };
  };
  /** 数值积分（自适应 Simpson） */
  M.integrate = function (f, a, b, tol = 1e-9) {
    const simpson = (a, b, fa, fm, fb) => ((b - a) / 6) * (fa + 4 * fm + fb);
    // 停止条件：误差估计达到容差；或已到舍入误差水平（相对 1e-13，防止过小的绝对容差导致指数级递归）；或深度 / 求值次数上限
    let evals = 0;
    const rec = (a, b, fa, fm, fb, whole, tol, depth) => {
      const m = (a + b) / 2, lm = (a + m) / 2, rm = (m + b) / 2, flm = f(lm), frm = f(rm);
      evals += 2;
      const left = simpson(a, m, fa, flm, fm), right = simpson(m, b, fm, frm, fb), err = Math.abs(left + right - whole);
      if (depth > 40 || evals > 2e6 || err <= 15 * tol || err <= 1e-13 * Math.abs(left + right)) return left + right + (left + right - whole) / 15;
      return rec(a, m, fa, flm, fm, left, tol / 2, depth + 1) + rec(m, b, fm, frm, fb, right, tol / 2, depth + 1);
    };
    // 先均分成 32 段再各自自适应：避免被积函数集中在小区间时，初始三点全部落空而提前收敛
    const P = 32, h = (b - a) / P;
    let total = 0;
    for (let i = 0; i < P; i++) {
      const lo = a + i * h, hi = lo + h, fa = f(lo), fb = f(hi), fm = f((lo + hi) / 2);
      total += rec(lo, hi, fa, fm, fb, simpson(lo, hi, fa, fm, fb), tol / P, 0);
    }
    return total;
  };
  /** 格式化 */
  SC.fmt = function (x, d = 3) {
    if (x === null || x === undefined || Number.isNaN(x)) return '—';
    if (!Number.isFinite(x)) return x > 0 ? '∞' : '−∞';
    if (x !== 0 && (Math.abs(x) < 1e-3 || Math.abs(x) >= 1e6)) return x.toExponential(Math.max(1, d - 1));
    return (+x.toFixed(d)).toString();
  };

  /* ---------------------------------------------------------------------
   * 4b. 连续分布注册表（A03 起使用）
   *   每个分布：name、params（含滑块范围）、pdf、cdf、矩（不存在时为 NaN，发散为 Infinity）、
   *   sample(R, p)、plotRange(p)。矩的约定：exkurt 为超额峰度。
   * ------------------------------------------------------------------- */
  const NaNm = NaN, INF = Infinity;
  SC.DISTS = {
    uniform: { name: '均匀', tex: '\\operatorname{U}(a,b)',
      params: [{ key: 'a', label: '$a$', min: -5, max: 4, step: 0.1, value: 0 }, { key: 'b', label: '$b$', min: -4, max: 5, step: 0.1, value: 1 }],
      valid: (p) => p.b > p.a,
      pdf: (x, p) => (x >= p.a && x <= p.b ? 1 / (p.b - p.a) : 0), cdf: (x, p) => M.clamp((x - p.a) / (p.b - p.a), 0, 1),
      mean: (p) => (p.a + p.b) / 2, var: (p) => (p.b - p.a) ** 2 / 12, skew: () => 0, exkurt: () => -1.2,
      sample: (R, p) => R.uniform(p.a, p.b), plotRange: (p) => [p.a - 0.25 * (p.b - p.a), p.b + 0.25 * (p.b - p.a)] },
    normal: { name: '正态', tex: '\\N(\\mu,\\sigma^2)',
      params: [{ key: 'mu', label: '$\\mu$', min: -3, max: 3, step: 0.1, value: 0 }, { key: 'sigma', label: '$\\sigma$', min: 0.2, max: 3, step: 0.05, value: 1 }],
      pdf: (x, p) => M.normPdf(x, p.mu, p.sigma), cdf: (x, p) => M.normCdf(x, p.mu, p.sigma),
      mean: (p) => p.mu, var: (p) => p.sigma ** 2, skew: () => 0, exkurt: () => 0,
      sample: (R, p) => R.normal(p.mu, p.sigma), plotRange: (p) => [p.mu - 4.5 * p.sigma, p.mu + 4.5 * p.sigma] },
    exponential: { name: '指数', tex: '\\operatorname{Exp}(\\lambda)',
      params: [{ key: 'lambda', label: '$\\lambda$', min: 0.2, max: 5, step: 0.05, value: 1 }],
      pdf: (x, p) => (x < 0 ? 0 : p.lambda * Math.exp(-p.lambda * x)), cdf: (x, p) => (x < 0 ? 0 : -Math.expm1(-p.lambda * x)),
      mean: (p) => 1 / p.lambda, var: (p) => 1 / p.lambda ** 2, skew: () => 2, exkurt: () => 6,
      sample: (R, p) => R.exponential(p.lambda), plotRange: (p) => [-0.2 / p.lambda, 6 / p.lambda] },
    gamma: { name: 'Gamma', tex: '\\operatorname{Gamma}(k,\\theta)',
      params: [{ key: 'k', label: '形状 $k$', min: 0.3, max: 20, step: 0.1, value: 2 }, { key: 'theta', label: '尺度 $\\theta$', min: 0.2, max: 4, step: 0.05, value: 1 }],
      pdf: (x, p) => M.gammaPdf(x, p.k, p.theta), cdf: (x, p) => M.gammaCdf(x, p.k, p.theta),
      mean: (p) => p.k * p.theta, var: (p) => p.k * p.theta ** 2, skew: (p) => 2 / Math.sqrt(p.k), exkurt: (p) => 6 / p.k,
      sample: (R, p) => R.gamma(p.k, p.theta), plotRange: (p) => [0, Math.max(p.k * p.theta + 5 * Math.sqrt(p.k) * p.theta, 4 * p.theta)] },
    beta: { name: 'Beta', tex: '\\operatorname{Beta}(\\alpha,\\beta)',
      params: [{ key: 'a', label: '$\\alpha$', min: 0.2, max: 20, step: 0.1, value: 2 }, { key: 'b', label: '$\\beta$', min: 0.2, max: 20, step: 0.1, value: 5 }],
      pdf: (x, p) => M.betaPdf(x, p.a, p.b), cdf: (x, p) => M.betaCdf(x, p.a, p.b),
      mean: (p) => p.a / (p.a + p.b), var: (p) => (p.a * p.b) / ((p.a + p.b) ** 2 * (p.a + p.b + 1)),
      skew: (p) => (2 * (p.b - p.a) * Math.sqrt(p.a + p.b + 1)) / ((p.a + p.b + 2) * Math.sqrt(p.a * p.b)),
      exkurt: (p) => (6 * ((p.a - p.b) ** 2 * (p.a + p.b + 1) - p.a * p.b * (p.a + p.b + 2))) / (p.a * p.b * (p.a + p.b + 2) * (p.a + p.b + 3)),
      sample: (R, p) => R.beta(p.a, p.b), plotRange: () => [0, 1] },
    lognormal: { name: '对数正态', tex: '\\operatorname{LogN}(\\mu,\\sigma^2)',
      params: [{ key: 'mu', label: '$\\mu$', min: -1, max: 1, step: 0.05, value: 0 }, { key: 'sigma', label: '$\\sigma$', min: 0.1, max: 1.5, step: 0.05, value: 0.5 }],
      pdf: (x, p) => (x <= 0 ? 0 : M.normPdf(Math.log(x), p.mu, p.sigma) / x), cdf: (x, p) => (x <= 0 ? 0 : M.normCdf(Math.log(x), p.mu, p.sigma)),
      mean: (p) => Math.exp(p.mu + p.sigma ** 2 / 2), var: (p) => Math.expm1(p.sigma ** 2) * Math.exp(2 * p.mu + p.sigma ** 2),
      skew: (p) => (Math.exp(p.sigma ** 2) + 2) * Math.sqrt(Math.expm1(p.sigma ** 2)),
      exkurt: (p) => Math.exp(4 * p.sigma ** 2) + 2 * Math.exp(3 * p.sigma ** 2) + 3 * Math.exp(2 * p.sigma ** 2) - 6,
      sample: (R, p) => Math.exp(R.normal(p.mu, p.sigma)), plotRange: (p) => [0, Math.exp(p.mu + 3.2 * p.sigma)] },
    t: { name: '学生 t', tex: 't_\\nu',
      params: [{ key: 'nu', label: '自由度 $\\nu$', min: 0.5, max: 50, step: 0.5, value: 4 }],
      pdf: (x, p) => M.tPdf(x, p.nu), cdf: (x, p) => M.tCdf(x, p.nu),
      mean: (p) => (p.nu > 1 ? 0 : NaNm), var: (p) => (p.nu > 2 ? p.nu / (p.nu - 2) : p.nu > 1 ? INF : NaNm),
      skew: (p) => (p.nu > 3 ? 0 : NaNm), exkurt: (p) => (p.nu > 4 ? 6 / (p.nu - 4) : p.nu > 2 ? INF : NaNm),
      sample: (R, p) => R.studentT(p.nu), plotRange: () => [-6, 6] },
    chi2: { name: '卡方 χ²', tex: '\\chi^2_k',
      params: [{ key: 'k', label: '自由度 $k$', min: 1, max: 30, step: 1, value: 3 }],
      pdf: (x, p) => M.chi2Pdf(x, p.k), cdf: (x, p) => M.chi2Cdf(x, p.k),
      mean: (p) => p.k, var: (p) => 2 * p.k, skew: (p) => Math.sqrt(8 / p.k), exkurt: (p) => 12 / p.k,
      sample: (R, p) => R.gamma(p.k / 2, 2), plotRange: (p) => [0, p.k + 6 * Math.sqrt(2 * p.k) + 2] },
    f: { name: 'F', tex: 'F_{d_1,d_2}',
      params: [{ key: 'd1', label: '$d_1$', min: 1, max: 40, step: 1, value: 5 }, { key: 'd2', label: '$d_2$', min: 1, max: 60, step: 1, value: 20 }],
      pdf: (x, p) => M.fPdf(x, p.d1, p.d2), cdf: (x, p) => M.fCdf(x, p.d1, p.d2),
      mean: (p) => (p.d2 > 2 ? p.d2 / (p.d2 - 2) : NaNm),
      var: (p) => (p.d2 > 4 ? (2 * p.d2 ** 2 * (p.d1 + p.d2 - 2)) / (p.d1 * (p.d2 - 2) ** 2 * (p.d2 - 4)) : p.d2 > 2 ? INF : NaNm),
      skew: (p) => (p.d2 > 6 ? ((2 * p.d1 + p.d2 - 2) * Math.sqrt(8 * (p.d2 - 4))) / ((p.d2 - 6) * Math.sqrt(p.d1 * (p.d1 + p.d2 - 2))) : NaNm),
      exkurt: (p) => (p.d2 > 8 ? (12 * (p.d1 * (5 * p.d2 - 22) * (p.d1 + p.d2 - 2) + (p.d2 - 4) * (p.d2 - 2) ** 2)) / (p.d1 * (p.d2 - 6) * (p.d2 - 8) * (p.d1 + p.d2 - 2)) : NaNm),
      sample: (R, p) => (R.gamma(p.d1 / 2, 2) / p.d1) / (R.gamma(p.d2 / 2, 2) / p.d2), plotRange: () => [0, 5] },
    cauchy: { name: '柯西', tex: '\\operatorname{Cauchy}(x_0,\\gamma)',
      params: [{ key: 'x0', label: '$x_0$', min: -3, max: 3, step: 0.1, value: 0 }, { key: 'g', label: '$\\gamma$', min: 0.2, max: 3, step: 0.05, value: 1 }],
      pdf: (x, p) => M.cauchyPdf(x, p.x0, p.g), cdf: (x, p) => 0.5 + Math.atan((x - p.x0) / p.g) / Math.PI,
      mean: () => NaNm, var: () => NaNm, skew: () => NaNm, exkurt: () => NaNm,
      sample: (R, p) => p.x0 + p.g * R.cauchy(), plotRange: (p) => [p.x0 - 10 * p.g, p.x0 + 10 * p.g] },
    pareto: { name: '帕累托', tex: '\\operatorname{Pareto}(x_m,\\alpha)',
      params: [{ key: 'xm', label: '$x_m$', min: 0.5, max: 3, step: 0.1, value: 1 }, { key: 'alpha', label: '$\\alpha$', min: 0.5, max: 6, step: 0.1, value: 2.5 }],
      pdf: (x, p) => (x < p.xm ? 0 : (p.alpha * p.xm ** p.alpha) / x ** (p.alpha + 1)), cdf: (x, p) => (x < p.xm ? 0 : 1 - (p.xm / x) ** p.alpha),
      mean: (p) => (p.alpha > 1 ? (p.alpha * p.xm) / (p.alpha - 1) : INF),
      var: (p) => (p.alpha > 2 ? (p.xm ** 2 * p.alpha) / ((p.alpha - 1) ** 2 * (p.alpha - 2)) : INF),
      skew: (p) => (p.alpha > 3 ? ((2 * (1 + p.alpha)) / (p.alpha - 3)) * Math.sqrt((p.alpha - 2) / p.alpha) : INF),
      exkurt: (p) => (p.alpha > 4 ? (6 * (p.alpha ** 3 + p.alpha ** 2 - 6 * p.alpha - 2)) / (p.alpha * (p.alpha - 3) * (p.alpha - 4)) : INF),
      sample: (R, p) => p.xm * Math.pow(1 - R.random(), -1 / p.alpha), plotRange: (p) => [0, p.xm * 6] },
  };
  SC.defaultParams = (key) => Object.fromEntries(SC.DISTS[key].params.map((q) => [q.key, q.value]));

  /** TeX 版格式化：科学计数法写成 a\times10^{b}（用于 $…$ 内的读数） */
  SC.fmtTex = function (x, d = 3) {
    const t = SC.fmt(x, d);
    const m = /^(-?[\d.]+)e([+-]?)(\d+)$/.exec(t);
    if (m) return `${m[1]}\\times10^{${m[2] === '-' ? '-' : ''}${m[3]}}`;
    return t.replace('∞', '\\infty').replace('−', '-');
  };

  /* ---------------------------------------------------------------------
   * 5. KaTeX
   * ------------------------------------------------------------------- */
  SC.KATEX_OPTS = {
    delimiters: [
      { left: '$$', right: '$$', display: true },
      { left: '\\[', right: '\\]', display: true },
      { left: '$', right: '$', display: false },
      { left: '\\(', right: '\\)', display: false },
    ],
    throwOnError: false,
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option'],
    macros: {
      '\\E': '\\mathbb{E}', '\\Var': '\\operatorname{Var}', '\\Cov': '\\operatorname{Cov}', '\\Corr': '\\operatorname{Corr}',
      '\\P': '\\mathbb{P}', '\\R': '\\mathbb{R}', '\\N': '\\mathcal{N}', '\\iid': '\\overset{\\text{iid}}{\\sim}',
      '\\argmax': '\\operatorname*{arg\\,max}', '\\argmin': '\\operatorname*{arg\\,min}', '\\ind': '\\mathbf{1}',
      '\\d': '\\mathrm{d}', '\\T': '^{\\top}', '\\bm': '\\boldsymbol{#1}',
    },
  };
  /** 渲染某个元素内的 $...$ */
  SC.tex = function (el) {
    if (!el || !window.renderMathInElement) return;
    window.renderMathInElement(el, SC.KATEX_OPTS);
  };
  /** 行内公式后面的句号、逗号不要单独掉到下一行，前面的左括号、左引号也不要单独留在行尾：
      把标点和公式的最后（最前）一块包在一起、不许断行；长公式中间仍然可以换行。 */
  const TAIL = /^[，。；：、！？）」』”’…]+/, LEAD = /[（「『“‘]+$/;
  SC.gluePunct = function (root) {
    if (!root) return;
    const punct = (t) => { const p = document.createElement('span'); p.className = 'tex-p'; p.textContent = t; return p; };
    const wrap = (base) => {
      if (base.parentElement.className === 'tex-nb') return base.parentElement;
      const w = document.createElement('span'); w.className = 'tex-nb'; base.before(w); w.append(base); return w;
    };
    root.querySelectorAll('.katex').forEach((k) => {
      if (k.closest('.katex-display')) return;
      const bases = k.querySelectorAll('.katex-html .base');
      if (!bases.length) return;
      let host = k;      // auto-render 会在公式外面套一层没有 class 的 span
      while (host.parentElement && host.parentElement.tagName === 'SPAN' && !host.parentElement.className && host.parentElement.childNodes.length === 1) host = host.parentElement;
      const nx = host.nextSibling, pv = host.previousSibling;
      let m;
      if (nx && nx.nodeType === 3 && (m = TAIL.exec(nx.data))) { wrap(bases[bases.length - 1]).append(punct(m[0])); nx.data = nx.data.slice(m[0].length); }
      if (pv && pv.nodeType === 3 && (m = LEAD.exec(pv.data))) { wrap(bases[0]).prepend(punct(m[0])); pv.data = pv.data.slice(0, -m[0].length); }
    });
  };
  /** 窄屏：找出比所在段落还宽的公式块，让它自己横向滚动，不把整页撑宽 */
  SC.fitTex = function (root) {
    if (!root) return;
    const wide = [];
    root.querySelectorAll('.katex-html .base').forEach((b) => {
      if (b.closest('.katex-display')) return;
      const box = b.closest('p, li, td, th, h2, h3, h4, summary, .box-title, .readout, div');
      if (box && box.clientWidth) wide.push([b, b.scrollWidth > box.clientWidth - 14]);
    });
    wide.forEach(([b, w]) => b.classList.toggle('tex-wide', w));
  };
  /** 把一段 TeX 字符串渲染成 HTML（用于动态 readout） */
  SC.katex = function (tex, display = false) {
    if (!window.katex) return tex;
    return window.katex.renderToString(tex, { throwOnError: false, displayMode: display, macros: SC.KATEX_OPTS.macros });
  };
  /** 把含 $..$ 的字符串转成 HTML（逐段渲染） */
  SC.texHTML = function (s) {
    return String(s).replace(/\$\$([^$]+)\$\$|\$([^$]+)\$/g, (_, d, i) => SC.katex(d || i, !!d));
  };

  /* ---------------------------------------------------------------------
   * 6. 图表封装（Plotly）
   *    SC.chart(id, (P) => ({ data, layout })) —— 绘图函数接收主题调色板 P，
   *    切换主题或调用 .update() 时重新执行，保证颜色永远跟随主题。
   * ------------------------------------------------------------------- */
  SC.charts = [];
  function deepMerge(base, over) {
    if (!over) return base;
    const out = Array.isArray(base) ? base.slice() : Object.assign({}, base);
    for (const k of Object.keys(over)) {
      const v = over[k];
      if (v && typeof v === 'object' && !Array.isArray(v) && base[k] && typeof base[k] === 'object' && !Array.isArray(base[k])) out[k] = deepMerge(base[k], v);
      else out[k] = v;
    }
    return out;
  }
  SC.deepMerge = deepMerge;
  SC.baseAxis = (P) => ({
    gridcolor: P.grid, linecolor: P.axis, zerolinecolor: P.axis, tickcolor: P.axis,
    tickfont: { color: P.ink2, size: 12 }, title: { font: { color: P.ink2, size: 13 }, standoff: 8 },
    automargin: true, showline: true, zeroline: false, ticks: 'outside', ticklen: 4,
  });
  SC.baseLayout = function (P) {
    const ax = SC.baseAxis(P);
    return {
      paper_bgcolor: P.surface, plot_bgcolor: P.surface,
      font: { family: '-apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", system-ui, sans-serif', color: P.ink, size: 13 },
      margin: { l: 56, r: 16, t: 28, b: 48 },
      xaxis: ax, yaxis: ax, xaxis2: ax, yaxis2: ax, xaxis3: ax, yaxis3: ax,
      legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', font: { color: P.ink2, size: 12 }, bgcolor: 'rgba(0,0,0,0)' },
      hoverlabel: { bgcolor: P.surface, bordercolor: P.axis, font: { color: P.ink, size: 12.5 } },
      hovermode: 'closest', colorway: P.c, bargap: 0.08,
      scene: {
        xaxis: { gridcolor: P.grid, color: P.ink2, backgroundcolor: P.surface, showbackground: true },
        yaxis: { gridcolor: P.grid, color: P.ink2, backgroundcolor: P.surface, showbackground: true },
        zaxis: { gridcolor: P.grid, color: P.ink2, backgroundcolor: P.surface, showbackground: true },
        bgcolor: P.surface,
      },
    };
  };
  SC.PLOT_CONFIG = {
    responsive: true, displaylogo: false,
    modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d', 'toggleSpikelines', 'hoverCompareCartesian', 'hoverClosestCartesian', 'toImage'],
  };
  /**
   * 注册并绘制一个 Plotly 图表。
   * @param {string|HTMLElement} target  容器 id 或元素（需带 class="sc-chart"）
   * @param {(P)=>{data:any[], layout?:object, config?:object}} draw  绘图函数
   * @returns {{el, update:()=>void, draw}}
   */
  SC.chart = function (target, draw) {
    const el = typeof target === 'string' ? document.getElementById(target) : target;
    if (!el) throw new Error('SC.chart: 找不到容器 ' + target);
    el.classList.add('sc-chart');
    const ch = { el, draw };
    ch.update = function () {
      const P = SC.theme();
      const spec = draw(P) || {};
      (spec.data || []).forEach((t) => {
        if (!t.mode && (!t.type || t.type === 'scatter') && Array.isArray(t.x) && t.x.length <= 2 && !t.marker) t.mode = 'lines';
      });
      const layout = deepMerge(SC.baseLayout(P), spec.layout || {});
      const config = Object.assign({}, SC.PLOT_CONFIG, spec.config || {});
      window.Plotly.react(el, spec.data || [], layout, config);
      el.dataset.renders = String((+el.dataset.renders || 0) + 1);
    };
    ch.update();
    SC.charts.push(ch);
    return ch;
  };
  SC.onTheme(() => SC.charts.forEach((ch) => ch.update()));

  /* ---------------------------------------------------------------------
   * 7. 控件：滑块 / 分段选择 / 下拉 / 按钮 / 随机种子 / 动画播放
   *    所有控件返回 {el, get(), set(v)}；label 支持 $TeX$。
   * ------------------------------------------------------------------- */
  function ctlWrap(parent, label) {
    const host = typeof parent === 'string' ? document.getElementById(parent) : parent;
    const wrap = document.createElement('label');
    wrap.className = 'ctl';
    if (label) { const l = document.createElement('span'); l.className = 'ctl-label'; l.innerHTML = SC.texHTML(label); wrap.appendChild(l); }
    host.appendChild(wrap);
    return wrap;
  }
  /** 滑块。opts: {label, min, max, step, value, fmt(v)->string, onInput(v)} */
  SC.slider = function (parent, opts) {
    const wrap = ctlWrap(parent, opts.label);
    const inp = document.createElement('input');
    Object.assign(inp, { type: 'range', min: opts.min, max: opts.max, step: opts.step ?? 'any', value: opts.value });
    if (opts.id) inp.id = opts.id;
    inp.setAttribute('aria-label', (opts.label || '').replace(/\$/g, ''));
    const val = document.createElement('span'); val.className = 'ctl-val';
    const fmt = opts.fmt || ((v) => SC.fmt(v, 3));
    const show = () => (val.textContent = fmt(+inp.value));
    inp.addEventListener('input', () => { show(); opts.onInput && opts.onInput(+inp.value); });
    wrap.append(inp, val); show();
    return { el: inp, get: () => +inp.value, set: (v, fire = true) => { inp.value = v; show(); if (fire && opts.onInput) opts.onInput(+inp.value); } };
  };
  /** 分段按钮。opts: {label, options:[{value,label}], value, onChange(v)} */
  SC.segmented = function (parent, opts) {
    const wrap = ctlWrap(parent, opts.label);
    const seg = document.createElement('span'); seg.className = 'seg'; seg.setAttribute('role', 'group');
    let cur = opts.value ?? opts.options[0].value;
    const btns = opts.options.map((o) => {
      const b = document.createElement('button'); b.type = 'button'; b.innerHTML = SC.texHTML(o.label); b.dataset.value = o.value;
      b.addEventListener('click', (e) => { e.preventDefault(); set(o.value); });
      seg.appendChild(b); return b;
    });
    function paint() { btns.forEach((b) => b.classList.toggle('on', b.dataset.value === String(cur))); }
    function set(v, fire = true) { cur = v; paint(); if (fire && opts.onChange) opts.onChange(v); }
    wrap.appendChild(seg); paint();
    return { el: seg, get: () => cur, set };
  };
  /** 下拉选择。opts: {label, options:[{value,label}], value, onChange(v)} */
  SC.select = function (parent, opts) {
    const wrap = ctlWrap(parent, opts.label);
    const s = document.createElement('select');
    opts.options.forEach((o) => { const op = document.createElement('option'); op.value = o.value; op.textContent = o.label; s.appendChild(op); });
    if (opts.value !== undefined) s.value = opts.value;
    s.addEventListener('change', () => opts.onChange && opts.onChange(s.value));
    wrap.appendChild(s);
    return { el: s, get: () => s.value, set: (v, fire = true) => { s.value = v; if (fire && opts.onChange) opts.onChange(v); } };
  };
  /** 复选框。opts: {label, value, onChange(bool)} */
  SC.checkbox = function (parent, opts) {
    const wrap = ctlWrap(parent, null);
    const c = document.createElement('input'); c.type = 'checkbox'; c.checked = !!opts.value;
    const l = document.createElement('span'); l.innerHTML = SC.texHTML(opts.label);
    c.addEventListener('change', () => opts.onChange && opts.onChange(c.checked));
    wrap.append(c, l);
    return { el: c, get: () => c.checked, set: (v, fire = true) => { c.checked = v; if (fire && opts.onChange) opts.onChange(v); } };
  };
  /** 按钮。opts: {label, onClick, primary} */
  SC.button = function (parent, opts) {
    const host = typeof parent === 'string' ? document.getElementById(parent) : parent;
    const b = document.createElement('button'); b.type = 'button'; b.className = 'btn' + (opts.primary ? ' primary' : '');
    b.innerHTML = SC.texHTML(opts.label); b.addEventListener('click', opts.onClick); host.appendChild(b);
    return b;
  };
  /**
   * 随机模拟控件：「重新采样」按钮 + 「固定种子」复选框 + 种子输入。
   * opts: {seed=42, fixed=true, onResample(rng)}；返回 {rng(), resample()}
   * 固定种子时每次重新采样都得到相同结果（便于对照讲解）；取消固定后每次换新种子。
   */
  SC.seedControl = function (parent, opts = {}) {
    const host = typeof parent === 'string' ? document.getElementById(parent) : parent;
    let seed = opts.seed ?? 42, fixed = opts.fixed ?? false;
    const btn = SC.button(host, { label: '🎲 重新采样', primary: true, onClick: () => resample(true) });
    btn.classList.add('resample-btn');
    const wrap = ctlWrap(host, null);
    const c = document.createElement('input'); c.type = 'checkbox'; c.checked = fixed;
    const l = document.createElement('span'); l.textContent = '固定种子';
    const n = document.createElement('input'); n.type = 'number'; n.value = seed; n.min = 0; n.step = 1; n.disabled = !fixed;
    wrap.append(c, l, n);
    c.addEventListener('change', () => { fixed = c.checked; n.disabled = !fixed; if (fixed) { seed = +n.value; resample(false); } });
    n.addEventListener('change', () => { seed = Math.max(0, Math.floor(+n.value)); resample(false); });
    function resample(newSeed) {
      if (!fixed && newSeed) { seed = SC.randomSeed(); n.value = seed; }
      opts.onResample && opts.onResample(SC.rng(seed));
    }
    return { rng: () => SC.rng(seed), resample: () => resample(true), seed: () => seed };
  };
  /**
   * 动画控制：播放 / 暂停 / 单步 / 重置。
   * opts: {step(): boolean（返回 false 表示播放结束）, reset(), interval=120}
   */
  SC.animator = function (parent, opts) {
    const host = typeof parent === 'string' ? document.getElementById(parent) : parent;
    let timer = null;
    const play = SC.button(host, { label: '▶ 播放', primary: true, onClick: () => (timer ? pause() : start()) });
    play.classList.add('play-btn');
    SC.button(host, { label: '⏭ 单步', onClick: () => { pause(); opts.step(); } });
    SC.button(host, { label: '↺ 重置', onClick: () => { pause(); opts.reset && opts.reset(); } });
    function start() {
      play.innerHTML = '⏸ 暂停';
      timer = setInterval(() => { if (opts.step() === false) pause(); }, opts.interval ?? 120);
    }
    function pause() { if (timer) clearInterval(timer); timer = null; play.innerHTML = '▶ 播放'; }
    return { start, pause, playing: () => !!timer };
  };
  /** 读数区：SC.readout(id).set('$\\hat\\mu = ...$') */
  SC.readout = function (target) {
    const el = typeof target === 'string' ? document.getElementById(target) : target;
    el.classList.add('readout');
    return { el, set: (s) => (el.innerHTML = SC.texHTML(s)) };
  };

  /** 悬浮提示（全站共用一个） */
  SC.tooltip = (function () {
    let tip = null;
    const ensure = () => { if (!tip) { tip = document.createElement('div'); tip.className = 'sc-tooltip'; document.body.appendChild(tip); } return tip; };
    return {
      show(html, ev) { const t = ensure(); t.innerHTML = SC.texHTML(html); t.style.display = 'block'; this.move(ev); },
      move(ev) { if (!tip) return; const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8); tip.style.left = x + 'px'; tip.style.top = (ev.clientY + 14) + 'px'; },
      hide() { if (tip) tip.style.display = 'none'; },
    };
  })();

  /**
   * 章节关系图（纯 SVG，颜色走 CSS 变量，自动跟随主题）。
   * nodes: [{id, label, x, y, self?, tip?, href?}]  坐标为 0–100 的百分比
   * edges: [{from, to, label?}]
   * 悬停节点显示 tip；只有已完成章节的 href 才会变成可点链接。
   */
  SC.relmap = function (target, nodes, edges, opts = {}) {
    const host = typeof target === 'string' ? document.getElementById(target) : target;
    const W = opts.width || 820, H = opts.height || 260, bw = 132, bh = 34;
    const pos = {}; nodes.forEach((n) => (pos[n.id] = { x: (n.x / 100) * W, y: (n.y / 100) * H }));
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('class', 'relmap d3-canvas'); svg.setAttribute('data-interactive', '1');
    svg.style.height = 'auto';
    svg.innerHTML = `<defs><marker id="arr-${host.id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--axis)"/></marker></defs>`;
    // 边：从框边缘到框边缘
    const clip = (a, b) => { // 从 a 中心指向 b 中心，裁到 a 框边缘
      const dx = b.x - a.x, dy = b.y - a.y; const s = Math.min(Math.abs((bw / 2 + 4) / (dx || 1e-9)), Math.abs((bh / 2 + 4) / (dy || 1e-9)));
      return { x: a.x + dx * s, y: a.y + dy * s };
    };
    edges.forEach((e) => {
      const a = pos[e.from], b = pos[e.to]; const p1 = clip(a, b), p2 = clip(b, a);
      const line = document.createElementNS(ns, 'line');
      Object.entries({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, class: 'edge', 'marker-end': `url(#arr-${host.id})` }).forEach(([k, v]) => line.setAttribute(k, v));
      svg.appendChild(line);
      if (e.label) {
        const t = document.createElementNS(ns, 'text');
        t.setAttribute('x', (p1.x + p2.x) / 2); t.setAttribute('y', (p1.y + p2.y) / 2 - 5); t.setAttribute('text-anchor', 'middle'); t.setAttribute('class', 'edge-label');
        t.textContent = e.label; svg.appendChild(t);
      }
    });
    nodes.forEach((n) => {
      const g = document.createElementNS(ns, 'g'); g.setAttribute('class', 'node' + (n.self ? ' self' : ''));
      const p = pos[n.id];
      g.innerHTML = `<rect x="${p.x - bw / 2}" y="${p.y - bh / 2}" width="${bw}" height="${bh}" rx="8"></rect>
        <text x="${p.x}" y="${p.y + 4.5}" text-anchor="middle">${n.label}</text>`;
      g.style.cursor = n.tip ? 'help' : 'default';
      if (n.tip) {
        g.addEventListener('mouseenter', (ev) => SC.tooltip.show(n.tip, ev));
        g.addEventListener('mousemove', (ev) => SC.tooltip.move(ev));
        g.addEventListener('mouseleave', () => SC.tooltip.hide());
      }
      const chId = n.chapter; const ch = chId && SC.chapter(chId);
      if (ch && SC.isDone(ch.id) && !n.self) {
        const a = document.createElementNS(ns, 'a'); a.setAttribute('href', ch.file); a.appendChild(g); svg.appendChild(a); g.style.cursor = 'pointer';
      } else svg.appendChild(g);
    });
    host.innerHTML = ''; host.appendChild(svg);
    return svg;
  };

  /* ---------------------------------------------------------------------
   * 8. 数值验证块
   *    SC.verify(id, () => [{name, analytic, numeric, tol, note}])
   *    渲染成表格；结果存入 SC.verifyResults 供 Playwright 自检读取。
   * ------------------------------------------------------------------- */
  SC.verifyResults = [];
  SC.verify = function (target, fn) {
    const el = typeof target === 'string' ? document.getElementById(target) : target;
    let rows;
    try { rows = fn(); } catch (e) { rows = [{ name: '验证脚本异常：' + e.message, analytic: NaN, numeric: NaN, tol: 0 }]; console.error(e); }
    let allPass = true;
    const trs = rows.map((r) => {
      const err = Math.abs(r.analytic - r.numeric);
      const rel = r.relative ? err / Math.max(1e-300, Math.abs(r.analytic)) : err;
      const pass = Number.isFinite(rel) && rel <= r.tol;
      allPass = allPass && pass;
      SC.verifyResults.push({ block: el.id, name: r.name, analytic: r.analytic, numeric: r.numeric, tol: r.tol, pass });
      return `<tr><td>${SC.texHTML(r.name)}${r.note ? `<div class="muted" style="font-size:12px">${SC.texHTML(r.note)}</div>` : ''}</td>
        <td>${SC.fmt(r.analytic, 5)}</td><td>${SC.fmt(r.numeric, 5)}</td><td>${Number.isFinite(rel) ? (rel === 0 ? '0' : rel.toPrecision(2)) : '—'}${r.relative ? ' 相对' : ''}</td>
        <td>≤ ${r.tol.toPrecision(2)}</td><td class="${pass ? 'pass' : 'fail'}">${pass ? '✓ 通过' : '✗ 未通过'}</td></tr>`;
    });
    const body = el.querySelector('.details-body') || el;
    const intro = body.querySelector('.verify-intro');
    body.innerHTML = (intro ? intro.outerHTML : '') +
      `<div class="table-wrap"><table class="vtable"><thead><tr><th>验证项</th><th>解析值</th><th>数值 / 模拟值</th><th>误差</th><th>容差</th><th>结果</th></tr></thead><tbody>${trs.join('')}</tbody></table></div>`;
    const sum = el.querySelector('summary');
    if (sum) {
      let st = sum.querySelector('.vstat');
      if (!st) { st = document.createElement('span'); st.className = 'vstat'; sum.appendChild(st); }
      st.innerHTML = allPass ? `<span class="pass">全部 ${rows.length} 项通过</span>` : `<span class="fail">有未通过项</span>`;
    }
    return allPass;
  };

  /* ---------------------------------------------------------------------
   * 9. 页面初始化：导航、目录、KaTeX、代码高亮 + 复制按钮
   * ------------------------------------------------------------------- */
  function buildNav() {
    const id = document.body.dataset.chapter;
    const isIndex = document.body.dataset.page === 'index';
    const nav = document.createElement('nav');
    nav.className = 'topnav';
    const idx = SC.CHAPTERS.findIndex((c) => c.id === id);
    const cur = idx >= 0 ? SC.CHAPTERS[idx] : null;
    const before = idx > 0 ? SC.CHAPTERS[idx - 1] : null;
    const prev = before && before.part !== 'P' ? before : null;   // 第一章前面是样板页，不给读者看
    const next = idx >= 0 && idx < SC.CHAPTERS.length - 1 ? SC.CHAPTERS[idx + 1] : null;
    const link = (c, txt, cls) => {
      if (!c) return `<span class="navlink disabled ${cls}">${txt}</span>`;
      // 未完成的章节不放链接，避免死链
      if (!SC.isDone(c.id) && c.id !== id) return `<span class="navlink disabled ${cls}" title="建设中">${txt}</span>`;
      return `<a class="navlink ${cls}" href="${c.file}">${txt}</a>`;
    };
    nav.innerHTML = `<a class="brand" href="index.html">统计 &amp; ML 交互教程</a>
      <span class="cur">${cur ? `${cur.id} · ${cur.title}` : ''}</span>
      <span class="navbtns">
        ${isIndex ? '' : link(prev, '← 上一章', 'nav-prev')}
        ${isIndex ? '' : '<a class="navlink nav-toc" href="index.html">目录</a>'}
        ${isIndex ? '' : link(next, '下一章 →', 'nav-next')}
        <button class="navlink theme-btn" type="button" title="切换亮 / 暗色">${SC.themeMode() === 'dark' ? '☀︎' : '☾'}</button>
      </span>`;
    document.body.prepend(nav);
    const tb = nav.querySelector('.theme-btn');
    tb.addEventListener('click', () => SC.toggleTheme());
    SC.onTheme(() => (tb.textContent = SC.themeMode() === 'dark' ? '☀︎' : '☾'));

    if (!isIndex && cur) {
      const bottom = document.createElement('nav');
      bottom.className = 'bottomnav';
      bottom.innerHTML = `${prev ? link(prev, `← ${prev.id} ${prev.title}`, 'nav-prev') : '<span></span>'}
        ${next ? link(next, `${next.id} ${next.title} →`, 'nav-next') : '<span></span>'}`;
      const main = document.querySelector('main');
      (main || document.body).appendChild(bottom);
    }
  }
  function buildToc() {
    const host = document.getElementById('toc');
    if (!host) return;
    const hs = Array.from(document.querySelectorAll('main h2[id]'));
    if (!hs.length) return;
    // 给没有 id 的 h3 补一个稳定 id，便于目录跳转
    const subOf = hs.map((h2, i) => {
      const subs = []; let n = h2.nextElementSibling;
      while (n && n.tagName !== 'H2') {
        if (n.tagName === 'H3') { if (!n.id) n.id = `${h2.id}-s${subs.length + 1}`; subs.push(n); }
        n = n.nextElementSibling;
      }
      return subs;
    });
    const esc = (t) => t.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
    const label = (h) => { const c = h.cloneNode(true); c.querySelectorAll('.sec-no').forEach((x) => x.remove()); return esc(c.textContent.trim().replace(/^\s*\d+(\.\d+)*\s*/, '')); };
    const secNo = (h, i) => { const s = h.querySelector('.sec-no'); return s ? esc(s.textContent.trim()) : String(i + 1); };
    const cur = SC.CHAPTERS.find((c) => c.id === document.body.dataset.chapter);
    host.classList.add('toc');
    host.setAttribute('aria-label', '本章目录');
    host.innerHTML = `<div class="toc-head"><span class="toc-label">本章目录</span><button class="toc-toggle" type="button">收起</button></div>
      ${cur ? `<div class="toc-chapter"><span class="toc-cid">${cur.id}</span>${esc(cur.title)}</div>` : ''}
      <ol>${hs.map((h, i) => `<li><a href="#${h.id}" data-i="${i}"><span class="toc-no">${secNo(h, i)}</span><span>${label(h)}</span></a>${
        subOf[i].length ? `<ol class="toc-sub">${subOf[i].map((s) => `<li><a href="#${s.id}">${esc(s.textContent.trim())}</a></li>`).join('')}</ol>` : ''}</li>`).join('')}</ol>`;
    // 宽屏时由 CSS 固定在左侧（position: fixed），窄屏留在原位作为卡片
    document.body.classList.add('has-toc');
    const nav = document.querySelector('.topnav');
    const setNavH = () => { if (nav) document.documentElement.style.setProperty('--nav-h', `${nav.getBoundingClientRect().height}px`); };
    setNavH(); window.addEventListener('resize', setNavH, { passive: true });
    const tg = host.querySelector('.toc-toggle');
    tg.addEventListener('click', () => { const c = host.classList.toggle('collapsed'); tg.textContent = c ? '展开' : '收起'; });
    const items = Array.from(host.querySelectorAll(':scope > ol > li'));
    const topLinks = items.map((li) => li.querySelector(':scope > a'));
    const onScroll = () => {
      let active = 0;
      hs.forEach((h, i) => { if (h.getBoundingClientRect().top < 120) active = i; });
      items.forEach((li, i) => { li.classList.toggle('open', i === active); topLinks[i].classList.toggle('active', i === active); });
      let subActive = -1;
      subOf[active].forEach((s, j) => { if (s.getBoundingClientRect().top < 120) subActive = j; });
      items[active].querySelectorAll('.toc-sub a').forEach((a, j) => a.classList.toggle('active', j === subActive));
      // 让当前项保持在侧栏可见范围内
      const a = topLinks[active];
      if (getComputedStyle(host).position === 'fixed' && a) {
        const r = a.getBoundingClientRect(), hr = host.getBoundingClientRect();
        if (r.top < hr.top + 60 || r.bottom > hr.bottom - 40) host.scrollTop += r.top - hr.top - hr.height / 3;
      }
    };
    window.addEventListener('scroll', onScroll, { passive: true }); onScroll();
  }
  function setupCode() {
    document.querySelectorAll('pre > code').forEach((code) => {
      if (window.hljs && !code.classList.contains('nohighlight')) window.hljs.highlightElement(code);
      const pre = code.parentElement;
      if (pre.parentElement.classList.contains('codeblock')) return;
      const wrap = document.createElement('div'); wrap.className = 'codeblock';
      pre.parentNode.insertBefore(wrap, pre); wrap.appendChild(pre);
      const b = document.createElement('button'); b.className = 'copy-btn'; b.type = 'button'; b.textContent = '复制';
      b.addEventListener('click', async () => {
        const text = code.innerText;
        try { await navigator.clipboard.writeText(text); }
        catch (e) { const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove(); }
        b.textContent = '已复制 ✓'; setTimeout(() => (b.textContent = '复制'), 1400);
      });
      wrap.appendChild(b);
    });
  }
  /** 把 <details> 的内容包进 .details-body（便于统一样式） */
  function wrapDetails() {
    document.querySelectorAll('details').forEach((d) => {
      if (d.querySelector(':scope > .details-body')) return;
      const body = document.createElement('div'); body.className = 'details-body';
      Array.from(d.childNodes).forEach((n) => { if (!(n.nodeType === 1 && n.tagName === 'SUMMARY')) body.appendChild(n); });
      d.appendChild(body);
    });
  }

  const readyFns = [];
  /** 页面脚本入口：SC.ready(() => {...})，在 KaTeX / 导航就绪后执行 */
  SC.ready = (fn) => readyFns.push(fn);
  SC.READY = false;
  function init() {
    buildNav();
    wrapDetails();
    buildToc();
    setupCode();
    SC.tex(document.body);
    SC.gluePunct(document.querySelector('main'));
    for (const fn of readyFns) { try { fn(); } catch (e) { console.error(e); } }
    // 动态生成的 TeX（例如验证表、readout）已在各自函数中渲染；这里再补一遍静态内容
    const main = document.querySelector('main');
    const fit = () => { if (window.innerWidth <= 900) SC.fitTex(main); };
    fit();
    let fitTimer; window.addEventListener('resize', () => { clearTimeout(fitTimer); fitTimer = setTimeout(fit, 200); });
    document.addEventListener('toggle', (e) => { if (e.target.open && window.innerWidth <= 900) SC.fitTex(e.target); }, true);
    SC.READY = true;
    document.dispatchEvent(new Event('sc:ready'));
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();

  /* 访问统计（GoatCounter，不用 cookie）。只在正式网站上加载：本地打开、别人拷走的副本都不计数。
     版本固定为 v5 并校验哈希，文件被改动时浏览器会拒绝运行。 */
  if (location.hostname === 'handsomevictor.github.io') {
    const s = document.createElement('script');
    s.async = true;
    s.dataset.goatcounter = 'https://statistics-knowledge.goatcounter.com/count';
    s.crossOrigin = 'anonymous';
    s.integrity = 'sha384-atnOLvQb9t+jTSipvd75X2yginT4PjVbqDdlJAmxMm+wYElFmeR6EmLP5bYeoRVQ';
    s.src = 'https://gc.zgo.at/count.v5.js';
    document.head.appendChild(s);
  }
})();
