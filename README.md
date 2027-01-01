# 统计学 & 机器学习交互式教程

一门中文的网页课程：从概率基础讲到因果推断、量化金融和大语言模型，共 100 章。每个概念按「直觉 → 公式 → 可以拖动的图 → 什么时候用」展开，例子优先取自金融和加密市场。

**在线阅读：<https://handsomevictor.github.io/victor-statistics-knowledge/>**

任何电脑、平板或手机，用浏览器打开上面的网址就能学，不需要安装任何东西。

![课程首页](docs/images/home.png)

## 从哪里开始

- **想系统学一遍**：从 [A01 概率基础](https://handsomevictor.github.io/victor-statistics-knowledge/course/A01-probability.html) 开始，按 Part A 的顺序往下读。矩阵和求导忘了，先看 [A00 线性代数与矩阵求导](https://handsomevictor.github.io/victor-statistics-knowledge/course/A00-linear-algebra.html)。
- **手上有一个具体问题**：去 [Z1 模型选择总览](https://handsomevictor.github.io/victor-statistics-knowledge/course/Z1-model-selection.html)，按「你的问题 → 看哪几章」查。
- **忘了某个词或某条公式**：查 [Z3 术语表](https://handsomevictor.github.io/victor-statistics-knowledge/course/Z3-glossary.html) 或 [Z2 公式速查表](https://handsomevictor.github.io/victor-statistics-knowledge/course/Z2-formula-sheet.html)，都可以搜索，也能跳回原文。
- **想按兴趣挑着学**：[首页](https://handsomevictor.github.io/victor-statistics-knowledge/#paths) 有二十多条学习路线。

更详细的用法见 [学习指南](docs/study-guide.md)。

## 课程内容

| 部分 | 章数 | 讲什么 |
|---|---|---|
| **A 统计基础** | 17 | 线性代数复习、概率、分布、估计与检验、线性回归、贝叶斯、时间序列、多元统计 |
| **B 机器学习** | 18 | 学习框架、模型评估、经典模型、聚类与降维、神经网络、Transformer、可解释性 |
| **C 进阶专题** | 16 | 因果推断、实验设计、状态空间、极值、共形预测、生存分析、强化学习、大语言模型训练 |
| **D 量化金融** | 12 | 区块链中的概率、永续合约与 AMM、随机微积分、期权、波动率曲面与预测、组合、微观结构、因子、统计套利 |
| **E 博弈、机制与交易** | 13 | 博弈论、拍卖、链上机制、DeFi 借贷、最优控制、做市、数据质量、预测评估与实务、仓位管理 |
| **F 理论进阶** | 10 | 信息论、高维推断、因果发现、异质效应、贝叶斯计算、最优传输、影响函数 |
| **G 专题与综合** | 14 | 混合效应、准实验、Copula、Hawkes、蒙特卡洛、异常检测、信用与网络风险、模型评测，最后是一个从数据到上线的综合案例 |

全课有 1108 个交互图、781 道带解答的习题，每章都附 Python 代码和数值验证。

## 每章长什么样

每章都是同样的十节：本章导览（含前置回顾和术语表）、直觉、定义与推导、性质、何时使用、与其他方法的关系、代码实验、常见误区、习题、延伸阅读。

![章节页面](docs/images/chapter.png)

## 在自己的电脑上打开

```bash
git clone https://github.com/handsomevictor/victor-statistics-knowledge.git
```

然后双击 `course/index.html`。不需要启动服务器，但要能联网：公式、图表和代码高亮的程序库从公共 CDN 加载。

网站用 [GoatCounter](https://www.goatcounter.com/help/privacy) 统计每页的访问量，不用 cookie，不记录访客是谁。在自己电脑上打开时不统计。

想运行每章的 Python 代码：

```bash
cd victor-statistics-knowledge
python3 -m venv .venv
source .venv/bin/activate          # Windows：.venv\Scripts\activate
pip install numpy scipy scikit-learn
python course/code/A11_linear_regression.py
```

所有数据都由脚本模拟生成，不调用任何外部接口，也不需要账号或密钥。文中的市场参数只是量级示意，不是真实行情，也不构成投资建议。

## 仓库结构

```
index.html            网站首页
course/               课程网页，每章一个 HTML
  index.html          课程首页：结构、章节地图、学习路线
  assets/             全站共用的样式和脚本
  code/               每章的 Python 代码
docs/                 学习指南和说明图片
tools/                从各章抽取内容、生成公式表和术语表的脚本
requirements.txt      运行代码需要的 Python 库
```
