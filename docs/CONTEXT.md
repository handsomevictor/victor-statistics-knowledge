# 项目背景

接手这个项目先读这一篇：它讲清楚这是什么、为什么这样做、现在到哪一步、有哪些坑。换电脑、隔了很久再回来、或者让 AI 助手接着改，都从这里开始。

## 一句话

一门中文的交互式网页课程，96 章，从概率基础讲到因果推断、量化金融和大语言模型。纯静态网页，没有后台、没有账号，由 GitHub Pages 从 `main` 分支根目录直接发布。

- 网站：<https://handsomevictor.github.io/victor-statistics-knowledge/>
- **这个仓库是唯一的正本。** 2026-12-24 以前的制作在一个本地文件夹里进行，那边的提交历史没有带过来，过程记在 [PROGRESS.md](PROGRESS.md)。

## 现在的状态（2026-12-24）

全部做完并上线，没有未完成的任务，等通读反馈。

| 内容 | 数量 |
|---|---|
| 章节 | 96（A 16、B 18、C 16、D 10、E 12、F 10、G 14） |
| 总览页 | Z1 模型选择、Z2 公式速查表（677 条）、Z3 术语表（1668 条）、首页 |
| 模板页 | P1，演示全部页面组件，新写一章时照着它和 C08 |
| 检查 | 96 章和总览页全部通过 `check_page.py`，`audit_site.py` 0 问题，手机宽度无溢出 |

## 定下来的原则

这些是课程所有者明确提过的要求，改内容时不要违反。

1. **易懂第一，简洁第二。** 这是教学内容，最重要的是让人听得懂、看得懂。能短就短，不要啰嗦；短话讲不清楚的，就用好懂的长话讲透。字数规定只作参考。具体写法见 [LANG_GUIDE.md](LANG_GUIDE.md)。
2. **每个概念都有可以动手的图**，按「直觉 → 公式 → 可以拖动的图 → 什么时候用」展开。完整规范见 [STATS_ML_COURSE.md](STATS_ML_COURSE.md) 第 2、3 节，读者背景见第 0 节。
3. **说法要有依据。**「你应该看到」里的现象必须实测过，正文引用的数字必须和 Python 输出一致。数据全部模拟，不编造历史行情。
4. **不记录学习进度。** 首页的「已读」统计和目录里的进度线都是应要求去掉的，不要加回来。
5. **目录在左侧**，标出正在读的一节；窄屏时收到标题下面。
6. **打开网址直接就是首页**，不要跳转页。所以根目录的 `index.html` 是生成出来的完整首页。
7. **提交规则**：用 GitHub 的 noreply 邮箱；不出现任何密钥、个人邮箱、本机路径；提交说明只写改了什么，不加 AI 工具的署名。推送前跑 `tools/scan_secrets.py`。

## 技术上怎么搭的

- 每章一个独立的 HTML，双击就能打开，没有构建步骤。
- 库都来自 CDN：KaTeX（公式）、Plotly（图）、D3（示意图）、highlight.js（代码）。
- `course/assets/common.js` 是核心，全部挂在 `SC` 上：
  - `SC.CHAPTERS` 是**章节编号、文件名、标题的唯一来源**，导航、目录、检查脚本都读它；
  - 控件和图：`SC.chart`、`SC.slider`、`SC.segmented`、`SC.select`、`SC.checkbox`、`SC.seedControl`、`SC.readout`、`SC.relmap`；
  - 随机数和数学函数：`SC.rng(seed)`、`SC.math`；
  - 数值验证：`SC.verify`；
  - 排版：`SC.gluePunct`（标点不和公式分家）、`SC.fitTex`（窄屏上太宽的公式自己横向滚动）。
- `course/assets/style.css` 是全站样式，支持深色模式。
- Python 只用 numpy、scipy、scikit-learn。神经网络等都用 numpy 手写，因为不想要求安装 PyTorch。

**哪些内容是生成的，不要手改**：根目录 `index.html`、Z2 里的公式数据、Z3 里的术语数据、首页课程地图的连线、每章的代码块和输出块。各自用哪个脚本重建，见 [maintenance.md](maintenance.md)。

## 新写或大改一章的流程

1. 先读规范第 2 节和写作准则，再看 `course/C08-survival-analysis.html`（结构和组件用法的范例）。
2. 写 `course/code/` 下的 Python 脚本并跑通，再用 `embed_code.py` 嵌入页面。
3. 写页面，跑 `check_page.py`。
4. **逐条实测「你应该看到」**：每张图换几个滑块值、至少重新采样 3 次。不成立的说法改成成立的说法，不要靠挑随机种子让它成立。
5. **换一个没参与写作的人（或另一个 AI 会话）独立审查**，只提问题、不改文件。查这几样：
   - 推导有没有跳步，符号、因子、方向、条件对不对，关键公式自己重算；
   - 数字是否和代码输出一致，手算例子重算一遍；
   - 定理条件是否写全，金融和加密市场的说法是否准确；
   - 「见 A07」这样的引用，对方那一章是否真的讲了；
   - 习题答案、书名和论文是否属实。
6. 修完再跑 `check_page.py` 和 `audit_site.py`，改了哪些内容就重建哪些页面。
7. 错误记进 [ERRATA.md](ERRATA.md)，取舍记进 [QUESTIONS.md](QUESTIONS.md)。

经验：独立审查很值得做，C 部分以后每章都查出 10 到 30 个问题，最常见的是现象的范围写窄了，以及引用指错了章节。

## 容易踩的坑

**写页面时**
- 公式里的 `<` 会被当成标签，写 `\lt`、`\gt`。
- JS 模板字符串里的 TeX 反斜杠要写成 `\\`。
- Plotly 的坐标轴和图例不认 LaTeX，用 Unicode 符号（σ、μ、√）。
- Plotly 里有空值的序列不要用 `fill: 'tozeroy'`；填充带要写明 `mode: 'lines'`。
- `SC.fmt(x, 2)` 会把 0.004 显示成 0（小于 0.001 才自动用科学记数法），这个量级的数要多留几位小数。
- 图名不要起成「C30」这样，审计脚本会当成章节号。引用外部书里的图写 `Figure 13.1`。

**交叉引用**
- 不要凭记忆写章节号，先查 `SC.CHAPTERS`。以前这样写错过很多处。
- `audit_site.py` 会列出一些「待人工核对」的提示，之前逐条看过，都是误报；新出现的才需要看。

**运行脚本时**
- 先设 `OMP_NUM_THREADS=1`，否则 scikit-learn 在小数据上会慢 20 倍。
- 依赖只装进项目的 `.venv`，不要装到全局。
- 临时文件放 `tmp/`，截图在 `screenshots/`，都不入库，随时可以删。
- `tools/lang_tool.py` 用一次提交作为对比基线，第一次用之前先设好：`mkdir -p tmp/lang && git rev-parse HEAD > tmp/lang/BASE`。

**改共用文件时**
- `common.js` 和 `style.css` 一改，100 个页面都受影响。至少抽几章跑 `check_page.py`，再对全站跑 `audit_site.py` 和 `check_mobile.py`。

**术语表**
- 同一个词在不同章可能是不同的意思，由 `tools/build_glossary.py` 里的 `SENSE`、`SAME` 两张表人工区分。加新术语后看一眼有没有合并错。

## 每份文档讲什么

| 想知道 | 看 |
|---|---|
| 怎么改、怎么检查、怎么发布 | [maintenance.md](maintenance.md) |
| 内容规范和全部章节清单 | [STATS_ML_COURSE.md](STATS_ML_COURSE.md) |
| 怎样写得好懂 | [LANG_GUIDE.md](LANG_GUIDE.md) |
| 术语统一怎么说 | [LANG_TERMS.md](LANG_TERMS.md) |
| 为什么这样取舍 | [QUESTIONS.md](QUESTIONS.md) |
| 改过哪些错 | [ERRATA.md](ERRATA.md)、[LANG_ERRATA.md](LANG_ERRATA.md) |
| 按时间顺序的制作过程 | [PROGRESS.md](PROGRESS.md) |
| 怎么学这门课 | [study-guide.md](study-guide.md) |
