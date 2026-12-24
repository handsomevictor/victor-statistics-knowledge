# 维护指南

第一次接手，先读 [项目背景](CONTEXT.md)。

## 准备环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium        # 页面检查要用到浏览器
export OMP_NUM_THREADS=1           # 避免 scikit-learn 在小数据上因多线程变慢
```

下面的命令都在仓库根目录运行。

## 改一章的文字

1. 直接编辑 `course/` 下对应的 HTML。写法按 [LANG_GUIDE.md](LANG_GUIDE.md)，术语说法按 [LANG_TERMS.md](LANG_TERMS.md)。
2. 公式用 KaTeX：行内 `$...$`，独立一行 `$$...$$`。公式里的小于号、大于号写成 `\lt`、`\gt`。
3. 检查：

```bash
python tools/check_page.py course/A11-linear-regression.html   # 打开页面，检查报错、公式、图、滑块、数值验证、链接
python tools/audit_site.py                                     # 全站编号、交叉引用、链接
```

改了 `common.js` 或 `style.css` 时，再查手机宽度：

```bash
python tools/check_mobile.py                                   # 全部页面，宽 390 和 360 像素，不能有溢出
```

都通过再提交。`check_page.py` 会把截图存到 `screenshots/`，这个目录不入库。

## 改 Python 代码

改 `course/code/` 下的脚本，再把代码和它的真实输出嵌回页面：

```bash
python tools/embed_code.py course/A11-linear-regression.html course/code/A11_linear_regression.py code-a11 out-a11
```

后两个参数是页面里代码块和输出块的 id。正文引用了输出里的数字时，要一起核对。

## 改了这些内容以后，要重建对应的页面

| 改了什么 | 运行 | 更新的页面 |
|---|---|---|
| 定义框、定理框、性质框 | `python tools/build_formula_sheet.py` | Z2 公式速查表 |
| 任何一章的术语表 | `python tools/build_glossary.py` | Z3 术语表 |
| 第 6 节的关系图 | `python tools/build_overview.py`，再运行 `python tools/build_home.py` | 首页的课程地图 |
| 课程首页 `course/index.html` | `python tools/build_home.py` | 网站根目录的首页 |

## 大段改写时防止误改

`tools/lang_tool.py` 可以把一章拆成小文件，脚本、代码和图表换成占位符，改完再拼回去，并检查原有的公式、数字、代码有没有丢。用法见文件开头的说明。

## 发布

仓库是公开的，**推送前先做隐私检查**：

```bash
git add -A
python tools/scan_secrets.py          # 密钥、令牌、密码、个人邮箱、本机路径，必须是「可疑 0 处」
git config user.email                 # 必须是 GitHub 的 noreply 地址，不要用个人邮箱
```

第一次在一台新电脑上克隆后，先设好提交用的邮箱（地址在 GitHub 的 Settings → Emails 里能看到）：

```bash
git config user.email "你的编号+你的用户名@users.noreply.github.com"
```

网站由 GitHub Pages 直接从 `main` 分支的根目录发布。推送到 `main` 之后，一般几分钟内生效：

```bash
git commit -m "A11：说明改了什么"
git push
```

生效后检查一下线上：

```bash
python tools/check_live.py
```

根目录的 `index.html` 就是网站首页，由 `course/index.html` 自动生成，不要手改。`.nojekyll` 让 GitHub 原样发布文件，不要删。

## 在另一台电脑上接着改

先 `git pull` 拿到最新内容，改完 `git push`。换电脑前确认已经推送，避免两边各改一份。
