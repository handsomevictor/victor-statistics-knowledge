#!/usr/bin/env python3
"""由 course/index.html 生成网站根目录的 index.html，让根网址直接就是首页，不用跳转。

用法：python tools/build_home.py          改过 course/index.html 之后运行
      python tools/build_home.py --check  只检查根目录的首页是不是最新的
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "course" / "index.html").read_text(encoding="utf-8")

# 1. 页面里写死的相对链接加上 course/
out = re.sub(r'(href|src)="((?:[A-Z]\d+-[^"/]+\.html|P1-[^"/]+\.html|assets/)[^"]*)"', r'\1="course/\2"', src)
# 2. 由脚本拼出来的章节链接都取自 SC.CHAPTERS 的 file，在公共脚本之后统一加前缀
tag = '<script src="course/assets/common.js"></script>'
assert out.count(tag) == 1, "找不到公共脚本的引用"
out = out.replace(tag, tag + "\n<script>SC.CHAPTERS.forEach((c) => { c.file = 'course/' + c.file; });</script>")
out = out.replace("<head>\n", "<head>\n<!-- 自动生成，不要手改：改 course/index.html 后运行 python tools/build_home.py -->\n", 1)
left = re.findall(r'(?:href|src)="(?!https?:|#|course/|\$\{|mailto:)([^"]+)"', out)
assert not left, f"还有没处理的相对链接：{left}"

dst = ROOT / "index.html"
if "--check" in sys.argv:
    ok = dst.exists() and dst.read_text(encoding="utf-8") == out
    print("根目录首页是最新的" if ok else "根目录首页过期了，请运行 python tools/build_home.py")
    sys.exit(0 if ok else 1)
dst.write_text(out, encoding="utf-8")
print("已生成 index.html")
