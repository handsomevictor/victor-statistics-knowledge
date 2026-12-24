"""把 Python 脚本及其真实运行输出嵌入章节 HTML。

用法：python tools/embed_code.py <chapter.html> <script.py> <code_id> <out_id>
页面中需要有 <code ... id="<code_id>">…</code> 与 <div ... id="<out_id>">…</div>。
脚本在其所在目录下用当前解释器运行；输出原样（HTML 转义后）写入页面。
"""
import html
import re
import subprocess
import sys
from pathlib import Path

page, script, code_id, out_id = sys.argv[1:5]
page_p, script_p = Path(page), Path(script).resolve()
src = script_p.read_text(encoding="utf-8")
# 去掉模块文档字符串之外的内容都保留；页面展示完整脚本
res = subprocess.run([sys.executable, script_p.name], cwd=script_p.parent, capture_output=True, text=True, check=True)
out = res.stdout.rstrip("\n")

doc = page_p.read_text(encoding="utf-8")
code_re = re.compile(r'(<code[^>]*\bid="%s"[^>]*>)(.*?)(</code>)' % re.escape(code_id), re.S)
out_re = re.compile(r'(<div[^>]*\bid="%s"[^>]*>)(.*?)(</div>)' % re.escape(out_id), re.S)
assert code_re.search(doc), f"找不到 id={code_id}"
assert out_re.search(doc), f"找不到 id={out_id}"
doc = code_re.sub(lambda m: m.group(1) + html.escape(src.rstrip("\n"), quote=False) + m.group(3), doc, count=1)
doc = out_re.sub(lambda m: m.group(1) + html.escape(out, quote=False) + m.group(3), doc, count=1)
page_p.write_text(doc, encoding="utf-8")
print(out)
