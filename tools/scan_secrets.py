#!/usr/bin/env python3
"""推送前的隐私检查：密钥、令牌、密码、私钥、个人邮箱、本机路径。

用法：python tools/scan_secrets.py            检查 git 已跟踪和已暂存的全部文件
有可疑内容时列出位置（不打印内容本身），退出码非 0。
只看文件内容；提交用的邮箱用 git log --format='%ae %ce' 另查。
"""
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULES = {
    "私钥文件头": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "AWS 密钥": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "GitHub 令牌": r"\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}",
    "OpenAI / Anthropic 密钥": r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}",
    "Slack 令牌": r"\bxox[abprs]-[A-Za-z0-9\-]{10,}",
    "Google 密钥": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "JWT": r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}",
    "带密码的连接串": r"\b[a-z][a-z0-9+]*://[^\s/:@\"']+:[^\s/@\"']{3,}@",
    "密码 / 密钥赋值": r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key)\b\s*[:=]\s*[\"'][^\"'\s]{6,}[\"']",
    "邮箱": r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+\.(?:com|cn|net|org|io|edu|gov)\b",
    "本机路径": r"/Users/[A-Za-z]|/home/[a-z]+/|C:\\\\Users",
    "64 位十六进制串": r"\b(?:0x)?[0-9a-fA-F]{64}\b",
}
# integrity="sha384-…" 是公共程序库的校验值，不是密钥
SAFE_LINE = re.compile(r'integrity="sha(?:256|384|512)-')


def entropy(s):
    return -sum(n / len(s) * math.log2(n / len(s)) for n in Counter(s).values())


def main():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    hits = []
    for f in files:
        try:
            text = (ROOT / f).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for i, line in enumerate(text.split("\n"), 1):
            if SAFE_LINE.search(line) or f == "tools/scan_secrets.py":
                continue
            hits += [(f, i, k) for k, p in RULES.items() if re.search(p, line)]
            for m in re.finditer(r"[\"']([A-Za-z0-9+/_\-]{32,})[\"']", line):       # 引号里又长又乱的串
                w = m.group(1)
                if entropy(w) > 4.3 and re.search(r"\d", w) and re.search(r"[A-Z]", w) and re.search(r"[a-z]", w):
                    hits.append((f, i, "高随机度字符串"))
    for f, i, k in hits:
        print(f"  ? {k}：{f}:{i}")
    print(f"检查 {len(files)} 个文件，可疑 {len(hits)} 处")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
