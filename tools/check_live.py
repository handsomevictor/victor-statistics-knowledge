#!/usr/bin/env python3
"""推送后检查线上网站：首页和几个代表页能不能打开，公式、图、数值验证是否正常。

用法：python tools/check_live.py [course/某页.html …]
GitHub Pages 发布要几分钟，浏览器缓存最多 10 分钟；刚推送就查，看到的可能还是旧版。
"""
import sys

from playwright.sync_api import sync_playwright

BASE = "https://handsomevictor.github.io/victor-statistics-knowledge/"
PAGES = ["", "course/A11-linear-regression.html", "course/G14-capstone.html", "course/Z3-glossary.html"]
JS = """() => ({
  公式: document.querySelectorAll('.katex').length,
  公式错误: document.querySelectorAll('.katex-error').length,
  缺图: [...document.querySelectorAll('.sc-chart')].filter((c) => !c.querySelector('.main-svg')).length,
  验证未过: (SC.verifyResults || []).filter((v) => !v.pass).length,
})"""


def main():
    bad = 0
    with sync_playwright() as p:
        b = p.chromium.launch()
        for path in sys.argv[1:] or PAGES:
            pg, errors = b.new_page(viewport={"width": 1440, "height": 900}), []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 and "favicon" not in r.url else None)
            pg.goto(BASE + path, wait_until="load", timeout=90000)
            pg.wait_for_function("window.SC && SC.READY", timeout=90000)
            pg.wait_for_timeout(2500)
            r = pg.evaluate(JS)
            ok = not errors and not (r["公式错误"] or r["缺图"] or r["验证未过"])
            bad += not ok
            print("✓" if ok else "✗", path or "首页", r, errors or "")
            pg.close()
        b.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
