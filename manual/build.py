"""Builds the single-file manual: inlines the figures (img/*.png) as data URIs and renders the
Mermaid diagrams to static SVG, so manual.html works in any browser without extra files.
Usage:  python build.py        -> manual.html  (from template.html and img/)"""
import base64
import os
import re

from diagrams import render

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE, IMG_DIR, NAME = "template.html", "img", "manual"


def inline_images(html, img_dir=IMG_DIR):
    def inline(m):
        with open(os.path.join(HERE, img_dir, m.group(1) + ".png"), "rb") as fh:
            return "data:image/png;base64," + base64.b64encode(fh.read()).decode()
    return re.sub(r"\{\{img:([a-z0-9_]+)\}\}", inline, html)


def read_template():
    return open(os.path.join(HERE, TEMPLATE), encoding="utf-8").read()


if __name__ == "__main__":
    out = render(inline_images(read_template()))
    open(os.path.join(HERE, f"{NAME}.html"), "w", encoding="utf-8").write(out)
    print(f"{NAME}.html: {len(out) / 1e6:.1f} MB")
