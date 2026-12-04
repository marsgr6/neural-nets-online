"""Build the GitHub Pages site: an HTML version of every published notebook and Markdown page.

Run from the repository root after the notebooks have been executed:

    python tools/build_site.py

Output:
    html/<folder>/<name>.html   one page per notebook in week*/, labs/ and assignments/,
                                and per Markdown page in labs/
    html/solutions/<lab>_solutions.html
                                solved labs, from instructor/ (only the HTML is published)
    index.html                  course home page, built from README.md

Notebooks are converted as they are stored (with their outputs); nothing is executed.
Requires nbconvert and markdown.
"""

import html
import re
from pathlib import Path

import markdown
import nbformat
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "html"
REPO = "marsgr6/neural-nets-online"
SITE = f"https://{REPO.split('/')[0]}.github.io/{REPO.split('/')[1]}/"
GITHUB = f"https://github.com/{REPO}/blob/main/"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main/"
SOURCES = ["week1", "week2", "week3", "week4", "labs", "assignments"]
# Lab -> solved notebook. Solution pages are built only where the solved notebook exists locally.
SOLUTIONS = {"labs/star_origami_lab.ipynb": "instructor/star_origami_lab_SOLUTIONS.ipynb",
             "labs/leakage_lab.ipynb": "instructor/leakage_lab_SOLUTIONS.ipynb"}

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">\n'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Condensed:'
         'wght@600;700&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap">\n')

# Navigation bar placed at the top of every generated page
NAV_CSS = """
<style>
.nno-nav { font-family: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif; font-size: 14px;
  background: #16191f; color: #e8ebf0; padding: 10px 24px; display: flex; flex-wrap: wrap;
  gap: 6px 22px; align-items: center; position: sticky; top: 0; z-index: 100; }
.nno-nav .brand { font-family: "IBM Plex Sans Condensed", "Arial Narrow", Arial, sans-serif;
  font-weight: 700; text-transform: uppercase; letter-spacing: .03em; margin-right: auto; }
.nno-nav a { color: #9cc3f5; text-decoration: none; }
.nno-nav a:hover { text-decoration: underline; }
</style>
"""


def nav_bar(depth, links):
    # depth: folders between the page and the site root; links: [(label, href), ...]
    up = "../" * depth
    items = [f'<a class="brand" href="{up}index.html" style="color:#e8ebf0">Neural Networks Online</a>']
    if depth:
        items.append(f'<a href="{up}index.html">Course index</a>')
    items += [f'<a href="{href}">{html.escape(label)}</a>' for label, href in links]
    return f'<nav class="nno-nav">{"".join(items)}</nav>\n'


def notebook_title(nb, fallback):
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            m = re.search(r"^#\s+(.+)$", cell.source, re.M)
            if m:
                return re.sub(r"[*_`]", "", m.group(1)).strip()
    return fallback


def link_ipynb_to_html(text):
    # Relative links to notebooks or Markdown pages point to their HTML versions
    return re.sub(r'href="((?!https?:)[^"]+)\.(ipynb|md)"', r'href="\1.html"', text)


def notebook_page(nb, title, nav, exporter):
    body, _ = exporter.from_notebook_node(nb, resources={"metadata": {"name": title}})
    body = link_ipynb_to_html(body)            # before the navigation bar, whose links stay as they are
    body = body.replace("</head>", FONTS + NAV_CSS + "</head>", 1)
    return re.sub(r"(<body[^>]*>)", lambda m: m.group(1) + "\n" + nav, body, count=1)


def build_notebook(src, exporter):
    rel = src.relative_to(ROOT)
    nb = nbformat.read(src, as_version=4)
    nav = nav_bar(2, [("Open in Colab", COLAB + rel.as_posix()),
                      ("Download notebook", f"../../{rel.as_posix()}"),
                      ("View on GitHub", GITHUB + rel.as_posix())])
    body = notebook_page(nb, notebook_title(nb, src.stem), nav, exporter)
    dest = OUT / rel.with_suffix(".html")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(body, encoding="utf-8")
    return dest


def build_solution(lab, key, exporter):
    # Solved lab: only the HTML page is published; the solved notebook stays in instructor/ (git-ignored)
    nb = nbformat.read(ROOT / key, as_version=4)
    title = notebook_title(nb, lab.stem)
    if "solution" not in title.lower():
        title += " · Solutions"
    nav = nav_bar(2, [("Lab (student version)", f"../{lab.with_suffix('.html').as_posix()}"),
                      ("Open lab in Colab", COLAB + lab.as_posix())])
    nav += ('<div style="font-family: \'IBM Plex Sans\', Arial, sans-serif; background: #fbeee6; color: #7a3410; '
            'padding: 10px 24px; font-size: 15px;"><strong>Solutions.</strong> All TODOs solved and executed. '
            'Try the lab yourself before reading them.</div>\n')
    dest = OUT / "solutions" / f"{lab.stem}_solutions.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(notebook_page(nb, title, nav, exporter), encoding="utf-8")
    return dest


PAGE_CSS = """
<style>
:root { --bg: #f6f7f9; --paper: #fff; --fg: #16191f; --fg2: #4a515e; --line: #dde1e7;
  --accent: #2a6fc4; --code-bg: #eef1f5; }
@media (prefers-color-scheme: dark) { :root { --bg: #12151a; --paper: #191d24; --fg: #e8ebf0;
  --fg2: #b4bbc7; --line: #2c323c; --accent: #6ea8ef; --code-bg: #232933; color-scheme: dark; } }
body { margin: 0; background: var(--bg); color: var(--fg); font-family: "IBM Plex Sans", "Helvetica Neue",
  Arial, sans-serif; font-size: 16px; line-height: 1.6; }
main { max-width: 980px; margin: 0 auto; padding: 32px 24px 64px; }
h1, h2, h3 { font-family: "IBM Plex Sans Condensed", "Arial Narrow", Arial, sans-serif; line-height: 1.2; }
h1 { font-size: 40px; margin: 8px 0 16px; }
h2 { font-size: 26px; margin-top: 40px; padding-bottom: 6px; border-bottom: 1px solid var(--line); }
a { color: var(--accent); }
table { border-collapse: collapse; display: block; overflow-x: auto; margin: 12px 0 20px; font-size: 15px; background: var(--paper); }
th, td { border: 1px solid var(--line); padding: 7px 10px; vertical-align: top; text-align: left; }
th { background: var(--code-bg); }
code { font-family: "IBM Plex Mono", ui-monospace, Menlo, monospace; font-size: .9em; background: var(--code-bg);
  padding: 1px 4px; border-radius: 3px; }
pre { background: var(--code-bg); padding: 12px; overflow-x: auto; }
pre code { padding: 0; }
blockquote { margin: 12px 0; padding: 4px 16px; border-left: 3px solid var(--accent); color: var(--fg2); }
</style>
"""


def markdown_page(md_text, title, nav):
    body = link_ipynb_to_html(markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"]))
    return (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{html.escape(title)}</title>\n{FONTS}{NAV_CSS}{PAGE_CSS}</head>\n"
            f"<body>\n{nav}<main>\n{body}\n</main>\n</body>\n</html>\n")


def build_markdown(src):
    rel = src.relative_to(ROOT)
    text = src.read_text(encoding="utf-8")
    title = re.search(r"^#\s+(.+)$", text, re.M).group(1).strip()
    nav = nav_bar(2, [("Download Markdown", f"../../{rel.as_posix()}"),
                      ("View on GitHub", GITHUB + rel.as_posix())])
    page = markdown_page(text, title, nav)
    dest = OUT / rel.with_suffix(".html")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf-8")
    return dest


def build_index():
    # README.md links pages through their absolute site URL; the home page uses relative links
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = text.replace(f"({SITE})", "(index.html)").replace(SITE, "")
    nav = nav_bar(0, [("Companion manual", "manual/manual.html"),
                      ("GitHub repository", f"https://github.com/{REPO}")])
    # Links to notebooks and Markdown files in the repository go to GitHub
    text = re.sub(r"\]\(((?!https?:|html/|manual/|#)[^)]+\.(ipynb|md))\)",
                  lambda m: f"]({GITHUB}{m.group(1)})", text)
    page = markdown_page(text, "Neural Networks Online", nav)
    (ROOT / "index.html").write_text(page, encoding="utf-8")


def main():
    exporter = HTMLExporter(template_name="lab")
    exporter.exclude_input_prompt = False
    pages = []
    for folder in SOURCES:
        for src in sorted((ROOT / folder).glob("*.ipynb")):
            pages.append(build_notebook(src, exporter))
        for src in sorted((ROOT / folder).glob("*.md")):
            pages.append(build_markdown(src))
    for lab, key in SOLUTIONS.items():
        if (ROOT / key).exists():
            pages.append(build_solution(Path(lab), key, exporter))
        else:
            print(f"{key} not found: solution page for {lab} left as it is")
    build_index()
    (ROOT / ".nojekyll").touch()
    for p in pages:
        print(f"{p.relative_to(ROOT)}  ({p.stat().st_size / 1e6:.1f} MB)")
    print(f"index.html and {len(pages)} pages written")


if __name__ == "__main__":
    main()
