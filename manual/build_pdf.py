"""Builds the PDF of the manual with headless Chrome.
Creates a print version (light theme, no sidebar, portrait-friendly diagrams) and prints it to PDF.
Usage:  python build_pdf.py   -> manual.pdf  (and manual_print.html)
"""
import os
import subprocess
import tempfile
from urllib.parse import quote

from build import NAME, inline_images, read_template
from diagrams import render

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

PRINT_HEAD = """<!doctype html>
<html lang="en" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
@page { size: A4; margin: 16mm 14mm 18mm; }
html { scroll-behavior: auto; }
body { padding: 0 !important; font-size: 10.5pt; line-height: 1.5; background: #fff !important; }
.shell { display: block !important; max-width: none !important; }
nav.toc, .inline-toc { display: none !important; }
main { padding: 0 !important; }
header.cover { padding-bottom: 20px; }
section.chap { break-before: page; border-top: 0; margin-top: 0; padding-top: 0; }
section.chap#workflow { break-before: auto; margin-top: 18px; }
figure, .call, .card, .diagram, .tbl, tr, pre { break-inside: avoid; }
h2, h3, h4 { break-after: avoid; }
figure img { min-width: 0 !important; }
figure.narrow img { max-width: 75%; }
.tbl, figure .plate, .diagram { overflow: visible !important; }
table { font-size: 8.8pt; }
th { white-space: normal; }
p, ul, ol.body { max-width: none; }
a { color: inherit; text-decoration: none; }
.diagram svg { max-width: 100% !important; max-height: 190mm; height: auto; }
.print-toc { break-after: page; }
.print-toc ol { columns: 2; font-size: 10.5pt; }
</style>
</head><body>
"""

PRINT_TAIL = "\n</body></html>\n"

html = read_template()
# printable table of contents right after the cover
toc = html[html.index('<details class="inline-toc">'):html.index("</details>") + len("</details>")]
items = toc[toc.index("<ol"):toc.index("</ol>") + 5]
html = html.replace("</header>", '</header>\n<div class="print-toc"><h3>Contents</h3>' + items + "</div>", 1)
# on a portrait page, wide horizontal diagrams become tiny: rotate them before rendering
html = render(inline_images(html), rotate=True)
out = os.path.join(HERE, f"{NAME}_print.html")
open(out, "w", encoding="utf-8").write(PRINT_HEAD + html + PRINT_TAIL)

pdf = os.path.join(HERE, f"{NAME}.pdf")
if os.path.exists(pdf):
    os.remove(pdf)
# private profile: no clash with other Chrome instances. Chrome can exit non-zero after writing the PDF
# (teardown watchdog on a busy machine), so success is judged by the file itself.
with tempfile.TemporaryDirectory() as profile:
    r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=20000", "--run-all-compositor-stages-before-draw",
                        f"--user-data-dir={profile}", f"--print-to-pdf={pdf}", "file://" + quote(out)],
                       check=False, capture_output=True, timeout=300)
if not os.path.exists(pdf) or os.path.getsize(pdf) == 0:
    raise RuntimeError("Chrome did not write the PDF:\n" + r.stderr.decode("utf-8", "replace")[-2000:])
print("ok", pdf, f"{os.path.getsize(pdf) / 1e6:.1f} MB")
