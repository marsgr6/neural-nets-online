"""Converts the <pre class="mermaid"> blocks to static SVG with headless Chrome,
so the diagrams display in any browser without loading libraries."""
import os
import re
import subprocess
import tempfile

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BLOCK = re.compile(r'<pre class="mermaid">(.*?)</pre>', re.S)


def render(html, rotate=False):
    """Returns html with each Mermaid diagram replaced by its SVG.
    rotate=True swaps LR and TB (useful for portrait PDF pages); a diagram containing "%% keep" is not rotated."""
    sources = BLOCK.findall(html)
    if rotate:
        sources = [s if "%% keep" in s else
                   s.replace("flowchart LR", "flowchart @@").replace("flowchart TD", "flowchart LR")
                    .replace("flowchart @@", "flowchart TB") for s in sources]
    page = ['<!doctype html><html><head><meta charset="utf-8"></head><body>']
    page += [f'<pre class="mermaid" id="d{i}">{s}</pre>' for i, s in enumerate(sources)]
    page.append("""<script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
<script>
  mermaid.initialize({ startOnLoad: false, theme: "neutral", fontFamily: "Helvetica, Arial, sans-serif",
                       flowchart: { useMaxWidth: true, htmlLabels: false } });  // plain SVG text: does not inherit the page CSS
  mermaid.run({ querySelector: "pre.mermaid" });
</script></body></html>""")
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as fh:
        fh.write("\n".join(page))
        tmp = fh.name
    try:
        # a private profile avoids clashes with other Chrome instances; Chrome may exit non-zero
        # after printing the DOM (teardown watchdog on a busy machine), so the output is checked instead
        with tempfile.TemporaryDirectory() as profile:
            dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--virtual-time-budget=20000",
                                  f"--user-data-dir={profile}", "--dump-dom", "file://" + tmp],
                                 check=False, capture_output=True, timeout=240).stdout.decode("utf-8")
    finally:
        os.unlink(tmp)
    svgs = []
    for i in range(len(sources)):
        m = re.search(rf'<pre class="mermaid" id="d{i}"[^>]*>(<svg.*?</svg>)</pre>', dom, re.S)
        if not m:
            raise RuntimeError(f"Diagram {i} did not render (no connection to cdn.jsdelivr.net?)")
        svgs.append(m.group(1))
    it = iter(svgs)
    return BLOCK.sub(lambda _: f'<div class="mmd">{next(it)}</div>', html)
