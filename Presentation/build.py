"""Build a standalone HTML deck (and optionally a PDF) from deck/.

    python Presentation/build.py          # writes StructRL_Slides.html
    python Presentation/build.py --pdf    # also prints StructRL_Slides.pdf with Chrome

The slide sources in deck/ mirror the claude.ai Slides artifact; edit them there
or here, then rebuild.
"""

import argparse
import functools
import http.server
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECK = HERE / "deck"
HTML_OUT = HERE / "StructRL_Slides.html"
PDF_OUT = HERE / "StructRL_Slides.pdf"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
{fonts}
<style>
html, body {{ margin:0; background:#2B2F36; }}
.deck {{ display:flex; flex-direction:column; align-items:center; gap:24px; padding:24px 0; }}
.frame {{ width:calc(1920px * var(--s, 0.5)); height:calc(1080px * var(--s, 0.5)); overflow:hidden; box-shadow:0 4px 24px rgba(0,0,0,.35); }}
.frame > section {{ width:1920px; height:1080px; box-sizing:border-box; position:relative; overflow:hidden; transform:scale(var(--s, 0.5)); transform-origin:0 0; }}
section aside {{ display:none; }}
.notes {{ width:calc(1920px * var(--s, 0.5)); box-sizing:border-box; font:15px/1.5 Inter, Arial, sans-serif; color:#D6DAE1; }}
.notes summary {{ cursor:pointer; color:#9FB4D3; }}
{css}
@media print {{
  @page {{ size:1920px 1080px; margin:0; }}
  html, body {{ background:none; }}
  .deck {{ display:block; padding:0; }}
  .frame {{ width:1920px; height:1080px; box-shadow:none; page-break-after:always; break-after:page; }}
  .frame > section {{ transform:none; }}
  .notes {{ display:none; }}
}}
</style>
</head>
<body>
<div class="deck">
{slides}
</div>
<script>
function fit() {{
  var s = Math.min((window.innerWidth - 48) / 1920, 1);
  document.documentElement.style.setProperty('--s', s);
}}
window.addEventListener('resize', fit); fit();
document.querySelectorAll('.frame > section').forEach(function (sec) {{
  var a = sec.querySelector('aside');
  if (!a) return;
  var d = document.createElement('details');
  d.className = 'notes';
  d.innerHTML = '<summary>Speaker notes</summary>';
  var p = document.createElement('p');
  p.textContent = a.textContent;
  d.appendChild(p);
  sec.parentNode.after(d);
}});
</script>
</body>
</html>
"""


def build_html() -> None:
    index = json.loads((DECK / "deck.json").read_text())
    css = (DECK / "deck.css").read_text()
    # Fonts are vendored in fonts/ so the HTML works offline and the PDF embeds them.
    fonts = '<link rel="stylesheet" href="fonts/fonts.css">'
    slides = "\n".join(
        f'<div class="frame">{(DECK / "slides" / f"{sid}.html").read_text().strip()}</div>'
        for sid in index["order"]
    )
    HTML_OUT.write_text(PAGE.format(title=index.get("title", "Slides"), fonts=fonts, css=css, slides=slides))
    print(f"wrote {HTML_OUT.relative_to(HERE.parent)}")


def build_pdf() -> None:
    chrome = next((c for c in CHROME_CANDIDATES if shutil.which(c) or Path(c).exists()), None)
    if chrome is None:
        sys.exit("Chrome/Chromium not found; open the HTML and print to PDF instead.")
    # Chrome refuses @font-face files over file://, so serve the folder over local HTTP.
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(QuietHandler, directory=str(HERE))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        PDF_OUT.unlink(missing_ok=True)
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--virtual-time-budget=10000",
                f"--print-to-pdf={PDF_OUT}",
                f"http://127.0.0.1:{server.server_port}/{HTML_OUT.name}",
            ],
            check=True,
            capture_output=True,
        )
    finally:
        server.shutdown()
    print(f"wrote {PDF_OUT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", action="store_true", help="also print a PDF with headless Chrome")
    args = parser.parse_args()
    build_html()
    if args.pdf:
        build_pdf()
