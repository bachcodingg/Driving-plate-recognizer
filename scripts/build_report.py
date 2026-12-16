"""Render reports/report.md to reports/report.pdf (Markdown -> HTML -> PDF with headless Chrome or Edge).

    pip install markdown
    python scripts/build_report.py [--browser "C:/Program Files/Google/Chrome/Application/chrome.exe"]

No LaTeX or pandoc needed. Images are referenced relative to reports/, as in the Markdown.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
BROWSERS = [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser", "msedge",
]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", "Noto Sans", "Noto Sans SC", "Microsoft YaHei", Arial, sans-serif;
       font-size: 10pt; line-height: 1.42; color: #111; }
h1 { font-size: 17pt; margin: 0 0 2pt; }
.subtitle { font-size: 11pt; color: #444; margin: 0 0 10pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 11pt 0 4pt; }
p, li { text-align: justify; }
table { border-collapse: collapse; margin: 6pt 0 9pt; font-size: 8.8pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { background: #f0f0f0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.6pt; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f4f4f4; padding: 6pt; font-size: 7.6pt; overflow: hidden; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
figure, p > img { page-break-inside: avoid; }
img { max-width: 100%; max-height: 85mm; width: auto; display: block; margin: 6pt auto 2pt; }
.caption { font-size: 8.6pt; color: #444; text-align: center; margin: 0 0 9pt; }
"""


def to_html(md_text: str) -> str:
    title, subtitle = "Report", ""
    m = re.match(r"^---\n(.*?)\n---\n", md_text, re.S)
    if m:
        for line in m.group(1).splitlines():
            k, _, v = line.partition(":")
            v = v.strip().strip('"')
            title = v if k.strip() == "title" else title
            subtitle = v if k.strip() == "subtitle" else subtitle
        md_text = md_text[m.end():]
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    # image alt text becomes a caption under the figure
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>',
                  r'<p><img alt="\1" src="\2"></p><p class="caption">\1</p>', body)
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style></head>"
            f"<body><h1>{title}</h1><p class='subtitle'>{subtitle}</p>{body}</body></html>")


def find_browser(given: str | None) -> str:
    for b in ([given] if given else []) + BROWSERS:
        if b and (Path(b).exists() or shutil.which(b)):
            return b
    raise SystemExit("no Chrome/Edge found; pass --browser")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(REPORTS / "report.md"))
    ap.add_argument("--out", default=str(REPORTS / "report.pdf"))
    ap.add_argument("--browser", default=None)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    html = src.with_suffix(".html")
    html.write_text(to_html(src.read_text(encoding="utf-8")), encoding="utf-8")
    subprocess.run([find_browser(args.browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out.resolve()}", html.resolve().as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    html.unlink()
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
