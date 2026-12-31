"""Bundle dashboard assets and metrics for offline use."""

from .data import ROOT


def main():
    site = ROOT / "docs"
    html = (site / "index.html").read_text(encoding="utf8")
    css = (site / "style.css").read_text(encoding="utf8")
    js = (site / "app.js").read_text(encoding="utf8")
    report = (site / "report.json").read_text(encoding="utf8")
    start, sep, _ = js.partition('fetch("report.json")')
    link = '<link rel="stylesheet" href="style.css" />'
    tag = '<script src="app.js"></script>'
    if not sep or tag not in html or link not in html:
        raise ValueError("Dashboard entry points changed. Update the exporter.")
    html = html.replace(link, f"<style>{css}</style>").replace(
        tag, f"<script>{start}setup({report})</script>"
    )
    (ROOT / "Attrition_Lab.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    main()
