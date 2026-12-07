"""Stack the saved vector panels. Run with uv run --with pymupdf python scripts/combine_direct_flag_figures.py."""

import re
from contextlib import ExitStack
from pathlib import Path

import pymupdf

FIGURES = Path(__file__).resolve().parents[1] / "data/results/direct_translation/analysis/follow_up"


def heading(page):
    spans = (
        span
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
    )
    return max(spans, key=lambda span: (span["size"], -span["origin"][1]))


def trim_footer(page, first_caption):
    matches = page.search_for(first_caption)
    if not matches:
        return
    footer_y = matches[0].y0
    last_label = max(word[3] for word in page.get_text("words") if word[3] < footer_y)
    footer = pymupdf.Rect(0, footer_y - 1, page.rect.width, page.rect.height)
    page.add_redact_annot(footer, fill=False)
    page.apply_redactions(images=0, graphics=0)
    page.set_cropbox(pymupdf.Rect(0, 0, page.rect.width, min(last_label + 6, footer.y0)))


def main():
    with ExitStack() as stack:
        panels = []
        for filename, first_caption in [
            ("trend_language_order.pdf", "Points show observed rates."),
            ("group_flag_rates.pdf", "Percentages weight each language equally."),
        ]:
            panel = stack.enter_context(pymupdf.open(FIGURES / filename))[0]
            trim_footer(panel, first_caption)
            panels.append(panel)
        trend = panels[0]
        for suffix in set(re.findall(r"\([+−-]\d+\.\d+ pp/step\)", trend.get_text())):
            for rect in trend.search_for(suffix):
                trend.add_redact_annot(rect, fill=False)
        trend.apply_redactions(images=0, graphics=0)
        width = max(panel.rect.width for panel in panels)
        scales = [width / panel.rect.width for panel in panels]
        titles = [heading(panel) for panel in panels]
        title_x = max(title["origin"][0] * scale for title, scale in zip(titles, scales))
        left = [title_x - title["origin"][0] * scale for title, scale in zip(titles, scales)]
        heights = [panel.rect.height * scale for panel, scale in zip(panels, scales)]
        margin, gap = 8, 16
        combined = stack.enter_context(pymupdf.open())
        page = combined.new_page(
            width=width + max(left) + 2 * margin, height=sum(heights) + gap + 2 * margin
        )
        y = margin
        for letter, panel, scale, title, offset, height in zip(
            ("A", "B"), panels, scales, titles, left, heights, strict=True
        ):
            x = margin + offset
            rect = pymupdf.Rect(x, y, x + width, y + height)
            page.show_pdf_page(rect, panel.parent, panel.number)
            page.insert_text(
                (margin + title_x - 24, y + title["origin"][1] * scale),
                letter,
                fontname="hebo",
                fontsize=16,
                color=(0.15, 0.21, 0.23),
            )
            y += height + gap
        combined.save(FIGURES / "combined_flag_rates.pdf", garbage=4, deflate=True)
        page.get_pixmap(dpi=300, alpha=False).save(FIGURES / "combined_flag_rates.png")


if __name__ == "__main__":
    main()
