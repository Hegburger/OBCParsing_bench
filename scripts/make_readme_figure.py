"""Generate the README figure from the checked-in page images and annotations."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from benchmark.data_loader import load_gt_file

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "assets" / "annotated-pages.png"
COLORS = {
    "text": "#127452",
    "liding": "#6C37A1",
    "oracle": "#B94527",
    "picture": "#1662A3",
}
EXAMPLES = [
    ("jietu1", "01   Text with oracle bone glyphs"),
    ("jietu2", "02   Text with illustrations"),
]


def label(draw, position, text, size, fill="#183043"):
    draw.text(position, text, font=ImageFont.load_default(size=size), fill=fill)


def panel(image_id, title):
    record = load_gt_file(ROOT / "data" / "GT" / f"{image_id}_gt.json")
    with Image.open(record.image_path) as image:
        scale = min(544 / image.width, 540 / image.height)
        page = image.convert("RGB").resize(
            (round(image.width * scale), round(image.height * scale)),
            Image.Resampling.LANCZOS,
        )
    draw = ImageDraw.Draw(page)
    for region in record.regions:
        box = tuple(round(value * scale) for value in region.bbox)
        draw.rectangle(box, outline=COLORS[region.label], width=2 if region.label == "text" else 3)

    canvas = Image.new("RGB", (576, 602), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 575, 601), outline="#CED8DF")
    label(draw, (18, 14), title, 22)
    canvas.paste(page, ((canvas.width - page.width) // 2, 44 + (540 - page.height) // 2))
    return canvas


def main():
    figure = Image.new("RGB", (1216, 760), "#EEF3F6")
    draw = ImageDraw.Draw(figure)
    draw.rectangle((0, 0, 1215, 105), fill="#183043")
    label(draw, (24, 16), "OBCParsing Bench", 34, "white")
    label(draw, (25, 66), "Region annotations on two benchmark pages", 21, "#D3E0E9")
    for index, example in enumerate(EXAMPLES):
        figure.paste(panel(*example), (22 + 596 * index, 121))
    for index, (key, color) in enumerate(COLORS.items()):
        x = 25 + 146 * index
        draw.rounded_rectangle((x, 735, x + 16, 750), radius=3, fill=color)
        label(draw, (x + 24, 730), key, 19)
    figure.save(OUTPUT, optimize=True)


if __name__ == "__main__":
    main()
