from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "social-preview.png"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


image = Image.new("RGB", (1200, 630), "#f3f6fb")
draw = ImageDraw.Draw(image)

# Navy-to-blue header.
for x in range(1200):
    mix = x / 1199
    start, end = (15, 31, 61), (36, 79, 132)
    color = tuple(round(a + (b - a) * mix) for a, b in zip(start, end))
    draw.line((x, 0, x, 355), fill=color)

draw.text((70, 56), "PORTFOLIO PROJECT  ·  SYNTHETIC DATA", font=font(20, True), fill="#5eead4")
draw.text((70, 112), "Corporate Customer", font=font(59, True), fill="white")
draw.text((70, 181), "Segmentation", font=font(59, True), fill="white")
draw.text((72, 270), "K-means clustering translated into actionable business segments", font=font(22), fill="#dbeafe")

draw.rounded_rectangle((860, 70, 1130, 267), radius=22, fill="#173861", outline="#5b83ad", width=2)
draw.text((900, 103), "MODEL QUALITY", font=font(17, True), fill="#5eead4")
draw.text((900, 143), "0.642", font=font(52, True), fill="white")
draw.text((900, 213), "Silhouette score", font=font(18), fill="#dbeafe")

cards = [
    (70, "12,000", "Synthetic customers", "#2563eb"),
    (345, "8", "Active clusters", "#14b8a6"),
    (620, "5", "Product dimensions", "#f59e0b"),
    (895, "100%", "Privacy-safe data", "#2563eb"),
]
for x, value, label, accent in cards:
    draw.rounded_rectangle((x, 395, x + 235, 535), radius=18, fill="white", outline="#dbe4f0", width=2)
    draw.rounded_rectangle((x, 395, x + 9, 535), radius=5, fill=accent)
    draw.text((x + 28, 422), value, font=font(34, True), fill="#0f1f3d")
    draw.text((x + 28, 477), label, font=font(17), fill="#64748b")

draw.text((70, 576), "Hossein Effati  ·  Data & Business Intelligence Analyst", font=font(21, True), fill="#172033")
image.save(OUT, optimize=True)
print(OUT)
