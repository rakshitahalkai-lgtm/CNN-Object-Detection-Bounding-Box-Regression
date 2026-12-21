import csv
import random
from pathlib import Path
from PIL import Image, ImageDraw

IMAGE_SIZE = 128
COUNT = 900
ROOT = Path("data")
IMAGE_DIR = ROOT / "images"
CLASSES = ["circle", "square", "triangle"]

def create_one(index):
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (245, 247, 250))
    draw = ImageDraw.Draw(image)
    label = random.choice(CLASSES)
    size = random.randint(28, 58)
    cx = random.randint(size // 2 + 5, IMAGE_SIZE - size // 2 - 5)
    cy = random.randint(size // 2 + 5, IMAGE_SIZE - size // 2 - 5)
    color = tuple(random.randint(35, 220) for _ in range(3))
    x1, y1 = cx - size // 2, cy - size // 2
    x2, y2 = cx + size // 2, cy + size // 2

    if label == "circle":
        draw.ellipse((x1, y1, x2, y2), fill=color)
    elif label == "square":
        draw.rectangle((x1, y1, x2, y2), fill=color)
    else:
        draw.polygon([(cx, y1), (x1, y2), (x2, y2)], fill=color)

    filename = f"shape_{index:04d}.png"
    image.save(IMAGE_DIR / filename)
    return {
        "filename": filename,
        "label": label,
        "x_center": cx / IMAGE_SIZE,
        "y_center": cy / IMAGE_SIZE,
        "width": size / IMAGE_SIZE,
        "height": size / IMAGE_SIZE,
    }

def main():
    random.seed(42)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    rows = [create_one(i) for i in range(COUNT)]
    with (ROOT / "annotations.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created {COUNT} images and annotations in {ROOT.resolve()}")

if __name__ == "__main__":
    main()
