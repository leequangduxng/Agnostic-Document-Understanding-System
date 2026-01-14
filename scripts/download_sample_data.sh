#!/usr/bin/env bash
# ==========================================
# Create a tiny synthetic document dataset
# for sanity check and local testing
# ==========================================

set -e

echo "Creating sample dataset..."

# ----------------
# Directory layout
# ----------------
mkdir -p data/sample/images

# ----------------
# Generate synthetic document image + labels
# ----------------
python << 'EOF'
from PIL import Image, ImageDraw, ImageFont
import json
import os

# Image config
W, H = 800, 1000
img = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(img)

# Draw fake document content
draw.text((60, 60), "INVOICE", fill="black")
draw.text((60, 120), "Name: Alice", fill="black")
draw.text((60, 160), "Total: $120.00", fill="black")

img_path = "data/sample/images/doc1.png"
img.save(img_path)

# Annotation
sample = {
    "image_path": img_path,
    "width": W,
    "height": H,
    "regions": [
        {
            "id": 1,
            "bbox": [60, 60, 200, 40],
            "text": "INVOICE",
            "region_type": "header"
        },
        {
            "id": 2,
            "bbox": [60, 120, 300, 40],
            "text": "Name: Alice",
            "region_type": "key"
        },
        {
            "id": 3,
            "bbox": [60, 160, 300, 40],
            "text": "Total: $120.00",
            "region_type": "value"
        }
    ]
}

# Save train / val jsonl
os.makedirs("data/sample", exist_ok=True)

with open("data/sample/train.jsonl", "w", encoding="utf-8") as f:
    f.write(json.dumps(sample, ensure_ascii=False) + "\n")

with open("data/sample/val.jsonl", "w", encoding="utf-8") as f:
    f.write(json.dumps(sample, ensure_ascii=False) + "\n")

print("Sample data created:")
print("- Image:", img_path)
print("- Annotations: train.jsonl, val.jsonl")
EOF

echo "Done."
