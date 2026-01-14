# Agnostic Document Understanding – Example Usage

This document demonstrates how to:
1. Run OCR + region extraction
2. Perform inference on a document image
3. Interpret model outputs

---

## 1. Setup environment

```bash
conda env create -f environment.yml
conda activate adu

Or with pip:

pip install -r requirements.txt

2. Download sample data
bash scripts/download_sample_data.sh


Directory structure after download:

data/sample/
├── images/
│   └── sample_doc.png
└── annotations/
    └── sample_doc.jsonl

3. OCR only
from PIL import Image
from adu.ocr.ocr import OCREngine

img = Image.open("data/sample/images/sample_doc.png")
ocr = OCREngine(engine="tesseract", tesseract_lang="eng")

regions = ocr.read_regions(img)
for r in regions[:5]:
    print(r)

4. Inference (trained or random weights)
python src/adu/infer.py \
  --config configs/default.yaml \
  --image data/sample/images/sample_doc.png


Output:

[0] bbox=[34, 52, 120, 28] pred=paragraph conf=92.3 text="Invoice No"
[1] bbox=[40, 120, 200, 35] pred=header conf=88.1 text="ACME Corporation"

5. Training (toy example)
python src/adu/train.py --config configs/default.yaml


Checkpoints will be saved to:

outputs/checkpoints/

Notes

This project focuses on layout-agnostic document understanding

OCR is treated as a pluggable preprocessing step

Visual + spatial embeddings are fused at the document level

For research usage, consider replacing OCR annotations with DocLayNet / RVL-CDIP.