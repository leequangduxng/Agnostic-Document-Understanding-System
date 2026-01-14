"""
Inference script for ADU.

- Loads checkpoint (swin + transformer)
- Uses OCR engine to detect regions (if dataset annotation not provided)
- Crops region images -> swin -> transformer -> per-region logits
- Prints top predicted region type per region
"""

import argparse
import os
from typing import List
from PIL import Image
import torch
import torchvision.transforms as T

from adu.utils.config import load_config
from adu.utils.logging import setup_logger
from adu.ocr.ocr import OCREngine, OCRRegion
from adu.models.swin_encoder import SwinEncoder
from adu.models.document_transformer import DocumentTransformer

# small crop transform
crop_transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def load_checkpoint(ckpt_path: str, device: str = "cpu"):
    data = torch.load(ckpt_path, map_location=device)
    return data


def infer_image(
    image_path: str,
    cfg,
    ckpt_path: str = None,
    ocr_engine: str = "tesseract",
    device: str = "cpu",
) -> List[dict]:
    logger = setup_logger("adu.infer", log_dir=getattr(cfg.logging, "log_dir", None))
    logger.info(f"Infer image: {image_path} on device {device}")

    # build models
    hidden_dim = cfg.model.hidden_dim
    swin = SwinEncoder(model_name=cfg.model.visual_encoder.model_name, pretrained=False, out_dim=hidden_dim).to(device)
    transformer = DocumentTransformer(
        hidden_dim=hidden_dim,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        num_region_types=len(cfg.data.region_types),
        dropout=cfg.model.dropout,
    ).to(device)

    if ckpt_path:
        ckpt = load_checkpoint(ckpt_path, device=device)
        if "swin_state" in ckpt:
            swin.load_state_dict(ckpt["swin_state"], strict=False)
        if "transformer_state" in ckpt:
            transformer.load_state_dict(ckpt["transformer_state"], strict=False)
        logger.info(f"Loaded checkpoint: {ckpt_path}")

    # OCR
    ocr = OCREngine(engine=ocr_engine, tesseract_lang=getattr(cfg.ocr, "language", "eng"))
    pil = Image.open(image_path).convert("RGB")
    ocr_regions: List[OCRRegion] = ocr.read_regions(pil, min_confidence=0.0)

    if len(ocr_regions) == 0:
        logger.warning("No OCR regions found; attempting a single region covering full image.")
        W, H = pil.size
        ocr_regions = [OCRRegion(text="", bbox=[0, 0, W, H], conf=-1.0)]

    # prepare tensors
    region_feats = []
    bboxes_norm = []
    for r in ocr_regions:
        x, y, w, h = r.bbox
        x, y, w, h = int(x), int(y), int(w), int(h)
        x2, y2 = x + w, y + h
        try:
            crop = pil.crop((x, y, x2, y2)).convert("RGB")
        except Exception:
            crop = pil.convert("RGB")
        crop_t = crop_transform(crop).unsqueeze(0).to(device)
        with torch.no_grad():
            pooled, _ = swin(crop_t, return_stages=False)
        region_feats.append(pooled.squeeze(0))
        W, H = pil.size
        bboxes_norm.append([x / W, y / H, w / W, h / H])

    region_feats = torch.stack(region_feats).unsqueeze(0).to(device)  # [1, N, D]
    bboxes_norm = torch.tensor(bboxes_norm, dtype=torch.float32).unsqueeze(0).to(device)  # [1, N, 4]

    # dummy region types (zeros), since we don't have gold region types at inference
    region_types = torch.zeros(region_feats.size(1), dtype=torch.long).unsqueeze(0).to(device)  # [1, N]

    transformer.eval()
    with torch.no_grad():
        out = transformer(region_feats, bboxes_norm, region_types)
        logits = out["logits"]  # [1, N, C]
        preds = logits.argmax(dim=-1).squeeze(0).cpu().tolist()  # [N]

    # map ids back to region type names
    id2type = {i: t for i, t in enumerate(cfg.data.region_types)}

    results = []
    for r, pid in zip(ocr_regions, preds):
        results.append(
            {
                "bbox": r.bbox,
                "ocr_text": r.text,
                "pred_region_type_id": int(pid),
                "pred_region_type": id2type.get(int(pid), "unknown"),
                "conf": float(r.conf),
            }
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--ocr-engine", type=str, default="tesseract")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = infer_image(args.image, cfg, ckpt_path=args.ckpt, ocr_engine=args.ocr_engine, device=args.device)
    for i, r in enumerate(res):
        print(f"[{i}] bbox={r['bbox']} pred={r['pred_region_type']} conf={r['conf']:.2f} text=\"{r['ocr_text']}\"")
