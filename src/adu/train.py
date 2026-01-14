"""
Training entrypoint for ADU (minimal working loop).

Features:
- Loads config YAML
- Builds dataset + dataloader (uses DocumentDataset)
- Uses SwinEncoder to extract per-region visual features (by cropping)
- Feeds region features into DocumentTransformer
- Minimal cross-entropy loss on region types
- Checkpointing & simple logging
"""

import os
import argparse
from typing import List, Tuple, Dict
from PIL import Image
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torchvision.transforms as T

from adu.utils.config import load_config
from adu.utils.logging import setup_logger
from adu.data.dataset import DocumentDataset
from adu.data.transforms import NormalizeImage, ClampRegions, Compose
from adu.models.swin_encoder import SwinEncoder
from adu.models.document_transformer import DocumentTransformer

# -------------------------
# Helpers
# -------------------------
def build_region_crop_transform(size: int = 224) -> T.Compose:
    return T.Compose(
        [
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def collate_samples(batch: List[Dict], cfg) -> Dict:
    """
    Convert list of samples into batched structure.
    Each sample:
      { 'image': PIL, 'width': W, 'height': H, 'regions': [ {id, bbox, text, region_type, bbox_norm?}, ... ] }
    We will not convert images here; training loop will crop each region and encode.

    Return dict with:
      samples: original list
    """
    return {"samples": batch}


def map_region_type_to_id(region_types: List[str]) -> Dict[str, int]:
    return {t: i for i, t in enumerate(region_types)}


# -------------------------
# Training loop
# -------------------------
def main(config_path: str):
    cfg = load_config(config_path)
    log_dir = getattr(cfg.logging, "log_dir", "outputs/logs")
    setup_logger("adu.train", log_dir=log_dir)
    logger = setup_logger("adu.train")

    device = "cuda" if (getattr(cfg.train, "device", "auto") == "auto" and torch.cuda.is_available()) or getattr(cfg.train, "device", None) == "cuda" else "cpu"
    logger.info(f"Using device: {device}")

    # dataset + transforms
    transforms = Compose([ClampRegions(), NormalizeImage()])
    ds_train = DocumentDataset(jsonl_path=cfg.data.train_file, image_root=cfg.data.image_root, transforms=transforms)
    ds_val = DocumentDataset(jsonl_path=cfg.data.val_file, image_root=cfg.data.image_root, transforms=transforms)

    train_loader = DataLoader(ds_train, batch_size=1, shuffle=True, collate_fn=lambda x: collate_samples(x, cfg), num_workers=0)
    val_loader = DataLoader(ds_val, batch_size=1, shuffle=False, collate_fn=lambda x: collate_samples(x, cfg), num_workers=0)

    # models
    hidden_dim = cfg.model.hidden_dim
    swin = SwinEncoder(model_name=cfg.model.visual_encoder.model_name, pretrained=bool(cfg.model.visual_encoder.pretrained), out_dim=hidden_dim).to(device)
    transformer = DocumentTransformer(
        hidden_dim=hidden_dim,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        num_region_types=len(cfg.data.region_types),
        dropout=cfg.model.dropout,
    ).to(device)

    params = list(swin.parameters()) + list(transformer.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    # transforms for cropping regions
    crop_transform = build_region_crop_transform(size=224)

    # region type mapping
    type2id = map_region_type_to_id(cfg.data.region_types)

    best_val_loss = float("inf")
    checkpoint_dir = getattr(cfg.logging, "checkpoint_dir", "outputs/checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(int(cfg.train.epochs)):
        swin.train()
        transformer.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Train Epoch {epoch}", leave=False)
        for batch in pbar:
            samples = batch["samples"]  # list of 1 sample(s) because batch_size=1 used here
            # We'll process each sample individually to create region_feats padded to max_regions
            region_feats_list = []
            bboxes_norm_list = []
            region_type_ids_list = []
            max_regions = int(getattr(cfg.data, "max_regions", 128))

            for sample in samples:
                img: Image.Image = sample["image"]
                W = sample.get("width")
                H = sample.get("height")
                regions = sample.get("regions", [])

                per_region_feats = []
                per_bboxes_norm = []
                per_region_type_ids = []

                for r in regions[:max_regions]:
                    # bbox absolute xywh
                    x, y, w, h = r["bbox"]
                    # safe int conversion and clamping
                    x, y, w, h = int(x), int(y), int(w), int(h)
                    x2, y2 = x + w, y + h
                    # crop region (with safety)
                    try:
                        crop = img.crop((x, y, x2, y2)).convert("RGB")
                    except Exception:
                        crop = img.convert("RGB")

                    crop_t = crop_transform(crop).unsqueeze(0).to(device)  # [1,3,224,224]
                    with torch.no_grad():
                        pooled, _ = swin(crop_t, return_stages=False)  # [1, hidden_dim]
                    per_region_feats.append(pooled.squeeze(0).cpu())

                    # normalized bbox
                    if W and H:
                        bbox_norm = [x / W, y / H, w / W, h / H]
                    else:
                        # fallback use absolute scaled by 1/1000
                        bbox_norm = [x / 1000.0, y / 1000.0, w / 1000.0, h / 1000.0]
                    per_bboxes_norm.append(bbox_norm)

                    # region type id
                    rt = r.get("region_type", cfg.data.region_types[0])
                    rt_id = type2id.get(rt, 0)
                    per_region_type_ids.append(rt_id)

                # padding to max_regions
                n = len(per_region_feats)
                if n == 0:
                    # create a dummy region to avoid empty tensors
                    per_region_feats = [torch.zeros(hidden_dim)]
                    per_bboxes_norm = [[0.0, 0.0, 1.0, 1.0]]
                    per_region_type_ids = [0]
                    n = 1

                if n < max_regions:
                    pad_n = max_regions - n
                    per_region_feats.extend([torch.zeros(hidden_dim) for _ in range(pad_n)])
                    per_bboxes_norm.extend([[0.0, 0.0, 0.0, 0.0] for _ in range(pad_n)])
                    per_region_type_ids.extend([ -100 for _ in range(pad_n)])  # -100 will be ignored in loss

                region_feats_list.append(torch.stack(per_region_feats))  # [max_regions, D]
                bboxes_norm_list.append(torch.tensor(per_bboxes_norm, dtype=torch.float32))
                region_type_ids_list.append(torch.tensor(per_region_type_ids, dtype=torch.long))

            # stack batch
            region_feats = torch.stack(region_feats_list).to(device)  # [B, max_regions, D]
            bboxes_norm = torch.stack(bboxes_norm_list).to(device)  # [B, max_regions, 4]
            region_type_ids = torch.stack(region_type_ids_list).to(device)  # [B, max_regions]

            # forward
            preds = transformer(region_feats, bboxes_norm, region_type_ids)  # dict
            logits = preds["logits"]  # [B, N, num_region_types]

            # compute loss: need target ids (use region_type_ids but with -100 masked)
            targets = region_type_ids.clone()
            # Replace -100 with ignore_index in loss; criterion configured with ignore_index=-100
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

        avg_train_loss = total_loss / max(1, len(train_loader))
        logger.info(f"Epoch {epoch} train loss: {avg_train_loss:.4f}")

        # validation (simple)
        swin.eval()
        transformer.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                samples = batch["samples"]
                region_feats_list = []
                bboxes_norm_list = []
                region_type_ids_list = []
                for sample in samples:
                    img: Image.Image = sample["image"]
                    W = sample.get("width")
                    H = sample.get("height")
                    regions = sample.get("regions", [])

                    per_region_feats = []
                    per_bboxes_norm = []
                    per_region_type_ids = []

                    for r in regions[:max_regions]:
                        x, y, w, h = r["bbox"]
                        x, y, w, h = int(x), int(y), int(w), int(h)
                        x2, y2 = x + w, y + h
                        try:
                            crop = img.crop((x, y, x2, y2)).convert("RGB")
                        except Exception:
                            crop = img.convert("RGB")
                        crop_t = crop_transform(crop).unsqueeze(0).to(device)
                        pooled, _ = swin(crop_t, return_stages=False)
                        per_region_feats.append(pooled.squeeze(0).cpu())

                        if W and H:
                            bbox_norm = [x / W, y / H, w / W, h / H]
                        else:
                            bbox_norm = [x / 1000.0, y / 1000.0, w / 1000.0, h / 1000.0]
                        per_bboxes_norm.append(bbox_norm)

                        rt = r.get("region_type", cfg.data.region_types[0])
                        rt_id = type2id.get(rt, 0)
                        per_region_type_ids.append(rt_id)

                    if len(per_region_feats) == 0:
                        per_region_feats = [torch.zeros(hidden_dim)]
                        per_bboxes_norm = [[0.0, 0.0, 1.0, 1.0]]
                        per_region_type_ids = [0]

                    if len(per_region_feats) < max_regions:
                        pad_n = max_regions - len(per_region_feats)
                        per_region_feats.extend([torch.zeros(hidden_dim) for _ in range(pad_n)])
                        per_bboxes_norm.extend([[0.0, 0.0, 0.0, 0.0] for _ in range(pad_n)])
                        per_region_type_ids.extend([ -100 for _ in range(pad_n)])

                    region_feats_list.append(torch.stack(per_region_feats))
                    bboxes_norm_list.append(torch.tensor(per_bboxes_norm, dtype=torch.float32))
                    region_type_ids_list.append(torch.tensor(per_region_type_ids, dtype=torch.long))

                region_feats = torch.stack(region_feats_list).to(device)
                bboxes_norm = torch.stack(bboxes_norm_list).to(device)
                region_type_ids = torch.stack(region_type_ids_list).to(device)

                preds = transformer(region_feats, bboxes_norm, region_type_ids)
                logits = preds["logits"]
                targets = region_type_ids.clone()
                loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
                val_loss += loss.item()

        avg_val_loss = val_loss / max(1, len(val_loader))
        logger.info(f"Epoch {epoch} val loss: {avg_val_loss:.4f}")

        # checkpoint if improved
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            ckpt_path = os.path.join(checkpoint_dir, f"best_epoch_{epoch}_val_{avg_val_loss:.4f}.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "swin_state": swin.state_dict(),
                    "transformer_state": transformer.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "cfg": cfg.to_dict() if hasattr(cfg, "to_dict") else None,
                },
                ckpt_path,
            )
            logger.info(f"Saved checkpoint: {ckpt_path}")

    logger.info("Training completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    args = parser.parse_args()
    main(args.config)
