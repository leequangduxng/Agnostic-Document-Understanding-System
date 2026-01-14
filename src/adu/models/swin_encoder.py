from typing import Tuple, List, Optional

import torch
import torch.nn as nn

# timm optional import (tốt nhất cài timm trong requirements)
try:
    import timm
except Exception:
    timm = None


class SwinEncoder(nn.Module):
    """
    Hierarchical Swin-based visual encoder.

    - Uses timm to load a Swin backbone (features_only=True).
    - Returns:
        * patch_feats: List[Tensor] of stage feature maps (B, C_i, H_i, W_i)
        * pooled: Tensor (B, out_dim) global pooled representation

    Args:
        model_name: timm model name, e.g. 'swin_small_patch4_window7_224'
        pretrained: whether to load pretrained weights (if available)
        out_dim: projection dimension for global pooled vector
    """

    def __init__(
        self,
        model_name: str = "swin_small_patch4_window7_224",
        pretrained: bool = True,
        out_dim: int = 256,
    ):
        super().__init__()
        if timm is None:
            raise ImportError(
                "timm is required for SwinEncoder. Install with `pip install timm`."
            )

        # create backbone that returns intermediate feature maps
        self.backbone = timm.create_model(model_name, pretrained=pretrained, features_only=True)

        # get last feature channels
        self._feature_info = self.backbone.feature_info  # list of dicts
        last_ch = self._feature_info[-1]["num_chs"]

        # projection of pooled features to out_dim
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(last_ch, out_dim)

        # optional per-stage linear to unify dims (useful if fusing multi-scale)
        self.stage_projs = nn.ModuleList()
        for info in self._feature_info:
            self.stage_projs.append(nn.Conv2d(info["num_chs"], out_dim, kernel_size=1))

    def forward(self, x: torch.Tensor, return_stages: bool = False) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Args:
            x: image tensor [B, 3, H, W]
            return_stages: if True, also return list of stage feature maps (projected to out_dim)

        Returns:
            pooled: [B, out_dim]
            stages (optional): list of tensors [B, out_dim, H_i, W_i] for each stage
        """
        # backbone returns list of stage feature maps
        feats = self.backbone(x)  # List[Tensor] each [B, C_i, H_i, W_i]
        last = feats[-1]

        pooled = self.pool(last).flatten(1)  # [B, C_last]
        pooled = self.proj(pooled)  # [B, out_dim]

        stages = None
        if return_stages:
            stages = []
            for f, p in zip(feats, self.stage_projs):
                stages.append(p(f))  # project to out_dim

        return pooled, stages
