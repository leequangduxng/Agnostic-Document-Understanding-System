from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sparse_attention import SparseSelfAttention


class DocumentTransformer(nn.Module):
    """
    Document-level transformer that fuses:
      - region visual/text features (region_feats) [B, N, D]
      - normalized bounding boxes (bboxes_norm) [B, N, 4]
      - region type indices (region_types) [B, N]

    Outputs:
      - logits per-region [B, N, num_region_types]
      - pooled document vector [B, D] (mean pooling)
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        num_region_types: int = 10,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_region_types = num_region_types

        # Embeddings
        self.region_type_embed = nn.Embedding(num_region_types, hidden_dim)
        self.spatial_mlp = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # If text features are used, they should be projected to hidden_dim before passing in
        # region_feats is expected to be [B, N, hidden_dim]
        # Add a small input layer in case region_feats has different dim is left to caller.

        # Transformer blocks using SparseSelfAttention
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            block = nn.ModuleDict(
                {
                    "norm1": nn.LayerNorm(hidden_dim),
                    "attn": SparseSelfAttention(hidden_dim, num_heads, dropout),
                    "drop1": nn.Dropout(dropout),
                    "norm2": nn.LayerNorm(hidden_dim),
                    "ffn": nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim * 4),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim * 4, hidden_dim),
                        nn.Dropout(dropout),
                    ),
                }
            )
            self.layers.append(block)

        # Output heads
        self.classifier = nn.Linear(hidden_dim, num_region_types)  # per-region classification
        self.pool_proj = nn.Linear(hidden_dim, hidden_dim)  # pooled doc vector

    def forward(
        self,
        region_feats: torch.Tensor,
        bboxes_norm: torch.Tensor,
        region_types: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            region_feats: [B, N, D] (D == hidden_dim)
            bboxes_norm: [B, N, 4] normalized to [0,1]
            region_types: [B, N] int indices
            key_padding_mask: Optional[torch.Tensor] [B, N] True for padding positions

        Returns:
            dict with:
              - logits: [B, N, num_region_types]
              - doc_repr: [B, hidden_dim]
        """
        B, N, D = region_feats.shape
        assert D == self.hidden_dim, f"region_feats dim {D} != hidden_dim {self.hidden_dim}"

        # spatial + type embeddings
        spatial = self.spatial_mlp(bboxes_norm)  # [B,N,D]
        type_emb = self.region_type_embed(region_types)  # [B,N,D]

        # initial fused representation
        x = region_feats + spatial + type_emb  # [B,N,D]

        # Transformer blocks (residual)
        for layer in self.layers:
            normed = layer["norm1"](x)
            attn_out = layer["attn"](normed, key_padding_mask=key_padding_mask)
            x = x + layer["drop1"](attn_out)

            normed2 = layer["norm2"](x)
            ffn_out = layer["ffn"](normed2)
            x = x + ffn_out

        # logits per region (e.g., region-type classification / IE label)
        logits = self.classifier(x)  # [B,N,num_region_types]

        # pooled document representation (mean pooling excluding padding)
        if key_padding_mask is None:
            doc_repr = x.mean(dim=1)  # [B, D]
        else:
            # mask out padded positions
            mask = (~key_padding_mask).unsqueeze(-1).to(x.dtype)  # [B,N,1], 1 for valid
            summed = (x * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            doc_repr = summed / counts

        doc_repr = self.pool_proj(doc_repr)  # [B, D]

        return {"logits": logits, "doc_repr": doc_repr}
