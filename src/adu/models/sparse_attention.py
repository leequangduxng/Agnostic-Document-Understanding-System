from typing import Optional

import torch
import torch.nn as nn


class SparseSelfAttention(nn.Module):
    """
    SparseSelfAttention interface.

    - Current default implementation uses nn.MultiheadAttention (dense)
      but the module is written so you can swap in a sparse kernel later
      (Longformer, BigBird, Performer, FlashAttention variants, etc).

    Args:
        dim: embedding dimension
        num_heads: number of attention heads
        dropout: dropout in attention output
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, N, D]
            attn_mask: optional attention mask (N, N) or (B*N, N) depending on implementation
            key_padding_mask: optional [B, N] mask where True indicates padding positions

        Returns:
            out: [B, N, D]
        """
        # MultiheadAttention expects (B, N, D) with batch_first=True (we set it)
        # It accepts attn_mask as (N, N) or (B*num_heads, N, N) in some cases;
        # here we pass through whatever the caller provides.
        out, _ = self.attn(x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return out
