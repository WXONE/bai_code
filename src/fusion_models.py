"""Lightweight fusion models for aligned visual and handcrafted tokens."""
import torch
import torch.nn as nn


class DeepOnlyClassifier(nn.Module):
    """Trainable linear probe over mean-pooled frozen visual tokens."""

    def __init__(self, visual_dim: int, num_classes: int, dropout: float = 0.25):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Dropout(dropout),
            nn.Linear(visual_dim, num_classes),
        )

    def forward(self, visual, handcrafted=None):
        return self.head(visual.mean(dim=1))


class GlobalConcatClassifier(nn.Module):
    """Neural counterpart of static global deep/handcrafted concatenation."""

    def __init__(
        self,
        visual_dim: int,
        handcrafted_dim: int,
        num_classes: int,
        model_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.visual_proj = nn.Linear(visual_dim, model_dim)
        self.handcrafted_proj = nn.Sequential(
            nn.LayerNorm(handcrafted_dim),
            nn.Linear(handcrafted_dim, model_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(model_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, num_classes),
        )

    def forward(self, visual, handcrafted):
        visual = self.visual_proj(visual).mean(dim=1)
        handcrafted = self.handcrafted_proj(handcrafted).mean(dim=1)
        return self.head(torch.cat([visual, handcrafted], dim=-1))


class StructureGuidedGating(nn.Module):
    """Stage 1: handcrafted tokens gate aligned frozen visual tokens."""

    def __init__(
        self,
        visual_dim: int,
        handcrafted_dim: int,
        num_classes: int,
        model_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.visual_proj = nn.Linear(visual_dim, model_dim)
        self.handcrafted_proj = nn.Sequential(
            nn.LayerNorm(handcrafted_dim),
            nn.Linear(handcrafted_dim, model_dim),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.LayerNorm(model_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(model_dim, num_classes),
        )

    def forward(self, visual, handcrafted):
        visual = self.visual_proj(visual)
        structure = self.handcrafted_proj(handcrafted)
        gate = self.gate(structure)
        fused = self.fusion_norm(visual * (1.0 + gate) + structure)
        return self.head(fused.mean(dim=1))


class LocalCrossAttention(nn.Module):
    """Stage 2: visual queries attend to aligned structural-textural tokens."""

    def __init__(
        self,
        visual_dim: int,
        handcrafted_dim: int,
        num_classes: int,
        model_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.25,
        token_count: int = 64,
    ):
        super().__init__()
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        self.visual_proj = nn.Linear(visual_dim, model_dim)
        self.handcrafted_proj = nn.Sequential(
            nn.LayerNorm(handcrafted_dim),
            nn.Linear(handcrafted_dim, model_dim),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, token_count, model_dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            model_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, model_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, model_dim),
        )
        self.norm2 = nn.LayerNorm(model_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(model_dim, num_classes),
        )

    def forward(self, visual, handcrafted, return_attention: bool = False):
        if visual.shape[1] > self.position.shape[1]:
            raise ValueError("Input has more tokens than the configured positional embedding")
        position = self.position[:, :visual.shape[1]]
        query = self.visual_proj(visual) + position
        structure = self.handcrafted_proj(handcrafted) + position
        attended, weights = self.cross_attention(
            query=query,
            key=structure,
            value=structure,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        fused = self.norm1(query + attended)
        fused = self.norm2(fused + self.ffn(fused))
        logits = self.head(fused.mean(dim=1))
        if return_attention:
            return logits, weights
        return logits


def build_model(
    name,
    visual_dim,
    handcrafted_dim,
    num_classes,
    model_dim,
    heads,
    dropout,
    token_count=64,
):
    if name == "deep_only":
        return DeepOnlyClassifier(visual_dim, num_classes, dropout)
    if name == "global_concat":
        return GlobalConcatClassifier(
            visual_dim, handcrafted_dim, num_classes, model_dim, dropout
        )
    if name == "gated":
        return StructureGuidedGating(
            visual_dim, handcrafted_dim, num_classes, model_dim, dropout
        )
    if name == "cross_attention":
        return LocalCrossAttention(
            visual_dim,
            handcrafted_dim,
            num_classes,
            model_dim,
            heads,
            dropout,
            token_count,
        )
    raise ValueError(f"Unknown model: {name}")
