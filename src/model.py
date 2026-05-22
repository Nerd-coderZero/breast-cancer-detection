"""
Hybrid CNN-Transformer architecture for histopathology image classification.

Architecture overview:
    EfficientNet-B3 (features_only) --> spatial feature maps
    --> 1x1 Conv projection to transformer_dim
    --> flatten HxW to sequence of patch tokens
    --> prepend learnable CLS token
    --> learnable positional embeddings (bilinear-interpolated to seq length)
    --> TransformerEncoder stack
    --> LayerNorm --> CLS token --> Linear classifier
"""

import math
import torch
import torch.nn as nn
import timm


class TransformerEncoder(nn.Module):
    """
    Single pre-norm Transformer encoder block.

    Pre-norm formulation (LayerNorm before attention/MLP) is more stable
    during fine-tuning than the original post-norm used in the ViT paper.
    """

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        """
        Args:
            dim: Token embedding dimension. Must be divisible by heads.
            heads: Number of attention heads.
            mlp_ratio: Hidden dim of the feed-forward MLP as a multiple of dim.
            dropout: Dropout applied after attention and after the MLP projection.
        """
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) — batch of token sequences.
        Returns:
            (B, N, D) — same shape, attention + MLP applied with residuals.
        """
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + self.drop1(attn_out)

        x = x + self.mlp(self.norm2(x))
        return x


class HybridCNNTransformer(nn.Module):
    """
    Hybrid CNN-Transformer for binary histopathology classification (benign / malignant).

    CNN stage: EfficientNet-B3 run in features_only mode extracts spatial feature
    maps from the last stage (shape [B, 384, H/32, W/32] for a 224x224 input).
    A 1x1 convolution projects channels to transformer_dim.

    Transformer stage: the projected feature map is flattened into a sequence
    of patch tokens. A learnable CLS token is prepended. Learnable positional
    embeddings are added, then the sequence is processed by a stack of
    TransformerEncoder blocks. The CLS token output is taken as the global
    image representation and passed through a two-layer classifier head.
    """

    def __init__(
        self,
        num_classes: int = 2,
        transformer_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        pretrained: bool = True,
    ):
        """
        Args:
            num_classes: Output classes (2 for benign/malignant).
            transformer_dim: Projection dimension for all transformer layers.
            num_heads: Attention heads per TransformerEncoder block.
            num_layers: Number of stacked TransformerEncoder blocks.
            mlp_ratio: MLP hidden dim multiplier inside each encoder block.
            dropout: Dropout rate used throughout the transformer.
            pretrained: Load ImageNet pretrained weights for EfficientNet-B3.
        """
        super().__init__()

        # CNN backbone — features_only returns a list of stage outputs;
        # we use the final stage only (index -1).
        self.backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=pretrained,
            features_only=True,
        )
        # EfficientNet-B3 last-stage channels: 384
        backbone_channels = self.backbone.feature_info[-1]["num_chs"]

        # Project CNN channels to transformer embedding dimension
        self.proj = nn.Conv2d(backbone_channels, transformer_dim, kernel_size=1, bias=False)
        self.proj_norm = nn.BatchNorm2d(transformer_dim)

        # Learnable CLS token (1, 1, D)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, transformer_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Positional embedding for (max_seq_len + 1) positions including CLS.
        # Sized for 7x7 spatial grid (49 patches) + 1 CLS = 50 tokens.
        # Bilinear interpolation handles different input resolutions at runtime.
        self.max_seq_len = 49
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.max_seq_len + 1, transformer_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer encoder stack
        self.transformer = nn.Sequential(
            *[
                TransformerEncoder(
                    dim=transformer_dim,
                    heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(transformer_dim)

        # Two-layer classifier head with bottleneck
        self.head = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(transformer_dim // 2, num_classes),
        )

    def _interpolate_pos_embed(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        Bilinear-interpolate positional embeddings to match the actual patch grid.

        Separates the CLS position from the spatial positions, resizes the
        spatial grid, then recombines. Allows the model to handle input
        resolutions other than the default 224x224 without reinitialising.

        Args:
            x: Current sequence (B, N+1, D) — unused, kept for signature clarity.
            h: Spatial height of the feature grid after the CNN.
            w: Spatial width of the feature grid after the CNN.
        Returns:
            Interpolated positional embedding (1, h*w+1, D).
        """
        cls_pos = self.pos_embed[:, :1, :]      # (1, 1, D)
        spatial_pos = self.pos_embed[:, 1:, :]  # (1, max_seq_len, D)

        grid_size = int(math.sqrt(self.max_seq_len))
        # (1, D, grid_size, grid_size) for interpolation
        spatial_pos = spatial_pos.reshape(1, grid_size, grid_size, -1).permute(0, 3, 1, 2)
        spatial_pos = nn.functional.interpolate(
            spatial_pos, size=(h, w), mode="bilinear", align_corners=False
        )
        spatial_pos = spatial_pos.permute(0, 2, 3, 1).reshape(1, h * w, -1)

        return torch.cat([cls_pos, spatial_pos], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) input images, normalised to ImageNet stats.
        Returns:
            (B, num_classes) raw logits.
        """
        # CNN feature extraction — take last-stage feature map
        features = self.backbone(x)[-1]          # (B, C_backbone, h, w)

        # Project to transformer dim
        tokens = self.proj_norm(self.proj(features))  # (B, D, h, w)
        B, D, h, w = tokens.shape

        # Flatten spatial dims to sequence
        tokens = tokens.flatten(2).transpose(1, 2)    # (B, h*w, D)

        # Expand and prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)        # (B, 1, D)
        tokens = torch.cat([cls, tokens], dim=1)      # (B, h*w+1, D)

        # Add positional embeddings (interpolated if needed)
        pos = self._interpolate_pos_embed(tokens, h, w)
        tokens = tokens + pos

        # Transformer encoding
        tokens = self.transformer(tokens)
        tokens = self.norm(tokens)

        # CLS token output -> classifier
        cls_out = tokens[:, 0]                        # (B, D)
        return self.head(cls_out)                     # (B, num_classes)


def build_model(cfg: dict, pretrained: bool = True) -> HybridCNNTransformer:
    """
    Construct a HybridCNNTransformer from a flat config dict.

    Expected keys (all optional — defaults shown):
        transformer_dim (int): 512
        num_heads       (int): 8
        num_layers      (int): 4
        mlp_ratio     (float): 4.0
        dropout       (float): 0.1
        num_classes     (int): 2

    Args:
        cfg: Configuration dict (e.g. the CFG object from the notebook).
        pretrained: Pass False to skip ImageNet weight loading (useful for tests).
    Returns:
        Initialised HybridCNNTransformer.
    """
    return HybridCNNTransformer(
        num_classes=cfg.get("num_classes", 2),
        transformer_dim=cfg.get("transformer_dim", 512),
        num_heads=cfg.get("num_heads", 8),
        num_layers=cfg.get("num_layers", 4),
        mlp_ratio=cfg.get("mlp_ratio", 4.0),
        dropout=cfg.get("dropout", 0.1),
        pretrained=pretrained,
    )


def param_groups(model: HybridCNNTransformer, base_lr: float, backbone_lr_scale: float = 0.1):
    """
    Return AdamW parameter groups with separate learning rates for backbone vs head.

    The CNN backbone is already pretrained on ImageNet; using a lower LR for it
    prevents overwriting useful low-level features while letting the new
    transformer + classifier layers train freely.

    Args:
        model: The HybridCNNTransformer instance.
        base_lr: Learning rate applied to transformer, projection, and classifier layers.
        backbone_lr_scale: Multiplier for the backbone LR (default 0.1 -> 10x lower).
    Returns:
        List of two dicts suitable for passing directly to torch.optim.AdamW.
    """
    backbone_params = list(model.backbone.parameters()) + list(model.proj.parameters()) + list(model.proj_norm.parameters())
    backbone_ids = {id(p) for p in backbone_params}

    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    return [
        {"params": backbone_params, "lr": base_lr * backbone_lr_scale},
        {"params": head_params,     "lr": base_lr},
    ]
