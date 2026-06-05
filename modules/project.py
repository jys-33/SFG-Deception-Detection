"""
Lightweight Projectors for Multi-modal Deception Detection
Replaces DeepProjector to reduce overfitting on small-sample cross-domain tasks

Key changes:
- Single-layer bottleneck instead of 3-layer MLP
- LayerNorm instead of BatchNorm1d (stable for small batch cross-domain training)
- GELU activation with Dropout
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightProjector(nn.Module):
    """
    Lightweight projector for all modalities
    Single-layer bottleneck: Linear -> LayerNorm -> GELU -> Dropout
    
    Args:
        input_dim: Input feature dimension (64 for vision, 512 for audio, 256 for face)
        output_dim: Output feature dimension (default 128)
        dropout: Dropout rate (default 0.3)
    """
    def __init__(self, input_dim: int, output_dim: int = 128, dropout: float = 0.3):
        super(LightProjector, self).__init__()
        
        self.projector = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [B, C] or [B, C, 1] or [B, C, 1, 1]
        Returns:
            Projected tensor of shape [B, output_dim]
        """
        # Handle different input shapes
        if x.dim() == 4:  # [B, C, 1, 1]
            x = x.squeeze(-1).squeeze(-1)
        elif x.dim() == 3 and x.shape[-1] == 1:  # [B, C, 1]
            x = x.squeeze(-1)
        
        return self.projector(x)  # [B, output_dim]


class AudioProjector(nn.Module):
    """
    Projector for audio features (512 -> 128)
    """
    def __init__(self, input_dim: int = 512, output_dim: int = 128, dropout: float = 0.3):
        super(AudioProjector, self).__init__()
        self.projector = LightProjector(input_dim, output_dim, dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 512, 1, 1] or [B, 512]
        Returns:
            [B, 128]
        """
        return self.projector(x)


class VisionProjector(nn.Module):
    """
    Projector for vision/behavior features (64 -> 128)
    """
    def __init__(self, input_dim: int = 64, output_dim: int = 128, dropout: float = 0.3):
        super(VisionProjector, self).__init__()
        self.projector = LightProjector(input_dim, output_dim, dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 64, 1] or [B, 64]
        Returns:
            [B, 128]
        """
        return self.projector(x)


class FaceProjector(nn.Module):
    """
    Projector for face features (256 -> 128)
    """
    def __init__(self, input_dim: int = 256, output_dim: int = 128, dropout: float = 0.3):
        super(FaceProjector, self).__init__()
        self.projector = LightProjector(input_dim, output_dim, dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 256] or [B, 256, 1]
        Returns:
            [B, 128]
        """
        return self.projector(x)


# Keep DeepProjector for backward compatibility (deprecated)
class DeepProjector(nn.Module):
    """
    [DEPRECATED] Use LightProjector instead
    Kept for backward compatibility only
    """
    def __init__(self, input_dim, output_dim, use_residual=False):
        super(DeepProjector, self).__init__()
        import warnings
        warnings.warn("DeepProjector is deprecated. Use LightProjector for better cross-domain performance.")
        
        self.use_residual = use_residual
        mid_dim = input_dim // 2

        self.linear_down = nn.Linear(input_dim, mid_dim)
        self.ln1 = nn.LayerNorm(mid_dim)  # Changed to LayerNorm
        self.linear_mid = nn.Linear(mid_dim, mid_dim)
        self.ln2 = nn.LayerNorm(mid_dim)
        self.linear_up = nn.Linear(mid_dim, output_dim)
        self.ln3 = nn.LayerNorm(output_dim)

        if use_residual and input_dim == output_dim:
            self.residual = nn.Identity()
        else:
            self.residual = None

    def forward(self, x):
        squeeze_dim = False
        if x.dim() == 3 and x.shape[-1] == 1:
            x = x.squeeze(-1)
            squeeze_dim = True

        identity = x if self.residual is not None else None

        x = self.linear_down(x)
        x = self.ln1(x)
        x = F.gelu(x)
        x = self.linear_mid(x)
        x = self.ln2(x)
        x = F.gelu(x)
        x = self.linear_up(x)
        x = self.ln3(x)
        x = F.gelu(x)

        if self.residual is not None and identity is not None:
            x = x + self.residual(identity)

        if squeeze_dim:
            x = x.unsqueeze(-1)
        return x