"""
Sinkhorn-Knopp Prototype Module for Deception Detection

Implements SwAV-style prototype clustering adapted for multimodal deception detection.
Key design:
  - K global prototypes (no forced class split) learned via EMA
  - Sinkhorn-Knopp equipartition prevents prototype collapse in small batches
  - Cross-modal swapped prediction aligns modality representations in prototype space
"""
from __future__ import annotations
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeModule(nn.Module):
    """
    Prototype codebook with EMA updates and Sinkhorn-Knopp assignment.

    Prototypes are stored as a buffer (no gradient) and updated via exponential
    moving average of the features assigned to each prototype.

    Args:
        num_prototypes: Number of global prototypes K (recommended: 8 for batch=16)
        feat_dim: Feature dimension (must match projector output, default 128)
        momentum: EMA coefficient α for prototype update (default 0.9)
        temperature: Sinkhorn/softmax temperature τ (default 0.1)
    """

    def __init__(
        self,
        num_prototypes: int,
        feat_dim: int,
        momentum: float = 0.9,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.K = num_prototypes
        self.feat_dim = feat_dim
        self.momentum = momentum
        self.temperature = temperature

        # Random init on unit sphere; no gradient — updated via EMA
        prototypes = F.normalize(torch.randn(num_prototypes, feat_dim), dim=1)
        self.register_buffer("prototypes", prototypes)

    @torch.no_grad()
    def sinkhorn_knopp(self, scores: torch.Tensor, n_iters: int = 3) -> torch.Tensor:
        """
        Doubly stochastic normalization via Sinkhorn-Knopp.

        Enforces equipartition: each prototype receives approximately B/K weight,
        preventing collapse where all samples map to one prototype.

        Args:
            scores: Raw similarity scores [B, K]
            n_iters: Number of Sinkhorn iterations (3 is sufficient per SwAV)

        Returns:
            Soft assignment matrix Q [B, K] — each row sums to 1
        """
        Q = torch.exp(scores / self.temperature).T  # [K, B]
        B = Q.shape[1]

        # Global normalization
        Q /= Q.sum()

        for _ in range(n_iters):
            # Equipartition across prototypes: each row sums to 1/K
            Q /= Q.sum(dim=1, keepdim=True)
            Q /= self.K
            # Normalize samples: each column sums to 1/B
            Q /= Q.sum(dim=0, keepdim=True)
            Q /= B

        Q *= B  # rescale so each row (sample distribution) sums to 1
        return Q.T  # [B, K]

    @torch.no_grad()
    def update_prototypes(
        self, features: torch.Tensor, codes: torch.Tensor
    ) -> None:
        """
        EMA update: C_k ← α·C_k + (1−α)·mean(features assigned to k).

        Uses hard assignment (argmax of codes) to determine which features
        update which prototype. Re-normalizes to unit sphere after update.

        Args:
            features: L2-normalized features [B, feat_dim]
            codes: Soft assignment matrix [B, K] from sinkhorn_knopp
        """
        assignments = codes.argmax(dim=1)  # [B] hard assignments
        features_norm = F.normalize(features.detach().float(), dim=1)

        for k in range(self.K):
            mask = assignments == k
            if mask.sum() > 0:
                mean_feat = features_norm[mask].mean(dim=0)
                self.prototypes[k] = (
                    self.momentum * self.prototypes[k]
                    + (1.0 - self.momentum) * mean_feat
                )
                self.prototypes[k] = F.normalize(self.prototypes[k], dim=0)

    @torch.no_grad()
    def get_codes(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute Sinkhorn assignment codes (no gradient).

        Args:
            features: Raw (unnormalized) features [B, feat_dim]

        Returns:
            Soft assignment codes Q [B, K]
        """
        feat_norm = F.normalize(features.detach().float(), dim=1)
        scores = feat_norm @ self.prototypes.T  # [B, K], cosine similarity
        return self.sinkhorn_knopp(scores)

    def get_predictions(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute prototype predictions with gradient (for loss backprop).

        Args:
            features: Raw features [B, feat_dim] — gradient flows through here

        Returns:
            Softmax predictions over K prototypes [B, K]
        """
        feat_norm = F.normalize(features.float(), dim=1)
        scores = feat_norm @ self.prototypes.T / self.temperature  # [B, K]
        return F.softmax(scores, dim=1)

    def forward(
        self, features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience wrapper: returns (codes, predictions) for a single feature tensor.

        codes: no-grad Sinkhorn assignments [B, K]
        predictions: differentiable softmax predictions [B, K]
        """
        codes = self.get_codes(features)
        predictions = self.get_predictions(features)
        return codes, predictions


def prototype_loss(
    proto_module: PrototypeModule,
    feat_list: List[torch.Tensor],
    fused_feat: torch.Tensor,
) -> torch.Tensor:
    """
    SwAV-style swapped prediction loss across modalities and fused feature.

    For every ordered pair (i, j) with i≠j:
      - code_j  = sinkhorn(feat_j)   [target, no gradient]
      - pred_i  = softmax(feat_i @ C / τ)  [prediction, gradient]
      - loss_ij = -mean( sum_k code_j_k * log(pred_i_k) )   (cross-entropy)

    Using all four views (v, a, f, fused) gives 4×3 = 12 ordered pairs.
    The cross-modal pairs (e.g. v→a) enforce that modalities agree on which
    prototype best describes each sample.

    Args:
        proto_module: PrototypeModule instance
        feat_list: [v_feat, a_feat, f_feat], each [B, feat_dim]
        fused_feat: Fused representation [B, feat_dim]

    Returns:
        Scalar prototype loss
    """
    all_feats = feat_list + [fused_feat]  # 4 views total

    # Compute Sinkhorn codes (no grad) for all views
    codes = [proto_module.get_codes(f) for f in all_feats]

    total_loss = torch.tensor(0.0, device=fused_feat.device)
    n_pairs = 0

    for i, feat_i in enumerate(all_feats):
        pred_i = proto_module.get_predictions(feat_i)  # [B, K], has gradient
        for j, code_j in enumerate(codes):
            if i == j:
                continue
            # Cross-entropy: target = code_j (soft), prediction = pred_i
            loss_ij = -(code_j * torch.log(pred_i + 1e-8)).sum(dim=1).mean()
            total_loss = total_loss + loss_ij
            n_pairs += 1

    return total_loss / n_pairs
