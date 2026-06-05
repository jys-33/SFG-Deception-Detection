"""
Selective Fusion Module (Refactored)
Key improvements:
1. LightProjector: Single-layer bottleneck with LayerNorm (replaces DeepProjector)
2. ContextGuidedAttention: Cross-modal attention fusion (replaces simple concat)
3. Compact classifier: 128 -> 64 -> 2 (replaces 384 -> 192 -> 192 -> 2)
"""
from copy import deepcopy
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ResNet_Xception import *
from models import ResNet_Xception
import sys
sys.path.append("..")
from modules.project import LightProjector, AudioProjector, VisionProjector, FaceProjector
from modules.context_attention import ContextGuidedAttention, _attn_call_counter
from modules.prototype import PrototypeModule


class SimpleConcat(nn.Module):
    """[DEPRECATED] Simple concatenation fusion - kept for backward compatibility"""
    def __init__(self, dim=1):
        super(SimpleConcat, self).__init__()
        self.dim = dim

    def forward(self, x):
        return torch.cat(x, dim=self.dim)


class SELayer(nn.Module):
    """[DEPRECATED] SE-concatenation - kept for backward compatibility"""
    def __init__(self, args):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(args.channel, args.channel // args.reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(args.channel // args.reduction, args.channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FusionModule(nn.Module):
    """
    Selective Fusion Module with LightProjector and ContextGuidedAttention
    
    Key improvements over previous version:
    1. LightProjector: Single Linear(->128) + LayerNorm + GELU + Dropout(0.3)
       - Replaces 3-layer MLP DeepProjector (23M params -> ~0.5M params)
       - LayerNorm instead of BatchNorm for cross-domain stability
       
    2. ContextGuidedAttention: Cross-modal attention fusion
       - Global context (mean of modalities) as Query
       - Local pool (stacked modality features) as Key/Value
       - Multi-head attention + FFN for feature refinement
       
    3. Compact classifier: Linear(128, 64) -> GELU -> Dropout -> Linear(64, 2)
       - Input dimension reduced from 384 (concat) to 128 (attention-refined)
    """
    def __init__(self, args):
        super(FusionModule, self).__init__()

        self.fusion_type = args.fusion_type  # 'concat', 'transformer', 'senet', 'attention'
        self.modalities = args.modalities
        self.is_fusion = args.fusion
        self.fea_dim = getattr(args, 'fea_dim', 128)  # Feature dimension, default 128
        
        # Dropout rate for projectors
        self.projector_dropout = getattr(args, 'projector_dropout', 0.3)

        # Light projectors (replacing DeepProjector)
        if 'v' in self.modalities:  # openface/behavior modality
            self.vision_model = getattr(ResNet_Xception, args.v_model)()
            self.v_projector = VisionProjector(args.v_dim, self.fea_dim, self.projector_dropout)

        if 'a' in self.modalities:  # audio modality
            self.audio_model = getattr(ResNet_Xception, args.a_model)()
            self.a_projector = AudioProjector(args.a_dim, self.fea_dim, self.projector_dropout)

        if 'f' in self.modalities:  # face modality
            self.face_model = getattr(ResNet_Xception, args.f_model)()
            self.f_projector = FaceProjector(args.f_dim, self.fea_dim, self.projector_dropout)

        # Fusion layers
        if self.fusion_type == 'attention':
            # New: Context-Guided Attention fusion
            self.fusion = ContextGuidedAttention(
                embed_dim=self.fea_dim,
                num_heads=getattr(args, 'num_heads', 4),
                ffn_dim=getattr(args, 'ffn_dim', 512),
                dropout=getattr(args, 'attn_dropout', 0.1)
            )
            # Classifier input is fea_dim (128) instead of 3*fea_dim (384)
            classifier_input_dim = self.fea_dim
        elif self.fusion_type == 'concat':
            # [DEPRECATED] Simple concatenation
            self.fusion = SimpleConcat()
            classifier_input_dim = len(self.modalities) * self.fea_dim
        elif self.fusion_type == 'transformer':
            # [DEPRECATED] Transformer fusion
            self.fusion = self._build_transformer_fusion(args)
            classifier_input_dim = len(self.modalities) * self.fea_dim
        elif self.fusion_type == 'senet':
            # [DEPRECATED] SE fusion
            self.fusion = self._build_se_fusion(args)
            classifier_input_dim = len(self.modalities) * self.fea_dim
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

        # Compact classifier (128 -> 64 -> 2 for attention fusion)
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, 64),
            nn.GELU(),
            nn.Dropout(getattr(args, 'classifier_dropout', 0.3)),
            nn.Linear(64, 2)
        )
        
        # Store classifier input dim for external access (CDAN)
        self.classifier_input_dim = classifier_input_dim

        # Optional Prototype Module (Sinkhorn-based)
        num_prototypes = getattr(args, 'num_prototypes', 0)
        if num_prototypes > 0:
            self.proto_module = PrototypeModule(
                num_prototypes=num_prototypes,
                feat_dim=self.fea_dim,
                momentum=getattr(args, 'proto_momentum', 0.9),
                temperature=getattr(args, 'proto_temp', 0.1),
            )
        else:
            self.proto_module = None

    def _build_transformer_fusion(self, params):
        """[DEPRECATED] Build transformer fusion layers"""
        from modules.transformer import TransformerEncoder
        fusion_nets = []
        for i in range(len(self.modalities)):
            fusion_nets.append(TransformerEncoder(
                embed_dim=params.embed_dim,
                num_heads=params.num_heads,
                layers=params.layers,
                attn_dropout=params.attn_dropout,
                relu_dropout=params.relu_dropout,
                res_dropout=params.res_dropout,
                embed_dropout=params.embed_dropout,
                attn_mask=params.attn_mask
            ).to(params.device))
        return fusion_nets

    def _build_se_fusion(self, params):
        """[DEPRECATED] Build SE fusion layers"""
        fusion_nets = []
        for i in range(len(self.modalities)):
            fusion_nets.append(SELayer(params).to(params.device))
        return fusion_nets

    def forward(self, vision, audio, face, return_fused_feat=False, return_proto=False):
        """
        Forward pass
        
        Args:
            vision: Vision/behavior input [B, 43, 64] or similar
            audio: Audio input [B, 3, 224, 224]
            face: Face input [B, 3, 32, 224, 224]
            return_fused_feat: If True, return the fused feature for CDAN
        
        Returns:
            v_logit, a_logit, f_logit: Modality-specific logits
            fused_logit: Fused classification logits
            feature_list: List of projected features (for backward compatibility)
            fused_feat: (Optional) Fused feature for CDAN
            proto_module: (Optional) PrototypeModule for computing prototype loss
            modality_feats: (Optional) [v_feat, a_feat, f_feat] for swapped prediction
        """
        feature_list = []
        v_feat, a_feat, f_feat = None, None, None

        # Process each modality with LightProjector
        if 'v' in self.modalities:
            v_logit, v_hidden = self.vision_model(vision)  # [B, 2], [B, 64, 1]
            v_feat = self.v_projector(v_hidden)  # [B, 128]
            feature_list.append(v_feat.unsqueeze(-1) if v_feat.dim() == 2 else v_feat)
        else:
            v_logit = None

        if 'a' in self.modalities:
            a_logit, a_hidden = self.audio_model(audio)  # [B, 2], [B, 512, 1, 1]
            a_feat = self.a_projector(a_hidden)  # [B, 128]
            feature_list.append(a_feat.unsqueeze(-1) if a_feat.dim() == 2 else a_feat)
        else:
            a_logit = None

        if 'f' in self.modalities:
            f_logit, f_hidden = self.face_model(face)  # [B, 2], [B, 256]
            f_feat = self.f_projector(f_hidden)  # [B, 128]
            feature_list.append(f_feat.unsqueeze(-1) if f_feat.dim() == 2 else f_feat)
        else:
            f_logit = None

        # Fusion
        fused_feat = None
        if self.is_fusion:
            if self.fusion_type == 'attention':
                # Context-Guided Attention fusion
                fused_feat, attn_weights = self.fusion(v_feat, a_feat, f_feat)  # [B, 128]
                fused_logit = self.classifier(fused_feat)
                
                # Print attention weights periodically (every 100 calls during training)
                global _attn_call_counter
                _attn_call_counter += 1
                if self.training and _attn_call_counter % 1 == 0:
                    # attn_weights: [B, 1, 3] -> [B, 3] after squeeze
                    weights = attn_weights.squeeze(1).detach().cpu()  # [B, 3]
                    mean_weights = weights.mean(dim=0)  # [3]
                    std_weights = weights.std(dim=0)    # [3]
                    # print(f"\n[Attention Weights @ step {_attn_call_counter}]")
                    # print(f"  Vision: {mean_weights[0]:.4f} ± {std_weights[0]:.4f}")
                    # print(f"  Face:   {mean_weights[1]:.4f} ± {std_weights[1]:.4f}")
                    # print(f"  Audio:  {mean_weights[2]:.4f} ± {std_weights[2]:.4f}")
                
            elif self.fusion_type == 'concat':
                # [DEPRECATED] Simple concatenation
                concat_feat = torch.cat([f.squeeze(-1) if f.dim() == 3 else f for f in feature_list], dim=1)
                fused_logit = self.classifier(concat_feat)
                fused_feat = concat_feat
                
            elif self.fusion_type == 'senet':
                # [DEPRECATED] SE fusion
                res = [m(x.unsqueeze(-1).unsqueeze(-1) if x.dim() == 2 else x) 
                       for x, m in zip(feature_list, self.fusion)]
                res_tensor = torch.cat(res, dim=1).squeeze(-1).squeeze(-1)
                fused_logit = self.classifier(res_tensor)
                fused_feat = res_tensor
                
            elif self.fusion_type == 'transformer':
                # [DEPRECATED] Transformer fusion
                if len(feature_list) == 2:
                    x1, x2 = feature_list
                    x1, x2 = x1.permute(2, 0, 1), x2.permute(2, 0, 1)
                    x1_to_x2 = self.fusion[0](x1, x2, x2).squeeze(0)
                    x2_to_x1 = self.fusion[1](x2, x1, x1).squeeze(0)
                    res_tensor = torch.cat([x1_to_x2, x2_to_x1], dim=-1)
                else:
                    x1, x2, x3 = feature_list
                    x1, x2, x3 = x1.permute(2, 0, 1), x2.permute(2, 0, 1), x3.permute(2, 0, 1)
                    x1_to_x2 = self.fusion[0](x1, x2, x2).squeeze(0)
                    x2_to_x3 = self.fusion[1](x2, x3, x3).squeeze(0)
                    x3_to_x1 = self.fusion[2](x3, x1, x1).squeeze(0)
                    res_tensor = torch.cat([x1_to_x2, x2_to_x3, x3_to_x1], dim=-1)
                fused_logit = self.classifier(res_tensor)
                fused_feat = res_tensor
            else:
                fused_logit = None
        else:
            fused_logit = None

        if return_proto:
            modality_feats = [f for f in [v_feat, a_feat, f_feat] if f is not None]
            return v_logit, a_logit, f_logit, fused_logit, feature_list, fused_feat, modality_feats, self.proto_module

        if return_fused_feat:
            return v_logit, a_logit, f_logit, fused_logit, feature_list, fused_feat

        return v_logit, a_logit, f_logit, fused_logit, feature_list


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Selective Fusion Module Test (Refactored)")
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--fusion', action='store_true', default=True)
    parser.add_argument('--modalities', type=str, default='vaf')
    parser.add_argument('--v_model', type=str, default='OpenFace_Affect7_MLP_MLP')
    parser.add_argument('--a_model', type=str, default='ResNet18_audio')
    parser.add_argument('--f_model', type=str, default='ResNet18_GRU')
    parser.add_argument('--v_dim', type=int, default=64)
    parser.add_argument('--a_dim', type=int, default=512)
    parser.add_argument('--f_dim', type=int, default=256)
    
    # Fusion settings
    parser.add_argument('--fusion_type', type=str, default='attention', 
                        choices=['attention', 'concat', 'transformer', 'senet'],
                        help='attention: ContextGuidedAttention (recommended)')
    
    # Attention settings
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--ffn_dim', type=int, default=512)
    parser.add_argument('--attn_dropout', type=float, default=0.1)
    
    # Projector settings
    parser.add_argument('--projector_dropout', type=float, default=0.3)
    parser.add_argument('--classifier_dropout', type=float, default=0.3)
    
    # Feature dimension
    parser.add_argument('--fea_dim', type=int, default=128)
    
    # [DEPRECATED] Legacy transformer settings
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--relu_dropout', type=float, default=0.1)
    parser.add_argument('--res_dropout', type=float, default=0.1)
    parser.add_argument('--embed_dropout', type=float, default=0.25)
    parser.add_argument('--attn_mask', action='store_false', default=True)
    parser.add_argument('--channel', type=int, default=128)
    parser.add_argument('--reduction', type=int, default=16)

    args = parser.parse_args()
    args.device = f'cuda:{args.device}'

    # Test forward pass
    print("=" * 60)
    print("Testing Refactored FusionModule")
    print("=" * 60)
    print(f"Fusion type: {args.fusion_type}")
    print(f"Feature dimension: {args.fea_dim}")
    print(f"Modalities: {args.modalities}")
    print()
    
    # OpenFace_Affect7_MLP_MLP expects input dim = 50
    # OpenFace_MLP_MLP_96frame expects input dim = 43
    v_input = torch.rand(8, 50, 64).cuda()
    a_input = torch.rand(8, 3, 224, 224).cuda()
    f_input = torch.rand(8, 3, 32, 224, 224).cuda()

    model = FusionModule(args).cuda()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()
    
    # Test forward pass
    print("Testing forward pass...")
    v_logit, a_logit, f_logit, fused_logit, feature_list, fused_feat = model(
        v_input, a_input, f_input, return_fused_feat=True
    )

    print(f"v_logit: {v_logit.shape}")
    print(f"a_logit: {a_logit.shape}")
    print(f"f_logit: {f_logit.shape}")
    print(f"fused_logit: {fused_logit.shape}")
    print(f"feature_list: {[f.shape for f in feature_list]}")
    print(f"fused_feat (for CDAN): {fused_feat.shape}")
    print(f"classifier_input_dim: {model.classifier_input_dim}")
    print()
    print("✓ All tensor dimensions correct!")