"""
Context-Guided Asymmetric Cross-Modal Attention Module

Replaces simple concatenation fusion to:
1. Filter modality-specific noise before CDAN
2. Enable adaptive feature refinement via attention
3. Use global context to guide cross-modal interaction
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Global counter for attention weight logging
_attn_call_counter = 0


class ContextGuidedAttention(nn.Module):
    """
    Context-Guided Asymmetric Cross-Modal Attention
    
    Architecture:
    1. Global context: mean of all modality features -> Query
    2. Local pool: stacked modality features -> Key, Value
    3. Multi-head attention for guided retrieval
    4. Residual connection + FFN for output refinement
    
    Args:
        embed_dim: Feature dimension (default 128)
        num_heads: Number of attention heads (default 4)
        ffn_dim: Hidden dimension for FFN (default 512)
        dropout: Dropout rate (default 0.1)
    """
    def __init__(
        self, 
        embed_dim: int = 128, 
        num_heads: int = 4, 
        ffn_dim: int = 512, 
        dropout: float = 0.1
    ):
        super(ContextGuidedAttention, self).__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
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
    
    def forward(
        self, 
        v_feat: torch.Tensor, 
        a_feat: torch.Tensor, 
        f_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            v_feat: Vision feature [B, embed_dim]
            a_feat: Audio feature [B, embed_dim]
            f_feat: Face feature [B, embed_dim]
        
        Returns:
            fused_feat: Refined feature [B, embed_dim]
        """
        # Step 1: Construct global context as Query
        # context = mean of all modality features
        context = (v_feat + a_feat + f_feat) / 3.0  # [B, embed_dim]
        context = context.unsqueeze(1)  # [B, 1, embed_dim] - Query
        
        # Step 2: Construct local pool as Key and Value
        # Stack modality features: [v, f, a] order
        local_pool = torch.stack([v_feat, f_feat, a_feat], dim=1)  # [B, 3, embed_dim]
        
        # Step 3: Guided retrieval via multi-head attention
        # Query: context, Key/Value: local_pool
        attn_output, attn_weights = self.attention(
            query=context,      # [B, 1, embed_dim]
            key=local_pool,     # [B, 3, embed_dim]
            value=local_pool    # [B, 3, embed_dim]
        )  # attn_output: [B, 1, embed_dim]
        
        # Step 4: Residual connection and FFN
        # Squeeze back to [B, embed_dim]
        attn_output = attn_output.squeeze(1)  # [B, embed_dim]
        
        # Residual connection (context squeezed)
        context_squeezed = context.squeeze(1)  # [B, embed_dim]
        residual = self.norm1(context_squeezed + attn_output)
        
        # FFN with residual
        ffn_output = self.ffn(residual)
        fused_feat = self.norm2(residual + ffn_output)  # [B, embed_dim]
        
        return fused_feat, attn_weights


class ContextGuidedAttentionV2(nn.Module):
    """
    Enhanced version with learnable context query
    
    Instead of simple mean, uses a learnable query token
    to better capture cross-modal interactions.
    """
    def __init__(
        self, 
        embed_dim: int = 128, 
        num_heads: int = 4, 
        ffn_dim: int = 512, 
        dropout: float = 0.1,
        num_modalities: int = 3
    ):
        super(ContextGuidedAttentionV2, self).__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_modalities = num_modalities
        
        # Learnable context query
        self.context_query = nn.Parameter(torch.randn(1, 1, embed_dim))
        nn.init.xavier_uniform_(self.context_query)
        
        # Modality embeddings for positional info
        self.modality_embeds = nn.Parameter(torch.randn(num_modalities, embed_dim))
        nn.init.xavier_uniform_(self.modality_embeds)
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self, 
        v_feat: torch.Tensor, 
        a_feat: torch.Tensor, 
        f_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            v_feat: Vision feature [B, embed_dim]
            a_feat: Audio feature [B, embed_dim]
            f_feat: Face feature [B, embed_dim]
        
        Returns:
            fused_feat: Refined feature [B, embed_dim]
        """
        batch_size = v_feat.size(0)
        
        # Expand learnable query to batch size
        query = self.context_query.expand(batch_size, -1, -1)  # [B, 1, embed_dim]
        
        # Stack modality features with positional embeddings
        local_pool = torch.stack([v_feat, f_feat, a_feat], dim=1)  # [B, 3, embed_dim]
        local_pool = local_pool + self.modality_embeds.unsqueeze(0)  # Add modality embeddings
        
        # Attention
        attn_output, attn_weights = self.attention(
            query=query,
            key=local_pool,
            value=local_pool
        )
        
        # Residual + FFN
        attn_output = attn_output.squeeze(1)
        residual = self.norm1(attn_output)
        ffn_output = self.ffn(residual)
        fused_feat = self.norm2(residual + ffn_output)
        
        return fused_feat, attn_weights