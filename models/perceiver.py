import torch
import torch.nn as nn
from typing import Optional


class PerceiverModule(nn.Module):
    """
    Perceiver Module for processing encoder outputs.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        latent_dim: int = 1024,
        num_latents: int = 32,
        num_heads: int = 8,
        num_self_attn_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_latents = num_latents

        # Learnable latent query vectors - proper initialization
        self.latent_queries = nn.Parameter(torch.randn(1, num_latents, latent_dim) * 0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=latent_dim, 
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.self_attn_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=num_heads,
                dim_feedforward=latent_dim * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            ) for _ in range(num_self_attn_layers)
        ])
        
        self.cross_attn_norm = nn.LayerNorm(latent_dim)
        self.output_norm = nn.LayerNorm(latent_dim)

    def forward(
        self, 
        history_features: torch.Tensor,
        history_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            history_features: Input features [batch, seq_len, dim]
            history_mask: [batch, seq_len] where True = position to IGNORE (padding)
                          This is already in the correct format for MultiheadAttention
        """
        batch_size = history_features.size(0)
        device = history_features.device
        
        # Normalize input to prevent large values
        history_features = history_features / (history_features.norm(dim=-1, keepdim=True) + 1e-8)
        
        # Expand latents for batch
        latents = self.latent_queries.expand(batch_size, -1, -1).to(device)
        
        # Cross attention: latents attend to input
        # history_mask is already True = ignore (from whisper_encoder.py)
        # DON'T invert it again
        cross_out, _ = self.cross_attn(
            query=latents,
            key=history_features,
            value=history_features,
            key_padding_mask=history_mask,  # Already correct format
        )
        
        # Check for NaN and replace
        if torch.isnan(cross_out).any():
            print(f"[NaN-Perceiver] cross_out has NaN, replacing with zeros")
            cross_out = torch.nan_to_num(cross_out, nan=0.0)
        
        latents = self.cross_attn_norm(latents + cross_out)
        
        # Self-attention layers (TransformerEncoderLayer includes FFN)
        for i, self_attn_layer in enumerate(self.self_attn_layers):
            latents = self_attn_layer(latents)
            
            # Check and fix NaN
            if torch.isnan(latents).any():
                print(f"[NaN-Perceiver] latents after layer {i} has NaN, replacing")
                latents = torch.nan_to_num(latents, nan=0.0)
        
        output = self.output_norm(latents)
        
        return output