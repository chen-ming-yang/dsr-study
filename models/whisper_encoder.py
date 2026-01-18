import torch
import torch.nn as nn
import whisper
import torch.utils.checkpoint as checkpoint
from typing import Optional

from .perceiver import PerceiverModule
from .lora import apply_lora_to_model


class WhisperPerceiverEncoder(torch.nn.Module):
    """
    Whisper Encoder with Perceiver module for dysarthric speech adaptation.
    """

    def __init__(
        self,
        whisper_model: str = "medium",
        num_latents: int = 32,
        num_heads: int = 8,
        num_self_attn_layers: int = 2,
        concat_position: str = "start",
        dropout: float = 0.1,
        gradient_checkpointing: bool = False,
        enable_lora: bool = True,  # Disabled - causes graph issues with PEFT
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ):
        super().__init__()
        
        self.whisper_model = whisper.load_model(whisper_model)
        self.encoder = self.whisper_model.encoder

        dims = {"tiny": 384, "base": 512, "small": 768, "medium": 1024, "large": 1280}
        self.encoder_dim = dims[whisper_model]

        self.concat_position = concat_position
        self.num_latents = num_latents
        self.enable_lora = enable_lora

        # Always freeze base whisper encoder parameters
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("Froze Whisper encoder parameters.")
        
        # Apply LoRA if enabled (LoRA params will be trainable)
        if enable_lora:
            apply_lora_to_model(
                self.encoder,
                target_modules=["query", "key", "value", "out"],
                r=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )
            print(f"Enabled LoRA for Whisper Encoder (r={lora_r}, alpha={lora_alpha})")

        self.perceiver = PerceiverModule(
            input_dim=self.encoder_dim,
            latent_dim=self.encoder_dim,
            num_latents=num_latents,
            num_heads=num_heads,
            num_self_attn_layers=num_self_attn_layers,
            dropout=dropout,
        )

        self.gradient_checkpointing = gradient_checkpointing

    def get_conv_features(self, mel: torch.Tensor) -> torch.Tensor:
        if mel.size(1) != 80:
            mel = mel.transpose(1, 2)
        
        # Conv layers are always frozen, run without grad
        with torch.no_grad():
            x = torch.nn.functional.gelu(self.encoder.conv1(mel))
            x = torch.nn.functional.gelu(self.encoder.conv2(x))
            x = x.permute(0, 2, 1)

        return x.detach()  # Detach to break graph here

    def forward(
        self, 
        mel: torch.Tensor, 
        mel_lengths: torch.Tensor,
        history_features: Optional[torch.Tensor] = None,
        history_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        target_device = mel.device
        
        self.perceiver.to(target_device)

        # Get conv features (frozen, no grad)
        with torch.no_grad():
            current_features = self.get_conv_features(mel)
        
        current_features = current_features.clone().requires_grad_(True)
        
        if current_features.device != target_device:
            current_features = current_features.to(target_device)
            
        current_lens = (mel_lengths / 2).long()

        # Create mask for current features: True = VALID position
        batch_size, seq_len, _ = current_features.shape
        current_valid_mask = torch.arange(seq_len, device=target_device)[None, :] < current_lens[:, None]

        # Handle history features
        if history_features is not None:
            history_features = history_features.to(target_device)
            if history_mask is not None:
                history_mask = history_mask.to(target_device)
                perceiver_input = torch.cat([history_features, current_features], dim=1)
                # history_mask: True = valid, current_valid_mask: True = valid
                perceiver_valid_mask = torch.cat([history_mask, current_valid_mask], dim=1)
            else:
                perceiver_input = torch.cat([history_features, current_features], dim=1)
                history_len = history_features.size(1)
                history_full_mask = torch.ones(batch_size, history_len, dtype=torch.bool, device=target_device)
                perceiver_valid_mask = torch.cat([history_full_mask, current_valid_mask], dim=1)
        else:
            perceiver_input = current_features
            perceiver_valid_mask = current_valid_mask

        # Convert to key_padding_mask format: True = IGNORE (opposite of valid)
        key_padding_mask = ~perceiver_valid_mask
        
        # Safety check: ensure at least one position is not masked per sample
        for i in range(batch_size):
            if key_padding_mask[i].all():
                print(f"[WARNING] Sample {i} has all positions masked! Fixing...")
                key_padding_mask[i, 0] = False

        # Perceiver is trainable - produces prompts
        prompts = self.perceiver(perceiver_input, key_padding_mask)
        
        # Replace NaN if any
        if torch.isnan(prompts).any():
            print(f"[NaN] perceiver prompts has NaN, replacing with zeros")
            prompts = torch.nan_to_num(prompts, nan=0.0)

        if self.concat_position == "start":
            combined = torch.cat([prompts, current_features], dim=1)
            output_lens = current_lens + self.num_latents
        elif self.concat_position == "end":
            combined = torch.cat([current_features, prompts], dim=1)
            output_lens = current_lens + self.num_latents
        else:
            raise ValueError("concat_position must be 'start' or 'end'")

        seq_len = combined.size(1)
        
        # Positional embedding
        pos_emb = self.encoder.positional_embedding.to(target_device)
        max_pos_len = pos_emb.size(0)
        
        if seq_len > max_pos_len:
            print(f"Warning: seq_len ({seq_len}) exceeds max positional embedding ({max_pos_len}), truncating...")
            combined = combined[:, :max_pos_len, :]
            seq_len = max_pos_len
            output_lens = torch.clamp(output_lens, max=max_pos_len)
        
        positions = pos_emb[:seq_len]
        hidden = combined + positions

        # Run through encoder blocks - LoRA params are trainable
        for idx, block in enumerate(self.encoder.blocks):
            hidden = block(hidden)
            # Fix NaN if it occurs
            if torch.isnan(hidden).any():
                print(f"[NaN] hidden after encoder block {idx} has NaN, replacing")
                hidden = torch.nan_to_num(hidden, nan=0.0)
        
        encoder_out = self.encoder.ln_post(hidden)
        
        # Final NaN check
        if torch.isnan(encoder_out).any():
            print(f"[NaN] encoder_out after ln_post has NaN, replacing")
            encoder_out = torch.nan_to_num(encoder_out, nan=0.0)

        return encoder_out, output_lens