import torch
import torch.nn as nn
import torch.nn.functional as F

import whisper
from peft import LoraConfig, get_peft_model, TaskType
from .whisper_encoder import WhisperPerceiverEncoder
from typing import Dict, List, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer


class DysarthriaASRModel(nn.Module):

    def __init__(
        self,
        whisper_model: str = "medium",
        num_latents: int = 32,
        num_heads: int = 8,
        concat_position: str = "start",
        freeze_whisper: bool = True,
        freeze_decoder: bool = False,
        enable_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        gradient_checkpointing: bool = False,
        # Whisper Encoder LoRA options
        enable_encoder_lora: bool = True,  # Temporarily disabled to debug
        encoder_lora_r: int = 8,
        encoder_lora_alpha: int = 16,
        # LLM decoder options
        use_llm_decoder: bool = True,
        llm_model_name: str = "Qwen/Qwen2-0.5B",
        freeze_llm: bool = True,
        llm_lora: bool = True,
        llm_lora_r: int = 8,
        llm_lora_alpha: int = 16,
    ):
        super().__init__()
        self.use_llm_decoder = use_llm_decoder
        
        # Don't load whisper model here - let the encoder handle it
        # Just get dims from a temporary load
        _temp_model = whisper.load_model(whisper_model)
        dims = _temp_model.dims
        self.n_vocab = dims.n_vocab
        self.n_text_ctx = dims.n_text_ctx
        self.encoder_dim = dims.n_audio_state
        
        # Keep decoder reference if needed
        if not use_llm_decoder:
            self.whisper_decoder = _temp_model.decoder
        else:
            self.whisper_decoder = None
        
        # Delete the temp model to free memory (encoder will load its own)
        del _temp_model

        self.encoder = WhisperPerceiverEncoder(
            whisper_model=whisper_model,
            num_latents=num_latents,
            num_heads=num_heads,
            concat_position=concat_position,
            gradient_checkpointing=gradient_checkpointing,
            enable_lora=enable_encoder_lora,
            lora_r=encoder_lora_r,
            lora_alpha=encoder_lora_alpha,
            lora_dropout=lora_dropout,
        )

        if use_llm_decoder:
            # Load LLM as decoder
            self.llm = AutoModelForCausalLM.from_pretrained(
                llm_model_name,
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
            self.llm_tokenizer = AutoTokenizer.from_pretrained(
                llm_model_name,
                trust_remote_code=True,
            )
            if self.llm_tokenizer.pad_token is None:
                self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

            llm_hidden_size = self.llm.config.hidden_size
            
            self.enc_to_llm_proj = nn.Linear(self.encoder_dim, llm_hidden_size)
            nn.init.normal_(self.enc_to_llm_proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.enc_to_llm_proj.bias)
            
            self.audio_prompt = nn.Parameter(torch.randn(1, 8, llm_hidden_size) * 0.02)
            
            self._transcribe_prompt_ids = self.llm_tokenizer.encode("语音转文字：", add_special_tokens=False)
            print(f"Transcribe prompt IDs: {self._transcribe_prompt_ids}")

            if freeze_llm:
                for param in self.llm.parameters():
                    param.requires_grad = False
                print("Froze LLM decoder parameters.")
            
            if llm_lora and freeze_llm:
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=llm_lora_r,
                    lora_alpha=llm_lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    bias="none",
                )
                self.llm = get_peft_model(self.llm, lora_config)
                print("Enabled LoRA for LLM decoder.")

            # Use LLM tokenizer
            self.tokenizer = self.llm_tokenizer
            self.sot_token = self.llm_tokenizer.bos_token_id or 0
            self.eot_token = self.llm_tokenizer.eos_token_id
            self.n_vocab = self.llm.config.vocab_size
            self.decoder = None  # Not using Whisper decoder
            
            print(f"Using LLM decoder: {llm_model_name}")
        else:
            # Use Whisper decoder (original behavior)
            self.decoder = self.whisper_decoder
            self.llm = None
            self.enc_to_llm_proj = None

            if freeze_decoder:
                for param in self.decoder.parameters():
                    param.requires_grad = False
                print("Froze Whisper decoder parameters.")

            if enable_lora:
                for param in self.whisper_model_obj.parameters():
                    param.requires_grad = False

                if lora_target_modules is None:
                    lora_target_modules = ["query", "key", "value", "out"]

                lora_config = LoraConfig(
                    task_type=TaskType.SEQ_2_SEQ_LM,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=lora_target_modules,
                    bias="none",
                )

                self.whisper_model_obj = get_peft_model(self.whisper_model_obj, lora_config)
                self.encoder = self.whisper_model_obj.encoder
                self.decoder = self.whisper_model_obj.decoder
                print("Enabled LoRA for Whisper model.")
            
            self.tokenizer = whisper.tokenizer.get_tokenizer(
                multilingual=True if whisper_model != "tiny_en" else False,
                task="transcribe"
            )
            
            self.sot_token = self.tokenizer.sot
            self.eot_token = self.tokenizer.eot
            self.no_timestamps_token = self.tokenizer.no_timestamps

        print(f"Initialized DysarthriaASRModel with {whisper_model} backbone.")
        print(f"Vocabulary size: {self.n_vocab}, Encoder dim: {self.encoder_dim}")
    
    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        text_ids: torch.Tensor,
        text_lengths: torch.Tensor,
        history_features: Optional[torch.Tensor] = None,
        history_mask: Optional[torch.Tensor] = None,
        return_predictions: bool = False,
    ) -> Dict[str, torch.Tensor]:

        encoder_out, encoder_lens = self.encoder(
            mel=mel,
            mel_lengths=mel_lengths,
            history_features=history_features,
            history_mask=history_mask,
        )

        if self.use_llm_decoder:
            return self._forward_llm(encoder_out, encoder_lens, text_ids, text_lengths, return_predictions)
        else:
            return self._forward_whisper(encoder_out, text_ids, text_lengths, return_predictions)

    def _forward_whisper(self, encoder_out, text_ids, text_lengths, return_predictions):
        decoder_input = text_ids[:, :-1]
        decoder_target = text_ids[:, 1:]

        logits = self.decoder(decoder_input, encoder_out)

        batch_size, seq_len, vocab_size = logits.size()
        logits_flat = logits.reshape(-1, vocab_size)
        target_flat = decoder_target.reshape(-1)

        target_mask = self._create_target_mask(decoder_target, text_lengths - 1)
        mask_flat = target_mask.reshape(-1).float()

        loss = F.cross_entropy(logits_flat, target_flat, ignore_index=-100, reduction='none')
        loss = (loss * mask_flat).sum() / mask_flat.sum()

        with torch.no_grad():
            predictions = logits.argmax(dim=-1)
            correct = (predictions == decoder_target) & target_mask
            accuracy = correct.sum().float() / target_mask.float().sum()

        outputs = {"loss": loss, "accuracy": accuracy}
        if return_predictions:
            outputs.update({
                "pred_tokens": predictions,
                "target_tokens": decoder_target,
                "target_mask": target_mask,
            })
        return outputs

    def _forward_llm(self, encoder_out, encoder_lens, text_ids, text_lengths, return_predictions):
        """
        Forward pass for training with LLM decoder (e.g., Qwen2).
        
        This function performs sequence-to-sequence training where:
        1. Audio features from Whisper encoder are projected to LLM's embedding space
        2. A learnable audio prompt and fixed text prompt are prepended
        3. The LLM learns to generate transcription autoregressively
        
        Input sequence structure:
        [audio_prompt (8 tokens)] + [encoder_features] + [text_prompt "语音转文字："] + [target_text (shifted)]
        
        Label structure:
        [-100 ... -100 (ignored for audio/prompts)] + [target_text_ids (shifted by 1)]
        
        Args:
            encoder_out: Whisper encoder output [batch, seq_len, encoder_dim]
            encoder_lens: Length of each encoder sequence [batch]
            text_ids: Target text token IDs [batch, text_len]
            text_lengths: Length of each text sequence [batch]
            return_predictions: Whether to return prediction details
            
        Returns:
            Dict with 'loss', 'accuracy', and optionally prediction details
        """
        batch_size = encoder_out.size(0)
        device = encoder_out.device

        # ===== NaN Check 1: Encoder output =====
        if torch.isnan(encoder_out).any():
            print(f"[NaN] encoder_out has NaN!")
        if torch.isinf(encoder_out).any():
            print(f"[NaN] encoder_out has Inf!")

        # ===== Validation: Check token IDs are within vocabulary =====
        text_ids_for_embed = text_ids.clone()
        padding_mask = (text_ids == -100)
        text_ids_for_embed[padding_mask] = 0
        
        max_token_id = text_ids_for_embed.max().item()
        if max_token_id >= self.n_vocab:
            print(f"ERROR: Token ID {max_token_id} >= vocab size {self.n_vocab}")
            text_ids_for_embed = torch.clamp(text_ids_for_embed, min=0, max=self.n_vocab - 1)

        # ===== Step 1: Project encoder output to LLM hidden dimension =====
        encoder_out_float = encoder_out.float()
        encoder_embeds = self.enc_to_llm_proj(encoder_out_float)
        
        # ===== NaN Check 2: After projection =====
        if torch.isnan(encoder_embeds).any():
            print(f"[NaN] encoder_embeds after projection has NaN!")
        
        # ===== Step 2: Add learnable audio prompt tokens =====
        audio_prompt = self.audio_prompt.float().expand(batch_size, -1, -1)
        
        # ===== NaN Check 3: Audio prompt =====
        if torch.isnan(audio_prompt).any():
            print(f"[NaN] audio_prompt has NaN!")
        
        encoder_embeds = torch.cat([audio_prompt, encoder_embeds], dim=1)
        
        # ===== Step 3: Add fixed text prompt embeddings =====
        prompt_ids = torch.tensor(self._transcribe_prompt_ids, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        
        with torch.no_grad():
            prompt_embeds = self.llm.get_input_embeddings()(prompt_ids).float()
        
        # ===== NaN Check 4: Prompt embeddings =====
        if torch.isnan(prompt_embeds).any():
            print(f"[NaN] prompt_embeds has NaN!")
        
        encoder_embeds = torch.cat([encoder_embeds, prompt_embeds], dim=1)

        # ===== Step 4: Get target text embeddings (teacher forcing) =====
        text_embeds = self.llm.get_input_embeddings()(text_ids_for_embed).float()
        
        # ===== NaN Check 5: Text embeddings =====
        if torch.isnan(text_embeds).any():
            print(f"[NaN] text_embeds has NaN!")

        # ===== Step 5: Concatenate all embeddings =====
        inputs_embeds = torch.cat([encoder_embeds, text_embeds[:, :-1, :]], dim=1)
        
        # ===== NaN Check 6: Before half conversion =====
        if torch.isnan(inputs_embeds).any():
            print(f"[NaN] inputs_embeds before half() has NaN!")
        if inputs_embeds.abs().max() > 65000:
            print(f"[NaN] inputs_embeds max value {inputs_embeds.abs().max().item()} may overflow in fp16!")
        
        inputs_embeds = inputs_embeds.half()
        
        # ===== NaN Check 7: After half conversion =====
        if torch.isnan(inputs_embeds).any():
            print(f"[NaN] inputs_embeds after half() has NaN!")

        # ===== Step 6: Create attention mask =====
        prompt_len = self.audio_prompt.size(1)
        text_prompt_len = len(self._transcribe_prompt_ids)
        enc_len = encoder_out.size(1) + prompt_len + text_prompt_len
        text_len = text_ids.size(1) - 1
        attention_mask = torch.ones(batch_size, enc_len + text_len, device=device, dtype=torch.float16)

        # ===== Step 7: Create labels for loss computation =====
        labels = torch.full((batch_size, enc_len + text_len), -100, device=device, dtype=torch.long)
        
        # Copy target tokens, preserving -100 padding
        target_tokens = text_ids[:, 1:].clone()
        labels[:, enc_len:enc_len + text_len] = target_tokens[:, :text_len]
        
        # Double-check: mask based on text_lengths AND original -100 padding
        for i in range(batch_size):
            valid_len = min(int(text_lengths[i].item()) - 1, text_len)
            # Ensure positions beyond valid_len are -100
            if valid_len < text_len:
                labels[i, enc_len + valid_len:] = -100

        # ===== Step 8: Forward through LLM =====
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
            use_cache=False,
        )

        loss = outputs.loss
        
        # ===== NaN Check 8: Loss =====
        if torch.isnan(loss):
            print(f"[NaN] LLM output loss is NaN!")
        if torch.isinf(loss):
            print(f"[NaN] LLM output loss is Inf!")

        # ===== Step 9: Compute accuracy (no gradients needed) =====
        with torch.no_grad():
            # Extract logits only for text positions (ignore audio/prompt positions)
            logits = outputs.logits[:, enc_len:, :].detach()  # [batch, text_len, vocab_size]
            predictions = logits.argmax(dim=-1)  # [batch, text_len] - take highest probability token
            
            decoder_target = text_ids[:, 1:].detach()  # Shifted target (what model should predict)
            
            # Create mask: True for valid positions (not padding)
            target_mask = self._create_target_mask(decoder_target, text_lengths - 1)
            # Also exclude -100 padding positions
            target_mask = target_mask & (decoder_target != -100)
            
            # Count correct predictions (where prediction matches target AND position is valid)
            correct = (predictions == decoder_target) & target_mask
            num_valid = target_mask.float().sum()  # Total number of valid positions
            
            # Accuracy = correct predictions / total valid positions
            accuracy = correct.sum().float() / num_valid if num_valid > 0 else torch.tensor(0.0, device=device)

        # ===== Step 10: Prepare output dictionary =====
        result = {
            "loss": loss,
            "accuracy": accuracy.detach(),
            "encoder_out": encoder_out.detach(),
            "encoder_lens": encoder_lens.detach() if torch.is_tensor(encoder_lens) else torch.tensor(encoder_lens, device=device),
        }
        if return_predictions:
            result.update({
                "pred_tokens": predictions.detach(),
                "target_tokens": decoder_target.detach(),
                "target_mask": target_mask.detach(),
            })
        return result

    def _create_target_mask(self, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = target.shape
        mask = torch.arange(seq_len, device=lengths.device)[None, :] < lengths[:, None]
        return mask
    
    @torch.no_grad()
    def generate(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        history_features: Optional[torch.Tensor] = None,
        history_mask: Optional[torch.Tensor] = None,
        max_length: int = 448,
        temperature: float = 0.0,
        beam_size: int = 5,
    ) -> List[str]:
        """
        Perform autoregressive decoding to generate text transcription from audio.
        """
        if self.use_llm_decoder:
            return self._generate_llm(mel, mel_lengths, history_features, history_mask, max_length, temperature)
        else:
            return self._generate_whisper(mel, mel_lengths, history_features, history_mask, max_length, temperature)

    def _generate_whisper(self, mel, mel_lengths, history_features, history_mask, max_length, temperature):
        batch_size = mel.size(0)
        device = mel.device

        encoder_out, encoder_lens = self.encoder(
            mel=mel,
            mel_lengths=mel_lengths,
            history_features=history_features,
            history_mask=history_mask,
        )

        initial_tokens = self._get_initial_tokens(batch_size, device)
        decoder_input = initial_tokens
        max_new_tokens = max_length - initial_tokens.size(1)

        for _ in range(max_new_tokens):
            if decoder_input.size(1) > self.n_text_ctx:
                decoder_input = decoder_input[:, -self.n_text_ctx:]

            logits = self.decoder(decoder_input, encoder_out)
            next_token_logits = logits[:, -1, :] / (temperature if temperature > 0 else 1.0)

            if temperature == 0.0:
                next_tokens = next_token_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_token_logits, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)

            decoder_input = torch.cat([decoder_input, next_tokens], dim=-1)

            if (next_tokens == self.eot_token).all():
                break
        
        transcription = []
        for i in range(batch_size):
            tokens = decoder_input[i].tolist()
            if self.eot_token in tokens:
                tokens = tokens[:tokens.index(self.eot_token)]
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            transcription.append(text)
        
        return transcription

    def _generate_llm(self, mel, mel_lengths, history_features, history_mask, max_length, temperature):
        batch_size = mel.size(0)
        device = mel.device

        encoder_out, encoder_lens = self.encoder(
            mel=mel,
            mel_lengths=mel_lengths,
            history_features=history_features,
            history_mask=history_mask,
        )

        # Project encoder output
        encoder_embeds = self.enc_to_llm_proj(encoder_out)
        
        # Add audio prompt (ensure same device and dtype)
        audio_prompt = self.audio_prompt.to(device=device, dtype=encoder_embeds.dtype).expand(batch_size, -1, -1)
        encoder_embeds = torch.cat([audio_prompt, encoder_embeds], dim=1)
        
        # Add text prompt embeddings
        prompt_ids = torch.tensor(self._transcribe_prompt_ids, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        prompt_embeds = self.llm.get_input_embeddings()(prompt_ids)
        
        # Convert to fp16 for LLM
        encoder_embeds = encoder_embeds.half()
        
        # Combine: [audio_prompt + encoder_embeds + text_prompt]
        encoder_embeds = torch.cat([encoder_embeds, prompt_embeds], dim=1)
        
        enc_len = encoder_embeds.size(1)

        # Start with empty decoder (no BOS - let model generate from audio context)
        decoder_ids = torch.zeros((batch_size, 0), device=device, dtype=torch.long)

        for _ in range(max_length):
            if decoder_ids.size(1) > 0:
                text_embeds = self.llm.get_input_embeddings()(decoder_ids)
                inputs_embeds = torch.cat([encoder_embeds, text_embeds], dim=1)
            else:
                inputs_embeds = encoder_embeds

            outputs = self.llm(inputs_embeds=inputs_embeds, return_dict=True)
            next_token_logits = outputs.logits[:, -1, :] / (temperature if temperature > 0 else 1.0)

            if temperature == 0.0:
                next_tokens = next_token_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_token_logits, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)

            decoder_ids = torch.cat([decoder_ids, next_tokens], dim=-1)

            if (next_tokens == self.eot_token).all():
                break

        transcription = []
        for i in range(batch_size):
            tokens = decoder_ids[i].tolist()
            if self.eot_token in tokens:
                tokens = tokens[:tokens.index(self.eot_token)]
            text = self.llm_tokenizer.decode(tokens, skip_special_tokens=True)
            transcription.append(text)

        return transcription

    def _get_initial_tokens(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.use_llm_decoder:
            if self.sot_token is not None:
                return torch.full((batch_size, 1), self.sot_token, device=device, dtype=torch.long)
            return torch.zeros((batch_size, 0), device=device, dtype=torch.long)
        else:
            initial_tokens = list(self.tokenizer.sot_sequence_including_notimestamps)
            tokens = torch.tensor([initial_tokens] * batch_size, device=device)
            return tokens


