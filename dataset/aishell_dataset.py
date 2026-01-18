import os
import torch
import whisper
from torch.utils.data import Dataset


class AIShellDataset(Dataset):
    def __init__(self, data_dir, tokenizer, max_audio_seconds=30.0, num_latents=32):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        # Reserve space for perceiver latents (1500 max - num_latents)
        # After conv: frames = audio_seconds * 100 / 2 = audio_seconds * 50
        # So max_audio_seconds = (1500 - num_latents) / 50
        max_frames = 1500 - num_latents  # e.g., 1500 - 32 = 1468
        safe_max_seconds = max_frames / 50  # e.g., 1468 / 50 = 29.36 seconds
        self.max_audio_seconds = min(max_audio_seconds, safe_max_seconds)
        print(f"Max audio seconds adjusted to {self.max_audio_seconds:.1f}s to fit positional embeddings")
        
        self.max_audio_frames = int(self.max_audio_seconds * 100)
        self.max_mel_len = int(self.max_audio_seconds * 100)  # 3000 frames for 30s
        
        # Check if this is a Whisper tokenizer or LLM tokenizer
        self.is_whisper_tokenizer = hasattr(tokenizer, 'sot_sequence_including_notimestamps')
        
        if self.is_whisper_tokenizer:
            self.sot_sequence = list(tokenizer.sot_sequence_including_notimestamps)
            self.eot_token = tokenizer.eot
        else:
            # LLM tokenizer (e.g., Qwen2)
            self.sot_sequence = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
            self.eot_token = tokenizer.eos_token_id
        
        # Load wav.scp and text
        self.samples = []
        wav_scp = os.path.join(data_dir, "wav.scp")
        text_file = os.path.join(data_dir, "text")
        
        wav_paths = {}
        with open(wav_scp, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    wav_paths[parts[0]] = parts[1]
        
        transcripts = {}
        with open(text_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    transcripts[parts[0]] = parts[1]
        
        for uid in wav_paths:
            if uid in transcripts:
                self.samples.append((uid, wav_paths[uid], transcripts[uid]))

        # Print dataset statistics
        print(f"Loaded {len(self.samples)} samples from {data_dir}")
        print(f"Max audio: {self.max_audio_seconds:.1f}s = {self.max_mel_len} mel frames = {self.max_mel_len // 2} encoder frames")
        print(f"With {num_latents} perceiver latents: total seq_len = {self.max_mel_len // 2 + num_latents}")

    def __len__(self):
        return len(self.samples)

    def _load_mel(self, wav_path):
        """Load audio and convert to mel spectrogram."""
        try:
            audio = whisper.load_audio(wav_path)
            
            # Calculate actual audio duration before padding/trimming
            actual_seconds = len(audio) / 16000
            actual_frames_after_conv = int(actual_seconds * 50)  # frames after 2x conv stride
            
            # Log if audio is close to or exceeds limit
            if actual_seconds > self.max_audio_seconds * 0.95:
                print(f"Long audio: {wav_path} is {actual_seconds:.1f}s ({actual_frames_after_conv} encoder frames)")
            
            audio = whisper.pad_or_trim(audio, int(self.max_audio_seconds * 16000))
            mel = whisper.log_mel_spectrogram(audio)
            return mel
        except Exception as e:
            print(f"Error loading audio {wav_path}: {e}")
            return None

    def _extract_speaker_id(self, utt_id):
        """
        Extract speaker ID from utterance ID.
        AISHELL format: BAC009S0002W0122 -> speaker ID is S0002
        """
        try:
            start = utt_id.index('S')
            end = utt_id.index('W')
            return utt_id[start:end]  # Returns "S0002"
        except ValueError:
            # Fallback: use first part or entire utt_id
            return utt_id.split('-')[0] if '-' in utt_id else utt_id[:10]

    def __getitem__(self, idx):
        try:
            utt_id, wav_path, text = self.samples[idx]
            
            # Extract speaker ID for history tracking
            speaker_id = self._extract_speaker_id(utt_id)
            
            # Skip empty text samples
            if not text or len(text.strip()) == 0:
                print(f"Warning: Empty text for {utt_id}, skipping...")
                return None
            
            # Load and process audio
            mel = self._load_mel(wav_path)
            if mel is None:
                return None
            
            # Get actual mel length before padding (for accurate length tracking)
            actual_mel_length = mel.shape[-1]
            
            # Pad/trim to fixed length for batching
            mel = whisper.pad_or_trim(mel, self.max_mel_len)
            
            # Use actual length (capped at max) for mel_length
            mel_length = min(actual_mel_length, self.max_mel_len)
            
            # Tokenize text - ensure we have content
            if hasattr(self.tokenizer, 'encode'):
                # LLM tokenizer
                text_ids = self.tokenizer.encode(text, add_special_tokens=False)
                # Add EOS token at the end
                eos_token = self.tokenizer.eos_token_id
                text_ids = text_ids + [eos_token]
            else:
                # Whisper tokenizer
                text_ids = self.tokenizer.encode(text)
            
            # Skip if tokenization failed or only has EOS
            if len(text_ids) <= 1:
                print(f"Warning: Tokenization produced <= 1 token for {utt_id}: '{text}'")
                return None
            
            text_ids = torch.tensor(text_ids, dtype=torch.long)
            
            # Return speaker_id and utt_id for history management
            return mel, mel_length, text_ids, len(text_ids), speaker_id, utt_id
            
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            return None
