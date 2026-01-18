import torch
import threading
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


class SpeakerHistoryManager:
    """
    Manages and retrieves historical features for speakers during training and inference.
    Stores encoder features from previous utterances for speaker adaptation via Perceiver.
    """

    def __init__(
        self,
        max_utterances: int = 5,
        max_frames: int = 3000,
        feature_dim: int = 1024,
    ):
        self.max_utterances = max_utterances
        self.max_frames = max_frames
        self.feature_dim = feature_dim

        # speaker_id -> list of (utt_id, features) tuples
        self.history: Dict[str, List[Tuple[str, torch.Tensor]]] = defaultdict(list)
        self.lock = threading.Lock()
    
    def add(
        self, 
        speaker_id: str, 
        utt_id: str,
        features: torch.Tensor
    ):
        """
        Add features for a single utterance to speaker history.
        
        Args:
            speaker_id: Speaker identifier
            utt_id: Utterance identifier (to avoid duplicates)
            features: [seq_len, feature_dim] encoder output features
        """
        with self.lock:
            # Check if this utterance already exists
            existing_utt_ids = [uid for uid, _ in self.history[speaker_id]]
            if utt_id in existing_utt_ids:
                return  # Skip duplicate
            
            feat_cpu = features.detach().cpu()
            self.history[speaker_id].append((utt_id, feat_cpu))

            if len(self.history[speaker_id]) > self.max_utterances:
                self.history[speaker_id].pop(0)
    
    def update_batch(
        self,
        speaker_ids: List[str],
        utt_ids: List[str],
        features: torch.Tensor,
        feature_lens: torch.Tensor
    ):
        """
        Update history with a batch of utterance features.
        
        Args:
            speaker_ids: List of speaker IDs
            utt_ids: List of utterance IDs
            features: [batch, seq_len, feature_dim] encoder output features
            feature_lens: [batch] actual lengths of each feature sequence
        """
        features_cpu = features.detach().cpu()
        
        for i, (sid, uid) in enumerate(zip(speaker_ids, utt_ids)):
            # Extract valid features (remove padding)
            valid_len = int(feature_lens[i].item())
            feat = features_cpu[i, :valid_len, :].clone()
            self.add(sid, uid, feat)
    
    def get(
        self,
        speaker_id: str,
        device: torch.device
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Get history features for a single speaker.
        
        Returns:
            history_features: [1, total_frames, feature_dim] or None
            history_mask: [1, total_frames] boolean mask or None
        """
        with self.lock:
            if speaker_id not in self.history or len(self.history[speaker_id]) == 0:
                return None, None
            
            features_list = []
            total_frames = 0

            for utt_id, feat in self.history[speaker_id]:
                if total_frames + feat.size(0) < self.max_frames:
                    features_list.append(feat)
                    total_frames += feat.size(0)
                else:
                    remaining = self.max_frames - total_frames
                    if remaining > 0:
                        features_list.append(feat[:remaining])
                        total_frames += remaining
                    break
            
            if not features_list:
                return None, None
            
            history_features = torch.cat(features_list, dim=0).unsqueeze(0).to(device)
            history_mask = torch.ones(1, total_frames, dtype=torch.bool, device=device)

            return history_features, history_mask
    
    def get_batch(
        self,
        speaker_ids: List[str],
        device: torch.device,
        verbose: bool = False
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Get history features for a batch of speakers.
        
        Args:
            speaker_ids: List of speaker IDs in the batch
            device: Device to place tensors on
            verbose: If True, print history usage statistics
            
        Returns:
            history_features: [batch, max_len, feature_dim] or None if no history
            history_mask: [batch, max_len] boolean mask or None
        """
        batch_features = []
        batch_lengths = []
        batch_utt_counts = []  # Track number of utterances per speaker
        has_any_history = False

        for speaker_id in speaker_ids:
            features, mask = self.get(speaker_id, device)
            num_utts = self.num_utterances(speaker_id)
            batch_utt_counts.append(num_utts)
            
            if features is not None:
                batch_features.append(features.squeeze(0))
                batch_lengths.append(features.size(1))
                has_any_history = True
            else:
                # Placeholder for speakers without history
                batch_features.append(None)
                batch_lengths.append(0)
        
        # Print history statistics
        if verbose:
            speakers_with_history = sum(1 for l in batch_lengths if l > 0)
            total_speakers = len(speaker_ids)
            total_frames = sum(batch_lengths)
            total_utts = sum(batch_utt_counts)
            print(f"[HistoryManager] Batch stats: "
                  f"{speakers_with_history}/{total_speakers} speakers have history, "
                  f"total {total_utts} utterances, {total_frames} frames")
            
            # Detailed per-speaker info (only if verbose and has history)
            if has_any_history:
                for sid, num_utts, num_frames in zip(speaker_ids, batch_utt_counts, batch_lengths):
                    if num_frames > 0:
                        print(f"  - Speaker {sid}: {num_utts} utterances, {num_frames} frames")
        
        # If no speaker has history, return None
        if not has_any_history:
            return None, None
        
        max_len = max(batch_lengths)
        if max_len == 0:
            return None, None
            
        padded = []
        masks = []

        for feat, length in zip(batch_features, batch_lengths):
            if feat is None or length == 0:
                # No history for this speaker - use zeros
                padded.append(torch.zeros(max_len, self.feature_dim, device=device))
                masks.append(torch.zeros(max_len, dtype=torch.bool, device=device))
            else:
                if feat.size(0) < max_len:
                    pad = torch.zeros(max_len - feat.size(0), self.feature_dim, device=device)
                    feat = torch.cat([feat, pad], dim=0)
                padded.append(feat)
                mask = torch.zeros(max_len, dtype=torch.bool, device=device)
                mask[:length] = True
                masks.append(mask)
        
        return torch.stack(padded), torch.stack(masks)

    def print_stats(self):
        """Print overall history manager statistics."""
        with self.lock:
            total_speakers = len(self.history)
            total_utterances = sum(len(utts) for utts in self.history.values())
            total_frames = sum(
                sum(feat.size(0) for _, feat in utts) 
                for utts in self.history.values()
            )
            print(f"[HistoryManager] Overall stats: "
                  f"{total_speakers} speakers, "
                  f"{total_utterances} utterances, "
                  f"{total_frames} total frames stored")

    def clear(self, speaker_id: Optional[str] = None):
        """Clear history for a specific speaker or all speakers."""
        with self.lock:
            if speaker_id:
                self.history.pop(speaker_id, None)
            else:
                self.history.clear()
    
    def num_speakers(self) -> int:
        """Return number of speakers with history."""
        with self.lock:
            return len(self.history)
    
    def num_utterances(self, speaker_id: str) -> int:
        """Return number of utterances stored for a speaker."""
        with self.lock:
            return len(self.history.get(speaker_id, []))