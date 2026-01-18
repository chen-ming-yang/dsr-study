import torch


def collate_fn(batch):
    """
    Collate function that handles None samples and speaker IDs.
    
    Expected input per sample: (mel, mel_length, text_ids, text_length, speaker_id, utt_id)
    """
    # Filter out None samples
    batch = [b for b in batch if b is not None]
    
    if len(batch) == 0:
        return None
    
    # Unpack batch - now includes speaker_id and utt_id
    mels, mel_lens, text_ids, text_lens, speaker_ids, utt_ids = zip(*batch)
    
    # Stack mels
    mels = torch.stack(mels, dim=0)
    mel_lens = torch.tensor(mel_lens, dtype=torch.long)
    
    # Pad text_ids to same length
    max_text_len = max(text_lens)
    padded_text_ids = []
    for tid in text_ids:
        pad_len = max_text_len - len(tid)
        if pad_len > 0:
            # Use -100 for padding (ignored in cross-entropy loss)
            tid = torch.cat([tid, torch.full((pad_len,), -100, dtype=torch.long)])
        padded_text_ids.append(tid)
    text_ids = torch.stack(padded_text_ids, dim=0)
    text_lens = torch.tensor(text_lens, dtype=torch.long)
    
    # speaker_ids and utt_ids remain as lists of strings
    return mels, mel_lens, text_ids, text_lens, list(speaker_ids), list(utt_ids)
