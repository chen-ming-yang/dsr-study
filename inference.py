import torch
import whisper
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm
from models.asr_model import DysarthriaASRModel

def load_audio_sample(wav_path):
    # Load audio, pad/trim to 30s, compute log mel spectrogram
    audio = whisper.load_audio(wav_path)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio)
    return mel

def _wer_tokens(text: str):
    text = text.strip()
    if not text:
        return []
    # Use word-level if spaces exist; otherwise fall back to char-level.
    return text.split() if " " in text else list(text)

def compute_wer(ref: str, hyp: str) -> float:
    ref_words = _wer_tokens(ref)
    hyp_words = _wer_tokens(hyp)
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0

    # Levenshtein distance
    dp = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        dp[i][0] = i
    for j in range(len(hyp_words) + 1):
        dp[0][j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )
    return dp[-1][-1] / len(ref_words)

def inference():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    parser.add_argument("--num_workers", type=int, default=8, help="Threads for parallel audio loading")
    parser.add_argument("--whisper_model", type=str, default="base", help="Whisper model size")
    parser.add_argument("--checkpoint", type=str, default="/root/autodl-tmp/cmy/espnet/myasr/output/dysarthria_asr_aishell.pth")
    parser.add_argument("--test_data_dir", type=str, default="/root/autodl-tmp/cmy/espnet/egs2/aishell/asr1/data/test")
    parser.add_argument("--output_file", type=str, default="inference_results.txt", help="Path to save inference log")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load Model
    print("Loading model...")
    model = DysarthriaASRModel(whisper_model=args.whisper_model)
    
    if os.path.exists(args.checkpoint):
        print(f"Loading weights from {args.checkpoint}...")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    else:
        print(f"Checkpoint {args.checkpoint} not found. Using pre-trained backbone.")

    model.to(device)
    model.eval()
    
    # 2. Setup Test Data Source
    wav_scp = os.path.join(args.test_data_dir, "wav.scp")
    text_file = os.path.join(args.test_data_dir, "text")

    samples = []
    
    if os.path.exists(wav_scp) and os.path.exists(text_file):
        # Parse data files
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
        
        common_ids = list(set(wav_paths.keys()) & set(transcripts.keys()))
        print(f"Found {len(common_ids)} samples in test set.")
        
        # Use all samples for evaluation (stable order)
        for uid in sorted(common_ids):
            samples.append((wav_paths[uid], transcripts[uid]))
    else:
        print(f"Test data not found at {args.test_data_dir}. Please check paths.")
        return

    # 3. Parallel audio loading
    print(f"\nLoading {len(samples)} audio files with {args.num_workers} workers...")

    def _load_item(item):
        wav_path, ground_truth = item
        try:
            mel = load_audio_sample(wav_path)
            return wav_path, ground_truth, mel
        except Exception as e:
            return wav_path, ground_truth, None

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        loaded = list(tqdm(ex.map(_load_item, samples), total=len(samples), desc="Loading audio"))

    # Filter failed loads
    loaded = [(w, g, m) for w, g, m in loaded if m is not None]
    print(f"Successfully loaded {len(loaded)} samples.")

    # 4. Batched inference
    print(f"\nRunning batched inference (batch_size={args.batch_size})...\n")

    total_wer = 0.0
    count = 0
    results = []

    with torch.inference_mode():
        for b in tqdm(range(0, len(loaded), args.batch_size), desc="Inference"):
            batch = loaded[b : b + args.batch_size]
            mels = [x[2] for x in batch]
            lengths = [m.shape[-1] for m in mels]
            max_len = max(lengths)

            # Pad to max length in batch
            padded = []
            for m in mels:
                if m.shape[-1] < max_len:
                    pad = torch.zeros(m.shape[0], max_len - m.shape[-1])
                    m = torch.cat([m, pad], dim=-1)
                padded.append(m)

            mel_batch = torch.stack(padded).to(device)
            mel_lengths = torch.tensor(lengths, device=device)

            transcriptions = model.generate(
                mel=mel_batch,
                mel_lengths=mel_lengths,
                max_length=448,
                beam_size=5
            )

            for (wav_path, ground_truth, _), hypothesis in zip(batch, transcriptions):
                wer = compute_wer(ground_truth, hypothesis)
                total_wer += wer
                count += 1
                results.append((wav_path, ground_truth, hypothesis, wer))

    # 5. Print results and write to file
    with open(args.output_file, "w", encoding="utf-8") as f:
        for i, (wav_path, ground_truth, hypothesis, wer) in enumerate(results, 1):
            lines = [
                f"Sample {i}:",
                f"  Audio: {wav_path}",
                f"  REF  : {ground_truth}",
                f"  HYP  : {hypothesis}",
                f"  WER  : {wer:.4f}",
                "-" * 60,
            ]
            for line in lines:
                print(line)
                f.write(line + "\n")

        if count > 0:
            summary = f"\nAverage WER: {total_wer / count:.4f}"
            print(summary)
            f.write(summary + "\n")

    print(f"\nResults saved to {args.output_file}")

if __name__ == "__main__":
    inference()
