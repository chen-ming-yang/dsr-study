import os
# Set HuggingFace cache/offline settings before other imports
# os.environ["HF_HUB_OFFLINE"] = "1"  # Use cached models only
os.environ["HF_HOME"] = "/root/autodl-tmp/cmy/espnet/myasr/download"  # Custom cache location
# os.environ["TRANSFORMERS_CACHE"] = "/your/custom/cache/path"

import torch
import torch.optim as optim
import os
import argparse
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from models.asr_model import DysarthriaASRModel
from dataset.aishell_dataset import AIShellDataset
from dataset.collate import collate_fn
from tqdm.auto import tqdm
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR
from models.history_manager import SpeakerHistoryManager

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument(
        "--whisper_model",
        type=str,
        default="base",
        help="Whisper backbone (e.g., tiny, base, small, medium, large)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/root/autodl-tmp/cmy/espnet/myasr/output",
        help="Directory to save checkpoints and final model"
    )
    parser.add_argument("--enable_lora", action="store_true", default=True, help="Enable LoRA fine-tuning")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="query,key,value,out",
        help="Comma-separated target module names for LoRA"
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing to save GPU memory"
    )
    parser.add_argument(
        "--max_audio_seconds",
        type=float,
        default=28.0,  # Reduced from 30.0 to leave room for perceiver latents
        help="Max audio length in seconds (shorter reduces GPU memory)"
    )
    parser.add_argument("--log_predictions", action="store_true", help="Log predicted vs target text samples")
    parser.add_argument("--log_pred_every", type=int, default=3  , help="Steps between prediction logs")
    parser.add_argument("--log_pred_samples", type=int, default=999, help="Number of samples to log each time")
    args = parser.parse_args()

    # Try without mixed precision first to debug
    ddp_kwargs = DistributedDataParallelKwargs(broadcast_buffers=False, find_unused_parameters=True)
    accelerator = Accelerator(mixed_precision="no", kwargs_handlers=[ddp_kwargs])  # Changed to "no"
    
    # 1. Initialize Model with configurable backbone
    model = DysarthriaASRModel(
        whisper_model=args.whisper_model,
        freeze_decoder=False,
        enable_lora=args.enable_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=[m.strip() for m in args.lora_target_modules.split(",") if m.strip()],
        gradient_checkpointing=args.gradient_checkpointing,
    )

    if args.resume:
        if os.path.isfile(args.resume):
            print(f"Loading checkpoint '{args.resume}'")
            checkpoint = torch.load(args.resume, map_location="cpu") # Load to CPU first to avoid OOM
            model.load_state_dict(checkpoint)
        else:
            print(f"No checkpoint found at '{args.resume}'")
    model.train()
    
    # 2. Setup Data
    train_data_dir = "/root/autodl-tmp/cmy/espnet/egs2/aishell/asr1/data/train"
    if not os.path.exists(train_data_dir):
        print(f"Warning: {train_data_dir} not found.")
        return 

    os.makedirs(args.output_dir, exist_ok=True)

    # Access tokenizer before wrapping with Accelerator
    tokenizer = model.tokenizer
    dataset = AIShellDataset(train_data_dir, tokenizer, max_audio_seconds=args.max_audio_seconds)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True  # helps non_blocking transfers to GPU
    )
    
    # 3. Setup Optimizer - reduce learning rate to prevent NaN
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)  # Reduced from 1e-3
    
    # Warmup scheduler - slower warmup
    warmup_steps = 500
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)

    # Initialize history manager BEFORE accelerator.prepare() 
    # so we can access model.encoder_dim directly
    history_manager = SpeakerHistoryManager(
        max_utterances=5,
        feature_dim=model.encoder_dim
    )

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    tokenizer = accelerator.unwrap_model(model).tokenizer
    
    # 4. Training Loop
    accelerator.print(f"Starting training with batch size {args.batch_size}...")
    for epoch in range(args.epochs):
        total_loss = 0
        progress = tqdm(
            dataloader,
            desc=f"Epoch {epoch+1}/{args.epochs}",
            disable=not accelerator.is_main_process,
        )
        for i, batch in enumerate(progress):
            # Skip empty batches
            if batch is None:
                continue
                
            mels, mel_lens, text_ids, text_lens, speaker_ids, utt_ids = batch
            
            # Skip if batch has no valid samples
            if mels.size(0) == 0:
                continue
            
            # Get history features for speakers in this batch
            # Print stats every 100 steps
            verbose = (i % 20 == 0) and accelerator.is_main_process
            history_features, history_mask = history_manager.get_batch(
                speaker_ids, device=mels.device, verbose=verbose
            )
            
            # Print overall stats periodically
            if i % 20 == 0 and accelerator.is_main_process:
                history_manager.print_stats()

            optimizer.zero_grad()
            
            outputs = model(
                mel=mels,
                mel_lengths=mel_lens,
                text_ids=text_ids,
                text_lengths=text_lens,
                history_features=history_features,
                history_mask=history_mask,
                return_predictions=args.log_predictions,
            )

            loss = outputs["loss"]
            
            # Check for NaN loss
            if torch.isnan(loss):
                accelerator.print(f"WARNING: NaN loss at step {i}, skipping...")
                continue
            
            # Remove retain_graph - it's causing issues
            accelerator.backward(loss)
            
            # Monitor gradients every 20 steps
            if i % 20 == 0 and accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                grad_info = []
                
                # Check enc_to_llm_proj
                if hasattr(unwrapped, 'enc_to_llm_proj'):
                    if unwrapped.enc_to_llm_proj.weight.grad is not None:
                        g = unwrapped.enc_to_llm_proj.weight.grad.norm().item()
                        grad_info.append(f"proj: {g:.6f}")
                    else:
                        grad_info.append("proj: NO GRAD")
                
                # Check audio_prompt
                if hasattr(unwrapped, 'audio_prompt'):
                    if unwrapped.audio_prompt.grad is not None:
                        g = unwrapped.audio_prompt.grad.norm().item()
                        grad_info.append(f"audio_prompt: {g:.6f}")
                    else:
                        grad_info.append("audio_prompt: NO GRAD")
                
                # Check perceiver
                if hasattr(unwrapped, 'encoder') and hasattr(unwrapped.encoder, 'perceiver'):
                    perceiver = unwrapped.encoder.perceiver
                    if hasattr(perceiver, 'latents') and perceiver.latents.grad is not None:
                        g = perceiver.latents.grad.norm().item()
                        grad_info.append(f"perceiver_latents: {g:.6f}")
                    else:
                        grad_info.append("perceiver_latents: NO GRAD")
                
                accelerator.print(f"[Gradients] {', '.join(grad_info)}")

            # Gradient clipping
            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            warmup_scheduler.step()

            # Gather loss before clearing outputs
            gathered_loss = accelerator.gather(loss.detach()).mean().item()
            total_loss += gathered_loss
            
            # Get accuracy before clearing
            acc = outputs.get("accuracy", None)
            if acc is not None:
                acc = accelerator.gather(acc.detach() if torch.is_tensor(acc) else torch.tensor(acc, device=loss.device)).mean().item()
            
            # Log predictions before clearing outputs
            if args.log_predictions and (i % args.log_pred_every == 0) and accelerator.is_main_process:
                pred_tokens = outputs["pred_tokens"][: args.log_pred_samples].detach().cpu().tolist()
                target_tokens = outputs["target_tokens"][: args.log_pred_samples].detach().cpu().tolist()
                target_mask = outputs["target_mask"][: args.log_pred_samples].detach().cpu().tolist()
                for idx, (pt, tt, tm) in enumerate(zip(pred_tokens, target_tokens, target_mask)):
                    valid_len = sum(tm)
                    pred_text = tokenizer.decode(pt[:valid_len], skip_special_tokens=True)
                    target_text = tokenizer.decode(tt[:valid_len], skip_special_tokens=True)
                    accelerator.print(f"[sample {idx}] pred_ids  : {pt[:valid_len]}")
                    accelerator.print(f"[sample {idx}] target_ids: {tt[:valid_len]}")
                    accelerator.print(f"[sample {idx}] pred_text : {pred_text}")
                    accelerator.print(f"[sample {idx}] gold_text : {target_text}")
                    accelerator.print(f"[sample {idx}] valid_len : {valid_len}")
                    accelerator.print("-" * 60)
            
            # Update history with current batch encoder outputs BEFORE deleting outputs
            if "encoder_out" in outputs and "encoder_lens" in outputs:
                history_manager.update_batch(
                    speaker_ids, utt_ids,
                    outputs["encoder_out"], outputs["encoder_lens"]
                )
            
            # Clear outputs immediately after use
            del outputs
            del loss
            
            if i % 10 == 0:
                if acc is not None:
                    accelerator.print(f"Epoch {epoch+1} Step {i} Loss: {gathered_loss:.4f}, Acc: {acc:.2f}")
                    progress.set_postfix(loss=f"{gathered_loss:.4f}", acc=f"{acc:.2f}")
                else:
                    accelerator.print(f"Epoch {epoch+1} Step {i} Loss: {gathered_loss:.4f}")
                    progress.set_postfix(loss=f"{gathered_loss:.4f}")

        accelerator.print(f"Epoch {epoch+1} Avg Loss: {total_loss / len(dataloader):.4f}")
        
        if (epoch + 1) % 5 == 0:
            ckpt_path = os.path.join(args.output_dir, f"dysarthria_asr_aishell_epoch{epoch+1}.pth")
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                torch.save(unwrapped.state_dict(), ckpt_path)
                print(f"Checkpoint saved: {ckpt_path}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        final_path = os.path.join(args.output_dir, "dysarthria_asr_aishell.pth")
        torch.save(unwrapped.state_dict(), final_path)
        print("Model saved.")


if __name__ == "__main__":
    train()
