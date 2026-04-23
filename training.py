import argparse
import os
import random

import numpy as np

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from training_utils import (
    build_data_loader,
    count_trainable_parameters,
    create_model,
    run_training_batch,
    run_validation_epoch,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    step: int,
    tag: str,
) -> str:
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, f"checkpoint_{tag}.pt")
    payload = {
        "epoch": epoch,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "seed": args.seed,
        "args": vars(args),
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    *,
    ckpt_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int]:
    if not os.path.exists(ckpt_path):
        raise RuntimeError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" not in payload or "optimizer_state_dict" not in payload:
        raise RuntimeError(f"Invalid checkpoint (missing state dicts): {ckpt_path}")

    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    last_epoch = int(payload.get("epoch", -1))
    step = int(payload.get("step", 0))
    start_epoch = last_epoch + 1
    return start_epoch, step


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")
    print(f"Seed: {args.seed}")

    writer = SummaryWriter(log_dir=args.log_dir)
    print(f"TensorBoard log directory: {args.log_dir}")
    print(f"To monitor training, run: tensorboard --logdir {args.log_dir}")

    train_loader = build_data_loader(args, is_validation=False)
    if train_loader is None:
        raise RuntimeError("Training loader could not be created")

    val_loader = build_data_loader(args, is_validation=True)
    if val_loader is not None:
        print(f"Validation enabled with {len(val_loader)} samples")

    model = create_model(args, device)
    total_params = count_trainable_parameters(model)
    print(f"Total trainable parameters: {total_params:,}")
    writer.add_text("model/parameters", f"Total: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    start_epoch = 0
    step = 0
    if args.resume_from:
        start_epoch, step = load_checkpoint(
            ckpt_path=args.resume_from,
            model=model,
            optimizer=optimizer,
            device=device,
        )
        print(
            f"Resumed from checkpoint: {args.resume_from} "
            f"(start_epoch={start_epoch}, step={step})"
        )

    if start_epoch >= args.epochs:
        print(f"Nothing to do: start_epoch={start_epoch} >= epochs={args.epochs}")
        writer.close()
        return

    oom_retry_count = 0

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_logged_losses = []
        epoch_logged_weighted_losses = []
        epoch_event_tp = 0.0
        epoch_event_fp = 0.0
        epoch_event_fn = 0.0
        epoch_event_matched_iou_sum = 0.0
        epoch_event_matched_count = 0.0
        epoch_event_pred_count = 0.0
        epoch_event_gt_count = 0.0
        for batch in train_loader:
            result = run_training_batch(
                model=model,
                batch=batch,
                args=args,
                device=device,
                optimizer=optimizer,
                criterion=criterion,
                writer=writer,
                step=step,
                oom_retry_count=oom_retry_count,
            )
            oom_retry_count = result["oom_retry_count"]

            if result["skipped"]:
                continue

            epoch_event_tp += float(result.get("event_tp", 0.0))
            epoch_event_fp += float(result.get("event_fp", 0.0))
            epoch_event_fn += float(result.get("event_fn", 0.0))
            epoch_event_matched_iou_sum += float(result.get("event_matched_iou_sum", 0.0))
            epoch_event_matched_count += float(result.get("event_matched_count", 0.0))
            epoch_event_pred_count += float(result.get("event_pred_count", 0.0))
            epoch_event_gt_count += float(result.get("event_gt_count", 0.0))

            if step % args.log_every == 0:
                print(
                    f"epoch {epoch} step {step} "
                    f"loss {result['avg_loss']:.4f} weighted_loss {result['avg_weighted_loss']:.4f}"
                )
                epoch_logged_losses.append(float(result["avg_loss"]))
                epoch_logged_weighted_losses.append(float(result["avg_weighted_loss"]))

            writer.flush()
            step += 1

            if args.max_steps and step >= args.max_steps:
                if epoch_logged_losses:
                    epoch_loss_mean = float(np.mean(epoch_logged_losses))
                    epoch_weighted_loss_mean = float(np.mean(epoch_logged_weighted_losses))
                    writer.add_scalar("train_epoch/loss_mean", epoch_loss_mean, epoch + 1)
                    writer.add_scalar("train_epoch/loss_weighted_mean", epoch_weighted_loss_mean, epoch + 1)
                epoch_event_precision = (
                    epoch_event_tp / (epoch_event_tp + epoch_event_fp)
                    if (epoch_event_tp + epoch_event_fp) > 0
                    else 0.0
                )
                epoch_event_recall = (
                    epoch_event_tp / (epoch_event_tp + epoch_event_fn)
                    if (epoch_event_tp + epoch_event_fn) > 0
                    else 0.0
                )
                epoch_event_f1 = (
                    2.0 * epoch_event_precision * epoch_event_recall / (epoch_event_precision + epoch_event_recall)
                    if (epoch_event_precision + epoch_event_recall) > 0
                    else 0.0
                )
                epoch_event_mean_iou = (
                    epoch_event_matched_iou_sum / epoch_event_matched_count
                    if epoch_event_matched_count > 0
                    else 0.0
                )
                writer.add_scalar("train_epoch/event_precision", epoch_event_precision, epoch + 1)
                writer.add_scalar("train_epoch/event_recall", epoch_event_recall, epoch + 1)
                writer.add_scalar("train_epoch/event_f1", epoch_event_f1, epoch + 1)
                writer.add_scalar("train_epoch/event_mean_iou", epoch_event_mean_iou, epoch + 1)
                writer.add_scalar("train_epoch/event_tp", epoch_event_tp, epoch + 1)
                writer.add_scalar("train_epoch/event_fp", epoch_event_fp, epoch + 1)
                writer.add_scalar("train_epoch/event_fn", epoch_event_fn, epoch + 1)
                writer.add_scalar("train_epoch/event_pred_count", epoch_event_pred_count, epoch + 1)
                writer.add_scalar("train_epoch/event_gt_count", epoch_event_gt_count, epoch + 1)
                last_path = save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    args=args,
                    epoch=epoch,
                    step=step,
                    tag="last",
                )
                print(f"Saved checkpoint: {last_path}")
                writer.close()
                return

        if epoch_logged_losses:
            epoch_loss_mean = float(np.mean(epoch_logged_losses))
            epoch_weighted_loss_mean = float(np.mean(epoch_logged_weighted_losses))
            writer.add_scalar("train_epoch/loss_mean", epoch_loss_mean, epoch + 1)
            writer.add_scalar("train_epoch/loss_weighted_mean", epoch_weighted_loss_mean, epoch + 1)
            if args.debug:
                print(
                    f"epoch {epoch} aggregated logged-loss mean "
                    f"loss {epoch_loss_mean:.4f} weighted_loss {epoch_weighted_loss_mean:.4f}"
                )

        epoch_event_precision = (
            epoch_event_tp / (epoch_event_tp + epoch_event_fp)
            if (epoch_event_tp + epoch_event_fp) > 0
            else 0.0
        )
        epoch_event_recall = (
            epoch_event_tp / (epoch_event_tp + epoch_event_fn)
            if (epoch_event_tp + epoch_event_fn) > 0
            else 0.0
        )
        epoch_event_f1 = (
            2.0 * epoch_event_precision * epoch_event_recall / (epoch_event_precision + epoch_event_recall)
            if (epoch_event_precision + epoch_event_recall) > 0
            else 0.0
        )
        epoch_event_mean_iou = (
            epoch_event_matched_iou_sum / epoch_event_matched_count
            if epoch_event_matched_count > 0
            else 0.0
        )
        writer.add_scalar("train_epoch/event_precision", epoch_event_precision, epoch + 1)
        writer.add_scalar("train_epoch/event_recall", epoch_event_recall, epoch + 1)
        writer.add_scalar("train_epoch/event_f1", epoch_event_f1, epoch + 1)
        writer.add_scalar("train_epoch/event_mean_iou", epoch_event_mean_iou, epoch + 1)
        writer.add_scalar("train_epoch/event_tp", epoch_event_tp, epoch + 1)
        writer.add_scalar("train_epoch/event_fp", epoch_event_fp, epoch + 1)
        writer.add_scalar("train_epoch/event_fn", epoch_event_fn, epoch + 1)
        writer.add_scalar("train_epoch/event_pred_count", epoch_event_pred_count, epoch + 1)
        writer.add_scalar("train_epoch/event_gt_count", epoch_event_gt_count, epoch + 1)

        epoch_num = epoch + 1
        if args.checkpoint_every_epochs > 0 and (epoch_num % args.checkpoint_every_epochs == 0):
            epoch_path = save_checkpoint(
                model=model,
                optimizer=optimizer,
                args=args,
                epoch=epoch,
                step=step,
                tag=f"epoch_{epoch_num:04d}",
            )
            print(f"Saved checkpoint: {epoch_path}")

        should_validate = (
            val_loader is not None
            and args.val_every_epochs > 0
            and (epoch + 1) % args.val_every_epochs == 0
        )
        if not should_validate:
            continue

        assert val_loader is not None
        model.eval()
        val_result = run_validation_epoch(
            model=model,
            loader=val_loader,
            args=args,
            device=device,
            criterion=criterion,
        )

        if val_result["loss"] is None:
            print(f"epoch {epoch} validation skipped (no chunks)")
        else:
            writer.add_scalar("val/loss", val_result["loss"], step)
            writer.add_scalar("val/loss_weighted", val_result["weighted_loss"], step)
            if val_result.get("event_precision") is not None:
                writer.add_scalar("val/event_precision", val_result["event_precision"], epoch + 1)
                writer.add_scalar("val/event_recall", val_result["event_recall"], epoch + 1)
                writer.add_scalar("val/event_f1", val_result["event_f1"], epoch + 1)
                writer.add_scalar("val/event_mean_iou", val_result["event_mean_iou"], epoch + 1)
                writer.add_scalar("val/event_tp", val_result["event_tp"], epoch + 1)
                writer.add_scalar("val/event_fp", val_result["event_fp"], epoch + 1)
                writer.add_scalar("val/event_fn", val_result["event_fn"], epoch + 1)
                writer.add_scalar("val/event_pred_count", val_result["event_pred_count"], epoch + 1)
                writer.add_scalar("val/event_gt_count", val_result["event_gt_count"], epoch + 1)
            print(
                f"epoch {epoch} validation loss {val_result['loss']:.4f} "
                f"weighted_loss {val_result['weighted_loss']:.4f}"
            )
            if val_result.get("event_f1") is not None:
                print(
                    f"epoch {epoch} event metrics "
                    f"precision {val_result['event_precision']:.4f} "
                    f"recall {val_result['event_recall']:.4f} "
                    f"f1 {val_result['event_f1']:.4f} "
                    f"mean_iou {val_result['event_mean_iou']:.4f}"
                )
        writer.flush()

    last_path = save_checkpoint(
        model=model,
        optimizer=optimizer,
        args=args,
        epoch=max(0, args.epochs - 1),
        step=step,
        tag="last",
    )
    print(f"Saved checkpoint: {last_path}")
    writer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN + Transformer on DCASE features")
    parser.add_argument("--audio-root", default="./dcase2024t5_dataset/Development_set/Development_Set/Training_Set")
    parser.add_argument("--label-root", default="./dcase2024t5_dataset/Development_set_annotations/Development_Set_annotations/Training_Set")
    parser.add_argument("--val-audio-root", default="./dcase2024t5_dataset/Development_set/Development_Set/Validation_Set")
    parser.add_argument("--val-label-root", default="./dcase2024t5_dataset/Development_set_annotations/Development_Set_annotations/Validation_Set")
    parser.add_argument("--target-species", default=None)
    parser.add_argument("--seed", type=int, default=42, help="Global random seed for reproducibility")
    parser.add_argument("--n-context-segments", type=int, default=25)
    parser.add_argument(
        "--context-mode",
        choices=["equal_count", "fixed_width_random"],
        default="fixed_width_random",
        help="Context segmentation mode: equal_count keeps old behavior, fixed_width_random uses equal-width segments and random sampling",
    )
    parser.add_argument(
        "--context-segment-frames",
        type=int,
        default=8,
        help="Frame width for fixed_width_random context segments",
    )
    parser.add_argument("--sample-rate", type=int, default=22500, help="Optional audio resample rate; omit to keep native sample rates")
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument("--num-encoder-layers", type=int, default=1)
    parser.add_argument("--num-decoder-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--val-every-epochs", type=int, default=1, help="Run validation every N epochs; 0 disables validation")
    parser.add_argument("--val-max-steps", type=int, default=128, help="Max validation samples per validation run; 0 uses full set")
    parser.add_argument("--val-event-pred-threshold", type=float, default=0.5, help="Prediction threshold on sigmoid(logits) for event extraction")
    parser.add_argument("--val-event-target-threshold", type=float, default=0.5, help="Target threshold for ground-truth event extraction")
    parser.add_argument("--val-event-iou-threshold", type=float, default=0.5, help="Minimum IoU to consider prediction/ground-truth event as match candidate")
    parser.add_argument("--val-event-min-len", type=int, default=1, help="Minimum event length in query segments for validation event metric")
    parser.add_argument("--log-dir", default="./runs/training", help="TensorBoard log directory")
    parser.add_argument("--allow-empty-context", action="store_true", default=False)
    parser.add_argument("--cpu", action="store_true", default=False)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--query-chunk-size", type=int, default=1024, help="Chunk size for processing query segments to avoid CUDA OOM")
    parser.add_argument("--min-query-chunk-size", type=int, default=8, help="Minimum chunk size when auto-reducing on CUDA OOM")
    parser.add_argument("--max-query-segments", type=int, default=4096, help="Cap query segments per sample; 0 disables clipping")
    parser.add_argument(
        "--max-segment-frames",
        type=int,
        default=128,
        help="Cap per-segment spectrogram width before CNN (0 disables downsampling)",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm; <=0 disables clipping")
    parser.add_argument("--checkpoint-dir", default="./checkpoints", help="Directory where checkpoints are saved")
    parser.add_argument("--checkpoint-every-epochs", type=int, default=10, help="Save a checkpoint every N epochs; 0 disables periodic checkpointing")
    parser.add_argument("--resume-from", default="./checkpoints/checkpoint_epoch_0100.pt", help="Path to a checkpoint file to resume training from")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not os.path.exists(args.audio_root):
        raise RuntimeError(f"Audio root not found: {args.audio_root}")
    if not os.path.exists(args.label_root):
        raise RuntimeError(f"Label root not found: {args.label_root}")
    train(args)
