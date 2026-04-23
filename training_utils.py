import argparse
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from cnn_features import SimpleCNN
from transformer_model import TorchTransformerClassifier
from training_modules import DcaseTargetDataset, collate_variable_segments


def _sequence_to_events(values: np.ndarray, threshold: float, min_len: int = 1) -> List[Tuple[int, int]]:
    if values.size == 0:
        return []
    active = values >= threshold
    events: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for idx, is_active in enumerate(active):
        if is_active and start is None:
            start = idx
        elif (not is_active) and start is not None:
            if idx - start >= min_len:
                events.append((start, idx))
            start = None
    if start is not None and (len(active) - start) >= min_len:
        events.append((start, len(active)))
    return events


def _event_iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return float(inter / max(1, union))


def _max_bipartite_matching(adjacency: List[List[int]], n_right: int) -> List[Tuple[int, int]]:
    """Find maximum-cardinality matching for a bipartite graph (left->right adjacency)."""

    match_right = [-1] * n_right

    def _dfs(left_idx: int, seen: List[bool]) -> bool:
        for right_idx in adjacency[left_idx]:
            if seen[right_idx]:
                continue
            seen[right_idx] = True
            if match_right[right_idx] == -1 or _dfs(match_right[right_idx], seen):
                match_right[right_idx] = left_idx
                return True
        return False

    for left_idx in range(len(adjacency)):
        _dfs(left_idx, [False] * n_right)

    pairs: List[Tuple[int, int]] = []
    for right_idx, left_idx in enumerate(match_right):
        if left_idx != -1:
            pairs.append((left_idx, right_idx))
    return pairs


def evaluate_event_detection(
    pred_probs: np.ndarray,
    target_values: np.ndarray,
    *,
    pred_threshold: float,
    target_threshold: float,
    iou_threshold: float,
    min_event_len: int,
) -> Dict[str, float]:
    pred_events = _sequence_to_events(pred_probs, pred_threshold, min_len=min_event_len)
    gt_events = _sequence_to_events(target_values, target_threshold, min_len=min_event_len)

    if not pred_events and not gt_events:
        return {
            "tp": 0.0,
            "fp": 0.0,
            "fn": 0.0,
            "matched_iou_sum": 0.0,
            "matched_count": 0.0,
            "pred_events": 0.0,
            "gt_events": 0.0,
        }

    iou_matrix: List[List[float]] = []
    adjacency: List[List[int]] = []
    for pred_event in pred_events:
        row = [_event_iou(pred_event, gt_event) for gt_event in gt_events]
        iou_matrix.append(row)
        valid_targets = [j for j, iou in enumerate(row) if iou >= iou_threshold]
        valid_targets.sort(key=lambda j: row[j], reverse=True)
        adjacency.append(valid_targets)

    matches = _max_bipartite_matching(adjacency, len(gt_events)) if gt_events else []
    tp = float(len(matches))
    fp = float(max(0, len(pred_events) - len(matches)))
    fn = float(max(0, len(gt_events) - len(matches)))
    matched_iou_sum = float(sum(iou_matrix[i][j] for i, j in matches))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "matched_iou_sum": matched_iou_sum,
        "matched_count": float(len(matches)),
        "pred_events": float(len(pred_events)),
        "gt_events": float(len(gt_events)),
    }


def build_data_loader(args: argparse.Namespace, *, is_validation: bool) -> Optional[DataLoader]:
    audio_root = args.val_audio_root if is_validation else args.audio_root
    label_root = args.val_label_root if is_validation else args.label_root

    if is_validation and (not audio_root or not label_root):
        return None

    if not os.path.exists(audio_root) or not os.path.exists(label_root):
        if is_validation:
            print("Validation disabled: validation paths do not exist")
            print(f"  val_audio_root={audio_root}")
            print(f"  val_label_root={label_root}")
            return None
        raise RuntimeError(f"Data root not found: audio_root={audio_root}, label_root={label_root}")

    dataset = DcaseTargetDataset(
        audio_root=audio_root,
        label_root=label_root,
        target_species=args.target_species,
        n_context_segments=args.n_context_segments,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        sr=args.sample_rate,
        mono=True,
        allow_empty_context=args.allow_empty_context,
        context_mode=getattr(args, "context_mode", "equal_count"),
        context_segment_frames=getattr(args, "context_segment_frames", 8),
        seed=getattr(args, "seed", 42) + (100000 if is_validation else 0),
        deterministic_sampling=is_validation,
    )

    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=not is_validation,
        num_workers=0,
        collate_fn=collate_variable_segments,
    )


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _normalize_segment_for_cnn(
    seg: np.ndarray,
    expected_n_mels: Optional[int],
    min_hw: int = 8,
    max_frames: int = 0,
) -> Tuple[np.ndarray, bool]:
    changed = False

    if seg.size == 0:
        n_mels = expected_n_mels if expected_n_mels and expected_n_mels > 0 else 1
        seg = np.zeros((n_mels, 1), dtype=np.float32)
        changed = True
    else:
        seg = seg.astype(np.float32, copy=False)

    if seg.ndim == 1:
        seg = seg[:, None]
        changed = True
    elif seg.ndim != 2:
        raise ValueError(f"Expected 2D segment, got shape={seg.shape}")

    if expected_n_mels and seg.shape[0] != expected_n_mels and seg.shape[1] == expected_n_mels:
        seg = seg.T
        changed = True

    h, w = seg.shape

    # Very long temporal slices can exhaust GPU memory in the CNN blocks.
    # Downsample the time axis to a bounded number of frames when requested.
    if max_frames and max_frames > 0 and w > max_frames:
        idx = np.linspace(0, w - 1, num=max_frames, dtype=np.int64)
        seg = seg[:, idx]
        changed = True
        h, w = seg.shape

    pad_h = max(0, min_hw - h)
    pad_w = max(0, min_hw - w)
    if pad_h > 0 or pad_w > 0:
        seg = np.pad(seg, ((0, pad_h), (0, pad_w)), mode="constant")
        changed = True

    return seg, changed


def _format_sample_meta(sample_meta: Optional[Dict[str, Any]]) -> str:
    if not sample_meta:
        return "sample=<unknown>"

    parts = []
    for key in ("audio_path", "label_path", "target_species", "sr", "dt", "t5pos_s"):
        value = sample_meta.get(key)
        if value is None:
            continue
        if isinstance(value, float):
            parts.append(f"{key}={value:.6f}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts) if parts else "sample=<unknown>"


def segments_to_features(
    segments: List[np.ndarray],
    cnn: nn.Module,
    device: torch.device,
    expected_n_mels: Optional[int] = None,
    max_segment_frames: int = 0,
    debug_counter: Optional[dict] = None,
    sample_meta: Optional[Dict[str, Any]] = None,
    segment_role: str = "segment",
    segment_index_offset: int = 0,
) -> torch.Tensor:
    if not segments:
        feature_dim = int(getattr(cnn, "feature_dim"))
        return torch.empty((1, 0, feature_dim), device=device)

    feats = []
    for local_idx, seg in enumerate(segments):
        original_shape = tuple(seg.shape)
        seg, changed = _normalize_segment_for_cnn(
            seg,
            expected_n_mels=expected_n_mels,
            min_hw=8,
            max_frames=max_segment_frames,
        )
        if changed and debug_counter is not None:
            debug_counter["normalized_segments"] = debug_counter.get("normalized_segments", 0) + 1

        x = torch.from_numpy(seg).unsqueeze(0).unsqueeze(0).to(device)
        try:
            feat = cnn(x)
        except RuntimeError as exc:
            global_idx = segment_index_offset + local_idx
            print("CNN feature extraction failed")
            print(f"role={segment_role} segment_index={global_idx} local_index={local_idx}")
            print(_format_sample_meta(sample_meta))
            print(f"original_segment_shape={original_shape} normalized_segment_shape={tuple(seg.shape)}")
            raise
        feats.append(feat)
    return torch.stack(feats, dim=1)


class FeatureTransformerClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        n_heads: int,
        ffn_dim: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cnn = SimpleCNN(in_channels=1, feature_dim=feature_dim)
        self.transformer = TorchTransformerClassifier(
            d_model=feature_dim,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            num_classes=1,
            dropout=dropout,
            use_positional_encoding=True,
        )


def create_model(args: argparse.Namespace, device: torch.device) -> FeatureTransformerClassifier:
    return FeatureTransformerClassifier(
        feature_dim=args.feature_dim,
        n_heads=args.n_heads,
        ffn_dim=args.ffn_dim,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        dropout=args.dropout,
    ).to(device)


def extract_batch_data(batch: Dict) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, Dict[str, Any]]:
    return (
        batch["context_segments"][0],
        batch["query_segments"][0],
        batch["query_targets"][0],
        {
            "audio_path": batch["audio_path"][0],
            "label_path": batch["label_path"][0],
            "target_species": batch["target_species"][0],
            "sr": batch["sr"][0],
            "dt": batch["dt"][0],
            "t5pos_s": batch["t5pos_s"][0],
        },
    )


def clip_query_segments(
    query_segments: List[np.ndarray],
    targets_np: np.ndarray,
    max_query_segments: int,
) -> Tuple[List[np.ndarray], np.ndarray, bool]:
    if max_query_segments <= 0 or len(query_segments) <= max_query_segments:
        return query_segments, targets_np, False
    return query_segments[:max_query_segments], targets_np[:max_query_segments], True


def segment_debug_stats(segments: List[np.ndarray]) -> Tuple[int, int]:
    frames = sum(seg.shape[1] for seg in segments) if segments else 0
    padded = sum(
        1
        for seg in segments
        if seg.size == 0
        or (seg.ndim == 2 and (seg.shape[0] < 4 or seg.shape[1] < 4))
        or (seg.ndim == 1 and seg.shape[0] < 4)
    )
    return frames, padded


def log_data_stats(
    writer: SummaryWriter,
    step: int,
    context_segments: List[np.ndarray],
    query_segments: List[np.ndarray],
    query_was_clipped: bool,
) -> Tuple[int, int, int, int]:
    ctx_frames, ctx_padded = segment_debug_stats(context_segments)
    qry_frames, qry_padded = segment_debug_stats(query_segments)

    writer.add_scalar("data/query_segments_clipped", int(query_was_clipped), step)
    writer.add_scalar("data/context_segments", len(context_segments), step)
    writer.add_scalar("data/context_frames", ctx_frames, step)
    writer.add_scalar("data/query_segments", len(query_segments), step)
    writer.add_scalar("data/query_frames", qry_frames, step)
    writer.add_scalar("data/context_padded_segments", ctx_padded, step)
    writer.add_scalar("data/query_padded_segments", qry_padded, step)

    return ctx_frames, ctx_padded, qry_frames, qry_padded


def run_training_batch(
    *,
    model: FeatureTransformerClassifier,
    batch: Dict,
    args: argparse.Namespace,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    writer: SummaryWriter,
    step: int,
    oom_retry_count: int,
) -> Dict:
    context_segments, query_segments, targets_np, sample_meta = extract_batch_data(batch)
    audio_path = sample_meta["audio_path"]

    query_segments, targets_np, clipped = clip_query_segments(
        query_segments,
        targets_np,
        args.max_query_segments,
    )

    ctx_frames, ctx_padded, qry_frames, qry_padded = log_data_stats(
        writer,
        step,
        context_segments,
        query_segments,
        clipped,
    )

    if args.debug:
        if clipped:
            print(f"debug: clipping query_segments to {len(query_segments)}")
        print(f"debug: audio={audio_path}")
        print(f"debug: context_segments={len(context_segments)} context_frames={ctx_frames} padded={ctx_padded}")
        print(f"debug: query_segments={len(query_segments)} query_frames={qry_frames} padded={qry_padded}")

    if targets_np.size == 0:
        if args.debug:
            print("debug: skipping empty target vector")
        return {"skipped": True, "oom_retry_count": oom_retry_count}

    targets = torch.from_numpy(targets_np.astype(np.float32, copy=False)).unsqueeze(0).to(device)

    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_weighted_loss = 0.0
    total_chunks = 0
    pred_prob_parts: List[np.ndarray] = []
    logits_min: Optional[float] = None
    logits_max: Optional[float] = None
    abs_err_values: List[float] = []

    q_len = len(query_segments)
    base_chunk_size = max(1, args.query_chunk_size or q_len)

    if args.debug and q_len > 50000:
        print(f"debug: very large query sequence detected (q_len={q_len})")

    start = 0
    while start < q_len:
        chunk_size = min(base_chunk_size, q_len - start)
        chunk_done = False

        while not chunk_done:
            end = min(start + chunk_size, q_len)
            chunk_segments = query_segments[start:end]
            chunk_targets = targets[:, start:end]
            if chunk_targets.numel() == 0:
                chunk_done = True
                start = end
                continue

            try:
                norm_stats_enc = {} if args.debug else None
                enc_in = segments_to_features(
                    context_segments,
                    model.cnn,
                    device,
                    expected_n_mels=args.n_mels,
                    max_segment_frames=args.max_segment_frames,
                    debug_counter=norm_stats_enc,
                    sample_meta=sample_meta,
                    segment_role="context",
                )

                norm_stats_dec = {} if args.debug else None
                dec_in = segments_to_features(
                    chunk_segments,
                    model.cnn,
                    device,
                    expected_n_mels=args.n_mels,
                    max_segment_frames=args.max_segment_frames,
                    debug_counter=norm_stats_dec,
                    sample_meta=sample_meta,
                    segment_role="query",
                    segment_index_offset=start,
                )

                logits = model.transformer(enc_in, dec_in).squeeze(-1)
                if logits.numel() == 0:
                    if args.debug:
                        print("debug: skipping empty logits")
                    chunk_done = True
                    start = end
                    continue

                raw_loss = criterion(logits, chunk_targets)
                pred_prob_parts.append(torch.sigmoid(logits).detach().cpu().numpy().reshape(-1))
                chunk_weight = (end - start) / max(1, q_len)
                loss = raw_loss * chunk_weight
                loss.backward()

                total_loss += raw_loss.item()
                total_weighted_loss += loss.item()
                total_chunks += 1

                current_min = float(logits.min().item())
                current_max = float(logits.max().item())
                if logits_min is None or current_min < logits_min:
                    logits_min = current_min
                if logits_max is None or current_max > logits_max:
                    logits_max = current_max
                abs_err = (logits - chunk_targets).abs().mean().item()
                abs_err_values.append(abs_err)

                writer.add_scalar("chunk/loss", loss.item(), step)
                writer.add_scalar("chunk/loss_raw", raw_loss.item(), step)
                writer.add_scalar("chunk/loss_weight", chunk_weight, step)
                writer.add_scalar("chunk/logits_min", current_min, step)
                writer.add_scalar("chunk/logits_max", current_max, step)
                writer.add_scalar("chunk/logits_mean", logits.mean().item(), step)
                writer.add_scalar("chunk/abs_error", abs_err, step)

                if norm_stats_enc and norm_stats_enc.get("normalized_segments", 0) > 0:
                    writer.add_scalar("debug/encoder_normalized_segments", norm_stats_enc["normalized_segments"], step)
                    if args.debug:
                        print(f"debug: normalized {norm_stats_enc['normalized_segments']} encoder segments")

                if norm_stats_dec and norm_stats_dec.get("normalized_segments", 0) > 0:
                    writer.add_scalar("debug/decoder_normalized_segments", norm_stats_dec["normalized_segments"], step)
                    if args.debug:
                        print(
                            f"debug: normalized {norm_stats_dec['normalized_segments']} decoder segments in chunk ({start},{end})"
                        )

                base_chunk_size = min(base_chunk_size, chunk_size)
                chunk_done = True
                start = end

            except torch.cuda.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                next_chunk_size = chunk_size // 2
                oom_retry_count += 1
                writer.add_scalar("debug/oom_retries", oom_retry_count, step)

                if next_chunk_size < args.min_query_chunk_size:
                    print("CUDA OOM while building decoder inputs")
                    print(f"audio: {audio_path}")
                    print(
                        f"query_segments={q_len} chunk_range=({start},{end}) "
                        f"chunk_size={chunk_size} min_chunk_size={args.min_query_chunk_size}"
                    )
                    if torch.cuda.is_available():
                        print(torch.cuda.memory_summary())
                    writer.add_scalar("debug/oom_failures", 1, step)
                    raise exc

                if args.debug:
                    print(
                        f"debug: CUDA OOM in chunk ({start},{end}) size={chunk_size}, retrying with size={next_chunk_size}"
                    )
                chunk_size = next_chunk_size

    if total_chunks == 0:
        if args.debug:
            print("debug: no chunks processed")
        return {"skipped": True, "oom_retry_count": oom_retry_count}

    grad_norm = None
    if args.max_grad_norm > 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

    optimizer.step()

    avg_loss = total_loss / total_chunks
    avg_weighted_loss = total_weighted_loss / total_chunks
    abs_err_mean = float(np.mean(abs_err_values)) if abs_err_values else None

    if pred_prob_parts:
        pred_probs = np.concatenate(pred_prob_parts, axis=0)
    else:
        pred_probs = np.zeros((0,), dtype=np.float32)
    tgt_vals = targets_np[: pred_probs.shape[0]].astype(np.float32, copy=False)
    event_stats = evaluate_event_detection(
        pred_probs,
        tgt_vals,
        pred_threshold=getattr(args, "val_event_pred_threshold", 0.5),
        target_threshold=getattr(args, "val_event_target_threshold", 0.5),
        iou_threshold=getattr(args, "val_event_iou_threshold", 0.5),
        min_event_len=max(1, int(getattr(args, "val_event_min_len", 1))),
    )
    event_tp = event_stats["tp"]
    event_fp = event_stats["fp"]
    event_fn = event_stats["fn"]
    event_precision = event_tp / (event_tp + event_fp) if (event_tp + event_fp) > 0 else 0.0
    event_recall = event_tp / (event_tp + event_fn) if (event_tp + event_fn) > 0 else 0.0
    event_f1 = (
        2.0 * event_precision * event_recall / (event_precision + event_recall)
        if (event_precision + event_recall) > 0
        else 0.0
    )
    event_mean_iou = (
        event_stats["matched_iou_sum"] / event_stats["matched_count"]
        if event_stats["matched_count"] > 0
        else 0.0
    )

    writer.add_scalar("train/loss", avg_loss, step)
    writer.add_scalar("train/loss_weighted", avg_weighted_loss, step)
    writer.add_scalar("train/total_chunks", total_chunks, step)
    writer.add_scalar("train/event_precision", event_precision, step)
    writer.add_scalar("train/event_recall", event_recall, step)
    writer.add_scalar("train/event_f1", event_f1, step)
    writer.add_scalar("train/event_mean_iou", event_mean_iou, step)
    writer.add_scalar("train/event_tp", event_tp, step)
    writer.add_scalar("train/event_fp", event_fp, step)
    writer.add_scalar("train/event_fn", event_fn, step)
    writer.add_scalar("train/event_pred_count", event_stats["pred_events"], step)
    writer.add_scalar("train/event_gt_count", event_stats["gt_events"], step)

    if grad_norm is not None:
        writer.add_scalar("train/grad_norm", float(grad_norm), step)

    writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], step)

    if logits_min is not None:
        writer.add_scalar("train/logits_min", logits_min, step)
        writer.add_scalar("train/logits_max", logits_max, step)

    if abs_err_mean is not None:
        writer.add_scalar("train/mean_abs_error", abs_err_mean, step)

    if torch.cuda.is_available():
        writer.add_scalar("gpu/memory_allocated_gb", torch.cuda.memory_allocated() / (1024 ** 3), step)
        writer.add_scalar("gpu/memory_reserved_gb", torch.cuda.memory_reserved() / (1024 ** 3), step)

    if args.debug:
        print(f"debug: query_len={q_len} effective_chunk_size={base_chunk_size}")
        print(f"debug: logits min/max=({(logits_min or 0):.4f},{(logits_max or 0):.4f})")
        if abs_err_mean is not None:
            print(f"debug: mean abs error={abs_err_mean:.4f}")
        print(
            f"debug: event precision={event_precision:.4f} recall={event_recall:.4f} "
            f"f1={event_f1:.4f} mean_iou={event_mean_iou:.4f}"
        )

    return {
        "skipped": False,
        "oom_retry_count": oom_retry_count,
        "avg_loss": avg_loss,
        "avg_weighted_loss": avg_weighted_loss,
        "event_tp": event_tp,
        "event_fp": event_fp,
        "event_fn": event_fn,
        "event_matched_iou_sum": event_stats["matched_iou_sum"],
        "event_matched_count": event_stats["matched_count"],
        "event_pred_count": event_stats["pred_events"],
        "event_gt_count": event_stats["gt_events"],
        "event_precision": event_precision,
        "event_recall": event_recall,
        "event_f1": event_f1,
        "event_mean_iou": event_mean_iou,
    }


def run_validation_epoch(
    *,
    model: FeatureTransformerClassifier,
    loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    criterion: nn.Module,
) -> Dict[str, Optional[float]]:
    val_total_loss = 0.0
    val_total_weighted_loss = 0.0
    val_total_chunks = 0
    val_steps = 0
    event_tp_total = 0.0
    event_fp_total = 0.0
    event_fn_total = 0.0
    event_matched_iou_sum = 0.0
    event_matched_count = 0.0
    event_pred_total = 0.0
    event_gt_total = 0.0

    with torch.no_grad():
        for batch in loader:
            context_segments, query_segments, targets_np, sample_meta = extract_batch_data(batch)
            query_segments, targets_np, _ = clip_query_segments(
                query_segments,
                targets_np,
                args.max_query_segments,
            )

            if targets_np.size == 0:
                continue

            targets = torch.from_numpy(targets_np.astype(np.float32, copy=False)).unsqueeze(0).to(device)
            q_len = len(query_segments)
            if q_len == 0:
                continue

            base_chunk_size = max(1, args.query_chunk_size or q_len)
            start = 0
            pred_prob_parts: List[np.ndarray] = []
            while start < q_len:
                end = min(start + base_chunk_size, q_len)
                chunk_segments = query_segments[start:end]
                chunk_targets = targets[:, start:end]

                if chunk_targets.numel() == 0:
                    start = end
                    continue

                enc_in = segments_to_features(
                    context_segments,
                    model.cnn,
                    device,
                    expected_n_mels=args.n_mels,
                    max_segment_frames=args.max_segment_frames,
                    debug_counter=None,
                    sample_meta=sample_meta,
                    segment_role="context",
                )
                dec_in = segments_to_features(
                    chunk_segments,
                    model.cnn,
                    device,
                    expected_n_mels=args.n_mels,
                    max_segment_frames=args.max_segment_frames,
                    debug_counter=None,
                    sample_meta=sample_meta,
                    segment_role="query",
                    segment_index_offset=start,
                )
                logits = model.transformer(enc_in, dec_in).squeeze(-1)
                if logits.numel() == 0:
                    start = end
                    continue

                # Store probabilities so we can run event-level validation on full query.
                pred_prob_parts.append(torch.sigmoid(logits).detach().cpu().numpy().reshape(-1))

                raw_loss = criterion(logits, chunk_targets)
                chunk_weight = (end - start) / max(1, q_len)
                weighted_loss = raw_loss * chunk_weight

                val_total_loss += raw_loss.item()
                val_total_weighted_loss += weighted_loss.item()
                val_total_chunks += 1
                start = end

            if pred_prob_parts:
                pred_probs = np.concatenate(pred_prob_parts, axis=0)
                tgt_vals = targets_np[: pred_probs.shape[0]].astype(np.float32, copy=False)
                event_stats = evaluate_event_detection(
                    pred_probs,
                    tgt_vals,
                    pred_threshold=getattr(args, "val_event_pred_threshold", 0.5),
                    target_threshold=getattr(args, "val_event_target_threshold", 0.5),
                    iou_threshold=getattr(args, "val_event_iou_threshold", 0.5),
                    min_event_len=max(1, int(getattr(args, "val_event_min_len", 1))),
                )
                event_tp_total += event_stats["tp"]
                event_fp_total += event_stats["fp"]
                event_fn_total += event_stats["fn"]
                event_matched_iou_sum += event_stats["matched_iou_sum"]
                event_matched_count += event_stats["matched_count"]
                event_pred_total += event_stats["pred_events"]
                event_gt_total += event_stats["gt_events"]

            val_steps += 1
            if args.val_max_steps > 0 and val_steps >= args.val_max_steps:
                break

    if val_total_chunks == 0:
        return {
            "loss": None,
            "weighted_loss": None,
            "event_precision": None,
            "event_recall": None,
            "event_f1": None,
            "event_mean_iou": None,
            "event_tp": None,
            "event_fp": None,
            "event_fn": None,
            "event_pred_count": None,
            "event_gt_count": None,
        }

    event_precision = (
        event_tp_total / (event_tp_total + event_fp_total)
        if (event_tp_total + event_fp_total) > 0
        else 0.0
    )
    event_recall = (
        event_tp_total / (event_tp_total + event_fn_total)
        if (event_tp_total + event_fn_total) > 0
        else 0.0
    )
    event_f1 = (
        2.0 * event_precision * event_recall / (event_precision + event_recall)
        if (event_precision + event_recall) > 0
        else 0.0
    )
    event_mean_iou = (
        event_matched_iou_sum / event_matched_count if event_matched_count > 0 else 0.0
    )

    return {
        "loss": val_total_loss / val_total_chunks,
        "weighted_loss": val_total_weighted_loss / val_total_chunks,
        "event_precision": event_precision,
        "event_recall": event_recall,
        "event_f1": event_f1,
        "event_mean_iou": event_mean_iou,
        "event_tp": event_tp_total,
        "event_fp": event_fp_total,
        "event_fn": event_fn_total,
        "event_pred_count": event_pred_total,
        "event_gt_count": event_gt_total,
    }

