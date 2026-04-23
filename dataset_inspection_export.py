import argparse
import json
import os
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from training_modules import DcaseTargetDataset


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _concat_segments_preview(
    segments: Sequence[np.ndarray],
    n_mels: int,
    max_segments: int,
) -> tuple[np.ndarray, List[int]]:
    if not segments:
        return np.zeros((n_mels, 1), dtype=np.float32), [0, 1]

    preview = segments[:max_segments]
    valid: List[np.ndarray] = []
    boundaries = [0]
    total = 0
    for seg in preview:
        if seg.ndim != 2 or seg.size == 0:
            continue
        valid.append(seg)
        total += seg.shape[1]
        boundaries.append(total)

    if not valid:
        return np.zeros((n_mels, 1), dtype=np.float32), [0, 1]
    return np.concatenate(valid, axis=1), boundaries


def _segment_boundaries(segments: Sequence[np.ndarray]) -> List[int]:
    boundaries = [0]
    total = 0
    for seg in segments:
        if seg.ndim == 2:
            total += seg.shape[1]
        boundaries.append(total)
    return boundaries


def _draw_segment_sequence(
    ax: plt.Axes,
    segments: Sequence[np.ndarray],
    n_mels: int,
    title: str,
    max_segments: int,
    boundary_stride: int = 1,
) -> None:
    image, boundaries = _concat_segments_preview(segments, n_mels=n_mels, max_segments=max_segments)
    ax.imshow(
        image,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=(0, image.shape[1], 0, image.shape[0]),
        interpolation="nearest",
    )
    ax.set_title(title)
    ax.set_ylabel("Mel bins")

    boundary_positions = boundaries[:: max(1, boundary_stride)]
    if boundaries[-1] not in boundary_positions:
        boundary_positions.append(boundaries[-1])
    for b in boundary_positions:
        ax.axvline(b, color="w", linewidth=0.7, alpha=0.8)


def _save_query_chunk_plots(
    sample_dir: str,
    query_segments: Sequence[np.ndarray],
    query_targets: np.ndarray,
    n_mels: int,
    segments_per_file: int,
) -> None:
    if not query_segments or segments_per_file <= 0:
        return

    chunk_dir = os.path.join(sample_dir, "query_chunk_plots")
    _ensure_dir(chunk_dir)

    for chunk_idx, start in enumerate(range(0, len(query_segments), segments_per_file)):
        end = min(start + segments_per_file, len(query_segments))
        chunk_segments = query_segments[start:end]
        chunk_targets = query_targets[start:end]

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(16, 6),
            constrained_layout=True,
            height_ratios=[4, 1],
        )
        ax_spec, ax_tgt = axes

        _draw_segment_sequence(
            ax_spec,
            chunk_segments,
            n_mels=n_mels,
            title=f"Query chunk {chunk_idx:04d} — segments {start}:{end}",
            max_segments=len(chunk_segments),
            boundary_stride=1,
        )
        ax_spec.set_xlabel("Frames")

        local_idx = np.arange(start, end)
        ax_tgt.step(local_idx, chunk_targets, where="mid", linewidth=1.2)
        ax_tgt.set_ylim(-0.05, 1.05)
        ax_tgt.set_xlim(start, max(start + 1, end))
        ax_tgt.set_title("Query targets for this chunk")
        ax_tgt.set_xlabel("Query segment index")
        ax_tgt.set_ylabel("Target")

        fig.savefig(os.path.join(chunk_dir, f"query_chunk_{chunk_idx:04d}.png"), dpi=180)
        plt.close(fig)


def _save_overview_plot(
    sample_dir: str,
    context_segments: Sequence[np.ndarray],
    query_segments: Sequence[np.ndarray],
    query_targets: np.ndarray,
    n_mels: int,
    preview_query_segments: int,
    audio_path: str,
    target_species: str,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), constrained_layout=True)
    ax_ctx, ax_qry, ax_tgt = axes

    _draw_segment_sequence(
        ax_ctx,
        context_segments,
        n_mels=n_mels,
        title=f"Context segments (concatenated) — {target_species}",
        max_segments=len(context_segments),
        boundary_stride=1,
    )
    ax_ctx.set_xlabel("Frames")

    _draw_segment_sequence(
        ax_qry,
        query_segments,
        n_mels=n_mels,
        title=f"Query preview: first {min(preview_query_segments, len(query_segments))}/{len(query_segments)} segments",
        max_segments=preview_query_segments,
        boundary_stride=max(1, preview_query_segments // 80),
    )
    ax_qry.set_xlabel("Frames")

    if query_targets.size > 0:
        ax_tgt.step(np.arange(query_targets.size), query_targets, where="mid", linewidth=1.2)
        ax_tgt.set_ylim(-0.05, 1.05)
    ax_tgt.set_title("Query targets (per segment)")
    ax_tgt.set_xlabel("Query segment index")
    ax_tgt.set_ylabel("Target")

    fig.suptitle(os.path.basename(audio_path))
    fig.savefig(os.path.join(sample_dir, "overview.png"), dpi=180)
    plt.close(fig)


def _save_chunk_grid(
    sample_dir: str,
    segments: Sequence[np.ndarray],
    name: str,
    max_plots: int,
    targets: np.ndarray = None,
) -> None:
    if not segments or max_plots <= 0:
        return

    count = min(len(segments), max_plots)
    ncols = 4
    nrows = int(np.ceil(count / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.0 * nrows), constrained_layout=True)
    axes_arr = np.array(axes).reshape(-1)

    for i in range(nrows * ncols):
        ax = axes_arr[i]
        if i >= count:
            ax.axis("off")
            continue

        seg = segments[i]
        if seg.ndim != 2 or seg.size == 0:
            ax.text(0.5, 0.5, "empty", ha="center", va="center")
            ax.set_axis_off()
            continue

        ax.imshow(seg, origin="lower", aspect="auto", cmap="magma")
        title = f"{name}[{i}]"
        if targets is not None and i < targets.size:
            title += f"  y={targets[i]:.2f}"
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(os.path.join(sample_dir, f"{name}_chunks.png"), dpi=180)
    plt.close(fig)


def _save_query_targets_csv(sample_dir: str, query_targets: np.ndarray, dt: float, t5pos_s: float) -> None:
    if query_targets.size == 0:
        pd.DataFrame(columns=["segment_idx", "start_s", "end_s", "target"]).to_csv(
            os.path.join(sample_dir, "query_targets.csv"), index=False
        )
        return

    idx = np.arange(query_targets.size)
    starts = t5pos_s + idx * dt
    ends = starts + dt
    pd.DataFrame(
        {
            "segment_idx": idx,
            "start_s": starts,
            "end_s": ends,
            "target": query_targets,
        }
    ).to_csv(os.path.join(sample_dir, "query_targets.csv"), index=False)


def _build_sample_dir(split_dir: str, audio_root: str, audio_path: str) -> str:
    rel_no_ext = os.path.splitext(os.path.relpath(audio_path, audio_root))[0]
    sample_dir = os.path.join(split_dir, rel_no_ext)
    _ensure_dir(sample_dir)
    return sample_dir


def export_split(
    split_name: str,
    audio_root: str,
    label_root: str,
    out_root: str,
    args: argparse.Namespace,
) -> None:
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
    )

    split_dir = os.path.join(out_root, split_name)
    _ensure_dir(split_dir)

    max_samples = min(len(dataset), args.max_samples) if args.max_samples > 0 else len(dataset)
    records: List[Dict] = []
    errors: List[Dict] = []

    pbar = tqdm(range(max_samples), desc=f"Export {split_name}", unit="file")
    for idx in pbar:
        try:
            sample = dataset[idx]
            audio_path = sample["audio_path"]
            label_path = sample["label_path"]
            target_species = sample["target_species"]
            sr = int(sample["sr"])
            dt = float(sample["dt"])
            t5pos_s = float(sample["t5pos_s"])
            context_segments = sample["context_segments"]
            query_segments = sample["query_segments"]
            query_targets = sample["query_targets"].astype(np.float32, copy=False)

            sample_dir = _build_sample_dir(split_dir, audio_root=audio_root, audio_path=audio_path)
            _save_query_targets_csv(sample_dir, query_targets, dt=dt, t5pos_s=t5pos_s)

            if not args.skip_plots:
                _save_overview_plot(
                    sample_dir,
                    context_segments=context_segments,
                    query_segments=query_segments,
                    query_targets=query_targets,
                    n_mels=args.n_mels,
                    preview_query_segments=args.preview_query_segments,
                    audio_path=audio_path,
                    target_species=target_species,
                )
                if not args.skip_detail_plots:
                    _save_chunk_grid(
                        sample_dir,
                        context_segments,
                        name="context",
                        max_plots=args.max_context_plots,
                    )
                    _save_chunk_grid(
                        sample_dir,
                        query_segments,
                        name="query",
                        max_plots=args.max_query_plots,
                        targets=query_targets,
                    )
                    _save_query_chunk_plots(
                        sample_dir,
                        query_segments=query_segments,
                        query_targets=query_targets,
                        n_mels=args.n_mels,
                        segments_per_file=args.query_segments_per_file,
                    )

            metadata = {
                "audio_path": audio_path,
                "label_path": label_path,
                "target_species": target_species,
                "requested_sample_rate": args.sample_rate,
                "effective_sample_rate": sr,
                "n_fft": args.n_fft,
                "hop_length": args.hop_length,
                "n_mels": args.n_mels,
                "n_context_segments": args.n_context_segments,
                "context_segment_count": len(context_segments),
                "query_segment_count": len(query_segments),
                "dt": dt,
                "t5pos_s": t5pos_s,
            }
            with open(os.path.join(sample_dir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

            records.append(
                {
                    "split": split_name,
                    "idx": idx,
                    "audio_path": audio_path,
                    "label_path": label_path,
                    "target_species": target_species,
                    "dt": dt,
                    "t5pos_s": t5pos_s,
                    "context_segments": len(context_segments),
                    "query_segments": len(query_segments),
                    "mean_query_target": float(query_targets.mean()) if query_targets.size > 0 else np.nan,
                }
            )
            pbar.set_postfix({"ok": len(records), "err": len(errors)})

        except Exception as exc:
            errors.append({"split": split_name, "idx": idx, "error": str(exc)})
            pbar.set_postfix({"ok": len(records), "err": len(errors)})

    pd.DataFrame(records).to_csv(os.path.join(split_dir, "manifest.csv"), index=False)
    if errors:
        pd.DataFrame(errors).to_csv(os.path.join(split_dir, "errors.csv"), index=False)

    print(f"[{split_name}] exported {len(records)} samples, errors={len(errors)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export DCASE model input chunks for manual inspection")
    parser.add_argument("--train-audio-root", default="./dcase2024t5_dataset/Development_set/Development_Set/Training_Set")
    parser.add_argument("--train-label-root", default="./dcase2024t5_dataset/Development_set_annotations/Development_Set_annotations/Training_Set")
    parser.add_argument("--val-audio-root", default="./dcase2024t5_dataset/Development_set/Development_Set/Validation_Set")
    parser.add_argument("--val-label-root", default="./dcase2024t5_dataset/Development_set_annotations/Development_Set_annotations/Validation_Set")
    parser.add_argument("--output-root", default="./Spectrogram_set")

    parser.add_argument("--target-species", default=None)
    parser.add_argument("--n-context-segments", type=int, default=25)
    parser.add_argument("--sample-rate", type=int, default=22500, help="Optional audio resample rate; omit to keep native sample rates")
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--allow-empty-context", action="store_true", default=False)

    parser.add_argument("--max-samples", type=int, default=0, help="0 means full split")
    parser.add_argument("--preview-query-segments", type=int, default=256)
    parser.add_argument("--max-context-plots", type=int, default=25)
    parser.add_argument("--max-query-plots", type=int, default=256)
    parser.add_argument("--query-segments-per-file", type=int, default=256, help="Number of query segments to concatenate per individual inspection file")
    parser.add_argument("--skip-plots", action="store_true", default=False)
    parser.add_argument("--skip-detail-plots", action="store_true", default=True,
                        help="Skip context_chunks.png, query_chunks.png and query_chunk_plots/; overview.png is still saved")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_dir(args.output_root)

    export_split(
        "Training_Set",
        audio_root=args.train_audio_root,
        label_root=args.train_label_root,
        out_root=args.output_root,
        args=args,
    )
    export_split(
        "Validation_Set",
        audio_root=args.val_audio_root,
        label_root=args.val_label_root,
        out_root=args.output_root,
        args=args,
    )


if __name__ == "__main__":
    main()

