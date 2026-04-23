import os
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import librosa
from torch.utils.data import Dataset

from utils import load_label_intervals


def _list_audio_files(root_dir: str, exts=(".wav", ".flac", ".mp3")) -> List[str]:
    audio_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if name.lower().endswith(exts):
                audio_files.append(os.path.join(dirpath, name))
    return sorted(audio_files)


def _build_items(audio_root: str, label_root: str) -> List[Tuple[str, str]]:
    items = []
    for audio_path in _list_audio_files(audio_root):
        rel_path = os.path.relpath(audio_path, audio_root)
        label_path = os.path.join(label_root, os.path.splitext(rel_path)[0] + ".csv")
        if os.path.exists(label_path):
            items.append((audio_path, label_path))
    return items


def _overlap_duration(intervals: List[Tuple[float, float]], start_s: float, end_s: float) -> float:
    total = 0.0
    for a, b in intervals:
        if b <= start_s or a >= end_s:
            continue
        total += max(0.0, min(b, end_s) - max(a, start_s))
    return total


def _collect_all_pos(intervals: Dict[str, Dict[str, List[Tuple[float, float]]]]) -> List[Tuple[float, float]]:
    all_pos = []
    for sp_intervals in intervals.get("POS", {}).values():
        all_pos.extend(sp_intervals)
    return sorted(all_pos, key=lambda x: x[0])


def _compute_t5pos(all_pos: List[Tuple[float, float]], fallback_end: float) -> float:
    if len(all_pos) >= 5:
        return all_pos[4][1]
    if all_pos:
        return all_pos[-1][1]
    return fallback_end


def _pick_target_species(
    species: List[str],
    intervals: Dict[str, Dict[str, List[Tuple[float, float]]]],
    t5pos_s: float,
) -> Optional[str]:
    for sp in species:
        for start, end in intervals.get("POS", {}).get(sp, []):
            if end <= 0.0 or start >= t5pos_s:
                continue
            if end > start:
                return sp
    return species[0] if species else None


def _mask_pos_frames(
    pos_intervals: List[Tuple[float, float]],
    sr: int,
    hop_length: int,
    frame_count: int,
    t5pos_s: float,
) -> np.ndarray:
    mask = np.zeros(frame_count, dtype=bool)
    for start, end in pos_intervals:
        if end <= 0.0 or start >= t5pos_s:
            continue
        start_f = int(max(0.0, start) * sr / hop_length)
        end_f = int(min(t5pos_s, end) * sr / hop_length)
        if end_f > start_f:
            mask[start_f:end_f] = True
    return mask


def _split_into_n_segments(spec: np.ndarray, n: int) -> List[np.ndarray]:
    if n <= 0:
        raise ValueError("n must be positive")
    frames = spec.shape[1]
    if frames == 0:
        return [spec] * n
    edges = np.linspace(0, frames, n + 1).astype(int)
    segments = []
    for i in range(n):
        seg = spec[:, edges[i]:edges[i + 1]]
        segments.append(seg)
    return segments


def _split_into_fixed_width_segments(
    spec: np.ndarray,
    segment_frames: int,
    *,
    pad_last: bool = True,
) -> List[np.ndarray]:
    if segment_frames <= 0:
        raise ValueError("segment_frames must be positive")

    frames = spec.shape[1]
    if frames == 0:
        return []

    segments = []
    for start in range(0, frames, segment_frames):
        end = min(start + segment_frames, frames)
        seg = spec[:, start:end]
        if pad_last and seg.shape[1] < segment_frames:
            pad_w = segment_frames - seg.shape[1]
            seg = np.pad(seg, ((0, 0), (0, pad_w)), mode="constant")
        segments.append(seg)
    return segments


def _sample_context_segments(
    segments: List[np.ndarray],
    n_keep: int,
    *,
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    if n_keep <= 0:
        raise ValueError("n_keep must be positive")
    if len(segments) <= n_keep:
        return segments

    # Keep temporal order after random subsampling.
    if rng is None:
        rng = np.random.default_rng()
    picked = rng.choice(len(segments), size=n_keep, replace=False)
    picked = sorted(int(i) for i in np.asarray(picked).tolist())
    return [segments[i] for i in picked]


def _segment_query_and_targets(
    query_spec: np.ndarray,
    dt: float,
    sr: int,
    hop_length: int,
    t5pos_s: float,
    pos_intervals: List[Tuple[float, float]],
    unk_intervals: List[Tuple[float, float]],
    segment_frames: Optional[int] = None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    if segment_frames is not None:
        if segment_frames <= 0:
            raise ValueError("segment_frames must be positive")
        frames_per_dt = int(segment_frames)
    else:
        if dt <= 0:
            raise ValueError("dt must be positive")
        frames_per_dt = max(1, int(round(dt * sr / hop_length)))
    total_frames = query_spec.shape[1]
    num_segments = int(np.ceil(total_frames / frames_per_dt)) if total_frames > 0 else 0

    segments = []
    targets = np.zeros(num_segments, dtype=np.float32)

    for i in range(num_segments):
        start_f = i * frames_per_dt
        end_f = min((i + 1) * frames_per_dt, total_frames)
        segments.append(query_spec[:, start_f:end_f])

        seg_start_s = t5pos_s + (start_f * hop_length / sr)
        seg_end_s = t5pos_s + (end_f * hop_length / sr)
        seg_len = max(1e-9, seg_end_s - seg_start_s)

        pos_dur = _overlap_duration(pos_intervals, seg_start_s, seg_end_s)
        unk_dur = _overlap_duration(unk_intervals, seg_start_s, seg_end_s)
        pos_frac = pos_dur / seg_len
        unk_frac = unk_dur / seg_len
        value = (1.0 * pos_frac) + (0.5 * unk_frac)
        targets[i] = min(1.0, value)

    return segments, targets


class DcaseTargetDataset(Dataset):
    """
    Dataset that returns context/query spectrogram segments and per-segment targets.
    """

    def __init__(
        self,
        audio_root: str,
        label_root: str,
        target_species: str = None,
        n_context_segments: int = 20,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 64,
        sr: int = None,
        mono: bool = True,
        allow_empty_context: bool = False,
        context_mode: str = "equal_count",
        context_segment_frames: int = 8,
        seed: int = 42,
        deterministic_sampling: bool = False,
    ) -> None:
        self.items = _build_items(audio_root, label_root)
        if not self.items:
            raise RuntimeError("No audio/label pairs found")
        self.target_species = target_species
        self.n_context_segments = n_context_segments
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.sr = sr
        self.mono = mono
        self.allow_empty_context = allow_empty_context
        self.context_mode = context_mode
        self.context_segment_frames = context_segment_frames
        self.seed = int(seed)
        self.deterministic_sampling = bool(deterministic_sampling)
        self._rng = np.random.default_rng(self.seed)

        if self.context_mode not in ("equal_count", "fixed_width_random"):
            raise ValueError(
                f"Unsupported context_mode={self.context_mode}. "
                "Use 'equal_count' or 'fixed_width_random'."
            )
        if self.context_segment_frames <= 0:
            raise ValueError("context_segment_frames must be positive")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        audio_path, label_path = self.items[idx]

        audio, sr = librosa.load(audio_path, sr=self.sr, mono=self.mono)
        if audio.size == 0:
            raise RuntimeError(f"Empty audio file: {audio_path}")

        S = np.abs(librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length))
        mel = librosa.feature.melspectrogram(
            S=S**2, sr=sr, n_mels=self.n_mels, hop_length=self.hop_length
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)

        species, intervals = load_label_intervals(label_path)
        if not species:
            raise RuntimeError(f"No species labels in: {label_path}")

        all_pos = _collect_all_pos(intervals)
        t5pos_s = _compute_t5pos(all_pos, fallback_end=(log_mel.shape[1] * self.hop_length / sr))

        target_species = self.target_species or _pick_target_species(species, intervals, t5pos_s)
        if target_species not in species:
            raise RuntimeError(f"Target species {target_species} not found in {label_path}")

        frame_t5 = int(t5pos_s * sr / self.hop_length)
        frame_t5 = max(0, min(frame_t5, log_mel.shape[1]))

        full_context = log_mel[:, :frame_t5]
        query_spec = log_mel[:, frame_t5:]

        pos_intervals = intervals["POS"].get(target_species, [])
        unk_intervals = intervals["UNK"].get(target_species, [])

        pos_mask = _mask_pos_frames(pos_intervals, sr, self.hop_length, full_context.shape[1], t5pos_s)
        if not np.any(pos_mask):
            if self.allow_empty_context:
                context_spec = full_context[:, :0]
            else:
                raise RuntimeError(f"No POS frames for {target_species} in context")
        else:
            context_spec = full_context[:, pos_mask]

        if self.context_mode == "fixed_width_random":
            all_context_segments = _split_into_fixed_width_segments(
                context_spec,
                segment_frames=self.context_segment_frames,
                pad_last=True,
            )
            if not all_context_segments:
                if self.allow_empty_context:
                    context_segments = []
                else:
                    raise RuntimeError(f"No context segments for {target_species} in fixed_width_random mode")
            else:
                if self.deterministic_sampling:
                    sample_rng = np.random.default_rng(self.seed + int(idx))
                else:
                    sample_rng = self._rng
                context_segments = _sample_context_segments(
                    all_context_segments,
                    self.n_context_segments,
                    rng=sample_rng,
                )
            dt = self.context_segment_frames * self.hop_length / sr
        else:
            context_segments = _split_into_n_segments(context_spec, self.n_context_segments)
            context_duration = context_spec.shape[1] * self.hop_length / sr
            dt = context_duration / self.n_context_segments if self.n_context_segments > 0 else 0.0

        query_segments, query_targets = _segment_query_and_targets(
            query_spec,
            dt=dt,
            sr=sr,
            hop_length=self.hop_length,
            t5pos_s=t5pos_s,
            pos_intervals=pos_intervals,
            unk_intervals=unk_intervals,
            segment_frames=self.context_segment_frames if self.context_mode == "fixed_width_random" else None,
        )

        return {
            "audio_path": audio_path,
            "label_path": label_path,
            "target_species": target_species,
            "sr": sr,
            "dt": dt,
            "t5pos_s": t5pos_s,
            "context_segments": context_segments,
            "query_segments": query_segments,
            "query_targets": query_targets,
        }


def collate_variable_segments(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Keep variable-length segments as lists; stack only fixed-size arrays.
    """
    return {
        "audio_path": [b["audio_path"] for b in batch],
        "label_path": [b["label_path"] for b in batch],
        "target_species": [b["target_species"] for b in batch],
        "sr": [b["sr"] for b in batch],
        "dt": [b["dt"] for b in batch],
        "t5pos_s": [b["t5pos_s"] for b in batch],
        "context_segments": [b["context_segments"] for b in batch],
        "query_segments": [b["query_segments"] for b in batch],
        "query_targets": [b["query_targets"] for b in batch],
    }
