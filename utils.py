import csv
import os
import numpy as np
import librosa
import librosa.display
import soundfile as sf
import matplotlib.pyplot as plt


def stream_log_mel(wav_path, sr_target=None, block_size_seconds=10.0,
                   n_fft=2048, hop_length=512, n_mels=64):
    """
    Read a wav file in blocks and yield log-mel spectrogram frames for each block.
    Yields arrays with shape (n_mels, n_frames_chunk).
    """
    with sf.SoundFile(wav_path, 'r') as f:
        src_sr = f.samplerate
        if sr_target is None:
            sr = src_sr
        else:
            sr = sr_target
        frames_per_block = int(block_size_seconds * src_sr)
        overlap = n_fft  # keep last n_fft samples as tail to preserve STFT continuity
        tail = np.zeros(0, dtype=np.float32)

        while True:
            block = f.read(frames_per_block, dtype='float32', always_2d=False)
            if block.size == 0:
                break
            if block.ndim > 1:
                # to mono
                block = block.mean(axis=1)
            # if resampling requested
            if src_sr != sr:
                block = librosa.resample(block, orig_sr=src_sr, target_sr=sr)
            # prepend tail to keep continuity
            if tail.size:
                block = np.concatenate([tail, block])
            # compute STFT and mel for this block
            S = np.abs(librosa.stft(block, n_fft=n_fft, hop_length=hop_length))
            mel = librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=n_mels, hop_length=hop_length)
            log_mel = librosa.power_to_db(mel, ref=np.max)
            # prepare tail for next block (in original sample rate domain)
            if len(block) >= overlap:
                tail = block[-overlap:].copy()
            else:
                tail = block.copy()
            yield log_mel.astype(np.float32)


def compute_envelope_window(wav_path, start_s, end_s, n_points):
    """
    Returns a downsampled envelope for a specific time window.
    """
    try:
        with sf.SoundFile(wav_path, 'r') as f:
            sr = f.samplerate
            total = f.frames
            duration = total / sr if sr else 0.0
            start_s = max(0.0, start_s)
            end_s = min(end_s, duration)
            start_frame = int(start_s * sr)
            end_frame = int(end_s * sr)
            f.seek(start_frame)
            block = max(1, (end_frame - start_frame) // max(1, n_points))
            env = []
            frames_read = 0
            while frames_read < (end_frame - start_frame):
                data = f.read(block, dtype='float32', always_2d=False)
                if data.size == 0:
                    break
                if data.ndim > 1:
                    data = data.mean(axis=1)
                env.append(np.mean(np.abs(data)))
                frames_read += data.shape[0]
            return np.array(env), start_s, end_s
    except Exception:
        # fallback for formats not supported by soundfile (e.g., mp3)
        duration = max(0.0, end_s - start_s)
        data, sr = librosa.load(wav_path, sr=None, mono=True, offset=start_s, duration=duration)
        if data.size == 0:
            return np.array([]), start_s, start_s
        if n_points <= 0:
            n_points = data.size
        if data.size <= n_points:
            env = np.abs(data)
        else:
            block = max(1, data.size // n_points)
            env = [np.mean(np.abs(data[i:i + block])) for i in range(0, data.size, block)]
        return np.array(env), start_s, start_s + (data.size / sr if sr else 0.0)


def load_label_intervals(label_path):
    """
    Load POS/UNK intervals from the annotation CSV.
    Returns (species_list, intervals_dict)
    where intervals_dict['POS' or 'UNK'][species] = list of (start, end) tuples.
    """
    with open(label_path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        species = header[3:]
        intervals = {"POS": {sp: [] for sp in species}, "UNK": {sp: [] for sp in species}}
        for row in reader:
            if len(row) < 4:
                continue
            start = float(row[1])
            end = float(row[2])
            for idx, sp in enumerate(species, start=3):
                label = row[idx].strip()
                if label in intervals:
                    intervals[label][sp].append((start, end))
    return species, intervals


def load_class_codes(classes_path, dataset_code):
    """
    Load all class codes for a dataset (e.g., BV) from the classes CSV.
    Returns a list of class_code values in file order.
    """
    class_codes = []
    with open(classes_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('dataset') == dataset_code:
                code = row.get('class_code')
                if code:
                    class_codes.append(code)
    return class_codes


def get_audio_info(audio_path):
    """
    Return (duration_seconds, sample_rate) for an audio file.
    """
    try:
        with sf.SoundFile(audio_path, 'r') as f:
            duration = f.frames / f.samplerate
            return duration, f.samplerate
    except Exception:
        duration = librosa.get_duration(filename=audio_path)
        data, sr = librosa.load(audio_path, sr=None, mono=True, offset=0.0, duration=min(1.0, duration))
        return duration, sr


def compute_env_points(audio_path, start_s, end_s, env_points):
    """
    Interpret env_points as a maximum; np.inf means full sample-rate resolution.
    Returns (env_points_use, window_end).
    """
    try:
        with sf.SoundFile(audio_path, 'r') as f:
            sr_env = f.samplerate
            total_frames = f.frames
            duration_env = total_frames / sr_env if sr_env else 0.0
    except Exception:
        sr_env = None
        duration_env = librosa.get_duration(filename=audio_path)

    if sr_env:
        window_end = min(end_s, duration_env)
        max_points = int(max(1.0, sr_env * max(0.0, window_end - max(0.0, start_s))))
    else:
        window_end = min(end_s, duration_env)
        max_points = None

    if env_points is np.inf:
        env_points_use = max_points if max_points else 3000
    else:
        env_points_use = int(env_points)
        if max_points:
            env_points_use = min(env_points_use, max_points)
    env_points_use = max(1, env_points_use)
    return env_points_use, window_end


def resolve_labels(label_path, classes_path, dataset_code, show_all_species):
    """
    Load label intervals and species list for plotting.
    Returns (has_labels, species_to_plot, intervals)
    """
    if not label_path or not os.path.exists(label_path):
        return False, [], None

    species_from_labels, intervals = load_label_intervals(label_path)
    all_species = []
    if classes_path and dataset_code:
        all_species = load_class_codes(classes_path, dataset_code)
    if not all_species:
        all_species = species_from_labels

    if show_all_species:
        species_to_plot = all_species
    else:
        species_to_plot = [
            sp for sp in species_from_labels
            if intervals["POS"].get(sp) or intervals["UNK"].get(sp)
        ]
    return True, species_to_plot, intervals


def plot_interval(
    start_s,
    end_s,
    out_path,
    env_points=3000,
    title_suffix='full',
    dpi=300,
    figsize=(12, 9),
    hop_length=512,
    n_fft=2048,
    n_mels=64,
    hop_length_override=None,
    n_fft_override=None,
    n_mels_override=None,
    audio_path=None,
    label_path=None,
    classes_path=None,
    dataset_code=None,
    show_all_species=True,
    precomputed_log_mel=None,
    precomputed_audio_path=None,
    precomputed_sr=None,
):
    """
    Plot waveform envelope and spectrogram for a time window.
    If label_path is missing, the label subplot is omitted.
    """
    if not audio_path:
        raise ValueError('audio_path is required')

    env_points_use, _ = compute_env_points(audio_path, start_s, end_s, env_points)
    env, win_start, win_end = compute_envelope_window(audio_path, start_s, end_s, env_points_use)

    has_labels, species_to_plot, intervals = resolve_labels(
        label_path, classes_path, dataset_code, show_all_species
    )

    rows = 3 if has_labels else 2
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(rows, 2, width_ratios=[20, 1], height_ratios=[1] * rows, wspace=0.05)
    ax_spec = fig.add_subplot(gs[0, 0])
    ax_lab = fig.add_subplot(gs[1, 0], sharex=ax_spec) if has_labels else None
    ax_wave = fig.add_subplot(gs[2, 0], sharex=ax_spec) if has_labels else fig.add_subplot(gs[1, 0], sharex=ax_spec)
    cax = fig.add_subplot(gs[0, 1])

    # spectrogram slice (optionally recompute with higher resolution)
    use_precomputed = (
        precomputed_log_mel is not None
        and precomputed_audio_path == audio_path
        and not (hop_length_override or n_fft_override or n_mels_override)
    )
    if use_precomputed:
        if precomputed_sr is None:
            raise ValueError('precomputed_sr is required when using precomputed_log_mel')
        start_frame_spec = int(win_start * precomputed_sr / hop_length)
        end_frame_spec = int(win_end * precomputed_sr / hop_length)
        zoom_log_mel = precomputed_log_mel[:, start_frame_spec:end_frame_spec]
        librosa.display.specshow(
            zoom_log_mel,
            sr=precomputed_sr,
            hop_length=hop_length,
            x_axis='time',
            y_axis='mel',
            ax=ax_spec,
        )
    else:
        data, sr = librosa.load(
            audio_path,
            sr=None,
            mono=True,
            offset=win_start,
            duration=max(0.0, win_end - win_start),
        )
        n_fft_eff = n_fft_override or n_fft
        hop_eff = hop_length_override or hop_length
        n_mels_eff = n_mels_override or n_mels
        S = np.abs(librosa.stft(data, n_fft=n_fft_eff, hop_length=hop_eff))
        mel = librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=n_mels_eff, hop_length=hop_eff)
        zoom_log_mel = librosa.power_to_db(mel, ref=np.max)
        librosa.display.specshow(
            zoom_log_mel,
            sr=sr,
            hop_length=hop_eff,
            x_axis='time',
            y_axis='mel',
            ax=ax_spec,
        )
    fig.colorbar(ax_spec.collections[0], cax=cax, format='%+2.0f dB')
    ax_spec.set_title(f'Log-Mel Spectrogram ({title_suffix})')

    # labels
    if has_labels and ax_lab is not None:
        for i, sp in enumerate(species_to_plot):
            for start, end in intervals["POS"].get(sp, []):
                if end < win_start or start > win_end:
                    continue
                ax_lab.hlines(y=i, xmin=max(start, win_start), xmax=min(end, win_end),
                              linewidth=6, color='tab:blue')
            for start, end in intervals["UNK"].get(sp, []):
                if end < win_start or start > win_end:
                    continue
                ax_lab.hlines(y=i, xmin=max(start, win_start), xmax=min(end, win_end),
                              linewidth=4, color='tab:orange', linestyle='--')

        ax_lab.set_yticks(np.arange(len(species_to_plot)))
        ax_lab.set_yticklabels(species_to_plot)
        ax_lab.set_xlabel('Time (s)')
        ax_lab.set_title(f'Species Activity ({title_suffix})')
        ax_lab.set_ylim(-0.5, len(species_to_plot) - 0.5)
        ax_lab.grid(True, axis='x', alpha=0.3)
        ax_lab.legend(
            handles=[
                plt.Line2D([0], [0], color='tab:blue', lw=6, label='POS'),
                plt.Line2D([0], [0], color='tab:orange', lw=4, linestyle='--', label='UNK')
            ],
            loc='upper right',
            fontsize='small'
        )

    # waveform envelope
    ax_wave.plot(np.linspace(win_start, win_end, num=len(env)), env)
    ax_wave.set_title(f'Audio Envelope ({title_suffix})')
    ax_wave.set_ylabel('Mean abs amplitude')

    for ax in (ax_spec, ax_wave) + ((ax_lab,) if ax_lab is not None else ()):
        ax.set_xlim(win_start, win_end)

    os.makedirs('./img_mindmap', exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def _list_audio_files(root_dir, exts=(".wav", ".flac", ".mp3")):
    audio_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if name.lower().endswith(exts):
                audio_files.append(os.path.join(dirpath, name))
    return sorted(audio_files)


def _merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _intervals_total_duration(intervals):
    return sum(max(0.0, end - start) for start, end in intervals)


def _collect_pos_unk_intervals(label_path):
    pos_intervals = []
    unk_intervals = []
    with open(label_path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return pos_intervals, unk_intervals
        for row in reader:
            if len(row) < 4:
                continue
            start = float(row[1])
            end = float(row[2])
            labels = row[3:]
            if any(label.strip() == 'POS' for label in labels):
                pos_intervals.append((start, end))
            if any(label.strip() == 'UNK' for label in labels):
                unk_intervals.append((start, end))
    return pos_intervals, unk_intervals


def _get_audio_metadata(audio_path):
    try:
        with sf.SoundFile(audio_path, 'r') as f:
            duration = f.frames / f.samplerate if f.samplerate else 0.0
            return duration, f.samplerate, f.channels
    except Exception:
        duration = librosa.get_duration(filename=audio_path)
        data, sr = librosa.load(audio_path, sr=None, mono=False, offset=0.0, duration=min(1.0, duration))
        channels = 1 if data.ndim == 1 else data.shape[0]
        return duration, sr, channels


def crawl_dataset_metadata(audio_root, label_root=None, split_name=None, exts=(".wav", ".flac", ".mp3")):
    """
    Crawl audio files and collect metadata. If labels are present, also compute
    POS/UNK durations and the 5th POS end time (T_5pos).
    Returns a list of dicts.
    """
    try:
        from tqdm import tqdm
    except Exception:  # fallback when tqdm is not installed
        tqdm = lambda x, **kwargs: x

    records = []
    audio_files = _list_audio_files(audio_root, exts=exts)
    for audio_path in tqdm(audio_files, desc=f"Collecting {split_name or 'audio'}", unit='file'):
        rel_path = os.path.relpath(audio_path, audio_root)
        dataset_code = os.path.normpath(rel_path).split(os.sep)[0] if os.sep in rel_path else ''
        label_path = None
        if label_root:
            candidate = os.path.join(label_root, os.path.splitext(rel_path)[0] + '.csv')
            if os.path.exists(candidate):
                label_path = candidate

        duration_s, sample_rate, channels = _get_audio_metadata(audio_path)
        file_size_bytes = os.path.getsize(audio_path)

        pos_intervals = []
        unk_intervals = []
        t5pos_s = None
        pos_duration_s = None
        unk_duration_s = None
        nsr = None
        pos_duration_t5_s = None

        if label_path:
            pos_intervals, unk_intervals = _collect_pos_unk_intervals(label_path)
            pos_sorted = sorted(pos_intervals, key=lambda x: x[0])
            if len(pos_sorted) >= 5:
                t5pos_s = min(pos_sorted[4][1], duration_s)
            pos_merged = _merge_intervals(pos_intervals)
            unk_merged = _merge_intervals(unk_intervals)
            pos_duration_s = _intervals_total_duration(pos_merged)
            unk_duration_s = _intervals_total_duration(unk_merged)
            if t5pos_s is not None:
                pos_t5 = [
                    (max(0.0, start), min(t5pos_s, end))
                    for start, end in pos_merged
                    if end > 0.0 and start < t5pos_s
                ]
                pos_duration_t5_s = _intervals_total_duration(pos_t5)
            if duration_s > 0:
                nsr = pos_duration_s / duration_s

        context_length_s = t5pos_s
        query_length_s = (duration_s - t5pos_s) if t5pos_s is not None else None

        records.append({
            'split': split_name or '',
            'dataset_code': dataset_code,
            'rel_path': rel_path,
            'audio_path': audio_path,
            'label_path': label_path or '',
            'duration_s': duration_s,
            'sample_rate': sample_rate,
            'channels': channels,
            'file_size_bytes': file_size_bytes,
            'pos_duration_s': pos_duration_s,
            'pos_duration_t5_s': pos_duration_t5_s,
            'unk_duration_s': unk_duration_s,
            't5pos_s': context_length_s,
            'query_length_s': query_length_s,
            'pos_over_total': nsr,
            'pos_interval_count': len(pos_intervals),
            'unk_interval_count': len(unk_intervals),
        })

    return records


def write_metadata_csv(records, out_path):
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow(row)


def load_metadata_csv(in_path):
    numeric_fields = {
        'duration_s', 'sample_rate', 'channels', 'file_size_bytes',
        'pos_duration_s', 'pos_duration_t5_s', 'unk_duration_s', 't5pos_s', 'query_length_s',
        'pos_over_total', 'pos_interval_count', 'unk_interval_count',
    }
    records = []
    with open(in_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {}
            for key, value in row.items():
                if key in numeric_fields:
                    if value == '' or value is None:
                        parsed[key] = None
                    else:
                        parsed[key] = float(value)
                else:
                    parsed[key] = value
            records.append(parsed)
    return records

