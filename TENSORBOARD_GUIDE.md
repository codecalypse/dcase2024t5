# Training Monitoring with TensorBoard

This guide explains how to monitor your training progress using TensorBoard.

## Quick Start

### 1. Start Training with TensorBoard Logging

Run your training script as usual—TensorBoard logging is enabled by default:

```bash
python training.py --debug --query-chunk-size 256 --epochs 5
```

This will:
- Train the model on GPU (or CPU with `--cpu`)
- Log all metrics to `./runs/training/` directory
- Print progress to console
- Log detailed debug information with `--debug` flag

### 2. Launch TensorBoard Dashboard

In a **separate terminal**, run:

```bash
# Simple way
tensorboard --logdir ./runs/training

# Or use the provided script
./launch_tensorboard.sh

# With custom port (default is 6006)
tensorboard --logdir ./runs/training --port 8888
```

### 3. Open in Browser

Visit: **http://localhost:6006**

Or **http://localhost:8888** if you used a custom port.

---

## What You'll See in TensorBoard

### 📊 **Scalars** (Main Metrics)

#### Training Loss
- `train/loss` – Overall averaged loss per step
- `train/total_chunks` – Number of chunks processed per sample
- `chunk/loss` – Individual chunk losses
- `chunk/abs_error` – Mean absolute error between predictions and targets

#### Model Behavior
- `train/learning_rate` – Optimizer learning rate (useful for LR scheduling)
- `train/logits_min` / `train/logits_max` – Prediction value ranges
- `train/mean_abs_error` – Mean absolute error across all chunks
- `chunk/logits_min`, `chunk/logits_max`, `chunk/logits_mean` – Per-chunk prediction stats

#### Data Statistics
- `data/context_segments` – Number of context segments per sample
- `data/context_frames` – Total frames in context
- `data/query_segments` – Number of query segments per sample
- `data/query_frames` – Total frames in query
- `data/context_padded_segments` – Segments needing padding (too small for CNN)
- `data/query_padded_segments` – Same for query

#### Debug Metrics
- `debug/encoder_normalized_segments` – CNN segments that had to be padded/fixed
- `debug/decoder_normalized_segments` – Same for decoder
- `debug/oom_retries` – Count of automatic chunk-size reductions due to OOM
- `debug/oom_failures` – Critical OOM events that stopped training

#### System Metrics
- `gpu/memory_allocated_gb` – Current GPU memory used by PyTorch
- `gpu/memory_reserved_gb` – Total GPU memory reserved by PyTorch

### 📈 **Comparing Runs**

TensorBoard automatically organizes logs by timestamp. To compare different training runs:

1. Each run gets a separate subdirectory under `./runs/training/` with a timestamp
2. You can visualize multiple runs on the same chart for comparison
3. Use the checkboxes in TensorBoard to toggle runs on/off

### 🔍 **Interactive Features**

- **Zoom/Pan**: Click and drag to zoom into a region, double-click to reset
- **Download**: Hover over charts to download as PNG
- **Smoothing**: Use the "Smoothing" slider to smooth noisy metrics
- **Relative Time**: Toggle between wall-clock time and step/epoch numbering

---

## Interpreting Key Metrics

### Loss Should Decrease Over Time
- **Good**: Smooth downward trend
- **Bad**: Stays flat, increases, or oscillates wildly
- **Action**: Try adjusting learning rate (`--lr`), batch composition, or architecture

### Logits Min/Max
- Shows the range of your model's raw predictions
- **Healthy**: Gradually stabilizes as training progresses
- **Warning**: Always negative or always positive may indicate dead neurons

### Padding & Normalization Events
- High `normalized_segments` = many short audio segments needing padding
- Consider adjusting `--n-context-segments` if padding is excessive

### OOM Retries
- Shows how often the system had to reduce chunk size due to memory issues
- **Ideal**: 0 retries (no OOM)
- **OK**: Occasional retries (system adapts)
- **Problem**: Many retries indicate you need smaller `--query-chunk-size` or `--min-query-chunk-size`

---

## Command Examples

### Basic Training with Monitoring

```bash
# Start training (logs to ./runs/training/)
python training.py --debug --epochs 3 --query-chunk-size 512

# In another terminal, monitor progress
tensorboard --logdir ./runs/training
```

### Different Experiment Setups

```bash
# High-quality context features
python training.py --n-context-segments 50 --feature-dim 256

# Smaller model for faster iteration
python training.py --feature-dim 64 --ffn-dim 128

# CPU-only debugging
python training.py --cpu --debug --max-steps 5
```

### Custom Log Directory

```bash
python training.py --log-dir ./runs/experiment_v1

tensorboard --logdir ./runs/experiment_v1
```

---

## Tips for Effective Monitoring

1. **Start with `--debug`** to see detailed diagnostics
2. **Watch `data/` metrics** to understand your dataset
3. **Use `chunk/loss`** to detect samples that are problematic
4. **Set `--query-chunk-size`** high (256–1024) for efficiency, but monitor OOM events
5. **Check GPU memory** to ensure you're not hitting VRAM ceiling every step
6. **Smooth noisy metrics** using the slider in TensorBoard for clearer trends

---

## Troubleshooting

### "TensorBoard refuses connection"
- Check if TensorBoard is running: `ps aux | grep tensorboard`
- Try a different port: `tensorboard --logdir ./runs/training --port 8888`

### "No events found"
- Make sure training.py ran and created `./runs/training/` directory
- Run at least one training step before launching TensorBoard
- Try refreshing your browser

### "Memory usage keeps growing"
- Monitor `gpu/memory_reserved_gb` in TensorBoard
- Reduce `--query-chunk-size` to make chunks smaller
- Reduce `--feature-dim` to shrink the model

### Training is very slow
- Check `debug/oom_retries` – if high, chunks are being split too often
- Consider increasing `--query-chunk-size` if there's free memory
- Use GPU with `--cpu False` (default)

---

## Advanced: Custom Metrics

To add your own metrics to TensorBoard, use:

```python
writer.add_scalar("custom/my_metric", value, step)
writer.add_histogram("weights/layer1", tensor_data, step)
writer.add_image("spectrograms/sample", image_tensor, step)
```

These will appear in TensorBoard automatically!

---

Enjoy monitoring your training! 📊

