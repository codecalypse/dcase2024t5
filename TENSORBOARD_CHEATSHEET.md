# TensorBoard Quick Reference

## One-Liner Cheat Sheet

```bash
# Terminal 1: Start training
python training.py --debug --epochs 10 --query-chunk-size 512

# Terminal 2: Monitor dashboard (opens at http://localhost:6006)
tensorboard --logdir ./runs/training
```

## Key Metrics at a Glance

| Metric | What It Means | Action If Bad |
|--------|---------------|---------------|
| `train/loss` | Overall training loss | Should decrease; if flat, adjust LR or batch |
| `chunk/abs_error` | Prediction error | Decreasing = good learning |
| `data/query_segments` | Query sequence length | Huge numbers = long audio files |
| `debug/oom_retries` | Chunk size reductions | High = need smaller chunks or less RAM usage |
| `gpu/memory_allocated_gb` | GPU memory used | > 7 GB = risk of OOM |
| `train/logits_min/max` | Prediction range | Should be reasonable, not all negative/positive |

## Common Problems & Solutions

| Problem | Check | Fix |
|---------|-------|-----|
| Training is stuck (loss not changing) | `train/logits_min/max` frozen | Increase learning rate, check data |
| Constant OOM errors | `debug/oom_retries` > 50% of steps | Reduce `--query-chunk-size` or `--min-query-chunk-size` |
| Too slow | `gpu/memory_allocated_gb` < 50% | Increase `--query-chunk-size` |
| High padding | `data/context_padded_segments` | Increase `--n-context-segments` |

## Useful TensorBoard Shortcuts

- **Smoothing slider**: Toggle to smooth out noisy metrics
- **Download**: Hover over any chart for PNG export
- **Relative time**: Switch between step/epoch and wall-clock time
- **Zoom**: Click-drag to zoom, double-click to reset
- **Toggle runs**: Use checkboxes to compare experiments

## File Locations

```
./runs/training/
  └─ events.out.tfevents.TIMESTAMP.HOSTNAME.PID.0
```

Each training run creates a new event file. TensorBoard automatically detects and merges them.

## Command Reference

```bash
# Basic
tensorboard --logdir ./runs/training

# Custom port (if 6006 is busy)
tensorboard --logdir ./runs/training --port 8888

# Use the launcher script
./launch_tensorboard.sh 6006
```

## Training Script Flags for Monitoring

```bash
--debug              # Print detailed debug info
--log-dir DIR        # Custom log directory (default: ./runs/training)
--log-every N        # Print loss every N steps
--query-chunk-size   # Chunk size (bigger = faster but more memory)
--min-query-chunk-size # Min chunk when auto-reducing on OOM
```

---

**Pro Tip:** Open TensorBoard BEFORE starting training so you can see metrics in real-time! 🚀

