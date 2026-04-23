# Practical Work

This notebook explores the DCASE 2024 Task 5 dataset with memory-friendly plotting.

## Quick Start

- Create a virtual environment and install dependencies.
- Run `outline.ipynb` in Jupyter and execute the cells to generate plots.

## Commands

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
python metadata_crawler.py
```

## Outputs

Plots are saved to `./img_mindmap`:
- `dcase_example_plot.png`
- `dcase_example_plot_0_60s.png`
- `dcase_example_plot_0_10s.png`

## CNN Features

The notebook can extract CNN features from `labeled_context` using `cnn_features.py`.
This requires `torch` in `requirements.txt`.

## Transformer Demo

A small transformer demo is available:

```sh
python run_transformer_demo.py
```

## Training Dataloader

`training_modules.py` defines a dataset that loads audio, builds spectrograms, splits
context/query, and produces per-segment targets. A small demo is available:

```sh
python run_training_dataloader_demo.py
```

## Training

`training.py` runs a minimal training loop for the CNN + Transformer model.

```sh
python training.py --max-steps 2
```

## Metadata Cache

The crawler writes `./dcase2024t5_dataset/metadata_cache.csv` and is used by the notebook
for histogram plots in the data exploration section.

## Spectrogram Inspection Export

Use `dataset_inspection_export.py` to build a standalone inspection set with model inputs
and targets under `./Spectrogram_set/Training_Set` and `./Spectrogram_set/Validation_Set`.

```sh
python dataset_inspection_export.py
```

Quick test on one sample per split:

```sh
python dataset_inspection_export.py --max-samples 1
```

To match training preprocessing with a fixed sample rate, for example:

```sh
python dataset_inspection_export.py --sample-rate 22500
```

Per exported sample, files include:
- `query_targets.csv`
- `metadata.json`
- `overview.png`
- `context_chunks.png`
- `query_chunks.png`
- `query_chunk_plots/query_chunk_*.png`

Each split also gets `manifest.csv` and (if needed) `errors.csv`.

