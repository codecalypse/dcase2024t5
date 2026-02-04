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
