#!/bin/bash

# Launch TensorBoard for training monitoring
# Usage: ./launch_tensorboard.sh [port]
# Default port: 6006

PORT=${1:-6006}
LOG_DIR="./runs/training"

if [ ! -d "$LOG_DIR" ]; then
    echo "Error: Log directory '$LOG_DIR' not found."
    echo "Make sure you have run training.py first."
    exit 1
fi

echo "Starting TensorBoard on port $PORT..."
echo "Open your browser to: http://localhost:$PORT"
echo "Press Ctrl+C to stop TensorBoard"
echo ""

tensorboard --logdir "$LOG_DIR" --port "$PORT"

