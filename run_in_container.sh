#!/bin/bash

# Build the container
echo "Building Docker container..."
docker build -t osdf-analysis .

# Ensure data directory exists
mkdir -p data

# Run the collection script
echo "Running data collection in container..."
docker run --rm \
    -v "$(pwd)/data":/app/data \
    -e OPENAI_API_KEY="$OPENAI_API_KEY" \
    osdf-analysis \
    python data_collection/collect_transfers.py

# Run the analysis script
echo "Running analysis in container..."
docker run --rm \
    -v "$(pwd)/data":/app/data \
    -e OPENAI_API_KEY="$OPENAI_API_KEY" \
    osdf-analysis \
    python analysis/analyze_failures.py
