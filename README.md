# OSDF Transfer Analysis

This project analyzes HTCondor transfer failures using machine learning.

## Structure

- `data_collection/`: Scripts to collect transfer history from HTCondor.
- `analysis/`: Scripts to analyze data and generate reports.
- `data/`: Storage for CSV data files.

## Setup

1. Install dependencies: `pip install -r requirements.txt`
   - Note: The `htcondor` Python bindings are required for data collection. If not installed via pip, ensure they are available in your environment.
2. Configure environment variables:
   - `OPENAI_API_KEY`: Required for AI summary generation.

## Usage

### Data Collection
Run `python data_collection/collect_transfers.py` to query HTCondor and save data to `data/`.

### Analysis
Run `python analysis/analyze_failures.py` to analyze the latest CSV and generate a report.

