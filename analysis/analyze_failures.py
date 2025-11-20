import os
import sys
import glob

# Ensure we can import from the same directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_model import analyze_failures

if __name__ == "__main__":
    # Try to find the latest transfer file
    data_dir = "data"
    files = glob.glob(os.path.join(data_dir, "transfers_*.csv"))
    
    if files:
        data_file = max(files, key=os.path.getctime)
    else:
        data_file = os.path.join(data_dir, "sample_transfers.csv")
        
    if os.path.exists(data_file):
        print(f"Running analysis on {data_file}...")
        analyze_failures(data_file)
    else:
        print(f"Data file {data_file} not found.")
