import pandas as pd
import glob
import os
import re
from datetime import datetime, timedelta
import time

DATA_DIR = "data"

def load_all_data():
    all_files = glob.glob(os.path.join(DATA_DIR, "transfers_*.csv"))
    df_list = []
    for filename in all_files:
        try:
            df = pd.read_csv(filename)
            df_list.append(df)
        except Exception as e:
            print(f"Error reading {filename}: {e}")
    
    if not df_list:
        return None
        
    return pd.concat(df_list, ignore_index=True)

def clean_error_message(error_msg):
    if not isinstance(error_msg, str):
        return 'None'
    error_msg = re.sub(r'https?://\S+', '<URL>', error_msg)
    error_msg = re.sub(r'from \S+:', 'from <HOST>:', error_msg)
    error_msg = re.sub(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}:\d+', '<IP:PORT>', error_msg)
    return error_msg

def main():
    df = load_all_data()
    if df is None:
        print("No data found.")
        return

    # Determine "Yesterday" (2025-11-19)
    # Assuming TransferEndTime is Unix timestamp
    
    # Start of yesterday
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday_start = today - timedelta(days=1)
    yesterday_end = today
    
    start_ts = yesterday_start.timestamp()
    end_ts = yesterday_end.timestamp()
    
    print(f"Analyzing data for Yesterday: {yesterday_start.date()} (Timestamp: {start_ts} to {end_ts})")

    if 'TransferEndTime' not in df.columns:
        print("TransferEndTime column missing.")
        return

    # Filter for yesterday
    df_yesterday = df[(df['TransferEndTime'] >= start_ts) & (df['TransferEndTime'] < end_ts)].copy()
    print(f"Total records for yesterday: {len(df_yesterday)}")
    
    # Filter for Failures
    failures = df_yesterday[df_yesterday['AttemptSuccess'] == 0].copy()
    print(f"Total failures yesterday: {len(failures)}")
    
    # Filter for 404s
    failures_404 = failures[failures['TransferError'].str.contains('404|not found', case=False, na=False)].copy()
    print(f"Total 404 failures yesterday: {len(failures_404)}")
    
    if not failures_404.empty:
        failures_404['CleanedError'] = failures_404['TransferError'].apply(clean_error_message)
        
        print("\n--- Top 404 Failure Modes (Cleaned) ---")
        print(failures_404['CleanedError'].value_counts().head(10))
        
        print("\n--- Top 404 Failure Modes (Raw) ---")
        print(failures_404['TransferError'].value_counts().head(5))
        
        print("\n--- Top Sites with 404s ---")
        if 'MachineAttrGLIDEIN_Site' in failures_404.columns:
            print(failures_404['MachineAttrGLIDEIN_Site'].value_counts().head(5))
            
        print("\n--- Top Endpoints with 404s ---")
        if 'Endpoint' in failures_404.columns:
            print(failures_404['Endpoint'].value_counts().head(5))

        print("\n--- Top Paths (Prefixes) for 404s ---")
        if 'TransferUrl' in failures_404.columns:
            def get_path_prefix(url):
                try:
                    from urllib.parse import urlparse
                    parsed = urlparse(url)
                    path = parsed.path
                    parts = [p for p in path.split('/') if p]
                    if len(parts) >= 2:
                        return "/" + "/".join(parts[:2])
                    elif len(parts) > 0:
                        return "/" + parts[0]
                    else:
                        return "/"
                except:
                    return 'Unknown'
            print(failures_404['TransferUrl'].apply(get_path_prefix).value_counts().head(5))

        print("\n--- Top Owners for 404s ---")
        if 'Owner' in failures_404.columns:
            print(failures_404['Owner'].value_counts().head(5))

        print("\n--- Top Projects for 404s ---")
        if 'ProjectName' in failures_404.columns:
            print(failures_404['ProjectName'].value_counts().head(5))

if __name__ == "__main__":
    main()
