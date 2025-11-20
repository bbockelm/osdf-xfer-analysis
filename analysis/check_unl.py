import pandas as pd
import glob
import os
import re
from urllib.parse import urlparse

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

def get_path_prefix(url):
    if not isinstance(url, str):
        return 'Unknown'
    try:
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

def main():
    df = load_all_data()
    if df is None:
        print("No data found.")
        return

    # Filter for UNL
    # Check both Site and Endpoint
    unl_df = df[
        df['MachineAttrGLIDEIN_Site'].str.contains('UNL', case=False, na=False) | 
        df['Endpoint'].str.contains('unl', case=False, na=False)
    ]
    
    print(f"Total records for UNL: {len(unl_df)}")
    
    failures = unl_df[unl_df['AttemptSuccess'] == 0].copy()
    print(f"Total failures for UNL: {len(failures)}")
    
    if not failures.empty:
        failures['CleanedError'] = failures['TransferError'].apply(clean_error_message)
        
        print("\n--- Top Failure Modes (Cleaned Error) ---")
        print(failures['CleanedError'].value_counts().head(10))
        
        print("\n--- Top Failure Modes (Raw Error) ---")
        print(failures['TransferError'].value_counts().head(5))

        print("\n--- Top Paths (Prefixes) ---")
        if 'TransferUrl' in failures.columns:
            print(failures['TransferUrl'].apply(get_path_prefix).value_counts().head(5))

        print("\n--- Top Owners ---")
        if 'Owner' in failures.columns:
            print(failures['Owner'].value_counts().head(5))

        print("\n--- Top Projects ---")
        if 'ProjectName' in failures.columns:
            print(failures['ProjectName'].value_counts().head(5))

if __name__ == "__main__":
    main()
