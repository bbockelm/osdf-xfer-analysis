import pandas as pd
import glob
import os
import re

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

    # Filter for BEOCAT-SLATE
    # Check both Site and Endpoint
    site_df = df[
        df['MachineAttrGLIDEIN_Site'].str.contains('BEOCAT-SLATE', case=False, na=False) | 
        df['Endpoint'].str.contains('BEOCAT-SLATE', case=False, na=False)
    ]
    
    print(f"Total records for BEOCAT-SLATE: {len(site_df)}")
    
    failures = site_df[site_df['AttemptSuccess'] == 0].copy()
    print(f"Total failures for BEOCAT-SLATE: {len(failures)}")
    
    if not failures.empty:
        failures['CleanedError'] = failures['TransferError'].apply(clean_error_message)
        print("\nTop Failure Modes (Cleaned Error):")
        print(failures['CleanedError'].value_counts().head(10))
        
        print("\nTop Failure Modes (Raw Error):")
        print(failures['TransferError'].value_counts().head(5))

if __name__ == "__main__":
    main()
