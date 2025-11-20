import pandas as pd
import os
from datetime import datetime

try:
    import htcondor2 as htcondor
except ImportError:
    htcondor = None
    print("Warning: htcondor2 module not found. Data collection will not work without it.")

# Configuration
COLLECTOR_HOST = "cm-1.ospool.osg-htc.org"

def get_schedds():
    """Query the collector for a list of schedds."""
    if not htcondor:
        return []
    coll = htcondor.Collector(COLLECTOR_HOST)
    schedds = coll.query(htcondor.AdTypes.Schedd, projection=["Name", "MyAddress", "CondorVersion"])
    return schedds

def get_transfer_history(schedd_ad, limit=100):
    """Query a specific schedd for recent transfer history."""
    try:
        schedd = htcondor.Schedd(schedd_ad)
        # Query for transfer history
        # Note: This requires the schedd to be reachable and configured to allow history queries
        # We look for recent transfers
        history = schedd.history(
            constraint="true",
            projection=["GlobalJobId", "JobStatus", "TransferInput", "TransferOutput", "TransferError", "ExitCode", "EnteredCurrentStatus"],
            match=limit
        )
        return list(history)
    except Exception as e:
        print(f"Error querying schedd {schedd_ad.get('Name')}: {e}")
        return []

def main():
    print("Collecting schedds...")
    schedds = get_schedds()
    print(f"Found {len(schedds)} schedds.")

    all_transfers = []
    
    # For demonstration, just query a few
    for schedd_ad in schedds[:5]:
        print(f"Querying {schedd_ad['Name']}...")
        transfers = get_transfer_history(schedd_ad)
        all_transfers.extend(transfers)
        
    print(f"Collected {len(all_transfers)} transfer records.")
    
    if all_transfers:
        df = pd.DataFrame(all_transfers)
        output_file = os.path.join("data", f"transfers_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        df.to_csv(output_file, index=False)
        print(f"Saved to {output_file}")

if __name__ == "__main__":
    main()
