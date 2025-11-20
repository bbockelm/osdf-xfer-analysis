import multiprocessing
import pandas as pd
import os
import time
import logging
from datetime import datetime, timedelta

# Configuration
COLLECTOR_HOST = "cm-1.ospool.osg-htc.org"
DATA_DIR = "data"
LOG_FILE = "data_collection.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

def get_schedds():
    """Query the collector for a list of schedds."""
    import htcondor2 as htcondor
    try:
        coll = htcondor.Collector(COLLECTOR_HOST)
        schedds = coll.query(htcondor.AdTypes.Schedd, projection=["Name", "MyAddress", "CondorVersion"])
        logging.info(f"Found {len(schedds)} schedds.")
        # Convert ClassAds to dicts to be safe for multiprocessing
        return [dict(ad) for ad in schedds]
    except Exception as e:
        logging.error(f"Error querying collector: {e}")
        return []

def get_last_checkpoint(schedd_name):
    """
    Determine the timestamp to start querying from.
    Returns a timestamp (int/float).
    """
    filename = os.path.join(DATA_DIR, f"transfers_{schedd_name}.csv")
    
    # Default to 24 hours ago
    start_time = time.time() - (24 * 3600)
    
    if os.path.exists(filename):
        try:
            # Read the last few lines or load the dataframe to find max EpochWriteDate
            # Loading full DF might be slow if large, but for now it's safest.
            # Optimization: Read only headers and last rows if possible, but CSVs aren't sorted by write date necessarily?
            # Actually, we append, so it should be roughly sorted.
            
            # Let's try reading just the 'EpochWriteDate' column if possible, or just load it.
            df = pd.read_csv(filename)
            if 'EpochWriteDate' in df.columns and not df.empty:
                last_write = df['EpochWriteDate'].max()
                if pd.notna(last_write):
                    # If the last checkpoint is older than 24h, we still only want last 24h?
                    # User said: "Query data no more than 24 hours old and, if there was a previous query ..., start with jobs finished since the last data point"
                    # This implies: start = max(24h_ago, last_checkpoint)
                    start_time = max(start_time, last_write)
                    logging.info(f"Found checkpoint for {schedd_name}: {datetime.fromtimestamp(start_time)}")
                else:
                    logging.info(f"Checkpoint file exists for {schedd_name} but EpochWriteDate is empty/NaN.")
            else:
                logging.info(f"Checkpoint file exists for {schedd_name} but empty or missing column.")
        except Exception as e:
            logging.warning(f"Error reading checkpoint for {schedd_name}: {e}")
            
    return start_time

def process_transfer_list(processed_records, job_info, transfer, direction):
    import htcondor2 as htcondor
    # Check for DeveloperData and Attempts
    dev_data = transfer.get("DeveloperData", {})
    if not isinstance(dev_data, (dict, htcondor.classad.ClassAd)):
        dev_data = {}
        
    attempts = dev_data.get("Attempts", 1)
    
    # Basic transfer info common to all attempts
    base_record = job_info.copy()
    base_record["TransferDirection"] = direction
    base_record["TransferUrl"] = transfer.get("TransferUrl")
    base_record["TransferProtocol"] = transfer.get("TransferProtocol")
    base_record["TransferType"] = transfer.get("TransferType")
    base_record["TransferFileName"] = transfer.get("TransferFileName")
    base_record["OverallTransferSuccess"] = transfer.get("TransferSuccess")
    base_record["OverallTransferStartTime"] = transfer.get("TransferStartTime")
    base_record["OverallTransferEndTime"] = transfer.get("TransferEndTime")
    base_record["OverallTransferFileBytes"] = transfer.get("TransferFileBytes")
    base_record["TotalAttempts"] = attempts

    for i in range(attempts):
        record = base_record.copy()
        record["AttemptNumber"] = i
        
        # Extract attempt-specific data from DeveloperData
        suffix = str(i)
        record["Endpoint"] = dev_data.get(f"Endpoint{suffix}")
        record["TransferTime"] = dev_data.get(f"TransferTime{suffix}")
        record["DataAge"] = dev_data.get(f"DataAge{suffix}")
        record["ServerVersion"] = dev_data.get(f"ServerVersion{suffix}")
        record["TransferError"] = dev_data.get(f"TransferError{suffix}")
        record["TransferFileBytes"] = dev_data.get(f"TransferFileBytes{suffix}")
        record["TimeToFirstByte"] = dev_data.get(f"TimeToFirstByte{suffix}")
        record["TransferEndTime"] = dev_data.get(f"TransferEndTime{suffix}")
        record["IsRetryable"] = dev_data.get(f"IsRetryable{suffix}")
        record["PelicanClientVersion"] = dev_data.get("PelicanClientVersion") # Usually common
        
        if record["TransferError"]:
            record["AttemptSuccess"] = False
        else:
            record["AttemptSuccess"] = True
            
        processed_records.append(record)

def collect_data_for_schedd(schedd_ad):
    import htcondor2 as htcondor
    name = schedd_ad['Name']
    logging.info(f"Processing {name}...")
    
    start_time = get_last_checkpoint(name)
    
    try:
        # Reconstruct ClassAd from dict if necessary, though Schedd constructor might handle dict.
        # To be safe and consistent with previous code which expected ClassAd (or dict acting like one)
        if isinstance(schedd_ad, dict):
            schedd_ad = htcondor.classad.ClassAd(schedd_ad)

        schedd = htcondor.Schedd(schedd_ad)
        
        logging.info(f"Querying transfer epoch history for {name} since {datetime.fromtimestamp(start_time)}...")
        
        transfer_history = schedd.jobEpochHistory(
            constraint="true",
            projection=[], 
            match=10000, # Reasonable batch size
            ad_type="TRANSFER",
            since=htcondor.classad.ExprTree(f"EpochWriteDate <= {start_time}")
        )
        
        transfer_history = list(transfer_history)
        if not transfer_history:
            logging.info(f"No new transfers found for {name}.")
            return

        logging.info(f"Found {len(transfer_history)} transfer records.")

        # Collect Job IDs to query job details
        job_ids = set()
        for ad in transfer_history:
            if "ClusterID" in ad and "ProcID" in ad:
                job_ids.add((ad["ClusterID"], ad["ProcID"]))
        
        logging.info(f"Found {len(job_ids)} unique jobs. Querying job details...")
        
        # Query Job Epochs
        # We need to construct a constraint to fetch these specific jobs or just fetch recent jobs
        # Fetching by ID list might be too long for a constraint expression if many jobs.
        # Instead, fetch job epochs in the same time window.
        
        job_history = schedd.jobEpochHistory(
            constraint="true",
            projection=["ClusterId", "ProcId", "RunInstanceId", "Owner", "ProjectName", "JobUniverse", "Iwd", "User"],
            match=10000,
            since=htcondor.classad.ExprTree(f"EpochWriteDate <= {start_time}")
        )
        
        job_lookup = {}
        for ad in job_history:
            cid = ad.get("ClusterId")
            pid = ad.get("ProcId")
            rid = ad.get("RunInstanceId")
            if cid is not None and pid is not None:
                # Key with RunInstanceId
                job_lookup[(cid, pid, rid)] = ad
                # Key without RunInstanceId (latest/any)
                job_lookup[(cid, pid)] = ad

        processed_records = []
        for ad in transfer_history:
            cid = ad.get("ClusterID")
            pid = ad.get("ProcID")
            rid = ad.get("RunInstanceID")
            
            job_info = {
                "ClusterId": cid,
                "ProcId": pid,
                "RunInstanceId": rid,
                "EpochAdType": ad.get("EpochAdType"),
                "EpochWriteDate": ad.get("EpochWriteDate"),
                "MachineAttrGLIDEIN_ResourceName": ad.get("MachineAttrGLIDEIN_ResourceName0"),
                "MachineAttrGLIDEIN_Site": ad.get("MachineAttrGLIDEIN_Site0"),
                "MachineAttrName": ad.get("MachineAttrName0")
            }
            
            # Augment with Job Ad info
            # Try exact match first
            job_ad = job_lookup.get((cid, pid, rid))
            if not job_ad:
                # Try match without RunInstanceId
                job_ad = job_lookup.get((cid, pid))
            
            if job_ad:
                job_info["Owner"] = job_ad.get("Owner")
                job_info["ProjectName"] = job_ad.get("ProjectName")
                job_info["JobUniverse"] = job_ad.get("JobUniverse")
            else:
                job_info["Owner"] = None
                job_info["ProjectName"] = None
                job_info["JobUniverse"] = None
            
            if "InputPluginResultList" in ad:
                for transfer in ad["InputPluginResultList"]:
                    process_transfer_list(processed_records, job_info, transfer, "Input")

            if "OutputPluginResultList" in ad:
                for transfer in ad["OutputPluginResultList"]:
                    process_transfer_list(processed_records, job_info, transfer, "Output")
        
        if processed_records:
            df = pd.DataFrame(processed_records)
            output_file = os.path.join(DATA_DIR, f"transfers_{name}.csv")
            
            # Append if exists, else create
            if os.path.exists(output_file):
                df.to_csv(output_file, mode='a', header=False, index=False)
                logging.info(f"Appended {len(df)} records to {output_file}")
            else:
                df.to_csv(output_file, index=False)
                logging.info(f"Created {output_file} with {len(df)} records")
                
    except Exception as e:
        logging.error(f"Error processing {name}: {e}")
        import traceback
        logging.error(traceback.format_exc())

def main():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    # Create pool before importing htcondor in the parent process (via get_schedds)
    with multiprocessing.Pool(5) as pool:
        schedds = get_schedds()
        pool.map(collect_data_for_schedd, schedds)

if __name__ == "__main__":
    main()
