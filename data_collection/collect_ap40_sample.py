import htcondor2 as htcondor
import pandas as pd
import os
from datetime import datetime

# Configuration
COLLECTOR_HOST = "cm-1.ospool.osg-htc.org"
SCHEDD_NAME = "ap40.uw.osg-htc.org"

def get_schedd_ad():
    coll = htcondor.Collector(COLLECTOR_HOST)
    schedds = coll.query(htcondor.AdTypes.Schedd, constraint=f'Name == "{SCHEDD_NAME}"', projection=["Name", "MyAddress", "CondorVersion"])
    if not schedds:
        raise ValueError(f"Schedd {SCHEDD_NAME} not found.")
    return schedds[0]

def get_epoch_history(schedd_ad, limit=100):
    schedd = htcondor.Schedd(schedd_ad)
    print(f"Querying transfer epoch history for {schedd_ad['Name']}...")
    
    try:
        # Query TRANSFER ads
        transfer_history = schedd.jobEpochHistory(
            constraint="true",
            projection=[], 
            match=limit,
            ad_type="TRANSFER"
        )
        
        # Collect Job IDs to query job details
        job_ids = set()
        for ad in transfer_history:
            if "ClusterID" in ad and "ProcID" in ad:
                job_ids.add((ad["ClusterID"], ad["ProcID"]))
        
        print(f"Found {len(job_ids)} unique jobs in transfer history.")
        
        # Query Job Epochs to get Owner, ProjectName, etc.
        # We'll try to fetch enough job epochs to cover these transfers.
        # Since we can't easily join in the query, we'll fetch a similar number of job epochs
        # and create a lookup dictionary.
        print(f"Querying job epoch history for job details...")
        job_history = schedd.jobEpochHistory(
            constraint="true",
            projection=["ClusterId", "ProcId", "RunInstanceId", "Owner", "ProjectName", "JobUniverse", "Iwd", "User"],
            match=limit * 2 # Fetch more to ensure coverage
        )
        
        job_lookup = {}
        for ad in job_history:
            # Create a key: (ClusterId, ProcId, RunInstanceId)
            # Note: Transfer ads use 'RunInstanceID', Job ads use 'RunInstanceId' (check case)
            # We'll handle case insensitivity or check specific keys
            cid = ad.get("ClusterId")
            pid = ad.get("ProcId")
            rid = ad.get("RunInstanceId")
            if cid is not None and pid is not None:
                key = (cid, pid, rid)
                job_lookup[key] = ad
                # Also store without RunInstanceId as fallback?
                # job_lookup[(cid, pid)] = ad 

        processed_records = []
        for ad in transfer_history:
            # Job level info from Transfer Ad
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
            job_ad = job_lookup.get((cid, pid, rid))
            if job_ad:
                job_info["Owner"] = job_ad.get("Owner")
                job_info["ProjectName"] = job_ad.get("ProjectName")
                job_info["JobUniverse"] = job_ad.get("JobUniverse")
            else:
                # Fallback or leave empty
                job_info["Owner"] = None
                job_info["ProjectName"] = None
                job_info["JobUniverse"] = None
            
            # Process Input Transfers
            if "InputPluginResultList" in ad:
                for transfer in ad["InputPluginResultList"]:
                    process_transfer_list(processed_records, job_info, transfer, "Input")

            # Process Output Transfers
            if "OutputPluginResultList" in ad:
                for transfer in ad["OutputPluginResultList"]:
                    process_transfer_list(processed_records, job_info, transfer, "Output")
            
        return processed_records
    except Exception as e:
        print(f"Error querying epoch history: {e}")
        import traceback
        traceback.print_exc()
        return []

def process_transfer_list(processed_records, job_info, transfer, direction):
    # Check for DeveloperData and Attempts
    dev_data = transfer.get("DeveloperData", {})
    # If dev_data is not a dict/ClassAd (e.g. None), treat as empty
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
        
        # Determine Attempt Success
        # If there is no error message, we assume success, unless the overall transfer failed 
        # and this is the last attempt (but usually failure implies error message).
        # Actually, if TransferError is present, it failed.
        if record["TransferError"]:
            record["AttemptSuccess"] = False
        else:
            record["AttemptSuccess"] = True
            
        processed_records.append(record)

def extract_transfer_data(record, transfer):
    # This function is no longer used but kept for reference or removal
    pass


def main():
    try:
        schedd_ad = get_schedd_ad()
        records = get_epoch_history(schedd_ad)
        
        print(f"Collected {len(records)} epoch records.")
        
        if records:
            df = pd.DataFrame(records)
            output_file = os.path.join("data", "ap40_sample.csv")
            df.to_csv(output_file, index=False)
            print(f"Saved sample to {output_file}")
            print("Columns:", df.columns.tolist())
            print(df.head())
            
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
