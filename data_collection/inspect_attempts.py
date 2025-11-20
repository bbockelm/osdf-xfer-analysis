import htcondor2 as htcondor
import json

COLLECTOR_HOST = "cm-1.ospool.osg-htc.org"
SCHEDD_NAME = "ap40.uw.osg-htc.org"

def main():
    coll = htcondor.Collector(COLLECTOR_HOST)
    schedds = coll.query(htcondor.AdTypes.Schedd, constraint=f'Name == "{SCHEDD_NAME}"', projection=["Name", "MyAddress", "CondorVersion"])
    if not schedds:
        print("Schedd not found")
        return
    schedd_ad = schedds[0]
    schedd = htcondor.Schedd(schedd_ad)

    print("Querying TRANSFER ads for multiple attempts...")
    # Fetch more ads to increase chance of finding multiple attempts
    history = schedd.jobEpochHistory(constraint="true", match=1000, ad_type="TRANSFER")
    
    found_multiple = False
    for ad in history:
        if "InputPluginResultList" in ad:
            for transfer in ad["InputPluginResultList"]:
                if "DeveloperData" in transfer:
                    dev_data = transfer["DeveloperData"]
                    attempts = dev_data.get("Attempts", 0)
                    if attempts > 1:
                        print(f"\nFound transfer with {attempts} attempts!")
                        print("DeveloperData keys:", dev_data.keys())
                        print("DeveloperData content:", dev_data)
                        found_multiple = True
                        # break # Keep looking for more examples
        
        if found_multiple and False: # Remove False to stop after first match if desired
            break

    if not found_multiple:
        print("No transfers with > 1 attempts found in the sample.")

if __name__ == "__main__":
    main()
