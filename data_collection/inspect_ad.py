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

    # Get one record with all attributes
    print("Querying TRANSFER ads...")
    # Note: ad_type="TRANSFER" is passed to jobEpochHistory
    # In htcondor2, ad_type might need to be passed differently or it might be a specific constant.
    # The user said: schedd.jobEpochHistory(constraint=True, projection=[], ad_type="TRANSFER", **history_kwargs)
    # Let's try passing it as a keyword argument.
    try:
        history = schedd.jobEpochHistory(constraint="true", match=1, ad_type="TRANSFER")
    except TypeError:
        # Fallback if ad_type isn't accepted directly (though user says it is)
        print("ad_type='TRANSFER' failed, trying without...")
        history = schedd.jobEpochHistory(constraint="true", match=1)

    for ad in history:
        # Print keys to see what's available
        print("Keys found in ad:")
        keys = list(ad.keys())
        keys.sort()
        for k in keys:
            print(k)
        
        # Also print the ad content for inspection
        print("\nAd Content:")
        print(ad)

if __name__ == "__main__":
    main()
