import pandas as pd
import os
import re
from urllib.parse import urlparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np

def analyze_failures(data_input):
    if isinstance(data_input, str):
        print(f"Analyzing {data_input}...")
        df = pd.read_csv(data_input)
    elif isinstance(data_input, pd.DataFrame):
        print("Analyzing provided DataFrame...")
        df = data_input
    else:
        raise ValueError("Input must be a file path or DataFrame")
    
    # Preprocessing
    
    # Filter for relevant records
    # We are interested in attempts.
    # Target: AttemptSuccess
    
    # Handle missing values
    # Fill missing categorical values with 'Unknown'
    categorical_cols = [
        'Endpoint', 'MachineAttrGLIDEIN_ResourceName', 'MachineAttrGLIDEIN_Site', 
        'TransferProtocol', 'ServerVersion', 'Owner', 'ProjectName', 'TransferDirection',
        'PelicanClientVersion', 'Host'
    ]
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')

    # Feature Engineering
    
    # Derive Host from MachineAttrName
    if 'MachineAttrName' in df.columns:
        df['Host'] = df['MachineAttrName'].astype(str).apply(lambda x: x.split('@')[-1] if '@' in x else x)
    else:
        df['Host'] = 'Unknown'
            
    # 1. Time-based features
    if 'TransferEndTime' in df.columns:
        df['TransferEndTime'] = pd.to_datetime(df['TransferEndTime'], unit='s')
        
        # Calculate Start Time
        # TransferTime is in seconds
        if 'TransferTime' in df.columns:
            df['TransferTime'] = df['TransferTime'].fillna(0)
            df['TransferStartTime'] = df['TransferEndTime'] - pd.to_timedelta(df['TransferTime'], unit='s')
        else:
            # Fallback if TransferTime is missing
            df['TransferStartTime'] = df['TransferEndTime']
            
        df['HourOfDay'] = df['TransferEndTime'].dt.hour
        df['DayOfWeek'] = df['TransferEndTime'].dt.dayofweek
        
    # 2. Derived Labels
    if 'TransferTime' in df.columns:
        df['Duration'] = df['TransferTime']
    
    if 'TransferFileBytes' in df.columns and 'Duration' in df.columns:
        # Avoid division by zero
        df['TransferRate'] = df.apply(lambda x: x['TransferFileBytes'] / x['Duration'] if x['Duration'] > 0 else 0, axis=1)
        
    # URL Cleaning
    def clean_transfer_url(url):
        if not isinstance(url, str):
            return 'Unknown', 'Unknown'
        
        try:
            parsed = urlparse(url)
            scheme = parsed.scheme
            path = parsed.path
            
            # Clean scheme
            # Handle cases like 'pelican.araveff+osdf' or 'foo+bar+osdf' -> 'osdf'
            if '+' in scheme:
                scheme = scheme.split('+')[-1]
                
            # Clean path
            parts = [p for p in path.split('/') if p]
            if len(parts) >= 3:
                path_cluster = "/" + "/".join(parts[:3])
            elif len(parts) > 0:
                path_cluster = "/" + "/".join(parts)
            else:
                path_cluster = "/"
                
            return scheme, path_cluster
        except:
            return 'Unknown', 'Unknown'

    if 'TransferUrl' in df.columns:
        df[['TransferScheme', 'TransferPathCluster']] = df['TransferUrl'].apply(
            lambda x: pd.Series(clean_transfer_url(x))
        )
        categorical_cols.append('TransferScheme')
        categorical_cols.append('TransferPathCluster')

    # Error Categorization and Cleaning
    def clean_error_message(error_msg):
        if not isinstance(error_msg, str):
            return 'None'
        # Remove URLs
        error_msg = re.sub(r'https?://\S+', '<URL>', error_msg)
        # Remove hostnames in "from <host>:" pattern
        error_msg = re.sub(r'from \S+:', 'from <HOST>:', error_msg)
        # Remove specific IP/Port patterns if needed
        error_msg = re.sub(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}:\d+', '<IP:PORT>', error_msg)
        return error_msg

    def categorize_error(error_msg):
        if not isinstance(error_msg, str):
            return 'None'
        error_msg = error_msg.lower()
        if 'timeout' in error_msg or 'timed out' in error_msg:
            return 'Timeout'
        if '404' in error_msg or 'not found' in error_msg:
            return 'NotFound'
        if 'auth' in error_msg or 'permission' in error_msg or '403' in error_msg:
            return 'Auth'
        if 'connection' in error_msg or 'unreachable' in error_msg:
            return 'Connection'
        if 'tls' in error_msg or 'ssl' in error_msg:
            return 'TLS'
        if 'eof' in error_msg:
            return 'EOF'
        return 'Other'

    if 'TransferError' in df.columns:
        df['ErrorCategory'] = df['TransferError'].apply(categorize_error)
        df['CleanedError'] = df['TransferError'].apply(clean_error_message)
        # Exclude error information from training features to prevent data leakage
        # categorical_cols.append('ErrorCategory')
        # categorical_cols.append('CleanedError')

    # 3. Sliding Window Features (Activity Levels)
    if 'TransferStartTime' in df.columns:
        # Global Activity (existing)
        activity_df = df[['TransferStartTime', 'TransferFileBytes']].copy()
        activity_df['Count'] = 1
        activity_df.set_index('TransferStartTime', inplace=True)
        resampled = activity_df.resample('1min').agg({'TransferFileBytes': 'sum', 'Count': 'count'})
        
        windows = [5, 10, 60]
        for w in windows:
            resampled[f'TransfersStarted_Last{w}Min'] = resampled['Count'].rolling(window=w, min_periods=1).sum().shift(1).fillna(0)
            resampled[f'TransferBytes_Last{w}Min'] = resampled['TransferFileBytes'].rolling(window=w, min_periods=1).sum().shift(1).fillna(0)
            
        resampled.reset_index(inplace=True)
        df['TransferStartMinute'] = df['TransferStartTime'].dt.floor('1min')
        df = pd.merge(df, resampled, left_on='TransferStartMinute', right_on='TransferStartTime', how='left', suffixes=('', '_agg'))
        
        for w in windows:
            df[f'TransfersStarted_Last{w}Min'] = df[f'TransfersStarted_Last{w}Min'].fillna(0)
            df[f'TransferBytes_Last{w}Min'] = df[f'TransferBytes_Last{w}Min'].fillna(0)

        # Per-Entity Sliding Windows (New)
        # Entities: MachineAttrGLIDEIN_Site, Endpoint
        # We use closed='left' to ensure we only look at PAST data, not current row.
        
        # Prepare a temp DF for calculation
        calc_df = df.copy()
        # Drop NaT in TransferStartTime to avoid rolling error
        calc_df = calc_df.dropna(subset=['TransferStartTime'])
        
        calc_df['Success'] = calc_df['AttemptSuccess'].fillna(0).astype(int)
        calc_df['Failure'] = 1 - calc_df['Success']
        
        # Ensure sorted by time for rolling
        calc_df = calc_df.sort_values('TransferStartTime')
        
        # We need to handle the merge back. Since (Entity, Time) might not be unique,
        # but the value should be identical for duplicates (since they share the same "past"),
        # we can drop duplicates in the result before merging.
        
        entities = ['MachineAttrGLIDEIN_Site', 'Endpoint', 'TransferPathCluster']
        # Map column names to shorter prefixes
        entity_prefixes = {
            'MachineAttrGLIDEIN_Site': 'Site', 
            'Endpoint': 'Endpoint',
            'TransferPathCluster': 'Path'
        }
        
        for entity in entities:
            if entity not in df.columns:
                continue
                
            prefix = entity_prefixes.get(entity, entity)
            
            # Set index to time for rolling
            # We filter to only necessary columns to speed up
            temp = calc_df[[entity, 'TransferStartTime', 'Success', 'Failure']].copy()
            temp = temp.set_index('TransferStartTime').sort_index()
            
            # Group by entity
            grouped = temp.groupby(entity)
            
            for w in [10, 60]:
                w_str = f'{w}min'
                
                # Calculate rolling sums
                # closed='left' excludes the current time point
                try:
                    rolled = grouped[['Success', 'Failure']].rolling(w_str, closed='left').sum()
                except ValueError as e:
                    # Fallback for older pandas or if closed='left' issues
                    # Shift manually? No, time-aware shift is hard.
                    # Assume standard rolling (inclusive) and subtract self?
                    # But self is 0 or 1.
                    # If we use closed='left', it's cleaner.
                    # If it fails, we skip.
                    print(f"Warning: Could not calculate rolling window for {entity} {w}min: {e}")
                    continue
                
                # rolled index is (Entity, TransferStartTime)
                # Rename columns
                rolled.columns = [f'{prefix}_Success_Last{w}Min', f'{prefix}_Fail_Last{w}Min']
                
                # Reset index to make it mergeable
                rolled = rolled.reset_index()
                
                # Drop duplicates to avoid cartesian product on merge if multiple events at same time
                # (They have same rolling value)
                rolled = rolled.drop_duplicates(subset=[entity, 'TransferStartTime'])
                
                # Merge back to main df
                # We merge on Entity and TransferStartTime
                df = pd.merge(df, rolled, on=[entity, 'TransferStartTime'], how='left')
                
                # Fill NaNs (start of window) with 0
                df[f'{prefix}_Success_Last{w}Min'] = df[f'{prefix}_Success_Last{w}Min'].fillna(0)
                df[f'{prefix}_Fail_Last{w}Min'] = df[f'{prefix}_Fail_Last{w}Min'].fillna(0)

    # Encode categorical variables
    le_dict = {}
    # Base features (categorical)
    base_categorical = [c for c in categorical_cols if c in df.columns]
    
    for col in base_categorical:
        le = LabelEncoder()
        df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    # Add noise to TransferFileBytes for predictive model to avoid overfitting to specific file sizes
    if 'TransferFileBytes' in df.columns:
        # Add random noise +/- 5%
        noise = np.random.uniform(0.95, 1.05, size=len(df))
        df['TransferFileBytes_Noisy'] = df['TransferFileBytes'] * noise
        df['TransferFileBytes_Noisy'] = df['TransferFileBytes_Noisy'].fillna(0)
    else:
        df['TransferFileBytes_Noisy'] = 0
            
    # Define Feature Sets
    
    # Common Numerical Features
    common_numerical = [
        'DataAge', 'DayOfWeek', 'AttemptNumber', 'HourOfDay'
    ]
    # Add global sliding windows
    for w in [5, 10, 60]:
        common_numerical.append(f'TransfersStarted_Last{w}Min')
        common_numerical.append(f'TransferBytes_Last{w}Min')
        
    # Add per-entity sliding windows
    entity_sliding_features = []
    for w in [10, 60]:
        for prefix in ['Site', 'Endpoint', 'Path']:
            s_col = f'{prefix}_Success_Last{w}Min'
            f_col = f'{prefix}_Fail_Last{w}Min'
            if s_col in df.columns:
                entity_sliding_features.append(s_col)
            if f_col in df.columns:
                entity_sliding_features.append(f_col)
                
    # Fill missing numerical
    all_numerical = common_numerical + entity_sliding_features + ['Duration', 'TransferRate', 'TotalAttempts', 'TransferFileBytes', 'TransferFileBytes_Noisy']
    for col in all_numerical:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # 1. Predictive Model Features (Pre-transfer only)
    # Exclude Duration, TransferRate, Error info, TotalAttempts
    # Use Noisy File Bytes
    features_predictive = [c + '_encoded' for c in base_categorical] + common_numerical + entity_sliding_features + ['TransferFileBytes_Noisy']
    
    # 2. Diagnostic Model Features (Includes outcomes like Duration, Rate)
    # Still excluding explicit Error text to avoid triviality, but Duration/Rate are powerful proxies
    # Use Real File Bytes
    features_diagnostic = [c + '_encoded' for c in base_categorical] + common_numerical + entity_sliding_features + ['TransferFileBytes', 'Duration', 'TransferRate', 'TotalAttempts']
    
    # Filter features that actually exist
    features_predictive = [f for f in features_predictive if f in df.columns]
    features_diagnostic = [f for f in features_diagnostic if f in df.columns]

    # Define Target
    # 0: Failure (Operator/Other)
    # 1: Success
    # 2: User Error (404)
    
    def get_target_class(row):
        if row['AttemptSuccess'] == 1:
            return 1
        
        # Check for 404 in error message
        error_msg = str(row.get('TransferError', '')).lower()
        if '404' in error_msg or 'not found' in error_msg:
            return 2
            
        return 0

    df['TargetClass'] = df.apply(get_target_class, axis=1)
    y = df['TargetClass']
    
    print(f"Target distribution:\n{y.value_counts()}")
    
    if len(y.unique()) < 2:
        print("Target has only one class. Cannot train model.")
        return

    # Train Predictive Model
    print("\nTraining Predictive Model (Pre-transfer features)...")
    X_pred = df[features_predictive]
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_pred, y, test_size=0.3, random_state=42)
    clf_predictive = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_predictive.fit(X_train_p, y_train_p)
    
    print("Predictive Model Evaluation:")
    print(classification_report(y_test_p, clf_predictive.predict(X_test_p)))

    # Train Diagnostic Model
    print("\nTraining Diagnostic Model (Full features)...")
    X_diag = df[features_diagnostic]
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_diag, y, test_size=0.3, random_state=42)
    clf_diagnostic = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_diagnostic.fit(X_train_d, y_train_d)
    
    print("Diagnostic Model Evaluation:")
    print(classification_report(y_test_d, clf_diagnostic.predict(X_test_d)))
    
    # Return dictionary of results
    return {
        'predictive': {
            'model': clf_predictive,
            'X_train': X_train_p,
            'X_test': X_test_p,
            'features': features_predictive
        },
        'diagnostic': {
            'model': clf_diagnostic,
            'X_train': X_train_d,
            'X_test': X_test_d,
            'features': features_diagnostic
        },
        'y_train': y_train_p, # Same for both
        'y_test': y_test_p,   # Same for both
        'le_dict': le_dict,
        'df': df # Return processed DF if needed
    }


if __name__ == "__main__":
    data_file = os.path.join("data", "ap40_sample.csv")
    if os.path.exists(data_file):
        analyze_failures(data_file)
    else:
        print(f"Data file {data_file} not found.")
