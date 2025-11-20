import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import openai

def analyze_failures(data_file):
    print(f"Analyzing {data_file}...")
    df = pd.read_csv(data_file)
    
    # Preprocessing
    # Convert timestamp to datetime
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Encode categorical variables
    le = LabelEncoder()
    categorical_cols = ['source_site', 'destination_site', 'cache_server']
    for col in categorical_cols:
        if col in df.columns:
            df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
            
    # Define features and target
    features = [col + '_encoded' for col in categorical_cols if col in df.columns]
    if 'data_age' in df.columns:
        features.append('data_age')
        
    target = 'transfer_success'
    
    if target not in df.columns:
        print("Target column 'transfer_success' not found.")
        return

    X = df[features]
    y = df[target]
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred)
    print("Model Evaluation:")
    print(report)
    
    # Feature Importance
    importances = clf.feature_importances_
    feature_importance = dict(zip(features, importances))
    print("Feature Importance:")
    print(feature_importance)
    
    # Generate Summary
    generate_summary(report, feature_importance, df)

def generate_summary(report, feature_importance, df):
    """Generate a summary email using AI."""
    print("\nGenerating AI Summary...")
    
    recent_failures = df[df['transfer_success'] == 0].tail(5)
    failure_msgs = recent_failures['error_message'].tolist() if 'error_message' in df.columns else []
    
    prompt = f"""
    Analyze the following transfer failure data and provide a summary for the operations team.
    
    Model Performance:
    {report}
    
    Feature Importance (what predicts failure):
    {feature_importance}
    
    Recent Failure Messages:
    {failure_msgs}
    
    Please provide:
    1. Most likely cause of failures.
    2. What to investigate (based on feature importance).
    3. Summary of recent failure modes.
    """
    
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY not set. Skipping AI generation.")
        print("Prompt that would be sent:")
        print(prompt)
        return

    try:
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert system analyst."},
                {"role": "user", "content": prompt}
            ]
        )
        summary = response.choices[0].message.content
        print("\n--- Morning Report ---")
        print(summary)
        print("----------------------")
    except Exception as e:
        print(f"Error generating summary: {e}")

if __name__ == "__main__":
    # Example usage
    data_file = os.path.join("data", "sample_transfers.csv")
    if os.path.exists(data_file):
        analyze_failures(data_file)
    else:
        print(f"Data file {data_file} not found.")
