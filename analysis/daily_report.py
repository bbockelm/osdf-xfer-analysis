import pandas as pd
import os
import glob
import time
import re
import openai
import shap
import matplotlib.pyplot as plt
import io
import base64
from urllib.parse import urlparse
from dotenv import load_dotenv
from datetime import datetime, timedelta
from train_model import analyze_failures
import numpy as np
from sklearn.metrics import classification_report

# Load environment variables from .env file
load_dotenv()

DATA_DIR = "data"
REPORTS_DIR = "reports"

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

def is_actionable_error(error_msg):
    if not isinstance(error_msg, str):
        return False
    error_msg = error_msg.lower()
    # 404s are usually user errors (wrong path), not operator errors
    if '404' in error_msg or 'not found' in error_msg:
        return False
    return True

def get_failure_rates(df, group_col, min_attempts=100):
    if group_col not in df.columns or 'AttemptSuccess' not in df.columns:
        return {}
    
    # Group by column and calculate counts
    stats = df.groupby(group_col)['AttemptSuccess'].agg(['count', 'sum'])
    stats['failures'] = stats['count'] - stats['sum']
    stats['failure_rate'] = (stats['failures'] / stats['count']) * 100
    
    # Filter by minimum attempts to avoid noise
    stats = stats[stats['count'] >= min_attempts]
    
    # Sort by failure rate descending
    return stats.sort_values('failure_rate', ascending=False).head(5).to_dict('index')

def generate_ai_prompt(stats, feature_ranking, failure_rates, site_breakdown, endpoint_breakdown, operator_errors, user_errors, report_dict=None, model_insights="", top_failure_context=""):
    # Load error advice
    error_advice = ""
    try:
        with open("error_advice.txt", "r") as f:
            error_advice = f.read()
    except Exception as e:
        print(f"Could not read error_advice.txt: {e}")

    prompt = f"""
You are an expert Site Reliability Engineer (SRE) and Data Analyst. 
I need you to write a daily report on OSDF transfer failures for the last 24 hours.

Here is the data analysis summary:

### General Statistics
- **Date**: {datetime.now().strftime('%Y-%m-%d')}
- **Total Transfers**: {stats['total']}
- **Success Rate**: {stats['success_rate']:.2f}%
- **Failed Transfers**: {stats['failures']}

### Failure Analysis (High Failure Rates)
These are the components with the highest failure rates (minimum 100 attempts).
Focus on these as they indicate systemic issues rather than just high volume.
**Prioritize discussing hotspots that have BOTH high failure rates AND high transfer volumes.**

{error_advice}

**Top Failing Endpoints (by Rate):**
"""
    for item, data in failure_rates['endpoints'].items():
        prompt += f"- {item}: {data['failure_rate']:.2f}% failure rate ({data['failures']}/{data['count']} failed). Volume: {'HIGH' if data['count'] > 1000 else 'Moderate'}\n"

    prompt += "\n**Top Failing Sites (by Rate):**\n"
    for item, data in failure_rates['sites'].items():
        prompt += f"- {item}: {data['failure_rate']:.2f}% failure rate ({data['failures']}/{data['count']} failed). Volume: {'HIGH' if data['count'] > 1000 else 'Moderate'}\n"

    prompt += "\n### Deep Dive: Top Failing Sites\n"
    prompt += "Here is a detailed breakdown of the top failing sites to help identify root causes:\n"
    
    for site, data in site_breakdown.items():
        prompt += f"\n#### Site: {site} ({data['count']} failures)\n"
        
        prompt += "**Top Cleaned Error Messages:**\n"
        for err, count in data['top_errors'].items():
            prompt += f"- `{err}`: {count}\n"

        prompt += "**Top Raw Error Messages (for debugging):**\n"
        for err, count in data['top_raw_errors'].items():
            prompt += f"- `{err}`: {count}\n"
            
        prompt += "**Problematic Endpoints:**\n"
        for ep, count in data['top_endpoints'].items():
            prompt += f"- {ep}: {count}\n"
            
        prompt += "**Affected Paths (Prefixes):**\n"
        for path, count in data['top_paths'].items():
            prompt += f"- `{path}`: {count}\n"
            
        prompt += "**Transfer Direction:**\n"
        for direction, count in data['directions'].items():
            prompt += f"- {direction}: {count}\n"
            
        if data['correlations']:
            prompt += "**Highly Correlated Attributes (>80% of failures):**\n"
            for attr, val in data['correlations'].items():
                prompt += f"- {attr}: {val}\n"
        
        if 'top_owner' in data:
            prompt += f"**Top Owner:** {data['top_owner']}\n"
        if 'top_project' in data:
            prompt += f"**Top Project:** {data['top_project']}\n"

    prompt += "\n### Deep Dive: Top Failing Endpoints\n"
    prompt += "Here is a detailed breakdown of the top failing endpoints:\n"
    
    for ep, data in endpoint_breakdown.items():
        prompt += f"\n#### Endpoint: {ep} ({data['count']} failures)\n"
        
        prompt += "**Top Cleaned Error Messages:**\n"
        for err, count in data['top_errors'].items():
            prompt += f"- `{err}`: {count}\n"

        prompt += "**Top Raw Error Messages (for debugging):**\n"
        for err, count in data['top_raw_errors'].items():
            prompt += f"- `{err}`: {count}\n"
            
        prompt += "**Top Failing Sites (Sources):**\n"
        for site, count in data['top_sites'].items():
            prompt += f"- {site}: {count}\n"
            
        prompt += "**Affected Paths (Prefixes):**\n"
        for path, count in data['top_paths'].items():
            prompt += f"- `{path}`: {count}\n"
            
        if data['correlations']:
            prompt += "**Highly Correlated Attributes (>80% of failures):**\n"
            for attr, val in data['correlations'].items():
                prompt += f"- {attr}: {val}\n"

        if 'top_owner' in data:
            prompt += f"**Top Owner:** {data['top_owner']}\n"
        if 'top_project' in data:
            prompt += f"**Top Project:** {data['top_project']}\n"

    prompt += """
### Failure Modes Analysis
I have categorized the top errors into two groups:
1. **Operator Fixable**: Infrastructure issues (network, services) that the central team might address.
2. **User/Site Fixable**: Issues likely caused by user behavior (wrong path, permissions) or destination storage limits (which we do not control).

**Top Operator-Fixable Errors:**
"""
    for err, count in operator_errors.items():
        prompt += f"- `{err}`: {count}\n"

    prompt += "\n**Top User/Site-Fixable Errors:**\n"
    for err, count in user_errors.items():
        prompt += f"- `{err}`: {count}\n"

    prompt += f"""
**Feature Importance Ranking (Top Predictors of Failure):**
"""
    for feature, importance in feature_ranking[:10]:
        prompt += f"- {feature}: {importance:.4f}\n"

    if model_insights:
        prompt += f"""
### Model Findings: Significant Predictors of Failure
The machine learning model analyzed the transfers to identify the most significant predictors of failure.
Below are the specific attribute values (and combinations) that are most strongly associated with failures.
**Use these specific values to provide targeted recommendations.**

{model_insights}
"""

    if report_dict:
        prompt += f"""
### Model Performance
- **Predictive Model Accuracy (Pre-transfer)**: {stats.get('pred_accuracy', 'N/A')}
- **Diagnostic Model Accuracy**: {stats['model_accuracy']:.2f}
- **Precision (Failures)**: {report_dict.get('0', {}).get('precision', 'N/A')}
- **Recall (Failures)**: {report_dict.get('0', {}).get('recall', 'N/A')}
- **Precision (User Errors)**: {report_dict.get('2', {}).get('precision', 'N/A')}
- **Recall (User Errors)**: {report_dict.get('2', {}).get('recall', 'N/A')}
"""

    # Identify top 3 failing entities for summary
    entities = []
    for site, data in site_breakdown.items():
        entities.append({'name': site, 'type': 'Site', 'count': data['count']})
    for ep, data in endpoint_breakdown.items():
        entities.append({'name': ep, 'type': 'Endpoint', 'count': data['count']})
    
    top_3_entities = sorted(entities, key=lambda x: x['count'], reverse=True)[:3]
    top_3_list = "\n".join([f"   - {e['name']} ({e['type']})" for e in top_3_entities])

    prompt += f"""
### Instructions for the Report
Please write a professional daily report in Markdown format.
1. **Executive Summary**: Briefly summarize the health of the system (success rate, total volume).
2. **Major Incidents & Hotspots**: Use the "High Failure Rates" data to identify sites or endpoints that are unreliable. **Emphasize hotspots with a large number of transfers.**
    *   **CRITICAL**: Use the "Model Findings" section to identify specific combinations (e.g., Site X + Project Y) that are problematic. Mention these specific pairs in your analysis.
    *   For each hotspot, suggest **specific topics for further debugging** based on the "Highly Correlated Attributes" (e.g., if 90% of failures are from one Project, suggest checking that Project's credentials or usage pattern).
    *   Avoid generic advice like "investigate issues". Be specific based on the data provided.
3. **Failure Details**: For the top failing sites and endpoints identified in the "Deep Dive" sections, provide a summary of the failure modes.
    *   Use the **Raw Error Messages** to provide technical context (e.g., specific DNS timeouts, TLS handshake errors).
    *   Contrast the Raw Errors with the Cleaned Errors to explain what is actually happening (e.g., "Cleaned error says 'Timeout', but raw error shows it's specifically a DNS lookup timeout for host X").
4. **Failure Modes**: Split this section into two subsections:
    a. **Infrastructure Issues (Operator Fixable)**: Discuss network/service errors.
    b. **User/Site Issues**: Discuss 404s, permissions, and storage limits (explicitly mention we do not control destination storage).
5. **Model Findings**: Discuss the feature importance and the "Risky Attributes". 
    *   Explain *what* the model found to be the most dangerous configurations (e.g., "The model identified Project X as a primary risk factor...").
    *   Mention the model's ability to detect failures (Precision/Recall).
6. **Actionable Recommendations**: Suggest specific steps for the operations team (e.g., "Check firewall at Site X", "Investigate storage at Endpoint Y").
7. **Top Failure Summaries**: At the end of the report, create a section titled "Top Failure Summaries".
   For the following 3 components (which have the highest failure counts), provide a concise summary of their failure modes and potential root causes.
   **Crucially, if a specific Owner or Project is listed in the "Deep Dive" data for that component, identify them as the primary source of the failures.**
   Format:
   - **Component Name (Type)**
     - **Dominant Failure Mode**: (e.g., 404 Not Found)
     - **Primary User/Project**: (e.g., User X / Project Y - ONLY if data is available)
     - **Root Cause Insight**: (e.g., User requesting missing files, or Infrastructure timeout)

   Components to summarize:
{top_3_list}

Do not include the raw prompt text in the output. Just the report.
"""
    return prompt

def call_chatgpt(prompt, images=None):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY not found in environment variables.")
        return None
    
    try:
        client = openai.OpenAI(api_key=api_key)
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant writing technical reports."},
        ]
        
        user_content = [{"type": "text", "text": prompt}]
        
        if images:
            for img_data in images.values():
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_data['base64']}"
                    }
                })
            
        messages.append({"role": "user", "content": user_content})
        
        response = client.chat.completions.create(
            model="gpt-4o", 
            messages=messages
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        return None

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

def get_site_breakdown(failed_df):
    site_stats = {}
    if 'MachineAttrGLIDEIN_Site' not in failed_df.columns:
        return site_stats
        
    # Get top 5 failing sites
    top_sites = failed_df['MachineAttrGLIDEIN_Site'].value_counts().head(5).index.tolist()
    
    for site in top_sites:
        site_df = failed_df[failed_df['MachineAttrGLIDEIN_Site'] == site]
        
        # Top Actionable Errors
        if 'CleanedError' in site_df.columns:
            top_errors = site_df['CleanedError'].value_counts().head(3).to_dict()
        else:
            top_errors = {}

        # Top Raw Errors
        if 'TransferError' in site_df.columns:
            top_raw_errors = site_df['TransferError'].value_counts().head(3).to_dict()
        else:
            top_raw_errors = {}
            
        # Top Endpoints
        if 'Endpoint' in site_df.columns:
            top_endpoints = site_df['Endpoint'].value_counts().head(3).to_dict()
        else:
            top_endpoints = {}
            
        # Top Path Prefixes
        if 'TransferUrl' in site_df.columns:
            # Apply path extraction
            paths = site_df['TransferUrl'].apply(get_path_prefix)
            top_paths = paths.value_counts().head(3).to_dict()
        else:
            top_paths = {}

        # Transfer Direction
        if 'TransferDirection' in site_df.columns:
            directions = site_df['TransferDirection'].value_counts().to_dict()
        else:
            directions = {}
            
        # Correlated Attributes
        correlations = get_correlated_attributes(site_df)
        
        # Top Owner and Project
        top_owner = get_top_attribute(site_df, 'Owner')
        top_project = get_top_attribute(site_df, 'ProjectName')
            
        site_stats[site] = {
            'count': len(site_df),
            'top_errors': top_errors,
            'top_raw_errors': top_raw_errors,
            'top_endpoints': top_endpoints,
            'top_paths': top_paths,
            'directions': directions,
            'correlations': correlations,
            'top_owner': top_owner,
            'top_project': top_project
        }
        
    return site_stats

def get_endpoint_breakdown(failed_df):
    endpoint_stats = {}
    if 'Endpoint' not in failed_df.columns:
        return endpoint_stats
        
    # Get top 5 failing endpoints
    top_endpoints = failed_df['Endpoint'].value_counts().head(5).index.tolist()
    
    for endpoint in top_endpoints:
        ep_df = failed_df[failed_df['Endpoint'] == endpoint]
        
        # Top Cleaned Errors
        if 'CleanedError' in ep_df.columns:
            top_errors = ep_df['CleanedError'].value_counts().head(3).to_dict()
        else:
            top_errors = {}

        # Top Raw Errors
        if 'TransferError' in ep_df.columns:
            top_raw_errors = ep_df['TransferError'].value_counts().head(3).to_dict()
        else:
            top_raw_errors = {}
            
        # Top Sites (Where the failures are coming from)
        if 'MachineAttrGLIDEIN_Site' in ep_df.columns:
            top_sites = ep_df['MachineAttrGLIDEIN_Site'].value_counts().head(3).to_dict()
        else:
            top_sites = {}
            
        # Top Path Prefixes
        if 'TransferUrl' in ep_df.columns:
            paths = ep_df['TransferUrl'].apply(get_path_prefix)
            top_paths = paths.value_counts().head(3).to_dict()
        else:
            top_paths = {}

        # Correlated Attributes
        correlations = get_correlated_attributes(ep_df)
        
        # Top Owner and Project
        top_owner = get_top_attribute(ep_df, 'Owner')
        top_project = get_top_attribute(ep_df, 'ProjectName')
            
        endpoint_stats[endpoint] = {
            'count': len(ep_df),
            'top_errors': top_errors,
            'top_raw_errors': top_raw_errors,
            'top_sites': top_sites,
            'top_paths': top_paths,
            'correlations': correlations,
            'top_owner': top_owner,
            'top_project': top_project
        }
        
    return endpoint_stats

def get_responsibility(error_msg):
    if not isinstance(error_msg, str):
        return 'Unknown'
    error_msg = error_msg.lower()
    
    # User/Site responsibilities
    if '404' in error_msg or 'not found' in error_msg:
        return 'User'
    if '403' in error_msg or 'permission' in error_msg or 'auth' in error_msg:
        return 'User'
    if '507' in error_msg or 'insufficient storage' in error_msg:
        return 'User'
    if 'quota' in error_msg:
        return 'User'
        
    # Operator responsibilities
    return 'Operator'

def get_correlated_attributes(df):
    correlations = {}
    cols_to_check = ['ProjectName', 'PelicanClientVersion', 'TransferProtocol', 'Owner']
    
    for col in cols_to_check:
        if col in df.columns:
            top_val = df[col].value_counts().head(1)
            if not top_val.empty:
                val = top_val.index[0]
                count = top_val.values[0]
                total = len(df)
                if count / total > 0.8: # If > 80% of failures share this attribute
                    correlations[col] = f"{val} ({count}/{total})"
    return correlations

def generate_shap_plots(clf, X_train, feature_names, failed_df, save_dir=REPORTS_DIR):
    plots = {}
    try:
        print("Generating SHAP plots...")
        # Use TreeExplainer for Random Forest
        explainer = shap.TreeExplainer(clf)
        
        # 1. Global Summary Plot
        # Subsample for speed
        sample_size = min(100, len(X_train))
        X_sample = X_train.sample(sample_size, random_state=42)
        
        # Get SHAP values (legacy interface for summary plot)
        shap_values_list = explainer.shap_values(X_sample)
        vals = shap_values_list[1] if isinstance(shap_values_list, list) else shap_values_list
        
        readable_names = [get_readable_feature_name(f) for f in feature_names]
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(vals, X_sample, feature_names=readable_names, max_display=12, show=False)
        
        summary_filename = os.path.join(save_dir, f"shap_summary_{datetime.now().strftime('%Y-%m-%d')}.png")
        plt.savefig(summary_filename, bbox_inches='tight')
        plt.close()
        
        # Encode for ChatGPT
        with open(summary_filename, "rb") as image_file:
            plots['summary'] = {
                'path': summary_filename,
                'base64': base64.b64encode(image_file.read()).decode('utf-8')
            }

        # 2. Local Waterfall Plot (Explainer for a specific failure)
        # Find a representative failure (e.g., from the most common failure mode)
        if not failed_df.empty:
            # Pick the first failure from the dataframe (which is already filtered for failures)
            # Ideally, we pick one that the model *correctly* predicted as failure, but here we just pick a failure.
            # We need the feature vector for this failure.
            # We need to find this row in X_train or X_test, or just transform it.
            # Since we don't have the transformed row easily accessible here without re-encoding, 
            # we will try to find a row in X_train that corresponds to a failure (Target=0).
            
            # Actually, X_train is just numbers. We need to know which ones are failures.
            # We passed X_train, but not y_train to this function.
            # Let's just pick a row from X_train that has a high probability of failure according to the model.
            
            probs = clf.predict_proba(X_sample)
            # probs[:, 0] is probability of failure (class 0)
            failure_indices = np.argsort(probs[:, 0])[::-1] # Sort by failure prob descending
            
            if len(failure_indices) > 0:
                top_failure_idx = failure_indices[0]
                
                # For waterfall, we need the Explanation object (new interface)
                # explainer(X) returns an Explanation object
                # Note: TreeExplainer with Random Forest might be slow for exact values, approximate is default
                explanation = explainer(X_sample)
                
                # The explanation object for class 1 (Success). 
                # Low value = Failure.
                # We want to explain why it is Low (Failure).
                
                # explanation is [N_samples, N_features, N_classes] or [N_samples, N_features] depending on model
                # For RF classifier, it is usually [N_samples, N_features, N_classes]
                
                # We want the explanation for the chosen instance
                # explanation[top_failure_idx] is the instance
                # explanation[top_failure_idx, :, 1] is the explanation for Class 1 (Success)
                
                instance_explanation = explanation[top_failure_idx, :, 1]
                
                # Update feature names in the explanation object for display
                instance_explanation.feature_names = readable_names
                
                plt.figure(figsize=(8, 8))
                shap.plots.waterfall(instance_explanation, max_display=12, show=False)
                
                waterfall_filename = os.path.join(save_dir, f"shap_waterfall_{datetime.now().strftime('%Y-%m-%d')}.png")
                plt.savefig(waterfall_filename, bbox_inches='tight')
                plt.close()
                
                with open(waterfall_filename, "rb") as image_file:
                    plots['waterfall'] = {
                        'path': waterfall_filename,
                        'base64': base64.b64encode(image_file.read()).decode('utf-8')
                    }

        return plots
    except Exception as e:
        print(f"Error generating SHAP plots: {e}")
        return {}

def get_readable_feature_name(name):
    mapping = {
        'Endpoint_encoded': 'Endpoint',
        'MachineAttrGLIDEIN_ResourceName_encoded': 'Resource Name',
        'MachineAttrGLIDEIN_Site_encoded': 'Site',
        'TransferProtocol_encoded': 'Protocol',
        'ServerVersion_encoded': 'Server Version',
        'Owner_encoded': 'Owner',
        'ProjectName_encoded': 'Project',
        'TransferDirection_encoded': 'Direction',
        'PelicanClientVersion_encoded': 'Client Version',
        'Host_encoded': 'Host',
        'IsRetryable_encoded': 'Is Retryable',
        'TransferScheme_encoded': 'Scheme',
        'TransferPathCluster_encoded': 'Path Cluster',
        'ErrorCategory_encoded': 'Error Category',
        'CleanedError_encoded': 'Error Message',
        'TransferFileBytes': 'File Size',
        'TransferFileBytes_Noisy': 'File Size (Noisy)',
        'DataAge': 'Data Age',
        'DayOfWeek': 'Day of Week',
        'TotalAttempts': 'Total Attempts',
        'AttemptNumber': 'Attempt Number',
        'Duration': 'Duration',
        'TransferRate': 'Transfer Rate',
        'TransfersStarted_Last5Min': 'Activity (5m)',
        'TransferBytes_Last5Min': 'Volume (5m)',
        'TransfersStarted_Last10Min': 'Activity (10m)',
        'TransferBytes_Last10Min': 'Volume (10m)',
        'TransfersStarted_Last60Min': 'Activity (60m)',
        'TransferBytes_Last60Min': 'Volume (60m)'
    }
    return mapping.get(name, name)

def get_model_insights(df, feature_ranking, top_n=5):
    insights = ""
    
    # 1. Single Feature Analysis
    top_categorical = []
    
    for feature_name, importance in feature_ranking[:top_n]:
        # feature_name is like 'ProjectName_encoded'
        original_col = feature_name.replace('_encoded', '')
        
        if original_col in df.columns:
            # Track categorical features for interaction analysis later
            # Check if it's actually categorical (object or low cardinality int)
            is_categorical = False
            if df[original_col].dtype == 'object':
                is_categorical = True
            elif len(df[original_col].unique()) < 50:
                is_categorical = True
                
            if is_categorical and original_col not in top_categorical:
                top_categorical.append(original_col)

            # Calculate failure rates for this column
            if 'AttemptSuccess' not in df.columns:
                continue
                
            stats = df.groupby(original_col)['AttemptSuccess'].agg(['count', 'sum'])
            stats['failures'] = stats['count'] - stats['sum']
            stats['rate'] = (stats['failures'] / stats['count']) * 100
            
            # Filter for significant volume (e.g., > 10 attempts)
            stats = stats[stats['count'] > 10]
            
            # Sort by rate
            risky_values = stats.sort_values('rate', ascending=False).head(3)
            
            if not risky_values.empty:
                insights += f"\n**{original_col}** (Importance: {importance:.4f}):\n"
                for val, row in risky_values.iterrows():
                    insights += f"- {val}: {row['rate']:.1f}% failure rate ({row['failures']}/{row['count']})\n"

    # 2. Pairwise Interaction Analysis (Top 2 Categorical Features)
    if len(top_categorical) >= 2:
        col1 = top_categorical[0]
        col2 = top_categorical[1]
        
        insights += f"\n**High Risk Combinations ({col1} + {col2})**:\n"
        
        try:
            stats = df.groupby([col1, col2])['AttemptSuccess'].agg(['count', 'sum'])
            stats['failures'] = stats['count'] - stats['sum']
            stats['rate'] = (stats['failures'] / stats['count']) * 100
            
            # Filter for significant volume
            stats = stats[stats['count'] > 20]
            
            # Sort by rate
            risky_pairs = stats.sort_values('rate', ascending=False).head(5)
            
            for (val1, val2), row in risky_pairs.iterrows():
                insights += f"- {val1} & {val2}: {row['rate']:.1f}% failure rate ({row['failures']}/{row['count']})\n"
        except Exception as e:
            print(f"Error calculating pairwise insights: {e}")

    return insights

def get_top_attribute(df, col):
    if col in df.columns:
        top = df[col].value_counts().head(1)
        if not top.empty:
            return f"{top.index[0]} ({top.values[0]}/{len(df)})"
    return "Unknown"

def main():
    print("Loading data...")
    df = load_all_data()
    if df is None or df.empty:
        print("No data found.")
        return

    # Filter for last 24 hours
    # TransferEndTime is unix timestamp
    cutoff = time.time() - (24 * 3600)
    if 'TransferEndTime' in df.columns:
        df_24h = df[df['TransferEndTime'] >= cutoff].copy()
    else:
        print("TransferEndTime column missing.")
        return

    print(f"Records in last 24h: {len(df_24h)}")
    if len(df_24h) == 0:
        print("No data in last 24 hours.")
        return

    # Calculate Stats
    total = len(df_24h)
    successes = df_24h['AttemptSuccess'].sum() if 'AttemptSuccess' in df_24h.columns else 0
    failures = total - successes
    success_rate = (successes / total) * 100 if total > 0 else 0

    # Error Analysis on Failures
    failed_df = df_24h[df_24h['AttemptSuccess'] == 0].copy()
    
    failure_rates = {
        'endpoints': {},
        'sites': {}
    }
    
    if not failed_df.empty:
        if 'TransferError' in failed_df.columns:
            failed_df['CleanedError'] = failed_df['TransferError'].apply(clean_error_message)
            failed_df['ErrorCategory'] = failed_df['TransferError'].apply(categorize_error)
            failed_df['Responsibility'] = failed_df['CleanedError'].apply(get_responsibility)
            
            operator_errors = failed_df[failed_df['Responsibility'] == 'Operator']['CleanedError'].value_counts().head(5).to_dict()
            user_errors = failed_df[failed_df['Responsibility'] == 'User']['CleanedError'].value_counts().head(5).to_dict()
            
            top_categories = failed_df['ErrorCategory'].value_counts().head(5).to_dict()
        else:
            operator_errors = {}
            user_errors = {}
            top_categories = {}
            
        # Calculate Failure Rates
        if 'Endpoint' in df_24h.columns:
            failure_rates['endpoints'] = get_failure_rates(df_24h, 'Endpoint')
        if 'MachineAttrGLIDEIN_Site' in df_24h.columns:
            failure_rates['sites'] = get_failure_rates(df_24h, 'MachineAttrGLIDEIN_Site')
            
        # Site Breakdown
        site_breakdown = get_site_breakdown(failed_df)
        
        # Endpoint Breakdown
        endpoint_breakdown = get_endpoint_breakdown(failed_df)
    else:
        operator_errors = {}
        user_errors = {}
        top_categories = {}
        site_breakdown = {}
        endpoint_breakdown = {}
        failure_rates = {'endpoints': {}, 'sites': {}}

    # Run Model Analysis
    print("Running model analysis on 24h data...")
    shap_plots = {}
    try:
        # clf, X_train, X_test, y_train, y_test, feature_names, le_dict = analyze_failures(df_24h)
        results = analyze_failures(df_24h)
        
        # Use Diagnostic Model for Insights/SHAP
        diag = results['diagnostic']
        clf = diag['model']
        X_train = diag['X_train']
        X_test = diag['X_test']
        feature_names = diag['features']
        
        y_train = results['y_train']
        y_test = results['y_test']
        le_dict = results['le_dict']
        
        # Get Feature Importance
        importances = clf.feature_importances_
        indices = importances.argsort()[::-1]
        feature_ranking = [(feature_names[i], importances[i]) for i in indices]
        
        # Calculate Accuracy on Test Set
        accuracy = clf.score(X_test, y_test)
        y_pred = clf.predict(X_test)
        # Handle multi-class classification report
        # 0: Failure, 1: Success, 2: User Error
        report_dict = classification_report(y_test, y_pred, output_dict=True)
        
        # Predictive Model Stats
        pred = results['predictive']
        pred_acc = pred['model'].score(pred['X_test'], y_test)
        print(f"Predictive Model Accuracy: {pred_acc:.2f}")
        
        # Get Model Insights (Risky Attributes)
        model_insights = get_model_insights(df_24h, feature_ranking)
        # model_insights += f"\n\n**Predictive Model Accuracy (Pre-transfer features only):** {pred_acc:.2%}"
        
        # Generate SHAP plots
        # shap_plots = generate_shap_plots(clf, X_train, feature_names, failed_df)
        shap_plots = {}
        
    except Exception as e:
        print(f"Model training failed: {e}")
        feature_ranking = []
        accuracy = 0.0
        report_dict = None
        model_insights = ""

    stats = {
        'total': total,
        'failures': failures,
        'success_rate': success_rate,
        'top_categories': top_categories,
        'model_accuracy': accuracy,
        'pred_accuracy': f"{pred_acc:.2%}" if 'pred_acc' in locals() else "N/A"
    }

    # Generate Prompt
    prompt = generate_ai_prompt(stats, feature_ranking, failure_rates, site_breakdown, endpoint_breakdown, operator_errors, user_errors, report_dict, model_insights)
    
    # if shap_plots:
    #     prompt += "\n\nI have attached two SHAP plots:\n"
    #     prompt += "1. A **Summary Plot** showing global feature importance.\n"
    #     prompt += "2. A **Waterfall Plot** explaining a specific high-probability failure case.\n"
    #     prompt += "Please analyze these plots in the 'Model Findings' section. Explain why the specific failure case occurred based on the waterfall plot."

    # Try to get report from ChatGPT
    print("Asking ChatGPT to generate report...")
    report_text = call_chatgpt(prompt, shap_plots)
    
    if report_text:
        report_filename = os.path.join(REPORTS_DIR, f"report_chatgpt_{datetime.now().strftime('%Y-%m-%d')}.md")
        with open(report_filename, "w") as f:
            f.write(report_text)
            # if 'summary' in shap_plots:
            #     f.write(f"\n\n### Global Feature Importance (Summary Plot)\n![SHAP Summary]({os.path.basename(shap_plots['summary']['path'])})\n")
            # if 'waterfall' in shap_plots:
            #     f.write(f"\n\n### Example Failure Explanation (Waterfall Plot)\n![SHAP Waterfall]({os.path.basename(shap_plots['waterfall']['path'])})\n")
        print(f"Report generated by ChatGPT: {report_filename}")
    else:
        # Fallback: Save prompt
        prompt_filename = os.path.join(REPORTS_DIR, f"prompt_{datetime.now().strftime('%Y-%m-%d')}.txt")
        with open(prompt_filename, "w") as f:
            f.write(prompt)
        print(f"Could not generate report with ChatGPT. Saved prompt to: {prompt_filename}")

if __name__ == "__main__":
    main()
