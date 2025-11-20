import os

REPORTS_DIR = "reports_raw"
SUMMARY_FILE = os.path.join(REPORTS_DIR, "analysis_summary.txt")
PROMPT_FILE = "chatgpt_prompt.txt"

def main():
    with open(SUMMARY_FILE, "r") as f:
        summary_content = f.read()
        
    prompt = f"""
You are an expert data analyst. I have trained a Random Forest model to analyze OSDF transfer failures. 
The model achieved 100% accuracy on the test set, likely due to the inclusion of error-related features which are direct indicators of failure.

Here is the feature importance ranking from the model:

{summary_content}

The top features are 'CleanedError', 'IsRetryable', and 'ErrorCategory'. This confirms that the specific error message is the strongest predictor of the 'AttemptSuccess' label.

Please write a human-readable report that:
1. Summarizes the model's findings.
2. Discusses the dominance of error-related features and what this implies (i.e., the model is effectively categorizing known failures rather than predicting them from environmental factors alone).
3. Highlights other interesting features like 'TotalAttempts', 'TransferRate', and 'ServerVersion' that appear lower in the list but might offer more actionable insights for system optimization.
4. Suggests next steps, such as retraining the model without the error text features to see if environmental factors (like 'Endpoint', 'Time', 'Activity Levels') can predict failures before they happen.

Format the report as a professional technical document.
"""

    with open(PROMPT_FILE, "w") as f:
        f.write(prompt)
        
    print(f"Prompt generated in {PROMPT_FILE}")

if __name__ == "__main__":
    main()
