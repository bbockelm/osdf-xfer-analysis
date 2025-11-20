# Makefile for OSDF Transfer Analysis Pipeline

PYTHON := python3
PIP := pip3
REQUIREMENTS := requirements.txt
REPORT_SCRIPT := analysis/daily_report.py
DATA_SCRIPT := data_collection/collect_epoch_transfers.py
REPORTS_DIR := reports

.PHONY: all setup data report clean help

# Default target
all: data report

# Install dependencies
setup:
	$(PIP) install -r $(REQUIREMENTS)

# Collect data
data:
	@echo "Collecting transfer data..."
	$(PYTHON) $(DATA_SCRIPT)

# Run the daily report pipeline
# This assumes OPENAI_API_KEY is set in the environment or in a .env file
report:
	@echo "Running daily report pipeline..."
	$(PYTHON) $(REPORT_SCRIPT)

# Clean up generated reports and plots
clean:
	@echo "Cleaning up reports directory..."
	rm -f $(REPORTS_DIR)/*.md $(REPORTS_DIR)/*.png $(REPORTS_DIR)/*.txt

# Show help
help:
	@echo "Available targets:"
	@echo "  make setup   - Install Python dependencies"
	@echo "  make data    - Collect transfer data from HTCondor"
	@echo "  make report  - Run the analysis and generate the daily report"
	@echo "  make clean   - Remove generated reports and images"
	@echo "  make all     - Run data collection and report generation (default)"
