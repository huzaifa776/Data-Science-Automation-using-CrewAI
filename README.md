# Data Science Automation using CrewAI

Automated regression workflow using **CrewAI agents** that plan, preprocess data, train a model, and evaluate results inside a notebook.

The project predicts **`Units Sold`** from weekly supplement sales data using a multi-agent pipeline and a custom notebook code execution tool.

## Project Structure

- `Data_Science_Automation_using_CrewAI.ipynb` — main notebook with end-to-end CrewAI workflow
- `notebookExecutor.py` — custom CrewAI tool (`NotebookCodeExecutor`) that executes generated Python code in notebook scope
- `Supplement_Sales_Weekly.csv` — input dataset
- `readme.md` — project documentation

## Workflow Overview

The notebook builds a sequential Crew with 3 agents:

1. **Planner Agent**
	 - Creates the ML execution plan for regression
2. **Analysis/Preprocessing Agent**
	 - Inspects data
	 - Converts and sorts dates
	 - Drops identifier columns
	 - One-hot encodes categorical fields
	 - Creates `X_train`, `X_test`, `y_train`, `y_test`
3. **Modeling/Evaluation Agent**
	 - Trains `RandomForestRegressor`
	 - Computes MAE, MSE, RMSE, and R²
	 - Prints top 10 feature importances

## Prerequisites

- Python 3.10+
- A Google Gemini API key
- Jupyter Notebook or Google Colab

Core Python packages used:

- `crewai`
- `crewai-tools`
- `langchain_google_genai`
- `litellm`
- `pandas`
- `numpy`
- `scikit-learn`

## Setup

### Option A: Google Colab (recommended for this notebook as written)

1. Open `Data_Science_Automation_using_CrewAI.ipynb` in Colab.
2. Add your API key in Colab Secrets as `GOOGLE_API_KEY`.
3. Run notebook cells top-to-bottom.

### Option B: Local Jupyter

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install crewai crewai-tools langchain_google_genai litellm pandas numpy scikit-learn
```

3. Export your key before running:

```bash
export GOOGLE_API_KEY="your_key_here"
export GEMINI_API_KEY="your_key_here"
```

4. Open and run `Data_Science_Automation_using_CrewAI.ipynb`.

> Note: One notebook cell imports `google.colab.userdata`. If running locally, either skip/adjust that line or rely on environment variables.

## How to Run

1. Ensure `Supplement_Sales_Weekly.csv` is in the same directory as the notebook.
2. Run all notebook cells in sequence.
3. The final output includes:
	 - planning output
	 - preprocessing execution logs
	 - model metrics
	 - feature importance summary

## Expected Data Columns

The dataset is expected to include:

- `Date`
- `Product Name`
- `Category`
- `Units Sold` (target)
- `Price`
- `Discount`
- `Location`
- `Platform`

## Troubleshooting

- **Missing API key / auth errors**
	- Ensure `GOOGLE_API_KEY` is set (and optionally `GEMINI_API_KEY`).
- **Package import errors**
	- Re-run install cells or install packages in your active environment.
- **Tool execution failures**
	- Check generated code logs from `NotebookCodeExecutor` output.
- **Kernel state issues**
	- Restart kernel and re-run all cells from the top.

## Notes

- The custom tool executes code via `exec(...)` in notebook global scope to let agents share variables across tasks.
- This project is designed as a learning/demo workflow for agentic data science automation.
