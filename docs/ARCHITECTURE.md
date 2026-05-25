# Architecture

MeteoAgents has a backend pipeline and a web dashboard.

## Backend flow

```text
FastAPI request
   -> upload forecast CSV
   -> Data Quality Agent
   -> Forecast Correction Agent
   -> Quantile Report Agent
   -> Human approval
   -> Export tool
```

## Agents

- **Orchestrator Agent** coordinates the workflow and stops it when a step fails.
- **Data Quality Agent** validates the uploaded NWP forecast file.
- **Forecast Correction Agent** applies the PyTorch residual-correction model.
- **Quantile Report Agent** creates the final probabilistic forecast table.
- **LLM Summary Agent** is optional and only produces a readable summary.

## Tools

- `data_quality_tool.py`: parsing, lead-time calculation, missing values, duplicates.
- `model_inference_tool.py`: artifact loading, preprocessing, PyTorch inference.
- `quantile_tool.py`: quantiles per forecast horizon.
- `export_tool.py`: CSV export after approval.
- `logging_tool.py`: JSONL trace logs.

## Frontend

The React dashboard calls the FastAPI backend. It does not run the model directly. The browser sends requests to the API, and the API executes the Python pipeline locally.
