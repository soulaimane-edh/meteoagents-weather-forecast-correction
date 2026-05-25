# MeteoAgents context

MeteoAgents is a multi-agent system for local weather forecast correction.

The system uses NWP forecast variables as input, a PyTorch MLP model to predict the residual correction `obs_temp - t2m`, and quantile generation to produce a probabilistic forecast table.

## Agents

- **Orchestrator Agent**: coordinates the workflow and stops on failures.
- **Data Quality Agent**: validates and cleans the forecast CSV.
- **Forecast Correction Agent**: applies the trained PyTorch model.
- **Quantile Report Agent**: creates the final probabilistic forecast table.
- **Optional LLM Summary Agent**: summarizes reports and warnings. It does not predict weather.

## Model rule

The PyTorch model performs the weather correction. The optional LLM is only a reporting assistant.

## Final output

The final CSV columns are:

```text
forecast_date,target,horizon,q0.025,q0.25,q0.5,q0.75,q0.975
```

The horizon range is 6 to 168 hours in 6-hour steps.
