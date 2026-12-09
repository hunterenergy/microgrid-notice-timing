# Microgrid notice timing

## Dependencies

### Single-bus · Python 3.13

```bash
python -m pip install -r requirements.txt
```

### Network · separate Python 3.12 environment

```bash
python -m pip install -r requirements-network.txt
```

## Model and API key

Bash:

```bash
export LLM_MODEL="YOUR_MODEL_ID"
export LLM_BASE_URL="https://YOUR_PROVIDER/v1"
export LLM_API_KEY="YOUR_OWN_API_KEY"
```

PowerShell:

```powershell
$env:LLM_MODEL="YOUR_MODEL_ID"
$env:LLM_BASE_URL="https://YOUR_PROVIDER/v1"
$env:LLM_API_KEY="YOUR_OWN_API_KEY"
```

## Experiments

### Saved interpretations

```bash
python runs/R3/confirmation/run_confirmation.py
python runs/R3/confirmation/run_cost_sensitivity.py --battery-cost 190
python runs/R3/confirmation/run_cost_sensitivity.py --battery-cost 760
python runs/R7/confirmation_time/run.py
python runs/R6/combined_v1/confirmation/reproduce.py --execute
```

### New interpretations

```bash
python run_llm.py --api-format chat  # chat or responses
python runs/R3/confirmation/run_confirmation.py --parser-status outputs/llm/parser_status.csv --output outputs/R3_new_llm
python runs/R7/confirmation_time/run.py --parser-status outputs/llm/parser_status.csv --output outputs/R7_new_llm
python runs/R6/combined_v1/confirmation/reproduce.py --execute --semantic-cache outputs/llm/semantic_cache.json --output outputs/network_new_llm
```
