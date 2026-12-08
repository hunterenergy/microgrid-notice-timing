# Microgrid notice timing

Code and data for the microgrid notice-timing experiments. Run the commands from the repository root. The scheduling commands use saved LLM interpretations and do not need an API key.

## Single-bus experiments

Use Python 3.13 in a fresh environment:

```bash
python -m pip install -r requirements.txt
python runs/R3/confirmation/run_confirmation.py
python runs/R3/confirmation/run_cost_sensitivity.py --battery-cost 190
python runs/R3/confirmation/run_cost_sensitivity.py --battery-cost 760
python runs/R7/confirmation_time/run.py
```

## Network experiments

Check the archived results without a solver:

```bash
python runs/R6/combined_v1/confirmation/reproduce.py --verify
```

For a new network run, use a separate Python 3.12 environment:

```bash
python -m pip install -r requirements-network.txt
python runs/R6/combined_v1/confirmation/reproduce.py --smoke
python runs/R6/combined_v1/confirmation/reproduce.py --execute
```

New results are saved in `outputs/`.

## Run the LLM again

Use **your own** Volcengine Ark API key and an account with access to `deepseek-v4-pro-260425`. No author API key is included. Set `ARK_API_KEY` in your environment:

```bash
export ARK_API_KEY="YOUR_OWN_API_KEY"
python run_llm.py
```

In PowerShell, use `$env:ARK_API_KEY="YOUR_OWN_API_KEY"` instead of `export`. A full run makes 12 requests charged to your account. Use `--limit 1` for one notice or `--dry-run` to check inputs without calling the API. `--model` and `--base-url` can override the defaults.

New responses and interpretations go to `outputs/llm/`. They may differ from the saved outputs. To evaluate all 12 new interpretations:

```bash
python runs/R3/confirmation/run_confirmation.py --parser-status outputs/llm/parser_status.csv --output outputs/R3_new_llm
python runs/R7/confirmation_time/run.py --parser-status outputs/llm/parser_status.csv --output outputs/R7_new_llm
```

For the network experiment, add `--semantic-cache outputs/llm/semantic_cache.json` to its `--execute` command in the network environment.

## Figures

With the first environment and Times New Roman installed:

```bash
python figures/paper/plot_fig3.py
```

Replace `3` with any number from `2` to `7`.  Exported figures are in `figures/paper/images/`.
