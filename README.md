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

Choose your model and API base URL, and use your own API key. There is no default model or provider:

```bash
export LLM_API_KEY="YOUR_OWN_API_KEY"
python run_llm.py --model YOUR_MODEL_ID --base-url https://YOUR_PROVIDER/v1
```

In PowerShell, use `$env:LLM_API_KEY="YOUR_OWN_API_KEY"` instead of `export`. Model and base URL can also be set through `LLM_MODEL` and `LLM_BASE_URL`.

The default format is OpenAI-compatible Chat Completions. Use `--api-format responses` for a Responses endpoint, or `--chat-token-field max_completion_tokens` if required by your Chat Completions service. Provider-specific APIs need an adapter. Localhost HTTP endpoints are also accepted; a key is optional there.

The paper used `deepseek-v4-pro-260425` at `https://ark.cn-beijing.volces.com/api/v3`, with `--api-format responses` and a 2500-token output limit. This records the experiment setup; it is not a runtime default. Changing the model may change the results.

A full run makes 12 requests, billed by your provider where applicable. Use `--limit 1` for one notice or `--dry-run` to check the configuration without calling the API.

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
