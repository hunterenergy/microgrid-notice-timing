# Microgrid notice timing

Code and data for the microgrid notice-timing experiments. Run the commands from the repository root. No API key is needed.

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

## Figures

With the first environment and Times New Roman installed:

```bash
python figures/paper/plot_fig3.py
```

Replace `3` with any number from `2` to `7`. Figure 1 uses `figures/paper/plot_fig1.jsx` in Adobe Illustrator. Exported figures are in `figures/paper/images/`.
