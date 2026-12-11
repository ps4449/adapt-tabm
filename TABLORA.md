# TabLoRA: setup and running guide

This is the practical guide to running TabLoRA experiments: data, configs, the TC2 cluster workflow, and reading results. For the project overview, architecture, findings and conclusion, see the main **[README](./README.md)**. The full experiment log is in **[`paper/exp/tabm-lora/RESULTS.md`](./paper/exp/tabm-lora/RESULTS.md)**.

## What changed in the code

**`paper/lib/deep.py`**: `LinearLoRAEnsemble` (after `LinearEfficientEnsemble`). All *k* ensemble members share a base weight *W*, and each learns its own low-rank update, scaled by γ:

```
output_i = x_i @ W.T + γ · (x_i @ A_i.T @ B_i.T) + bias_i
```

*B<sub>i</sub>* starts at zero, so every update starts at zero. γ is `lora_alpha / rank` if `lora_alpha` is set, `adapter_scale` if that is set, and 1.0 otherwise. Setting both is an error.

**`paper/bin/model.py`**: `arch_type = "tabm-lora"` replaces every linear layer in the backbone with `LinearLoRAEnsemble`. It accepts `rank`, `lora_alpha`, `adapter_scale` and `lora_input_scaling`. `lora_input_scaling = true` adds a per-head element-wise input scaling (`ScaleEnsemble`, random ±1 initialisation) before the backbone.

## Datasets

All data lives at `paper/data/<dataset>/`. Run the following once on the cluster to download all datasets:

```bash
cd ~/adapt-tabm/paper
mkdir -p local data
wget https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar \
    -O local/tabm-data.tar.gz
tar -xvf local/tabm-data.tar.gz -C data
```

This extracts all datasets into `paper/data/`.

Available: `california`, `adult`, `churn`, `higgs-small`, `covtype2`, `otto`, `diamond`, `house`, `microsoft`, `black-friday`.

### Datasets used in evaluation

| Dataset | Task | Target | Rows | Features | Categoricals | Notes |
|---------|------|--------|------|----------|--------------|-------|
| `california` | Regression | Median house value | 20,640 | 8 num | No | Baseline dataset for tuning |
| `adult` | Binary classification | Income >50K | 48,842 | 6 num + 8 cat | Yes (`cat_policy = "ordinal"`) | Census income prediction |
| `higgs-small` | Binary classification | Signal vs background | 98,050 | 28 num | No | Particle physics |
| `otto` | Multiclass (9 classes) | Product category | 61,878 | 93 num | No | Replaces covtype2 (too slow) |
| `diamond` | Regression | Price | 53,940 | 6 num + 3 cat | Yes (`cat_policy = "ordinal"`) | Gem price prediction |

`covtype2` (multiclass, ~500k rows) was excluded from evaluation. It takes ~1 hour per seed, so 15 seeds exceed the cluster's 5-hour wall time.

## Config

Each run is a directory under `paper/exp/tabm-lora/<dataset>/` named `<run>-evaluation/`, holding one TOML per seed (`0.toml` … `14.toml`). Only `0.toml` is needed to start: `bin/evaluate.py` creates the configs for seeds 1–14 from it.

TabLoRA's settings live in the `[model]` section. This is the best configuration found ([`california/0-rank4-tuned-evaluation/0.toml`](./paper/exp/tabm-lora/california/0-rank4-tuned-evaluation/0.toml)):

```toml
[model]
arch_type = "tabm-lora"
k = 32                              # number of ensemble heads
rank = 4                            # LoRA rank (2, 4, 8 and 16 were tried)
lora_alpha = 0.14822220178988132    # γ = lora_alpha / rank; or set adapter_scale instead
lora_input_scaling = true           # per-head input scaling; strongly recommended
share_training_batches = false
```

Everything else (optimizer, backbone, data) follows the original TabM configs.

For hyperparameter tuning, see [`california/0-tuning.toml`](./paper/exp/tabm-lora/california/0-tuning.toml). It searches jointly over `rank`, `lora_alpha`, `dropout`, `lr` and `weight_decay`.

## Running on TC2 Cluster

> Requires NTU VPN. Connect before any SSH/rsync.

```bash
ssh -l <ntu-user-id> 10.96.189.12
```

### Transfer files

```bash
rsync -av --exclude='.git/' <local-path-to>/adapt-tabm/paper/ \
    <ntu-user-id>@10.96.189.12:~/adapt-tabm/paper/
```

### SLURM scripts (submit from `paper/` on the cluster)

| Script | Purpose |
|--------|---------|
| `slurm/train_tablora.sh` | Train one seed (smoke test) |
| `slurm/evaluate_tablora.sh` | Train all 15 seeds of a run |
| `slurm/ensemble_tablora.sh` | Build ensembles of 5 and save a summary log |
| `slurm/tune_tablora.sh` | Optuna hyperparameter search from a tuning config |
| `slurm/compare_tablora.sh` | TabM vs TabLoRA table across datasets |

```bash
# One seed (smoke test)
sbatch slurm/train_tablora.sh \
    exp/tabm-lora/california/0-evaluation/0.toml \
    exp/tabm-lora/california/0-evaluation/0

# All 15 seeds
sbatch slurm/evaluate_tablora.sh exp/tabm-lora/california/0-evaluation

# Ensemble + summary (run after evaluate)
sbatch slurm/ensemble_tablora.sh exp/tabm-lora/california/0-evaluation

# Hyperparameter search
sbatch slurm/tune_tablora.sh exp/tabm-lora/california/0-tuning.toml

# Cross-dataset comparison (optionally pass dataset names)
sbatch slurm/compare_tablora.sh
```

Monitor with `squeue -u <ntu-user-id>`. SLURM job logs go to `paper/slurm/logs/` and are not committed.

After runs finish, copy the results (`report.json`, `DONE`, configs) and summary logs back to your machine and commit them, so the runs can be looked up later.

## Result layout

```
exp/tabm-lora/california/
├── <run>-evaluation/
│   ├── 0.toml          # config for seed 0
│   ├── 0/report.json   # metrics, config, timing
│   └── ...             # seeds 1–14
└── <run>-ensemble-5/
    ├── 0/report.json   # ensemble of seeds 0–4
    ├── 1/report.json   # seeds 5–9
    └── 2/report.json   # seeds 10–14
```

California runs so far: `0` (rank 8 ablation), `inputscale-r4`, `scale025`, `scale050`, `0-rank4-tuned` (best configuration; results not yet copied back from the cluster). The `*-best-head-evaluation` and `*-greedy-heads-evaluation` directories evaluate subsets of the 32 heads.

Summary logs are saved to `paper/logs/results/tablora_<dataset>_<timestamp>.txt`. `RESULTS.md` refers to every experiment by its log.

## Reading results

From `paper/`:

```bash
# List datasets with results
python tools/lookup_results.py

# All 15 seeds of a run (default run: 0)
python tools/lookup_results.py california --arch tabm-lora --run scale025

# Side-by-side vs the TabM baseline (--run applies to TabLoRA)
python tools/lookup_results.py california --compare --run scale025

# One specific seed
python tools/lookup_results.py california --arch tabm-lora --run scale025 --seed 3

# Generate a summary log for a run
python bin/summarize_results.py exp/tabm-lora/california/scale025-evaluation
```

If a run isn't found, `lookup_results.py` lists the runs that are available.
