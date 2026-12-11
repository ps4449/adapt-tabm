# TabLoRA: LoRA-style ensemble adapters for TabM

This project extends [TabM](https://arxiv.org/abs/2410.24210) (ICLR 2025), a tabular deep learning model that imitates an ensemble of MLPs within a single network. It asks one question: **can TabM's BatchEnsemble adapters be replaced with LoRA-style low-rank adapters to get more diverse, more accurate ensemble members?**

> [!NOTE]
> This repository is a fork of the official TabM repository. The original TabM README, covering the `tabm` Python package, its API and the paper's reproduction instructions, is kept in **[TABM_README.md](./TABM_README.md)**.

- [Motivation](#motivation)
- [Architecture](#architecture)
- [Experimental setup](#experimental-setup)
- [Findings](#findings)
- [Conclusion](#conclusion)
- [Repository layout](#repository-layout)
- [Running the experiments](#running-the-experiments)

## Motivation

TabM trains *k* MLPs in parallel inside one model. All *k* heads share each linear layer's weight matrix *W*. They differ only through the **BatchEnsemble** adapters: per-head vectors *r<sub>i</sub>* and *s<sub>i</sub>* that scale the layer's inputs and outputs element-wise.

```
TabM (BatchEnsemble):  y_i = s_i ⊙ (W (r_i ⊙ x_i)) + b_i
```

Element-wise scaling is cheap, but it limits how far each head can depart from the shared weights. TabLoRA instead gives each head a **low-rank additive update** of the shared weight, as in LoRA. The hypothesis was that a richer per-head subspace would produce more diverse, complementary ensemble members and so a stronger ensemble.

## Architecture

TabLoRA keeps TabM's overall structure: the same MLP backbone, *k* = 32 heads trained in parallel, and a separate output layer per head. Only the linear layers in the backbone change.

```
TabLoRA:  y_i = W x_i + γ · B_i A_i x_i + b_i
```

| Component | Shape | Shared? | Initialisation |
|-----------|-------|---------|----------------|
| *W* | d<sub>out</sub> × d<sub>in</sub> | Shared by all heads | Uniform, ±1/√d<sub>in</sub> |
| *A<sub>i</sub>* | rank × d<sub>in</sub> | Per head | Uniform, ±1/√d<sub>in</sub> |
| *B<sub>i</sub>* | d<sub>out</sub> × rank | Per head | Zeros, so each update starts at 0 |
| *b<sub>i</sub>* | d<sub>out</sub> | Per head | Uniform, ±1/√d<sub>in</sub> |

Three settings control the adapters:

- **`rank`**: the rank of each head's update *B<sub>i</sub>A<sub>i</sub>*.
- **Adapter strength γ**: set either directly with `adapter_scale` or, as in standard LoRA, with `lora_alpha`, giving γ = `lora_alpha` / `rank`. The `lora_alpha` form keeps the update's magnitude roughly stable when the rank changes.
- **`lora_input_scaling`**: adds a per-head element-wise scaling of the input features (`ScaleEnsemble`, initialised with random ±1 signs) before the first layer. Since every *B<sub>i</sub>* starts at zero, all heads would otherwise produce the same hidden representations at the start of training. Input scaling makes the heads see different inputs from the first step.

**Parameter cost.** BatchEnsemble adds about *k*·(d<sub>in</sub> + d<sub>out</sub>) parameters per layer. LoRA adds *k*·rank·(d<sub>in</sub> + d<sub>out</sub>), roughly *rank* times as many. On California, with three 400-wide blocks, TabM has 438,688 parameters. TabLoRA has 631,712 at rank 4 (+44%), 888,480 at rank 8 (+103%) and 1,402,528 at rank 16 (+220%).

The implementation is `LinearLoRAEnsemble` in [`paper/lib/deep.py`](./paper/lib/deep.py). [`paper/bin/model.py`](./paper/bin/model.py) wires it in through `arch_type = "tabm-lora"`.

## Experimental setup

- **Baseline:** TabM (`arch_type = "tabm"`, *k* = 32, 3 blocks × 400 wide) using the paper's tuned hyperparameters for each dataset.
- **Protocol:** each configuration is trained with 15 random seeds. We report the mean test score across seeds and the "Ensemble-5" score: three ensembles of 5 independently trained models each, averaged. This is the same protocol as the TabM paper.
- **Main dataset:** California Housing (regression; score = negative RMSE, higher is better). All tuning happened here.
- **Generalisation check:** `adult`, `higgs-small`, `otto` and `diamond`. `covtype2` was dropped because 15 seeds would not fit in the cluster's 5-hour time limit.
- **Tuning:** Optuna searches run through [`paper/slurm/tune_tablora.sh`](./paper/slurm/tune_tablora.sh).

## Findings

The full log of all 15 experiments, with per-seed results and analysis, is in **[`paper/exp/tabm-lora/RESULTS.md`](./paper/exp/tabm-lora/RESULTS.md)**. The experiment numbers below (#1–#15) refer to that file.

### How the gap to TabM closed on California

All scores are negative RMSE (higher is better). Δ is TabLoRA minus TabM, so a negative Δ means TabLoRA is worse.

| Step | Exp. | Rank | Adapter strength γ | Input scaling | Mean test | Δ test | Ensemble-5 | Δ Ens-5 | Params |
|------|------|------|--------------------|---------------|-----------|--------|------------|---------|--------|
| **TabM baseline** | — | — | — | — | **−0.4414** | — | **−0.4402** | — | 438,688 |
| Naive swap, TabM's hyperparameters | #1 | 4 | 1.0 | No | −0.4988 | −0.0574 | −0.4915 | −0.0513 | 631,456 |
| More rank | #3 | 16 | 1.0 | No | −0.4926 | −0.0512 | −0.4871 | −0.0469 | 1,402,528 |
| Add input scaling | #7 | 4 | 1.0 | Yes | −0.4553 | −0.0139 | −0.4545 | −0.0143 | 631,712 |
| Weaker adapters | #5 | 4 | 0.25 | Yes | −0.4511 | −0.0097 | −0.4500 | −0.0098 | 631,712 |
| `lora_alpha` scaling | #12 | 8 | 0.0625 (α = 0.5) | Yes | −0.4463 | −0.0049 | −0.4448 | −0.0046 | 888,480 |
| + tuned lr / weight decay | #13 | 8 | 0.0625 (α = 0.5) | Yes | −0.4448 | −0.0034 | −0.4434 | −0.0032 | 888,480 |
| **Joint rank + α search (best)** | #15 | 4 | 0.037 (α = 0.148) | Yes | **−0.4439** | **−0.0025** | **−0.4424** | **−0.0022** | 631,712 |

### 1. Swapping in LoRA naively is much worse than TabM

With rank 4 and TabM's own hyperparameters, TabLoRA trails TabM by 0.057 in mean test score. Its seed-to-seed spread is about 3× larger (±0.0034 vs ±0.0012), so training is also less stable.

### 2. More rank helps a little and costs a lot

From rank 2 to 16, mean test improves steadily: −0.5016 → −0.4988 → −0.4963 → −0.4926 (#4, #1, #2, #3). Even rank 16, with 3.2× TabM's parameters, still trails by 0.051. Tuning the learning rate at rank 2 (#8, #9) did not close the gap either. Adapter capacity was not the main bottleneck.

### 3. Giving the heads different inputs from the start mattered most

At the same rank and strength, adding per-head input scaling improved mean test from −0.4988 to −0.4553 (#1 → #7). That single change recovered three quarters of the gap, for 256 extra parameters. Without it, all heads start with identical hidden representations, because every *B<sub>i</sub>* is initialised to zero. In #12, removing input scaling made the otherwise identical configuration fall back to about −0.500.

### 4. Smaller adapter updates are consistently better

Every reduction in adapter strength improved results. The best γ fell from 1.0 to 0.25 (#5), then to 0.0625 (#12), and the final search settled on 0.037 (#15). A fixed `adapter_scale` did not carry over across ranks: rank 8 at γ = 0.25 was worse than rank 4 (#11 vs #10). Switching to `lora_alpha` (γ = α / rank) fixed this. The pattern suggests each head's update works best as a small perturbation of the shared weights. This fits TabM's own observation that weight sharing acts as a regulariser.

### 5. Tuning narrowed the gap but did not close it

- Tuning learning rate and weight decay for the `lora_alpha` setup (#13) brought the gap to 0.0034. It also made TabLoRA *more* stable than TabM across seeds (±0.0009 vs ±0.0012).
- A 100-trial joint search over rank, α, dropout, learning rate and weight decay (#15) gave the best result: rank 4, α ≈ 0.148. It trails TabM by 0.0025 (mean test) and 0.0022 (Ensemble-5), with 29% fewer parameters than #13.
- The best single Optuna trial scored −0.4421, close to TabM. The 15-seed mean was −0.4439. That trial was picked on validation score with one seed, so the full 15-seed number is the reliable one.

### 6. TabLoRA trails TabM on all five datasets, without per-dataset tuning

In #14, α was tuned on California with rank fixed at 8 (α ≈ 0.277, γ ≈ 0.035). That configuration was then reused unchanged on the other four datasets. On California it slightly trailed the hand-picked α = 0.5 of #13 (−0.4439 vs −0.4434 Ensemble-5), which led to the joint rank + α search in #15.

| Dataset | Task | TabM Ens-5 | TabLoRA Ens-5 | Δ Ens-5 |
|---------|------|------------|---------------|---------|
| california | Regression (−RMSE) | −0.4402 | −0.4439 | −0.0037 |
| adult | Binary (accuracy) | 0.8583 | 0.8575 | −0.0008 |
| higgs-small | Binary (accuracy) | 0.7409 | 0.7369 | −0.0040 |
| otto | 9-class (accuracy) | 0.8284 | 0.8175 | −0.0109 |
| diamond | Regression (−RMSE) | −0.1307 | −0.1314 | −0.0007 |

`adult` and `diamond` are nearly matched. `otto`, the only multiclass dataset, has the largest gap. None of these four datasets had their own TabLoRA tuning, and they used the rank 8 configuration rather than the later, better rank 4 one.

## Conclusion

**Replacing TabM's BatchEnsemble adapters with LoRA-style low-rank adapters did not beat TabM.** After tuning, TabLoRA came within 0.0025 (mean test) and 0.0022 (Ensemble-5) of TabM on California, while using 44% more parameters. Without per-dataset tuning, it trailed TabM on all four other datasets. The original hypothesis, that more expressive per-head adapters would yield a stronger ensemble, was not supported. What helped was the opposite: *less* adapter capacity, through low rank and small scaling, plus explicit input diversity.

Lessons for parameter-efficient ensembles on tabular data:

1. **Head diversity at the start of training matters more than adapter expressiveness.** Per-head input scaling was the largest single improvement. A design whose adapters start at zero needs another source of diversity.
2. **Each head's update should stay small relative to the shared weights.** Every gain came from shrinking the adapters, which fits TabM's view of weight sharing as a regulariser.
3. **Hyperparameters do not transfer between adapter types.** TabM's tuned settings were badly mis-specified for LoRA. Optimisers need to be tuned for the architecture, and rank and α are coupled, so they should be tuned together.
4. **BatchEnsemble is the more parameter-efficient choice.** It reached a better score with 30% fewer parameters than the best TabLoRA.

**Open work.** Two things are still untested: per-dataset Optuna tuning for `adult`, `higgs-small`, `otto` and `diamond`, and running the best rank 4 configuration (#15) on those datasets. Either could narrow the gaps in finding 6. On the evidence so far, they are unlikely to reverse the conclusion.

## Repository layout

Files added or changed for TabLoRA:

| Path | Purpose |
|------|---------|
| [`paper/lib/deep.py`](./paper/lib/deep.py) | `LinearLoRAEnsemble`: the LoRA ensemble layer |
| [`paper/bin/model.py`](./paper/bin/model.py) | `arch_type = "tabm-lora"`, plus the `rank`, `lora_alpha`, `adapter_scale` and `lora_input_scaling` options |
| [`paper/exp/tabm-lora/`](./paper/exp/tabm-lora/) | Configs (`*.toml`) and per-seed results (`report.json`) for every run |
| [`paper/exp/tabm-lora/RESULTS.md`](./paper/exp/tabm-lora/RESULTS.md) | Full experiment log and analysis |
| [`paper/logs/results/`](./paper/logs/results/) | Summary logs for each evaluation run |
| [`paper/slurm/`](./paper/slurm/) | SLURM scripts to train, evaluate, ensemble, tune and compare |
| [`paper/bin/summarize_results.py`](./paper/bin/summarize_results.py) | Builds a summary log from a 15-seed evaluation |
| [`paper/tools/lookup_results.py`](./paper/tools/lookup_results.py), [`compare_results.py`](./paper/tools/compare_results.py) | Look up and compare TabLoRA vs TabM results |
| [`TABLORA.md`](./TABLORA.md) | Dataset download, cluster (TC2) setup and run instructions |

Everything else is the upstream TabM code, described in [TABM_README.md](./TABM_README.md).

## Running the experiments

Set up the environment and data as described in [`paper/README.md`](./paper/README.md) and [TABLORA.md](./TABLORA.md#datasets). A TabLoRA run is selected in the config's `[model]` section. This is the best configuration found (#15, [`california/0-rank4-tuned-evaluation/0.toml`](./paper/exp/tabm-lora/california/0-rank4-tuned-evaluation/0.toml)):

```toml
[model]
arch_type = "tabm-lora"
k = 32
rank = 4
lora_alpha = 0.14822220178988132   # γ = lora_alpha / rank ≈ 0.037
lora_input_scaling = true
share_training_batches = false
```

Set at most one of `lora_alpha` and `adapter_scale`. If neither is set, γ = 1.

On the cluster, from `paper/`:

```bash
# All 15 seeds
sbatch slurm/evaluate_tablora.sh exp/tabm-lora/california/0-evaluation
# Ensembles of 5 + summary log
sbatch slurm/ensemble_tablora.sh exp/tabm-lora/california/0-evaluation
# Compare a run against TabM (--run picks <run>-evaluation; default 0)
python tools/lookup_results.py california --compare --run scale025
```

See [TABLORA.md](./TABLORA.md#running-on-tc2-cluster) for the full workflow.
