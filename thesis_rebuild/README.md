# Supplementary re-run: 5-stage curriculum SAC (three seeds)

Code, data and figures for the supplementary re-run reported in the thesis appendix.
The 5-stage curriculum was re-implemented from the description in Chapter 3 and trained
with three random seeds, 1,308,000 timesteps (4,360 episodes) each.

The robot, camera, target and 16-value observation come from `../C1.py`.
Rendering uses the PyBullet EGL plugin (GPU); the segmentation output is the same as the CPU renderer.

## Files

| File | Purpose |
|---|---|
| `thesis_env.py` | Environment: 5 stages, additive reward, success rule, curriculum manager |
| `train.py` | SAC training (`--seed N --name NAME`; `--fixed_stage 5` trains without the curriculum) |
| `evaluate.py` | Evaluation with deterministic actions; options for reference policies and observation noise |
| `summarise.py` | Collects all evaluations into `results_summary.csv` (95 % Wilson interval) |
| `plots.py` | Training figures (success rate, stage, losses, entropy coefficient) |
| `screenshots.py` | Simulation images of a successful and a failed episode |
| `target_size.py` | Size of the target in the camera image at the end of an episode |
| `runs/` | Per-episode training data, stage transitions, TensorBoard logs, final models |
| `evals/` | Per-episode evaluation data |
| `figures/` | Figures as PNG and PDF |

## Reproduce

```
python train.py --seed 1 --name seed1
python evaluate.py --name seed1_clean --model runs/seed1/model_final.zip
python summarise.py
python plots.py
```

Settings: learning rate 1e-4, buffer 100,000, batch 256, gamma 0.99, tau 0.005, automatic entropy
tuning, networks [256, 256]. One episode is 300 timesteps; each action is held for 4 physics steps
at 240 Hz (5.0 s). The replay buffer is kept at stage transitions.

## Baseline configurations A–D (thesis Table 4.1)

`baseline_configs.py` trains SAC without the curriculum on each of the four reward
configurations of Section 3.5.2, with a defined success rule at the final timestep:
A visible; B visible and d < 0.35 m; C visible and alignment > 0.5; D all three.
Each configuration uses the Stage 5 reward terms that it names and the +20 bonus when its
own success rule is true, so configuration D is the Stage 5 task.
207,000 timesteps (690 episodes) per configuration, then 200 evaluation episodes
(deterministic actions, same target positions as `evaluate.py`).

```
bash run_baseline_configs.sh 1        # all four configurations at the same time, seed 1
```

Results: `baseline_configs_summary.csv`, `runs/baseline_cfg{A,B,C,D}_seed1/`, `evals/baseline_cfg{A,B,C,D}_seed1/`.
