---
name: log-experiment
description: Run and record a meteo-ml experiment (feature, model, calibration, threshold) on the design period and file it as an Experiment issue. Use when comparing configurations, tuning, or when asked "ghi lại thử nghiệm", "log this experiment".
---

# Log an experiment

`CONTRIBUTING.md` requires selecting on the design period only and recording how many configurations were tried.

1. **Before running**, write down the hypothesis (which meteorological signal, and why) and the design: cities,
   timeframes, tasks, horizons, and exactly which configurations are compared. Count them now.

2. **Run on the design period only.** The default pipeline already cuts data at `holdout_start`:
   ```bash
   python -m meteo.pipeline --city <city> --tf <tf> --task <task>     # never --include-holdout
   python -m meteo.pipeline --all                                     # every city x tf x task
   ```
   For variants not exposed by the CLI, call `meteo.pipeline.run_all` / `run_batch` from a notebook or a
   scratch script with a modified `cfg`, and write outputs to a scratch folder, not `results/`.
   Keep the `*_meta.json` files: they record the config, folds and git commit.

3. **Compare against both baselines**: Persistence and Climatology, with skill scores (temp) or
   Brier Skill Score, PR-AUC, CSI (rain).

4. **File the Experiment issue** with `.github/ISSUE_TEMPLATE/experiment.yml` (label `experiment`):
   ```bash
   gh issue create --label experiment --title "[Exp] <short idea>" --body-file <body.md>
   ```
   The body follows the template sections: Hypothesis, Experiment design, Methodology checklist (all three boxes
   ticked truthfully), Results with design-period tables, **number of configurations tried**, and a conclusion.
   Negative or neutral results are kept, not deleted.

5. Link the experiment issue from the PR that adopts (or rejects) the change.
