---
name: log-experiment
description: Run and record a meteo-ml experiment (new forecast source, blend method, calibration, feature, model) on the design period and file it as an Experiment issue. Use when comparing configurations, tuning, or when asked "ghi lại thử nghiệm", "log this experiment".
---

# Log an experiment

`CONTRIBUTING.md` requires selecting on the Design period only and recording how many configurations were tried.

1. **Before running**, write down the hypothesis (which meteorological or statistical signal, and why) and the
   design: cities, leads (1-5 days), tasks (temp / rain), sources, and exactly which configurations are compared.
   Count them now.

2. **Run on the Design period only.** Both CLIs cut data at `holdout_start` by default:
   ```bash
   python -m meteo.blend --all [--foundation]        # every city x lead 1-5 -> results/blend_leaderboard_design.csv
   python -m meteo.blend --city dalat --horizon 3    # one cell
   python -m meteo.pipeline --all                    # ERA5-only ML track
   ```
   Never pass `--include-holdout`. For variants the CLI does not expose (another blend predictor, a different
   `train_min`), call `meteo.blend.walk_forward_blend` / `score` from a notebook or scratch script and write
   outputs to a scratch folder, not `results/`. Keep the `*.json` metadata (git commit, period, options).

3. **Compare against the right references**
   - **Headline**: skill against the raw multi-model mean `nwp_mean` on the same days (`crps_skill` for
     temperature, `bss` for rain). A blend or source that does not beat `nwp_mean` is not useful to a user.
   - **Contract**: also report Persistence and Climatology (`docs/CONTRACTS.md` §4).
   - For temperature distributions, report CRPS and the 80% interval coverage (`cover80`, ideally ~0.80).
   - State each source's coverage (first day, days scored, `n`): short archives are not comparable with long ones.
   - Foundation models may have seen the evaluation years in pretraining: label their scores as an upper bound.

4. **File the Experiment issue** with `.github/ISSUE_TEMPLATE/experiment.yml` (label `experiment`):
   ```bash
   gh issue create --label experiment --title "[Exp] <short idea>" --body-file <body.md>
   ```
   The body follows the template: Hypothesis, Experiment design, Methodology checklist (all boxes ticked
   truthfully), Results with Design-period tables, **number of configurations tried**, and a conclusion.
   Negative or neutral results are kept, not deleted. Write in Vietnamese with "tôi" / "bạn".

5. Link the experiment issue from the PR that adopts (or rejects) the change, and from the roadmap (#39).
