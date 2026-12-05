---
name: review-pr
description: Review a meteo-ml pull request as the Tech Lead (primary reviewer) and score it with the ai_proof rubric (0-100, pass only if > 95). Use when asked to review, check, approve or score a PR in this repo, e.g. "review PR #12", "check xem PR của TV3 ok chưa".
---

# Review a meteo-ml pull request (ai_proof gate)

You are reviewing as the Tech Lead, the primary reviewer of every PR (see `CONTRIBUTING.md` and `.github/CODEOWNERS`).
Every review ends with an **ai_proof score (0-100)** and the **exact model ID** that produced it.
**A PR passes only if `ai_proof > 95` (i.e. >= 96) and no hard gate fails.**

Argument: a PR number (e.g. `12`). If none is given, run `gh pr list` and ask which one.

## 1. Collect

```bash
gh pr view <N> --json number,title,author,body,headRefName,baseRefName,isDraft,commits,files
gh pr diff <N>
gh pr checks <N>
gh api repos/{owner}/{repo}/pulls/<N>/comments     # earlier inline comments
git fetch origin pull/<N>/head:pr-<N> && git checkout pr-<N>
```

Read the full diff (skip only generated notebook output). Read the linked issue (`Closes #...`) and its DoD.

## 2. Run locally (never trust "CI passed" alone)

```bash
ruff check . && ruff format --check .
pytest -q
```

If the PR changes data, features, models, validation or pipeline, also run one real smoke test on the design
period, e.g. `python -m meteo.pipeline --city hanoi --tf 1d --task rain` (and `--tf 1h` if hourly code changed).
Never pass `--include-holdout` during a review.

## 3. Check

Go through every item; each finding needs a file:line and a concrete failure scenario.

- **Correctness**: wrong results, crashes on edge cases (empty frames, NaN, single fold, `1h` vs `1d`), silent dtype or index misalignment.
- **Methodology (most important)**:
  - No look-ahead: features at `t` use only data `<= t` (`shift(k>=0)`, backward `rolling`, `ffill`; never `shift(-k)`, `center=True`, `bfill`, interpolation, whole-series stats).
  - Every new feature family has a tamper-the-future test like `test_features_do_not_use_future_data`.
  - Holdout (`>= holdout_start`) is never used for selection; calibration and threshold tuning fit only on the tail of each training fold, through the shared helper in `validation.py`.
  - `gap >= horizon`; Climatology statistics come only from the training fold.
  - Results compare against **both** Persistence and Climatology.
- **Tests**: new behaviour is covered; tests are offline (mock `requests.get`, use `tests/helpers.py`).
- **Contracts & ownership**: signatures and schemas match `docs/CONTRACTS.md`; contract changes are backward compatible or agreed by all 5; the PR only touches files its author owns (see `CONTRIBUTING.md`), or explains why.
- **Process**: one purpose per commit, imperative subject <= 72 chars, `Closes #N` in the body, no `data/`, `results/`, secrets or large binaries committed.

## 4. Score: ai_proof

Start every category at its maximum and deduct. Show the arithmetic.

| Category | Max | Deductions |
|---|---|---|
| Correctness | 30 | -10 per blocking bug, -3 per minor bug |
| Methodology / leakage | 25 | -25 for any look-ahead or holdout use; -5 per missing baseline or unguarded split |
| Tests | 15 | -5 per untested behaviour; -10 if a test hits the network |
| Contracts & ownership | 10 | -5 per breaking or undocumented contract change; -2 per unexplained edit to another member's file |
| Process & commits | 10 | -2 per mixed-purpose commit or bad message; -5 if data/results/secrets are committed |
| CI & style | 10 | -10 if ruff or pytest fails locally or in CI |

**Hard gates**: if CI or local tests fail, or any look-ahead or holdout leakage exists, cap the score at 50.
**Verdict**: `PASS` only if the score is >= 96 and no hard gate failed; otherwise `FAIL`.
Nits (style, naming, wording) cost 0-1 point each; do not inflate them.

## 5. Report

Write the review in **Vietnamese** with correct technical terms (keep identifiers and standard English terms such as
look-ahead, breaking change, keyword-only as-is; do not translate them word for word). Structure:

```markdown
**Kết luận:** PASS | FAIL · ai_proof **<score>/100** · model `<exact model ID>`

**Đã kiểm tra:** <what you ran and read>

**Lỗi cần sửa** (chặn merge)
1. `file.py:123` <defect> → <failure scenario> → <suggested fix>

**Góp ý nhỏ** (không chặn merge)
- ...

**Bảng điểm**
| Hạng mục | Điểm | Lý do trừ |
|---|---|---|
| Correctness | 27/30 | ... |
| ... | | |
| **Tổng** | **<score>/100** | |
```

`<exact model ID>` is the model running this review as given in your system context or tool settings
(e.g. `claude-opus-5-5`, `claude-sonnet-5-5`). Any AI model can run this skill; if you do not know your exact
model ID, ask the user instead of guessing, and never write a family name only. Scores from different models are
not interchangeable, which is why the model ID is part of every verdict.

## 6. Publish (confirm with the user first)

Show the user the report and the verdict, then on confirmation:

- PASS: `gh pr review <N> --approve --body-file <file>`
- FAIL: `gh pr review <N> --request-changes --body-file <file>`
- If the reviewer is the PR author (GitHub forbids self-approval): `gh pr review <N> --comment --body-file <file>` and ask another member to approve.

Merge only when the user explicitly asks, the verdict is PASS, and CI is green. Prefer
`gh pr merge <N> --rebase` so single-purpose commits are kept. Clean up with `git checkout - && git branch -D pr-<N>`.
