---
name: start-issue
description: Pick up a meteo-ml GitHub issue the team way - assign yourself, branch from main, and open a draft PR that closes it. Use when asked to start, take, claim or work on an issue, e.g. "nhận issue #4", "start working on #10".
---

# Start work on an issue

Follow the team workflow from issue #7 and `CONTRIBUTING.md`.

1. **Read the issue and its context**
   ```bash
   gh issue view <N>
   ```
   Note the owned files, suggested branch, checklist and DoD. Read `docs/CONTRACTS.md` for every module the issue touches,
   and the roadmap (#39) to see how the issue fits the blend benchmark.
   If the issue depends on an unmerged PR (e.g. the web app #26 or the blend branch `feat/nwp-blend`) or on the
   holdout decision (#29), tell the user before starting, and branch from that PR's branch if they agree.

2. **Claim it** (skip if already assigned to someone else and tell the user)
   ```bash
   gh issue edit <N> --add-assignee @me
   ```

3. **Branch from an up-to-date main**
   ```bash
   git fetch origin && git checkout -b <suggested-branch> origin/main
   python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"   # first time only
   pip install -e ".[dev,foundation]"     # only for foundation-model work (PyTorch, CPU is enough)
   pytest -q
   ```
   Use the branch name suggested in the issue; otherwise `feat/<topic>`, `fix/<topic>` or `docs/<topic>`.

4. **Plan against the checklist**: map each checklist item to the commits you will make (one purpose per commit).
   Only touch files your role owns; if you must change someone else's file or a shared file
   (`docs/CONTRACTS.md`, `config.yaml`, `tests/helpers.py`), say so in the PR and tag the owner.

5. **Open a draft PR early** after the first commit, using `.github/pull_request_template.md`:
   ```bash
   git push -u origin <branch>
   gh pr create --draft --base main --title "<what the PR does>" --body-file <filled template>
   ```
   The body must contain `Closes #<N>`. Write Vietnamese text with "tôi" / "bạn".
   For a new forecast source follow the `add-forecast-source` skill; for an ERA5 feature, `add-causal-feature`.

6. When every checklist item is done, run the `check-before-push` skill, tick the done items in the issue
   (`gh issue edit <N> --body-file ...`), then `gh pr ready <PR>`. The Tech Lead reviews it automatically (CODEOWNERS).
