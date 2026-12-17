# Instructions for AI coding agents

This file is for any AI coding agent working in this repo (Claude Code, Codex, Cursor, Copilot, Gemini, ...).
Claude Code loads the skills below automatically; other agents should open the matching `SKILL.md` and follow
it step by step when the task matches.

| Task | Skill file |
|---|---|
| Review a pull request (Tech Lead, ai_proof score, pass only if > 95) | `.claude/skills/review-pr/SKILL.md` |
| Start work on an issue (assign, branch, draft PR) | `.claude/skills/start-issue/SKILL.md` |
| Check everything before pushing or marking a PR ready | `.claude/skills/check-before-push/SKILL.md` |
| Add or change a weather feature without look-ahead | `.claude/skills/add-causal-feature/SKILL.md` |
| Add a forecast source (NWP, AI or foundation model) to the benchmark | `.claude/skills/add-forecast-source/SKILL.md` |
| Run and record an experiment on the design period | `.claude/skills/log-experiment/SKILL.md` |
| Fix review feedback on your own PR | `.claude/skills/address-review/SKILL.md` |

Always-on rules (details in `CONTRIBUTING.md` and `docs/CONTRACTS.md`):

- Features at time `t` use only data `<= t`; a forecast for day `D` at lead `N` uses only data up to `D - N`;
  never use data at or after `holdout_start` for any selection.
- Blend results lead with skill against the raw multi-model mean `nwp_mean` and still report Persistence and
  Climatology.
- Tests are offline (network is blocked by `pytest-socket`) and new code needs tests (CI requires 90% coverage of changed lines).
- One purpose per commit, imperative subject <= 72 characters, no AI co-author trailers.
- Vietnamese text on GitHub (PRs, issues, reviews) uses "tôi" / "bạn": the team is the same age.
- Only edit files owned by your role unless the PR explains why; contract changes need agreement from all 5 members.
