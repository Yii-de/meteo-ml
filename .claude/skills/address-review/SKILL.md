---
name: address-review
description: Fix the review comments on your own meteo-ml PR, one commit per point, then reply on the PR. Use when a PR got review feedback, e.g. "PR #9 có review kìa fix đi", "address the review on my PR".
---

# Address review feedback

1. **Collect every comment**
   ```bash
   gh pr view <N> --json reviews,comments
   gh api repos/{owner}/{repo}/pulls/<N>/comments      # inline comments
   gh pr checkout <N> && git pull
   ```
   List each point. For each, decide: **fix** (it is right), **defer** (valid, but out of scope or belongs to another
   member's file; say which issue will hold it), or **disagree** (explain with evidence). Never ignore a point.

2. **Verify before fixing**: reproduce the reported defect with a failing test first when possible.

3. **One commit per point**: fix + its test in the same commit, imperative subject
   (e.g. `Cap dew point at temperature after forward fill in QC`). Do not mix unrelated clean-ups.

4. Run the `check-before-push` skill, then push. Use a plain `git push`. If history was rewritten (rebase),
   ask the user before `git push --force-with-lease`.

5. **Reply on the PR in Vietnamese**, writing as "tôi" and addressing the reviewer as "bạn" (the team is the same
   age; never "em" / "anh"), one line per point: commit hash, what changed, which test covers it; for
   deferred points, where they are tracked; for disagreements, the reasoning. Then:
   ```bash
   gh pr comment <N> --body-file <reply.md>
   gh pr ready <N>          # if it was a draft
   ```
   Ask the reviewer to look again. The reviewer, not the author, resolves the threads and approves.
