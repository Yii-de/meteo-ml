# Deploy the public demo

The web app runs as a public demo on [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker),
deployed by the `Deploy demo` workflow (`.github/workflows/deploy-demo.yml`).

## Why Hugging Face Spaces

| Host | Free tier | Fit |
|---|---|---|
| **Hugging Face Spaces** (chosen) | Docker Space, 2 vCPU, 16 GB RAM, no card | Runs the existing `Dockerfile`; containers run as UID 1000, the same non-root user as our image (#28) |
| Render | 512 MB RAM, sleeps after 15 minutes idle | The live blend fits one model per lead and may run out of memory |
| Fly.io | Needs a credit card on the account | Fine technically, but not every member can open an account |

## How it works

- **Weekly (Monday 02:00 UTC) and on manual dispatch**, the workflow refreshes the caches
  (`python -m meteo.data --all --update`, `python -m meteo.nwp_archive --all --refresh`), rebuilds the
  Design-period blend leaderboard (`python -m meteo.blend --all`, the only result the web app reads; the ERA5 model
  check runs on request), caches `data/` and `results/` in GitHub Actions, then deploys.
- **On every push to `main`**, it deploys the new code with the results of the last rebuild, in a few minutes. A merge
  that changes the scores shows its new numbers after the next weekly rebuild, or right away with a manual run.
- `.github/scripts/stage_space.sh` builds the Space folder: the repository's Docker build, with `data/` and `results/`
  copied into the image (owned by the non-root user, so the app can still update its caches) and the Space settings
  in the front matter of `README.md`. Run it locally to see exactly what gets uploaded:

  ```bash
  .github/scripts/stage_space.sh build/space
  ```

The holdout is never scored here: the workflow does not pass `--include-holdout`.

## One-time setup (a maintainer)

1. Create a Docker Space on Hugging Face (e.g. `<org>/meteo-ml`), visibility **Public**.
2. Create a Hugging Face access token with **write** access to that Space.
3. In the GitHub repository, *Settings → Secrets and variables → Actions*: add the secret `HF_TOKEN` and the variable
   `HF_SPACE` (`<org>/meteo-ml`). Until `HF_SPACE` is set, the workflow is skipped.
4. Run *Actions → Deploy demo → Run workflow* once to build the first results, then put the Space link at the top of
   `README.md`.

## Terms of the data

- Open-Meteo data is **CC BY 4.0**, and the free API is for **non-commercial** use only. Every page of the web app
  shows the attribution with a link; keep it. A commercial deployment needs an Open-Meteo subscription.
- The demo shows the output of the national weather services' models through Open-Meteo. Check their open-data terms
  in the [licence table](../reference/licenses.md) before promoting the demo widely.
- Foundation-model caches and weights are not part of the demo (`--foundation` is not run).
