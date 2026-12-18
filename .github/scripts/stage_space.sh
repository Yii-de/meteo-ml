#!/usr/bin/env bash
# Stage the Hugging Face Space of the public demo (#34) in <out_dir>: the repository's Docker build, plus data/ and
# results/ baked into the image. Used by .github/workflows/deploy-demo.yml; run it locally to inspect the upload.
#
#   .github/scripts/stage_space.sh build/space
set -euo pipefail

out=${1:?usage: stage_space.sh <out_dir>}
root=$(git rev-parse --show-toplevel)

for dir in data results; do
  if [ -z "$(ls -A "$root/$dir" 2>/dev/null)" ]; then
    echo "::error::$dir/ is empty: build the results first (see docs/how-to/deploy-demo.md)" >&2
    exit 1
  fi
done

rm -rf "$out"
mkdir -p "$out"
cp -r "$root"/{Dockerfile,pyproject.toml,LICENSE,config.yaml,src,web,data,results} "$out"/
find "$out" -name __pycache__ -prune -exec rm -rf {} +
find "$out" -name "*.egg-info" -prune -exec rm -rf {} +

# The image leaves data/ and results/ to a volume; the demo bakes them in, owned by the non-root user so the app can
# still update its caches.
cat >>"$out/Dockerfile" <<'EOF'

# Public demo (#34): the Design-period results and the data caches, built by the deploy workflow.
COPY --chown=app:app data ./data
COPY --chown=app:app results ./results
EOF
printf '**/__pycache__/\n' >"$out/.dockerignore"

# Hugging Face reads the Space settings from the front matter of README.md; the package build needs README.md too.
{
  cat <<'EOF'
---
title: VN Weather Blend
emoji: 🌦️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
license: mit
short_description: Benchmark and blend of weather forecasts for Vietnam
---

EOF
  cat "$root/README.md"
} >"$out/README.md"

echo "Staged the Space in $out ($(du -sh "$out" | cut -f1))"
