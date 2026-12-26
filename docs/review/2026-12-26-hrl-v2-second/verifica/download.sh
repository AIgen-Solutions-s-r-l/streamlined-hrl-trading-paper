#!/usr/bin/env bash
set -eu
dest=${1:?directory}
mkdir -p "$dest"
gh release download exec-study-2026-12-25 --skip-existing -D "$dest"
(cd "$dest" && sha256sum -c SHA256SUMS && cat SHA256SUMS)
for name in m1-campaign-2026-12-18 m1-replica-a9-primary; do
  tag=$name
  if [[ $name == *primary ]]; then tag=m1-replica-a9-2026-12-25; fi
  gh release download "$tag" -p "*.tar.gz" --skip-existing -D "$dest"
  cat results/m1/${tag%-2026-12-??}-raw-SHA256SUMS | (cd "$dest" && sha256sum -c -)
done
