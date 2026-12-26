#!/usr/bin/env bash
set -eu
dest=${1:?new directory}
git clone --quiet --no-hardlinks --no-checkout . "$dest"
cd "$dest"
git checkout -q --detach b1866e8
export UV_OFFLINE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
(cd manuscript
latexmk -pdf > ../build.log 2>&1 || { tail -40 ../build.log; exit 1; }
tail -10 ../build.log
pdfinfo paper.pdf | grep Pages
grep -E "newlabel.*(sec:m1-results|tab:m1-confirmatory|sec:m1-replica|sec:real-data|sec:hrl-search|sec:exec-study|sec:conclusion)" paper.aux
grep -Ei '(^!|undefined|Warning|Overfull|Underfull|Output written)' paper.log || :)
bash checks/run_all.sh
