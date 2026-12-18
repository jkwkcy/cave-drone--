#!/bin/bash
# batch.sh TAG MODULE seed... : profile runs, 3 at a time (7.7 GB RAM)
tag=$1; mod=$2; shift 2; P=~/miniforge3/envs/cave-drone/python.exe
printf '%s\n' "$@" | xargs -P 3 -I{} bash -c "TAG=_$tag $P scripts/speed_prof.py {} $mod > logs/${tag}_prof_seed{}.log 2>&1"
for s in "$@"; do echo "seed $s: $(grep -hE 'SCORE|Error' logs/${tag}_prof_seed$s.log) | $(grep -hoE '^\[[a-z]+\] +[0-9]+s' logs/${tag}_prof_seed$s.log | tr '\n' ' ')"; done
