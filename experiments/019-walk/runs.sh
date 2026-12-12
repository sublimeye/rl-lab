#!/bin/zsh
# Post 19's networks, one at a time (about 2 hours 30 minutes). Skips any that finished.
# p: the plain body. m: many bodies. free and distance: what other pay teaches.
set -e
cd "$(dirname "$0")/../.."
E=experiments/019-walk
go() { [[ -f $E/runs/$1/log.txt ]] && grep -q "ask 3.0" $E/runs/$1/log.txt || caffeinate -i uv run $E/train.py --name $@ }
for s in ${@:-1 2 3}; do
  go p$s --kind plain --minutes 15 --seed $s
  go m$s --kind many --minutes 30 --seed $s --width 256 256
done
go free --kind plain --effort 0 --minutes 5
go distance --kind plain --pay distance --effort 0 --minutes 5
echo RUNS DONE
