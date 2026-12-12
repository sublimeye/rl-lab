#!/bin/zsh
# Two more fresh 5-minute attackers (seeds 2 and 3) against each of post 18's pilots, one at a
# time: rounds.sh trains one a pilot (seed 1), too few to compare pilots by.
set -e
cd "$(dirname "$0")/../.."
E=experiments/018-versus
for s in 2 3; do
  for k in 0 1 2 3; do
    pilot=$PWD/$E/runs/p$k/last.npz
    [[ $k -eq 0 ]] && pilot=$PWD/experiments/017-solo/pilot/solo.npz
    caffeinate -i uv run $E/train_attacker.py --name a$k-s$s --minutes 5 --seed $s --pilot $pilot
  done
done
echo SEEDS DONE
