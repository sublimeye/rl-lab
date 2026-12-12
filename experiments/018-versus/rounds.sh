#!/bin/zsh
# Post 18's arms race: one training at a time. Round k: the pilot practises against every
# attacker so far, then a fresh attacker learns from nothing for 5 minutes against it.
# Usage: rounds.sh <first round> <last round> <minutes of pilot practice a round>
set -e
cd "$(dirname "$0")/../.."
E=experiments/018-versus
train() { caffeinate -i uv run "$@" }
if [[ ! -f $E/runs/a0/last.npz ]]; then
  train $E/train_attacker.py --name a0 --minutes 5
fi
for k in $(seq $1 $2); do
  against=(spread search-any)
  for j in $(seq 0 $((k - 1))); do against+=(a$j); done
  if [[ $k -eq 1 ]]; then
    from=(--init ../017-solo/pilot/solo.npz --critic ../017-solo/pilot/solo-critic.npz)
  else
    from=(--init runs/p$((k - 1))/last.npz --critic runs/p$((k - 1))/critic.npz)
  fi
  train $E/train_pilot.py --name p$k --minutes $3 --against $against $from
  train $E/train_attacker.py --name a$k --minutes 5 --pilot $PWD/$E/runs/p$k/last.npz
done
echo ROUNDS DONE
