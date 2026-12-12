# 018: You versus the pilot

**Status:** next up, not started. **Folder:** `experiments/018-versus/`

## The idea

You play the threats (the missile, the birds, the frogs) and try to stop post 17's pilot from
landing. Then train an attacker to do the same, see what beats the pilot, and train the pilot
against it.

It joins posts 3 to 5 (tag: a trained opponent finds what scripts miss) to posts 10 to 17 (the drone).

## What's there already

- **The pilot:** `experiments/017-solo/pilot/solo.npz` (the post's final network; the same file as
  `runs/k3a/last.npz`) and `solo-critic.npz` (its value network, for training on). Loaded by
  `solo_net.load`.
- **Its world:** `experiments/017-solo/solo_env.py`, on post 14's simulator, 45-degree tilt. It takes
  its top move every 0.2 s (`hold=4`).
- **The site:** `site/src/lib/gauntlet-sim.js` flies the drone, birds, missile and frogs;
  `GauntletGame.astro` draws them and lets you fly the drone.

## What's missing

The pilot only appears on the site as recordings, and a recording can't react to you. The browser
needs ports of:
1. the 59 moves and the controller that flies them (`expert.py`, with `fair_planner.py`'s changes);
2. the frog-strike memory and last-move inputs (341 inputs, against the port's 318);
3. the network itself. As 32-bit numbers it's about 2.3 MB; site data files should stay well under
   1 MB, so it needs 16-bit numbers or splitting, and a check that it still lands as often.

## Proposed steps

1. **Port the pilot** and prove it with a parity fixture against Python.
2. **Playable version:** you steer one missile, with limits. Publishable on its own.
3. **Find what beats it, before training:** scripted attackers with a budget, on courses used for
   nothing else. The fair planner flies the same attacks: if it can't land either, the attack is
   impossible, not clever.
4. **Train an attacker** under the same budget. Compare it with the scripts.
5. **Train the pilot against it,** then check it hasn't got worse on post 17's test and fresh courses.

## Compute

Laptop only (M1 Pro, 10 cores, 16 GB), one training run at a time, no rented GPU. For scale, post 17's
pilot took 110 minutes of practice here. Steps 1 to 3 need no training. Before a long run: power
plugged in, lid open, `caffeinate -i`, checkpoints saved as it goes.

## To settle

- What you control: only the missile, or also when birds launch and where frogs sit?
- The attacker's budget: how many threats, how fast, how close to the pad?
- What counts as winning for you: one hit, or stopping it within a number of tries?

## Stop rules

- The port doesn't match Python: fix that before anything else.
- The planner can't land most attacks either: cut the budget, don't train.
- Write a time limit here before each training run.

## Log

- 2026-12-11: plan written. Nothing built. Laptop only, and no other experiment alongside it.
