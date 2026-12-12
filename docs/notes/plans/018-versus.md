# 018: You versus the pilot

**Status:** done, 2026-12-11: [post 18](https://sublimeye.github.io/rl-lab/posts/018-versus/). **Folder:** `experiments/018-versus/`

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

## Settled (2026-12-11)

One rule behind all of it: **the attacker gets the bodies the pilot trained against, and only the
brain changes.** So a hit can't be put down to a faster missile.

- **What you control:** a bird or a missile, launched and steered. Frogs stay on their own beat
  (the pilot's frog memory assumes one, so moving it would change the rules, not the player). The
  course's own encounters are taken out; the attacker replaces them.
- **The bodies:** missile 11 m/s, 0.45 rad/s, 4 s of fuel; bird 7 m/s (the top of its range), 2 rad/s,
  14 s, and it still commits to a straight line about 1 s before contact.
- **The budget:** 3 shots a flight, at least 1 s apart, from 34 m ahead of the drone at 1.5 to 11.5 m
  up, none before 8 m or within 12 m of the pad (the courses' own limits; a course has about as
  many threats). You steer the newest; earlier ones home by themselves. Checked with the planner.
- **Winning:** the attacker wins a flight the pilot doesn't land, however it ends. One course, one duel;
  the page keeps the tally. The same count for you, the scripts and the trained attacker.
- **Timing:** scripts and networks decide every 0.2 s, like the pilot. You steer continuously.
- **Courses:** 60000 up to look for attacks and choose between attackers, 70000 to 70199 for the final
  table, flown once. Post 17's dev courses for choosing pilots; its test and fresh sets once, at the end.
- **"Possible":** the fair planner flies the same attacks twice, once expecting ordinary homing and
  once knowing the attacker's brain. If the second can't land, I count the attack as impossible.

## Stop rules

- The port doesn't match Python: fix that before anything else.
- The planner can't land most attacks either: cut the budget, don't train.
- Write a time limit here before each training run.

## Log

- 2026-12-11: plan written. Nothing built. Laptop only, and no other experiment alongside it.
- 2026-12-11: started. Notes and post 17's pilot committed. Questions above settled before building.
- 2026-12-11, step 1 done: the port (`site/src/lib/versus-sim.js`) flies six duels as Python does, to
  1e-14, every move the same. The pilot is stored as 8-bit numbers: 596 kB, and 1,956 of 2,000 dev
  courses against 1,958 for the original.
- 2026-12-11, step 3, scripts (nothing trained; stops = the pilot didn't land). Nobody attacking: 3 of
  1,000. Shots spread out and homing, as the courses' do: 158 of 1,000, 133 of them missiles.
  45,000 random scripts: 16%; two missiles first, as fast as allowed, 42%; three birds 1.5 to 5%.
- A search over a script's 15 numbers (2 minutes) finds one that stops 92% (400 other courses): two
  missiles a second apart when the pad is about 30 m away, aimed 2 m below the drone until 12 m
  away, then homing. Birds only: 31% at best.
- Why: one missile that homes from there hits 0 of 400. The same missile aimed wide first hits 154. The
  pilot is told where each threat would pass *if neither turned*, so a feint reads as a miss.
  And two missiles at once hardly ever happen on the courses it practised on.
- 2026-12-11, is it survivable: the fair planner, expecting plain homing, lands 45 of 45 duels
  (61000 to 61044) against that script; the pilot lands 5. The budget stays. "Knowing the brain" is only worth
  flying where the planner that doesn't know fails, so I stopped that run.
- **Hypothesis before training an attacker:** the hole is the feint (aim wide, turn in late), helped by
  two missiles at once. A trained attacker should find it without being shown, match the script's
  92%, and do better by picking its moment to suit the drone. Run `atk1`: 25 minutes, paid only for a
  flight that doesn't land. Stop rule: under 30% stopped after 10 minutes, look before going on.
- 2026-12-11, `atk1`: far past the hypothesis. It matched the script after 2 minutes of practice and
  stopped 898 of 900 after 7, so I stopped it there instead of at 25. It needs **one** missile: with
  one shot allowed it stops 391 of 400. Its same launches left to home stop 19 of 400. The
  steered missile would pass 2.6 m wide (median) 20 to 30 m out, and 0.2 m in the last 6 m.
  Birds alone: 17 of 400.
- **Decision:** since a fresh attacker takes 5 minutes, run rounds instead of one long training: attacker,
  pilot practises against every attacker so far, then a *fresh* attacker from nothing. The measure is
  how many flights a fresh attacker with 5 minutes stops (posts 4 and 5: beating the old opponent
  proves little).
- 2026-12-11, is `atk1` survivable (45 duels, 61000 up): pilot 0, planner expecting plain homing 26, planner
  that knows the attacker's brain 45. So it is clever, not impossible, and training the pilot makes sense.
- **Step 5, hypothesis:** the pilot's inputs hold what it needs (three frames of each threat, so it can
  see a missile turning), so practice should teach it to keep away from a missile that is still near
  even when it is set to pass. It may cost landings on post 17's courses. `rounds.sh`: round 0 is a fresh
  5-minute attacker (`a0`) against post 17's pilot; each round is 20 minutes of pilot practice (half duels
  against every attacker so far and two scripts, half post 17's courses), then a fresh attacker.
  In practice trained attackers draw their orders, so the pilot can't learn one by heart.
- Stop rules: dev courses under 940 of 1,000 after a round, or no gain against `a0` after round 1: stop and
  look. At most 3 rounds (about 80 minutes) before deciding.
- 2026-12-11, round 1. `a0` (fresh, 5 minutes) stops 1,988 of 2,000 flights of post 17's pilot. After 20 minutes of
  practice the pilot (`p1`) lands 395 of 400 against `a0` (it was 1), 393 against the best script (31), 382
  against the spread (343), and still 976 of 1,000 dev courses. Then a fresh attacker (`a1`) stops 1,956 of
  2,000 flights of `p1`. So the defence holds against what it practised against and not against a new opponent.
  What did change: `a1` needs more shots. Allowed one missile it stops 320 of 400 (`a0` against
  post 17's pilot: 382). `a1` against post 17's pilot stops only 84: it learned `p1`'s habits, not flying.
- A made-up pointer player (`pointer.mjs`, 400 duels against post 17's pilot): pointing a missile at the drone
  stops 39, a feint with quick hands 131, a feint 0.2 s late 96; birds hardly ever.
- Rounds 2 and 3, as planned. Hypothesis: each fresh attacker does a little worse, most of all with one
  missile. If a3 still stops over 90%, say so in the post and stop there: that is the finding.
- 2026-12-11, round 2. `p2` lands 400, 396 and 398 of 400 against `a0`, `a1` and the best script, and 979 of 1,000 dev
  courses. A fresh attacker, `a2`, stops 1,795 of 2,000, slower to learn and with some birds now. So far
  fresh attackers stop 1,988, 1,956, 1,795.
- **Decision:** the final duels use 1,000 courses (70000 to 70999), not the 200 planned: a duel costs
  almost nothing for a network. Still flown once, after everything is chosen. The planner's duels stay at 45.
- 2026-12-11, round 3. `p3` lands 400, 396, 390 and 396 of 400 against `a0`, `a1`, `a2` and the best script, and 978
  dev courses. A fresh `a3` stops 1,497 of 2,000. So: 1,988, 1,956, 1,795, 1,497. But `a3` was still
  improving at 5 minutes (628, then 690 of 900), so this may measure how slowly an attacker learns,
  not how safe the pilot is.
- **Check before claiming anything:** one attacker with 25 minutes and another seed (`long3`) against `p3`.
  Over 95% stopped: practice only buys time, and the post says so. Under 85%: real progress. Limit 25
  minutes. No more pilot rounds until this is in.
- 2026-12-11, `long3` part-way: 824 of 900 at 4.8 minutes, where `a3` (same pilot, seed 1) had 690. So one
  fresh attacker per pilot is too few: the difference between seeds may be as large as the trend over
  rounds. (Its learning rate also falls more slowly, being a 25-minute run.) **Decision:** two more
  5-minute attackers (seeds 2 and 3) against each of the four pilots, 8 runs, about 45 minutes; report all
  three per pilot. No more pilot rounds: the question is what these four are worth.
- 2026-12-11, `long3`: 1,910 of 2,000 stopped (95.5%), over the line set beforehand. It levelled off at
  about 860 of 900 from minute 15. So an hour of practice made the pilot slower to beat, not safe.
- 2026-12-11, three fresh 5-minute attackers per pilot, flights stopped of 2,000: post 17's pilot 1988, 1992, 1980;
  `p1` 1956, 1947, 1943; `p2` 1795, 1742, 1703; `p3` 1497, 1747, 1764. The drop from `p1` to `p2` is real;
  `p2` and `p3` overlap, so round 3 can't be called a gain. `a3`'s 1,497 was the lucky seed.
- A fresh review of the code found no fault in the numbers, and several in the game (fixed: an extra drawing
  loop after each watched duel, a duel credited to the wrong pair after switching, a finger put back on the
  picture launching by mistake). Left as it is: a third missile within 4 s replaces the first, as the simulator
  holds two.
- **The hardened pilot is `p3`:** the last of the rounds, 978 of 1,000 dev courses. Not chosen by duels.
- 2026-12-11, final duels (70000 to 70999, flown once), landed of 1,000: post 17's pilot 6, 4, 3 against its own three
  attackers; `p3` 996, 993, 992 against those, 252, 143, 101 against its own three and 46 against `long3`. Nobody
  attacking: 1,000 and 997. Post 17's test and fresh sets: `p3` 196 and 197 (post 17's pilot 194 and 190), open pad
  191 (193). So the hardening cost nothing there.
- How `p3` is beaten now (`watch.py`): `long3` and `a3` open with a bird in all 400 flights, then feint with a missile;
  without steering `long3` drops from 388 to 187 of 400, with no missiles to 2. `a0` needed one missile.
- **Question left: is one threat still enough?** `long3` held to one shot only ever fires its bird, so that says
  nothing. A fresh attacker trained with a one-shot budget against `p3` (`one3`), limit 15 minutes
  (`long3` levelled off by then). Then the planner flies `long3`'s attacks, and no more training.
- 2026-12-11, `one3`: held to one shot and trained for it, an attacker stops 1,520 of 2,000 flights of `p3`. So one
  well-steered missile is still enough three times in four. No more training after this.
- 2026-12-11, can `p3`'s attackers be survived (45 duels, 61000 up): against `long3` the pilot lands 2, the planner
  expecting plain homing 41, the planner that knows the attacker 44. Against the best script: 5 and 45 (the third wasn't flown).
- 2026-12-11, what the new attackers do: all four with three shots open bird, missile, missile, and nearly every
  hit has three threats in the air (`long3`: 366 of 382). A pretend player's quick feint stops 131 of 400 flights of post
  17's pilot and 22 of the hardened one's.
- 2026-12-11, done. Final networks in `experiments/018-versus/nets/`; leftovers in `gaps.md`, skipped ideas in `ideas.md`.
  Lesson for the next one: train at least three opponents before calling a trend a trend.
