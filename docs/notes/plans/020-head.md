# 020: Inside the pilot's head

**Status:** done 2026-12-14 (post 20). Started the same day. **Folder:** `experiments/020-head/`

## The idea

Show post 17's pilot's neurons as it flies, switch some off, and see what breaks. Then ask what it
reacts to: hide the birds, the missile or the frogs from it for one decision and see whether its move
changes.

## What's there already

- **The pilot:** `experiments/017-solo/pilot/solo.npz` (341 inputs, hidden layers of 512, 512 and 256
  ReLU units, a score for each of 59 moves). It takes its top move every 0.2 s.
- **Counts, never posted:** `experiments/017-solo/neurons.py` on 100 flights (50000 up). About 350 of the 1,280
  units fire at one decision and all fire at some point. With a random 10% switched off it lands 170 to 192 of 200
  courses, against 196 intact. Its busiest unit of layer 2 alone, off: 192. There may be no "missile neuron".
- **The browser** already flies this pilot live (`site/src/lib/versus-sim.js`, from post 18), as
  8-bit numbers (`site/public/data/018-versus/pilot.bin`, 596 kB).
- **Speed:** one process flies 1,000 courses in 9 s, so switching off each unit in turn on 1,000
  courses takes about 25 minutes on 8 processes. Nothing here needs training.

## Settled (2026-12-14)

- **The pilot** is post 17's, flown as in post 17: top move, every 0.2 s, 45-degree drone, rough weather.
  The post's numbers come from its 32-bit weights; the page runs the 8-bit copy, checked on dev courses.
- **"Switched off"** means the unit's output is held at zero: a ReLU unit's own resting state, nothing
  retrained.
- **"Hidden from it"** means its inputs for that thing are set to what they read when it isn't there
  (no bird or missile in sight; no frog seen, no strike remembered), for one decision only. Being
  absent is common in its practice, so the inputs stay in range.
- **Courses:** 80000 up to look (pick the groups), 81000 up as dev courses to choose sizes, 90000 up
  for the final table, flown once. Single kinds of course (birds only, missile only, frogs only, none)
  on the same seeds, as post 17's `solo_eval.py` makes them.
- **Noise floor:** the intact pilot flown with different sensor noise on the same courses. A change
  smaller than that spread is no change.

## Hypotheses, written before measuring

1. **No unit matters alone.** Each of the 1,280 switched off by itself costs no more landings than
   the noise floor on 1,000 dev courses, or at most a handful do, and none costs 5 points.
2. **Groups have jobs, partly.** The 64 units (5%) that fire most for a bird or missile about to pass,
   switched off, cost more on bird and missile courses than 64 random units, and little on frog-only
   courses. The 64 that fire most for frogs do the reverse, more weakly: frog inputs are spread over
   about 190 units of layer 1.
3. **Firing for something isn't the same as being used for it.** Units chosen by how much switching
   them off changes its moves near threats break threat courses more than units chosen by firing.
4. **It reacts late to what it thinks will miss.** Hiding the threats changes its move about 1.5 s
   before a homing bird's closest approach, but against post 18's attacker only in the last half
   second, when the missile turns in. Post 18's hardened pilot reacts earlier.

## Steps

1. Tools: the network with switches, hidden-thing inputs and per-unit readouts (numpy). Tests.
2. Look flights (80000 up): what fires, when; groups by what they fire for; the noise floor.
3. Switch off at random (share and layer), then each unit alone, on dev courses.
4. Groups on single-kind courses, against random groups of the same size and layers.
5. What it reacts to: hiding things for one decision, on test-like courses and in post 18's duels.
6. Final table on 90000 up, once. Page: the pilot flying live with its 1,280 units lit, switches
   for the groups, and what it is reacting to.

## Stop rules

- The 8-bit copy lands far fewer than the 32-bit one with the page's switches: show the 32-bit numbers
  and say so, or fix the copy.
- No training is planned. If a step seems to need some, write the hypothesis and a time limit here
  first.

## Log

- 2026-12-14: picked by the user. Plan written.
- Tools (`head.py`), tested: switched-off units, hidden things (the hidden inputs equal what the simulator
  senses when it can't see them), flights with both. A drone's sensor noise depends only on its place
  in the fleet, not on the other drones, so every setting is flown in the same layout as an intact
  reference: a flight changes only where switching units off changed one of its moves.
- Noise floor (`look.py --floor 10`, 1,000 dev courses, ten draws of sensor noise): the gauntlet 955 to 971
  (mean 965); two birds 930 to 949; frogs alone 997 to 999; nothing on the course, 1,000 every time.
- Look flights (400 courses, 41,422 decisions): about 347 units on at a decision (270 to 511), 1,159 in one
  flight, all 1,280 at some point. As post 17's counts said.
- **Dead end: "its move changed" is the wrong measure.** Hiding a bird changes its move at 69% of decisions,
  even with the bird 4 to 6 s away and set to miss. The top move's median probability is 0.41, so most
  changes are tie-breaks (wait 5 m short of the pad instead of 3.2 m). Same for switching single units off:
  the strongest changes the move at about 20% of decisions, in open air too. Measured instead: where the drone is
  1 s later. Two copies with different sensor noise end 1 m or more apart in 0.7% of seconds (median 0 m).
- **Hypothesis 4 was wrong.** With a thing hidden for 1 s (`react.py`, 200 look courses): it reacts to
  birds and missiles from 25 to 40 m out, even ones set to miss (40 to 55% of seconds move it 1 m or more).
  Against post 18's attacker it reacts *more*, not less: with the missile 12 to 25 m away, 80 to 99% of
  seconds. And the reaction is the fault. The missile comes 1 to 3 m below (corrected below: it is *set to pass* below);
  seeing it, the pilot moves down (73 to 84% of seconds); 8 to 16 m out, the copy that sees it is hit within the second 75 to 91% of
  the time, the copy that doesn't 16 to 37%. The hardened pilot climbs instead and is never hit within the second.
- So: blind to missiles for the whole flight, post 17's pilot lands 109 of 200 duels against that attacker (80000 up);
  seeing them, 0. Post 18 guessed the pilot "holds its line while a steered missile is still set to pass
  wide". It doesn't: it dives at it. (An attacker trained against a blind pilot would of course beat it.)
- The browser port (`site/src/lib/head-sim.js`) matches Python on seven flights with units off and things
  hidden, courses and duels.
- **Hypothesis 1 held: no unit matters alone.** Each of the 1,280 switched off alone, 1,000 dev courses
  (27 minutes): landings 952 to 980 against 964 to 976 intact; a unit costs 1.1 landings on average (spread 4.2).
  The 20 that cost most (12 to 21) flown again on 1,000 other dev courses (82000 up) cost -16 to +15, -0.65 on
  average: chance. The worst, unit 826, went from 21 to 3.
- At random (1,000 dev courses, 5 draws): 5% off, 933 to 954; 10%, 924 to 957 and one draw 747; 25%, 691 to 827;
  50%, 1 to 374. Half of layer 1: 455 to 754; of layer 2, 753 to 859; of layer 3, 898 to 947. The first layer
  matters most, the last least. The one costly tenth is worth halving down (`sweep.py --bisect`).
- **Groups on dev courses** (`groups.py --dev 1000`, 15 minutes; each against two random groups with as many units
  from each layer). Single kinds of course are post 17's: one kind of threat, no frogs, so the pad stands
  unguarded; "clear" has nothing at all.
  - **Hypothesis 2 held for birds and missiles.** The 64 that fire most for a missile about to pass, off: missile
    courses 438 of 1,000 (random groups 975, 979), clear 1,000, bird 981, frogs 997. The 64 for birds: bird courses
    537 (987, 994), clear 1,000, frogs 995, missile 840. Against post 18's attacker the missile units off land
    534 duels (intact 6): as good as hiding the missile.
  - **It was wrong for frogs.** The 64 that fire most near a frog, off, break everything: frogs 208 (994, 997), but
    also clear 166, bird 418, the gauntlet 113. Frogs sit on the pad, so these are pad units as much as frog units.
  - **Hypothesis 3 was wrong.** Groups picked by how often switching them off changes a move near a threat are less
    specific, not more: the bird ones break clear courses too (431; random 986, 1,000), the frog ones break clear
    courses entirely (1). Only for birds do they break their own kind harder than the firing ones (375 against 537;
    missiles 510 against 438). They pick out busy units, not threat units. Picked by
    how much they change when a thing is hidden ("carries"): for birds, 58 of the 64 are in layer 1 and off they
    break everything (gauntlet 1, clear 12; random 952, 933): the units that react most to a bird are ones it can't
    fly without. For ordinary missiles almost harmless (gauntlet 933). For the attacker's missile (duels, 8 to
    20 m): missile courses 106, duels 501, clear 960.
  - **The open pad is the fragile part.** Random groups of 64 cost little on the gauntlet but up to 412 of 1,000 on
    clear courses: past the pad, never through the ceiling (200 dev courses, three draws: 96, 53, 52 lost, all past
    the pad). Guarded pads (gauntlet, frogs) are fine. Post 17's pilot learned unguarded pads last (0 of 200 to 193).
- **The costly tenth has no culprit** (`sweep.py --bisect`). The draw of 10% that landed 747: of its 151 units,
  one half costs 27 landings, the other 117; that half's halves cost 16 and 18. Together far worse than apart:
  the units cover for each other until too many are gone.
- **The page's 8-bit copy passes** (`publish.py --check8`, 1,000 dev courses and 1,000 dev duels, 32-bit then 8-bit):
  intact 963 and 968; each page group off within 17 (duels with the missile units off, 537 and 520); missiles hidden
  477 and 476 on the gauntlet, 525 and 523 in duels. Blind to missiles, it loses half of post 17's ordinary courses.
- Chosen for the final flights: the page's four groups (what each fires most for: bird, missile, frog, touching
  down), and two "carries" groups (birds; the attacker's missile). Three random groups like each.
- **Final flights** (`publish.py --measure`, 90000 up, once). Duels against post 18's attacker, 1,000: post 17's
  pilot lands 4 seeing, 523 with the missiles hidden all flight; the hardened pilot 994 and 782. The 1 s copies
  (200 courses, 200 duels each): post 17's pilot seeing the missile 8 to 16 m out is hit within the second 85% and
  71% of the time, hidden 32% and 13%; at 16 to 20 m seeing helps (7% against 31%). It moves 0.5 m or more lower in
  74 to 81% of those seconds; the hardened pilot in 4 to 5% (4 to 16 m), and is never hit within the second.
- **Correction to my own reading above.** Where the attacker's missile *is* varies by course set: 1 to 3 m below the
  drone on the look duels, 0.4 to 2.2 m above on the final ones. Where it is *set to pass* doesn't (both sets, from
  the inputs, recorded duels): 2.5 m below at 20 to 25 m, 2.1, 1.2, 0.7, then 0 at 4 to 8 m; below in 95 to 100% of
  decisions from 8 to 25 m. So it drops toward the path the missile is set to take, as post 18 described the
  attacker's aim. The hardened pilot sees the same aim (2 m below) and doesn't drop.
- Post 20 written from the final numbers (`publish.py` prints them). The group table lost its "post 17's mix"
  column to fit a 390px screen; those numbers are in the text. Loose ends in `docs/notes/gaps.md`.
