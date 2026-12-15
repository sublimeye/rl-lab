# 019: Learn to walk

**Status:** done, 2026-12-12: [post 19](https://sublimeye.github.io/rl-lab/posts/019-walk/). **Folder:** `experiments/019-walk/`

## The idea

A side-view creature with joints and muscles learns to walk from nothing. Then change its body
(longer legs, a heavy head, an extra leg) and see what gait appears. Watching it fail is half the fun,
so keep checkpoints from the whole of training.

Walking is well-trodden ground. The twist is the body: one page where you change it and watch.

## What's there already

- The pattern of a fast simulator that steps many copies at once in numpy:
  `experiments/011-drone2/fleet_env.py`.
- PPO training scripts in every folder, and a browser port with a parity test for each playable post.
- No joints or ground contact anywhere in the repo. That is the new part.

## The main decision: the physics

Environments may import only numpy and gymnasium, and a playable version needs the same physics in
JavaScript. So MuJoCo and Box2D are out unless that rule changes.

Proposed: a small 2D physics of our own (rigid limbs, joint motors, ground contact), vectorised, and
simple enough to port line by line. If the port turns out too hard, the site can replay recorded
walks instead, as post 17 does.

## Proposed steps

1. **Physics first, no training.** A limp creature falls and comes to rest; energy doesn't grow;
   limbs stay attached; halving the time step barely changes the result.
2. **One simple body** (two legs) learns to move forward. Compare with a hand-written rhythm, so
   "it learned" means something.
3. **Read what the reward really pays for.** Expect cheats: hopping, sliding, falling forward. Show
   them in the post.
4. **Change the body.** Does the trained network cope? If not, train one network over many bodies and
   test it on bodies it never saw.
5. **The page:** sliders for the body. Drawing your own creature is a stretch goal.

## Compute

Laptop only, one training run at a time. Start with a small body and a small network, and measure the
simulator's speed before planning any long run.

## Settled (2026-12-11, before building)

- **The creature:** a side view of a small dinosaur: a level body with a tail, a neck and a head, and legs
  of two pieces (thigh, shin) ending in a round foot. No ankles. One family of bodies: 2, 3 or 4 legs,
  leg length, head weight, and one leg shorter than the others. The plain body has two legs and is balanced over
  its hips.
- **Two legs first.** Harder than four, and it's what "walking" makes people think of.
- **The physics:** rigid limbs written with each limb's own angle. Every leg touches the others only
  through the body, so the equations solve leg by leg in closed form. The ground and the joint stops are stiff springs
  stepped implicitly (they can't blow up); friction sticks, or slides at its limit.
- **The motors:** each joint has a spring-and-damper motor with a torque limit, the same on every body. The
  brain sets the angle each joint should aim for, 30 times a second. It gets no clock: any rhythm is its own.
- **"Walking" as numbers:** falls (head or body touches the ground), speed against the speed asked for,
  and effort (energy per metre per unit of weight). The gait comes from the footfalls: time with no foot down, and
  when each foot lands within a stride.
  Walk: always a foot down. Run: feet alternate, with moments in the air. Hop: feet land together.
- **One network per body, or one for all?** Both, compared: a specialist for the plain body and a generalist
  trained over many bodies. Bodies outside the training range are kept for the end.
- **The beat to beat:** a hand-written rhythm on the same motors, its numbers tuned by a search.

## Hypotheses, written before any training

1. Paid only for distance, it doesn't walk: it lunges, hops or runs flat out.
2. Asked for a speed and charged for effort, it walks when slow and runs when fast. In animals the switch
   comes near v²/(g × leg length) = 0.5: about 2 m/s for 0.8 m legs. If that holds here, long legs still walk
   at speeds where short legs run.
3. The specialist breaks on other bodies once legs change by a fifth or so.
4. The generalist, told its body, pays a little on the plain body and copes a little way outside its range.

## Stop rules

- Step 1 fails its checks: no training until they pass.
- The creature doesn't beat the hand-written rhythm in the first time-boxed run: look at saved walks
  and find out why before training longer.
- Write a time limit here before each training run.

## Log

- 2026-12-11: plan written. Nothing built.
- 2026-12-11: started as 019. Questions settled above; hypotheses written down.
- 2026-12-11, step 1, the physics: passes. Accelerations match a general textbook solver built from positions
  alone (to 1e-4); momentum and energy hold in the air; a limp creature collapses and rests; the feet carry exactly its
  weight; half the step changes little.
  Dead end on the way: friction taken from the push a *stuck* foot would feel gave free energy (18 J in one
  step), whatever the step size. Friction is now a drag that can only take energy out. Under wild orders the free
  energy left is 0.15% of the motors' work (median), under 1% at worst, at 600 steps a second.
- Speed: about 50,000 decisions a second in one process (20 physics steps each), 7 million a minute
  in training with 8.
- The rhythm to beat is strong: ten numbers with a search (74 s) walk at 0.95 m/s when asked for 1, upright in
  1,000 of 1,000 starts. It spends 1.75 of its weight per metre. So the test is effort and range, not falling.
- A 2-minute trial run already walks at 0.5 m/s and runs at 1.5. Asked for 2 or more it **stands still**: pay that
  fades to nothing far from the asked speed gives no hint which way to go. New pay: the share of the asked
  speed it holds.
- **Step 3, one run each, 4 minutes at most:** paid for distance only; then the share of speed with effort free,
  cheap and dear. Expect hypothesis 1 for the first, and that walking needs a price on effort.
- 2026-12-11, `dist1` (distance only, effort free, no fine for falling, 4 minutes): **hypothesis 1 holds.** It bounds
  flat out at 9.1 m/s, in the air 57% of the time, whatever speed is asked. An honest sprint: the motors
  put in all the energy, and half the time step gives the same distance.
- 2026-12-11, the price of effort (paid for the share of the asked speed, 4 minutes each). Free: it hops or skips at
  every speed (in the air 27 to 60% of the time) and at 3 m/s bounces on one leg. 0.3: at 0.5 m/s a shuffle, one leg
  always in front; from 1 m/s an even run; effort at 1 m/s falls from 1.49 to 0.34. 1.0: a real walk over straight legs
  (0.25), but about 0.6 m/s whatever is asked.
- Why it ignores the speed: a share of 3 m/s makes each metre worth a third of a point, less than its effort
  costs. **New pay:** a point a metre up to the asked speed, minus a point for each metre beyond, so a metre is
  worth the same at any speed. Two runs, effort 0.5 and 1.0, 5 minutes each. Stop rule: if neither walks
  with its legs passing at 0.5 to 1 m/s *and* holds 2.5, look again before training the real ones.
- 2026-12-11, `pay-0.5` and `pay-1.0`: the new pay is followed over the whole range (2.86 and 2.35 when asked for 3). But the
  stop rule applies: the legs never pass. The same leg lands in front every stride, a gallop, and slowly it drags
  its feet. It costs 0.31 to 0.40 where the straight-legged walk cost 0.25.
- **Hypothesis:** the leg in front is the one I always *start* in front. Fix: either leg may start in
  front, and half the episodes start mid-stride and moving. Pay unchanged, effort 1.0, 5 minutes (`start-1.0`).
  If the legs still don't pass, make effort dear first and cheaper later (the dear run found the walk).
- 2026-12-11, `start-1.0`: **the hypothesis holds.** With only the starts changed the legs pass, over straight legs, and
  effort at 1 m/s falls from 0.31 to 0.12. It walks (always a foot down) up to 1.5 m/s and leaves the ground from about
  1.75 to 2. Motors put in all the energy; half the time step gives the same walk. It falls short when fast: 2.1 asked for 3.
- Measuring mistake: a swinging foot that scuffs the ground counted as a landing ("hop", 3.5 strides a second). A foot is now down when
  it carries 5% of the weight.
- Next: effort 0.5 with the same starts, 8 minutes (`start-0.5`). Take it if slow walking stays cheap and 2.5 to 3 m/s is
  held better. After that the price is fixed for every run.
- 2026-12-11, `start-0.5`, 8 minutes: holds every speed (2.91 asked for 3), walks at 1 m/s for 0.19. Above 1.5 m/s the landings
  still counted double, so I read the raw footfalls: each foot lands twice running, left left, right right. **It skips**, as
  children do. Gaits are now named by the order of landings as well (run: left right left right).
- Found while reading the log: the randomness in its orders hit its floor (0.08) within 2 minutes; leg slots the
  body doesn't have hid that in the average. The floor now falls from 0.2 to 0.08 over the first two thirds.
- **Price of effort fixed at 1.0:** the walk is cheaper and lasts to higher speeds than at 0.5. At the top the extra
  metres still pay for themselves by my arithmetic (half a point of effort for a point), so more practice should close the gap.
- **The real runs, hypotheses 2 to 4.** Plain body: 3 seeds, 15 minutes each. Many bodies (2 to 4 legs of 0.6 to 1.0 m, head 1 to 5 kg, a
  third with one leg down to 75%): 3 seeds, 30 minutes each, a wider network (256). One at a time, about 2 hours 15. Stop rule:
  if the first plain run doesn't walk at 1 m/s with legs passing and reach 2.5 when asked for 3, look before going on.
  "Manages" = up for 10 s and within 15% of the asked speed over the last 6, fixed before any of these runs.
- 2026-12-12, `plain1` (15 minutes): past the stop rule. Walks at 0.5 and 1 m/s (effort 0.12, 0.13), skips at 1.5, runs from 2 up
  (2.87 asked for 3, effort 0.25). 600 of 600 upright. The other runs go ahead.
- 2026-12-12, `many1` at 20 minutes: falls in practice are rare (0.001 a second), yet 29 of 360 test creatures fall. Nearly all (27) are
  asked for the slowest speed and topple 2 to 4 s after standing up. The test switches off the randomness in its orders
  (0.08); with it back on, 3 of 360 fall. **It learned to wait for a nudge the test never gives.**
- Fix to test: "settling", 5 more minutes while the randomness fades from 0.08 to 0.02. If test falls drop below 1 in 100,
  every network gets the same last stage; if not, keep the tremor in use and say so.
- 2026-12-12, `many1` (30 minutes): one network, 2 to 4 legs, builds it never saw: 499 of 500 upright from 1 m/s up, 70 of 100 at 0.5.
  **Settling alone didn't fix that** (74 of 100), so the tremor is only half the story. About 1% of practice episodes fall, and
  about 1% start from standing with under 0.55 m/s asked for: the case is too rare to learn. Next: the same 5-minute last stage
  with 40% of the asks between 0.3 and 0.8 m/s (`many1t`). Same rule: under 1 fall in 100, and every network gets it.
- 2026-12-12, `many1t`: 93 of 100 at 0.5 m/s, 9 falls in 600 over all speeds (from 31). Better, but 1.5 in 100 misses my rule of 1.
  **Decision:** put the fix into the whole of practice and train all six again the same way: 30% of asks between 0.3 and 0.8 m/s from
  the start, and the randomness fading from 0.08 to 0.02 over the last 40%. `p1` to `p3` (plain, 15 minutes) and `m1` to `m3` (many,
  30 minutes), then two short runs with other pay for the post (`free`, `distance`). `runs.sh`. Rule for the first pair: under 1 fall
  in 100, or look again.
- Seen on the way (one network, `many1`): four legs at 3 m/s land both back feet, then both front feet; three legs make a three-beat
  gallop; a creature with one short leg limps.
- 2026-12-12, `p1`: 600 of 600 upright, 2.99 m/s asked for 3, effort 0.08 at 0.5 m/s and 0.27 at 3. Walks at 0.5 and 1, skips at 1.5, runs
  from 2. Better than `plain1` nearly everywhere. The laptop is on battery (26% then), so the queue may pause until there's power.
- 2026-12-12, `m1`: 600 of 600 upright on random builds in its range, 2 to 4 legs, every speed held (0.48 to 2.90 for 0.5 to 3). The rule
  (under 1 fall in 100) is met. `p2` started at 01:30 on 3% battery: if it was cut off, `runs.sh 1 2 3` redoes it and goes on.
- 2026-12-12, the laptop hibernated at 01:44 on 1% and woke on power at 10:46; `p2` carried on from minute 14.6. 600 of 600 upright, but it
  goes walk, run, skip where `p1` goes walk, skip, run. **So which fast gait appears is partly luck:** claim only what all three seeds do.
- 2026-12-12: the browser copy now names four-legged gaits as Python does (trot, bound, gallop), and the parity fixture has four-legged
  footfalls too. All three port tests pass with `m1`'s network.
- Slip: I built the site and measured gaits in the first minutes of `m2`, which left it 20% fewer decisions than `m1` by then (5.7M against
  7.1M at 1.6 minutes). Runs are limited by the clock, so only light work while one trains; compare total decisions before comparing seeds.
- 2026-12-12, the other runs: `m2` 599 and `m3` 597 of 600 upright, speeds held. `p3` 600 of 600: walk, walk, skip, run, run, run, like `p1`.
  `free` (effort free) skips or gallops at every speed for 0.73 to 0.99 of its weight a metre. `distance`: 9.3 m/s whatever is asked.
- **Correction on `p2`:** it got 80M decisions, `p1` and `p3` 113M. It ran on the last 3% of battery, most likely slowed down. So its
  different fast gait (run, then skip) may be too little practice, not luck, and the note above is unsupported. Trained again with the same
  seed and time on full power, decided before any final measurement; the old run is kept as `p2-battery`.
  The many-bodies runs are within 7% of each other (133M, 124M, 130M).
- 2026-12-12, `p2` again (103M decisions, seed 2): walk, walk, then runs at every speed from 1.5. So with equal practice all three plain networks
  walk at 0.5 and 1 and run at 2, 2.5 and 3 (`p1` skips at 2.75); at 1.5 two skip and one runs. Short practice may explain the old `p2`'s
  skipping at speed, but one retrain doesn't prove it.
- **Final measurements** (`publish.py --measure`, starts used for nothing else, flown once):
  - Hypothesis 1 holds: paid for distance only, 9.3 m/s whatever is asked.
  - Hypothesis 2, half right: slow is a walk, fast a run. But the plain networks leave the ground from 1.17 to 1.25 m/s, v²/gL = 0.18 to
    0.20, not 0.5. Longer legs take off later in two of three many-bodies networks (0.90 to 1.31 and 0.75 to 1.15 m/s, for 0.6 to
    1.0 m); in the third it stays flat near 0.95.
  - Hypothesis 4, mostly wrong about the price: on the plain body the many-bodies networks spend 1.5 to 2 times the specialists'
    average effort at 1 m/s (0.18 to 0.25 against 0.12), and two of the three reach only 2.5 asked for 3. Random builds in the range: 93 to 99.9% managed, at least 99.4% upright.
  - Four legs: no one gait in all three networks. `m1` trots and gallops; `m2` runs on three legs with one front foot held up.
- **Two flaws in my own comparisons, found before writing the post:**
  1. The plain networks are told their body, but it never changed in practice, so on another body those inputs are noise to them. That could be
     why they fail. Control: the same flights, told it's the plain body.
  2. The rhythm's search was never charged for effort, and its score fades to nothing far from the asked speed (the flaw I had fixed
     in the networks' pay). So "15 times the effort" and "can't pass 1.6 m/s" were not fair. Searched again on the networks' exact pay
     (equal to the practice environment's to 1e-15), with wider ranges and starting near the previous speed's best.
- 2026-12-12, the two fairer checks:
  1. Told it's the plain body, the specialists fail the same way (7% against 6% on 0.9 m legs, 31% against 24% with one leg a tenth shorter).
     The body beats them, not the unfamiliar numbers. Hypothesis 3 was too kind: an eighth longer is enough.
  2. The rhythm on the networks' pay first settled on standing still. Last try (decided beforehand): start from the first rhythms and raise
     the price of effort bit by bit. It walks at 0.5 and 1 m/s for 0.72 and 0.56, and tops out at 1.6 m/s. The gap to the networks at 1 m/s is
     4.6 times, not the 14 the unfair version gave.
- 2026-12-12, checks on my own notes: the limp seen on `many1` is there on two *equal* legs too, in all three networks from 1.5 m/s up, and not in the
  specialists. Practice always shortened the same leg. More legs do delay take-off, in all three (two 0.9 to 1.1, three 1.2 to 1.6,
  four 1.5 to 1.9 m/s).
- 2026-12-12: post written, every figure checked against `nets/post.json`. Loose ends are in `gaps.md`.
- 2026-12-14 (during 020): the live page threw "Cannot read properties of null" on load: the loop could start before the
  network had loaded. Fixed in `WalkGame.astro` (no loop until the creature exists). My 019 report had said no console
  errors; that check missed it.
