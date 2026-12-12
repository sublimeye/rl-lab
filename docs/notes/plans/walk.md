# Learn to walk

**Status:** waiting until after 018. It gets its number when it starts.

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

## To settle

- The first body: two legs (harder to balance, looks like walking) or four?
- One network per body, or one for all bodies?
- What "walking" means as a number: distance, falls, effort?

## Stop rules

- Step 1 fails its checks: no training until they pass.
- The creature doesn't beat the hand-written rhythm in the first time-boxed run: look at saved walks
  and find out why before training longer.
- Write a time limit here before each training run.

## Log

- 2026-12-11: plan written. Nothing built.
