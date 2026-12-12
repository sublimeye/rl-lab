# Gaps

Loose ends in finished experiments, with the post they come from.

## The drone (posts 10 to 17)

- **Post 17's pilot still fails 16 of 400 test and fresh flights:** 6 frogs, 6 birds, 1 missile, 3
  off the course or in the water. The planner lands all 400.
- **Plain practice has flattened** near 98% of the dev courses, and five more ideas didn't help.
- **It doesn't work the sticks.** A hand-written controller turns its moves into motor commands.
- **It doesn't fly live on the site,** only as recorded flights. The browser port has no moves, no
  controller and no frog-strike memory. Post 18 needs all three.
- **Practice from nothing was tried once,** for 15 minutes, with one setting (0 of 1,000).
- **The shield is still slow:** about half the planner's time on the laptop. Post 16 left finding out
  where that time goes for later.
- **Exact positions of every threat** are handed to the pilot. No real drone gets that.

## Earlier posts

- **A head that turns faster than it reacts** made the seeker worse. More training at those settings
  might fix it; not tried (post 7).

## The lab itself

- **Most training output lives only on one laptop.** `runs/` is git-ignored, so a fresh clone has only
  the networks exported for the site, plus post 17's final pilot in `experiments/017-solo/pilot/`.
