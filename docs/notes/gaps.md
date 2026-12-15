# Gaps

Loose ends in finished experiments, with the post they come from.

## The drone (posts 10 to 17)

- **Post 17's pilot still fails 16 of 400 test and fresh flights:** 6 frogs, 6 birds, 1 missile, 3
  off the course or in the water. The planner lands all 400.
- **Plain practice has flattened** near 98% of the dev courses, and five more ideas didn't help.
- **It doesn't work the sticks.** A hand-written controller turns its moves into motor commands.
- **Practice from nothing was tried once,** for 15 minutes, with one setting (0 of 1,000).
- **The shield is still slow:** about half the planner's time on the laptop. Post 16 left finding out
  where that time goes for later.
- **Exact positions of every threat** are handed to the pilot. No real drone gets that.

## You versus the pilot (post 18)

- **The hardened pilot isn't safe.** Attackers with 25 minutes of practice stop 95% of its flights; one missile
  alone, 76%.
- **Round 3 may have done nothing:** its three attackers' results overlap round 2's.
- **Only one long attacker** (25 minutes) and one single-shot attacker were trained, each once.
- **How well people do is unknown.** The site keeps no scores; only a pretend player was measured.
- **A third missile within 4 s replaces the first,** because the simulator holds two. Someone quick
  can see one vanish.
- **Pressing New duel mid-flight** leaves that duel out of the tally.

## Learn to walk (post 19)

- **Why it breaks into a run at 1.2 m/s is unknown.** Animals' rule of thumb says 2 for these legs. No ankles is one suspect; not tested.
- **The limp's cause is likely, not proven.** Practice always shortened the same leg. Shortening either one would test it.
- **On two legs the many-bodies networks are slow:** two of three reach 2.5 m/s asked for 3. More practice or more two-legged
  bodies might fix it; not tried.
- **Holes inside the practised range:** the third many-bodies network falls every time at 0.5 m/s with one leg a tenth shorter.
- **Being told the body was never tested.** The many-bodies networks see their build; whether they need to is open
  (`train.py --blind`).
- **Other pay (distance only, effort free) was trained once each,** for 5 minutes.
- **Flat ground only,** seen from the side. No slopes, steps or turning.

## Inside the pilot's head (post 20)

- **Why it moves toward the missile's path is unknown.** It drops toward where post 18's missile is set to pass. How
  often post 17's homing missiles were set to pass below it in practice wasn't counted, nor its scores as one closes.
- **Groups were picked one way each and kept at 64 units.** Other sizes (32, 128) and other picks weren't flown.
- **A pilot trained with its missile units off, or blind, wasn't tried.** Blind it lands half its duels but loses half of
  its ordinary courses. No attacker was trained against a blind pilot.
- **Single units were flown on dev courses only** (and the costliest 20 again on other dev courses), not on final ones.
- **Why random damage sends it past an open pad** wasn't looked into beyond counting where it ended.

## Earlier posts

- **A head that turns faster than it reacts** made the seeker worse. More training at those settings
  might fix it; not tried (post 7).

## The lab itself

- **Most training output lives only on one laptop.** `runs/` is git-ignored, so a fresh clone has only
  the networks exported for the site, plus the final networks of posts 17 and 18
  (`experiments/017-solo/pilot/`, `experiments/018-versus/nets/`).
