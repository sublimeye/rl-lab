# Ideas

## Now

Nothing running. 019, learn to walk, is [done](plans/019-walk.md), and so is [018](plans/018-versus.md), you versus the pilot.

## Next

Picked on 2026-12-11. No order yet; each gets its number when it starts.
Everything runs on the laptop, one experiment at a time.

| Idea | In one line | Plan |
| --- | --- | --- |
| Inside the pilot's head | Show post 17's neurons as it flies, switch some off, see what breaks | not yet |
| A small ecosystem | Grazers and predators share a world, each running a small network | not yet |

**Inside the pilot's head, so far.** `experiments/017-solo/neurons.py` counts which units fire and
when. Over 100 flights all 1,280 hidden units fire at some point, and about 350 at any one decision.
With a random 10% switched off it lands 173, 192 and 170 of 200 courses (three draws), against 196 intact; with 25%
off, 83 to 160. There may be no tidy "missile neuron" to find.

**A small ecosystem, to settle first.** How to measure "interesting" before training anything, and
how to stop it settling into something dull (everyone dead, or everyone standing still).

## Parked

Came up in 019 and skipped:

- **Rough ground:** slopes, steps and gaps for the walkers.
- **Let the body evolve.** The many-bodies network already walks most builds, so a search over bodies (fastest, cheapest)
  would need no new training.
- **Draw your own creature.** The stretch goal of 019's plan.

Came up in 018 and skipped:

- **Keep the rounds going.** Three rounds helped a little and the third maybe not at all. A league
  (many attackers at once, as post 4 tried) would be the next thing, not more of the same.
- **Tell the pilot less, or more:** swap the "closest approach if neither turned" input for the
  closest the threat *could* come if it turned as hard as it can.
- **Let the attacker time the frogs.** Left out because the pilot's frog memory assumes a steady beat.

Suggested on 2026-12-11 and not picked:

- **Pixels only.** Fly the gauntlet from a camera with memory, instead of being handed exact
  positions. The hardest training of the lot, and probably too
  slow on the laptop alone.
- **3D, then a real drone.** The biggest build, several posts long. Early notes:
  [real-drone notes](../superpowers/specs/2026-11-20-real-drone-notes.md).
- **Dream training.** An agent learns a model of its world and practises inside it. The flood or tag
  would be an easier first world than the gauntlet.
- **A team that has to talk.** Agents with different views and a channel with no preset meaning. The
  task has to make talking necessary, or they ignore the channel.

Raised in earlier posts and never done:

- PPO against a simple evolutionary algorithm on the lava arena (post 1).
- A 2D car with lidar-style rays (post 1).
- A hider trained against the field-of-view seeker, one that uses its blind spot (post 7).
- A map with exactly one near corner and one far hallway, to test how the seeker searches (post 6).
