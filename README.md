# LilBuddy3 (experimental)

EDIT: LilBuddy4 exists. https://github.com/anttiluode/LilBuddy4 lilbuddy 4 can read one headline from 
hackernews or ask for time or talk to smaller gemma model.

![pic](lil.png)

[LilBuddy2](https://github.com/anttiluode/LilBuddy2) with one new part: a **gist brake**, a Martinotti-like fatigue on
whatever it keeps dwelling on. It is the experiment that
[FieldAndTheNeuron](https://github.com/anttiluode/FieldAndTheNeuron) ended with. **Status: built and checked on a
tiny test model; not yet run on the real one.** The question is whether it turns LilBuddy's grooves into circles.

## Why

LilBuddy gets stuck in grooves: the same thought comes back again and again (similarity around 0.9 from one thought
to the next), as in the "I am a machine" countdown or the walks in the park "again". FieldAndTheNeuron explained
grooves as a balance:

- **A field favours what made it.** Here, the notebook text: what LilBuddy wrote pulls it back to the same place.
- **An activity-driven brake unseats the incumbent.** In cortex, Martinotti cells are recruited the longer a group
  has been bursting.
- **Field stronger than brake gives stuck; brake strong enough gives circling.** In circling, a thought holds for a
  while, tires, and hands over. The next one is usually a neighbour: the one the field already half-supports.

LilBuddy already had a brake, the copy block, but it acts on the **words**, not on the **gist**. So the same thought
came back in other words ("Anttti", "a sense của direction"), exactly as FieldAndTheNeuron's D6 predicts for a veto
on the surface. The gist brake acts on the gist.

## How it works

After every thought, a fatigue vector is updated:

    phi <- (1 - r) * phi + r * unit(gist)          r = brake_rate = 0.15

`phi` grows long when the gists keep pointing the same way (dwelling) and stays short when they vary. That is
Martinotti facilitation: it builds up with sustained activity and fades when activity changes.

Before writing a thought, it checks whether the coming thought is the one it has been dwelling on. The coming thought
is the silent look-ahead's gist, or the last thought's if foresight is off:

    overlap = cos(coming gist, phi) * |phi|
    brake   = brake_dose * clip((overlap - theta) / (1 - theta), 0, 1)     theta = 0.45, brake_dose = 0.5

The brake pushes **away** from `phi`, through the same rotated "later" channel at layer 9 as the frame push. The two
are added:

    push = gain * unit(D R) - brake * unit(phi R)

The frame push still pulls back when it drifts, and the brake pushes away when it dwells. On the page there are two
new meters, **fatigue** and **brake**, and thoughts written under the brake are marked. The **gist brake** switch
turns it off.

The hand-written thread rules from LilBuddy (end a thread when it loops or runs dry, wander, return to an unfinished
one) are unchanged, so the comparison below is the brake alone.

## Measure it

```
pip install -r requirements.txt
python measure.py                          # 2 seeds x (brake off, brake on) x 120 thoughts, unattended
python measure.py --thoughts 60 --seeds 1  # quicker
```

On a GPU the full run takes roughly 40 minutes. It starts LilBuddy fresh with the brake off and on, from the same
seeds, lets it think alone, and scores each run from the gists of its thoughts (`buddy/circles.py`):

| score | what it says | prediction with the brake on |
| --- | --- | --- |
| groove share | thoughts more than 0.9 alike to the previous one | lower |
| longest groove | longest run of thoughts more than 0.85 alike | shorter |
| topics, switches, mean dwell | gists clustered into topics; how often it changes topic, how long it stays | more switches, shorter dwell |
| returns | switches back into a topic it had already left | more: going round, not only onward |
| order percentile | when it returns, how similar the topic it returns to is to the one it left (0.5 = no preference) | above 0.5 |
| distinct 4-grams | how much new wording there is | higher |

What would count as failure:
- the scores do not move;
- it wanders without ever returning (that is noise, not circling);
- the text gets strange, which means the brake is pushing too hard. Then lower `brake_dose` in `buddy/mind.py`.

Results go to `results/measure_<time>.json`, and the gists to `results/measure_<time>_gists.npz` so a run can be
scored again (`python measure.py --rescore <file>`).

## Round 1 (2026-12-11): the test did not test what it meant to

`results/measure_20261211_1229.json`: 2 seeds x 120 thoughts, brake off and on, Qwen3-1.7B on an RTX 3060.

| score (raw gists) | brake off | brake on |
| --- | --- | --- |
| groove share (same > 0.9) | 0.017 | 0.009 |
| longest groove | 5 | 3 |
| mean sameness | 0.773 | 0.786 |
| topics (tau 0.8) | 42.5 | 27.0 |
| switches / returns | 57.5 / 16.0 | 43.5 / 17.5 |
| mean dwell | 2.05 | 2.86 |
| order percentile | 0.91 | 0.90 |
| brake used | 0 | 72% of thoughts |

What went wrong, from the run's own files:

- **The fatigue was always long.** Every thought's gist shares one big direction, the notebook's general tone, so
  the fatigue vector sat at 0.80 *even with the brake off*, and the overlap was above the threshold almost always.
  The brake fired on 72% of thoughts and pushed against the tone, not against a groove. As a steady push in one
  direction it made the thoughts slightly *more* alike (sameness 0.77 → 0.79, fewer topics, longer dwell): the
  opposite of the prediction.
- **The score had the same blind spot.** The braked run with seed 1 spends a whole page on "communication" in
  different words, a plain groove, yet scored as almost no groove (raw sameness above 0.9 on 0% of thoughts),
  because the shared tone dominates every raw comparison.
- **The order percentile (~0.9) is the same in both arms**, so it says nothing about the brake. It is also what any
  slow drift through gist space would give.

This is the mistake the cortex model had already warned about. Martinotti cells there had to respond only to
bursting *above the background* (FieldAndTheNeuron, `theta_mc`), or they braked everything. Here the background is
the tone shared by all gists.

**Fixed for round 2.**
- The brake now measures fatigue on gists minus their slow running mean (`brake_center`). For thoughts that vary,
  its length sits near 0.28, the noise floor of a running mean of unrelated directions. Only real dwelling pushes it
  past the threshold (0.45).
- The score now has a CENTRED view (the run's mean gist subtracted), shown first in the table.
- Round 1's gists were not saved, so it cannot be re-scored. From now on they are.

## Round 2 (2026-12-11): grooves broken; circling not shown

`results/measure_20261211_1521.json` (+ `_gists.npz`): the same setup, with the centred brake and score. The score's
thresholds were fixed before this run.

| centred score | brake off | brake on | the two seeds (off → on) |
| --- | --- | --- | --- |
| brake used | 0 | 10% of thoughts | 11%, 9% |
| mean sameness | 0.49 | 0.39 | 0.45 → 0.34, 0.53 → 0.44 |
| groove share (same > 0.5) | 0.58 | 0.35 | 0.46 → 0.26, 0.70 → 0.44 |
| longest groove (same > 0.4) | 18.5 | 7.0 | 13 → 5, 24 → 9 |
| topics (tau 0.5) | 33 | 59 | 43 → 58, 23 → 60 |
| switches | 52 | 81.5 | 68 → 91, 36 → 72 |
| mean dwell | 2.49 | 1.47 | 1.74 → 1.30, 3.24 → 1.64 |
| returns | 26.5 | 32 | 26 → 34, 14 → 13 |
| returns / switches | 0.38 | 0.28 | 0.38 → 0.37, 0.39 → 0.18 |
| order percentile | 0.83 | 0.79 | |
| distinct 4-grams | 0.93 | 0.96 | 0.905 → 0.954, 0.959 → 0.960 |

- **The fix worked as meant.** The brake now acts on about 10% of thoughts, when it really is dwelling.
- **Grooves: held, in both seeds.** The longest groove went from 13 to 5 and from 24 to 9 thoughts, and the share of
  groove thoughts fell by about 40%. The text did not get strange: the braked seed-1 run wrote a numbered story
  ("LilBuddy leaves the town..."), the unbraked one an essay on the environment, both coherent. Wording got a little
  more varied.
- **Circling: not shown.** It switched topics more and found many more topics, but the share of switches that went
  *back* to an earlier topic did not rise (0.38 → 0.37 in one seed, 0.39 → 0.18 in the other). With the brake it
  mostly moved *onward*. FieldAndTheNeuron says circling needs both a brake and a field that pulls back toward what
  is already half-active. Here the pull back is weak: the frame push fired on about 10 of 120 thoughts in these runs.
  So the brake alone gives wandering onward; circles would need a stronger pull back.
- **The order percentile** (about 0.8) is high in both arms. It is a property of how LilBuddy drifts, not of the brake.
- Two seeds of 120 thoughts each: a clear direction, not a precise size.

## Run it

```
python lilbuddy.py                 # opens http://127.0.0.1:7860; the brake is on
python lilbuddy.py --no_brake      # as LilBuddy2
python tests/test_buddy.py         # plumbing checks on a tiny random model, including the brake and the score
```

Everything else (the pack downloaded from huggingface.co/Aluode/LilBuddyLenses, the notebook, foresight,
real-memory marks, heard/said, keep/tell/ask, `--public`) is as in LilBuddy2, whose README explains it.

## Credits

Antti Luode (PerceptionLab): the question and the direction. Sol (ChatGPT) and Neon (Gemini): critiques. Claude
(Opus 5.5): built it. Do not hype. Do not lie. Just show.
