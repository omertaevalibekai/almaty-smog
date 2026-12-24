---
name: autoresearch
description: Pick one open hypothesis about Almaty smog, preregister it, test it on training years, try to disprove it, check once on the test period, and prepare a PR with a reproducible script and an updated hypotheses.md row, including negative results.
---

# Autoresearch loop

Follow `AGENTS.md`. One hypothesis per run.

1. **Pick.** Choose an `открыта` or `зацепка` row in `hypotheses.md`, or propose a new one if you can say why it is not covered. Prefer hypotheses that could change what a resident should do tomorrow.
2. **Preregister.** Before touching data, write at the top of `experiments/<id>_<slug>.py` a docstring with: the hypothesis, the exact metric, the success threshold, and the confounders you will control for (at least temperature and season).
3. **Explore on training data only.** Import `load`, `build` and `TEST_FROM` from `scripts/evaluate.py` (add `scripts/` to `sys.path`) and use rows before `TEST_FROM`, for each city in `CITIES`.
4. **Try to disprove it.** At least two of:
   - the same effect within narrow temperature bins;
   - a shuffled or shifted-by-a-year version of the feature (should give no effect);
   - a different subset of years;
   - whether `persistence` already explains it.
5. **Test once.** Run the final version on the test period. Report the number even if it is worse.
6. **Write up.** Update the hypothesis row (status, numbers). Keep the PR to one experiment script plus the `hypotheses.md` change. State honestly what is uncertain.

Stop and report instead of forcing a result if the effect disappears under step 4.
