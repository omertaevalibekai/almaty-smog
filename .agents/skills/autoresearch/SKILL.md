---
name: autoresearch
description: Contribute to smogbench - either a forecasting model in models/ or a preregistered hypothesis test in experiments/ - test it only on training data, try to disprove it, check the test period once, and open a PR that CI can reproduce, including negative results.
---

# Autoresearch loop

Follow `AGENTS.md`. One contribution per PR.

1. **Pick.** Read `LEADERBOARD.md`, `hypotheses.md` and the open issues labelled `hypothesis`. Choose either a model idea that could beat `gbm_forecast` honestly, or an open hypothesis.
2. **Preregister.** Before touching data, write the docstring: the hypothesis or model idea, the metric, the success threshold, the confounders you control for (at least temperature and season).
3. **Develop on training data only.** Use `smogbench.data.load`, `smogbench.features.build` and rows before `smogbench.config.TEST_FROM`, for every city in `CITIES`. For a model, tune inside `fit` (e.g. cross-validation by year).
4. **Try to disprove it.** At least two of: the effect within narrow temperature bins; a placebo (shuffled or shifted feature); different subsets of years; whether `persistence` already explains it.
5. **Test once.** Model: `smogbench score models/<name>.py`. Hypothesis: run the script, it writes its JSON. Report the numbers even if worse.
6. **PR.** Commit the files listed in `AGENTS.md`, describe honestly what is uncertain. CI re-runs everything and comments.

Stop and report instead of forcing a result if the effect disappears in step 4.
