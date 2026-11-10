# Contributing

Useful contributions include tested installation recipes, benchmark adapters,
reproducible bug fixes and results with episode-level evidence.

Before submitting, run `PYTHONPATH=src python -m unittest discover -s tests -v`
in the evaluation environment. For a benchmark result, include the model and
data identifiers, source commits, configuration, task/trial counts, seed
semantics, successes and failures. Mark smoke tests separately from full runs;
never substitute original LIBERO results for a robustness variant.

Keep paths configurable, use your own credentials, and do not commit downloaded
weights, full datasets or large raw experiment directories. For a bug report,
include the command, environment versions, expected behavior and traceback.
