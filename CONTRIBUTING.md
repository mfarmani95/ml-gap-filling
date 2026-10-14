# Contributing

Install `python -m pip install -e '.[dev]'`. Run `ruff check .`, `ruff format --check .`,
`pytest -q`, and `python -m build` before opening a pull request.
Use small changes with documented motivation and validation. Tests use synthetic fixtures only.
Keep raw data and generated dataset plots out of Git. Fit scalers, learned edges and models
on chronological training data only. Document seeds, masks, split boundaries and input hashes.
