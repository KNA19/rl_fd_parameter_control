# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Stage B1: engineering foundations

#### Added
- `pyproject.toml`: the project installs with `pip install -e .` (optional `[dev]` extra with
  pytest, pytest-timeout, ruff, mypy). Supported Python: 3.11–3.14, excluding 3.14.1.
- `frsarl` command (also `python -m frsarl`) with subcommands `build-dataset`, `train`,
  `evaluate`, `compare-baselines` and `visualize`. New results go to `outputs/post-thesis/`
  with `post-thesis` in file names and figure titles.
- `config/experiments/fr_sarl_v1.yaml` with the thesis settings, validated when loaded
  (`utils/config_loader.py`): unknown or missing keys, types and ranges, plus component and
  action names checked against the registries.
- `scripts/download_models.py` (standard library only) downloads the five thesis models from
  the `v1.0-thesis` GitHub Release and verifies them against
  `scripts/fr_sarl_v1_models.sha256`.
- `utils/paths.py`: paths resolved from the project root, and a guard that refuses any write
  inside `outputs/experiments/fr_sarl_v1/`.
- `utils/logging.py`: console logging setup used by the CLI and scripts.

#### Changed
- `requirements.txt` pins exact versions of every runtime package; tensorboard (unused) removed.
- Library code logs through the `logging` module instead of `print`; console output of the
  scripts is unchanged.
- All CSV, figure, pickle and model writers go through the frozen-folder guard. The thesis
  scripts that write into `outputs/experiments/fr_sarl_v1/` now stop with `FrozenResultsError`.
- `data/metadata/dataset_metadata.csv`: `graph_path` uses `/` instead of `\`, so the dataset
  loads on Linux. Only that column changed; no result depends on it.
- The dataset builder stores project-relative POSIX paths.

#### Removed
- The five thesis model zips are no longer tracked (they remain in history and in the
  `v1.0-thesis` tag, and are attached to its GitHub Release).
- The four empty placeholder YAML files in `config/`.

#### Fixed
- Circular import: `import experiments.fr_experiment_settings` failed unless `visualization`
  had been imported first, which broke `run_fr_multiseed_evaluation`,
  `run_fr_multiseed_training`, `generate_fr_visual_examples` and
  `analyze_fr_action_distributions`.

#### Verified
- A seeded 5-episode evaluation of `fr_ppo_seed_2026` (and the no-change baseline) on
  `test_seen` gives bit-identical scores before and after these changes, equal to the
  published rows in `outputs/experiments/fr_sarl_v1/evaluation/seed_2026/`.

### Stage A: presentation

#### Added
- README rewritten: problem statement, thesis results table, example figure, architecture,
  quick start, full test list, limitations, roadmap and citation.
- MIT `LICENSE`, `CITATION.cff` and this changelog.

#### Changed
- `.gitignore` extended with standard Python, tooling and MLflow patterns.

#### Removed
- Compiled `__pycache__` files removed from version control (they remain ignored locally).

#### Fixed
- README: the observation size of the thesis models is 145 values, not 141. The 141 came from
  `test_state_builder`, which uses a shorter action list.

## [v1.0-thesis] - commit `3e4b6c0`

Code version used for the MSc thesis results (Brock University, 2026). Results for the
`fr_sarl_v1` experiment (5 PPO seeds, 2026–2030) are under `outputs/experiments/fr_sarl_v1/`
and are frozen.

Later commit `c257e57` only reduces the size of two visual-example images; it changes no code
or numbers.
