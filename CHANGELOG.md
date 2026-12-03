# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- README rewritten: problem statement, thesis results table, example figure, architecture,
  quick start, full test list, limitations, roadmap and citation.
- MIT `LICENSE`, `CITATION.cff` and this changelog.

### Changed
- `.gitignore` extended with standard Python, tooling and MLflow patterns.

### Removed
- Compiled `__pycache__` files removed from version control (they remain ignored locally).

### Fixed
- README: the observation size of the thesis models is 145 values, not 141. The 141 came from
  `test_state_builder`, which uses a shorter action list.

## [v1.0-thesis] - commit `3e4b6c0`

Code version used for the MSc thesis results (Brock University, 2026). Results for the
`fr_sarl_v1` experiment (5 PPO seeds, 2026–2030) are under `outputs/experiments/fr_sarl_v1/`
and are frozen.

Later commit `c257e57` only reduces the size of two visual-example images; it changes no code
or numbers.
