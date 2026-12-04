# FR-SARL: RL parameter control for Fruchterman–Reingold layouts

Part II of the author's MSc thesis (Brock University, 2026). A single PPO agent
(Stable-Baselines3) chooses discrete parameter-control actions (k, temperature,
cooling rate) for the Fruchterman–Reingold force-directed algorithm through a
custom Gymnasium environment (`envs/fd_param_control_env.py`). The agent never moves
nodes directly. The reward is the improvement in a weighted layout score (crossings,
angular resolution, edge-length variation, node separation). The thesis experiment is
defined in `experiments/fr_experiment_settings.py` (`fr_sarl_v1`: 5 seeds
2026–2030, 100k timesteps, 5 macro-steps × 20 FR iterations, evaluated on
val / test_seen / test_unseen_size / test_unseen_family).

## Environment
- Python 3.14. The thesis was run with numpy 2.4.6, networkx 3.6.1,
  matplotlib 3.11.0, PyYAML 6.0.3, gymnasium 1.3.0, stable_baselines3 2.9.0,
  torch 2.12.0, tensorboard 2.20.0. These are the pins.
  `requirements.txt` pins them exactly (since Stage B1); supported Python is 3.11–3.14, not 3.14.1.
- Setup from the repo root:
  - `py -3.14 -m venv .venv`
  - `.venv\Scripts\python -m pip install -r requirements.txt`
  - `.venv\Scripts\python -m pip install -e ".[dev]"` (adds the `frsarl` command)
- Thesis models are not tracked: `python scripts/download_models.py` fetches them from the
  `v1.0-thesis` release. Every writer refuses `outputs/experiments/fr_sarl_v1/` (`utils/paths.py`).
- All modules use absolute imports from the repo root: run them as `python -m <package>.<module>`.

## Tests
- Until Stage B: each test is a script, `python -m tests.test_<name>`.
- Several tests write fixtures into `data/` and `outputs/` (files that are tracked).
  Run them only in a scratch copy (`git archive HEAD`), or after Stage B moves their outputs to temp directories.
- `tests/test_ppo_training.py` trains PPO (128 timesteps). Do not run it unless asked.
- CI smoke-test command (introduced in Stage B):
  `python -m pytest -q -m "not training" --timeout=300`

## Branches and pull requests
- Work is organised in stages. Each stage gets one branch (`stage-a-presentation`, `stage-b-engineering`, …) and one pull request.
- Never push, tag, merge, rebase a shared branch, or delete a branch (local or remote) without the maintainer's explicit approval.
- Never rewrite published history (no force-push to `main`).
- Every PR description explains each change in plain language: what changed, why, and how it was verified, including trade-offs and anything left out.
- No secrets, tokens, API keys or credentials in any file, commit, log or PR. Use git-ignored `.env` files and commit only a `.env.example` with placeholder values.

## Stage plan (one branch and one PR per stage)
- **A, presentation:** README rewrite, results summary from the frozen CSVs, figures, MIT LICENSE, CITATION.cff, CHANGELOG, `.gitignore` and untracking `__pycache__`. No code changes.
- **B, software engineering:** pyproject, pinned dependencies, pytest conversion with temp-dir fixtures, repo cleanup (test artefacts), config and CLI, path handling (including the Windows backslash paths in `data/metadata/dataset_metadata.csv`), lint and type checks, CI. Thesis model zips move to a GitHub Release asset attached to `v1.0-thesis`.
- **C, ML engineering:** MLflow tracking, FastAPI inference endpoint (graph in → layout + parameter trace out), Docker image, CI/CD.
- **D, post-thesis experiments:** new runs, always labelled `post-thesis` and stored apart from `fr_sarl_v1`.

## Frozen thesis version
- The thesis-version code is commit `3e4b6c0`, tagged `v1.0-thesis`. The tag is frozen: never move or
  delete it, and never edit, regenerate or overwrite anything under `outputs/experiments/fr_sarl_v1/`.
  The existing tag `fr_sarl_experiment_v1` (pre-experiment freeze) is also kept as is.
- Numbers published in the thesis are frozen. Any new result is labelled `post-thesis` in its folder
  name, file name and any table or figure caption, and is stored apart from the published results.
- Never start a long training run (anything beyond a seconds-long smoke test) unless the maintainer asks.
