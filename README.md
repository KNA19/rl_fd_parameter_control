# FR-SARL: Reinforcement-learning parameter control for force-directed graph layouts

A PPO agent that tunes the Fruchterman–Reingold layout algorithm while it runs, so the
algorithm's settings suit each graph. Code for Part II of an MSc thesis (Brock University, 2026).

## The problem

Force-directed layout algorithms such as Fruchterman–Reingold (FR) draw a graph by simulating
spring and repulsion forces. Their output depends heavily on a few parameters: the ideal edge
length `k`, the temperature (how far nodes may move) and the cooling rate. A fixed setting that
draws one graph well can draw another badly, because graphs differ in size, density and
structure. FR-SARL treats tuning as a control problem. A single PPO agent watches the graph and
the evolving layout, and between blocks of FR iterations it adjusts `k`, temperature and cooling
rate. **The agent never moves nodes itself.** FR still does all the drawing, and the agent only
changes the settings FR runs with.

## Results

Mean layout-score improvement (final score minus initial score; higher is better), as published
in the thesis:

| Test split | FR-SARL (PPO) | Default FR | Best fixed action |
|---|---:|---:|---:|
| Seen-test | **0.1858** | 0.1718 | 0.1756 |
| Unseen-size | **0.1594** | 0.1464 | 0.1500 |
| Unseen-family | **0.1131** | 0.1070 | 0.1129 |

- 5 independently trained models (seeds 2026–2030), 210 synthetic graphs from 8 families,
  30 episodes per split per model, 100 FR iterations per episode.
- The best fixed action is chosen after evaluation, separately for each split (out of 21 fixed
  actions), so it is an optimistic baseline.
- Results are descriptive: no paired statistical tests or ablations yet.
- Source: [`outputs/experiments/fr_sarl_v1/aggregate/fr_sarl_v1_aggregate_summary.csv`](outputs/experiments/fr_sarl_v1/aggregate/fr_sarl_v1_aggregate_summary.csv).
  Everything under `outputs/experiments/fr_sarl_v1/` is frozen at tag `v1.0-thesis`.

![Initial layout, default FR, random policy, best fixed action and PPO on one graph from each test split](outputs/experiments/fr_sarl_v1/figures/figure_4_combined_test_visual_grid/figure_4_combined_test_visual_grid.png)

*One graph from each test split (rows), drawn from the same initial layout (left) by default FR,
a random policy, the best fixed action and PPO. Each panel shows its layout score and the change
Δ from the initial layout. These are single examples from the seed-2026 model, not averages; in
the seen-test row the best fixed action scores slightly higher than PPO.*

## Architecture

The core is a Gymnasium environment. Each episode loads one graph and a random initial layout,
then runs 5 macro-steps. At each step the agent picks one of 21 discrete actions (for example
`small_increase_k`, `reheat_layout` or `reset_cooling_rate_to_default`), the environment applies
it to the FR parameters, runs 20 FR iterations, and scores the new layout. The observation (145
values) combines handcrafted graph descriptors, a spectral graph embedding, the current
parameters, the layout-quality scores and their recent changes, convergence and crossing
statistics, and the recent action history. The layout score is a weighted mix of crossings
(0.35), angular resolution (0.25), edge-length variation (0.20) and node separation (0.20). The
reward is its improvement, with penalties for over-expansion and repetitive actions and a
terminal-quality bonus. Training uses Stable-Baselines3 PPO.

```text
graph_data/         synthetic graphs (8 families) + train/val/test splits
      │
      ▼
envs/  ForceDirectedParameterControlEnv  (gymnasium.Env)
 ├── algorithms/fruchterman_reingold/   runs FR iterations with the current k, temperature, cooling
 ├── actions/                           21 discrete parameter-control actions
 ├── states/ + features/                graph, layout, dynamics, conflict and history features → observation
 ├── metrics/                           crossings, angular resolution, edge lengths, node separation → layout score
 └── rewards/                           improvement in layout score (+ penalties / terminal bonus)
      │
      ▼
agents/              PPO trainer and evaluator (Stable-Baselines3)
experiments/         thesis pipeline: multi-seed training, evaluation, figures
visualization/       layout drawing and comparison plots
```

## Quick start

### Python version

Python **3.11 to 3.14** (not 3.14.1) on Windows or Linux. The thesis ran on **3.14**, which is
the reference version. The floor comes from numpy 2.4, matplotlib 3.11 and networkx 3.6; all
pinned packages ship Windows and Linux wheels up to 3.14. networkx 3.6.1 excludes 3.14.1
specifically, so use 3.14.0 or 3.14.2+.

| Package (pinned) | Python | Wheels |
|---|---|---|
| numpy 2.4.6 | ≥ 3.11 | cp311–cp314, Windows and Linux |
| matplotlib 3.11.0 | ≥ 3.11 | cp311–cp314, Windows and Linux |
| networkx 3.6.1 | ≥ 3.11, ≠ 3.14.1 | pure Python |
| gymnasium 1.3.0 | ≥ 3.10 | pure Python |
| stable-baselines3 2.9.0 | ≥ 3.10 | pure Python |
| torch 2.12.0 | ≥ 3.10 | cp310–cp314, Windows and Linux |

SciPy is not a dependency.

### Setup

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

Linux:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
# CPU-only torch; without this line pip downloads the multi-GB CUDA build
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

`requirements.txt` pins every package to the exact version used for the thesis.
`pip install -e .` installs the project and the `frsarl` command; `[dev]` adds pytest, ruff and
mypy. The install must be editable (`-e`), because the data and models are read from the
source tree. Paths are resolved from the project root, so commands work from any folder.

### Download the thesis models

The five trained models (`fr_ppo_seed_2026.zip` … `fr_ppo_seed_2030.zip`) are attached to the
[`v1.0-thesis` release](https://github.com/KNA19/rl_fd_parameter_control/releases/tag/v1.0-thesis),
not stored in git. This script downloads them into `outputs/experiments/fr_sarl_v1/models/` and
checks each SHA-256 against [`scripts/fr_sarl_v1_models.sha256`](scripts/fr_sarl_v1_models.sha256):

```bash
python scripts/download_models.py
python scripts/download_models.py --verify-only   # check files already on disk
```

### The `frsarl` command

```bash
frsarl --help
frsarl evaluate --seed 2026 --split test_seen --episodes 5
frsarl compare-baselines --seed 2026 --split val
frsarl visualize --seed 2026 --split val --graph-indices 0 1 2
frsarl build-dataset --graph-dir my_graphs --metadata my_graphs/metadata.csv
frsarl train --seed 2031 --timesteps 100000       # long-running: hours on a CPU
```

Settings come from [`config/experiments/fr_sarl_v1.yaml`](config/experiments/fr_sarl_v1.yaml),
validated when loaded; pass `--config` to use another file. Command-line options override
single values. `python -m frsarl` works as well.

Results go to `outputs/post-thesis/` (git-ignored), with `post-thesis` in file names and
figure titles. **Nothing can be written inside `outputs/experiments/fr_sarl_v1/`.** Every
writer in the code refuses that folder, because it holds the frozen thesis results.
`build-dataset` and `train` refuse to replace existing files unless you pass `--overwrite`.

`frsarl evaluate --seed 2026 --split test_seen --episodes 5` reproduces the first five rows of
`outputs/experiments/fr_sarl_v1/evaluation/seed_2026/test_seen_ppo.csv` exactly.

### Thesis pipeline scripts

The original scripts still work, run as modules:

```bash
python -m graph_data.dataset_builder               # rebuilds data/processed/graphs/ and the index (overwrites)
python -m experiments.run_fr_multiseed_training    # 5 seeds x 100k timesteps
python -m experiments.run_fr_multiseed_evaluation
python -m experiments.generate_fr_visual_examples
```

Their output folder is `outputs/experiments/fr_sarl_v1/`, so they now stop with a
`FrozenResultsError` before overwriting thesis files. To run them again, point
`output_root` in `experiments/fr_experiment_settings.py` at a new post-thesis folder in a
separate clone.

### Tests

Each test module is a standalone script. Run it with `python -m tests.<module>`. pytest currently
collects only some of them (conversion planned for Stage B2).

| Module | What it checks | Side effects |
|---|---|---|
| `test_action_space` | action definitions and parameter updates | none |
| `test_algorithm_interface` | FR algorithm interface | none |
| `test_layout_context` | layout context state | none |
| `test_metrics` | layout-quality metrics | none |
| `test_graph_features` | static graph features | none |
| `test_dynamic_features` | dynamic layout features | none |
| `test_state_builder` | observation construction | none |
| `test_reward` | reward function | none |
| `test_graph_data` | graph generation and dataset building | writes into `data/` |
| `test_environment` | Gymnasium environment | writes into `data/` |
| `test_baseline_evaluation` | baseline evaluation | writes into `data/` |
| `test_visual_comparison` | visual comparison | writes into `data/` and `outputs/` |
| `test_ppo_training` | short PPO training run (128 timesteps) | **trains PPO**; writes into `data/` and overwrites a tracked model and CSV in `outputs/`; not run by default |

Tests with no side effects:

```bash
python -m tests.test_action_space
python -m tests.test_algorithm_interface
python -m tests.test_layout_context
python -m tests.test_metrics
python -m tests.test_graph_features
python -m tests.test_dynamic_features
python -m tests.test_state_builder
python -m tests.test_reward
```

Tests that write into the repository (run them in a separate clone; moving their outputs to
temporary folders is planned for Stage B2):

```bash
python -m tests.test_graph_data
python -m tests.test_environment
python -m tests.test_baseline_evaluation
python -m tests.test_visual_comparison
python -m tests.test_ppo_training
```

## Limitations

**Research**
- The results are descriptive: means over 5 seeds, with no paired significance tests and no
  ablations yet.
- PPO's lead over the best fixed action is small, and on unseen-family it is 0.0002. The best
  fixed action is picked after evaluation, so it is an optimistic baseline that could not be
  picked in advance.
- All graphs are synthetic and small (7–150 nodes). The unseen-family split covers only two
  families (random geometric and clustered).
- Only Fruchterman–Reingold is controlled so far.

**Engineering** (planned for Stage B2)
- The tests are scripts, and several write into tracked files.
- Package names (`utils`, `metrics`, `features`) are generic top-level packages; an editable
  install is required.
- No CI, lint or type checks run yet.
- Metrics and FR run in pure Python with O(n²) pairwise loops. This is fine at thesis sizes but
  slow for large graphs.
- The environment only loads graphs listed in the dataset index (as pickles), so it cannot yet
  take an arbitrary new graph.

## Roadmap

- **Stage B1, engineering foundations (this version):** `pyproject.toml`, pinned dependencies,
  the `frsarl` command, a validated YAML config, cross-platform paths, logging, a guard on the
  frozen results, and the thesis models as a GitHub Release asset on `v1.0-thesis`.
- **Stage B2, testing and CI:** pytest with temp-dir fixtures, lint and type checks, CI.
- **Stage C, ML engineering:** MLflow experiment tracking, a FastAPI endpoint (graph in →
  layout and parameter trace out), a Docker image, CI/CD.
- **Stage D, post-thesis experiments:** new runs such as significance tests and ablations, always
  labelled `post-thesis` and stored separately from the frozen `fr_sarl_v1` results.

## Citation

If you use this code, please cite the thesis:

> Kazi Nishat Anwar. *Adaptive Force-Directed Graph Drawing: Structure-Aware Methods and
> Reinforcement Learning-Based Parameter Control.* MSc thesis, Brock University, 2026.
> https://hdl.handle.net/10464/20857

```bibtex
@mastersthesis{anwar2026adaptive,
  author = {Kazi Nishat Anwar},
  title  = {Adaptive Force-Directed Graph Drawing: Structure-Aware Methods and
            Reinforcement Learning-Based Parameter Control},
  school = {Brock University},
  year   = {2026},
  url    = {https://hdl.handle.net/10464/20857}
}
```

The code used for the thesis results is tagged
[`v1.0-thesis`](https://github.com/KNA19/rl_fd_parameter_control/tree/v1.0-thesis) (commit `3e4b6c0`). GitHub also offers a "Cite this
repository" button, generated from [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE) © 2026 Kazi Nishat Anwar
