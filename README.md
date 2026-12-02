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
it to the FR parameters, runs 20 FR iterations, and scores the new layout. The observation (141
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

Tested with Python 3.14 and numpy 2.4.6, networkx 3.6.1, matplotlib 3.11.0, PyYAML 6.0.3,
gymnasium 1.3.0, stable-baselines3 2.9.0, torch 2.12.0 and tensorboard 2.20.0.
`requirements.txt` is not pinned yet (planned for Stage B).

> **Warning: run these in a separate clone.** Until Stage B, the dataset builder, the
> evaluation and visual scripts, and four of the tests write into tracked files, including the
> frozen thesis results in `outputs/experiments/fr_sarl_v1/`. Running them in your working copy
> will overwrite those files.

### Setup

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run every command from the repository root. Modules use absolute imports, so run them with
`python -m`.

> On Linux and macOS, graph loading currently fails, because `data/metadata/dataset_metadata.csv`
> stores Windows-style paths (`data\processed\...`). Rebuilding the dataset on your machine
> writes a new index file with paths that work there. A proper fix is planned for Stage B.

### Build the dataset

```bash
python -m graph_data.dataset_builder
```

This generates the 210 graphs into `data/processed/graphs/` and the index into
`data/metadata/dataset_metadata.csv`. Both are overwritten.

### Train

```bash
python -m experiments.run_fr_multiseed_training
```

This trains one PPO model (100k timesteps) for each seed 2026–2030, using the settings in
[`experiments/fr_experiment_settings.py`](experiments/fr_experiment_settings.py). A seed is
skipped if its model already exists in `outputs/experiments/fr_sarl_v1/models/`.

### Evaluate

```bash
python -m experiments.run_fr_multiseed_evaluation
python -m experiments.generate_fr_visual_examples
```

Each model is evaluated on `val`, `test_seen`, `test_unseen_size` and `test_unseen_family`,
against default FR, a random policy and all 21 fixed actions. The scripts write per-seed CSVs,
the aggregate summary and visual examples.

### Tests

Each test module is a standalone script. Run it with `python -m tests.<module>`. pytest currently
collects only some of them (conversion planned for Stage B).

| Module | What it checks | Side effects |
|---|---|---|
| `test_action_space` | action definitions and parameter updates | none |
| `test_algorithm_interface` | FR algorithm interface | none |
| `test_layout_context` | layout context state | none |
| `test_metrics` | layout-quality metrics | none |
| `test_graph_features` | static graph features | none |
| `test_dynamic_features` | dynamic layout features | none |
| `test_state_builder` | observation construction (141 values) | none |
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

Tests that write into the repository (run them in a separate clone):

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

**Engineering** (planned for Stage B)
- Dependencies are not pinned, and the dataset index uses Windows-only paths.
- The tests are scripts, and several write into tracked files.
- The YAML files in `config/` are empty; settings live in Python dataclasses.
- Package names (`utils`, `metrics`, `features`) are generic, and paths are relative to the
  folder you run from.
- Metrics and FR run in pure Python with O(n²) pairwise loops. This is fine at thesis sizes but
  slow for large graphs.
- The environment only loads graphs listed in the dataset index (as pickles), so it cannot yet
  take an arbitrary new graph.

## Roadmap

- **Stage B, software engineering:** `pyproject.toml`, pinned dependencies, pytest with temp-dir
  fixtures, a config file and CLI, cross-platform paths, lint and type checks, CI. The thesis
  models move to a GitHub Release asset attached to `v1.0-thesis`.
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
