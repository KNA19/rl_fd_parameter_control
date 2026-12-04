"""The ``frsarl`` command: one entry point for the main workflows.

    frsarl build-dataset       generate the graph dataset and its metadata index
    frsarl train               train one PPO agent (long-running)
    frsarl evaluate            evaluate a trained PPO model on one split
    frsarl compare-baselines   compare PPO with no-change, fixed-action and random policies
    frsarl visualize           draw side-by-side layouts of the policies

Every subcommand reads the experiment settings from a validated YAML file
(``--config``, default ``config/experiments/fr_sarl_v1.yaml``) and only overrides what is
passed on the command line. New results go to ``outputs/post-thesis/`` with
``post-thesis`` in their file names; the frozen thesis folder
``outputs/experiments/fr_sarl_v1/`` is never written.

argparse (standard library) is used instead of Click or Typer: no extra dependency, and
five flat subcommands with simple options do not need more.

Paths given on the command line are taken relative to the current folder; defaults are
relative to the project root.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from frsarl import __version__

if TYPE_CHECKING:
    from agents.evaluator import EvaluationConfig
    from experiments.fr_experiment_settings import FRExperimentSetting

logger = logging.getLogger("frsarl")

POST_THESIS_ROOT = Path("outputs") / "post-thesis"
LABEL = "post-thesis"

EXIT_OK, EXIT_FAILURE, EXIT_USAGE = 0, 1, 2


class CLIError(Exception):
    """A user-facing problem: printed as one line, exit code 2."""


# --------------------------------------------------------------------------- helpers


def _user_path(value: str) -> Path:
    """argparse type: a path the user typed, relative to the current folder."""
    return Path(value).expanduser().resolve()


def _project_path(relative: Path | str) -> Path:
    from utils.paths import resolve_path

    return resolve_path(relative)


def _load_setting(args: argparse.Namespace, check_registries: bool) -> FRExperimentSetting:
    from utils.config_loader import check_names_against_registries, load_experiment_config

    setting = load_experiment_config(args.config)
    if check_registries:
        check_names_against_registries(setting, label=Path(args.config).name)
    return setting


def _model_path(args: argparse.Namespace, setting: FRExperimentSetting) -> Path:
    path = args.model if args.model is not None else _project_path(setting.model_path_for_seed(args.seed))
    if not path.is_file():
        hint = ""
        if args.model is None:
            hint = " The thesis models are downloaded with: python scripts/download_models.py"
        raise CLIError(f"model not found: {path}.{hint}")
    return path


def _output_dir(args: argparse.Namespace, subcommand: str, setting: FRExperimentSetting) -> Path:
    """Output folder, checked against the frozen-results guard before any work starts."""
    from utils.paths import ensure_writable

    if args.output_dir is not None:
        return ensure_writable(args.output_dir)
    return ensure_writable(POST_THESIS_ROOT / subcommand / setting.experiment_name)


def _seed_default(args: argparse.Namespace, setting: FRExperimentSetting) -> None:
    if args.seed is None:
        args.seed = setting.training_seeds[0]


def _check_split(args: argparse.Namespace) -> None:
    from graph_data.splits import default_split_specs

    known = [spec.split_name for spec in default_split_specs()]
    if args.split not in known:
        raise CLIError(f"unknown split {args.split!r}; choose from {known}")


# --------------------------------------------------------------------------- commands


def cmd_build_dataset(args: argparse.Namespace) -> int:
    from graph_data import DatasetBuildConfig, build_dataset
    from utils.paths import ensure_writable

    setting = _load_setting(args, check_registries=False)
    graph_dir = args.graph_dir or _project_path("data/processed/graphs")
    metadata = args.metadata or _project_path(setting.metadata_path)
    ensure_writable(graph_dir)
    ensure_writable(metadata)

    existing = [str(path) for path in (metadata, graph_dir) if path.exists()]
    if existing and not args.overwrite:
        raise CLIError(
            f"already exists: {', '.join(existing)}. Pass --overwrite to delete and rebuild, or "
            "choose --graph-dir/--metadata elsewhere."
        )

    build_dataset(
        config=DatasetBuildConfig(
            output_graph_dir=str(graph_dir),
            metadata_path=str(metadata),
            base_seed=args.base_seed,
            overwrite=args.overwrite,
        )
    )
    return EXIT_OK


def cmd_train(args: argparse.Namespace) -> int:
    from agents import train_ppo, training_result_to_dict
    from utils.paths import ensure_writable

    setting = _load_setting(args, check_registries=True)
    _seed_default(args, setting)
    if args.timesteps is not None:
        setting = dataclasses.replace(setting, total_timesteps=args.timesteps)

    output = args.output or _project_path(
        POST_THESIS_ROOT / "models" / f"{LABEL}_{setting.experiment_name}_ppo_seed_{args.seed}.zip"
    )
    ensure_writable(output)
    if output.exists() and not args.overwrite:
        raise CLIError(f"model already exists: {output}. Pass --overwrite or choose --output.")

    config = dataclasses.replace(setting.make_training_config(args.seed), model_output_path=str(output))
    logger.info(
        f"Training PPO: experiment={setting.experiment_name}, seed={args.seed}, "
        f"timesteps={config.total_timesteps}, output={output}"
    )
    _model, result = train_ppo(config)
    logger.info(f"Training result: {training_result_to_dict(result)}")
    return EXIT_OK


def _evaluation_config(
    args: argparse.Namespace, setting: FRExperimentSetting, policy: str, out_dir: Path | None
) -> EvaluationConfig:
    """Same settings as the thesis evaluation (make_evaluation_config), with CLI overrides."""
    config = setting.make_evaluation_config(seed=args.seed, split=args.split, policy_name=policy)
    safe_policy = policy.replace("::", "_")
    csv_path = None
    if out_dir is not None:
        csv_path = str(out_dir / f"{LABEL}_{setting.experiment_name}_seed{args.seed}_{args.split}_{safe_policy}.csv")
    return dataclasses.replace(
        config,
        model_path=str(args.model_path),
        num_episodes=args.episodes if args.episodes is not None else setting.evaluation_episodes,
        output_csv_path=csv_path,
    )


def cmd_evaluate(args: argparse.Namespace) -> int:
    from agents import evaluate_ppo

    setting = _load_setting(args, check_registries=True)
    _seed_default(args, setting)
    _check_split(args)
    args.model_path = _model_path(args, setting)
    out_dir = None if args.no_save else _output_dir(args, "evaluate", setting)

    evaluate_ppo(_evaluation_config(args, setting, "ppo", out_dir))
    return EXIT_OK


def cmd_compare_baselines(args: argparse.Namespace) -> int:
    from agents import (
        evaluate_fixed_action_policy,
        evaluate_ppo,
        evaluate_random_policy,
        print_policy_comparison,
        save_comparison_csv,
    )

    setting = _load_setting(args, check_registries=True)
    _seed_default(args, setting)
    _check_split(args)
    args.model_path = _model_path(args, setting)
    unknown = [name for name in args.fixed_actions if name not in setting.fixed_action_names]
    if unknown:
        raise CLIError(f"unknown fixed action(s) {unknown}; choose from {list(setting.fixed_action_names)}")
    out_dir = None if args.no_save else _output_dir(args, "compare-baselines", setting)

    summaries = []
    for action_name in args.fixed_actions:
        summaries.append(
            evaluate_fixed_action_policy(
                config=_evaluation_config(args, setting, f"fixed::{action_name}", out_dir),
                action_name=action_name,
            )
        )
    summaries.append(evaluate_random_policy(config=_evaluation_config(args, setting, "random", out_dir)))
    summaries.append(evaluate_ppo(config=_evaluation_config(args, setting, "ppo", out_dir)))

    print_policy_comparison(summaries)
    if out_dir is not None:
        save_comparison_csv(
            summaries=summaries,
            output_csv_path=str(
                out_dir / f"{LABEL}_{setting.experiment_name}_seed{args.seed}_{args.split}_policy_comparison.csv"
            ),
        )
    return EXIT_OK


def cmd_visualize(args: argparse.Namespace) -> int:
    from visualization import VisualComparisonConfig, run_visual_comparison

    setting = _load_setting(args, check_registries=True)
    _seed_default(args, setting)
    _check_split(args)
    model_path = _model_path(args, setting) if not args.no_ppo else Path(setting.model_path_for_seed(args.seed))
    out_dir = _output_dir(args, "visualize", setting) / f"seed_{args.seed}" / args.split

    run_visual_comparison(
        VisualComparisonConfig(
            metadata_path=setting.metadata_path,
            split=args.split,
            layout_scale=setting.layout_scale,
            max_macro_steps=setting.max_macro_steps,
            iterations_per_step=setting.iterations_per_step,
            seed=args.seed,
            algorithm_name=setting.algorithm_name,
            state_name=setting.state_name,
            action_space_name=setting.action_space_name,
            reward_name=setting.reward_name,
            model_path=str(model_path),
            graph_indices=tuple(args.graph_indices),
            output_dir=str(out_dir),
            summary_csv_path=str(out_dir / f"{LABEL}_visual_comparison_summary.csv"),
            include_ppo=not args.no_ppo,
            label=LABEL,
        )
    )
    return EXIT_OK


# --------------------------------------------------------------------------- parser


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--seed", type=int, default=None,
        help="training seed of the model and evaluation seed, as in the thesis (default: first training seed in the config)",
    )
    parser.add_argument(
        "--model", type=_user_path, default=None,
        help="path to a PPO model .zip (default: <output_root>/models/fr_ppo_seed_<seed>.zip from the config)",
    )


def _add_evaluation_options(parser: argparse.ArgumentParser) -> None:
    _add_model_options(parser)
    parser.add_argument("--split", default="test_seen", help="dataset split to evaluate on (default: %(default)s)")
    parser.add_argument(
        "--episodes", type=int, default=None,
        help="number of episodes; graphs are taken in index order (default: evaluation_episodes in the config)",
    )
    parser.add_argument(
        "--output-dir", type=_user_path, default=None,
        help=f"folder for result CSVs (default: {POST_THESIS_ROOT.as_posix()}/<command>/<experiment>/)",
    )
    parser.add_argument("--no-save", action="store_true", help="print the results but write no files")


def build_parser() -> argparse.ArgumentParser:
    from utils.config_loader import DEFAULT_CONFIG_PATH

    parser = argparse.ArgumentParser(
        prog="frsarl",
        description="FR-SARL: reinforcement-learning parameter control for Fruchterman-Reingold layouts.",
        epilog="New results are written under outputs/post-thesis/. The thesis results in "
        "outputs/experiments/fr_sarl_v1/ are read-only.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config", type=_user_path, default=DEFAULT_CONFIG_PATH,
        help="experiment settings YAML (default: config/experiments/fr_sarl_v1.yaml)",
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="debug output with timestamps")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="only warnings and errors")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>", required=True)

    build = subparsers.add_parser("build-dataset", help="generate the graph dataset and metadata index")
    build.add_argument("--graph-dir", type=_user_path, default=None, help="folder for graph pickles (default: data/processed/graphs)")
    build.add_argument("--metadata", type=_user_path, default=None, help="metadata CSV to write (default: metadata_path in the config)")
    build.add_argument("--base-seed", type=int, default=2026, help="dataset generation seed (default: %(default)s, the thesis value)")
    build.add_argument("--overwrite", action="store_true", help="delete and rebuild an existing dataset")
    build.set_defaults(handler=cmd_build_dataset)

    train = subparsers.add_parser(
        "train", help="train one PPO agent (long-running: 100k timesteps take hours)",
        description="Train one PPO agent with the config's settings. This is a long-running job.",
    )
    train.add_argument("--seed", type=int, default=None, help="training seed (default: first training seed in the config)")
    train.add_argument("--timesteps", type=int, default=None, help="override total_timesteps from the config")
    train.add_argument(
        "--output", type=_user_path, default=None,
        help=f"model .zip to write (default: {POST_THESIS_ROOT.as_posix()}/models/{LABEL}_<experiment>_ppo_seed_<seed>.zip)",
    )
    train.add_argument("--overwrite", action="store_true", help="replace an existing model file")
    train.set_defaults(handler=cmd_train)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a trained PPO model on one split")
    _add_evaluation_options(evaluate)
    evaluate.set_defaults(handler=cmd_evaluate)

    compare = subparsers.add_parser("compare-baselines", help="compare PPO with fixed-action and random policies")
    _add_evaluation_options(compare)
    compare.add_argument(
        "--fixed-actions", nargs="+", default=["no_change", "large_decrease_k"], metavar="ACTION",
        help="fixed-action baselines to include (default: %(default)s)",
    )
    compare.set_defaults(handler=cmd_compare_baselines)

    visualize = subparsers.add_parser("visualize", help="draw layouts produced by each policy side by side")
    _add_model_options(visualize)
    visualize.add_argument("--split", default="val", help="dataset split (default: %(default)s)")
    visualize.add_argument("--graph-indices", type=int, nargs="+", default=[0, 1, 2], metavar="I", help="graph indices within the split (default: 0 1 2)")
    visualize.add_argument(
        "--output-dir", type=_user_path, default=None,
        help=f"folder for figures (default: {POST_THESIS_ROOT.as_posix()}/visualize/<experiment>/)",
    )
    visualize.add_argument("--no-ppo", action="store_true", help="draw only the baselines")
    visualize.set_defaults(handler=cmd_visualize)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from utils.config_loader import ConfigError
    from utils.logging import configure_logging
    from utils.paths import FrozenResultsError

    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(1 if args.verbose else -1 if args.quiet else 0)

    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except (CLIError, ConfigError, FrozenResultsError) as error:
        print(f"frsarl {args.command}: error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except FileNotFoundError as error:
        print(f"frsarl {args.command}: error: {error}", file=sys.stderr)
        return EXIT_FAILURE
    except KeyboardInterrupt:
        print(f"frsarl {args.command}: interrupted", file=sys.stderr)
        return 130
