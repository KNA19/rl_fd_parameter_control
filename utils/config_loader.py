"""Load and validate experiment configuration files (YAML).

A config file lists every field of :class:`experiments.fr_experiment_settings.FRExperimentSetting`.
:func:`load_experiment_config` checks it and returns that dataclass, so the rest of the code
keeps using the same object the thesis experiment used.

Checks, all reported together with the file name and key:
- the file is a YAML mapping; no unknown keys, no missing keys;
- types: ``int`` fields take whole numbers (not ``true``/``false``), ``float`` fields take
  numbers, ``str`` fields take text, list fields take lists of the right item type;
- ranges: positive step counts and learning rate, ``0 < gamma <= 1``,
  ``0 <= gae_lambda <= 1``, ``batch_size <= n_steps``, unique seeds and action names,
  split names that exist in the dataset definition.

:func:`check_names_against_registries` additionally builds one environment to confirm that
the algorithm, state, action-space and reward names and every fixed action exist. It needs
the dataset, so commands call it after the dataset is known to be present.

Plain dataclasses are used instead of Pydantic: no extra dependency, the settings are small
and flat, and the result is the existing frozen dataclass rather than a second model of it.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

import yaml

from experiments.fr_experiment_settings import FRExperimentSetting
from graph_data.splits import default_split_specs
from utils.paths import PROJECT_ROOT, resolve_path

DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "experiments" / "fr_sarl_v1.yaml"


class ConfigError(ValueError):
    """A configuration file is missing, malformed or has invalid values."""


_INT_FIELDS = {"max_macro_steps", "iterations_per_step", "total_timesteps", "n_steps",
               "batch_size", "n_epochs", "evaluation_episodes"}
_FLOAT_FIELDS = {"layout_scale", "learning_rate", "gamma", "gae_lambda", "clip_range",
                 "ent_coef", "vf_coef"}
_STR_FIELDS = {"experiment_name", "metadata_path", "algorithm_name", "state_name",
               "action_space_name", "reward_name", "output_root"}
_INT_LIST_FIELDS = {"training_seeds"}
_STR_LIST_FIELDS = {"evaluation_splits", "fixed_action_names", "highlighted_baselines"}

_FIELD_NAMES = [field.name for field in dataclasses.fields(FRExperimentSetting)]
assert set(_FIELD_NAMES) == (_INT_FIELDS | _FLOAT_FIELDS | _STR_FIELDS | _INT_LIST_FIELDS
                             | _STR_LIST_FIELDS), "config_loader is out of sync with FRExperimentSetting"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _convert(key: str, value: Any, errors: list[str]) -> Any:
    """Type-check one value and convert it to the dataclass field type."""
    if key in _INT_FIELDS:
        if not _is_int(value):
            errors.append(f"'{key}' must be a whole number, got {value!r}")
        return value
    if key in _FLOAT_FIELDS:
        if not _is_number(value):
            hint = " (write floats with a decimal point, e.g. 0.0003 instead of 3e-4)" if isinstance(value, str) else ""
            errors.append(f"'{key}' must be a number, got {value!r}{hint}")
            return value
        return float(value)
    if key in _STR_FIELDS:
        if not isinstance(value, str) or not value.strip():
            errors.append(f"'{key}' must be non-empty text, got {value!r}")
        return value
    item_check, item_kind = (_is_int, "whole numbers") if key in _INT_LIST_FIELDS else (
        lambda v: isinstance(v, str) and bool(v.strip()), "non-empty text")
    if not isinstance(value, list) or not value:
        errors.append(f"'{key}' must be a non-empty list of {item_kind}, got {value!r}")
        return value
    bad = [item for item in value if not item_check(item)]
    if bad:
        errors.append(f"'{key}' must contain only {item_kind}; invalid entries: {bad!r}")
    duplicates = sorted({str(item) for item in value if value.count(item) > 1})
    if duplicates:
        errors.append(f"'{key}' has duplicate entries: {duplicates}")
    return tuple(value)


def _check_ranges(values: dict[str, Any], errors: list[str]) -> None:
    def positive(key: str) -> None:
        if _is_number(values.get(key)) and not values[key] > 0:
            errors.append(f"'{key}' must be greater than 0, got {values[key]!r}")

    for key in ("max_macro_steps", "iterations_per_step", "total_timesteps", "n_steps", "batch_size",
                "n_epochs", "evaluation_episodes", "layout_scale", "learning_rate", "clip_range"):
        positive(key)
    for key in ("ent_coef", "vf_coef"):
        if _is_number(values.get(key)) and values[key] < 0:
            errors.append(f"'{key}' must be 0 or more, got {values[key]!r}")
    gamma = values.get("gamma")
    if _is_number(gamma) and not 0 < gamma <= 1:
        errors.append(f"'gamma' must be in (0, 1], got {gamma!r}")
    gae_lambda = values.get("gae_lambda")
    if _is_number(gae_lambda) and not 0 <= gae_lambda <= 1:
        errors.append(f"'gae_lambda' must be in [0, 1], got {gae_lambda!r}")
    if _is_int(values.get("batch_size")) and _is_int(values.get("n_steps")) and values["batch_size"] > values["n_steps"]:
        errors.append(f"'batch_size' ({values['batch_size']}) must not exceed 'n_steps' ({values['n_steps']})")
    seeds = values.get("training_seeds")
    if isinstance(seeds, tuple) and any(_is_int(seed) and seed < 0 for seed in seeds):
        errors.append(f"'training_seeds' must be 0 or more, got {list(seeds)}")
    splits = values.get("evaluation_splits")
    if isinstance(splits, tuple):
        known = [spec.split_name for spec in default_split_specs()]
        unknown = [split for split in splits if split not in known]
        if unknown:
            errors.append(f"'evaluation_splits' has unknown split(s) {unknown}; known splits: {known}")


def load_experiment_config(path: str | os.PathLike[str] = DEFAULT_CONFIG_PATH) -> FRExperimentSetting:
    """Read, validate and return an experiment configuration. Raises :class:`ConfigError`."""
    config_path = resolve_path(path)
    label = config_path.name
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{label}: not valid YAML: {error}") from error

    if not isinstance(data, dict):
        raise ConfigError(f"{label}: expected a mapping of settings (key: value), got {type(data).__name__}")

    errors: list[str] = []
    unknown = sorted(str(key) for key in data if key not in _FIELD_NAMES)
    if unknown:
        errors.append(f"unknown key(s) {unknown}; allowed keys: {_FIELD_NAMES}")
    missing = [key for key in _FIELD_NAMES if key not in data]
    if missing:
        errors.append(f"missing key(s) {missing}")

    values = {key: _convert(key, data[key], errors) for key in _FIELD_NAMES if key in data}
    _check_ranges(values, errors)

    if errors:
        details = "\n".join(f"  - {message}" for message in errors)
        raise ConfigError(f"{label}: {len(errors)} problem(s) in {config_path}:\n{details}")

    return FRExperimentSetting(**values)


def check_names_against_registries(setting: FRExperimentSetting, label: str = "config") -> None:
    """Build one environment to confirm that every component and fixed-action name exists.

    Raises :class:`ConfigError`. Needs the dataset metadata and graphs on disk.
    """
    from envs import FDParamControlEnvConfig, create_env  # heavy imports, only when needed

    split = setting.evaluation_splits[0]
    try:
        env = create_env(
            config=FDParamControlEnvConfig(
                metadata_path=setting.metadata_path,
                split=split,
                layout_scale=setting.layout_scale,
                max_macro_steps=setting.max_macro_steps,
                iterations_per_step=setting.iterations_per_step,
                seed=setting.training_seeds[0],
                state_name=setting.state_name,
                action_space_name=setting.action_space_name,
                reward_name=setting.reward_name,
            ),
            algorithm_name=setting.algorithm_name,
        )
        env.reset(seed=setting.training_seeds[0], options={"graph_index": 0})
    except FileNotFoundError as error:
        raise ConfigError(f"{label}: {error}") from error
    except ValueError as error:
        raise ConfigError(f"{label}: {error}") from error

    assert env.parameter_action_space is not None
    available = list(env.parameter_action_space.action_names)
    unknown = [name for name in setting.fixed_action_names if name not in available]
    if unknown:
        raise ConfigError(f"{label}: unknown fixed action(s) {unknown}; available actions: {available}")
    env.close()
