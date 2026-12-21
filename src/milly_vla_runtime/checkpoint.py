from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from . import DUAL_POLICY_JOINT_NAMES, SINGLE_POLICY_JOINT_NAMES

REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)
_DUAL_FOUR_IMAGE_FEATURES = frozenset(
    f"observation.images.{role}" for role in ("top", "left_wrist", "right_wrist", "right_base")
)
EPISODE_START_PROFILE_FORMAT = "milly.pi05-episode-start-profile"
EPISODE_START_PROFILE_VERSION = 1
EPISODE_START_PROFILE_NAME = f"{EPISODE_START_PROFILE_FORMAT}.v{EPISODE_START_PROFILE_VERSION}"
EPISODE_START_POSITION_STATISTIC = "mean_all_episode_initial_observation_states_v1"
NORMALIZER_FILE = "policy_preprocessor_step_3_normalizer_processor.safetensors"
_EPISODE_START_PROFILE_KEYS = {
    "format",
    "version",
    "dataset_sha256",
    "dataset_fps",
    "episode_count",
    "frame_count",
    "statistic",
    "source_feature",
    "source_frame_index",
    "joint_names",
    "positions",
    "checkpoint_config_sha256",
    "normalizer_sha256",
}


class EpisodeStartProfileError(ValueError):
    """A Pi0.5 episode-start profile is malformed or bound to another checkpoint."""


@dataclass(frozen=True, slots=True)
class EpisodeStartProfile:
    """Validated Pi0.5 start position and its fail-closed deployment identity."""

    source: Path
    name: str
    source_sha256: str
    implementation_sha256: str
    dataset_sha256: str
    dataset_fps: int
    episode_count: int
    frame_count: int
    statistic: str
    source_feature: str
    source_frame_index: int
    joint_names: tuple[str, ...]
    positions: tuple[float, ...]
    checkpoint_config_sha256: str
    normalizer_sha256: str


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    path: Path
    policy_type: str
    state_dimension: int
    action_dimension: int
    image_features: tuple[str, ...]
    action_features: tuple[str, ...]
    image_height: int
    image_width: int
    vision_height: int
    vision_width: int
    chunk_size: int
    num_inference_steps: int
    dtype: str
    episode_start_position: tuple[float, ...] = ()
    episode_start_profile: EpisodeStartProfile | None = None


def inspect_checkpoint(
    path: str | Path,
    *,
    episode_start_profile: str | Path | None = None,
) -> CheckpointMetadata:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"checkpoint directory does not exist: {root}")
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise ValueError(f"checkpoint is missing required files: {missing}")
    config = _json_object(root / "config.json")
    policy_type = config.get("type")
    if policy_type != "pi05":
        raise ValueError(f"checkpoint policy type must be 'pi05', got {policy_type!r}")
    input_features = _object(config.get("input_features"), "config.input_features")
    output_features = _object(config.get("output_features"), "config.output_features")
    image_features = tuple(
        name for name in input_features if name.startswith("observation.images.")
    )
    if (
        set(input_features) != {"observation.state", *image_features}
        or not 1 <= len(image_features) <= 4
    ):
        raise ValueError(
            "checkpoint must have observation.state and one to three image inputs, "
            "or the exact four dual-arm camera inputs"
        )
    state_shape = _shape(input_features["observation.state"], "observation.state")
    image_shapes = tuple(_shape(input_features[name], name) for name in image_features)
    action_shape = _shape(output_features.get("action"), "action")
    if state_shape not in {(7,), (14,)} or action_shape != state_shape:
        raise ValueError(
            f"checkpoint must have matching 7D or 14D state/action, got "
            f"{state_shape}/{action_shape}"
        )
    if len(image_features) == 4 and (
        state_shape != (14,) or set(image_features) != _DUAL_FOUR_IMAGE_FEATURES
    ):
        raise ValueError(
            "four-camera checkpoints require 14D state/action and the exact camera roles "
            "top, left_wrist, right_wrist, right_base"
        )
    if any(shape != (3, 240, 320) for shape in image_shapes):
        shapes_by_feature = dict(zip(image_features, image_shapes, strict=True))
        raise ValueError(f"checkpoint images must all be (3, 240, 320), got {shapes_by_feature}")
    image_resolution = config.get("image_resolution")
    if image_resolution != [224, 224]:
        raise ValueError(
            f"checkpoint image_resolution must be [224, 224], got {image_resolution!r}"
        )
    names = config.get("action_feature_names")
    expected_names = SINGLE_POLICY_JOINT_NAMES if state_shape == (7,) else DUAL_POLICY_JOINT_NAMES
    if names != list(expected_names):
        raise ValueError(f"checkpoint action order is incompatible: {names!r}")
    if config.get("use_relative_actions") is not False:
        raise ValueError("checkpoint must output absolute actions")
    chunk_size = config.get("chunk_size")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("checkpoint chunk_size must be a positive integer")
    num_inference_steps = config.get("num_inference_steps")
    if (
        isinstance(num_inference_steps, bool)
        or not isinstance(num_inference_steps, int)
        or num_inference_steps <= 0
    ):
        raise ValueError("checkpoint num_inference_steps must be a positive integer")
    expected_normalization = {
        "VISUAL": "IDENTITY",
        "STATE": "QUANTILES",
        "ACTION": "QUANTILES",
    }
    if config.get("normalization_mapping") != expected_normalization:
        raise ValueError(
            "checkpoint normalization must be VISUAL=IDENTITY, STATE=QUANTILES, ACTION=QUANTILES"
        )
    if config.get("max_state_dim") != 32 or config.get("max_action_dim") != 32:
        raise ValueError("checkpoint PI0.5 padded state/action dimensions must both be 32")
    if config.get("empty_cameras") != 0:
        raise ValueError("checkpoint must use every configured camera")
    dtype = config.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        raise ValueError("checkpoint dtype is missing")
    _validate_processors(root)
    if (root / "model.safetensors").stat().st_size < 1_000_000:
        raise ValueError("model.safetensors is unexpectedly small")
    loaded_episode_start_profile = (
        None
        if episode_start_profile is None
        else _load_episode_start_profile(
            episode_start_profile,
            checkpoint=root,
            action_features=tuple(expected_names),
        )
    )
    return CheckpointMetadata(
        root,
        policy_type,
        state_shape[0],
        action_shape[0],
        image_features,
        tuple(expected_names),
        240,
        320,
        224,
        224,
        chunk_size,
        num_inference_steps,
        dtype,
        (() if loaded_episode_start_profile is None else loaded_episode_start_profile.positions),
        loaded_episode_start_profile,
    )


def load_episode_start_profile(
    profile_path: str | Path,
    *,
    checkpoint: str | Path,
) -> EpisodeStartProfile:
    """Load a profile only after validating its checkpoint and normalizer bindings."""

    metadata = inspect_checkpoint(checkpoint)
    return _load_episode_start_profile(
        profile_path,
        checkpoint=metadata.path,
        action_features=metadata.action_features,
    )


def _load_episode_start_profile(
    profile_path: str | Path,
    *,
    checkpoint: Path,
    action_features: tuple[str, ...],
) -> EpisodeStartProfile:
    path = Path(profile_path).expanduser().resolve()
    if not path.is_file():
        raise EpisodeStartProfileError(f"episode-start profile does not exist: {path}")
    record = _strict_json_object(path)
    if set(record) != _EPISODE_START_PROFILE_KEYS:
        missing = sorted(_EPISODE_START_PROFILE_KEYS - record.keys())
        extra = sorted(record.keys() - _EPISODE_START_PROFILE_KEYS)
        raise EpisodeStartProfileError(
            "episode-start profile must contain the exact contract fields; "
            f"missing={missing}, extra={extra}"
        )
    if record["format"] != EPISODE_START_PROFILE_FORMAT:
        raise EpisodeStartProfileError("episode-start profile format is unsupported")
    if type(record["version"]) is not int or record["version"] != EPISODE_START_PROFILE_VERSION:
        raise EpisodeStartProfileError("episode-start profile version is unsupported")

    for field in ("dataset_sha256", "checkpoint_config_sha256", "normalizer_sha256"):
        if not _is_sha256(record[field]):
            raise EpisodeStartProfileError(f"episode-start profile {field} must be a SHA-256")
    for field in ("dataset_fps", "episode_count", "frame_count"):
        if type(record[field]) is not int or record[field] <= 0:
            raise EpisodeStartProfileError(
                f"episode-start profile {field} must be a positive integer"
            )
    if record["frame_count"] < record["episode_count"]:
        raise EpisodeStartProfileError(
            "episode-start profile frame_count cannot be smaller than episode_count"
        )
    if record["statistic"] != EPISODE_START_POSITION_STATISTIC:
        raise EpisodeStartProfileError("episode-start profile statistic is unsupported")
    if record["source_feature"] != "observation.state" or record["source_frame_index"] != 0:
        raise EpisodeStartProfileError(
            "episode-start profile must use frame zero of observation.state"
        )

    joint_names = record["joint_names"]
    if not isinstance(joint_names, list) or tuple(joint_names) != tuple(DUAL_POLICY_JOINT_NAMES):
        raise EpisodeStartProfileError("episode-start profile joint order is incompatible")
    if tuple(joint_names) != action_features:
        raise EpisodeStartProfileError(
            "episode-start profile joint order does not match the checkpoint"
        )
    positions = record["positions"]
    if not isinstance(positions, list) or len(positions) != len(joint_names):
        raise EpisodeStartProfileError("episode-start profile positions must contain 14 values")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in positions
    ):
        raise EpisodeStartProfileError("episode-start profile positions must be finite numbers")

    identities = {
        "checkpoint_config_sha256": _sha256(checkpoint / "config.json"),
        "normalizer_sha256": _sha256(checkpoint / NORMALIZER_FILE),
    }
    for field, actual in identities.items():
        if record[field] != actual:
            raise EpisodeStartProfileError(
                f"episode-start profile {field} does not match the checkpoint"
            )
    return EpisodeStartProfile(
        source=path,
        name=EPISODE_START_PROFILE_NAME,
        source_sha256=_sha256(path),
        # The exact profile hash binds both checkpoint hashes; the normalizer is the
        # policy-side implementation of its state/action coordinate contract.
        implementation_sha256=record["normalizer_sha256"],
        dataset_sha256=record["dataset_sha256"],
        dataset_fps=record["dataset_fps"],
        episode_count=record["episode_count"],
        frame_count=record["frame_count"],
        statistic=record["statistic"],
        source_feature=record["source_feature"],
        source_frame_index=record["source_frame_index"],
        joint_names=tuple(joint_names),
        positions=tuple(float(value) for value in positions),
        checkpoint_config_sha256=record["checkpoint_config_sha256"],
        normalizer_sha256=record["normalizer_sha256"],
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _strict_json_object(path: Path) -> dict[str, Any]:
    def object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise EpisodeStartProfileError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise EpisodeStartProfileError(f"non-standard JSON constant {value!r}")

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=object_without_duplicates,
            parse_constant=reject_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EpisodeStartProfileError(f"failed to read episode-start profile: {error}") from error
    try:
        return _object(value, "episode-start profile")
    except ValueError as error:
        raise EpisodeStartProfileError(str(error)) from error


def _validate_processors(root: Path) -> None:
    preprocessor = _json_object(root / "policy_preprocessor.json")
    postprocessor = _json_object(root / "policy_postprocessor.json")
    pre_names = [step.get("registry_name") for step in _steps(preprocessor, "preprocessor")]
    post_names = [step.get("registry_name") for step in _steps(postprocessor, "postprocessor")]
    if "normalizer_processor" not in pre_names:
        raise ValueError("checkpoint preprocessor has no normalizer")
    if "tokenizer_processor" not in pre_names:
        raise ValueError("checkpoint preprocessor has no task tokenizer")
    if "unnormalizer_processor" not in post_names:
        raise ValueError("checkpoint postprocessor has no action unnormalizer")


def _steps(value: dict[str, Any], name: str) -> list[dict[str, Any]]:
    steps = value.get("steps")
    if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
        raise ValueError(f"checkpoint {name} steps are invalid")
    return cast(list[dict[str, Any]], steps)


def _shape(value: object, name: str) -> tuple[int, ...]:
    feature = _object(value, name)
    shape = feature.get("shape")
    if not isinstance(shape, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) and item > 0 for item in shape
    ):
        raise ValueError(f"checkpoint {name} shape is invalid")
    return tuple(shape)


def _json_object(path: Path) -> dict[str, Any]:
    return _object(json.loads(path.read_text(encoding="utf-8")), path.name)


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Milly π0.5 checkpoint")
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--episode-start-profile",
        type=Path,
        help="optional dataset-derived episode-start position profile",
    )
    args = parser.parse_args()
    metadata = inspect_checkpoint(
        args.checkpoint,
        episode_start_profile=args.episode_start_profile,
    )
    print(
        f"valid {metadata.policy_type} checkpoint: {metadata.path}\n"
        f"state={metadata.state_dimension} action={metadata.action_dimension} "
        f"views={','.join(metadata.image_features)} "
        f"image_feature={metadata.image_width}x{metadata.image_height} "
        f"vision={metadata.vision_width}x{metadata.vision_height} "
        f"chunk={metadata.chunk_size} denoise_steps={metadata.num_inference_steps} "
        f"dtype={metadata.dtype}"
    )
