from __future__ import annotations

import logging
import math
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .action_chunk import PolicyActionChunk
from .checkpoint import CheckpointMetadata, inspect_checkpoint

LOGGER = logging.getLogger(__name__)
_PADDED_ACTION_DIMENSION = 32


class FlashRtPi05Policy:
    """Milly PI0.5 adapter for the pinned FlashRT RTX torch frontend.

    FlashRT accelerates the model forward pass. The captured denoising loop
    reproduces the effective RTC correction in the pinned LeRobot version:
    its denoiser is detached before autograd, so the correction uses an
    identity Jacobian. Robot-side response-time skipping remains unchanged.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cuda",
        actions_per_chunk: int = 50,
        use_fp8: bool = True,
        num_inference_steps: int | None = None,
        tokenizer_path: str | Path | None = None,
        preserve_image_aspect_ratio: bool = False,
        rtc_execution_horizon: int = 6,
        rtc_max_guidance_weight: float = 3.0,
        rtc_prefix_attention_schedule: str = "EXP",
        episode_start_profile: str | Path | None = None,
        frontend_factory: Callable[..., Any] | None = None,
    ):
        self.metadata: CheckpointMetadata = inspect_checkpoint(
            checkpoint,
            episode_start_profile=episode_start_profile,
        )
        self.deployment_identity = self.metadata.episode_start_profile
        if num_inference_steps is not None:
            if isinstance(num_inference_steps, bool) or num_inference_steps <= 0:
                raise ValueError("num_inference_steps must be positive")
            self.metadata = replace(self.metadata, num_inference_steps=num_inference_steps)
        self._model_image_size = (self.metadata.vision_height, self.metadata.vision_width)
        self.preserve_image_aspect_ratio = preserve_image_aspect_ratio
        if preserve_image_aspect_ratio:
            self.metadata = replace(
                self.metadata,
                vision_height=self.metadata.image_height,
                vision_width=self.metadata.image_width,
            )
        self.tokenizer_path = Path(tokenizer_path).resolve() if tokenizer_path else None
        if device != "cuda":
            raise ValueError(
                "FlashRT uses the CUDA_VISIBLE_DEVICES-selected GPU and requires --device cuda"
            )
        if not 1 <= actions_per_chunk <= self.metadata.chunk_size:
            raise ValueError(f"actions_per_chunk must be in 1..={self.metadata.chunk_size}")
        self.actions_per_chunk = actions_per_chunk
        self.use_fp8 = use_fp8
        if not 1 <= rtc_execution_horizon <= self.metadata.chunk_size:
            raise ValueError(f"RTC execution horizon must be in 1..={self.metadata.chunk_size}")
        if rtc_max_guidance_weight <= 0 or not math.isfinite(rtc_max_guidance_weight):
            raise ValueError("RTC max guidance weight must be finite and positive")
        schedule = rtc_prefix_attention_schedule.upper()
        if schedule not in {"ZEROS", "ONES", "LINEAR", "EXP"}:
            raise ValueError(f"unknown RTC prefix attention schedule {schedule!r}")
        self.rtc_execution_horizon = rtc_execution_horizon
        self.rtc_max_guidance_weight = rtc_max_guidance_weight
        self.rtc_prefix_attention_schedule = schedule
        self._frontend_factory = frontend_factory
        self._frontend: Any | None = None
        self._lock = threading.Lock()
        self._state_q01: NDArray[np.float32] | None = None
        self._state_q99: NDArray[np.float32] | None = None
        self._action_q01: NDArray[np.float32] | None = None
        self._action_q99: NDArray[np.float32] | None = None

    def load(self) -> None:
        if self._frontend is not None:
            return
        if self.tokenizer_path is not None:
            if not self.tokenizer_path.is_file():
                raise ValueError("FlashRT offline SentencePiece tokenizer is missing")
            os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(self.tokenizer_path)
        factory = self._frontend_factory
        if factory is None:
            try:
                from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
            except ImportError as error:
                raise RuntimeError(
                    "FlashRT is unavailable; check the FlashRT source directory "
                    "and build the CUDA extensions (SDK environment: "
                    "scripts/build_flashrt_inference.sh)"
                ) from error
            factory = Pi05TorchFrontendRtx
        try:
            frontend = factory(
                self.metadata.path,
                num_views=len(self.metadata.image_features),
                chunk_size=self.metadata.chunk_size,
                num_steps=self.metadata.num_inference_steps,
                cache_frames=1,
                use_fp8=self.use_fp8,
                # The KN descriptor is rejected by this deployment's cuBLASLt
                # 12.9 runtime on SM120. FlashRT's NK/transpose path is valid
                # on the same GPU and avoids mixing CUDA runtime major versions.
                fp8_layout="nk",
                state_prompt_mode="fixed",
                rtc_identity_guidance=True,
            )
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "FlashRT failed to load; build the pinned CUDA extensions with "
                "scripts/build_flashrt_inference.sh in the SDK inference environment"
            ) from error
        norm_stats = getattr(frontend, "norm_stats", None)
        if not isinstance(norm_stats, dict):
            raise RuntimeError("FlashRT did not load checkpoint normalization statistics")
        self._state_q01, self._state_q99 = _quantiles(
            norm_stats, "state", self.metadata.state_dimension
        )
        self._action_q01, self._action_q99 = _quantiles(
            norm_stats, "actions", self.metadata.action_dimension
        )
        self._frontend = frontend
        precision = "FP8" if self.use_fp8 else "BF16"
        LOGGER.warning(
            "FlashRT %s engine selected with pinned-LeRobot identity-Jacobian RTC: "
            "horizon=%d max_guidance=%.1f schedule=%s",
            precision,
            self.rtc_execution_horizon,
            self.rtc_max_guidance_weight,
            self.rtc_prefix_attention_schedule,
        )

    def infer(
        self,
        state: NDArray[np.float32],
        images: Mapping[str, NDArray[np.uint8]] | NDArray[np.uint8],
        task: str,
        *,
        inference_delay_steps: int = 0,
        previous_chunk_left_over: NDArray[np.float32] | None = None,
    ) -> PolicyActionChunk:
        frontend = self._frontend
        if frontend is None:
            raise RuntimeError("policy is not loaded")
        validated_images = _validate_inputs(self.metadata, state, images, task)
        prepared_images: Mapping[str, NDArray[Any]] = validated_images
        if self.preserve_image_aspect_ratio:
            prepared_images = _resize_images_with_pad(validated_images, self._model_image_size)
        if inference_delay_steps < 0:
            raise ValueError("inference_delay_steps must be non-negative")
        if previous_chunk_left_over is not None and (
            previous_chunk_left_over.ndim != 2
            or previous_chunk_left_over.shape[1] != self.metadata.action_dimension
            or previous_chunk_left_over.shape[0] > self.metadata.chunk_size
            or not np.isfinite(previous_chunk_left_over).all()
        ):
            raise ValueError(
                "previous_chunk_left_over must have the checkpoint action width and fit the chunk"
            )
        if (
            previous_chunk_left_over is not None
            and self.rtc_execution_horizon <= inference_delay_steps
        ):
            LOGGER.warning(
                "RTC guidance has no surviving rows after latency trimming: "
                "inference_delay_steps=%d rtc_execution_horizon=%d; the previous action "
                "chunk cannot guide this response",
                inference_delay_steps,
                self.rtc_execution_horizon,
            )
        assert self._state_q01 is not None and self._state_q99 is not None
        assert self._action_q01 is not None and self._action_q99 is not None
        normalized_state = _normalize_quantiles(state, self._state_q01, self._state_q99)
        observation = {"images": [prepared_images[name] for name in self.metadata.image_features]}
        with self._lock:
            frontend.set_prompt(task, state=normalized_state)
            previous, prefix_weights = _rtc_guidance_inputs(
                previous_chunk_left_over,
                chunk_size=self.metadata.chunk_size,
                action_dimension=self.metadata.action_dimension,
                padded_action_dimension=_PADDED_ACTION_DIMENSION,
                inference_delay_steps=inference_delay_steps,
                execution_horizon=self.rtc_execution_horizon,
                schedule=self.rtc_prefix_attention_schedule,
            )
            frontend.set_rtc_identity_guidance_inputs(
                previous,
                prefix_weights,
                self.rtc_max_guidance_weight,
            )
            if not bool(getattr(frontend, "calibrated", False)):
                frontend.calibrate_with_real_data([observation])
            output = frontend.infer(observation)
            raw_buffer = getattr(frontend, "_noise_out", None)
            if raw_buffer is None:
                raise RuntimeError(
                    "pinned FlashRT frontend no longer exposes its raw action buffer"
                )
            raw_padded = raw_buffer.float().cpu().numpy()
        if not isinstance(output, dict) or "actions" not in output:
            raise RuntimeError("FlashRT returned an invalid action payload")
        expected_padded_shape = (self.metadata.chunk_size, _PADDED_ACTION_DIMENSION)
        if raw_padded.shape != expected_padded_shape:
            raise RuntimeError(
                f"FlashRT returned raw shape {raw_padded.shape}, expected {expected_padded_shape}"
            )
        original = np.asarray(
            raw_padded[: self.actions_per_chunk, : self.metadata.action_dimension],
            dtype=np.float32,
        )
        actions = _unnormalize_quantiles(original, self._action_q01, self._action_q99)
        expected_shape = (self.actions_per_chunk, self.metadata.action_dimension)
        if original.shape != expected_shape or actions.shape != expected_shape:
            raise RuntimeError(
                f"FlashRT returned incompatible raw/processed shapes "
                f"{original.shape}/{actions.shape}"
            )
        if not np.isfinite(original).all() or not np.isfinite(actions).all():
            raise RuntimeError("FlashRT returned non-finite actions")
        return PolicyActionChunk(original, actions)


def _resize_images_with_pad(
    images: Mapping[str, NDArray[np.uint8]], size: tuple[int, int]
) -> dict[str, NDArray[np.float32]]:
    """Match pinned LeRobot resize_with_pad_torch without uint8 requantization.

    The native FlashRT frontend accepts RGB arrays and applies /127.5-1.
    Float RGB values preserve the training-time bilinear samples and black pad.
    Existing RTP callers continue to provide their already-prepared 224px images.
    """
    import torch
    import torch.nn.functional as functional

    height, width = size
    result = {}
    for name, image in images.items():
        value = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        if tuple(image.shape[:2]) != size:
            ratio = max(image.shape[1] / width, image.shape[0] / height)
            resized_h, resized_w = int(image.shape[0] / ratio), int(image.shape[1] / ratio)
            value = functional.interpolate(
                value, size=(resized_h, resized_w), mode="bilinear", align_corners=False
            ).clamp(0.0, 1.0)
            pad_h, pad_w = height - resized_h, width - resized_w
            value = functional.pad(
                value, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
            )
        result[name] = np.asarray(
            value.squeeze(0).permute(1, 2, 0).numpy() * 255.0, dtype=np.float32
        )
    return result


def _rtc_guidance_inputs(
    previous_chunk_left_over: NDArray[np.float32] | None,
    *,
    chunk_size: int,
    action_dimension: int,
    padded_action_dimension: int,
    inference_delay_steps: int,
    execution_horizon: int,
    schedule: str,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    previous = np.zeros((chunk_size, padded_action_dimension), dtype=np.float32)
    if previous_chunk_left_over is None:
        return previous, np.zeros(chunk_size, dtype=np.float32)

    previous_rows = previous_chunk_left_over.shape[0]
    previous[:previous_rows, :action_dimension] = previous_chunk_left_over
    effective_horizon = min(execution_horizon, previous_rows)
    weights = _rtc_prefix_weights(
        inference_delay_steps,
        effective_horizon,
        chunk_size,
        schedule,
    )
    return previous, weights


def _rtc_prefix_weights(
    start: int,
    end: int,
    total: int,
    schedule: str,
) -> NDArray[np.float32]:
    """Match ``lerobot.policies.rtc.RTCProcessor.get_prefix_weights``."""
    if start < 0 or end < 0 or total <= 0 or end > total:
        raise ValueError("RTC prefix weight bounds are invalid")
    start = min(start, end)
    schedule = schedule.upper()
    if schedule == "ZEROS":
        weights = np.zeros(total, dtype=np.float32)
        weights[:start] = 1.0
        return weights
    if schedule == "ONES":
        weights = np.ones(total, dtype=np.float32)
        weights[end:] = 0.0
        return weights
    if schedule not in {"LINEAR", "EXP"}:
        raise ValueError(f"unknown RTC prefix attention schedule {schedule!r}")

    count = end - start
    if count > 0:
        middle = np.linspace(1.0, 0.0, count + 2, dtype=np.float32)[1:-1]
        if schedule == "EXP":
            middle = middle * np.expm1(middle) / np.float32(math.e - 1.0)
    else:
        middle = np.empty(0, dtype=np.float32)
    return np.concatenate(
        (
            np.ones(start, dtype=np.float32),
            middle.astype(np.float32, copy=False),
            np.zeros(total - end, dtype=np.float32),
        )
    )


def _quantiles(
    norm_stats: dict[str, Any], feature: str, dimension: int
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    block = norm_stats.get(feature)
    if not isinstance(block, dict):
        raise RuntimeError(f"FlashRT normalization statistics are missing {feature!r}")
    q01 = np.asarray(block.get("q01"), dtype=np.float32)
    q99 = np.asarray(block.get("q99"), dtype=np.float32)
    if q01.shape != (dimension,) or q99.shape != (dimension,):
        raise RuntimeError(
            f"FlashRT {feature} quantiles must both have shape ({dimension},), "
            f"got {q01.shape}/{q99.shape}"
        )
    if not np.isfinite(q01).all() or not np.isfinite(q99).all() or np.any(q99 <= q01):
        raise RuntimeError(f"FlashRT {feature} quantiles are invalid")
    return q01, q99


def _normalize_quantiles(
    values: NDArray[np.float32],
    q01: NDArray[np.float32],
    q99: NDArray[np.float32],
) -> NDArray[np.float32]:
    return np.asarray(2.0 * (values - q01) / (q99 - q01) - 1.0, dtype=np.float32)


def _unnormalize_quantiles(
    values: NDArray[np.float32],
    q01: NDArray[np.float32],
    q99: NDArray[np.float32],
) -> NDArray[np.float32]:
    # Match LeRobot exactly: unlike FlashRT's generic LIBERO helper, do not
    # clip normalized outputs to [-1, 1] before applying Milly's quantiles.
    return np.asarray((values + 1.0) * (q99 - q01) / 2.0 + q01, dtype=np.float32)


def _validate_inputs(
    metadata: CheckpointMetadata,
    state: NDArray[np.float32],
    images: Mapping[str, NDArray[np.uint8]] | NDArray[np.uint8],
    task: str,
) -> Mapping[str, NDArray[np.uint8]]:
    if state.shape != (metadata.state_dimension,) or not np.isfinite(state).all():
        raise ValueError(
            f"state must be a finite float32 vector with shape ({metadata.state_dimension},)"
        )
    expected_image = (metadata.vision_height, metadata.vision_width, 3)
    if isinstance(images, np.ndarray):
        if len(metadata.image_features) != 1:
            raise ValueError("a raw image is valid only for a one-view checkpoint")
        images = {metadata.image_features[0]: images}
    if tuple(images) != metadata.image_features:
        raise ValueError(
            f"image features must be ordered as {metadata.image_features}, got {tuple(images)}"
        )
    for name, image in images.items():
        if image.shape != expected_image or image.dtype != np.uint8:
            raise ValueError(f"{name} must be uint8 with shape {expected_image}")
    if not task.strip():
        raise ValueError("task must be non-empty")
    return images
