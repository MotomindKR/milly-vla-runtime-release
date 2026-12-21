from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class MergeResult:
    requested_delay_steps: int
    applied_delay_steps: int
    actions_consumed_during_inference: int
    remaining_actions: int
    applied_transition_steps: int = 0
    raw_aligned_seam_rms: float | None = None
    raw_aligned_seam_max: float | None = None
    post_blend_first_step_delta_rms: float | None = None
    post_blend_first_step_delta_max: float | None = None


class QueueAlignmentError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class QueueSnapshot:
    monotonic_ns: int
    generation: int
    action_index: int
    remaining_actions: int
    execution_step: int
    original_actions: NDArray[np.float32] | None


class RtcActionQueue:
    """NumPy RTC queue with optional transitions between aligned physical plans."""

    def __init__(
        self,
        *,
        action_dimension: int = 7,
        history_capacity: int = 256,
        transition_steps: int = 0,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if action_dimension <= 0 or history_capacity <= 1:
            raise ValueError(
                "RTC action dimension must be positive and history capacity must exceed one"
            )
        if isinstance(transition_steps, bool) or not isinstance(transition_steps, int):
            raise TypeError("RTC transition steps must be an integer")
        if transition_steps < 0:
            raise ValueError("RTC transition steps must be non-negative")
        self.action_dimension = action_dimension
        self.transition_steps = transition_steps
        self._lock = threading.Lock()
        self._clock = clock
        self._original: NDArray[np.float32] | None = None
        self._processed: NDArray[np.float32] | None = None
        self._index = 0
        self._generation = 0
        self._execution_step = 0
        self._history: deque[QueueSnapshot] = deque(maxlen=history_capacity)
        self._record_unlocked(self._timestamp_unlocked())

    def empty(self) -> bool:
        with self._lock:
            return self._qsize_unlocked() == 0

    def snapshot(self) -> QueueSnapshot:
        with self._lock:
            return _copy_snapshot(self._history[-1])

    def snapshot_at(self, monotonic_ns: int) -> QueueSnapshot:
        """Return the queue state in effect at a camera capture timestamp."""
        if monotonic_ns <= 0:
            raise ValueError("queue capture timestamp must be positive")
        with self._lock:
            for snapshot in reversed(self._history):
                if snapshot.monotonic_ns <= monotonic_ns:
                    return _copy_snapshot(snapshot)
            oldest = self._history[0].monotonic_ns
            raise QueueAlignmentError(
                f"camera timestamp predates RTC queue history by {oldest - monotonic_ns} ns"
            )

    def get(self) -> NDArray[np.float32] | None:
        with self._lock:
            if self._processed is None or self._index >= len(self._processed):
                return None
            monotonic_ns = self._timestamp_unlocked()
            action = np.asarray(self._processed[self._index], dtype=np.float32).copy()
            self._index += 1
            self._execution_step += 1
            self._record_unlocked(monotonic_ns)
            return action

    def merge(
        self,
        original_actions: NDArray[np.float32],
        processed_actions: NDArray[np.float32],
        real_delay_steps: int,
        action_index_before_inference: int,
    ) -> MergeResult:
        """Latency-trim and install a chunk, optionally blending aligned targets.

        ``processed_actions`` must contain executable absolute physical targets. When
        transitions are enabled, its latency-trimmed prefix is blended with the old
        queue at the current execution index. The unprocessed/original chunk is never
        blended because it is protocol context for future policy observations.
        """
        original = _action_chunk(original_actions, "original_actions", self.action_dimension)
        processed = _action_chunk(processed_actions, "processed_actions", self.action_dimension)
        if original.shape != processed.shape:
            raise ValueError("original and processed action chunks must have equal shapes")
        if real_delay_steps < 0 or action_index_before_inference < 0:
            raise ValueError("RTC delay and action index must be non-negative")
        with self._lock:
            monotonic_ns = self._timestamp_unlocked()
            consumed = max(0, self._index - action_index_before_inference)
            delay = min(real_delay_steps, len(original), len(processed))
            next_original = original[delay:].copy()
            next_processed = processed[delay:].copy()
            transition = 0
            raw_seam_rms: float | None = None
            raw_seam_max: float | None = None
            post_blend_delta_rms: float | None = None
            post_blend_delta_max: float | None = None
            aligned_overlap = (
                self._processed is not None
                and self._index < len(self._processed)
                and len(next_processed) > 0
                and self._index >= action_index_before_inference
                and consumed == real_delay_steps
            )
            if aligned_overlap:
                assert self._processed is not None
                previous_processed = self._processed[self._index :]
                raw_seam_rms, raw_seam_max = _delta_metrics(
                    next_processed[0], previous_processed[0]
                )
                if self.transition_steps > 0:
                    transition = min(self.transition_steps, len(next_processed))
                    previous_transition = np.empty_like(next_processed[:transition])
                    previous_available = min(len(previous_processed), transition)
                    previous_transition[:previous_available] = previous_processed[
                        :previous_available
                    ]
                    if previous_available < transition:
                        # A stochastic policy can replan after nearly exhausting the
                        # old chunk. Holding its final target supplies a safe reference
                        # for the complete crossfade without resurrecting old motion.
                        previous_transition[previous_available:] = previous_processed[-1]
                    weights = (
                        np.arange(1, transition + 1, dtype=np.float32) / np.float32(transition + 1)
                    )[:, None]
                    next_processed[:transition] = (
                        previous_transition * (1.0 - weights)
                        + next_processed[:transition] * weights
                    )
                post_blend_delta_rms, post_blend_delta_max = _delta_metrics(
                    next_processed[0], previous_processed[0]
                )
            self._original = next_original
            self._processed = next_processed
            self._index = 0
            self._generation += 1
            self._record_unlocked(monotonic_ns)
            return MergeResult(
                requested_delay_steps=real_delay_steps,
                applied_delay_steps=delay,
                actions_consumed_during_inference=consumed,
                remaining_actions=self._qsize_unlocked(),
                applied_transition_steps=transition,
                raw_aligned_seam_rms=raw_seam_rms,
                raw_aligned_seam_max=raw_seam_max,
                post_blend_first_step_delta_rms=post_blend_delta_rms,
                post_blend_first_step_delta_max=post_blend_delta_max,
            )

    def reset_empty(self) -> QueueSnapshot:
        """Invalidate the current generation and expose a fresh empty one."""
        with self._lock:
            monotonic_ns = self._timestamp_unlocked()
            self._original = None
            self._processed = None
            self._index = 0
            self._generation += 1
            self._record_unlocked(monotonic_ns)
            return _copy_snapshot(self._history[-1])

    def _record_unlocked(self, monotonic_ns: int) -> None:
        original = None if self._original is None else self._original[self._index :].copy()
        self._history.append(
            QueueSnapshot(
                monotonic_ns,
                self._generation,
                self._index,
                self._qsize_unlocked(),
                self._execution_step,
                original,
            )
        )

    def _timestamp_unlocked(self) -> int:
        monotonic_ns = self._clock()
        if monotonic_ns <= 0:
            raise RuntimeError("RTC queue clock must be positive")
        if self._history and monotonic_ns < self._history[-1].monotonic_ns:
            raise RuntimeError("RTC queue clock moved backwards")
        return monotonic_ns

    def _qsize_unlocked(self) -> int:
        if self._processed is None:
            return 0
        return max(0, len(self._processed) - self._index)


def _action_chunk(
    value: NDArray[np.float32], name: str, action_dimension: int
) -> NDArray[np.float32]:
    result = np.asarray(value, dtype=np.float32)
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[1] != action_dimension:
        raise ValueError(f"{name} must be a non-empty Nx{action_dimension} array")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _delta_metrics(
    value: NDArray[np.float32], reference: NDArray[np.float32]
) -> tuple[float, float]:
    delta = np.asarray(value - reference, dtype=np.float32)
    return float(np.sqrt(np.mean(delta * delta))), float(np.max(np.abs(delta)))


def _copy_snapshot(snapshot: QueueSnapshot) -> QueueSnapshot:
    original = None if snapshot.original_actions is None else snapshot.original_actions.copy()
    return QueueSnapshot(
        snapshot.monotonic_ns,
        snapshot.generation,
        snapshot.action_index,
        snapshot.remaining_actions,
        snapshot.execution_step,
        original,
    )
