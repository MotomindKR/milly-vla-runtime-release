"""Local inference with asynchronous policy evaluation."""

from __future__ import annotations

import fcntl
import gc
import logging
import os
import secrets
import threading
import time
from concurrent.futures import Future
from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import sdk_follower
from .camera import Capture, CaptureConfig, ImageSample, SimCamera, synchronized_images
from .inference_cameras import LiveCamera, available_cameras, camera_fingerprint, snapshots
from .inference_projects import InferenceProjects
from .rtc_queue import QueueAlignmentError, RtcActionQueue
from .vectors import vector

LOGGER = logging.getLogger(__name__)

START_SPEED_RAD_S = 0.25
ARM_TARGET_JUMP_RAD = 1.0
JOINT_2_MAX_TARGET_RAD = -0.70
NUM_INFERENCE_STEPS = 10
ACTION_QUEUE_REFILL_ACTIONS = 40
RTC_EXECUTION_HORIZON = 10
RTC_MAX_GUIDANCE_WEIGHT = 10.0

CAMERAS = ("observation.images.top", "observation.images.wrist")
ZERO_SPEED_RAD_S = 0.2
ZERO_TOLERANCE_RAD = 0.075
ZERO_TIMEOUT_S = 30.0


def background(function: Any, *args: Any, **kwargs: Any) -> tuple[Future[Any], threading.Thread]:
    future: Future[Any] = Future()

    def work() -> None:
        try:
            future.set_result(function(*args, **kwargs))
        except BaseException as error:
            future.set_exception(error)

    thread = threading.Thread(target=work, daemon=True, name="sdk-policy")
    thread.start()
    return future, thread


class HardwareLease:
    """Exclusive SDK access during camera preview, calibration, and execution."""

    def __init__(self) -> None:
        self.file = Path(f"/tmp/milly-sdk-hardware-{os.getuid()}.lock").open("a+")  # noqa: SIM115
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Older collector processes do not yet take this lease.
            for path in Path("/proc").glob("[0-9]*/cmdline"):
                if int(path.parent.name) == os.getpid():
                    continue
                try:
                    args = path.read_bytes().decode().split("\0")
                except (OSError, UnicodeError):
                    continue
                if any(
                    Path(arg).name
                    in {"milly-collect-sdk", "milly-collect-dataset", "milly_teleop.py"}
                    or arg in {"milly_vla_runtime.collect_sdk", "milly_vla_runtime.collect_app"}
                    for arg in args[:4]
                ):
                    raise RuntimeError("수집기 / teleop을 종료한 뒤 추론을 시작하세요.")
        except BaseException:
            self.file.close()
            raise

    def close(self) -> None:
        self.file.close()


def camera_names(project: dict[str, Any]) -> tuple[str, ...]:
    dimension = len(project["start_position"])
    if dimension not in (7, 14):
        raise ValueError("Expected 7D single or 14D dual project")
    legacy = ("top", "left_wrist", "right_wrist") if dimension == 14 else ("top", "wrist")
    summary = project.get("dataset_summary", {})
    collection = project.get("collection", {})
    declared = collection.get("cameras")
    if "cameras" in summary:
        features = summary["cameras"]
        prefix = "observation.images."
        if not isinstance(features, list) or any(
            not isinstance(key, str) or not key.startswith(prefix) for key in features
        ):
            raise ValueError("Invalid project camera features")
        names = [key.removeprefix(prefix) for key in features]
    elif declared is not None:
        if not isinstance(declared, list) or any(not isinstance(c, dict) for c in declared):
            raise ValueError("Invalid project camera bindings")
        names = [c.get("name") for c in declared]
    else:
        return legacy
    expected = (*legacy, "right_base") if dimension == 14 and "right_base" in names else legacy
    if (
        any(not isinstance(name, str) for name in names)
        or len(names) != len(expected)
        or set(names) != set(expected)
    ):
        raise ValueError("Project cameras must match the single/dual three/four-camera layout")
    if declared is not None and (
        not isinstance(declared, list)
        or any(not isinstance(c, dict) or not isinstance(c.get("name"), str) for c in declared)
        or len(declared) != len(expected)
        or {c.get("name") for c in declared} != set(expected)
    ):
        raise ValueError("Project camera bindings differ from its dataset camera layout")
    return expected


def camera_configs(
    project: dict[str, Any], *, require_devices: bool = True
) -> dict[str, dict[str, Any]]:
    """Resolve native bindings, or the complete four-view source of a mixture."""
    names = camera_names(project)
    collection = project["collection"]
    configs = collection.get("cameras")
    # Mixed root metadata records logical roles; physical ports remain in each
    # source's provenance. Use one complete four-camera source without composing
    # bindings from different recordings or reducing a four-view model to three.
    if (
        isinstance(configs, list)
        and collection.get("mixture")
        and all(isinstance(c, dict) and "device" not in c for c in configs)
    ):
        candidates = []
        for source in collection.get("merged_sources", []):
            cameras = source.get("cameras")
            if (
                isinstance(cameras, list)
                and len(cameras) == len(names)
                and all(isinstance(c, dict) and isinstance(c.get("name"), str) for c in cameras)
                and {c.get("name") for c in cameras} == set(names)
            ):
                candidates.append(cameras)
        if candidates:
            configs = candidates[-1]
    if (
        not isinstance(configs, list)
        or len(configs) != len(names)
        or any(not isinstance(c, dict) or not isinstance(c.get("name"), str) for c in configs)
        or {c.get("name") for c in configs} != set(names)
    ):
        raise ValueError("Missing or mismatched project camera bindings")
    result = {c["name"]: c for c in configs}
    devices = []
    for name in names:
        config = result[name]
        if config.get("width", 320) != 320 or config.get("height", 240) != 240:
            raise ValueError(f"Camera {name} must provide 320x240 frames")
        if not require_devices:
            continue
        device = config.get("device")
        if not isinstance(device, str) or not device.strip():
            raise ValueError(f"Camera {name} has no device binding in the project")
        devices.append(Path(device).resolve())
    if len(set(devices)) != len(devices):
        raise ValueError("Project cameras must use distinct devices")
    return result


def zero_position(limits: np.ndarray) -> np.ndarray:
    """SDK RAW zero for arm joints; SDK upper endpoint is gripper full-open."""
    if limits.shape not in ((7, 2), (14, 2)) or not np.isfinite(limits).all():
        raise ValueError("Invalid SDK zero-position limits")
    goal = np.zeros(len(limits), dtype=np.float64)
    goal[6::7] = limits[6::7, 1]
    if (
        np.any(limits[:, 0] >= limits[:, 1])
        or np.any(goal < limits[:, 0])
        or np.any(goal > limits[:, 1])
    ):
        raise ValueError("Zero position is outside the connected SDK limits")
    return goal


def validated_project(project: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    collection = project["collection"]
    dimension = len(project["start_position"])
    if dimension not in (7, 14):
        raise ValueError("Expected 7D single or 14D dual project")
    profiles = collection["sdk_profile"]
    limits = np.asarray(
        profiles["left"]["position_limits_rad"] + profiles["right"]["position_limits_rad"]
        if dimension == 14
        else profiles["position_limits_rad"],
        dtype=float,
    )
    positions = collection.get("episode_protocol", {}).get("positions", project["start_position"])
    start = np.asarray(vector(positions, dimension, "start position"))
    if (
        limits.shape != (dimension, 2)
        or not np.isfinite(limits).all()
        or np.any(limits[:, 0] >= limits[:, 1])
    ):
        raise ValueError("Invalid SDK position limits")
    if np.any(start < limits[:, 0]) or np.any(start > limits[:, 1]):
        raise ValueError("Start position outside SDK limits")
    if not project["task"].strip():
        raise ValueError("Empty task")
    if dimension == 14:
        protocol = collection.get("episode_protocol", {})
        for key, default in (("speed_rad_s", 0.2), ("tolerance_rad", 0.075), ("timeout_s", 30)):
            value = protocol.get(key, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Invalid standby {key}")
        if protocol.get("speed_rad_s", 0.2) > 0.2 or protocol.get("tolerance_rad", 0.075) > 0.075:
            raise ValueError("Dual standby exceeds reviewed speed/tolerance")
    return start, limits


def validated_policy_actions(actions: Any, limits: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(actions, dtype=np.float64)
    dimension = len(limits)
    if dimension not in (7, 14) or values.shape != (50, dimension) or not np.isfinite(values).all():
        raise RuntimeError(
            f"Policy action outside valid format: expected finite (50, {dimension}) values"
        )
    if (
        limits.shape != (dimension, 2)
        or not np.isfinite(limits).all()
        or np.any(limits[:, 0] >= limits[:, 1])
    ):
        raise ValueError("Invalid SDK command limits")
    # joint_2 is the second physical joint (index 1), using SDK radians.
    # Only executable policy actions change; preserve raw RTC predictions,
    # measured-state HOLD, and the existing gradual start-pose approach.
    command_limits = np.array(limits, dtype=np.float64, copy=True)
    if dimension == 7:
        command_limits[1, 1] = min(command_limits[1, 1], JOINT_2_MAX_TARGET_RAD)
    if command_limits[1, 0] >= command_limits[1, 1]:
        raise ValueError("joint_2 inference clamp is incompatible with SDK limits")
    bounded = np.clip(values, command_limits[:, 0], command_limits[:, 1])
    excess = np.abs(values - bounded)
    clipped = np.count_nonzero(excess > 0, axis=0)
    return bounded, {
        "clipped_joints": [
            (("left/" if i < 7 else "right/") if dimension == 14 else "")
            + ("gripper" if i % 7 == 6 else f"joint_{i % 7 + 1}")
            for i, count in enumerate(clipped)
            if count
        ],
        "clipped_values": int(clipped.sum()),
        "max_excess_rad": float(excess.max()),
        "clipped_actions_by_joint": clipped.tolist(),
        "max_excess_rad_by_joint": excess.max(axis=0).tolist(),
        "predicted_min_rad": values.min(axis=0).tolist(),
        "predicted_max_rad": values.max(axis=0).tolist(),
        "command_limits_rad": command_limits.tolist(),
    }


class DemoFollower:
    def __init__(self, start: np.ndarray, limits: np.ndarray):
        self.position = start.copy()
        self.position_limits = limits.copy()
        self.active = False

    def observe(self) -> Any:
        return SimpleNamespace(
            positions=self.position.copy(), sample_monotonic_ns=time.monotonic_ns()
        )

    def initial_target(self, measured: np.ndarray) -> np.ndarray:
        return measured.copy()

    def arm(self, measured: np.ndarray) -> None:
        self.active = True

    def send(self, target: np.ndarray) -> None:
        if not self.active:
            raise RuntimeError("Not armed")
        self.position = target.copy()

    def close(self) -> None:
        self.active = False


class DemoPolicy:
    def infer(self, state: np.ndarray, images: Any, task: str, **kwargs: Any) -> Any:
        time.sleep(0.04)
        actions = np.tile(state, (50, 1)).astype(np.float32)
        return SimpleNamespace(actions=actions, original_actions=actions.copy())


def demo_project() -> dict[str, Any]:
    return dict(
        id="demo",
        name="주황 블록 넣기 · 화면 연습",
        task="Place all orange blocks remaining outside the black box into the black box.",
        start_position=[0, -1, -1, 0, 0, 0, 0.8],
        collection=dict(sdk_profile=dict(position_limits_rad=[[-3, 3]] * 6 + [[0, 2]])),
        checkpoints=[dict(step="030000")],
    )


class DirectInference:
    """Local policy execution with a single owner of cameras, model and robot."""

    engines: tuple[str, ...] = ("flashrt",)
    sdk = sdk_follower
    demo_project = staticmethod(demo_project)
    allow_single_camera = True
    control_mode = "direct"

    def __init__(
        self,
        store: InferenceProjects,
        *,
        release: Path | None = None,
        allow_motion: bool = False,
        catalog_only: bool = False,
        demo: bool = False,
        camera_devices: tuple[str, str] | None = None,
        select_cameras: bool = False,
        live_preview: bool = False,
        arm_target_jump_rad: float = ARM_TARGET_JUMP_RAD,
        product_id: str | None = None,
        engine: str = "flashrt",
        flashrt_precision: str = "fp8",
    ):
        if engine not in self.engines:
            raise ValueError("Unknown inference engine")
        if flashrt_precision not in {"fp8", "bf16"}:
            raise ValueError("FlashRT precision must be fp8 or bf16")
        self.engine, self.flashrt_precision = engine, flashrt_precision
        self.store, self.release = store, release
        self.allow_motion, self.demo = allow_motion, demo
        self.catalog_only = catalog_only
        if not 0 < arm_target_jump_rad <= ARM_TARGET_JUMP_RAD:
            raise ValueError("Invalid arm target jump limit")
        self.arm_target_jump_rad = arm_target_jump_rad
        self.select_cameras = select_cameras and not (demo or catalog_only)
        self.camera_hints = camera_devices
        self.camera_devices = (
            None if self.select_cameras or demo or catalog_only else camera_devices
        )
        self.product_id = product_id
        self.live_preview = live_preview and (self.select_cameras or demo)
        self._live_cameras: dict[str, LiveCamera] = {}
        self._preview_at = 0.0
        self._previewing = False
        self._preview_token: str | None = None
        self._preview_devices: dict[str, Any] = {}
        self._assigned_devices: dict[str, Any] = {}
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.zero_requested = threading.Event()
        self.resume_requested = threading.Event()
        self.worker: threading.Thread | None = None
        self.policy_thread: threading.Thread | None = None
        self.policy: Any = None
        self.project: dict[str, Any] | None = None
        self.owner: str | None = None
        self.heartbeat_at = 0.0
        self.preview_frames: dict[str, ImageSample] = {}
        self._camera_confirmation: dict[str, Any] | None = None
        self._motion_camera_signature: dict[str, Any] | None = None
        self._gc_frozen = False
        self.data: dict[str, Any] = dict(
            state="idle",
            error=None,
            steps=0,
            inference_ms=None,
            measured=None,
            target=None,
            elapsed_s=0,
            action_limits=None,
        )

    def camera_options(self) -> dict[str, Any]:
        if not self.select_cameras:
            raise ValueError("Single-arm camera selection is disabled")
        hints = self.camera_devices or self.camera_hints or ()
        return dict(
            devices=available_cameras(),
            hints=[str(Path(d).resolve()) if d else "" for d in hints],
        )

    def _check_camera_edit(self) -> None:
        if not self.select_cameras:
            raise ValueError("Single-arm camera selection is disabled")
        status = self.status()
        if status["busy"] or status["gpu_busy"]:
            raise ValueError("진행 중인 작업을 마친 후 카메라를 변경하세요.")

    @staticmethod
    def _fingerprints(devices: tuple[str, ...]) -> dict[str, Any]:
        return {device: camera_fingerprint(device) for device in devices if device}

    def _selection(self, base: str, gripper: str) -> tuple[str, str]:
        if not isinstance(base, str) or not isinstance(gripper, str) or base == gripper:
            raise ValueError("서로 다른 외장 카메라를 선택하세요.")
        if not self.allow_single_camera and not (base and gripper):
            raise ValueError("서로 다른 외장 카메라 두 대를 선택하세요.")
        return (base, gripper)

    def _capture_configs(self, project: dict[str, Any] | None) -> dict[str, CaptureConfig]:
        if project is None:
            assert self.camera_devices is not None
            return {
                name: CaptureConfig(name, "v4l2", device, 320, 240)
                for name, device in zip(("top", "wrist"), self.camera_devices, strict=True)
                if device
            }
        configs = camera_configs(project, require_devices=not self.camera_devices)
        result = {}
        for i, role in enumerate(camera_names(project)):
            config = configs[role]
            device = self.camera_devices[i] if self.camera_devices else config["device"]
            if device:
                result[role] = CaptureConfig(
                    role, "v4l2", device, 320, 240, config.get("rotation_degrees", 0)
                )
        return result

    def _policy_images(
        self, frames: dict[str, Any], features: tuple[str, ...]
    ) -> dict[str, np.ndarray]:
        if self.camera_devices and "" in self.camera_devices:
            role = "top" if self.camera_devices[0] else "wrist"
            return {key: frames[role].rgb for key in features}
        return {key: frames[key.rsplit(".", 1)[1]].rgb for key in features}

    def _camera_streams(
        self, configs: dict[str, CaptureConfig] | None = None
    ) -> dict[str, LiveCamera]:
        if not self._live_cameras:
            configs = configs or self._capture_configs(self.project)
            with ExitStack() as rollback:
                streams = {}
                for name, config in configs.items():
                    source = Capture(replace(config, rotation_degrees=0))
                    rollback.callback(source.close)
                    streams[name] = LiveCamera(source, config)
                self._live_cameras = streams
                rollback.pop_all()
        elif configs is not None:
            for name, config in configs.items():
                self._live_cameras[name].config = config
        return self._live_cameras

    def _release_cameras(self, cameras: dict[str, Any]) -> None:
        if cameras is self._live_cameras:
            return
        with ExitStack() as stack:
            for camera in reversed(cameras.values()):
                stack.callback(camera.close)

    def _close_preview(self) -> None:
        cameras, self._live_cameras = self._live_cameras, {}
        self._release_cameras(cameras)

    def expire_preview(self) -> None:
        with self.lock:
            if self.worker and self.worker.is_alive():
                return
            if self._live_cameras and time.monotonic() - self._preview_at > 5:
                try:
                    self._close_preview()
                except (OSError, RuntimeError) as error:
                    LOGGER.warning("Camera preview close failed: %s", error)

    def preview_frame(self, name: str) -> ImageSample | None:
        with self.lock:
            if not self.live_preview:
                return self.preview_frames.get(name)
            if name not in ("top", "wrist") or self._previewing:
                return None
            index = int(name == "wrist")
            if self.demo:
                return SimCamera(320, 240, index).latest()
            if (
                not self.camera_devices
                or not self.camera_devices[index]
                or not self._cameras_ready()
            ):
                return None
            self._preview_at = time.monotonic()
            camera = self._camera_streams()[name]
        frame = camera.latest()
        if not 0 <= time.monotonic_ns() - frame.monotonic_ns <= 250_000_000:
            return None
        with self.lock:
            return frame if self._live_cameras.get(name) is camera else None

    def preview_cameras(self, base: str, gripper: str) -> dict[str, Any]:
        with self.lock:
            self._check_camera_edit()
            options = available_cameras()
            devices = tuple(d for d in self._selection(base, gripper) if d)
            if any(device not in options for device in devices):
                raise ValueError("연결된 외장 카메라를 선택하세요.")
            before = self._fingerprints(devices)
            self._preview_token = None
            self._close_preview()
            self._previewing = True
        try:
            with closing(HardwareLease()):
                images = snapshots(devices)
            if before != self._fingerprints(devices):
                raise ValueError("USB 연결이 변경되었습니다. 다시 미리보기를 실행하세요.")
            with self.lock:
                self._preview_devices = before
                self._preview_token = secrets.token_urlsafe(18)
                return dict(images=images, token=self._preview_token)
        finally:
            with self.lock:
                self._previewing = False

    def assign_cameras(self, base: str, gripper: str, token: str) -> None:
        with self.lock:
            self._check_camera_edit()
            devices = self._selection(base, gripper)
            if (
                not self._preview_token
                or token != self._preview_token
                or {d for d in devices if d} != self._preview_devices.keys()
                or self._fingerprints(devices) != self._preview_devices
            ):
                raise ValueError("선택한 카메라의 미리보기를 다시 확인하세요.")
            self._preview_token = None
            if self.camera_devices != devices or self._assigned_devices != self._preview_devices:
                self._reset_camera_calibration()
            self.camera_devices = devices
            self._assigned_devices = self._preview_devices

    def _reset_camera_calibration(self, error: str | None = None) -> None:
        # FP8 calibration and Shadow confirmation both depend on the selected views.
        self._close_preview()
        self._release_gc_freeze()
        self.policy = self.project = None
        self._camera_confirmation = self._motion_camera_signature = None
        self.update(
            state="idle",
            error=error,
            selection=None,
            steps=0,
            measured=None,
            target=None,
            elapsed_s=0,
            inference_ms=None,
            action_limits=None,
        )

    def _cameras_ready(self) -> bool:
        if not self.select_cameras:
            return True
        if self.camera_devices:
            try:
                return self._fingerprints(self.camera_devices) == self._assigned_devices
            except OSError:
                return False
        return False

    def status(self) -> dict[str, Any]:
        with self.lock:
            busy = self._previewing or bool(self.worker and self.worker.is_alive())
            gpu_busy = bool(self.policy_thread and self.policy_thread.is_alive())
            cameras_ready = self._cameras_ready()
            if not busy and not gpu_busy and not cameras_ready and self.camera_devices:
                self.camera_devices = None
                self._assigned_devices = {}
                self._reset_camera_calibration(
                    "카메라 연결이 바뀌었습니다. 영상을 다시 확인하세요."
                )
            return self.data | dict(
                select_cameras=self.select_cameras,
                assigned_cameras=self.camera_devices if cameras_ready else None,
                demo=self.demo,
                catalog_only=self.catalog_only,
                allow_motion=self.allow_motion,
                camera_confirmation_required=False,
                shadow_optional=True,
                camera_confirmed_by=(self._camera_confirmation or {}).get("owner"),
                busy=busy,
                gpu_busy=gpu_busy,
                prepared=self.policy is not None,
                can_start=self.policy is not None
                and cameras_ready
                and (not busy or self.data["state"] == "zero_hold")
                and not gpu_busy,
                can_zero=self.project is not None
                and cameras_ready
                and self.control_mode == "direct"
                and (self.allow_motion or self.demo)
                and self.data["state"]
                in {"ready", "hold", "approach", "running", "zeroing", "zero_hold"}
                and (not busy or not self.cancel.is_set()),
                project=self.project,
                owner=self.owner,
                engine="demo" if self.demo else self.engine,
                precision=self.flashrt_precision if self.engine == "flashrt" else "bf16",
                camera_names=list(camera_names(self.project)) if self.project else [],
                tuning=dict(
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    action_queue_size=ACTION_QUEUE_REFILL_ACTIONS,
                    execution_horizon=RTC_EXECUTION_HORIZON,
                    rtc_max_guidance_weight=RTC_MAX_GUIDANCE_WEIGHT,
                    prefix_attention_schedule="EXP",
                    joint_2_max_rad=(
                        None
                        if self.project and len(self.project["start_position"]) == 14
                        else JOINT_2_MAX_TARGET_RAD
                    ),
                ),
            )

    def update(self, **values: Any) -> None:
        with self.lock:
            self.data.update(values)

    def heartbeat(self, owner: str) -> None:
        with self.lock:
            if owner == self.owner:
                self.heartbeat_at = time.monotonic()

    def check_operator(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("Operator stop")
        if time.monotonic() - self.heartbeat_at > 2.5:
            raise RuntimeError("operator heartbeat lost")

    def prepare(self, owner: str, name: str, step: str) -> None:
        if self.catalog_only:
            raise ValueError("이 노트북에서 추론 서버를 실행 모드로 시작하세요.")
        with self.lock:
            status = self.status()
            if status["busy"] or status["gpu_busy"]:
                raise ValueError("현재 작업 종료를 기다려 주세요.")
            if self.select_cameras and not status["assigned_cameras"]:
                raise ValueError("모델 준비 전에 BASE와 GRIPPER의 카메라 구성을 선택하세요.")
            self.owner, self.heartbeat_at = owner, time.monotonic()
            self.cancel.clear()
            self.zero_requested.clear()
            self.resume_requested.clear()
            self.policy = None
            self.project = None
            self._camera_confirmation = None
            self.update(
                state="loading",
                error=None,
                selection=f"{name} / {step}",
                steps=0,
                measured=None,
                target=None,
                elapsed_s=0,
                inference_ms=None,
                action_limits=None,
            )
            self.worker = threading.Thread(target=self._prepare, args=(name, step), daemon=True)
            self.worker.start()

    def _build_policy(self, name: str, path: Path, tuning: dict[str, Any]) -> Any:
        from .flashrt_policy import FlashRtPi05Policy
        from .offline_assets import flashrt_tokenizer_path

        return FlashRtPi05Policy(
            path,
            **tuning,
            use_fp8=self.flashrt_precision == "fp8",
            tokenizer_path=flashrt_tokenizer_path(self.store.directory(name)),
            preserve_image_aspect_ratio=True,
        )

    def _prepare(self, name: str, step: str) -> None:
        policy: Any
        try:
            self._release_gc_freeze()
            if self.demo:
                project = self.demo_project()
                policy = DemoPolicy()
            else:
                project, path = self.store.resolve(name, step)
                self._check_layout(project)
                if self.release is None:
                    raise ValueError("--release is required")
                sdk = self.sdk.verify_release(self.release)
                if not self.sdk.compatible_inference_sdk(project["collection"]["sdk"], sdk):
                    raise ValueError("Installed release differs from the dataset SDK")
                self.update(runtime_sdk=sdk)
                tuning: dict[str, Any] = dict(
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    rtc_execution_horizon=RTC_EXECUTION_HORIZON,
                    rtc_max_guidance_weight=RTC_MAX_GUIDANCE_WEIGHT,
                    rtc_prefix_attention_schedule="EXP",
                )
                policy = self._build_policy(name, path, tuning)
                meta = policy.metadata
                if meta.state_dimension != len(project["start_position"]) or set(
                    meta.image_features
                ) != {f"observation.images.{name}" for name in camera_names(project)}:
                    raise ValueError("Checkpoint dimensions/cameras differ from the SDK project")
                policy.metadata = replace(
                    meta, vision_width=meta.image_width, vision_height=meta.image_height
                )
                policy.load()
            start, _ = validated_project(project)
            self.check_operator()
            self.update(state="warming")
            if self.engine == "flashrt" and not self.demo:
                self._warm_flashrt(policy, project)
            else:
                policy.infer(
                    start.astype(np.float32),
                    {
                        k: np.zeros((240, 320, 3), np.uint8)
                        for k in getattr(
                            policy, "metadata", SimpleNamespace(image_features=CAMERAS)
                        ).image_features
                    },
                    project["task"],
                )
            if not self.demo:
                gc.collect()
                gc.freeze()
                self._gc_frozen = True
            self.check_operator()
            with self.lock:
                self.policy, self.project = policy, project
                self.update(state="ready", error=None)
        except InterruptedError:
            self._release_gc_freeze()
            self.update(state="idle")
        except Exception as error:
            self._release_gc_freeze()
            self.update(state="error", error=str(error))

    def _release_gc_freeze(self) -> None:
        if self._gc_frozen:
            gc.unfreeze()
            self._gc_frozen = False
            gc.collect()

    def _first_inputs(self, follower: Any, cameras: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        """Read a complete, synchronized sample before enabling the arm."""
        deadline = time.monotonic() + 5
        incomplete = 0
        while True:
            self.check_operator()
            try:
                frames = synchronized_images(cameras, age_s=0.25, skew_s=0.1)
            except RuntimeError as exc:
                error = exc
            else:
                try:
                    sample = follower.observe()
                except sdk_follower.IncompleteFeedback as exc:
                    incomplete += 1
                    if incomplete >= 3:
                        raise
                    error = exc
                else:
                    if all(
                        abs(sample.sample_monotonic_ns - f.monotonic_ns) <= 0.15e9
                        for f in frames.values()
                    ):
                        return sample, frames
                    error = RuntimeError("State / camera time skew exceeds 150 ms")
            if time.monotonic() >= deadline:
                raise error
            self.cancel.wait(0.03)

    def _warm_flashrt(self, policy: Any, project: dict[str, Any]) -> None:
        """Calibrate/capture on fresh real inputs without enabling the follower."""
        lease = HardwareLease()
        follower: Any = None
        cameras: dict[str, Any] = {}
        try:
            self.check_operator()
            follower, cameras = self._devices(project)
            sample, frames = self._first_inputs(follower, cameras)
            self.check_operator()
            policy.infer(
                sample.positions.astype(np.float32),
                self._policy_images(frames, policy.metadata.image_features),
                project["task"],
            )
        finally:
            try:
                if follower is not None:
                    follower.close()
            finally:
                try:
                    self._release_cameras(cameras)
                finally:
                    lease.close()

    def _camera_signature(self) -> dict[str, Any]:
        assert self.project is not None
        if self.demo:
            return {"demo": True}
        return {
            name: dict(
                **camera_fingerprint(config.device), rotation_degrees=config.rotation_degrees
            )
            for name, config in self._capture_configs(self.project).items()
        }

    def confirm_cameras(self, owner: str) -> None:
        with self.lock:
            if (
                self.data["state"] != "shadow"
                or self.data["steps"] < 1
                or self.owner != owner
                or self.cancel.is_set()
            ):
                raise ValueError(
                    "Shadow에서 영상과 모델 출력을 확인한 뒤 카메라 확인을 완료하세요."
                )
            frames = self.preview_frames
            assert self.project is not None
            roles = camera_names(self.project) if self.demo else self._capture_configs(self.project)
            if set(frames) != set(roles) or any(
                not 0 <= time.monotonic_ns() - f.monotonic_ns <= 250_000_000
                for f in frames.values()
            ):
                raise ValueError("최신 카메라 영상을 확인할 수 없습니다.")
            times = [f.monotonic_ns for f in frames.values()]
            if max(times) - min(times) > 100_000_000:
                raise ValueError("카메라 영상 시각 차이가 너무 큽니다.")
            self._camera_confirmation = dict(
                owner=owner,
                selection=self.data["selection"],
                signature=self._camera_signature(),
                confirmed_at=time.monotonic(),
            )

    def _check_layout(self, project: dict[str, Any]) -> None:
        if len(project["start_position"]) != 7 or camera_names(project) != ("top", "wrist"):
            raise ValueError("Milly 한 대의 BASE + GRIPPER 체크포인트를 선택하세요.")
        camera_configs(project, require_devices=False)

    def _check_motion(self, shadow: bool) -> None:
        if not shadow and not self.demo and not self.allow_motion:
            raise ValueError("Robot motion requires --allow-motion")

    def _launch(self, shadow: bool) -> None:
        self.worker = threading.Thread(target=self._run, args=(shadow,), daemon=True)
        self.worker.start()

    def start(
        self, owner: str, *, shadow: bool = True, require_camera_confirmation: bool = False
    ) -> None:
        with self.lock:
            if not self.status()["can_start"]:
                raise ValueError("모델 준비 또는 이전 실행 종료를 기다려 주세요.")
            self._check_motion(shadow)
            held = self.data["state"] == "zero_hold"
            if held and (owner != self.owner or shadow):
                raise ValueError(
                    "Zero HOLD에서는 같은 탭에서 Inference를 다시 시작하세요. "
                    "Shadow는 Soft stop 후 실행하세요."
                )
            self._motion_camera_signature = None
            if not shadow and not self.demo:
                signature = self._camera_signature()
                proof = self._camera_confirmation
                if require_camera_confirmation and (
                    not proof
                    or proof["owner"] != owner
                    or proof["selection"] != self.data["selection"]
                    or not 0 <= time.monotonic() - proof["confirmed_at"] < 300
                    or proof["signature"] != signature
                ):
                    self._camera_confirmation = None
                    raise ValueError("실행 전에 Shadow에서 카메라 배치·방향 확인을 완료하세요.")
                self._motion_camera_signature = signature
            self._camera_confirmation = None
            self.owner, self.heartbeat_at = owner, time.monotonic()
            if held:
                self.zero_requested.clear()
                self.resume_requested.set()
                return
            self.cancel.clear()
            self.zero_requested.clear()
            self.resume_requested.clear()
            self.update(
                state="connecting",
                error=None,
                steps=0,
                elapsed_s=0,
                shadow=shadow,
                action_limits=None,
            )
            self._launch(shadow)

    def return_zero(self, owner: str) -> None:
        """Operator-requested arm zero + full-open grippers, then powered HOLD."""
        with self.lock:
            status = self.status()
            if not status["can_zero"]:
                raise ValueError(
                    "모델 준비 후 Inference 또는 준비 완료 상태에서 Zero 이동을 실행하세요."
                )
            if status["busy"]:
                if owner != self.owner:
                    raise ValueError("실행을 시작한 탭에서 Zero 이동을 요청하세요.")
                self.check_operator()
                if self.data["state"] in {"zeroing", "zero_hold"}:
                    return
                self.zero_requested.set()
                self.resume_requested.clear()
                return
            self.owner, self.heartbeat_at = owner, time.monotonic()
            self.cancel.clear()
            self.resume_requested.clear()
            self.zero_requested.set()
            self._camera_confirmation = None
            self._motion_camera_signature = None if self.demo else self._camera_signature()
            self.update(state="connecting", error=None, shadow=False, steps=0, elapsed_s=0)
            self.worker = threading.Thread(target=self._run, args=(False,), daemon=True)
            self.worker.start()

    def stop(self) -> None:
        # Available from any local tab, even after owner/heartbeat loss.
        self.cancel.set()
        with self.lock:
            if self.worker and self.worker.is_alive():
                self.update(state="stopping")

    def _follower(self, project: dict[str, Any]) -> Any:
        collection = project["collection"]
        if not self.product_id:
            raise ValueError("Milly를 먼저 연결하세요.")
        follower = self.sdk.SDKFollower(
            self.product_id,
            collection["sdk_profile"],
            kp=tuple(collection["kp"]),
            kd=tuple(collection["kd"]),
            can_interface="can0",
        )
        try:
            print(
                f"INFERENCE_GAINS move_mit kp={list(follower.kp)} kd={list(follower.kd)}",
                flush=True,
            )
        except BaseException:
            follower.close()
            raise
        return follower

    def _devices(self, project: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        start, limits = validated_project(project)
        if self.demo:
            offset = np.zeros_like(start)
            offset[0] = 0.1
            return DemoFollower(start + offset, limits), {
                key: SimCamera(320, 240, i) for i, key in enumerate(camera_names(project))
            }
        if not self._cameras_ready():
            raise ValueError("카메라 연결이 바뀌었습니다. 영상을 다시 확인하세요.")
        configs = self._capture_configs(project)
        follower = self._follower(project)
        cameras: dict[str, Any] = {}
        try:
            if self.live_preview:
                with self.lock:
                    return follower, self._camera_streams(configs)
            for key, config in configs.items():
                cameras[key] = Capture(config)
            return follower, cameras
        except BaseException:
            for camera in cameras.values():
                camera.close()
            follower.close()
            raise

    def _run(self, shadow: bool) -> None:
        follower: Any = None
        cameras: dict[str, Any] = {}
        lease: HardwareLease | None = None
        error = None
        stage = "장치 연결"
        stage_started = time.monotonic()
        try:
            assert self.project is not None
            project, policy = self.project, self.policy
            start, limits = validated_project(project)
            self.check_operator()
            if not self.demo:
                lease = HardwareLease()
            follower, cameras = self._devices(project)
            # Clamp using the connected SDK's command limits, not observed
            # dataset extrema or the SDK's wider feedback safety margins.
            limits = np.asarray(follower.position_limits, dtype=np.float64)
            validated_policy_actions(np.tile(start, (50, 1)), limits)
            if self.zero_requested.is_set():
                zero_position(limits)  # Reject invalid targets before enabling motors.
            stage, stage_started = "첫 영상·피드백 확인", time.monotonic()
            sample, _ = self._first_inputs(follower, cameras)
            measured = sample.positions
            target = follower.initial_target(measured)
            self.check_operator()
            if not shadow:
                if not self.demo and self._motion_camera_signature != self._camera_signature():
                    raise ValueError("카메라 연결이 변경됐습니다. Shadow 확인을 다시 실행하세요.")
                stage, stage_started = "구동 활성화", time.monotonic()
                follower.arm(measured)
                self.check_operator()
                stage, stage_started = "활성화 직후 피드백 확인", time.monotonic()
                target = follower.initial_target(follower.observe().positions)
            stage = ""
            started = phase_start = time.monotonic()
            phase = "shadow" if shadow else "hold"
            origin = target.copy()
            dimension = len(start)
            dual = dimension == 14
            protocol = project["collection"].get("episode_protocol", {})
            speed = protocol.get("speed_rad_s", 0.2) if dual else START_SPEED_RAD_S
            tolerance = protocol.get("tolerance_rad", 0.075) if dual else 0.12
            duration = max(2.0, float(np.max(np.abs(start - origin))) / speed)
            stable = 0
            last_settle_ns = 0
            zero_goal = None
            sdk_startup_hold = True
            arm_indices = np.asarray([i for i in range(dimension) if i % 7 != 6])
            features = getattr(
                policy,
                "metadata",
                SimpleNamespace(
                    image_features=tuple(
                        f"observation.images.{name}" for name in camera_names(project)
                    )
                ),
            ).image_features
            queue = RtcActionQueue(action_dimension=dimension)
            pending = None
            pending_snapshot = None
            pending_at = 0.0
            last_chunk = started
            estimated_delay = 6
            next_tick = started
            last_loop_ms: dict[str, float] = {}
            while not self.cancel.is_set():
                self.check_operator()
                now = time.monotonic()
                if now - next_tick > 0.12:
                    raise RuntimeError(
                        f"Control loop deadline missed: {(now - next_tick) * 1000:.1f} ms late; "
                        f"previous loop {last_loop_ms}"
                    )
                sample = follower.observe()
                measured = sample.positions
                after_feedback = time.monotonic()
                frames = synchronized_images(cameras, age_s=0.25, skew_s=0.1)
                if any(
                    abs(sample.sample_monotonic_ns - f.monotonic_ns) > 0.15e9
                    for f in frames.values()
                ):
                    raise RuntimeError("State / camera time skew exceeds 150 ms")
                with self.lock:
                    self.preview_frames = frames
                after_images = time.monotonic()
                if phase == "hold" and now - phase_start >= 0.5:
                    phase, phase_start = "approach", now
                if self.resume_requested.is_set() and phase == "zero_hold":
                    self.resume_requested.clear()
                    origin = target = follower.initial_target(measured)
                    duration = max(2.0, float(np.max(np.abs(start - origin))) / speed)
                    stable, last_settle_ns = 0, 0
                    queue = RtcActionQueue(action_dimension=dimension)
                    pending = pending_snapshot = None
                    estimated_delay = 6
                    phase, phase_start, last_chunk = "hold", now, now
                    sdk_startup_hold = False  # Already enabled: keep refreshing HOLD commands.
                    self.update(steps=0, action_limits=None)
                if self.zero_requested.is_set() and phase != "hold":
                    self.zero_requested.clear()
                    zero_goal = zero_position(limits)
                    origin = target = follower.initial_target(measured)
                    duration = max(
                        1.0, float(np.max(np.abs(zero_goal - origin))) / ZERO_SPEED_RAD_S
                    )
                    phase, phase_start = "zeroing", now
                    stable, last_settle_ns = 0, 0
                    # Abandon policy results without waiting for or applying them.
                    pending = pending_snapshot = None
                    queue = RtcActionQueue(action_dimension=dimension)
                    self.update(action_limits=None)
                if phase == "zeroing":
                    assert zero_goal is not None
                    fraction = min(1.0, (now - phase_start) / duration)
                    target = origin + fraction * (zero_goal - origin)
                    stable = (
                        stable + 1
                        if fraction >= 1
                        and np.max(np.abs(measured - zero_goal)) <= ZERO_TOLERANCE_RAD
                        and sample.sample_monotonic_ns > last_settle_ns
                        else 0
                    )
                    last_settle_ns = sample.sample_monotonic_ns
                    if stable >= 3:
                        phase = "zero_hold"
                    elif now - phase_start > ZERO_TIMEOUT_S:
                        raise RuntimeError("Zero position did not settle within timeout")
                if phase == "approach":
                    fraction = min(1, (now - phase_start) / duration)
                    target = origin + fraction * (start - origin)
                    stable = (
                        stable + 1
                        if fraction >= 1
                        and np.max(np.abs(measured - start)) <= tolerance
                        and sample.sample_monotonic_ns > last_settle_ns
                        else 0
                    )
                    last_settle_ns = sample.sample_monotonic_ns
                    if stable >= (3 if dual else 1):
                        phase, last_chunk = "running", now
                    elif now - phase_start > (
                        protocol.get("timeout_s", 30) if dual else duration + 5
                    ):
                        raise RuntimeError("Start pose did not settle within timeout")
                if phase in ("running", "shadow") and not self.zero_requested.is_set():
                    if pending is not None and pending.done():
                        chunk = pending.result()
                        latency = time.monotonic() - pending_at
                        if latency > 1.0:
                            raise RuntimeError("Policy response exceeded 1 second")
                        actions, action_limits = validated_policy_actions(chunk.actions, limits)
                        self.update(action_limits=action_limits)
                        assert pending_snapshot is not None
                        current = queue.snapshot()
                        consumed = current.execution_step - pending_snapshot.execution_step
                        queue.merge(
                            chunk.original_actions, actions, consumed, pending_snapshot.action_index
                        )
                        pending = None
                        last_chunk = now
                        estimated_delay = min(30, max(1, int(np.ceil(latency * 30))))
                        self.update(inference_ms=round(latency * 1000, 1))
                    if pending is not None and now - pending_at > 1.0:
                        raise RuntimeError("Policy response exceeded 1 second")
                    if pending is None and queue.snapshot().remaining_actions <= max(
                        ACTION_QUEUE_REFILL_ACTIONS, estimated_delay + 6
                    ):
                        capture_ns = max(f.monotonic_ns for f in frames.values())
                        try:
                            pending_snapshot = queue.snapshot_at(capture_ns)
                        except QueueAlignmentError:
                            if queue.snapshot().execution_step:
                                raise
                            pending_snapshot = queue.snapshot()
                        pending_at = time.monotonic()
                        pending, self.policy_thread = background(
                            policy.infer,
                            measured.astype(np.float32),
                            self._policy_images(frames, features),
                            project["task"],
                            inference_delay_steps=estimated_delay,
                            previous_chunk_left_over=pending_snapshot.original_actions,
                        )
                    action = queue.get()
                    if action is not None:
                        # Grasp/release can span the gripper's entire travel.
                        # Keep its SDK bounds, but apply the arm
                        # discontinuity guard only to joint_1..joint_6.
                        arm_delta = np.abs(action[arm_indices] - target[arm_indices])
                        if not shadow and np.max(arm_delta) > self.arm_target_jump_rad:
                            joint = int(arm_indices[np.argmax(arm_delta)])
                            raise RuntimeError(
                                f"Policy arm target jump exceeds {self.arm_target_jump_rad:g} rad: "
                                f"{('left/' if joint < 7 else 'right/') if dual else ''}"
                                f"joint_{joint % 7 + 1}, delta={np.max(arm_delta):.4f} rad "
                                f"(target={target[joint]:.4f}, action={action[joint]:.4f})"
                            )
                        next_target = action.astype(np.float64)
                        next_target[arm_indices] = np.clip(
                            action[arm_indices],
                            target[arm_indices] - 0.6 / 30,
                            target[arm_indices] + 0.6 / 30,
                        )
                        # Follow the learned gripper timing without the arm's
                        # slew cap; SDK position limits still bound every command.
                        target = np.clip(next_target, limits[:, 0], limits[:, 1])
                        self.update(steps=self.data["steps"] + 1)
                    elif now - last_chunk > 1.0:
                        raise RuntimeError("Policy action queue starved")
                after_queue = time.monotonic()
                if (
                    not shadow
                    and not (dual and phase == "hold" and sdk_startup_hold)
                    and not (self.zero_requested.is_set() and phase in {"running", "approach"})
                ):
                    self.check_operator()
                    follower.send(target)
                self.update(
                    state=phase,
                    measured=measured.tolist(),
                    target=target.tolist(),
                    elapsed_s=round(now - started, 1),
                    approach_s=round(duration, 1),
                )
                after_update = time.monotonic()
                next_tick += 1 / 30
                self.cancel.wait(max(0, next_tick - time.monotonic()))
                last_loop_ms = {
                    "feedback": round((after_feedback - now) * 1000, 2),
                    "images": round((after_images - after_feedback) * 1000, 2),
                    "policy_queue": round((after_queue - after_images) * 1000, 2),
                    "command_status": round((after_update - after_queue) * 1000, 2),
                    "wait": round((time.monotonic() - after_update) * 1000, 2),
                }
        except InterruptedError:
            pass
        except Exception as exc:
            error = str(exc)
            if stage:
                elapsed_ms = (time.monotonic() - stage_started) * 1000
                error = f"{stage} 실패 ({elapsed_ms:.0f} ms 경과) · {error}"
            LOGGER.exception("Inference stopped: %s", error)
        finally:
            self.update(state="stopping")
            # SDK shutdown first; never wait for GPU completion before soft stop.
            if follower is not None:
                try:
                    follower.close()
                except Exception as exc:
                    error = f"{error or ''}; shutdown: {exc}"
                    # Keep ownership locked on uncertain shutdown.
                    self._failed_lease = lease
                    lease = None
                    self.policy = None
            try:
                self._release_cameras(cameras)
            except Exception as exc:
                error = f"{error or ''}; camera close: {exc}"
            if lease is not None:
                lease.close()
            with self.lock:
                self.preview_frames = {}
                if error:
                    self._camera_confirmation = None
                self.update(state="error" if error else "ready", error=error)

    def close(self) -> None:
        self.stop()
        if self.worker:
            self.worker.join(timeout=15)
        with self.lock:
            self.live_preview = False
            self._close_preview()
        if not self.status()["busy"] and not self.status()["gpu_busy"]:
            self._release_gc_freeze()
