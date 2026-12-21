"""Verify the local SDK release and drive one Milly through its joint API."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import re
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .vectors import vector

JOINTS = (*(f"joint_{i}" for i in range(1, 7)), "gripper")
SDK_VERSION = "1.3.1"
SDK_WHEEL_SHA256 = "b51c205e59c817a5ab433b9f4bbdffb8e55759f7316c8681ccb46bec981e618f"
SDK110_WHEEL_SHA256 = "a4d6e6dfb52519d89e014d8dde6f9ee00d42fc62bb8ccedb9d1406610271c495"
SDK104_WHEEL_SHA256 = "e785bcd768e5198e5ae1668bddada1f6a1b54078cd4834ffd64cd0d8e81b92c2"
SDK105_WHEEL_SHA256 = "42282fd9d8e2a452b0c9599e395333d181b38252a64bb5bfab34479aa8a44fd6"
TEACHING_VERSION = "0.1.3"
TEACHING_WHEEL_SHA256 = "1d97f434f8383d4d29cdd5ed5e2acbde5b4598039cbe766794f1bcd112d42e13"
TEACHING012_WHEEL_SHA256 = "93885d3bfe541d13f90340d4d19d71218b580a987f59ade0d43dd90d0c434890"


def release_identity() -> dict[str, Any]:
    return {
        "motomind-milly-sdk": dict(version=SDK_VERSION, wheel_sha256=SDK_WHEEL_SHA256),
        "motomind-teaching-sdk": dict(version=TEACHING_VERSION, wheel_sha256=TEACHING_WHEEL_SHA256),
    }


def compatible_sdk(recorded: Any, installed: Any) -> bool:
    """Only accept reviewed upgrades that preserve joint coordinates and limits."""
    if recorded == installed:
        return True
    if not isinstance(recorded, dict) or not isinstance(installed, dict):
        return False
    reviewed = [
        {
            "motomind-milly-sdk": dict(version=version, wheel_sha256=digest),
            "motomind-teaching-sdk": dict(version="0.1.2", wheel_sha256=TEACHING012_WHEEL_SHA256),
        }
        for version, digest in (
            ("1.0.4", SDK104_WHEEL_SHA256),
            ("1.0.5", SDK105_WHEEL_SHA256),
            ("1.1.0", SDK110_WHEEL_SHA256),
        )
    ]
    reviewed.append(release_identity())
    return recorded in reviewed and installed in reviewed[reviewed.index(recorded) + 1 :]


def compatible_inference_sdk(recorded: Any, installed: Any) -> bool:
    """The reviewed 1.0.2/0.1.1 pair also preserves the joint order and limits for inference."""
    if compatible_sdk(recorded, installed):
        return True
    return (
        recorded
        == {
            "motomind-milly-sdk": {
                "version": "1.0.2",
                "wheel_sha256": "2eae53bb270ce16ac4c54d530362cc35958a9bfbfb8f68fefdd2e466d97fe889",
            },
            "motomind-teaching-sdk": {
                "version": "0.1.1",
                "wheel_sha256": "37c5d4917e763a313b2d2caba9844e38a5da7c1cfb8eb4b94accae08f2e92244",
            },
        }
        and installed == release_identity()
    )


def verify_release(release: Path) -> dict[str, Any]:
    """Reject a dev/old installation even when an example lives in release/.

    Compare wheel payload bytes against the importable installation, including
    the native Milly extension. Never install or mutate packages on launch.
    """
    identity: dict[str, Any] = {}
    for package, directory in (
        ("motomind-teaching-sdk", release / "dist/teaching"),
        ("motomind-milly-sdk", release / "dist/linux_x86_64"),
    ):
        wheels = sorted(directory.glob(package.replace("-", "_") + "-*.whl"))
        if len(wheels) != 1:
            raise ValueError(f"expected one {package} release wheel in {directory}")
        wheel = wheels[0]
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        if digest != release_identity()[package]["wheel_sha256"]:
            raise ValueError(f"Unexpected release wheel checksum: {wheel.name}")
        distribution = importlib.metadata.distribution(package)
        with zipfile.ZipFile(wheel) as archive:
            metadata_name = next(n for n in archive.namelist() if n.endswith("/METADATA"))
            version_line = next(
                s
                for s in archive.read(metadata_name).decode().splitlines()
                if s.startswith("Version: ")
            )
            expected_version = version_line.removeprefix("Version: ")
            if distribution.version != expected_version:
                raise ValueError(f"install {wheel.name}; found {package} {distribution.version}")
            namespace = (
                "motomind_teaching" if package == "motomind-teaching-sdk" else "motomind_milly"
            )
            module = importlib.import_module(namespace)
            if module.__file__ is None:
                raise ValueError(f"{package} has no installed module path")
            root = Path(module.__file__).resolve().parent.parent
            for name in archive.namelist():
                if not name.startswith(namespace + "/") or name.endswith("/"):
                    continue
                installed = root / name
                if not installed.is_file() or installed.read_bytes() != archive.read(name):
                    raise ValueError(f"{package} differs from release wheel: {name}")
        identity[package] = {
            "version": distribution.version,
            "wheel_sha256": digest,
        }
    return identity


class IncompleteFeedback(RuntimeError):
    """One read did not return the full set of joint samples."""


def _feedback_detail(arm: Any) -> str:
    try:
        reason = str(arm.manager.fault_reason())
    except Exception:
        return ""
    if "required motors are not reachable" in reason:
        return " · 필수 관절 응답 확인 실패"
    if "stale_feedback" in reason:
        match = re.search(r"\((joint_[1-6]|gripper)\) feedback age (\d+)ms exceeds (\d+)ms", reason)
        if match:
            joint, age, limit = match.groups()
            return f" · {joint} 피드백 {age} ms (제한 {limit} ms)"
        return " · 피드백 시간 초과"
    return ""


class SDKFollower:
    def __init__(
        self,
        product_id: str,
        profile: dict[str, Any],
        *,
        kp: tuple[float, ...],
        kd: tuple[float, ...],
        factory: Any = None,
        watchdog_s: float = 0.15,
        can_interface: str | None = None,
    ):
        if not re.fullmatch(r"MILLY_[A-Za-z0-9]{1,10}", product_id):
            raise ValueError("expected engraved MILLY_ product ID")
        self.product_id, self.profile = product_id, profile
        if can_interface is not None and can_interface not in ("can0", "can1"):
            raise ValueError("expected can0 or can1")
        self.can_interface = can_interface
        self.kp, self.kd = vector(kp, 7, "kp"), vector(kd, 7, "kd")
        if any(v < 0 for v in (*self.kp, *self.kd)):
            raise ValueError("kp/kd must be nonnegative")
        self.factory = factory
        self.arm_device: Any = None
        self.motors: tuple[Any, ...] = ()
        self._enabled_attempted = False
        self._active = False
        self._deadline = 0.0
        self._watchdog_s = watchdog_s
        self._stop = threading.Event()
        self._shutdown_lock = threading.Lock()
        self.fault: str | None = None
        self._connect()
        self._watcher = threading.Thread(target=self._watch, daemon=True, name="sdk-watchdog")
        self._watcher.start()

    def _connect(self) -> None:
        if self.fault:
            raise RuntimeError(self.fault)
        if self.arm_device is not None:
            return
        factory = self.factory or importlib.import_module("motomind_milly").create_arm
        arm = factory(self.product_id)
        try:
            if arm._config is None:
                raise ValueError("Milly product configuration is required")
            if self.can_interface is not None:
                actual = {bus.config.interface_name for bus in getattr(arm._config, "buses", ())}
                if actual != {self.can_interface}:
                    raise ValueError(
                        f"expected {self.can_interface}, "
                        f"SDK connected CAN interfaces: {sorted(actual)}"
                    )
            motors = tuple(arm._config.motors)
            if (
                tuple(m.joint_name for m in motors) != JOINTS
                or tuple(self.profile["joint_names"]) != JOINTS
            ):
                raise ValueError("expected joint_1..6, gripper in release SDK order")
            for motor, (lo, hi), kp, kd in zip(
                motors, self.profile["position_limits_rad"], self.kp, self.kd, strict=True
            ):
                limits = motor.limits
                if not limits.position_min <= lo <= hi <= limits.position_max:
                    raise ValueError(f"{motor.joint_name}: profile range exceeds Milly limits")
                if (
                    not limits.kp_min <= kp <= limits.kp_max
                    or not limits.kd_min <= kd <= limits.kd_max
                ):
                    raise ValueError(f"{motor.joint_name}: kp/kd exceeds Milly limits")
        except BaseException:
            arm.disconnect()
            raise
        self.arm_device, self.motors = arm, motors

    @property
    def position_limits(self) -> np.ndarray:
        """Command limits from the connected release SDK, in SDK joint order."""
        return np.asarray(
            [(motor.limits.position_min, motor.limits.position_max) for motor in self.motors],
            dtype=np.float64,
        )

    @staticmethod
    def _check_position(motor: Any, value: float, *, feedback: bool) -> None:
        lo, hi = (
            (motor.safety.safe_position_min, motor.safety.safe_position_max)
            if feedback
            else (motor.limits.position_min, motor.limits.position_max)
        )
        if not lo <= value <= hi:
            raise RuntimeError(f"{motor.joint_name}: position outside SDK limits")

    def _positions(self, values: Any, *, feedback: bool = False) -> np.ndarray:
        result = np.asarray(vector(values, 7, "Milly positions"))
        for motor, value in zip(self.motors, result, strict=True):
            self._check_position(motor, value, feedback=feedback)
        return result

    def initial_target(self, measured: np.ndarray) -> np.ndarray:
        result = self._positions(measured, feedback=True)
        return np.asarray(
            [
                min(max(v, m.limits.position_min), m.limits.position_max)
                for v, m in zip(result, self.motors, strict=True)
            ]
        )

    def _sdk_error(self) -> RuntimeError:
        return RuntimeError("Milly SDK fault" + _feedback_detail(self.arm_device))

    def observe(self) -> Any:
        self._connect()
        if not self.arm_device.is_ok():
            raise self._sdk_error()
        started = time.monotonic_ns()
        manager = self.arm_device.manager
        samples = (
            manager.wait_fresh_feedback(timeout_ms=20)
            if self._active
            else manager.refresh_feedback(timeout_ms=20, retries=1)
        )
        finished = time.monotonic_ns()
        faults = [m.joint_name for m in self.motors if m.id in samples and samples[m.id].fault_bits]
        if faults:
            raise RuntimeError(f"Milly feedback fault: {', '.join(faults)}")
        missing = [m.joint_name for m in self.motors if m.id not in samples]
        if missing:
            for motor in self.motors:
                if motor.id in samples:
                    self._check_position(motor, samples[motor.id].position, feedback=True)
            raise IncompleteFeedback(f"incomplete fresh Milly feedback · {', '.join(missing)}")
        positions = self._positions([samples[m.id].position for m in self.motors], feedback=True)
        if self._active:
            self._deadline = time.monotonic() + self._watchdog_s
        return SimpleNamespace(positions=positions, sample_monotonic_ns=(started + finished) // 2)

    def arm(self, initial_positions: np.ndarray) -> None:
        self._connect()
        self._positions(initial_positions, feedback=True)
        self._enabled_attempted = True
        result = self.arm_device.enable()
        if not result.ok:
            raise RuntimeError("Milly enable failed" + _feedback_detail(self.arm_device))
        self._deadline = time.monotonic() + self._watchdog_s
        self._active = True

    def send(self, target: np.ndarray) -> np.ndarray:
        if self.fault or not self._active:
            raise RuntimeError(self.fault or "SDK follower is not armed")
        positions = self._positions(target)  # entire sample before any target update
        if not self.arm_device.is_ok():
            raise self._sdk_error()
        for motor, value, kp, kd in zip(self.motors, positions, self.kp, self.kd, strict=True):
            if not self.arm_device.move_mit(
                motor.id, position=float(value), velocity=0.0, kp=kp, kd=kd
            ):
                raise RuntimeError(f"Milly rejected MIT target for {motor.joint_name}")
        if self.fault:
            raise RuntimeError(self.fault)
        self._deadline = time.monotonic() + self._watchdog_s
        return positions

    def damp(self) -> None:
        with self._shutdown_lock:
            self._active = False
            if self.arm_device is not None:
                if self._enabled_attempted:
                    result = self.arm_device.shutdown()
                    if not result.ok:
                        raise RuntimeError("Milly shutdown failed")
                    self._enabled_attempted = False
                self.arm_device.disconnect()
                self.arm_device = None

    def _watch(self) -> None:
        while not self._stop.wait(0.01):
            if self._active and time.monotonic() > self._deadline:
                self.fault = "Milly SDK watchdog expired"
                try:
                    self.damp()
                except Exception:
                    self.fault += ". Milly shutdown failed"
                return

    def close(self) -> None:
        self._stop.set()
        self.damp()
        self._watcher.join(timeout=2)
        if self._watcher.is_alive():
            raise RuntimeError("SDK shutdown watchdog did not finish")
