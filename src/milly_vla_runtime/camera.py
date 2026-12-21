"""Local camera capture and timestamp checks."""

from __future__ import annotations

import errno
import importlib
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)
MAX_BAD_MJPEG_PACKETS = 5


@dataclass(frozen=True)
class CaptureConfig:
    name: str
    kind: str
    device: str
    width: int
    height: int
    rotation_degrees: int = 0  # Clockwise; letterbox back to width x height.

    def __post_init__(self) -> None:
        if type(self.rotation_degrees) is not int or self.rotation_degrees not in (0, 90, 180, 270):
            raise ValueError("camera rotation_degrees must be 0, 90, 180 or 270 clockwise")


class _CorruptMjpeg(RuntimeError):
    pass


@dataclass(frozen=True)
class ImageSample:
    rgb: np.ndarray
    monotonic_ns: int
    sequence: int


def oriented_image(rgb: np.ndarray, config: CaptureConfig) -> np.ndarray:
    """Apply physical camera orientation once for preview, recording and inference."""
    if not config.rotation_degrees:
        return rgb
    from PIL import Image

    rotated = np.rot90(rgb, k=-(config.rotation_degrees // 90))
    height, width = rotated.shape[:2]
    scale = min(config.width / width, config.height / height)
    fitted_width = max(1, round(width * scale))
    fitted_height = max(1, round(height * scale))
    fitted = np.asarray(
        Image.fromarray(rotated).resize(
            (fitted_width, fitted_height),
            Image.Resampling.BILINEAR,
        )
    )
    output = np.zeros((config.height, config.width, 3), dtype=np.uint8)
    x, y = (config.width - fitted_width) // 2, (config.height - fitted_height) // 2
    output[y : y + fitted_height, x : x + fitted_width] = fitted
    return output


class Capture:
    def __init__(self, config: CaptureConfig):
        self.config = config
        self._lock = threading.Lock()
        self._latest: ImageSample | None = None
        self._error: str | None = None
        self._decode_errors = 0
        self._last_decode_error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"camera-{config.name}")
        self._thread.start()

    def _publish(self, image: np.ndarray, sequence: int) -> None:
        image = oriented_image(image, self.config)
        with self._lock:
            self._latest = ImageSample(image.copy(), time.monotonic_ns(), sequence)

    def _mjpeg_frames(self, source: Any) -> Any:
        """MJPEG frames are independent: reject a bad packet, then try the next one.

        Catch only decoder INVALIDDATA/EINVAL, never demux/device errors. Repeated
        corruption is terminal. Dropped packets leave the last frame timestamp unchanged.
        """
        av = importlib.import_module("av")
        consecutive = 0
        for sequence, packet in enumerate(source.demux(video=0)):
            if self._stop.is_set():
                return
            if not packet.size:
                continue  # End-of-stream flush packet, not a camera image.
            try:
                if packet.is_corrupt:
                    raise _CorruptMjpeg("corrupt MJPEG packet")
                frames = packet.decode()
                if not frames or any(getattr(frame, "is_corrupt", False) for frame in frames):
                    raise _CorruptMjpeg("invalid MJPEG frame")
            except (av.error.FFmpegError, _CorruptMjpeg) as error:
                if (
                    not isinstance(error, (_CorruptMjpeg, av.error.InvalidDataError))
                    and getattr(error, "errno", None) != errno.EINVAL
                ):
                    raise
                consecutive += 1
                with self._lock:
                    self._decode_errors += 1
                    self._last_decode_error = str(error)
                if consecutive >= MAX_BAD_MJPEG_PACKETS:
                    raise RuntimeError(
                        f"{consecutive} consecutive invalid MJPEG packets: {error}"
                    ) from error
                context = source.streams.video[0].codec_context
                if context.is_open:
                    context.flush_buffers()
                LOGGER.warning(
                    "Camera %s dropped invalid MJPEG packet: %s", self.config.name, error
                )
                continue
            consecutive = 0
            for frame in frames:
                yield sequence, frame

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return dict(
                decode_errors=self._decode_errors, last_decode_error=self._last_decode_error
            )

    def _run(self) -> None:
        source: Any = None
        try:
            config = self.config
            if config.kind == "realsense":
                rs = importlib.import_module("pyrealsense2")
                av = importlib.import_module("av")
                source = rs.pipeline()
                settings = rs.config()
                settings.enable_device(config.device)
                settings.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
                source.start(settings)
                sequence = 0
                while not self._stop.is_set():
                    frames = source.wait_for_frames(timeout_ms=1000)
                    color = frames.get_color_frame()
                    if not color:
                        raise RuntimeError("RealSense color frame missing")
                    image = np.asanyarray(color.get_data())
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    resized = frame.reformat(width=config.width, height=config.height)
                    self._publish(resized.to_ndarray(format="rgb24"), sequence)
                    sequence += 1
            else:
                av = importlib.import_module("av")
                source = av.open(
                    config.device,
                    format="v4l2",
                    options={
                        "video_size": f"{config.width}x{config.height}",
                        "framerate": "30",
                        "input_format": "mjpeg",
                    },
                    timeout=(2.0, 1.0),
                )
                for sequence, frame in self._mjpeg_frames(source):
                    if self._stop.is_set():
                        break
                    self._publish(frame.to_ndarray(format="rgb24"), sequence)
                if not self._stop.is_set():
                    raise RuntimeError("camera stream ended")
        except Exception as error:
            with self._lock:
                self._error = str(error)
        finally:
            if source is not None:
                try:
                    source.stop() if self.config.kind == "realsense" else source.close()
                except Exception as error:
                    with self._lock:
                        self._error = str(error)

    def latest(self) -> ImageSample:
        with self._lock:
            if self._error:
                raise RuntimeError(f"camera {self.config.name}: {self._error}")
            if self._latest is None:
                raise RuntimeError(f"camera {self.config.name}: waiting for first frame")
            return self._latest

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            raise RuntimeError(f"camera {self.config.name}: capture thread did not stop")


def synchronized_images(
    cameras: dict[str, Any],
    *,
    age_s: float,
    skew_s: float,
) -> dict[str, ImageSample]:
    samples = {name: camera.latest() for name, camera in cameras.items()}
    now = time.monotonic_ns()
    for name, sample in samples.items():
        if not 0 <= now - sample.monotonic_ns <= age_s * 1e9:
            raise RuntimeError(f"camera {name}: stale frame")
    times = [s.monotonic_ns for s in samples.values()]
    if times and max(times) - min(times) > skew_s * 1e9:
        raise RuntimeError("camera time skew exceeds configured limit")
    return samples


class SimCamera:
    def __init__(self, width: int, height: int, index: int):
        self.width, self.height, self.index = width, height, index

    def latest(self) -> ImageSample:
        now = time.monotonic_ns()
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :, self.index % 3] = 65
        x = int(now / 1e8) % max(1, self.width - 30)
        frame[self.height // 3 : 2 * self.height // 3, x : x + 30] = [232, 46, 1]
        return ImageSample(frame, now, int(now * 30 / 1e9))

    def close(self) -> None:
        pass
