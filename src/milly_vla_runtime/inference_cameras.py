"""USB previews for single-arm inference. No arm or teacher access."""

from __future__ import annotations

import base64
import io
import re
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .camera import Capture, CaptureConfig, ImageSample, oriented_image


@dataclass
class LiveCamera:
    """Apply project orientation to an already open, unrotated USB stream."""

    source: Capture
    config: CaptureConfig

    def latest(self) -> ImageSample:
        sample = self.source.latest()
        if not self.config.rotation_degrees:
            return sample
        return replace(sample, rgb=oriented_image(sample.rgb, self.config))

    def close(self) -> None:
        self.source.close()


def camera_fingerprint(device: str) -> dict[str, Any]:
    path = Path(device).resolve()
    stat = path.stat()
    return dict(path=str(path), device=stat.st_rdev, inode=stat.st_ino, changed_ns=stat.st_ctime_ns)


def available_cameras() -> dict[str, str]:
    """List each external V4L2 camera once, skipping USB metadata and fixed webcams."""
    devices = {}
    for node in sorted(Path("/sys/class/video4linux").glob("video*")):
        if not re.fullmatch(r"video[0-9]+", node.name):
            continue
        device = Path("/dev") / node.name
        try:
            if (node / "index").read_text().strip() != "0" or not device.is_char_device():
                continue
            removable = node / "device/../removable"
            if removable.is_file() and removable.read_text().strip() == "fixed":
                continue
            name = (node / "name").read_text().split(":")[0].strip()
            devices[str(device)] = name or node.name
        except OSError:
            continue  # A disconnect during discovery must not hide the other cameras.
    return devices


def snapshots(devices: tuple[str, ...]) -> dict[str, str]:
    """Return one warmed-up JPEG per camera, closing each before returning."""
    from PIL import Image

    with ExitStack() as stack:
        cameras = {}
        for device in devices:
            camera = Capture(CaptureConfig(Path(device).name, "v4l2", device, 320, 240))
            stack.callback(camera.close)
            cameras[device] = camera
        deadline = time.monotonic() + 3
        images = {}
        while len(images) < len(cameras):
            for device, camera in cameras.items():
                if device in images:
                    continue
                try:
                    sample = camera.latest()
                except RuntimeError as error:
                    if "waiting for first frame" not in str(error):
                        raise
                    continue
                if sample.sequence < 5:
                    continue
                stream = io.BytesIO()
                Image.fromarray(sample.rgb).save(stream, format="JPEG", quality=88)
                images[device] = base64.b64encode(stream.getvalue()).decode("ascii")
            if time.monotonic() >= deadline:
                raise RuntimeError("카메라 미리보기 시간 초과. USB 연결을 확인하세요.")
            time.sleep(0.02)
        return images
