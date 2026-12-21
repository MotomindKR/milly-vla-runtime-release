"""Read portable inference projects without modifying the received files."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def manifest(root: Path, expected: dict[str, str] | None = None) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink not allowed: {path.name}")
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        if expected and expected.get(name, "").startswith("size:"):
            result[name] = f"size:{path.stat().st_size}"
            if path.suffix == ".json":
                json.loads(path.read_text())
        else:
            with path.open("rb") as stream:
                result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


class InferenceProjects:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def directory(self, name: str) -> Path:
        if (
            not name.strip()
            or name.startswith(".")
            or not name.isprintable()
            or "/" in name
            or "\\" in name
        ):
            raise ValueError("Invalid project folder name")
        path = self.root / name
        if path.is_symlink() or path.resolve().parent != self.root:
            raise ValueError("Project symlinks are not supported")
        return path

    def checkpoint_root(self, root: Path) -> Path:
        nested = root / "ckpt"
        return nested if nested.exists() or nested.is_symlink() else root

    def _checkpoint(self, root: Path, step: str) -> Path:
        if not re.fullmatch(r"[0-9]{6,10}", step):
            raise ValueError("Invalid checkpoint step")
        folder = self.checkpoint_root(root)
        checkpoint = folder / step
        if any(p.is_symlink() for p in (folder, checkpoint, checkpoint / "pretrained_model")):
            raise ValueError("Checkpoint symlinks are not supported")
        return checkpoint

    def catalog(self) -> list[dict[str, Any]]:
        result = []
        for path in sorted(self.root.glob("*/project.json")):
            try:
                root = self.directory(path.parent.name)
                if path.is_symlink() or (root / "manifests").is_symlink():
                    continue
                data = json.loads(path.read_text())
                if not isinstance(data, dict):
                    continue
                checkpoints = []
                for receipt in (root / "manifests").glob("*.json"):
                    if receipt.is_symlink() or not receipt.is_file():
                        continue
                    try:
                        model = self._checkpoint(root, receipt.stem) / "pretrained_model"
                    except ValueError:
                        continue
                    if model.is_dir():
                        checkpoints.append(dict(step=receipt.stem, path=str(model)))
                checkpoints.sort(key=lambda item: (int(item["step"]), item["step"]))
                result.append(data | {"id": root.name, "checkpoints": checkpoints})
            except (OSError, ValueError, KeyError):
                continue
        return result

    def resolve(self, name: str, step: str) -> tuple[dict[str, Any], Path]:
        root = self.directory(name)
        checkpoint = self._checkpoint(root, step)
        receipt = root / "manifests" / f"{step}.json"
        if any(p.is_symlink() for p in (root / "project.json", receipt.parent, receipt)):
            raise ValueError("Project metadata symlinks are not supported")
        expected = json.loads(receipt.read_text())
        if not isinstance(expected, dict) or not all(isinstance(v, str) for v in expected.values()):
            raise ValueError("Invalid checkpoint manifest")
        actual = self._verify(checkpoint, expected)
        if not expected or actual != expected:
            raise ValueError("Checkpoint file/size/SHA256 verification failed")
        project = json.loads((root / "project.json").read_text())
        collection = project["collection"]
        if collection.get("backend") != "milly_sdk_release" or collection.get("simulated"):
            raise ValueError("Real inference requires a release SDK dataset")
        if project["dataset_summary"]["fps"] != 30:
            raise ValueError("Expected a 30 Hz dataset")
        return project, checkpoint / "pretrained_model"

    def _verify(self, checkpoint: Path, expected: dict[str, str]) -> dict[str, str]:
        prefix = "pretrained_model/"
        paths = {key.removeprefix(prefix): value for key, value in expected.items()}
        actual = manifest(checkpoint / "pretrained_model", paths)
        return {prefix + key: value for key, value in actual.items()}
