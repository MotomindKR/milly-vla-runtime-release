"""Prepare and verify the local tokenizer needed for offline SDK inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .inference_projects import manifest


def write_json(path: Path, data: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


TOKENIZER_REPO = "google/paligemma-3b-pt-224"
FLASHRT_TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"


def flashrt_tokenizer_path(project: Path) -> Path:
    tokenizer_path(project)
    assets = project / "assets"
    model = assets / "paligemma_tokenizer.model"
    receipt = assets / "flashrt-tokenizer.json"
    if model.is_symlink() or receipt.is_symlink():
        raise ValueError("FlashRT tokenizer symlinks are not supported")
    if not model.is_file() or not receipt.is_file():
        raise ValueError("FlashRT tokenizer missing: run offline_assets --project PATH --flashrt")
    metadata = json.loads(receipt.read_text())
    if (
        metadata.get("source") != FLASHRT_TOKENIZER_URL
        or metadata.get("sha256") != hashlib.sha256(model.read_bytes()).hexdigest()
        or metadata.get("hf_tokenizer_receipt_sha256")
        != hashlib.sha256((assets / "tokenizer.json").read_bytes()).hexdigest()
    ):
        raise ValueError("FlashRT tokenizer SHA256 or Hugging Face binding verification failed")
    return model


def prepare_flashrt_tokenizer(project: Path) -> Path:
    import urllib.request

    import sentencepiece
    from transformers import AutoTokenizer

    folder = tokenizer_path(project)
    assets = project / "assets"
    if (assets / "flashrt-tokenizer.json").exists():
        return flashrt_tokenizer_path(project)
    model = assets / "paligemma_tokenizer.model"
    if model.exists() or model.is_symlink():
        raise ValueError("Unverified FlashRT tokenizer file already exists")
    with tempfile.TemporaryDirectory(prefix="flashrt-tokenizer-", dir=assets) as temporary:
        output = Path(temporary) / model.name
        with (
            urllib.request.urlopen(FLASHRT_TOKENIZER_URL, timeout=30) as source,
            output.open("wb") as target,
        ):
            shutil.copyfileobj(source, target)
        sp = sentencepiece.SentencePieceProcessor(model_file=str(output))
        tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        task = json.loads((project / "project.json").read_text())["task"]
        prompts = [task, f"Task: {task}, State: 0 64 128 192 255 -1 256;\nAction: "]
        for prompt in prompts:
            if tokenizer(prompt)["input_ids"] != [sp.bos_id(), *sp.encode(prompt)]:
                raise ValueError("FlashRT SentencePiece tokens differ from the dataset tokenizer")
        shutil.copyfile(output, model)
    write_json(
        assets / "flashrt-tokenizer.json",
        {
            "source": FLASHRT_TOKENIZER_URL,
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "hf_tokenizer_receipt_sha256": hashlib.sha256(
                (assets / "tokenizer.json").read_bytes()
            ).hexdigest(),
        },
    )
    return flashrt_tokenizer_path(project)


def tokenizer_path(project: Path) -> Path:
    assets = project / "assets"
    folder = assets / "tokenizer"
    receipt = assets / "tokenizer.json"
    if any(p.is_symlink() for p in (assets, folder, receipt)):
        raise ValueError("Tokenizer symlinks are not supported")
    if not receipt.is_file() or not folder.is_dir():
        raise ValueError(
            "Offline tokenizer missing: run python -m milly_vla_runtime.offline_assets --project "
            + str(project)
        )
    metadata = json.loads(receipt.read_text())
    if metadata.get("repo_id") != TOKENIZER_REPO or not metadata.get("files"):
        raise ValueError("Invalid offline tokenizer receipt")
    if manifest(folder) != metadata["files"]:
        raise ValueError("Offline tokenizer SHA256 verification failed")
    return folder


def prepare_tokenizer(project: Path, revision: str = "main") -> Path:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if not (project / "project.json").is_file():
        raise ValueError("Expected a project folder containing project.json")
    assets = project / "assets"
    if assets.is_symlink():
        raise ValueError("Tokenizer symlinks are not supported")
    if (assets / "tokenizer.json").exists():
        return tokenizer_path(project)
    assets.mkdir(exist_ok=True)
    snapshot = Path(
        snapshot_download(
            TOKENIZER_REPO,
            revision=revision,
            allow_patterns=[
                "tokenizer.json",
                "tokenizer.model",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "config.json",
            ],
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    with tempfile.TemporaryDirectory(prefix="tokenizer-", dir=assets) as temporary:
        output = Path(temporary)
        tokenizer.save_pretrained(output)
        restored = AutoTokenizer.from_pretrained(str(output), local_files_only=True)
        task = json.loads((project / "project.json").read_text())["task"]
        if tokenizer(task)["input_ids"] != restored(task)["input_ids"]:
            raise ValueError("Saved tokenizer changed task tokens")
        files = manifest(output)
        if (assets / "tokenizer").exists():
            raise ValueError("Unverified tokenizer folder already exists")
        shutil.copytree(output, assets / "tokenizer")
    write_json(
        assets / "tokenizer.json",
        {
            "repo_id": TOKENIZER_REPO,
            "revision": snapshot.name,
            "files": files,
        },
    )
    return tokenizer_path(project)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--flashrt", action="store_true", help="Also prepare verified SentencePiece assets"
    )
    args = parser.parse_args()
    project = args.project.resolve()
    print(prepare_tokenizer(project, args.revision))
    if args.flashrt:
        print(prepare_flashrt_tokenizer(project))


if __name__ == "__main__":
    main()
