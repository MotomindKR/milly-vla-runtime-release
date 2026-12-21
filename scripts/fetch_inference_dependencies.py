"""Fetch the two public repositories used by the standalone inference release."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party"
REVISIONS = {
    "motomind_milly_sdk_release": "41e24b266dfabf9427d3cb84e61a0dea92e143cc",
    "FlashRT": "001f3355bc743c9b5610a11cb9e75512c1ac33ca",
}


def verify(folder: Path, revision: str) -> None:
    git = ["git", "-C", str(folder)]
    if not (folder / ".git").exists() or (
        subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != revision
    ):
        raise ValueError(f"{folder}의 버전을 확인하세요. 필요한 커밋은 {revision}입니다.")
    if subprocess.run([*git, "diff", "--quiet", "HEAD", "--"]).returncode:
        raise ValueError(f"{folder}에 변경된 파일이 있습니다. 기존 폴더는 그대로 둡니다.")


def fetch(name: str, revision: str) -> None:
    target = THIRD_PARTY / name
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(f"{target} 경로에 실제 폴더가 필요합니다.")
    if target.is_dir() and any(target.iterdir()):
        verify(target, revision)
        print(f"기존 버전 사용  {name}  {revision[:12]}")
        return

    print(f"다운로드  {name}  {revision[:12]}", flush=True)
    with tempfile.TemporaryDirectory(dir=THIRD_PARTY) as staging:
        folder = Path(staging) / name
        url = f"https://github.com/MotomindKR/{name}.git"
        subprocess.run(["git", "init", "-q", str(folder)], check=True)
        git = ["git", "-C", str(folder)]
        subprocess.run([*git, "remote", "add", "origin", url], check=True)
        subprocess.run(
            [*git, "fetch", "--depth=1", "--no-tags", "origin", revision],
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            check=True,
        )
        subprocess.run([*git, "checkout", "-q", "--detach", revision], check=True)
        verify(folder, revision)
        folder.rename(target)


if __name__ == "__main__":
    try:
        THIRD_PARTY.mkdir(exist_ok=True)
        for name, revision in REVISIONS.items():
            fetch(name, revision)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"의존성 준비 실패  {error}") from error
