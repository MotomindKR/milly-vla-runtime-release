"""Run the orange block task with one Milly and local USB cameras."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Any

from .checkpoint import inspect_checkpoint
from .inference_core import (
    CAMERAS,
    DirectInference,
    HardwareLease,
    camera_configs,
    validated_project,
)
from .inference_http import inference_server
from .inference_projects import InferenceProjects
from .offline_assets import flashrt_tokenizer_path
from .sdk_follower import JOINTS, compatible_inference_sdk, release_identity, verify_release
from .vectors import vector

STATUS_FIELDS = (
    "state",
    "busy",
    "gpu_busy",
    "prepared",
    "can_start",
    "owner",
    "allow_motion",
    "select_cameras",
    "assigned_cameras",
    "selection",
    "demo",
    "catalog_only",
    "engine",
    "precision",
    "error",
    "steps",
    "inference_ms",
    "elapsed_s",
    "measured",
    "target",
    "shadow",
)


def single_projects(store: InferenceProjects) -> list[dict[str, Any]]:
    return [
        project
        for project in store.catalog()
        if isinstance(project.get("start_position"), list) and len(project["start_position"]) == 7
    ]


def create_app(controller: DirectInference, port: int = 8115) -> Any:
    def projects() -> list[dict[str, Any]]:
        items = (
            [controller.demo_project()] if controller.demo else single_projects(controller.store)
        )
        return [
            dict(
                id=p["id"],
                task=p.get("task", ""),
                checkpoints=[{"step": c["step"]} for c in p["checkpoints"]],
            )
            for p in items
        ]

    def read_status() -> dict[str, Any]:
        state = controller.status()
        return {key: state.get(key) for key in STATUS_FIELDS} | {
            "can_zero": state["can_zero"]
            and state["busy"]
            and state["state"] in {"hold", "approach", "running"}
            and state.get("shadow") is False
        }

    def motion_command(owner: str, body: dict[str, Any]) -> None:
        action = body["action"]
        if action not in ("zero", "resume"):
            raise ValueError("Unknown action")
        with controller.lock:
            state = read_status()
            if state["selection"] != f"{body['project']} / {body['checkpoint']}":
                raise ValueError("실행 중인 프로젝트와 체크포인트를 확인하세요.")
            if not state["busy"] or owner != state["owner"] or state["shadow"] is not False:
                raise ValueError("추론을 시작한 탭에서만 실행할 수 있습니다.")
            if action == "zero":
                if not state["can_zero"]:
                    raise ValueError("추론 실행 중에만 Zero 자세로 이동할 수 있습니다.")
                controller.return_zero(owner)
            else:
                if state["state"] != "zero_hold":
                    raise ValueError("Zero 자세를 유지할 때만 추론을 재개할 수 있습니다.")
                controller.check_operator()
                controller.start(owner, shadow=False)

    return inference_server(
        controller,
        port,
        Path(__file__).with_name("orange_web"),
        projects=projects,
        read_status=read_status,
        extra_command=motion_command,
    )


def discover_milly(release: Path) -> str:
    setup = release / "scripts/set_can_interface.sh"
    if not setup.is_file():
        raise ValueError("Milly SDK 폴더의 scripts/set_can_interface.sh를 찾지 못했습니다.")
    verify_release(release)
    from motomind_milly import list_robots

    subprocess.run(["bash", str(setup)], check=True)
    try:
        robots = list_robots(interfaces=["can0"])
    except Exception as error:
        raise RuntimeError("can0에서 Milly를 검색하지 못했습니다.") from error
    if len(robots) != 1 or robots[0].interface != "can0":
        raise ValueError("can0에 Milly 한 대만 연결하고 전원과 케이블을 확인하세요.")
    robot = robots[0]
    if robot.product_id_error or not re.fullmatch(r"MILLY_[A-Za-z0-9]{1,10}", robot.name or ""):
        raise ValueError("can0에 연결된 Milly의 제품번호를 확인할 수 없습니다.")
    return str(robot.name)


def check_projects(store: InferenceProjects) -> None:
    checked = 0
    for item in single_projects(store):
        name = item["id"]
        if not item["checkpoints"]:
            raise ValueError(f"{name}의 manifests/와 모델 폴더에 같은 step이 있어야 합니다.")
        flashrt_tokenizer_path(store.directory(name))
        for checkpoint in item["checkpoints"]:
            step = checkpoint["step"]
            print(f"검사 중  {name} / {step}", flush=True)
            project, path = store.resolve(name, step)
            validated_project(project)
            camera_configs(project, require_devices=False)
            collection = project["collection"]
            if not compatible_inference_sdk(collection["sdk"], release_identity()):
                raise ValueError("프로젝트와 Milly SDK 버전이 호환되지 않습니다.")
            if tuple(collection["sdk_profile"]["joint_names"]) != JOINTS:
                raise ValueError("프로젝트 관절 순서를 확인하세요.")
            for key in ("kp", "kd"):
                gains = vector(collection[key], 7, key)
                if min(gains) < 0:
                    raise ValueError(f"Invalid {key}")
                print(f"  {key.upper()} = {list(gains)}")
            model = inspect_checkpoint(path)
            if (
                model.state_dimension != 7
                or set(model.image_features) != set(CAMERAS)
                or model.chunk_size != 50
            ):
                raise ValueError("Milly 한 대의 BASE + GRIPPER, 50 step 모델이 필요합니다.")
            checked += 1
    if not checked:
        raise ValueError(f"{store.root}/<프로젝트>/project.json과 체크포인트를 확인하세요.")
    print("체크포인트와 토크나이저 파일 검사 완료")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="./run_put_orange_block_into_box_inference.sh",
        description="Milly 한 대로 주황 블록을 상자에 넣습니다.",
        epilog="설치 전용  --setup  환경 설치 및 빌드    --download-only  SDK와 FlashRT 받기",
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="합성 영상과 모의 추론으로 화면 연습")
    mode.add_argument("--catalog-only", action="store_true", help="장치 없이 프로젝트 목록만 보기")
    mode.add_argument("--check", action="store_true", help="장치 없이 추론용 파일 확인 후 종료")
    mode.add_argument(
        "--shadow-only", action="store_true", help="실제 장치에서 움직임 없이 추론만 허용"
    )
    parser.add_argument("--projects-root", type=Path, default=Path("projects"))
    parser.add_argument(
        "--release",
        type=Path,
        default=os.getenv("MILLY_RELEASE", "third_party/motomind_milly_sdk_release"),
    )
    parser.add_argument("--base-camera", default=os.getenv("BASE_CAMERA"))
    parser.add_argument("--gripper-camera", default=os.getenv("GRIPPER_CAMERA"))
    parser.add_argument(
        "--flashrt-precision",
        choices=("fp8", "bf16"),
        default=os.getenv("MILLY_FLASHRT_PRECISION", "fp8"),
    )
    parser.add_argument("--port", type=int, default=8115)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be in 1024..65535")
    if args.gripper_camera and args.gripper_camera == args.base_camera:
        parser.error("BASE와 GRIPPER에 같은 카메라를 지정할 수 없습니다.")
    store = InferenceProjects(args.projects_root)
    try:
        if args.check:
            check_projects(store)
            return
        from aiohttp import web

        product_id = None
        if not args.demo and not args.catalog_only:
            with closing(HardwareLease()):
                product_id = discover_milly(args.release)
        hints = (args.base_camera or "", args.gripper_camera or "")
        controller = DirectInference(
            store,
            release=args.release,
            demo=args.demo,
            catalog_only=args.catalog_only,
            product_id=product_id,
            allow_motion=bool(product_id) and not args.shadow_only,
            select_cameras=True,
            live_preview=True,
            camera_devices=hints if any(hints) else None,
            arm_target_jump_rad=0.6,
            engine="flashrt",
            flashrt_precision=args.flashrt_precision,
        )
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))
    print(f"Milly Inference   http://127.0.0.1:{args.port}", flush=True)
    web.run_app(create_app(controller, args.port), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
