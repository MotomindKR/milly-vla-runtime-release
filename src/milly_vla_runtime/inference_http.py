"""Loopback inference console for a directly connected RTX 5080 PC."""

from __future__ import annotations

import asyncio
import io
import re
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from .inference_core import DirectInference


def inference_server(
    controller: DirectInference,
    port: int,
    assets: Path,
    *,
    projects: Callable[[], list[dict[str, Any]]],
    read_status: Callable[[], dict[str, Any]],
    extra_command: Callable[[str, dict[str, Any]], None] | None = None,
) -> Any:
    from aiohttp import web
    from PIL import Image

    Image.preinit()

    @web.middleware
    async def local_requests(request: Any, handler: Any) -> Any:
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if request.host not in hosts:
            raise web.HTTPForbidden(text="loopback Host required")
        origin = request.headers.get("Origin")
        if origin and origin not in {f"http://{host}" for host in hosts}:
            raise web.HTTPForbidden(text="same-origin requests only")
        if request.method != "GET" and request.headers.get("X-Milly-Request") != "1":
            raise web.HTTPForbidden(text="operator request header required")
        try:
            response = await handler(request)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            response = web.json_response({"error": str(error)}, status=400)
        if not response.prepared:
            response.headers.update(
                {
                    "Cache-Control": "no-store",
                    "X-Frame-Options": "DENY",
                    "X-Content-Type-Options": "nosniff",
                }
            )
        return response

    app = web.Application(middlewares=[local_requests], client_max_size=8192)

    async def index(request: Any) -> Any:
        return web.FileResponse(assets / "index.html")

    async def catalog(request: Any) -> Any:
        return web.json_response(await asyncio.to_thread(projects))

    async def status(request: Any) -> Any:
        return web.json_response(read_status())

    async def camera_options(request: Any) -> Any:
        return web.json_response(controller.camera_options())

    async def command(request: Any) -> Any:
        body = await request.json()
        action = body["action"]
        owner = str(body.get("owner", ""))
        if action != "stop" and not re.fullmatch(r"[A-Za-z0-9-]{8,80}", owner):
            raise ValueError("Invalid operator ID")
        if action == "preview_cameras":
            result = await asyncio.to_thread(
                controller.preview_cameras, body["base"], body.get("gripper", "")
            )
            return web.json_response(result)
        if action == "assign_cameras":
            controller.assign_cameras(body["base"], body.get("gripper", ""), body["token"])
        elif action == "prepare":
            controller.prepare(owner, str(body["project"]), str(body["checkpoint"]))
        elif action == "start":
            if controller.status().get("selection") != f"{body['project']} / {body['checkpoint']}":
                raise ValueError("선택한 체크포인트의 모델 준비를 먼저 실행하세요.")
            if type(body.get("shadow")) is not bool:
                raise ValueError("shadow must be a boolean")
            required = body.get("require_camera_confirmation", False)
            if type(required) is not bool:
                raise ValueError("require_camera_confirmation must be a boolean")
            controller.start(owner, shadow=body["shadow"], require_camera_confirmation=required)
        elif action == "stop":
            controller.stop()
        elif action == "confirm_cameras":
            controller.confirm_cameras(owner)
        elif extra_command is not None:
            extra_command(owner, body)
        else:
            raise ValueError("Unknown action")
        return web.json_response(read_status(), status=202)

    async def heartbeat(request: Any) -> Any:
        # Require an Origin on WebSocket, since GET has no operator header.
        if not request.headers.get("Origin"):
            raise web.HTTPForbidden(text="WebSocket Origin required")
        owner = request.query.get("owner", "")
        if not re.fullmatch(r"[A-Za-z0-9-]{8,80}", owner):
            raise web.HTTPBadRequest()
        ws = web.WebSocketResponse(max_msg_size=1024)
        await ws.prepare(request)
        sequence = 0
        try:
            while not ws.closed:
                sequence += 1
                await ws.send_json({"sequence": sequence})
                reply = await asyncio.wait_for(ws.receive_json(), timeout=1.5)
                if not isinstance(reply, dict) or reply.get("sequence") != sequence:
                    break
                controller.heartbeat(owner)
                await asyncio.sleep(0.4)
        except (TimeoutError, ValueError, TypeError, ConnectionError):
            pass
        finally:
            await ws.close()
        return ws

    def jpeg(name: str) -> bytes:
        frame = controller.preview_frame(name)
        if frame is None:
            raise ValueError("Camera not active")
        stream = io.BytesIO()
        Image.fromarray(frame.rgb).save(stream, format="JPEG", quality=85)
        return stream.getvalue()

    async def preview(request: Any) -> Any:
        return web.Response(
            body=await asyncio.to_thread(jpeg, request.match_info["name"]),
            content_type="image/jpeg",
        )

    async def cleanup(app: Any) -> None:
        await asyncio.to_thread(controller.close)

    async def expire_idle_cameras() -> None:
        while True:
            await asyncio.sleep(1)
            await asyncio.to_thread(controller.expire_preview)

    async def preview_lifetime(app: Any) -> AsyncIterator[None]:
        task = asyncio.create_task(expire_idle_cameras())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app.router.add_get("/", index)
    app.router.add_get("/api/projects", catalog)
    app.router.add_get("/api/status", status)
    app.router.add_get("/api/cameras", camera_options)
    app.router.add_post("/api/command", command)
    app.router.add_get("/api/heartbeat", heartbeat)
    app.router.add_get("/api/preview/{name}", preview)
    app.router.add_static("/assets/", assets)
    if controller.live_preview:
        app.cleanup_ctx.append(preview_lifetime)
    app.on_cleanup.append(cleanup)
    return app
