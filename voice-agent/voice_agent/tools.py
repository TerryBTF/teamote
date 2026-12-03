"""In-process MCP tools (Claude Agent SDK `create_sdk_mcp_server`): camera + vla_policy.

They run inside this Python process (no separate MCP server process / stdio), so
they behave like plain function calls but Claude sees them as MCP tools:
    mcp__robot__camera_capture
    mcp__robot__vla_execute

Every call is written to the RunLog: camera frames as JPEGs, VLA requests with the
grasp point drawn on the frame, and VLA results.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import asdict
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from .camera import Camera
from .trace import RunLog, annotate_point
from .vla_policy import VLAPolicy, VLARequest

SERVER_NAME = "robot"


def _text(s: str, is_error: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"content": [{"type": "text", "text": s}]}
    if is_error:
        out["is_error"] = True
    return out


def build_robot_server(camera: Camera, policy: VLAPolicy, log: RunLog, max_duration_s: float = 60.0):
    @tool(
        "camera_capture",
        "Capture the current frame from the camera. Returns the image plus its frame_id and "
        "size. Pixel coordinates: origin top-left, x to the right, y down.",
        {"type": "object", "properties": {}},
    )
    async def camera_capture(args: dict[str, Any]) -> dict[str, Any]:
        try:
            f = await asyncio.to_thread(camera.capture)
        except Exception as e:
            log.event("error", source="camera_capture", error=str(e))
            return _text(f"camera error: {e}", is_error=True)
        w, h = f.display_size
        img_path = log.save_image(f.display_image, "camera", f"t{log.turn:03d}_{f.frame_id}.jpg")
        log.event("camera_capture", frame_id=f.frame_id, size=[w, h], native_size=list(f.size),
                  camera=camera.name, image=img_path, **f.meta)
        return {
            "content": [
                {"type": "text", "text": f"frame_id={f.frame_id} size={w}x{h} camera={camera.name}"},
                {"type": "image", "data": f.jpeg_b64(), "mimeType": "image/jpeg"},
            ]
        }

    @tool(
        "vla_execute",
        "Run the VLA manipulation policy on the robot arm. Give a short instruction for the policy "
        "and the grasp point (x, y) in pixels of the frame returned by camera_capture. Blocks until "
        "the policy finishes and returns success + message. Always capture a frame first.",
        {
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "e.g. 'pick up the red cup'"},
                "x": {"type": "integer", "description": "grasp point x in pixels"},
                "y": {"type": "integer", "description": "grasp point y in pixels"},
                "frame_id": {"type": "string", "description": "frame the point refers to; default latest"},
            },
            "required": ["instruction", "x", "y"],
        },
    )
    async def vla_execute(args: dict[str, Any]) -> dict[str, Any]:
        frame = camera.get(args.get("frame_id"))
        if frame is None:
            log.event("error", source="vla_execute", error="no frame", args=args)
            return _text("no frame captured yet (or unknown frame_id); call camera_capture first", True)
        w, h = frame.display_size  # Claude points in the (possibly upscaled) image it was shown
        x, y = int(args["x"]), int(args["y"])
        if not (0 <= x < w and 0 <= y < h):
            log.event("error", source="vla_execute", error="point outside frame", args=args, size=[w, h])
            return _text(f"point ({x},{y}) outside frame {w}x{h}", True)

        call_id = f"t{log.turn:03d}_{uuid.uuid4().hex[:6]}"
        call_dir = log.path("vla", call_id, ".keep").parent
        nx, ny = frame.to_native(x, y)  # policy works on the native frame
        req = VLARequest(
            instruction=str(args["instruction"]),
            target_xy=(nx, ny),
            image_size=frame.size,
            frame=frame.image,
            frame_id=frame.frame_id,
            camera=camera.name,
            max_duration_s=max_duration_s,
            log_dir=call_dir,
        )
        annotated = log.save_image(annotate_point(frame.display_image, (x, y), req.instruction), "vla", call_id, "request.jpg")
        req_meta = {k: v for k, v in asdict(req).items() if k not in ("frame", "log_dir")}
        log.save_bytes(json.dumps(req_meta, ensure_ascii=False, indent=2).encode(), "vla", call_id, "request.json")
        log.event("vla_request", call_id=call_id, policy=type(policy).__name__, annotated_image=annotated,
                  display_xy=[x, y], **req_meta)
        print(f"  🤖 vla_execute: {req.instruction!r} @ display ({x},{y}) -> native ({nx},{ny}) "
              f"frame={frame.frame_id} log={call_id}")

        res = await asyncio.to_thread(policy.run, req, camera.read)

        payload = {"success": res.success, "message": res.message, "duration_s": res.duration_s, **res.extra}
        log.save_bytes(json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode(), "vla", call_id, "result.json")
        log.event("vla_result", call_id=call_id, **payload)
        return _text(json.dumps(payload, ensure_ascii=False, default=str))

    server = create_sdk_mcp_server(name=SERVER_NAME, version="0.1.0", tools=[camera_capture, vla_execute])
    tool_names = [f"mcp__{SERVER_NAME}__camera_capture", f"mcp__{SERVER_NAME}__vla_execute"]
    return server, tool_names
