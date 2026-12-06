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
from typing import Any, Callable

from claude_agent_sdk import create_sdk_mcp_server, tool

from .camera import Camera
from .trace import RunLog, annotate_point, annotate_side
from .vla_policy import VLAPolicy, VLARequest

SERVER_NAME = "robot"


def _text(s: str, is_error: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"content": [{"type": "text", "text": s}]}
    if is_error:
        out["is_error"] = True
    return out


def build_robot_server(
    camera: Camera,
    policy: VLAPolicy,
    log: RunLog,
    max_duration_s: float = 60.0,
    confirm: Callable[[str], bool] | None = None,
    session: dict | None = None,
):
    """confirm: if given, an ask_confirm tool is added and vla_execute is refused until the user said
    yes in the current request (session["confirmed"]; the caller resets it per request)."""
    session = session if session is not None else {}
    views = list(getattr(camera, "views", None) or [camera.name])  # StationCamera: e.g. table, wrist
    main_view = views[0]
    capture_desc = ("Capture the current frame from the robot camera. Returns the image plus its frame_id "
                    "and size. Pixel coordinates: origin top-left, x to the right, y down.")
    capture_schema: dict[str, Any] = {"type": "object", "properties": {}}
    if len(views) > 1:
        capture_desc += (f" Views: {', '.join(views)} (default {main_view}). Only {main_view} frames can be "
                         f"used for vla_execute grasp points; the others are for checking details or results.")
        capture_schema["properties"]["view"] = {"type": "string", "enum": views,
                                                "description": f"camera view, default {main_view}"}

    @tool("camera_capture", capture_desc, capture_schema)
    async def camera_capture(args: dict[str, Any]) -> dict[str, Any]:
        view = args.get("view") or main_view
        try:
            f = await asyncio.to_thread(camera.capture, view) if len(views) > 1 else await asyncio.to_thread(camera.capture)
        except Exception as e:
            log.event("error", source="camera_capture", error=str(e), view=view)
            return _text(f"camera error: {e}", is_error=True)
        w, h = f.display_size
        img_path = log.save_image(f.display_image, "camera", f"t{log.turn:03d}_{f.frame_id}.jpg")
        meta = {"view": view, **f.meta}
        log.event("camera_capture", frame_id=f.frame_id, size=[w, h], native_size=list(f.size),
                  camera=camera.name, image=img_path, **meta)
        return {
            "content": [
                {"type": "text", "text": f"frame_id={f.frame_id} size={w}x{h} view={view}"},
                {"type": "image", "data": f.jpeg_b64(), "mimeType": "image/jpeg"},
            ]
        }

    side_mode = getattr(policy, "target", "point") == "side"
    if side_mode:
        sides = list(policy.sides)
        vla_desc = (f"Run the robot arm's pick motion for one slot: side is {' or '.join(sides)} AS SEEN IN THE "
                    f"{main_view.upper()} CAMERA IMAGE (left = smaller x). The arm grabs whatever stands in that "
                    "slot, so first capture a frame, find which side holds the requested item, then call with "
                    "that side and that frame_id. Blocks until the motion finishes; returns success + message.")
        vla_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "e.g. 'pick up the black tea packet'"},
                "side": {"type": "string", "enum": sides, "description": "slot to pick from, as seen in the image"},
                "frame_id": {"type": "string", "description": "frame you decided the side in; default latest"},
            },
            "required": ["instruction", "side"],
        }
    else:
        vla_desc = ("Run the VLA manipulation policy on the robot arm. Give a short instruction for the policy "
                    "and the grasp point (x, y) in pixels of the frame returned by camera_capture. Blocks until "
                    "the policy finishes and returns success + message. Always capture a frame first.")
        vla_schema = {
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "e.g. 'pick up the red cup'"},
                "x": {"type": "integer", "description": "grasp point x in pixels"},
                "y": {"type": "integer", "description": "grasp point y in pixels"},
                "frame_id": {"type": "string", "description": "frame the point refers to; default latest"},
            },
            "required": ["instruction", "x", "y"],
        }

    @tool("vla_execute", vla_desc, vla_schema)
    async def vla_execute(args: dict[str, Any]) -> dict[str, Any]:
        if confirm is not None and not session.get("confirmed"):
            log.event("error", source="vla_execute", error="not confirmed", args=args)
            return _text("refused: call ask_confirm with the plan and get a yes before moving the arm", True)
        frame = camera.get(args.get("frame_id"))
        if frame is None:
            log.event("error", source="vla_execute", error="no frame", args=args)
            return _text("no frame captured yet (or unknown frame_id); call camera_capture first", True)
        if frame.meta.get("view", main_view) != main_view:
            log.event("error", source="vla_execute", error="not a main-view frame", args=args, view=frame.meta.get("view"))
            return _text(f"frame {frame.frame_id} is from the {frame.meta.get('view')} view; capture the "
                         f"{main_view} view and point in that frame", True)
        w, h = frame.display_size  # Claude points in the (possibly upscaled) image it was shown
        side = None
        if side_mode:
            side = str(args.get("side", "")).lower()
            if side not in sides:
                log.event("error", source="vla_execute", error="bad side", args=args)
                return _text(f"side must be one of {sides}", True)
            x = y = None
            target_native = None
        else:
            x, y = int(args["x"]), int(args["y"])
            if not (0 <= x < w and 0 <= y < h):
                log.event("error", source="vla_execute", error="point outside frame", args=args, size=[w, h])
                return _text(f"point ({x},{y}) outside frame {w}x{h}", True)
            target_native = frame.to_native(x, y)  # policy works on the native frame

        call_id = f"t{log.turn:03d}_{uuid.uuid4().hex[:6]}"
        call_dir = log.path("vla", call_id, ".keep").parent
        req = VLARequest(
            instruction=str(args["instruction"]),
            target_xy=target_native,
            side=side,
            image_size=frame.size,
            frame=frame.image,
            frame_id=frame.frame_id,
            camera=main_view,
            max_duration_s=max_duration_s,
            log_dir=call_dir,
        )
        if side_mode:
            annotated = log.save_image(annotate_side(frame.display_image, side, req.instruction), "vla", call_id, "request.jpg")
        else:
            annotated = log.save_image(annotate_point(frame.display_image, (x, y), req.instruction), "vla", call_id, "request.jpg")
        req_meta = {k: v for k, v in asdict(req).items() if k not in ("frame", "log_dir")}
        log.save_bytes(json.dumps(req_meta, ensure_ascii=False, indent=2).encode(), "vla", call_id, "request.json")
        log.event("vla_request", call_id=call_id, policy=type(policy).__name__, annotated_image=annotated,
                  display_xy=None if side_mode else [x, y], **req_meta)
        where = f"side {side}" if side_mode else f"display ({x},{y}) -> native {target_native}"
        print(f"  🤖 vla_execute: {req.instruction!r} @ {where} frame={frame.frame_id} log={call_id}")

        res = await asyncio.to_thread(policy.run, req, camera.read)

        payload = {"success": res.success, "message": res.message, "duration_s": res.duration_s, **res.extra}
        log.save_bytes(json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode(), "vla", call_id, "result.json")
        log.event("vla_result", call_id=call_id, **payload)
        return _text(json.dumps(payload, ensure_ascii=False, default=str))

    all_tools = [camera_capture, vla_execute]

    if confirm is not None:
        @tool(
            "ask_confirm",
            "Ask the user a short yes/no question (spoken aloud) and wait for the answer. Required "
            "before the first vla_execute of a request: state the exact plan in one sentence.",
            {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
        )
        async def ask_confirm(args: dict[str, Any]) -> dict[str, Any]:
            q = str(args.get("question", ""))
            yes = bool(await asyncio.to_thread(confirm, q))
            session["confirmed"] = session.get("confirmed", False) or yes
            log.event("ask_confirm", question=q, answer="yes" if yes else "no")
            return _text("yes" if yes else "no (do not move the arm)")

        all_tools.append(ask_confirm)

    server = create_sdk_mcp_server(name=SERVER_NAME, version="0.1.0", tools=all_tools)
    tool_names = [f"mcp__{SERVER_NAME}__{t.name}" for t in all_tools]
    return server, tool_names
