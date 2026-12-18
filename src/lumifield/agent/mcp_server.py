"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for LumiField."""
from __future__ import annotations

import base64
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from typing import Any, TextIO

from .. import __version__
from ..variation import world_plan_json_schema
from .llm import load_skill_knowledge
from .tools import LumiFieldToolbox

MCP_PROTOCOL_VERSION = "2024-11-05"
_SUPPORTED_PROTOCOL_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18"})


class LumiFieldMCPServer:
    """Pure-Python JSON-RPC 2.0 MCP server exposing LumiField tools & skill resources."""

    def __init__(
        self,
        work_dir: str | Path = "./lumifield_mcp_work",
        *,
        sim_backend: str = "auto",
        auto_sim: bool = False,
        default_square_m: float = 64.0,
    ) -> None:
        self.toolbox = LumiFieldToolbox(
            work_dir,
            sim_backend=sim_backend,
            auto_sim=auto_sim,
            default_square_m=default_square_m,
        )

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request dict and return response dict (or None for notifications)."""
        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = req.get("params") or {}

        # Notifications have no id and require no reply
        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                req_ver = str(params.get("protocolVersion", MCP_PROTOCOL_VERSION))
                negotiated = req_ver if req_ver in _SUPPORTED_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSION
                result: dict[str, Any] = {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": "lumifield-mcp",
                        "version": __version__,
                    },
                }
                return {"jsonrpc": "2.0", "id": req_id, "result": result}

            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}

            if method == "prompts/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": self.toolbox.tool_schemas()},
                }

            if method == "tools/call":
                tool_name = str(params.get("name", ""))
                args = params.get("arguments") or {}
                with redirect_stdout(sys.stderr):
                    resp = self.toolbox.invoke(tool_name, args)
                payload = resp.to_dict()
                img_paths: list[str] = []
                if isinstance(payload.get("data"), dict) and "_mcp_images" in payload["data"]:
                    img_paths = list(payload["data"].pop("_mcp_images") or [])
                content_blocks: list[dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": json.dumps(payload, ensure_ascii=False, indent=2),
                    }
                ]
                for img_p in img_paths:
                    p = Path(img_p)
                    if p.is_file():
                        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                        content_blocks.append({"type": "image", "data": b64, "mimeType": mime})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": content_blocks,
                        "isError": not resp.ok,
                    },
                }

            if method == "resources/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "resources": [
                            {
                                "uri": "lumifield://skill/scene-compiler",
                                "name": "LumiField Procedural Outdoor Scene Compiler Skill",
                                "mimeType": "text/markdown",
                            },
                            {
                                "uri": "lumifield://schema/world-plan",
                                "name": "LumiField WorldPlan JSON Schema (Draft 2020-12)",
                                "mimeType": "application/schema+json",
                            },
                        ]
                    },
                }

            if method == "resources/read":
                uri = str(params.get("uri", ""))
                if uri == "lumifield://skill/scene-compiler":
                    text = load_skill_knowledge()
                    mime = "text/markdown"
                elif uri == "lumifield://schema/world-plan":
                    text = json.dumps(world_plan_json_schema(), indent=2)
                    mime = "application/schema+json"
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"contents": [{"uri": uri, "mimeType": mime, "text": text}]},
                }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }

    def serve_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> int:
        """Serve newline-delimited JSON-RPC 2.0 requests over stdio until EOF."""
        src = in_stream if in_stream is not None else sys.stdin
        dst = out_stream if out_stream is not None else sys.stdout
        try:
            for raw_line in src:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except json.JSONDecodeError as exc:
                    err = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                    dst.write(json.dumps(err) + "\n")
                    dst.flush()
                    continue
                reply = self.handle_request(req)
                if reply is not None:
                    dst.write(json.dumps(reply, ensure_ascii=False) + "\n")
                    dst.flush()
        finally:
            self.toolbox.close()
        return 0
