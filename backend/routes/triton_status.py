# -*- coding: utf-8 -*-
"""Triton 显存与模型状态页、查询、加载、卸载。"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.tools.MESSAGE_DICT import RetCode, RetDesc
from backend.tools.triton_status_monitor import (
    LOG_PATH,
    collect_snapshot,
    latest_snapshot,
    read_history,
)
from config import TRITON_ENDPOINTS, triton_status_switch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PAGE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "triton_status.html")
_MANIFEST_PATH = os.path.join(_ROOT, "manifest.json")

router = APIRouter(tags=["Triton 状态"])


class ModelOpBody(BaseModel):
    name: str = Field(..., min_length=1)
    gpu_id: int = 0


def _load_manifest() -> dict[str, Any]:
    if not os.path.isfile(_MANIFEST_PATH):
        return {}
    try:
        with open(_MANIFEST_PATH, encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="failed to read manifest.json") from exc
    return payload if isinstance(payload, dict) else {}


def _manifest_models() -> list[dict[str, Any]]:
    payload = _load_manifest()
    models = payload.get("models") or []
    rows: list[dict[str, Any]] = []
    if not isinstance(models, list):
        return rows
    for item in models:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        depends = item.get("depends_on") or []
        if isinstance(depends, str):
            depends = [depends]
        rows.append(
            {
                "name": name,
                "dpi": item.get("dpi") or "",
                "slide_type": item.get("slide_type") or [],
                "task": item.get("task") or [],
                "depends_on": [str(x) for x in depends if str(x).strip()],
                "memory_usage_gb": item.get("memory-usage-gb") or "",
                "version": item.get("version") or "",
            }
        )
    return rows


def _gpu_row(snapshot: dict[str, Any], gpu_id: int) -> dict[str, Any] | None:
    for gpu in snapshot.get("gpus") or []:
        if int(gpu.get("gpu_id", -1)) == int(gpu_id):
            return gpu
    return None


def _normalize_gpu_id(gpu_id: int) -> int:
    if gpu_id < 0 or gpu_id >= len(TRITON_ENDPOINTS):
        raise HTTPException(status_code=400, detail="gpu_id 超出范围")
    return gpu_id


def _require_enabled() -> None:
    if not triton_status_switch:
        raise HTTPException(status_code=404, detail="Triton 状态页已关闭")


@router.get("/triton-status")
def triton_status_page():
    _require_enabled()
    if not os.path.isfile(_PAGE_PATH):
        raise HTTPException(status_code=404, detail="triton_status.html missing")
    return FileResponse(_PAGE_PATH, media_type="text/html; charset=utf-8")


@router.get("/api/v1/triton_status/current")
def current_status(gpu_id: Optional[int] = Query(default=None)):
    _require_enabled()
    snapshot = collect_snapshot()
    models = _manifest_models()
    loaded_by_gpu: dict[int, set[str]] = {}
    for gpu in snapshot.get("gpus") or []:
        loaded_by_gpu[int(gpu.get("gpu_id", 0))] = set(gpu.get("models") or [])
    selected = None if gpu_id is None else _normalize_gpu_id(int(gpu_id))
    view_loaded = set()
    if selected is None:
        for names in loaded_by_gpu.values():
            view_loaded |= names
    else:
        view_loaded = loaded_by_gpu.get(selected, set())
    catalog = []
    known = {row["name"] for row in models}
    for row in models:
        item = dict(row)
        item["loaded"] = row["name"] in view_loaded
        item["in_manifest"] = True
        catalog.append(item)
    extras = sorted(name for name in view_loaded if name not in known)
    for name in extras:
        catalog.append(
            {
                "name": name,
                "dpi": "",
                "slide_type": [],
                "task": [],
                "depends_on": [],
                "memory_usage_gb": "",
                "version": "",
                "loaded": True,
                "in_manifest": False,
            }
        )
    payload = _load_manifest()
    return {
        "ret_code": RetCode.API_SUCCESS.value,
        "ret_desc": RetDesc.API_SUCCESS.value,
        "log_path": LOG_PATH,
        "manifest_version": payload.get("version") or "",
        "manifest_name": payload.get("name") or "",
        "snapshot": snapshot,
        "cached": latest_snapshot(),
        "models": catalog,
        "gpu_count": len(TRITON_ENDPOINTS),
        "gpus": [
            {
                "gpu_id": i,
                "name": endpoint.get("name") or f"triton_gpu{i}",
                "gpu_uuid": endpoint.get("gpu_uuid") or "",
            }
            for i, endpoint in enumerate(TRITON_ENDPOINTS)
        ],
    }


@router.get("/api/v1/triton_status/history")
def history_status(
    hours: float = Query(default=6.0, ge=0.1, le=48.0),
    gpu_id: Optional[int] = Query(default=None),
    after: Optional[str] = Query(default=None),
):
    _require_enabled()
    selected = None if gpu_id is None else _normalize_gpu_id(int(gpu_id))
    rows = read_history(hours=hours, gpu_id=selected, after=after)
    last_ts = rows[-1]["ts"] if rows else (after or "")
    return {
        "ret_code": RetCode.API_SUCCESS.value,
        "ret_desc": RetDesc.API_SUCCESS.value,
        "hours": hours,
        "after": after or "",
        "cursor": last_ts,
        "count": len(rows),
        "log_path": LOG_PATH,
        "samples": rows,
    }


def _ensure_with_deps(name: str, gpu_id: int) -> tuple[bool, str]:
    from backend.tools.model_control import ensure_model_loaded

    catalog = {row["name"]: row for row in _manifest_models()}
    order: list[str] = []
    seen: set[str] = set()

    def walk(model_name: str) -> None:
        if model_name in seen:
            return
        seen.add(model_name)
        spec = catalog.get(model_name) or {}
        for dep in spec.get("depends_on") or []:
            walk(str(dep))
        order.append(model_name)

    walk(name)
    for model_name in order:
        ok, msg = ensure_model_loaded(model_name, gpu_id=gpu_id)
        if not ok:
            return False, f"{model_name}: {msg}"
    return True, ""


@router.post("/api/v1/triton_status/load")
def load_one(body: ModelOpBody):
    _require_enabled()
    gpu_id = _normalize_gpu_id(int(body.gpu_id))
    name = body.name.strip()
    known = {row["name"] for row in _manifest_models()}
    if name not in known:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": f"manifest.json 中没有模型 {name}",
            "reason": f"manifest.json 中没有模型 {name}",
        }
    ok, msg = _ensure_with_deps(name, gpu_id)
    snapshot = collect_snapshot()
    gpu = _gpu_row(snapshot, gpu_id) or {}
    if not ok:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": msg,
            "reason": msg,
            "snapshot": snapshot,
            "loaded": name in set(gpu.get("models") or []),
        }
    return {
        "ret_code": RetCode.API_SUCCESS.value,
        "ret_desc": RetDesc.API_SUCCESS.value,
        "name": name,
        "gpu_id": gpu_id,
        "snapshot": snapshot,
        "loaded": name in set(gpu.get("models") or []),
    }


@router.post("/api/v1/triton_status/unload")
def unload_one(body: ModelOpBody):
    from backend.tools.model_control import unload_model

    _require_enabled()
    gpu_id = _normalize_gpu_id(int(body.gpu_id))
    name = body.name.strip()
    ok, msg = unload_model(name, gpu_id=gpu_id)
    snapshot = collect_snapshot()
    gpu = _gpu_row(snapshot, gpu_id) or {}
    if not ok:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": msg,
            "reason": msg,
            "snapshot": snapshot,
            "loaded": name in set(gpu.get("models") or []),
        }
    return {
        "ret_code": RetCode.API_SUCCESS.value,
        "ret_desc": RetDesc.API_SUCCESS.value,
        "name": name,
        "gpu_id": gpu_id,
        "snapshot": snapshot,
        "loaded": name in set(gpu.get("models") or []),
    }
