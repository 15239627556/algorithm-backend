# -*- coding: utf-8 -*-
"""每 5 秒向 Triton 查询剩余显存和已加载模型，写入 logs/triton_status.log。"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from typing import Any

from config import TRITON_ENDPOINTS, get_triton_endpoint

logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LOG_DIR = os.path.join(_ROOT, "logs")
LOG_PATH = os.path.join(_LOG_DIR, "triton_status.log")
_LOCK_PATH = os.path.join(_LOG_DIR, "triton_status.lock")
_INTERVAL_S = float(os.environ.get("TRITON_STATUS_INTERVAL_S", "5"))
_QUERY_TIMEOUT_S = float(os.environ.get("TRITON_STATUS_TIMEOUT_S", "3"))
# 与 app.log 相同：单文件上限 10MB，备份 5 个（当前文件 + .1 … .5）
_MAX_BYTES = 10 * 1024 * 1024
_BACKUP_COUNT = 5
_NV_GPU_MEMORY_LINE = re.compile(
    r"^(nv_gpu_memory_(?:total|used)_bytes)(?:\{([^}]*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)
_GPU_UUID_RE = re.compile(r'gpu_uuid="([^"]*)"')
_GPU_ID_RE = re.compile(r'\bgpu="([^"]*)"')

_stop = threading.Event()
_thread: threading.Thread | None = None
_start_lock = threading.Lock()
_latest_lock = threading.Lock()
_latest: dict[str, Any] | None = None


class _TryLock:
    """跨进程非阻塞锁。持有者退出后操作系统会释放。"""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fh: Any = None

    def acquire(self) -> bool:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fh = open(self.path, "a+b")
        try:
            if fh.seek(0, os.SEEK_END) == 0:
                fh.write(b"\0")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self._fh = fh
        return True

    def release(self) -> None:
        fh = self._fh
        if fh is None:
            return
        self._fh = None
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            fh.close()


def _http_get(url: str, timeout: float) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return True, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:
            body = str(e)
        return False, f"HTTP {e.code}: {body}"
    except Exception as e:
        return False, _friendly_error(e)


def _http_post(url: str, body: bytes, timeout: float) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = str(e)
        return False, f"HTTP {e.code}: {err_body}"
    except Exception as e:
        return False, _friendly_error(e)


def _friendly_error(exc: Exception) -> str:
    text = str(exc)
    if "getaddrinfo failed" in text or "Name or service not known" in text:
        return "无法解析 Triton 地址"
    if "timed out" in text.lower() or "timeout" in text.lower():
        return "Triton 请求超时"
    return text


def _series_key(labels: str) -> str:
    uuid = _GPU_UUID_RE.search(labels or "")
    if uuid:
        return uuid.group(1)
    gpu = _GPU_ID_RE.search(labels or "")
    if gpu:
        return gpu.group(1)
    return labels or ""


def parse_gpu_memory(metrics_text: str, gpu_uuid: str) -> dict[str, float] | None:
    """从 Triton /metrics 取出指定卡的总显存、已用、剩余（GB）。"""
    totals: dict[str, float] = {}
    useds: dict[str, float] = {}
    for raw in metrics_text.splitlines():
        match = _NV_GPU_MEMORY_LINE.match(raw.strip())
        if not match:
            continue
        name, labels, value = match.group(1), match.group(2) or "", float(match.group(3))
        key = _series_key(labels)
        if name.endswith("total_bytes"):
            totals[key] = value
        else:
            useds[key] = value
    if not totals:
        return None
    want = (gpu_uuid or "").strip()
    key = ""
    if want:
        if want not in totals:
            return None
        key = want
    elif len(totals) == 1:
        key = next(iter(totals))
    else:
        return None
    total = totals[key]
    used = useds.get(key, 0.0)
    scale = 1024 ** 3
    return {
        "mem_total_gb": round(total / scale, 3),
        "mem_used_gb": round(used / scale, 3),
        "mem_free_gb": round(max(0.0, total - used) / scale, 3),
    }


def _query_ready_models(gpu_id: int) -> tuple[bool, list[str], str]:
    endpoint = get_triton_endpoint(gpu_id)
    base = str(endpoint.get("http_url") or "").rstrip("/")
    url = f"{base}/v2/repository/index"
    ok, msg = _http_post(url, json.dumps({"ready": True}).encode(), _QUERY_TIMEOUT_S)
    if not ok:
        return False, [], msg
    try:
        data = json.loads(msg)
        names = sorted(
            str(item.get("name"))
            for item in data
            if isinstance(item, dict) and item.get("state") == "READY" and item.get("name")
        )
        return True, names, ""
    except Exception as e:
        return False, [], f"parse repository index: {e}"


def _query_gpu_memory(gpu_id: int) -> tuple[bool, dict[str, float] | None, str]:
    endpoint = get_triton_endpoint(gpu_id)
    ip = str(endpoint.get("ip") or "127.0.0.1")
    port = int(endpoint.get("metrics_port") or 8002)
    url = f"http://{ip}:{port}/metrics"
    ok, text = _http_get(url, _QUERY_TIMEOUT_S)
    if not ok:
        return False, None, text
    parsed = parse_gpu_memory(text, str(endpoint.get("gpu_uuid") or ""))
    if parsed is None:
        return False, None, "metrics 中没有这张卡的显存"
    return True, parsed, ""


def collect_gpu_status(gpu_id: int) -> dict[str, Any]:
    endpoint = get_triton_endpoint(gpu_id)
    models_box: dict[str, Any] = {}
    mem_box: dict[str, Any] = {}

    def load_models() -> None:
        models_box["value"] = _query_ready_models(gpu_id)

    def load_memory() -> None:
        mem_box["value"] = _query_gpu_memory(gpu_id)

    t_models = threading.Thread(target=load_models, daemon=True)
    t_memory = threading.Thread(target=load_memory, daemon=True)
    t_models.start()
    t_memory.start()
    t_models.join()
    t_memory.join()
    models_ok, models, models_err = models_box["value"]
    mem_ok, memory, mem_err = mem_box["value"]
    errors = []
    for item in (models_err, mem_err):
        if item and item not in errors:
            errors.append(item)
    row: dict[str, Any] = {
        "gpu_id": gpu_id,
        "name": endpoint.get("name") or f"triton_gpu{gpu_id}",
        "gpu_uuid": endpoint.get("gpu_uuid") or "",
        "ok": models_ok and mem_ok,
        "models": models,
        "error": "; ".join(errors),
        "mem_total_gb": None,
        "mem_used_gb": None,
        "mem_free_gb": None,
    }
    if memory:
        row.update(memory)
    return row


def collect_snapshot() -> dict[str, Any]:
    gpus = [collect_gpu_status(i) for i in range(len(TRITON_ENDPOINTS))]
    return {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "gpus": gpus,
    }


def latest_snapshot() -> dict[str, Any] | None:
    with _latest_lock:
        if _latest is None:
            return None
        return json.loads(json.dumps(_latest))


def _rotate_if_needed() -> None:
    if not os.path.isfile(LOG_PATH):
        return
    try:
        size = os.path.getsize(LOG_PATH)
    except OSError:
        return
    if size < _MAX_BYTES:
        return
    oldest = f"{LOG_PATH}.{_BACKUP_COUNT}"
    if os.path.isfile(oldest):
        try:
            os.remove(oldest)
        except OSError:
            pass
    for idx in range(_BACKUP_COUNT - 1, 0, -1):
        src = f"{LOG_PATH}.{idx}"
        dst = f"{LOG_PATH}.{idx + 1}"
        if os.path.isfile(src):
            try:
                os.replace(src, dst)
            except OSError:
                pass
    try:
        os.replace(LOG_PATH, f"{LOG_PATH}.1")
    except OSError:
        logger.warning("rotate %s failed", LOG_PATH)


def _append_snapshot(snapshot: dict[str, Any]) -> None:
    os.makedirs(_LOG_DIR, exist_ok=True)
    _rotate_if_needed()
    line = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _log_files() -> list[str]:
    files = [f"{LOG_PATH}.{i}" for i in range(_BACKUP_COUNT, 0, -1)]
    files.append(LOG_PATH)
    return [path for path in files if os.path.isfile(path)]


def read_history(
    *,
    hours: float = 6.0,
    gpu_id: int | None = None,
    after: str | None = None,
) -> list[dict[str, Any]]:
    hours = max(0.1, min(float(hours), 48.0))
    cutoff = datetime.now() - timedelta(hours=hours)
    after_ts = None
    if after:
        try:
            after_ts = datetime.fromisoformat(str(after).strip())
        except ValueError:
            after_ts = None
    rows: list[dict[str, Any]] = []
    for path in _log_files():
        try:
            with open(path, encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ts_text = str(item.get("ts") or "")
                    try:
                        ts = datetime.fromisoformat(ts_text)
                    except ValueError:
                        continue
                    if ts < cutoff:
                        continue
                    if after_ts is not None and ts <= after_ts:
                        continue
                    if gpu_id is not None:
                        gpus = [
                            gpu
                            for gpu in item.get("gpus") or []
                            if int(gpu.get("gpu_id", -1)) == int(gpu_id)
                        ]
                        item = {"ts": item.get("ts"), "gpus": gpus}
                    rows.append(item)
        except OSError:
            logger.warning("read triton status log failed: %s", path)
    return rows


def _loop() -> None:
    global _latest
    locker = _TryLock(_LOCK_PATH)
    owned = False
    warned = 0.0
    while not _stop.is_set():
        if not owned:
            owned = locker.acquire()
            if owned:
                logger.info(
                    "Triton 状态巡检已启动 interval=%.1fs log=%s",
                    _INTERVAL_S,
                    LOG_PATH,
                )
        if owned:
            try:
                snapshot = collect_snapshot()
                with _latest_lock:
                    _latest = snapshot
                _append_snapshot(snapshot)
                failed = [gpu for gpu in snapshot["gpus"] if not gpu.get("ok")]
                now = time.time()
                if failed and now - warned >= 60:
                    warned = now
                    logger.warning(
                        "Triton 状态巡检失败: %s",
                        "; ".join(
                            f"gpu{gpu.get('gpu_id')} {gpu.get('error')}"
                            for gpu in failed
                        ),
                    )
            except Exception:
                logger.exception("Triton 状态巡检异常")
        _stop.wait(_INTERVAL_S)
    if owned:
        locker.release()
        logger.info("Triton 状态巡检已停止")


def start_triton_status_monitor() -> None:
    global _thread
    from config import triton_status_switch

    if not triton_status_switch:
        logger.info("Triton 状态巡检已关闭 TRITON_STATUS_SWITCH=0")
        return
    with _start_lock:
        if _thread is not None and _thread.is_alive():
            return
        _stop.clear()
        _thread = threading.Thread(
            target=_loop,
            name="triton-status-monitor",
            daemon=True,
        )
        _thread.start()


def stop_triton_status_monitor() -> None:
    global _thread
    _stop.set()
    thread = _thread
    if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
        thread.join(timeout=_INTERVAL_S + 2)
    _thread = None
