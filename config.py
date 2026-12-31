# -*- coding: utf-8 -*-
"""
应用配置文件。Triton 推理服务地址、端口等。

TRITON_IPS：端点主机列表，顺序即 gpu_id；定点模式用 TRITON_GPU_ID 取下标。
默认关闭轮询（TRITON_ROUND_ROBIN=0）；设为 1 时在列表内交替发请求。
"""
from __future__ import annotations

import json
import os
import re
import threading
import urllib.request


def _manifest_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json")


def _load_manifest_settings() -> dict[str, object]:
    """读 manifest.json 最外层的 runtime 键值对。文件缺失或格式不对时返回空 dict。"""
    path = _manifest_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    section = payload.get("runtime")
    if isinstance(section, dict):
        return section
    return {}


_MANIFEST_SETTINGS = _load_manifest_settings()
# name -> (effective_raw, source)；source 为 env / manifest / default
_SETTING_SOURCES: dict[str, tuple[str, str]] = {}


def manifest_runtime_settings() -> dict[str, object]:
    """manifest.json 最外层 runtime 的原始键值（只读副本）。"""
    return dict(_MANIFEST_SETTINGS)


def runtime_settings_snapshot() -> dict[str, dict[str, str]]:
    """
    经 _setting_raw 解析过的运行时参数快照。
    每项：{"value": 生效值, "source": "env"|"manifest"|"default"}。
    """
    return {
        name: {"value": value, "source": source}
        for name, (value, source) in sorted(_SETTING_SOURCES.items())
    }


def _setting_raw(name: str, default: str) -> str:
    """
    配置取值顺序：环境变量 > manifest.json runtime > 代码默认值。
    环境变量已设置（含空串）时以环境变量为准，方便运维覆盖与热更新挡住配置中心。
    """
    if name in os.environ:
        value = str(os.environ.get(name, default))
        _SETTING_SOURCES[name] = (value, "env")
        return value
    if name in _MANIFEST_SETTINGS and _MANIFEST_SETTINGS[name] is not None:
        text = str(_MANIFEST_SETTINGS[name]).strip()
        if text != "":
            _SETTING_SOURCES[name] = (text, "manifest")
            return text
    _SETTING_SOURCES[name] = (default, "default")
    return default


def _as_switch(raw: str) -> bool:
    """字符串开关：1/true/on/yes 为开，0/false/no/off/空为关。"""
    return str(raw).strip().lower() not in ("0", "false", "no", "off", "")


def _endpoint(
    *,
    name: str,
    ip: str,
    http_port: int,
    grpc_port: int,
    metrics_port: int,
    multi_pipeline_port: int,
    gpu_uuid: str,
) -> dict:
    return {
        "name": name,
        "ip": ip,
        "gpu_uuid": gpu_uuid,
        "http_port": http_port,
        "grpc_port": grpc_port,
        "metrics_port": metrics_port,
        "multi_pipeline_port": multi_pipeline_port,
        "url": f"{ip}:{grpc_port}",  # gRPC
        "http_url": f"http://{ip}:{http_port}",
        "pipeline_base_url": f"http://{ip}:{multi_pipeline_port}",
    }


# ========== Triton ==========
# 最多两张卡。下标 0 是 triton_gpu0，对应 GPU_UUID；下标 1 是 triton_gpu1，对应 GPU_UUID2。
GPU_UUID = os.environ.get("GPU_UUID", "").strip()
GPU_UUID2 = os.environ.get("GPU_UUID2", "").strip()
_GPU_UUIDS = (GPU_UUID, GPU_UUID2)

# 端点主机列表（改这里即可；顺序即 gpu_id，定点默认用 [0]）
TRITON_IPS = [
    "triton_gpu0",
    # "triton_gpu1",
][:2]

# 骨髓增生原图路径前缀
cellularity_file_path_prefix = os.environ.get("CELLULARITY_FILE_PATH_PREFIX", "/mnt/d/data/result")

# 下列开关优先读 manifest.json 最外层 runtime，没有再用代码默认值；环境变量已设置时仍覆盖。
# 开关在 runtime / 环境变量里用字符串 "0" / "1"；新增参数直接写进 runtime。

# flir 相机 "flir"；其它相机 "default"
camera = _setting_raw("CAMERA", "default")

# 红细胞开关，默认 "1"
rbc_switch = _as_switch(_setting_raw("RBC_SWITCH", "1"))

# 血小板开关，默认 "1"
plt_switch = _as_switch(_setting_raw("PLT_SWITCH", "1"))

# 平扫任务 MEG 分类开关，默认 "1"
meg_switch = _as_switch(_setting_raw("MEG_SWITCH", "1"))

# 平扫 MEG 分类后是否保留非巨核（标为 100008）；默认 "0"（丢弃）
keep_non_meg = _as_switch(_setting_raw("KEEP_NON_MEG", "0"))

# 147246（四十倍平扫）与 714756（百倍）能否同时驻留显存。
# "1" 可以共存；"0" 加载一侧时先卸载另一侧。3080 10G 显存紧张时保持关闭。
model_group_147246_714756_coexist = _as_switch(
    _setting_raw("MODEL_GROUP_147246_714756_COEXIST", "0")
)

# 是否保存选区热力图，默认 "0"
save_heatmap = _as_switch(_setting_raw("SAVE_HEATMAP", "0"))

# 白平衡，默认 "1"。开启后，单张识别会先白平衡，再把结果图发给推理服务。平扫不走这里。
white_balance_switch = _as_switch(_setting_raw("WHITE_BALANCE_SWITCH", "1"))

# Triton 显存/模型巡检日志与 /triton-status 页面。默认 "1" 开启；"0" 关闭记录和页面。
triton_status_switch = _as_switch(_setting_raw("TRITON_STATUS_SWITCH", "1"))


def _optional_float_env(name: str) -> float | None:
    """环境变量为空则返回 None，表示该项不配置。"""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return None
    return float(str(raw).strip())


# R、G、B 均值。不设置时由白平衡按高亮区域自动计算。三者都为正数才按配置缩放。
# 配置按 R、G、B；OpenCV 图像是 BGR，使用时会按通道对应。
white_balance_mean_r = _optional_float_env("WHITE_BALANCE_MEAN_R")
white_balance_mean_g = _optional_float_env("WHITE_BALANCE_MEAN_G")
white_balance_mean_b = _optional_float_env("WHITE_BALANCE_MEAN_B")

# 白平衡亮度最大值，对应 C++ 的 s_topWhiteBalance。默认 245。
white_balance_max = int(_setting_raw("WHITE_BALANCE_MAX", "245"))

# 各端点共用端口：8000(HTTP)、8001(gRPC)、8002(Metrics)、9000(multi_pipeline)
TRITON_HTTP_PORT = int(os.environ.get("TRITON_HTTP_PORT", "8000"))
TRITON_GRPC_PORT = int(os.environ.get("TRITON_GRPC_PORT", "8001"))
TRITON_METRICS_PORT = int(os.environ.get("TRITON_METRICS_PORT", "8002"))
MULTI_PIPELINE_PORT = int(os.environ.get("MULTI_PIPELINE_PORT", "9000"))

_NV_GPU_TOTAL_LINE = re.compile(
    r"^nv_gpu_memory_total_bytes(?:\{([^}]*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)


def _max_memory_from_gpu_uuid() -> int | None:
    """读 triton_gpu0 上 GPU_UUID 的总显存（GB）。单双卡型号相同，读一张即可。"""
    if not GPU_UUID or not TRITON_IPS:
        return None
    url = f"http://{TRITON_IPS[0]}:{TRITON_METRICS_PORT}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    total_bytes: float | None = None
    for raw in text.splitlines():
        match = _NV_GPU_TOTAL_LINE.match(raw.strip())
        if not match:
            continue
        labels = match.group(1) or ""
        found = re.search(r'gpu_uuid="([^"]*)"', labels)
        if found and found.group(1) == GPU_UUID:
            total_bytes = float(match.group(2))
            break
    if total_bytes is None or total_bytes <= 0:
        return None
    return int(round(total_bytes / (1024 ** 3)))


# 最大显存（GB）：优先 GPU_UUID 的实际总显存，读不到再用 MAX_MEMORY，最后默认 11。
_gpu_total_gb = _max_memory_from_gpu_uuid()
max_memory_from_gpu = _gpu_total_gb is not None
if _gpu_total_gb is not None:
    max_memory = _gpu_total_gb
    max_memory_source = f"GPU_UUID {GPU_UUID} 的总显存"
else:
    _max_env = os.environ.get("MAX_MEMORY")
    if _max_env is not None and str(_max_env).strip() != "":
        max_memory = int(_max_env)
        max_memory_source = "环境变量 MAX_MEMORY"
    else:
        max_memory = 10
        max_memory_source = "默认值"

TRITON_ENDPOINTS = [
    _endpoint(
        name=f"triton_gpu{i}",
        ip=ip,
        http_port=TRITON_HTTP_PORT,
        grpc_port=TRITON_GRPC_PORT,
        metrics_port=TRITON_METRICS_PORT,
        multi_pipeline_port=MULTI_PIPELINE_PORT,
        gpu_uuid=_GPU_UUIDS[i],
    )
    for i, ip in enumerate(TRITON_IPS)
]

# 兼容旧引用（列表第一项）
TRITON_IP = TRITON_IPS[0]
TRITON_URL = f"{TRITON_IP}:{TRITON_GRPC_PORT}"
TRITON_HTTP_URL = f"http://{TRITON_IP}:{TRITON_HTTP_PORT}"
PIPELINE_SERVER_BASE_URL = f"http://{TRITON_IP}:{MULTI_PIPELINE_PORT}"

# 轮询开关：默认 "0" 关闭（定点 TRITON_GPU_ID）。设为 "1" 时多端点交替发请求。
TRITON_ROUND_ROBIN = _as_switch(_setting_raw("TRITON_ROUND_ROBIN", "0"))

# 关闭轮询时的定点 GPU：对应 TRITON_IPS 下标，0=列表第一项
TRITON_GPU_ID = int(os.environ.get("TRITON_GPU_ID", "0"))

_rr_lock = threading.Lock()
_rr_index = 0


def get_triton_endpoint(gpu_id: int | None = None) -> dict:
    """按 gpu_id 取端点；None 时用 TRITON_GPU_ID。越界则回退到 gpu0。"""
    idx = TRITON_GPU_ID if gpu_id is None else int(gpu_id)
    if idx < 0 or idx >= len(TRITON_ENDPOINTS):
        idx = 0
    return TRITON_ENDPOINTS[idx]


def next_triton_endpoint() -> tuple[int, dict]:
    """
    线程安全轮询下一个端点。
    返回 (gpu_id, endpoint)。仅一个端点或关闭轮询时固定返回 TRITON_GPU_ID。
    """
    global _rr_index
    n = len(TRITON_ENDPOINTS)
    if n <= 0:
        raise RuntimeError("TRITON_ENDPOINTS is empty")
    if not TRITON_ROUND_ROBIN or n == 1:
        idx = TRITON_GPU_ID if 0 <= TRITON_GPU_ID < n else 0
        return idx, TRITON_ENDPOINTS[idx]
    with _rr_lock:
        idx = _rr_index % n
        _rr_index = (idx + 1) % n
    return idx, TRITON_ENDPOINTS[idx]


# ========== 应用配置（FastAPI / uvicorn）==========
APP_HOST = os.environ.get("APP_HOST", os.environ.get("FLASK_HOST", "0.0.0.0"))
APP_PORT = int(os.environ.get("APP_PORT", os.environ.get("FLASK_PORT", "3090")))
FLASK_HOST = APP_HOST
FLASK_PORT = APP_PORT

THREAD_POOL_SIZE = int(os.environ.get("THREAD_POOL_SIZE", "256"))

# 同时驻留内存的平扫图数量。2448×2048 解码约 15MB，默认 16 大约三百 MB。
# 槽位在读 body 之前占用，多出来的上传在连接上排队，不会先把整图收进进程。
TILE_UPLOAD_CONCURRENCY = max(1, int(os.environ.get("TILE_UPLOAD_CONCURRENCY", "16")))

# 单个 worker 内同时进行的选区次数。每次会映射整份 roi.npz。
ROI_SELECTION_CONCURRENCY = max(1, int(os.environ.get("ROI_SELECTION_CONCURRENCY", "1")))

# uploads 根目录落盘保留上限：超出时按 mtime 删最旧的。
UPLOADS_MAX_NPZ = max(1, int(os.environ.get("UPLOADS_MAX_NPZ", "200")))
UPLOADS_MAX_JSON = max(1, int(os.environ.get("UPLOADS_MAX_JSON", "200")))  # .info.json
UPLOADS_MAX_PROJECT_JSON = max(1, int(os.environ.get("UPLOADS_MAX_PROJECT_JSON", "50")))  # {task_id}.json

# ========== 运维平台（Eureka + 统一配置）==========
# 注册中心地址。默认关闭注册；需要接入时用环境变量 YUNWEI_PLAT 配置，例如 http://192.168.31.80:9000/
# 算法名确定后不要改：Eureka 的 app 用这里的大写名，vipAddress 和配置路径用它的小写。
yunwei_plat = os.environ.get("YUNWEI_PLAT", "").strip()
# 需要启动运维平台注册时设置环境变量：YUNWEI_PLAT=http://192.168.31.80:9000/
sufa_name = "SUANFA_AI"
# manifest.json 没有 version 时才回退到这里；有 version 时实际用 version+name
sufa_version = "v1.1.15"
# 是否显示文档
is_doc = True

# 统一配置环境 / 分支。平台默认 dev、master，生产用环境变量覆盖。
yunwei_profile = os.environ.get("YUNWEI_PROFILE", "dev").strip() or "dev"
yunwei_label = os.environ.get("YUNWEI_LABEL", "master").strip() or "master"
# 拉取配置的应用名，与算法名相同：/{app}/{profile}/{label}
yunwei_config_app = sufa_name
# 后续鉴权。为空则不发送；有值后注册、心跳、查实例、拉配置都带 Authorization。
yunwei_micro_token = os.environ.get("X_MICRO_TOKEN", "eu-nA8Gn4fWa6kSz3WyzB86d").strip()
yunwei_user = os.environ.get("YUNWEI_USER", "").strip()
yunwei_password = os.environ.get("YUNWEI_PASSWORD", "")
# metadata.zone。不填则写 default。
yunwei_zone = os.environ.get("YUNWEI_ZONE", "").strip()
# 注册用的可达 IP。不填则在 WSL 里取宿主机 Windows 的局域网 IP。
yunwei_ip = os.environ.get("SUFA_IP", "").strip()
# 注册中心上公布的端口。进程仍听 APP_PORT，对外健康检查固定 9703。
yunwei_advertise_port = 9703
# 退出时先标 OUT_OF_SERVICE，等待这么多秒再注销，给网关缓存过期。
yunwei_drain_seconds = max(0, int(os.environ.get("YUNWEI_DRAIN_SECONDS", "60")))
