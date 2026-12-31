import asyncio
import threading
from io import BytesIO
from typing import Any, Optional

from fastapi import APIRouter, File, Form, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from config import ROI_SELECTION_CONCURRENCY, TILE_UPLOAD_CONCURRENCY
from backend.services.task_service import TaskService
from backend.tools.MESSAGE_DICT import RetCode, RetDesc
from backend.tools.triton_client import (
    format_global_infer_result,
    infer_global_image,
)

_BINARY_CONTENT_TYPES = frozenset({
    "application/octet-stream",
    "image/jpeg",
    "image/jpg",
    "image/png",
})

taskService = TaskService()

# 读 body 之前占槽，避免几百张平扫图同时进内存。
_tile_upload_slots = asyncio.Semaphore(TILE_UPLOAD_CONCURRENCY)
# 选区会映射整份 npz，同一 worker 内串行。
_roi_selection_slots = threading.Semaphore(ROI_SELECTION_CONCURRENCY)

task = APIRouter(prefix="/api/v1/smear_analysis", tags=["任务相关接口"])


def _edge_cell_filter_form(value: Optional[str]) -> bool:
    """form 中 edge_cell_filter 常为字符串，不能用 type=bool（bool('false') 为 True）。"""
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("0", "false", "no", "off", ""):
        return False
    return True


def _test_form(value: Optional[str]) -> bool:
    """form 中 test 常为字符串，不能用 type=bool（bool('false') 为 True）。默认 False。"""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    return s in ("1", "true", "yes", "on")


def _cellularity_max_images_form(value: Optional[str]) -> int:
    """小程序返回细胞数上限。不传或非法时默认 100。"""
    if value is None:
        return 100
    text = str(value).strip()
    if not text:
        return 100
    try:
        n = int(text)
    except (TypeError, ValueError):
        return 100
    return n if n > 0 else 100


class _UploadAdapter:
    """兼容 TaskService 对 FileStorage 的 .read() / .filename 用法。"""

    __slots__ = ("filename", "_file")

    def __init__(self, upload: UploadFile) -> None:
        self.filename = upload.filename
        self._file = upload.file
        try:
            self._file.seek(0)
        except Exception:
            pass

    def read(self, *args, **kwargs):
        return self._file.read(*args, **kwargs)


# ---------- OpenAPI / 请求体模型（extra=allow，兼容客户端多余字段）----------

class CreateTaskBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    slide_no: str = Field(..., description="玻片编号，必填")
    smear_type: str = Field(default="BM", description="涂片类型:BM, PB, CF")
    dpi: int = Field(default=144750, description="DPI，模型据此选择: 144750/357378/714756")
    tile_width: int = Field(default=2448, description="拼图块宽度")
    tile_height: int = Field(default=2048, description="拼图块高度")
    target_cell_types: str = Field(
        default="",
        description="目标细胞类型如 WBC,MEG / WBC,RBC，供任务模式使用",
    )


class TileMsg(BaseModel):
    model_config = ConfigDict(extra="allow")
    row_index: int
    col_index: int
    position_x: int
    position_y: int


class UpdateCoordinatesBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    task_id: str
    tiles_msg: list[TileMsg]


class TaskIdBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    task_id: str


class GetTaskResultBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    task_id: str
    roi_xmin: int = 0
    roi_ymin: int = 0
    roi_xmax: Optional[int] = None
    roi_ymax: Optional[int] = None
    index_offset: int = 0
    request_task_num: int = 100


class UserChoiceArea(BaseModel):
    model_config = ConfigDict(extra="allow")
    x_min: Optional[int] = None
    y_min: Optional[int] = None
    x_max: Optional[int] = None
    y_max: Optional[int] = None


class WbcPoint(BaseModel):
    model_config = ConfigDict(extra="allow")
    x: int
    y: int
    w: int
    h: int


class RoiKwargs(BaseModel):
    model_config = ConfigDict(extra="allow")
    index_offset: int = 0
    request_task_num: int = 100
    wbc_points: Optional[list[WbcPoint]] = None


class RequiredNum(BaseModel):
    model_config = ConfigDict(extra="allow")
    WBC: Optional[int] = None
    MEG: Optional[int] = None
    RBC: Optional[int] = None
    FOCUS_POINT: Optional[int] = None


class RoiSelectionBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    task_id: str
    task_type: str
    user_choice_area: Optional[UserChoiceArea] = None
    view_width: int
    view_height: int
    kwargs: Optional[RoiKwargs] = None
    required_num: Optional[RequiredNum] = None


class GenerateViewsBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    rects: list[list[float]]
    view_width: int = 384
    view_height: int = 283
    pad: int = 100


class AnalyzeSlideBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    task_id: Optional[str] = None
    analyze_names: list[Any] = Field(default_factory=list)
    save_heatmap: Optional[bool] = Field(
        default=None,
        description="是否保存增生热力图 JPEG 到 tmp/{task_id}/；默认跟随 SAVE_HEATMAP",
    )


class ModelControlBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    smear_type: str = Field(default="BM", description="涂片类型: BM/PB/CSF（CF 视为 CSF）")
    dpi: int = Field(..., description="DPI，如 714756/357378/147246/35000")
    target_cell_types: str = Field(
        ...,
        description="目标检测类型，如 WBC,RBC / WBC,MEG / WBC,PLAT",
    )
    gpu_id: Optional[int] = Field(default=None, description="指定 GPU，默认轮询单卡")
    all_gpus: bool = Field(default=True, description="是否对所有 Triton 端点操作")


ALLOWED_ANALYZE_NAMES = {"cellularity"}


def _is_binary_tile_upload(request: Request) -> bool:
    """判断是否为二进制流上传（兼容 multipart 原格式）。"""
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if "multipart/form-data" in content_type:
        return False
    if content_type in _BINARY_CONTENT_TYPES:
        return True
    # Content-Type 未声明时：有 query 参数且 content-length>0，视为裸流
    return (
        bool(request.query_params.get("task_id"))
        and request.headers.get("content-length") not in (None, "0")
    )


@task.post("/create_task", summary="X40创建任务")
def create_task(body: CreateTaskBody):
    result = taskService.create_task(body.model_dump())
    return result


@task.post(
    "/upload_tile",
    summary="上传图片（任务模式）",
    description=(
        "task_id+row_index+col_index必填。支持两种格式："
        "1) multipart/form-data：form 字段 + tile_image 文件；"
        "2) 二进制流：Body 为图像字节，task_id/row_index/col_index 走 URL Query，"
        "Content-Type: application/octet-stream"
    ),
)
async def upload_tile(request: Request):
    async with _tile_upload_slots:
        return await _upload_tile_body(request)


async def _upload_tile_body(request: Request):
    # 同一路由需兼容 multipart 与裸二进制，故手动解析，避免 Form 抢占 body
    if _is_binary_tile_upload(request):
        tid = request.query_params.get("task_id")
        ridx_raw = request.query_params.get("row_index")
        cidx_raw = request.query_params.get("col_index")
        try:
            ridx = int(ridx_raw) if ridx_raw is not None else None
            cidx = int(cidx_raw) if cidx_raw is not None else None
        except (TypeError, ValueError):
            ridx, cidx = None, None
        image_bytes = await request.body()
        if not tid or ridx is None or cidx is None:
            return {
                "ret_code": RetCode.CLIENT_ERROR.value,
                "ret_desc": "Binary upload requires query params: task_id, row_index, col_index",
                "reason": "Binary upload requires query params: task_id, row_index, col_index",
            }
        if not image_bytes:
            return {
                "ret_code": RetCode.CLIENT_ERROR.value,
                "ret_desc": "Empty image body",
                "reason": "Empty image body",
            }
        file_obj: Any = BytesIO(image_bytes)
    else:
        form = await request.form()
        tid = form.get("task_id")
        ridx_raw = form.get("row_index")
        cidx_raw = form.get("col_index")
        tile_image = form.get("tile_image")
        try:
            ridx = int(ridx_raw) if ridx_raw is not None else None
            cidx = int(cidx_raw) if cidx_raw is not None else None
        except (TypeError, ValueError):
            ridx, cidx = None, None
        if not tid or ridx is None or cidx is None or tile_image is None:
            return {
                "ret_code": RetCode.CLIENT_ERROR.value,
                "ret_desc": "multipart upload requires form: task_id, row_index, col_index, tile_image",
                "reason": "multipart upload requires form: task_id, row_index, col_index, tile_image",
            }
        # form 文件字段可能是 starlette UploadFile（勿仅用 isinstance，跨包时会失败）
        if hasattr(tile_image, "file") and hasattr(tile_image, "filename"):
            file_obj = _UploadAdapter(tile_image)
        elif isinstance(tile_image, (bytes, bytearray)):
            file_obj = BytesIO(tile_image)
        elif hasattr(tile_image, "read"):
            file_obj = tile_image
        else:
            return {
                "ret_code": RetCode.CLIENT_ERROR.value,
                "ret_desc": "Invalid tile_image",
                "reason": "Invalid tile_image",
            }
    # 同步推理/写盘放到线程池，避免阻塞事件循环
    return await run_in_threadpool(taskService.upload_image, tid, ridx, cidx, file_obj)

@task.post("/update_coordinates", summary="更新拼图块坐标信息")
def update_coordinates(body: UpdateCoordinatesBody):
    result = taskService.update_coordinates(
        body.task_id,
        [m.model_dump() for m in body.tiles_msg],
    )
    return result


@task.post("/check_missing_tiles", summary="检查图片是否上传完毕")
def check_missing_tiles(body: TaskIdBody):
    result = taskService.check_image(body.task_id)
    return result


@task.post("/check_task_status", summary="获取任务状态")
def check_task_status(body: TaskIdBody):
    result = taskService.task_status(body.task_id)
    return result


@task.post("/get_task_result", summary="获取任务结果")
def get_task_result(body: GetTaskResultBody):
    result = taskService.get_result(
        body.task_id,
        body.roi_xmin,
        body.roi_ymin,
        body.roi_xmax,
        body.roi_ymax,
        body.index_offset,
        body.request_task_num,
    )
    return result


@task.post("/roi_selection", summary="获取X100任务列表")
def roi_selection(body: RoiSelectionBody):
    kwargs = body.kwargs.model_dump() if body.kwargs else {}
    required_num = body.required_num.model_dump(exclude_none=True) if body.required_num else {}
    user_choice_area = body.user_choice_area.model_dump() if body.user_choice_area else None
    with _roi_selection_slots:
        return _roi_selection_locked(
            body, kwargs, required_num, user_choice_area,
        )


def _roi_selection_locked(body, kwargs, required_num, user_choice_area):
    result = taskService.get_task_list_x100(
        task_id=body.task_id,
        task_type=body.task_type,
        user_choice_area=user_choice_area,
        view_width=body.view_width,
        view_height=body.view_height,
        kwargs=kwargs,
        required_num=required_num,
    )
    return result


@task.post(
    "/generate_views",
    summary="Generate view boxes to cover rects",
    description="Generate minimum number of view boxes to cover all rects (set cover).",
)
def generate_views(body: GenerateViewsBody):
    result = taskService.generate_views(
        rects=body.rects,
        view_width=body.view_width,
        view_height=body.view_height,
        pad=body.pad,
    )
    return result


@task.post("/analyze_slide", summary="玻片分析")
def analyze_slide(body: AnalyzeSlideBody):
    task_id = body.task_id
    analyze_names = body.analyze_names
    if not task_id:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": "task_id cannot be empty",
            "result": {},
        }
    if not isinstance(analyze_names, list):
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": RetDesc.CLIENT_ERROR.value,
            "result": {},
        }
    if not analyze_names:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": "analyze_names cannot be empty",
            "result": {},
        }
    invalid = [n for n in analyze_names if n not in ALLOWED_ANALYZE_NAMES]
    if invalid:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": f"Unsupported analyze item: {invalid}, only supported: {list(ALLOWED_ANALYZE_NAMES)}",
            "result": {},
        }
    result = taskService.analyze_slide(
        task_id,
        analyze_names,
        save_heatmap=body.save_heatmap,
    )
    return result


@task.post("/load_models", summary="按需加载模型")
def load_models_api(body: ModelControlBody):
    from backend.tools.combo_validator import validate_combo
    from backend.tools.model_control import load_models, resolve_models

    ok_combo, err = validate_combo(body.dpi, body.smear_type, body.target_cell_types)
    if not ok_combo:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": err,
            "reason": err,
        }
    resolved = resolve_models(body.dpi, body.smear_type, body.target_cell_types)
    models = resolved.names
    ok, msg, _ = load_models(
        body.dpi,
        body.smear_type,
        body.target_cell_types,
        gpu_id=body.gpu_id,
        all_gpus=body.all_gpus,
    )
    if not ok:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": msg,
            "reason": msg,
            "models": models,
            "detection": [s.name for s in resolved.detection],
            "classification": [s.name for s in resolved.classification],
            "score": [s.name for s in resolved.score],
        }
    return {
        "ret_code": RetCode.API_SUCCESS.value,
        "ret_desc": RetDesc.API_SUCCESS.value,
        "models": models,
        "detection": [s.name for s in resolved.detection],
        "classification": [s.name for s in resolved.classification],
        "score": [s.name for s in resolved.score],
        "warning": err or resolved.warning,
    }


@task.post("/unload_models", summary="按需卸载模型")
def unload_models_api(body: ModelControlBody):
    from backend.tools.combo_validator import validate_combo
    from backend.tools.model_control import resolve_models, unload_models

    ok_combo, err = validate_combo(body.dpi, body.smear_type, body.target_cell_types)
    if not ok_combo:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": err,
            "reason": err,
        }
    resolved = resolve_models(body.dpi, body.smear_type, body.target_cell_types)
    models = resolved.names
    ok, msg, _ = unload_models(
        body.dpi,
        body.smear_type,
        body.target_cell_types,
        gpu_id=body.gpu_id,
        all_gpus=body.all_gpus,
    )
    if not ok:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": msg,
            "reason": msg,
            "models": models,
            "detection": [s.name for s in resolved.detection],
            "classification": [s.name for s in resolved.classification],
            "score": [s.name for s in resolved.score],
        }
    return {
        "ret_code": RetCode.API_SUCCESS.value,
        "ret_desc": RetDesc.API_SUCCESS.value,
        "models": models,
        "detection": [s.name for s in resolved.detection],
        "classification": [s.name for s in resolved.classification],
        "score": [s.name for s in resolved.score],
        "warning": err or resolved.warning,
    }


@task.post(
    "/global_image_analysis",
    summary="全局图分析",
    description=(
        "全局图分析接口（实际业务：骨髓/外周血玻片 ROI 选区、头部朝向与摆放识别）。"
        "字段映射：roi=ROI选区，dir=头部朝向，placement=摆放/图片内容。"
        "内部转发 multi_pipeline POST /global/infer，模型固定为 "
        "GLOBAL-IMAGE-ANALYSIS、GLOBAL-IMAGE-HEAD-DIR、SLIDE-PLACEMENT-DETECTION。"
    ),
)
async def global_image_analysis(
    request: Request,
    image_file: UploadFile = File(..., description="原图"),
    smear_type: str = Form(..., description="涂片类型 BM / PB / CF / CSF，大小写均可；CF 视为 CSF"),
    task: str = Form(
        ...,
        description="roi / dir / placement，可组合如 roi,dir,placement；大小写均可，逗号或分号分隔",
    ),
):
    client_seq = request.headers.get("x-client-seq")
    filename = image_file.filename or "image.jpg"
    image_bytes = await image_file.read()
    if not image_bytes:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": "Empty image body",
            "result": {},
        }

    def _run():
        return infer_global_image(
            image_bytes,
            smear_type,
            task,
            filename=filename,
            client_seq=client_seq,
        )

    try:
        pipeline_result = await run_in_threadpool(_run)
    except ValueError as e:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": str(e),
            "result": {},
        }
    except RuntimeError as e:
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": str(e),
            "result": {},
        }

    if pipeline_result.get("error"):
        return {
            "ret_code": RetCode.CLIENT_ERROR.value,
            "ret_desc": str(pipeline_result.get("error")),
            "result": {},
        }
    return {
        "ret_code": RetCode.API_SUCCESS.value,
        "ret_desc": RetDesc.API_SUCCESS.value,
        "result": format_global_infer_result(pipeline_result),
    }


@task.post(
    "/analyze_cell_image",
    summary="细胞图像分析",
    description=(
        "任务模式：task_id+position；单张识别：dpi+algorithm_types必填。"
        "成功时返回 cell_list，以及瓦片区域评分 scores："
        "每条 [lx, ly, w, h, score, grade]，坐标相对原图。"
        "低倍 147246 才有评分，其余档 scores 为空列表。"
    ),
)
def analyze_cell_image(
    image_file: UploadFile = File(..., description="图像文件（.jpg格式）"),
    task_id: Optional[str] = Form(None),
    position_xmin: Optional[int] = Form(None),
    position_ymin: Optional[int] = Form(None),
    position_xmax: Optional[int] = Form(None),
    position_ymax: Optional[int] = Form(None),
    dpi: int = Form(..., description="DPI，模型据此选择: 144750/357378/714756"),
    target_cell_types: str = Form(
        ...,
        description="目标细胞类型如 WBC,MEG / WBC,RBC,PLAT / MEG 等",
    ),
    smear_type: Optional[str] = Form(
        None,
        description="涂片类型BM/PB/CF，单张识别时使用，有task_id时从任务取",
    ),
    edge_cell_filter: Optional[str] = Form(
        "true",
        description=(
            "是否过滤边缘细胞，默认 true；可传 false/0/off；"
            "仅为 MEG 时：靠边1%且长宽比>=4，或宽高均<10µm"
        ),
    ),
    test: Optional[str] = Form(
        "false",
        description="测试熔断：true 时主动触发推理服务熔断重启，默认 false",
    ),
):
    result = taskService.get_task_result_x100(
        task_id,
        _UploadAdapter(image_file),
        target_cell_types,
        dpi,
        _edge_cell_filter_form(edge_cell_filter),
        smear_type,
        position_xmin,
        position_ymin,
        position_xmax,
        position_ymax,
        _test_form(test),
    )
    return result


@task.post(
    "/analyze_cell_image_miniapp",
    summary="小程序细胞图像分析",
    description=(
        "只必填 image_file。target_cell_types 默认 WBC，smear_type 默认 BM。"
        "不受单张接口 DPI 缩放区间限制。714756 和 147246 都试原档、放大 2 倍、缩小一半、放大 4 倍。"
        "八挡都跑，得分 = 定位框数量 × 权重。"
        "八挡权重均为 1，得分等于定位框数量。"
        "取得分最高的一挡。得分相同先留高倍；同一模型再按不缩放、放大 2 倍、缩小一半、放大 4 倍。"
        "低倍分类模型不存在时该档只返回定位。"
        "猜档和最终识别都按模型最大尺寸切整图。"
        "完整结果按长宽比 >= 1.5 做细长框过滤；细胞数小于等于 2 时跳过过滤，避免结果变空。"
        "仅为 MEG 时改用：靠边1%且长宽比>=4，或宽高均<10µm。"
        "不做 714756 小于 6 微米的有核过滤。"
        "按细胞 20 微米、框宽高中位数均值反推 DPI，小于等于 350000 时返回像素不足 warning。"
        "最多返回的细胞数由 CELLULARITY_MAX_IMAGES 决定，不传默认 100，留离原图中心最近的。"
    ),
)
def analyze_cell_image_miniapp(
    image_file: UploadFile = File(..., description="图像文件（.jpg格式）"),
    target_cell_types: str = Form(
        "WBC",
        description="目标细胞类型，默认 WBC；仅为 MEG 时用靠边1%且长宽比>=4或宽高均<10µm过滤",
    ),
    smear_type: str = Form(
        "BM",
        description="涂片类型 BM/PB/CF，默认 BM",
    ),
    CELLULARITY_MAX_IMAGES: Optional[str] = Form(
        None,
        description="最多返回的细胞数，不传默认 100；例如传 200 则最多返回 200 个",
    ),
):
    return taskService.get_miniapp_cell_image_result(
        _UploadAdapter(image_file),
        target_cell_types,
        smear_type,
        _cellularity_max_images_form(CELLULARITY_MAX_IMAGES),
    )
