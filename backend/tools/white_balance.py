# -*- coding: utf-8 -*-
"""白平衡。对应 LibWhiteBalance.cpp。

未配置 R/G/B 均值时，在半分辨率上取高亮区域均值再缩放整图（原 whitebalanceX100）。
三者都为正数时，按 最大值/均值 缩放各通道（原 balanceWhiteMean）。
图像是 OpenCV 的 BGR。配置按 R、G、B 命名，用的时候换成 B、G、R。
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

import config as cfg

logger = logging.getLogger(__name__)

_JPEG_QUALITY = 92
# 0..255，用来给每个通道做一次乘法查表，避免整图转 float32。
_LEVELS = np.arange(256, dtype=np.float32)


def _positive_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    number = float(value)
    if number <= 0:
        return None
    return number


def configured_mean_bgr() -> tuple[float, float, float] | None:
    """读配置里的 R、G、B 均值，返回 OpenCV 通道顺序 (B, G, R)。

    三者缺一、或任一不是正数时返回 None，调用方改走自动计算。
    """
    mean_r = _positive_float(getattr(cfg, "white_balance_mean_r", None))
    mean_g = _positive_float(getattr(cfg, "white_balance_mean_g", None))
    mean_b = _positive_float(getattr(cfg, "white_balance_mean_b", None))
    raw = (
        getattr(cfg, "white_balance_mean_r", None),
        getattr(cfg, "white_balance_mean_g", None),
        getattr(cfg, "white_balance_mean_b", None),
    )
    filled = [item for item in raw if item is not None and not (isinstance(item, str) and not str(item).strip())]
    if filled and (mean_r is None or mean_g is None or mean_b is None):
        logger.warning("白平衡 RGB 均值未配齐或不是正数，改为按高亮区域自动计算: %s", raw)
        return None
    if mean_r is None or mean_g is None or mean_b is None:
        return None
    return (mean_b, mean_g, mean_r)


def white_balance_top() -> int:
    """亮度最大值。配置非法时回退到 245。"""
    raw = getattr(cfg, "white_balance_max", 245)
    try:
        top = int(raw)
    except (TypeError, ValueError):
        logger.warning("白平衡最大值无效 %r，使用 245", raw)
        return 245
    if top <= 0:
        logger.warning("白平衡最大值 %s 不是正数，使用 245", top)
        return 245
    return top


def _scale_bgr(image: np.ndarray, top: float, mean_bgr: tuple[float, float, float]) -> np.ndarray:
    """各通道乘 top/mean，再饱和到 uint8。对应 convertTo(CV_8UC3)。

    缩放系数只跟通道有关，256 级查表和整图 float 乘法逐像素相同，但只扫一遍原图。
    """
    scales = np.array(
        [top / mean_bgr[0], top / mean_bgr[1], top / mean_bgr[2]],
        dtype=np.float32,
    )
    table = np.clip(np.rint(_LEVELS[:, None] * scales), 0, 255).astype(np.uint8)
    return cv2.LUT(image, table.reshape(256, 1, 3))


def balance_white_mean(
    image: np.ndarray,
    top: int,
    mean_bgr: tuple[float, float, float],
) -> np.ndarray:
    """使用给定 BGR 均值做白平衡。"""
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("input image data is error")
    if min(mean_bgr) <= 0:
        raise ValueError("white balance RGB mean must be positive")
    return _scale_bgr(image, float(top), mean_bgr)


def _value_at_ratio(cdf: np.ndarray, count: int, ratio: float) -> int:
    """升序排列后下标 cvCeil(count * ratio) 上的像素值。直方图前缀和与全排序同一位置。"""
    index = int(np.ceil(np.float32(count) * np.float32(ratio)))
    if index < 0:
        index = 0
    elif index >= count:
        index = count - 1
    return int(np.searchsorted(cdf, index + 1, side="left"))


def _highval(gray: np.ndarray) -> int:
    count = int(gray.size)
    if count <= 0:
        return 0
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    cdf = np.cumsum(hist, dtype=np.float64)
    highval = _value_at_ratio(cdf, count, 0.75)
    if highval < 210:
        highval = _value_at_ratio(cdf, count, 0.95)
    return highval


def white_balance_auto(image: np.ndarray, top: int) -> np.ndarray:
    """从半分辨率高亮区域估计 BGR 均值，再缩放原图。"""
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("input image data is error")

    half = cv2.resize(image, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    if half is None or half.size == 0:
        half = image
    gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
    highval = _highval(gray)
    # 阈值来自图内像素，高亮区至少有一个点，不必再整图扫描是否为空。
    mask = cv2.compare(gray, int(highval), cv2.CMP_GE)
    mean_b, mean_g, mean_r, _alpha = cv2.mean(half, mask=mask)
    mean_bgr = (float(mean_b), float(mean_g), float(mean_r))
    if min(mean_bgr) <= 0:
        logger.warning("白平衡自动均值为 %s，跳过", mean_bgr)
        return image
    logger.debug("白平衡自动均值 BGR=%s top=%s highval=%s", mean_bgr, top, highval)
    return _scale_bgr(image, float(top), mean_bgr)


def apply_white_balance(image: np.ndarray) -> np.ndarray:
    """按当前配置做白平衡。调用方应先确认开关已打开。"""
    top = white_balance_top()
    mean_bgr = configured_mean_bgr()
    if mean_bgr is None:
        return white_balance_auto(image, top)
    logger.debug("白平衡使用配置均值 BGR=%s top=%s", mean_bgr, top)
    return balance_white_mean(image, top, mean_bgr)


def apply_white_balance_jpeg(image_bytes: bytes) -> bytes:
    """开关关闭时原样返回。打开时解码、白平衡、再编码成 JPEG。

    每次读取 config，配置中心热更新后下一张图即生效。
    """
    if not bool(getattr(cfg, "white_balance_switch", False)):
        return image_bytes
    if not image_bytes:
        raise ValueError("input image data is error")
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("input image data is error")
    balanced = apply_white_balance(image)
    ok, buf = cv2.imencode(
        ".jpg",
        balanced,
        [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY],
    )
    if not ok or buf is None:
        raise ValueError("white balance encode failed")
    return bytes(buf)
