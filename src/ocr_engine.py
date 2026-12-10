"""轻量级多语言 OCR 引擎封装（PP-OCRv6 / ONNX Runtime）。

特点：
  * 模型体积小（det small ≈ 9.5MB，rec small ≈ 20MB），纯 CPU 可实时推理
  * det 单模型支持中/英/日/繁 + 拉丁语系，韩语/西里尔可通过回退模型补足
  * 输出四点坐标（原图像素坐标系），可直接用于定位名字框
  * 两阶段推理：低分辨率检测定位 → 原分辨率裁剪识别，兼顾速度与精度
"""

from __future__ import annotations

import os
import sysconfig
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

__all__ = ["TextBox", "OCREngine", "crop_quad", "resize_for_det", "cuda_ready"]


def _cuda_dll_dirs() -> list[str]:
    """onnxruntime-gpu 需要的 CUDA / cuDNN DLL 来源目录（优先复用 torch 自带的）。"""
    site = Path(sysconfig.get_paths().get("purelib", ""))
    dirs: list[str] = []
    candidates = [
        site / "torch" / "lib",
        site / "nvidia" / "cudnn" / "bin",
        site / "nvidia" / "cublas" / "bin",
        site / "nvidia" / "cuda_runtime" / "bin",
        site / "nvidia" / "cufft" / "bin",
        site / "nvidia" / "curand" / "bin",
        site / "nvidia" / "cuda_nvrtc" / "bin",
    ]
    for path in candidates:
        if path.is_dir():
            dirs.append(str(path))
    return dirs


def cuda_ready() -> bool:
    """探测 CUDAExecutionProvider 是否真正可用。"""
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _prepare_cuda_environment() -> list[str]:
    """把 CUDA/cuDNN 目录加入 DLL 搜索路径，返回实际加入的目录。"""
    dirs = _cuda_dll_dirs()
    if not dirs:
        return []
    path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(dirs + [path])
    for directory in dirs:
        try:
            os.add_dll_directory(directory)
        except (AttributeError, OSError):
            pass
    return dirs


@dataclass(eq=False)
class TextBox:
    """一条文本检测框。points 为 4x2 像素坐标（左上/右上/右下/左下）。"""

    points: np.ndarray
    text: str = ""
    score: float = 0.0
    tag: str = "primary"

    @property
    def rect(self) -> tuple[float, float, float, float]:
        xs, ys = self.points[:, 0], self.points[:, 1]
        x0, y0 = float(xs.min()), float(ys.min())
        return x0, y0, float(xs.max()) - x0, float(ys.max()) - y0

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.rect
        return x + w / 2.0, y + h / 2.0

    @property
    def size(self) -> tuple[float, float]:
        _, _, w, h = self.rect
        return w, h

    @property
    def aspect(self) -> float:
        w, h = self.size
        return w / max(h, 1e-6)

    def detached(self, text: str, score: float, tag: str = "primary") -> "TextBox":
        return TextBox(self.points.copy(), text, score, tag)


def crop_quad(img: np.ndarray, points: np.ndarray, pad_ratio: float = 0.0) -> np.ndarray:
    """按四点框从图中裁出矩形文本行（含透视矫正）。"""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    width = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    height = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    if pad_ratio > 0:
        pad = int(round(height * pad_ratio))
        pts = np.array(
            [pts[0] + (-pad, -pad), pts[1] + (pad, -pad), pts[2] + (pad, pad), pts[3] + (-pad, pad)],
            dtype=np.float32,
        )
        width += pad * 2
        height += pad * 2
    width, height = max(width, 4), max(height, 4)
    dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(img, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def resize_for_det(
    img: np.ndarray, max_side: int = 1152, min_side: int = 0
) -> tuple[np.ndarray, float, float]:
    """缩放图像到适合检测的尺寸（32 的整数倍），返回 (图, sx, sy)。

    sx/sy 用于把检测框坐标还原到原图。sx、sy 分开返回是因为取整后两轴比例略有差异。
    """
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
    elif min_side and min(h, w) < min_side:
        scale = min_side / float(min(h, w))

    nw = max(32, int(round(w * scale / 32.0)) * 32)
    nh = max(32, int(round(h * scale / 32.0)) * 32)
    if (nw, nh) == (w, h):
        return img, 1.0, 1.0
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return resized, nw / float(w), nh / float(h)


class OCREngine:
    """RapidOCR 封装：检测 → （可选）原图裁剪识别 →（可选）低置信度回退识别。"""

    def __init__(
        self,
        *,
        det_model_type: ModelType | str = ModelType.SMALL,
        rec_model_type: ModelType | str = ModelType.SMALL,
        ocr_version: OCRVersion | str = OCRVersion.PPOCRV6,
        text_score: float = 0.45,
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.8,
        det_max_side: int = 1152,
        threads: int = 0,
        use_cuda: bool = False,
        fallback_langs: Sequence[str] = ("korean", "cyrillic"),
        fallback_score: float = 0.62,
        log_level: str = "warning",
    ) -> None:
        self.det_max_side = det_max_side
        self.text_score = text_score
        self.fallback_langs = tuple(fallback_langs)
        self.fallback_score = fallback_score
        self.use_cuda = False
        self.device_note = "cpu"

        if use_cuda:
            _prepare_cuda_environment()
            if cuda_ready():
                self.use_cuda = True
                self.device_note = "cuda"
            else:
                print("[ocr] 未检测到可用的 CUDAExecutionProvider，自动回退 CPU")

        version = OCRVersion(ocr_version) if isinstance(ocr_version, str) else ocr_version
        det_type = ModelType(det_model_type) if isinstance(det_model_type, str) else det_model_type
        rec_type = ModelType(rec_model_type) if isinstance(rec_model_type, str) else rec_model_type

        params: dict[str, object] = {
            "Global.log_level": log_level,
            "Global.text_score": text_score,
            "Global.use_preprocess_img": False,
            "Global.use_vertical_padding": False,
            "Global.use_cls": False,
            "Det.ocr_version": version,
            "Det.model_type": det_type,
            "Det.lang_type": LangDet.CH,  # v6 的 det 只有 multi 模型，ch 会自动路由到它
            "Det.limit_type": "max",
            "Det.limit_side_len": 4096,
            "Det.box_thresh": box_thresh,
            "Det.unclip_ratio": unclip_ratio,
            "Rec.ocr_version": version,
            "Rec.model_type": rec_type,
            "Rec.lang_type": LangRec.CH,
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
            "EngineConfig.onnxruntime.use_cuda": self.use_cuda,
        }
        self._params = params
        self._engine = RapidOCR(params=params)
        self._fallback: dict[str, RapidOCR] = {}
        self.timing: dict[str, float] = {}

    # ---------- 模型信息 ----------
    @property
    def det_model_path(self) -> str:
        return str(getattr(self._engine.cfg.Det, "model_path", "") or "")

    @property
    def rec_model_path(self) -> str:
        return str(getattr(self._engine.cfg.Rec, "model_path", "") or "")

    # ---------- 推理 ----------
    def detect(self, img: np.ndarray, scale_hint: bool = True) -> list[TextBox]:
        """只做检测：返回原图坐标系下的四点框（无文本）。"""
        if img is None or img.size == 0:
            return []
        work, sx, sy = resize_for_det(img, self.det_max_side) if scale_hint else (img, 1.0, 1.0)
        start = time.perf_counter()
        det = self._engine(work, use_det=True, use_rec=False, use_cls=False)
        self.timing["det_ms"] = (time.perf_counter() - start) * 1000.0

        boxes = getattr(det, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        scale = np.array([1.0 / sx, 1.0 / sy], dtype=np.float32)
        return [TextBox(np.asarray(b, np.float32) * scale) for b in boxes]

    def recognize(
        self, img: np.ndarray, boxes: Sequence[TextBox], max_crops: int = 48
    ) -> list[TextBox]:
        """对已有框做识别（从原分辨率图裁剪，保证小字清晰）。

        max_crops 用于兜底限速：框太多时只识别最大的若干个（名字框通常较大）。
        """
        if not boxes:
            return []
        work = list(boxes)
        if max_crops and len(work) > max_crops:
            work.sort(key=lambda b: b.size[1], reverse=True)
            work = work[:max_crops]

        crops = [crop_quad(img, b.points, pad_ratio=0.12) for b in work]
        start = time.perf_counter()
        out = self._engine.recognize_txt(crops)
        self.timing["rec_ms"] = (time.perf_counter() - start) * 1000.0

        texts = list(out.txts or [])
        scores = [float(s) for s in (out.scores or [])]
        results: list[TextBox] = []
        crop_of: list[int] = []
        for i, box in enumerate(work):
            text = texts[i].strip() if i < len(texts) and texts[i] else ""
            score = scores[i] if i < len(scores) else 0.0
            results.append(box.detached(text, score))
            crop_of.append(i)

        self._apply_fallback(results, crops, crop_of)
        return [r for r in results if r.text]

    def _apply_fallback(
        self,
        results: list[TextBox],
        crops: list[np.ndarray],
        crop_of: list[int],
        max_fallback: int = 8,
    ) -> None:
        """低置信度 / 空结果的框依次尝试韩语 / 西里尔等附加识别模型。"""
        if not self.fallback_langs:
            return
        weak = [i for i, r in enumerate(results) if not r.text or r.score < self.fallback_score]
        if not weak:
            return
        if len(weak) > max_fallback:
            weak.sort(key=lambda i: results[i].size[1], reverse=True)
            weak = weak[:max_fallback]
        for lang in self.fallback_langs:
            if not weak:
                break
            model = self._load_fallback(lang)
            if model is None:
                continue
            batch = [crops[crop_of[i]] for i in weak]
            try:
                out = model.recognize_txt(batch)
            except Exception:
                continue
            texts = list(out.txts or [])
            scores = [float(s) for s in (out.scores or [])]
            remain = []
            for j, idx in enumerate(weak):
                if j >= len(texts) or not texts[j].strip():
                    remain.append(idx)
                    continue
                if scores[j] > results[idx].score + 0.08:
                    results[idx].text = texts[j].strip()
                    results[idx].score = scores[j]
                    results[idx].tag = f"fallback:{lang}"
                else:
                    remain.append(idx)
            weak = remain

    def _load_fallback(self, lang: str) -> RapidOCR | None:
        if lang in self._fallback:
            return self._fallback[lang]
        try:
            params = {
                "Global.log_level": "error",
                "Global.use_det": False,
                "Global.use_cls": False,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.lang_type": LangRec(lang),
                "EngineConfig.onnxruntime.intra_op_num_threads": self._params[
                    "EngineConfig.onnxruntime.intra_op_num_threads"
                ],
                "EngineConfig.onnxruntime.use_cuda": self.use_cuda,
            }
            self._fallback[lang] = RapidOCR(params=params)
        except Exception as exc:  # 模型下载失败等
            print(f"[ocr] 回退识别模型 {lang} 加载失败: {exc}")
            self._fallback[lang] = None  # type: ignore[assignment]
        return self._fallback[lang]

    def run(self, img: np.ndarray, *, two_stage: bool = True) -> list[TextBox]:
        """完整流程：检测 + 识别，返回带文本与置信度的框。"""
        if two_stage:
            boxes = self.detect(img)
            return self.recognize(img, boxes)
        start = time.perf_counter()
        out = self._engine(img)
        self.timing["ocr_ms"] = (time.perf_counter() - start) * 1000.0
        results = []
        if out.boxes is not None and out.txts:
            for box, text, score in zip(out.boxes, out.txts, out.scores):
                if text.strip():
                    results.append(TextBox(np.asarray(box, np.float32), text.strip(), float(score)))
        return results


def load_engine_from_config(cfg: dict) -> OCREngine:
    ocr_cfg = dict(cfg.get("ocr") or {})
    engine_cfg = dict(ocr_cfg.get("engine") or {})
    return OCREngine(
        det_model_type=ocr_cfg.get("det_model_type", "small"),
        rec_model_type=ocr_cfg.get("rec_model_type", "small"),
        ocr_version=ocr_cfg.get("ocr_version", "PP-OCRv6"),
        text_score=float(ocr_cfg.get("text_score", 0.45)),
        box_thresh=float(ocr_cfg.get("box_thresh", 0.5)),
        unclip_ratio=float(ocr_cfg.get("unclip_ratio", 1.8)),
        det_max_side=int(ocr_cfg.get("det_max_side", 1152)),
        threads=int(engine_cfg.get("threads", 0)),
        use_cuda=bool(engine_cfg.get("use_cuda", False)),
        fallback_langs=tuple(ocr_cfg.get("fallback_langs", ("korean", "cyrillic"))),
        fallback_score=float(ocr_cfg.get("fallback_score", 0.62)),
    )
