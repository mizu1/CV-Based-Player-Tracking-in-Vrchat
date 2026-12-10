"""把跟随/侦察封装成给 AI agent 用的 HTTP 服务（标准库实现，零额外依赖）。

设计要点：
  * `GET /` 默认返回能力清单与参数说明，agent 一次请求就能知道能做什么、怎么传参；
  * 长任务（follow / scout）在后台线程执行，HTTP 最多等 `timeout` 秒，
    超时返回 `task_id`，可继续 `GET /status?task_id=...` 查询；
  * 同一时刻只允许一个任务（截图/识别/控制共用一套硬件资源），占用时返回 409；
  * 跟随结果用固定话术：成功 `跟随成功`，失败 `找不到目标`，用户急停 `已停止`。
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

import yaml

from .capture import Region, ScreenCapture, bring_to_front, is_foreground
from .control import InputController, emergency_stop_pressed
from .follower import FollowConfig, StopRequested, TargetFollower, WindowLostError
from .mapping import SceneMapper
from .nameplate import NameplateLocator
from .navigation import SemanticNavigator
from .ocr_engine import load_engine_from_config
from .osc_control import OscInputController
from .pipeline import LiveLocator
from .recording import FollowRecording
from .scout import Scout, ScoutConfig, summarize

__all__ = ["AgentServer", "Session", "main"]

MSG_OK = "跟随成功"
MSG_NOT_FOUND = "找不到目标"
MSG_STOPPED = "已停止"

API_DOC: dict[str, Any] = {
    "name": "vrchat-follow-agent",
    "version": "1.0",
    "description": "VRChat 玩家识别与跟随服务。能定位名字框、按昵称锁定某个玩家并跟随、"
    "侦察附近有哪些人可以被跟踪。",
    "endpoints": [
        {
            "method": "GET",
            "path": "/",
            "description": "返回本说明（能力清单与参数说明），不产生任何动作。",
            "params": [],
        },
        {
            "method": "GET",
            "path": "/health",
            "description": "查询模型设备、采集区域、控制通道是否就绪，以及当前是否有任务在跑。",
            "params": [],
        },
        {
            "method": "POST",
            "path": "/locate",
            "description": "看一眼当前画面：返回所有识别到的名字框（坐标/文本/轨迹ID），不做任何移动。",
            "params": {
                "max_crops": {"type": "int", "required": False, "default": 24, "desc": "最多识别多少个文本框"},
            },
        },
        {
            "method": "POST",
            "path": "/follow",
            "description": "按昵称锁定并跟随某个玩家。成功返回 message=跟随成功；"
            "搜索完仍找不到返回 message=找不到目标。",
            "params": {
                "name": {"type": "str", "required": True, "desc": "要跟随的昵称，支持模糊匹配（容忍 OCR 错字）"},
                "search_seconds": {"type": "float", "required": False, "default": 45, "desc": "搜索阶段时间上限"},
                "follow_seconds": {"type": "float", "required": False, "default": FollowConfig.follow_seconds,
                                   "desc": "锁上之后跟多久；0 表示一直跟"},
                "forever": {"type": "bool", "required": False, "default": False,
                            "desc": "等价于 follow_seconds=0，一直跟到 stop 或急停键"},
                "search_route": {"type": "bool", "required": False, "default": False,
                                 "desc": "允许沿预设路线走动搜索，默认只原地扫视"},
                "wait": {"type": "bool", "required": False, "default": True,
                         "desc": "true=等任务结束再返回；false=立刻返回 task_id"},
                "timeout": {"type": "float", "required": False, "default": 120,
                            "desc": "HTTP 最长等待秒数，超时返回 status=running"},
            },
        },
        {
            "method": "POST",
            "path": "/scout",
            "description": "侦察：自动走几个点位各转一圈，返回附近可跟踪的人（按跨点位出现次数排序）。",
            "params": {
                "points": {"type": "int", "required": False, "default": 4, "desc": "查几个点位"},
                "sweep_steps": {"type": "int", "required": False, "default": 8, "desc": "每个点位扫几步（每步45°）"},
                "wait": {"type": "bool", "required": False, "default": True},
                "timeout": {"type": "float", "required": False, "default": 180},
            },
        },
        {"method": "POST", "path": "/stop", "description": "急停：立刻停止当前任务并松开所有按键。",
         "params": {}},
        {"method": "GET", "path": "/status", "description": "查询任务状态与结果。",
         "params": {"task_id": {"type": "str", "required": False, "desc": "省略时查询最近一次任务"}}},
        {"method": "GET", "path": "/navigation", "description": "查询最近一次语义寻路的局部地面网格与候选方向。", "params": {}},
        {"method": "GET", "path": "/map3d", "description": "读取三维点云、相机位姿和有昵称的玩家估算位置。", "params": {}},
        {"method": "GET", "path": "/map3d.ply", "description": "导出三维点云。支持 color=semantic 导出静态语义点云。", "params": {}},
        {"method": "POST", "path": "/map3d/reset", "description": "清空局部三维地图，以下一次观测为新原点。", "params": {}},
        {
            "method": "POST",
            "path": "/look",
            "description": "手动转视角（度）。当前朝向没人时，用来自己找角度；任务运行中返回 409。",
            "params": {
                "degrees": {"type": "float", "required": False, "default": 45,
                            "desc": "正=向右转，负=向左转；约 29° 为最小步进"},
            },
        },
        {
            "method": "POST",
            "path": "/move",
            "description": "手动走一步（按键按住若干秒）。任务运行中返回 409。",
            "params": {
                "key": {"type": "str", "required": False, "default": "W", "desc": "W/A/S/D"},
                "seconds": {"type": "float", "required": False, "default": 0.6, "desc": "按住时长"},
            },
        },
    ],
    "result_status": {
        "timeout": "跟随到时，目标全程在视野内（message=跟随成功）",
        "not_found": "搜索路线走完仍未找到（message=找不到目标）",
        "lost": "跟丢且重新搜索失败（message=找不到目标）",
        "aborted": "用户急停（message=已停止）",
        "error": "窗口失焦等异常（message 里是原因）",
        "running": "仍在执行，稍后再查 /status",
    },
    "notes": [
        "同一时刻只能有一个任务，返回 409 表示正忙。",
        "跟随会真的操作角色（转视角/移动），除非启动服务时加了 --no-osc。",
        "name 用 /locate 或 /scout 返回的名字最准；OCR 可能把长名字截断。",
    ],
}


@dataclass
class Job:
    id: str
    kind: str
    status: str = "running"
    phase: str | None = None
    result: dict | None = None
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    thread: threading.Thread | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    recording: FollowRecording | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.id,
            "kind": self.kind,
            "status": self.status,
            "phase": self.phase if self.status == "running" else None,
            "elapsed": round((self.finished or time.time()) - self.started, 1),
            "result": self.result,
            "error": self.error,
            **({"recording": self.recording.status()} if self.recording is not None else {}),
        }


class Session:
    """共享的重资源：OCR 引擎、截屏、控制通道。"""

    def __init__(self, cfg: dict, window: str | None, osc_port: int | None, region: str | None) -> None:
        self.cfg = cfg
        cap_cfg = dict(cfg.get("capture") or {})
        area = None
        raw = region or cap_cfg.get("region")
        if raw:
            left, top, width, height = (int(v) for v in (str(raw).split(",") if isinstance(raw, str) else raw))
            area = Region(left, top, width, height)
        self.window = window
        self.engine = load_engine_from_config(cfg)
        self.navigator = SemanticNavigator(cfg.get("navigation"), prefer_cuda=self.engine.use_cuda)
        self.mapper = SceneMapper(cfg.get("mapping"), self.navigator.segmenter, prefer_cuda=self.engine.use_cuda)
        self.capture = ScreenCapture(
            region=area,
            monitor=int(cap_cfg.get("monitor", 1)),
            window_title=window,
        )
        follow_cfg = dict(cfg.get("follow") or {})
        if osc_port:
            self.controls = OscInputController(
                port=osc_port,
                enabled=True,
                turn_deg_per_sec=float(follow_cfg.get("turn_deg_per_sec", 190.0)),
                look_sign=float(follow_cfg.get("look_sign", -1)),
            )
            self.control_mode = f"osc:{osc_port}"
        else:
            self.controls = InputController(window_title=window or "", enabled=False)
            self.control_mode = "observe-only"

    def new_live(self, det_only: bool = False, max_crops: int = 24) -> LiveLocator:
        locator = NameplateLocator(self.cfg.get("nameplate"))
        return LiveLocator(
            self.engine,
            locator,
            self.capture,
            scale=float((self.cfg.get("capture") or {}).get("scale", 1.0)),
            max_crops=max_crops,
            det_only=det_only,
            mapper=self.mapper,
            map_fov=float((self.cfg.get("follow") or {}).get("fov_deg", 90)),
        )


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """线程化 HTTP 服务，客户端断开连接时不打印堆栈。

    Windows 上浏览器预连接、探活工具连上就关、curl 超时提前退出，都会在
    服务端 read/write 时抛 ConnectionResetError(10054) / ConnectionAbortedError(10053)
    或 BrokenPipeError。这是客户端行为，不是服务故障，静默忽略即可；
    其它异常仍交给标准实现打印。
    """

    def server_bind(self) -> None:
        if sys.platform == "win32":
            # SO_REUSEADDR on Windows can let two processes listen on the same address.
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class AgentServer:
    def __init__(
        self,
        cfg: dict,
        host: str = "127.0.0.1",
        port: int = 8765,
        window: str | None = "VRChat",
        osc_port: int | None = 9000,
        region: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.host = host
        self.port = port
        self.session = Session(cfg, window, osc_port, region)
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._job: Job | None = None
        self._jobs: dict[str, Job] = {}
        if isinstance(self.session.controls, OscInputController):
            self.session.controls.stop_check = self._stop_check

    # ---------- 任务调度 ----------
    def _stop_check(self) -> bool:
        job = self._job
        if job is None or job.finished is not None:
            return False
        if emergency_stop_pressed():
            job.cancelled.set()
        return job.cancelled.is_set()

    def _check_control(self) -> None:
        if self._stop_check():
            raise StopRequested(MSG_STOPPED)
        if self.session.window and not is_foreground(self.session.window):
            raise WindowLostError("目标窗口不在前台")

    def _run_job(self, job: Job, fn: Callable[[Job], dict]) -> None:
        result = {"ok": False, "status": "error", "code": "vrchat.move-execution-error",
                  "message": "移动任务意外中断", "hint": "查看移动服务日志"}
        error = None
        try:
            if self.session.window and not job.cancelled.is_set():
                bring_to_front(self.session.window)
            self._check_control()
            options = self.cfg.get("recording") or {}
            if job.kind == "follow" and options.get("enabled", False):
                root = Path(options.get("directory", "out/traces"))
                if not root.is_absolute():
                    root = Path(__file__).resolve().parents[1] / root
                job.recording = FollowRecording(root / job.id, options, lambda: job.phase)
                self.session.mapper.set_recording(job.recording)
            result = fn(job)
        except StopRequested:
            result = {"ok": False, "status": "aborted", "message": MSG_STOPPED}
        except WindowLostError as exc:
            result = {"ok": False, "status": "error", "code": "vrchat.move-window-not-foreground",
                      "message": str(exc), "hint": "切回 VRChat 游戏窗口后再试"}
        except Exception as exc:  # 任何异常都要回到 HTTP 层
            error = f"{type(exc).__name__}: {exc}"
            result = {"ok": False, "status": "error", "code": "vrchat.move-execution-error",
                      "message": f"内部错误: {error}", "hint": "查看移动服务日志"}
        finally:
            try:
                self.session.controls.release_all()
            finally:
                if job.recording is not None:
                    self.session.mapper.set_recording(None)
                    job.recording.finish({"task_id": job.id, "kind": job.kind,
                                          "status": "aborted" if job.cancelled.is_set() else result.get("status"),
                                          "result": result})
                with self._state_lock:
                    if job.cancelled.is_set():
                        result.update(ok=False, status="aborted", message=MSG_STOPPED)
                        result.pop("code", None)
                        result.pop("hint", None)
                        error = None
                    job.result = result
                    job.error = error
                    job.status = result.get("status", "done")
                    job.finished = time.time()
                    self._lock.release()

    def start_job(self, kind: str, fn: Callable[[Job], dict]) -> Job:
        with self._state_lock:
            if not self._lock.acquire(blocking=False):
                raise BusyError("已有任务在执行，请先 /stop 或等待完成")
            job = Job(id=uuid.uuid4().hex[:8], kind=kind)
            job.thread = threading.Thread(target=self._run_job, args=(job, fn), daemon=True)
            previous = self._job
            self._job = job
            try:
                job.thread.start()
            except Exception:
                self._job = previous
                self._lock.release()
                raise
            self._jobs[job.id] = job
            if len(self._jobs) > 64:
                del self._jobs[next(iter(self._jobs))]
            return job

    def stop(self) -> dict:
        with self._state_lock:
            job = self._job
            running = job is not None and job.finished is None
            if running:
                job.cancelled.set()
            self.session.controls.release_all()
            return {"ok": True, "stopped": running, "task_id": job.id if running else None,
                    "message": "已请求停止，等待任务退出" if running else "当前没有任务"}

    def wait(self, job: Job, timeout: float) -> dict:
        if job.thread is not None:
            job.thread.join(max(0.1, float(timeout)))
        if job.status == "running":
            return {"ok": None, "status": "running", "message": "任务仍在执行", "task_id": job.id}
        payload = dict(job.result or {})
        payload["task_id"] = job.id
        return payload

    # ---------- 业务动作 ----------
    def locate(self, max_crops: int = 24) -> dict:
        if not self._lock.acquire(blocking=False):
            raise BusyError("已有任务在执行，暂时无法定位")
        try:
            if self.session.window:
                bring_to_front(self.session.window)
                if not is_foreground(self.session.window):
                    return {"ok": False, "code": "vrchat.move-window-not-foreground",
                            "message": "目标窗口不在前台", "hint": "切回 VRChat 游戏窗口后再试"}
            live = self.session.new_live(max_crops=max_crops)
            scans = max(1, min(3, live.locator.min_hits))
            for scan in range(scans):
                frame, plates, _boxes = live.scan(map_observation=scan == scans - 1)
            return {
                "ok": True,
                "status": "ok",
                "message": f"当前画面识别到 {len(plates)} 个名字框",
                "size": [frame.shape[1], frame.shape[0]],
                "plates": [p.to_dict() for p in plates],
            }
        finally:
            self._lock.release()

    def follow(
        self,
        name: str,
        search_seconds: float | None = None,
        follow_seconds: float | None = None,
        forever: bool = False,
        max_crops: int = 24,
        search_route: bool = False,
        job: Job | None = None,
    ) -> dict:
        cfg_raw = dict(self.cfg.get("follow") or {})
        fcfg = FollowConfig.from_dict(cfg_raw)
        if search_seconds is not None:
            fcfg.search_seconds = float(search_seconds)
        if follow_seconds is not None:
            fcfg.follow_seconds = float(follow_seconds)
        if forever:
            fcfg.follow_seconds = 0.0
        if not search_route:
            fcfg.route_cycles = 0

        live = self.session.new_live(max_crops=max_crops)
        follower = TargetFollower(live, self.session.controls, fcfg, log=lambda *_: None,
                                  navigator=self.session.navigator, mapper=self.session.mapper)
        follower.stop_check = self._stop_check
        if job is not None:
            follower.on_phase = lambda phase: setattr(job, "phase", phase)
            if job.recording is not None:
                job.recording.target = name
        if self.session.window:
            follower.guard = lambda: is_foreground(self.session.window)

        result = follower.run(name)
        payload = result.to_dict()
        payload.update(self._agent_view(result))
        return payload

    @staticmethod
    def _agent_view(result) -> dict:
        if result.status == "aborted":
            message = MSG_STOPPED
        elif result.status == "error":
            return {"ok": False, "message": result.message, "code": "vrchat.move-window-not-foreground",
                    "hint": "切回 VRChat 游戏窗口后再试"}
        elif result.ok:
            message = MSG_OK
        elif result.status in ("lost", "world_changed"):
            message = result.message
        else:
            message = MSG_NOT_FOUND
        view = {"ok": bool(result.ok), "message": message}
        if not result.ok and result.status in ("not_found", "lost"):
            view["hint"] = "可以用 /scout 看看附近有谁，或 /locate 确认当前视野里的名字"
        return view

    def scout(self, points: int | None = None, sweep_steps: int | None = None) -> dict:
        scfg = ScoutConfig.from_dict(self.cfg.get("scout"))
        if points:
            scfg.route = scfg.route[: max(1, int(points))]
        if sweep_steps:
            scfg.sweep_steps = max(1, int(sweep_steps))
        live = self.session.new_live()
        scout = Scout(live, self.session.controls, scfg, log=lambda *_: None)
        scout.check_control = self._check_control
        result = scout.run()
        if result.trackable:
            ok, status = True, "ok"
            message = f"找到 {len(result.trackable)} 个可跟踪的人"
        elif result.candidates:
            ok, status = True, "weak"
            message = f"识别到 {len(result.candidates)} 个人，但都只出现一次，可信度低（可增加 points/sweep_steps 重扫）"
        else:
            ok, status = False, "not_found"
            message = "没有确认到玩家名字牌"
        return {
            "ok": ok,
            "status": status,
            "message": message,
            "summary": summarize(result),
            **result.to_dict(),
        }

    # ---------- HTTP ----------
    def handle(self, method: str, target: str, body: dict) -> tuple[int, dict | str]:
        url = urlsplit(target)
        path = url.path
        try:
            if method == "GET" and path in ("/", "/help", "/docs"):
                return 200, {**API_DOC, "control": self.session.control_mode, "region": self.session.capture.region.as_tuple()}
            if method == "GET" and path == "/health":
                with self._state_lock:
                    task = self._job.to_dict() if self._job else None
                return 200, {
                    "ok": True,
                    "pid": os.getpid(),
                    "control": self.session.control_mode,
                    "device": getattr(self.session.engine, "device_note", "?"),
                    "navigation": self.session.navigator.status(),
                    "map3d": self.session.mapper.status(),
                    "recording_enabled": bool((self.cfg.get("recording") or {}).get("enabled", False)),
                    "region": self.session.capture.region.as_tuple(),
                    "window_foreground": is_foreground(self.session.window) if self.session.window else True,
                    "busy": self._lock.locked(),
                    "task": task,
                }
            if method == "GET" and path == "/navigation":
                return 200, {"ok": True, **self.session.navigator.status(include_map=True)}
            if method == "GET" and path == "/map3d":
                try:
                    limit = int(parse_qs(url.query).get("points", ["2500"])[0])
                except ValueError:
                    return 400, {"ok": False, "message": "points 必须是整数"}
                return 200, {"ok": True, **self.session.mapper.status(points=max(1, limit))}
            if method == "GET" and path == "/map3d.ply":
                semantic = parse_qs(url.query).get("color", [""])[0] == "semantic"
                cloud = self.session.mapper.export_ply(semantic=semantic)
                if cloud is None:
                    return 409, {"ok": False, "message": "三维地图还没有可导出的观测"}
                return 200, cloud
            if method == "POST" and path == "/map3d/reset":
                self.session.mapper.reset()
                return 200, {"ok": True, "message": "三维地图已清空"}
            if method == "GET" and path == "/status":
                params = parse_qs(url.query)
                task_id = params.get("task_id", [""])[0]
                with self._state_lock:
                    if not task_id and "recent" in params:
                        try:
                            count = min(10, max(1, int(params["recent"][0])))
                        except ValueError:
                            return 400, {"ok": False, "message": "recent 必须是整数"}
                        jobs = [self._jobs[key].to_dict() for key in list(reversed(self._jobs))[:count]]
                        return 200, {"ok": True, "tasks": jobs}
                    job = self._jobs.get(task_id) if task_id else self._job
                    if task_id and job is None:
                        return 404, {"ok": False, "code": "vrchat.move-task-not-found", "message": "找不到这条移动任务",
                                     "hint": "省略 taskId 可查看最近的移动任务"}
                    return 200, {"ok": True, **(job.to_dict() if job else {"status": "idle"})}
            if method == "POST" and path == "/locate":
                return 200, self.locate(int(body.get("max_crops", 24)))
            if method == "POST" and path == "/stop":
                return 200, self.stop()
            if method == "POST" and path in ("/look", "/move"):
                if path == "/look":
                    deg = float(body.get("degrees", 45))
                    def run_turn(_job):
                        self.session.controls.rotate(deg)
                        return {"ok": True, "status": "ok", "message": f"已转视角 {deg}°", "degrees": deg}

                    return 200, self.wait(self.start_job("turn", run_turn), 5)

                key = str(body.get("key", "W")).upper()
                secs = min(5.0, max(0.1, float(body.get("seconds", 0.6))))
                if key not in ("W", "A", "S", "D"):
                    return 400, {"ok": False, "code": "vrchat.move-bad-key", "message": "无效的移动方向", "hint": "使用 W/A/S/D"}

                def run_walk(_job):
                    self.session.controls.tap(key, secs)
                    return {"ok": True, "status": "ok", "message": f"已移动 {key} {secs}s", "key": key, "seconds": secs}

                return 200, self.wait(self.start_job("walk", run_walk), secs + 3)
            if method == "POST" and path == "/follow":
                name = str(body.get("name", "")).strip()
                if not name:
                    return 400, {"ok": False, "status": "bad_request", "message": "缺少 name 参数"}
                job = self.start_job(
                    "follow",
                    lambda current: self.follow(
                        name,
                        body.get("search_seconds"),
                        body.get("follow_seconds"),
                        bool(body.get("forever", False)),
                        int(body.get("max_crops", 24)),
                        body.get("search_route") is True,
                        current,
                    ),
                )
                if not body.get("wait", True):
                    return 202, {"ok": True, "status": "running", "task_id": job.id, "message": "已提交跟随任务"}
                return 200, self.wait(job, float(body.get("timeout", 120)))
            if method == "POST" and path == "/scout":
                job = self.start_job(
                    "scout",
                    lambda _job: self.scout(body.get("points"), body.get("sweep_steps")),
                )
                if not body.get("wait", True):
                    return 202, {"ok": True, "status": "running", "task_id": job.id, "message": "已提交侦察任务"}
                return 200, self.wait(job, float(body.get("timeout", 180)))
            return 404, {"ok": False, "status": "not_found", "message": f"未知接口 {method} {path}", "see": "GET /"}
        except BusyError as exc:
            return 409, {"ok": False, "status": "busy", "message": str(exc)}

    def serve_forever(self) -> None:
        agent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # 空闲 keep-alive 连接不要一直占着线程（到点自动关闭）
            timeout = 30

            def log_message(self, fmt: str, *args) -> None:  # 静默访问日志
                return

            def _reply(self, status: int, payload: dict | str) -> None:
                ply = isinstance(payload, str)
                data = (payload if ply else json.dumps(payload, ensure_ascii=False, indent=2)).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream" if ply else "application/json; charset=utf-8")
                if ply:
                    self.send_header("Content-Disposition", 'attachment; filename="vrchat-map.ply"')
                self.send_header("Content-Length", str(len(data)))
                # 本地小接口不需要复用连接，明确关闭可避免客户端留着空闲连接后突然 RST
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    self.close_connection = True

            def _read_body(self) -> dict:
                length = int(self.headers.get("Content-Length") or 0)
                if not length:
                    return {}
                raw = self.rfile.read(length)
                try:
                    return json.loads(raw.decode("utf-8")) or {}
                except Exception:
                    return {}

            def _dispatch(self, method: str) -> None:
                try:
                    body = self._read_body() if method == "POST" else {}
                    status, payload = agent.handle(method, self.path, body)
                except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                    self.close_connection = True
                    return
                except Exception as exc:  # 业务异常不要直接断连，回 500 方便 agent 判断
                    traceback.print_exc()
                    status, payload = 500, {
                        "ok": False,
                        "status": "error",
                        "message": f"服务器内部错误: {type(exc).__name__}: {exc}",
                    }
                self._reply(status, payload)

            def do_GET(self) -> None:  # noqa: N802
                self._dispatch("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._dispatch("POST")

        httpd = QuietThreadingHTTPServer((self.host, self.port), Handler)
        print(f"[server] http://{self.host}:{self.port}  控制={self.session.control_mode}  "
              f"区域={self.session.capture.region.as_tuple()}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            job = self._job
            if job is not None and job.finished is None:
                job.cancelled.set()
            try:
                self.session.controls.release_all()
            except Exception:
                pass
            if job is not None and job.recording is not None:
                self.session.mapper.set_recording(None)
                job.recording.finish({"task_id": job.id, "kind": job.kind,
                                      "status": "aborted", "reason": "server_shutdown"})
            self.session.capture.close()


class BusyError(RuntimeError):
    pass


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="VRChat 跟随服务（AI agent 用）")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--window", default="VRChat")
    parser.add_argument("--osc", type=int, nargs="?", const=9000, default=9000,
                        help="OSC 端口，默认 9000；给 0 表示只看不动")
    parser.add_argument("--no-osc", action="store_true", help="只用来看，不下发控制")
    parser.add_argument("--region", default=None)
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    server = AgentServer(
        cfg,
        host=args.host,
        port=args.port,
        window=args.window or None,
        osc_port=None if args.no_osc or args.osc == 0 else args.osc,
        region=args.region,
    )
    try:
        server.serve_forever()
    except OSError as exc:
        if getattr(exc, "winerror", None) in (10013, 10048):
            print(f"无法监听 {args.host}:{args.port}。如果已有实例在运行，请关闭该实例后再启动。({exc})",
                  file=sys.stderr)
            return 1
        raise
    return 0
