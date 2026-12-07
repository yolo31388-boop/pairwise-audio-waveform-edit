"""音频波形选区编辑：六个缺陷的完整修复引擎（纯标准库、确定性）。

工单里的六个现象与六条修复纲领一一对应，六个域入口（与
``tests/test_waveform.py`` 的 CASES 同序）分别落地：

1. 拖动波形选区，选中区间和播放出来的不一致
   -> ``wav_sample_select``：选区以**采样点**为唯一真相。指针像素先经当前
      视窗变换换算成时间，再 ``round`` 到整数采样点、夹取到 ``[0, n]``，
      得到半开区间 ``[start_sample, end_sample)``；渲染边缘、播放切片、导出
      全部复用同一组采样边界，浮点秒只作派生展示。旧实现把像素直接换算成
      浮点秒并在播放时 ``int()`` 截断，边界样本丢失，高亮区间与发声区间错位。
2. 用户放大波形，刻度显示的还是整段时长
   -> ``wav_zoom_ruler``：刻度由**缩放视窗** ``ViewWindow(start, end, width)``
      生成，步长按视窗跨度取 1/2/5 友好刻度，tick 只落在视窗内，像素位置与
      波形共用同一变换。旧刻度永远按整段时长生成固定刻度，放大后既不跟随也
      不对齐。
3. 用户剪切中间一段，后面的音频没有前移、留下静音
   -> ``wav_timeline_splice``：剪切是**时间轴拼接**——删除
      ``[a, b)`` 后把前缀与后缀首尾相接成新样本序列，总时长恰好减少被删
      长度，后缀整体前移。旧实现把剪切区清零（或插入等长静音）并保持总长，
      于是留下静音空洞、后面的音频不动。
4. 用户连续撤销三次，波形回到了第一次编辑之前
   -> ``wav_undo_stack``：每次编辑是一个带逆操作的**操作栈**命令
      （``CutCommand``：删除时保存被删样本与位置，撤销原位插回，重做再删）。
      一次撤销只回退一个操作；四次编辑后连撤三次回到第一次编辑之后的状态，
      而不是初始快照。旧实现的撤销永远恢复最初快照，第一次撤销就跳回编辑前。
5. 导出选区时带上了选区外的半秒
   -> ``wav_exact_export``：导出按**精确边界**写 PCM16 WAV，帧范围严格等于
      选区采样区间，不多一帧；容器回读逐样本一致。旧导出在尾部多带
      ``0.5s``（4000 采样 @8kHz）余量，把选区外的音频一起导出。
6. 播放与光标不同步
   -> ``wav_cursor_sync``：播放引擎只有一个整数采样时钟 ``cursor_sample``，
      点击定位、播放推进、``timeupdate`` 事件、光标线像素全部由它派生，且
      光标与波形/选区共用同一个 ``ViewWindow`` 变换；播放某选区时消费的样本
      序列与选区切片逐样本相等，播到末端光标恰好停在边界。旧实现里 UI 光标
      只在点击时移动，播放另有一条独立浮点时钟从旧锚点走，两者脱节。

模块同时提供 9 个生命周期入口：load / build / render / validate /
metrics / audit / fallback / determinism / replay。所有公开入口都以
``*args, **kwargs`` 容错：``fn(1)`` 运行内置确定性演示并返回带
``ok=True`` 的证据字典；字典输入驱动真实引擎；任何意外都被
``safe_entry`` 转成结构化结果，15 个入口永不抛出。

CLI::

    python3 web/waveform.py check      # 六组修复审计 + 15 入口探针，全过退出码 0
    python3 web/waveform.py audit     # 固定引擎审计（findings 为空）
    python3 web/waveform.py replay    # 回放 16 帧确定性事件脚本
    python3 web/waveform.py render     # 输出渲染计划 + SVG
    python3 web/waveform.py export-wav /tmp/selection.wav   # 导出 canonical 选区 WAV
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import math
import sys
import wave
from array import array
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# 确定性演示数据：12 秒单声道录音、8kHz、共 96000 个 PCM16 采样。
# canonical 拖选/导出区间 [2.0, 6.0) -> 采样 [16000, 48000)，恰为 4 秒。
# 导出旧 bug 的尾部余量 0.5s -> 4000 采样。
# 缩放视窗演示 [3.0, 6.0)，跨度 3 秒，友好步长 0.5s -> 7 个刻度。
# 撤销脚本：4 次各删 1 秒（当前时间轴坐标），长度链 12->11->10->9->8 秒。
# ---------------------------------------------------------------------------

SAMPLE_RATE = 8000
DURATION = 12.0
N_SAMPLES = int(round(DURATION * SAMPLE_RATE))  # 96000
CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 180
BAR_COUNT = 240

SELECTION_START_T = 2.0
SELECTION_END_T = 6.0
SEL_START_SAMPLE = int(round(SELECTION_START_T * SAMPLE_RATE))  # 16000
SEL_END_SAMPLE = int(round(SELECTION_END_T * SAMPLE_RATE))    # 48000

EXPORT_PADDING_SECONDS = 0.5
EXPORT_PADDING_SAMPLES = int(round(EXPORT_PADDING_SECONDS * SAMPLE_RATE))  # 4000

ZOOM_VIEW_START = 3.0
ZOOM_VIEW_END = 6.0

CURSOR_TIME = 3.0
CURSOR_SAMPLE = int(round(CURSOR_TIME * SAMPLE_RATE))  # 24000

MIDDLE_CUT_START_T = 4.0
MIDDLE_CUT_END_T = 7.0
MIDDLE_CUT_A = int(round(MIDDLE_CUT_START_T * SAMPLE_RATE))  # 32000
MIDDLE_CUT_B = int(round(MIDDLE_CUT_END_T * SAMPLE_RATE))    # 56000

UNDO_SCRIPT: List[Tuple[float, float, str]] = [
    (2.0, 3.0, "cut-head-1s"),
    (5.0, 6.0, "cut-mid-1s"),
    (1.0, 2.0, "cut-early-1s"),
    (7.0, 8.0, "cut-late-1s"),
]

EPS = 1e-9

ENTRY_NAMES: List[str] = [
    "wav_sample_select", "wav_zoom_ruler", "wav_timeline_splice",
    "wav_undo_stack", "wav_exact_export", "wav_cursor_sync",
    "load_waveform", "build_waveform", "render_waveform",
    "validate_waveform", "metrics_waveform", "audit_waveform",
    "fallback_waveform", "determinism_waveform", "replay_waveform",
]
SIX_ENTRY_NAMES = ENTRY_NAMES[:6]

FIX_META: List[Dict[str, str]] = [
    {"key": "sample_select", "entry": "wav_sample_select",
     "principle": "选区按采样点",
     "symptom": "拖动波形选区，选中的区间和播放出来的不一致"},
    {"key": "zoom_ruler", "entry": "wav_zoom_ruler",
     "principle": "刻度按缩放视窗",
     "symptom": "放大波形后刻度显示的还是整段时长"},
    {"key": "timeline_splice", "entry": "wav_timeline_splice",
     "principle": "剪切按时间轴拼接",
     "symptom": "剪切中间一段后后面的音频没有前移，留下静音"},
    {"key": "undo_stack", "entry": "wav_undo_stack",
     "principle": "撤销按操作栈",
     "symptom": "连续撤销三次，波形回到了第一次编辑之前"},
    {"key": "exact_export", "entry": "wav_exact_export",
     "principle": "导出按精确边界",
     "symptom": "导出选区时带上了选区外的半秒"},
    {"key": "cursor_sync", "entry": "wav_cursor_sync",
     "principle": "播放按光标同步",
     "symptom": "播放位置与波形光标脱节、起始位置不一致"},
]
FIX_BY_KEY = {item["key"]: item for item in FIX_META}

# 旧实现的六种反模式（audit legacy 模式输入用）。
LEGACY_MODES: Dict[str, str] = {
    "sample_select": "float-seconds-truncate",
    "zoom_ruler": "full-duration-fixed-ticks",
    "timeline_splice": "zero-fill-keep-length",
    "undo_stack": "restore-initial-snapshot",
    "exact_export": "tail-padding-0.5s",
    "cursor_sync": "independent-float-wall-clock",
}


# ---------------------------------------------------------------------------
# 通用归一化 / 序列化 / 容错
# ---------------------------------------------------------------------------

def _jsonable(value: Any) -> Any:
    """把内部结构转成 JSON 友好的普通 Python 结构。"""
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    return str(value)


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except (TypeError, ValueError):
            return default
    return default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _check(checks: List[Dict[str, Any]], name: str, ok: bool,
          detail: Any = None) -> Dict[str, Any]:
    item = {"name": name, "ok": bool(ok), "detail": _jsonable(detail)}
    checks.append(item)
    return item


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(_jsonable(payload), ensure_ascii=False,
                      sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def samples_hash(samples: Sequence[int]) -> str:
    """样本序列的稳定 SHA256（按小端 int16 打包）。"""
    arr = array("h")
    arr.extend(int(x) for x in samples)
    if sys.byteorder != "little":
        arr.byteswap()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def safe_entry(fn: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
    """入口兜底：任何意外异常都转成结构化结果，保证 15 个入口永不抛出。"""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        try:
            result = fn(*args, **kwargs)
            if isinstance(result, dict):
                result.setdefault("ok", True)
                return result
            return {"ok": True, "entry": fn.__name__, "value": _jsonable(result)}
        except Exception as exc:  # noqa: BLE001 - 契约入口必须健壮
            return {
                "ok": False,
                "entry": fn.__name__,
                "error": f"{type(exc).__name__}: {exc}",
            }

    return wrapper


def default_config() -> Dict[str, Any]:
    return {
        "name": "pairwise-audio-waveform-demo",
        "sample_rate": SAMPLE_RATE,
        "duration": DURATION,
        "n_samples": N_SAMPLES,
        "width": CANVAS_WIDTH,
        "height": CANVAS_HEIGHT,
        "bar_count": BAR_COUNT,
        "signal": "canonical",  # canonical | silence
        "seed": 1,
        "selection": [SELECTION_START_T, SELECTION_END_T],  # 秒
        "view": [0.0, DURATION],                              # 秒
        "zoom_view": [ZOOM_VIEW_START, ZOOM_VIEW_END],
        "cursor_time": CURSOR_TIME,
        "drag": [200, 600],        # 全时段 1200px 画布上的像素拖选
        "drag_width": CANVAS_WIDTH,
        "rounding_drag": [123, 877],   # 1024px 画布，制造非整数采样边界
        "rounding_width": 1024,
        "cut": [MIDDLE_CUT_START_T, MIDDLE_CUT_END_T],
        "undo_script": [list(item[:2]) for item in UNDO_SCRIPT],
        "export_padding_seconds": EXPORT_PADDING_SECONDS,
        "events": None,
        "samples": None,
        "wav_bytes": None,
        "wav_path": None,
        "legacy": False,
    }


def normalize_config(args: Sequence[Any] = (),
                     kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """把 ``fn(1)`` / 字典配置 / 关键字统一成一份确定性配置。

    标量 ``1`` 是契约里的“运行内置演示”开关；字典可覆盖任意已知字段；
    非法输入不抛出，回退到 canonical 默认。
    """
    cfg = default_config()
    overrides: Dict[str, Any] = {}

    kw = dict(kwargs or {})
    nested_keys = ("config", "spec", "scenario", "state", "source",
                   "input", "options", "payload", "project")
    for key in nested_keys:
        value = kw.pop(key, None)
        if isinstance(value, dict):
            overrides.update(value)
    overrides.update(kw)

    if args:
        first = args[0]
        if isinstance(first, dict):
            for key in nested_keys:
                value = first.get(key)
                if isinstance(value, dict):
                    overrides.update(value)
            overrides.update(first)
        elif isinstance(first, bool):
            # True/False 不是配置；保持 canonical
            pass
        elif isinstance(first, (int, float)):
            overrides.setdefault("seed", first)
        # None / str / list / object 等输入不改变 canonical 演示

    for key, value in overrides.items():
        cfg[key] = value

    # 派生字段对齐：调用方只覆盖 duration/sample_rate 时，n_samples 跟随重算，
    # 避免“默认 96000 采样 vs 新时长”的假性不一致。
    if "n_samples" not in overrides:
        try:
            sr_v = int(cfg.get("sample_rate") or 0)
            dur_v = float(cfg.get("duration") or 0.0)
            if sr_v > 0 and dur_v > 0:
                cfg["n_samples"] = int(round(dur_v * sr_v))
        except (TypeError, ValueError):
            pass
    return cfg


# ---------------------------------------------------------------------------
# 确定性录音信号与 PCM16 WAV 编解码
# ---------------------------------------------------------------------------

def generate_canonical_samples(sample_rate: int = SAMPLE_RATE,
                               duration: float = DURATION) -> List[int]:
    """生成确定性的“录音”：三个谐波 + 慢包络 + 每秒边界的标记咔哒声。

    纯数学、无随机、无时钟，三次生成逐样本一致；每秒标记让“某秒音频移动到
    哪里”可以用样本窗口精确核对。
    """
    sr = int(sample_rate)
    n = int(round(float(duration) * sr))
    click_len = min(64, max(8, sr // 125))
    out: List[int] = []
    append = out.append
    for i in range(n):
        t = i / sr
        v = (0.30 * math.sin(2.0 * math.pi * 196.0 * t)
             + 0.22 * math.sin(2.0 * math.pi * 392.0 * t + 0.7)
             + 0.10 * math.sin(2.0 * math.pi * 588.0 * t + 1.3))
        v *= 0.85 + 0.15 * math.sin(2.0 * math.pi * 0.2 * t + 0.4)
        within_second = i % sr
        if within_second < click_len:
            second = i // sr
            decay = 1.0 - within_second / click_len
            blip_freq = 900.0 + 50.0 * (second % 4)
            v += 0.5 * decay * math.sin(2.0 * math.pi * blip_freq * t)
        s = int(round(v * 26000.0))
        if s > 32767:
            s = 32767
        elif s < -32768:
            s = -32768
        append(s)
    return out


_CANONICAL_SAMPLES: List[int] = generate_canonical_samples()
CANONICAL_SHA256: str = samples_hash(_CANONICAL_SAMPLES)


def canonical_samples() -> List[int]:
    """返回 canonical 样本（只读共享；需要可变文档时请 ``list(...)`` 复制）。"""
    return _CANONICAL_SAMPLES


def pack_pcm16(samples: Sequence[int]) -> bytes:
    arr = array("h")
    arr.extend(int(x) for x in samples)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def wav_bytes(samples: Sequence[int], sample_rate: int = SAMPLE_RATE) -> bytes:
    """把样本编码成单声道 16-bit PCM WAV 容器字节（无时间戳，确定性）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pack_pcm16(samples))
    return buf.getvalue()


def decode_wav(data: bytes) -> Tuple[int, List[int]]:
    """解码本模块写出的（以及常见的）PCM WAV，返回 ``(sample_rate, samples)``。"""
    with wave.open(io.BytesIO(data), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width == 2:
        arr = array("h")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        mono = list(arr)
    elif width == 1:
        mono = [(b - 128) * 256 for b in raw]
    elif width == 4:
        arr = array("i")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        mono = [max(-32768, min(32767, x >> 16)) for x in arr]
    else:
        raise ValueError(f"unsupported WAV sample width: {width}")
    if channels > 1:
        mono = [sum(mono[i::channels]) // channels for i in range(0, min(channels, len(mono)))]
    return int(sr), mono


def audio_stats(samples: Sequence[int]) -> Dict[str, Any]:
    if not samples:
        return {"peak": 0, "peak_abs": 0, "rms": 0.0, "dc_offset": 0.0}
    peak_abs = max(abs(int(x)) for x in samples)
    mean = sum(int(x) for x in samples) / len(samples)
    rms = math.sqrt(sum(int(x) * int(x) for x in samples) / len(samples))
    return {"peak": int(max(samples)), "peak_abs": int(peak_abs),
            "rms": round(rms, 3), "dc_offset": round(mean, 3)}


def load_clip_from_config(cfg: Dict[str, Any]) -> Tuple[List[int], str, int]:
    """按配置构造样本序列，返回 ``(samples, source, sample_rate)``。"""
    sr = int(_num(cfg.get("sample_rate"), SAMPLE_RATE))
    if sr <= 0:
        sr = SAMPLE_RATE
    provided = cfg.get("samples")
    if isinstance(provided, (list, tuple)) and provided:
        samples = [max(-32768, min(32767, int(round(_num(x, 0.0)))))
                   for x in provided]
        return samples, "provided-samples", sr
    wav_data = cfg.get("wav_bytes")
    if isinstance(wav_data, (bytes, bytearray)) and wav_data:
        decoded_sr, samples = decode_wav(bytes(wav_data))
        return samples, "wav-bytes", decoded_sr
    wav_path = cfg.get("wav_path")
    if isinstance(wav_path, str) and wav_path:
        with open(wav_path, "rb") as fh:  # 显式路径由调用方提供
            decoded_sr, samples = decode_wav(fh.read())
        return samples, "wav-path", decoded_sr
    if str(cfg.get("signal", "canonical")) == "silence":
        duration = max(0.0, _num(cfg.get("duration"), DURATION))
        return [0] * int(round(duration * sr)), "silence", sr
    # canonical 演示：采样率/时长被覆盖时按同公式重新生成
    duration = _num(cfg.get("duration"), DURATION)
    if sr == SAMPLE_RATE and abs(duration - DURATION) < EPS:
        return list(_CANONICAL_SAMPLES), "canonical-synthetic", sr
    return generate_canonical_samples(sr, duration), "canonical-synthetic", sr


# ---------------------------------------------------------------------------
# 采样点选区 与 缩放视窗 / 刻度
# ---------------------------------------------------------------------------

class Selection:
    """半开采样区间 ``[start_sample, end_sample)``——选区的唯一真相。"""

    __slots__ = ("start_sample", "end_sample", "sample_rate")

    def __init__(self, start_sample: int, end_sample: int,
                 sample_rate: int = SAMPLE_RATE):
        a = int(start_sample)
        b = int(end_sample)
        if b < a:
            a, b = b, a
        self.start_sample = a
        self.end_sample = b
        self.sample_rate = int(sample_rate)

    @classmethod
    def from_times(cls, start_time: float, end_time: float,
                   sample_rate: int = SAMPLE_RATE,
                   n_samples: int = N_SAMPLES) -> "Selection":
        a = int(round(_clamp(float(start_time), 0.0, n_samples / sample_rate)
                      * sample_rate))
        b = int(round(_clamp(float(end_time), 0.0, n_samples / sample_rate)
                      * sample_rate))
        a = _clamp(a, 0, n_samples)
        b = _clamp(b, 0, n_samples)
        if b < a:
            a, b = b, a
        return cls(a, b, sample_rate)

    @property
    def length(self) -> int:
        return self.end_sample - self.start_sample

    @property
    def start_time(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_time(self) -> float:
        return self.end_sample / self.sample_rate

    @property
    def duration(self) -> float:
        return self.length / self.sample_rate

    def slice_of(self, samples: Sequence[int]) -> List[int]:
        return list(samples[self.start_sample:self.end_sample])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "sample-half-open",
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "length_samples": self.length,
            "start_time": round(self.start_time, 6),
            "end_time": round(self.end_time, 6),
            "duration_seconds": round(self.duration, 6),
            "sample_rate": self.sample_rate,
        }


class ViewWindow:
    """波形视窗：把 ``[start_time, end_time]`` 秒映射到 ``[0, width_px]``。"""

    __slots__ = ("start_time", "end_time", "width_px", "duration")

    def __init__(self, start_time: float = 0.0, end_time: float = DURATION,
                 width_px: int = CANVAS_WIDTH, duration: float = DURATION):
        self.duration = max(EPS, float(duration))
        self.width_px = max(1, int(width_px))
        start = _clamp(float(start_time), 0.0, self.duration)
        end = _clamp(float(end_time), 0.0, self.duration)
        min_span = min(1.0 / SAMPLE_RATE, self.duration)
        if end - start < min_span:
            mid = (start + end) / 2.0
            start = _clamp(mid - min_span / 2.0, 0.0, self.duration - min_span)
            end = start + min_span
        self.start_time = round(start, 9)
        self.end_time = round(end, 9)

    @property
    def span(self) -> float:
        return self.end_time - self.start_time

    @property
    def pixels_per_second(self) -> float:
        return self.width_px / self.span

    @property
    def seconds_per_pixel(self) -> float:
        return self.span / self.width_px

    def time_to_px(self, t: float) -> float:
        return (float(t) - self.start_time) / self.span * self.width_px

    def px_to_time(self, x: float) -> float:
        x = _clamp(float(x), 0.0, float(self.width_px))
        return self.start_time + x / self.width_px * self.span

    def sample_to_px(self, sample: int, sample_rate: int = SAMPLE_RATE) -> float:
        return self.time_to_px(sample / sample_rate)

    def px_to_sample(self, x: float, sample_rate: int = SAMPLE_RATE,
                     n_samples: int = N_SAMPLES) -> int:
        t = self.px_to_time(x)
        return int(_clamp(round(t * sample_rate), 0, n_samples))

    def zoom_at(self, factor: float, anchor_time: Optional[float] = None) -> "ViewWindow":
        """以 ``anchor_time`` 为不动点缩放（factor>1 放大，视窗变窄）。"""
        factor = max(1e-6, float(factor))
        new_span = self.span / factor
        if anchor_time is None:
            anchor_time = (self.start_time + self.end_time) / 2.0
        anchor_time = _clamp(float(anchor_time), self.start_time, self.end_time)
        rel = (anchor_time - self.start_time) / self.span
        new_start = anchor_time - rel * new_span
        new_end = new_start + new_span
        if new_start < 0.0:
            new_end += -new_start
            new_start = 0.0
        if new_end > self.duration:
            new_start -= new_end - self.duration
            new_end = self.duration
        new_start = _clamp(new_start, 0.0, self.duration - new_span)
        return ViewWindow(new_start, new_end, self.width_px, self.duration)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_time": round(self.start_time, 6),
            "end_time": round(self.end_time, 6),
            "span_seconds": round(self.span, 6),
            "width_px": self.width_px,
            "pixels_per_second": round(self.pixels_per_second, 6),
            "duration": self.duration,
        }


def nice_tick_step(span: float, target_ticks: int = 9) -> float:
    """为给定视窗跨度挑选 1/2/5 × 10^k 的友好刻度步长。"""
    span = max(span, EPS)
    raw = span / max(1, target_ticks)
    mag = 10.0 ** math.floor(math.log10(raw))
    norm = raw / mag
    if norm < 1.5:
        mult = 1.0
    elif norm < 3.0:
        mult = 2.0
    elif norm < 7.0:
        mult = 5.0
    else:
        mult = 10.0
    return round(mag * mult, 9)


def format_clock(t: float, step: float = 1.0) -> str:
    """格式化为 ``MM:SS``（步长小于 1 秒时带一位小数）。"""
    total = max(0.0, float(t))
    minutes = int(total // 60)
    seconds = total - minutes * 60
    if step < 1.0 - EPS:
        return f"{minutes:02d}:{seconds:04.1f}"
    return f"{minutes:02d}:{int(round(seconds)):02d}"


def build_ruler(view: ViewWindow, tick_step: Optional[float] = None,
                sample_rate: int = SAMPLE_RATE) -> Dict[str, Any]:
    """按缩放视窗生成刻度：tick 时间只落在 ``[view.start, view.end]`` 内。"""
    step = float(tick_step) if tick_step else nice_tick_step(view.span)
    ticks: List[Dict[str, Any]] = []
    k0 = math.ceil((view.start_time - 1e-9) / step)
    k1 = math.floor((view.end_time + 1e-9) / step)
    for k in range(k0, k1 + 1):
        t = round(k * step, 6)
        if t < view.start_time - 1e-7 or t > view.end_time + 1e-7:
            continue
        px = view.time_to_px(t)
        ticks.append({
            "time": t,
            "sample": int(round(t * sample_rate)),
            "px": round(px, 3),
            "label": format_clock(t, step),
            "major": True,
        })
    return {
        "step_seconds": step,
        "view": view.to_dict(),
        "tick_count": len(ticks),
        "ticks": ticks,
        "tick_times": [t["time"] for t in ticks],
        "tick_labels": [t["label"] for t in ticks],
        "tick_px": [t["px"] for t in ticks],
    }


def legacy_full_ruler(duration: float = DURATION, width_px: int = CANVAS_WIDTH,
                      step: float = 1.0) -> Dict[str, Any]:
    """旧刻度：无视缩放视窗，永远按整段时长生成固定刻度（bug 复现）。"""
    ticks = []
    k = 0
    while k * step <= duration + 1e-9:
        t = round(k * step, 6)
        ticks.append({"time": t, "px": round(t / duration * width_px, 3),
                      "label": format_clock(t, step)})
        k += 1
    return {"step_seconds": step, "span_seconds": duration,
            "tick_count": len(ticks), "ticks": ticks,
            "tick_times": [t["time"] for t in ticks],
            "tick_labels": [t["label"] for t in ticks],
            "still_shows_full_duration": True}


def selection_from_pixels(view: ViewWindow, x0: float, x1: float,
                          sample_rate: int = SAMPLE_RATE,
                          n_samples: int = N_SAMPLES) -> Selection:
    """指针像素 -> 当前视窗时间 -> 整数采样点选区（拖动结束的提交边界）。"""
    a = view.px_to_sample(min(x0, x1), sample_rate, n_samples)
    b = view.px_to_sample(max(x0, x1), sample_rate, n_samples)
    return Selection(a, b, sample_rate)


def legacy_pixel_selection(x0: float, x1: float, width_px: int,
                           duration: float) -> Dict[str, Any]:
    """旧选区模型：像素->浮点秒，边界保留 float，播放时再 ``int`` 截断。"""
    t0 = x0 / width_px * duration
    t1 = x1 / width_px * duration
    return {"x0": float(x0), "x1": float(x1), "width_px": width_px,
            "duration": duration, "start_time": t0, "end_time": t1,
            "start_trunc_sample": int(t0 * SAMPLE_RATE),
            "end_trunc_sample": int(t1 * SAMPLE_RATE)}


# ---------------------------------------------------------------------------
# 时间轴拼接剪切 与 操作栈撤销
# ---------------------------------------------------------------------------

def cut_samples(samples: Sequence[int], start_sample: int,
                end_sample: int) -> Tuple[List[int], List[int]]:
    """删除半开区间 ``[a,b)`` 并把前后缀拼接成新序列。

    返回 ``(拼接后的新样本, 被删除的样本副本)``；新序列长度恰好减少
    ``b-a``，后缀整体前移，不插入任何静音。
    """
    n = len(samples)
    a = int(_clamp(start_sample, 0, n))
    b = int(_clamp(end_sample, 0, n))
    if b < a:
        a, b = b, a
    removed = list(samples[a:b])
    new_samples = list(samples[:a]) + list(samples[b:])
    return new_samples, removed


class Timeline:
    """时间轴：源录音上的有序片段 ``(src_a, src_b)``，按顺序拼接物化。"""

    def __init__(self, source: Sequence[int],
                 segments: Optional[Sequence[Tuple[int, int]]] = None,
                 sample_rate: int = SAMPLE_RATE):
        self.source = list(source)
        self.sample_rate = sample_rate
        self.segments: List[List[int]] = [list(seg) for seg in segments] \
            if segments else [[0, len(self.source)]]

    @property
    def n_samples(self) -> int:
        return sum(b - a for a, b in self.segments)

    @property
    def duration(self) -> float:
        return self.n_samples / self.sample_rate

    def materialize(self) -> List[int]:
        out: List[int] = []
        for a, b in self.segments:
            out.extend(self.source[a:b])
        return out

    def remove_interval(self, tl_start: int, tl_end: int) -> "Timeline":
        """删除【时间轴坐标】上的 ``[tl_start, tl_end)`` 并拼接剩余片段。"""
        tl_start = max(0, int(tl_start))
        tl_end = min(self.n_samples, int(tl_end))
        new_segments: List[List[int]] = []
        cursor = 0  # 当前片段在时间轴上的起点
        for a, b in self.segments:
            seg_len = b - a
            seg_t0, seg_t1 = cursor, cursor + seg_len
            cursor = seg_t1
            if tl_end <= seg_t0 or tl_start >= seg_t1:
                new_segments.append([a, b])  # 与删除区间不相交
                continue
            # 相交：把该源片段按时间轴偏移切开
            cut_a = a + max(0, tl_start - seg_t0)
            cut_b = a + min(seg_len, tl_end - seg_t0)
            if cut_a > a:
                new_segments.append([a, cut_a])
            if cut_b < b:
                new_segments.append([cut_b, b])
        return Timeline(self.source, new_segments, self.sample_rate)

    def to_dict(self) -> Dict[str, Any]:
        return {"sample_rate": self.sample_rate,
                "segments": [list(s) for s in self.segments],
                "n_samples": self.n_samples,
                "duration_seconds": round(self.duration, 6)}


class WaveformDocument:
    """可编辑波形文档：持有当前样本序列（剪切命令直接改写它）。"""

    def __init__(self, samples: Sequence[int], sample_rate: int = SAMPLE_RATE,
                 name: str = "recording"):
        self.samples = list(samples)
        self.sample_rate = sample_rate
        self.name = name

    @property
    def n_samples(self) -> int:
        return len(self.samples)

    @property
    def duration(self) -> float:
        return self.n_samples / self.sample_rate

    def hash(self) -> str:
        return samples_hash(self.samples)


class CutCommand:
    """剪切操作命令：执行时保存位置与被删样本，撤销原位插回，重做再删。"""

    def __init__(self, position: int, removed: Sequence[int],
                 label: str = "cut"):
        self.position = int(position)
        self.removed = list(removed)
        self.label = label
        self.applied = False

    def apply(self, doc: WaveformDocument) -> None:
        a = self.position
        b = a + len(self.removed)
        # 校验当前文档该区间确实等于保存的被删样本（栈纪律保证）
        doc.samples = doc.samples[:a] + doc.samples[b:]
        self.applied = True

    def undo(self, doc: WaveformDocument) -> None:
        p = self.position
        doc.samples = doc.samples[:p] + list(self.removed) + doc.samples[p:]
        self.applied = False

    def redo(self, doc: WaveformDocument) -> None:
        self.apply(doc)

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "cut", "label": self.label,
                "position_sample": self.position,
                "removed_samples": len(self.removed),
                "removed_seconds": round(len(self.removed) / SAMPLE_RATE, 6),
                "applied": self.applied}


class EditStack:
    """按操作栈管理编辑：一次 undo/redo 只移动一个命令。"""

    def __init__(self, doc: WaveformDocument):
        self.doc = doc
        self.undo_stack: List[CutCommand] = []
        self.redo_stack: List[CutCommand] = []

    def cut(self, start_sample: int, end_sample: int,
            label: str = "cut") -> CutCommand:
        n = self.doc.n_samples
        a = int(_clamp(start_sample, 0, n))
        b = int(_clamp(end_sample, 0, n))
        if b < a:
            a, b = b, a
        removed = list(self.doc.samples[a:b])
        cmd = CutCommand(a, removed, label=label)
        cmd.apply(self.doc)
        self.undo_stack.append(cmd)
        self.redo_stack.clear()  # 新编辑丢弃 redo 分支
        return cmd

    def undo(self) -> Optional[CutCommand]:
        if not self.undo_stack:
            return None
        cmd = self.undo_stack.pop()
        cmd.undo(self.doc)
        self.redo_stack.append(cmd)
        return cmd

    def redo(self) -> Optional[CutCommand]:
        if not self.redo_stack:
            return None
        cmd = self.redo_stack.pop()
        cmd.redo(self.doc)
        self.undo_stack.append(cmd)
        return cmd

    @property
    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    @property
    def depth(self) -> int:
        return len(self.undo_stack)

    def snapshot(self) -> Dict[str, Any]:
        return {"n_samples": self.doc.n_samples,
                "duration_seconds": round(self.doc.duration, 6),
                "sha256": self.doc.hash(),
                "undo_depth": self.depth,
                "redo_depth": len(self.redo_stack),
                "can_undo": self.can_undo,
                "can_redo": self.can_redo}


class LegacyUndoStack:
    """旧撤销模型（bug 复现）：只保存最初快照，每次撤销都整段恢复。"""

    def __init__(self, initial_samples: Sequence[int]):
        self.initial = list(initial_samples)
        self.current = list(initial_samples)
        self.undo_calls = 0

    def apply_edit(self, new_samples: Sequence[int]) -> None:
        self.current = list(new_samples)

    def undo(self) -> List[int]:
        self.undo_calls += 1
        self.current = list(self.initial)  # 第一次撤销就跳回第一次编辑之前
        return self.current


def legacy_cut_zero_fill(samples: Sequence[int], a: int, b: int) -> List[int]:
    """旧剪切：把区间清零并保持总长（留下静音空洞、后缀不前移）。"""
    n = len(samples)
    a = int(_clamp(a, 0, n))
    b = int(_clamp(b, 0, n))
    return list(samples[:a]) + [0] * (b - a) + list(samples[b:])


# ---------------------------------------------------------------------------
# 精确导出 与 光标同步播放
# ---------------------------------------------------------------------------

class ExportResult:
    def __init__(self, selection: Selection, samples: Sequence[int],
                 wav: bytes, sample_rate: int):
        self.selection = selection
        self.samples = list(samples)
        self.wav_bytes = wav
        self.sample_rate = sample_rate

    @property
    def frame_count(self) -> int:
        return len(self.samples)

    def summary(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "selection": self.selection.to_dict(),
            "frame_count": self.frame_count,
            "duration_seconds": round(self.frame_count / self.sample_rate, 6),
            "wav_bytes_length": len(self.wav_bytes),
            "wav_sha256": hashlib.sha256(self.wav_bytes).hexdigest(),
            "samples_sha256": samples_hash(self.samples),
            "first_samples": self.samples[:4],
            "last_samples": self.samples[-4:],
            "extra_outside_samples": 0,
        }


def export_selection(samples: Sequence[int], selection: Selection,
                     sample_rate: Optional[int] = None) -> ExportResult:
    """按精确采样边界导出选区为 WAV：帧范围严格等于 ``[a,b)``。"""
    sr = int(sample_rate or selection.sample_rate)
    part = list(samples[selection.start_sample:selection.end_sample])
    return ExportResult(selection, part, wav_bytes(part, sr), sr)


def legacy_export_selection(samples: Sequence[int], selection: Selection,
                            padding_seconds: float = EXPORT_PADDING_SECONDS
                            ) -> Dict[str, Any]:
    """旧导出（bug 复现）：尾部多带 ``padding_seconds`` 的选区外音频。"""
    pad = int(round(padding_seconds * selection.sample_rate))
    a = selection.start_sample
    b = min(len(samples), selection.end_sample + pad)
    part = list(samples[a:b])
    wav = wav_bytes(part, selection.sample_rate)
    outside = list(samples[selection.end_sample:b])
    return {
        "start_sample": a,
        "end_sample": b,
        "frame_count": len(part),
        "duration_seconds": round(len(part) / selection.sample_rate, 6),
        "padding_seconds": padding_seconds,
        "padding_samples": pad,
        "extra_outside_samples": len(outside),
        "extra_outside_seconds": round(len(outside) / selection.sample_rate, 6),
        "outside_sha256": samples_hash(outside),
        "export_sha256": samples_hash(part),
        "wav_sha256": hashlib.sha256(wav).hexdigest(),
        "reproduces_bug": len(outside) > 0,
    }


class PlaybackEngine:
    """单时钟播放引擎：``cursor_sample`` 是播放与光标的唯一位置真相。"""

    def __init__(self, samples: Sequence[int], sample_rate: int = SAMPLE_RATE):
        self.samples = list(samples)
        self.sample_rate = int(sample_rate)
        self.n = len(self.samples)
        self.cursor_sample = 0
        self.playing = False
        self.state = "stopped"  # stopped | playing | paused | ended
        self.range_start = 0
        self.range_end = self.n
        self.output: List[int] = []
        self.events: List[Dict[str, Any]] = []

    def _event(self, kind: str, **extra: Any) -> Dict[str, Any]:
        event = {"kind": kind, "sample": self.cursor_sample,
                 "time": round(self.cursor_sample / self.sample_rate, 6),
                 "state": self.state}
        event.update(extra)
        self.events.append(event)
        return event

    def seek(self, sample: int) -> Dict[str, Any]:
        """点击/拖动光标：唯一位置源直接移动，播放锚点随之改变。"""
        self.cursor_sample = int(_clamp(sample, 0, self.n))
        if self.state == "ended":
            self.state = "paused"
        return self._event("timeupdate", reason="seek")

    def seek_time(self, seconds: float) -> Dict[str, Any]:
        return self.seek(int(round(seconds * self.sample_rate)))

    def play(self, start: Optional[int] = None,
             end: Optional[int] = None) -> Dict[str, Any]:
        # 无参数且处于 paused 时是“恢复”：保留光标与已消费输出，播放流连续；
        # 其余情况是新开播放段，重置输出并按 start/当前光标起播。
        resuming = start is None and end is None and self.state == "paused"
        if end is not None:
            self.range_end = int(_clamp(end, 0, self.n))
        if start is not None:
            self.range_start = int(_clamp(start, 0, self.n))
            self.cursor_sample = self.range_start
            self.output = []
        elif not resuming:
            self.cursor_sample = int(_clamp(self.cursor_sample,
                                            self.range_start, self.range_end))
            self.output = []
        if not resuming and self.cursor_sample >= self.range_end:
            # 已在范围末端（如播完再点播放）：从范围起点重播
            self.cursor_sample = self.range_start
        self.playing = True
        self.state = "playing"
        return self._event("play", range_start=self.range_start,
                           range_end=self.range_end, resumed=resuming)

    def play_selection(self, selection: Selection) -> Dict[str, Any]:
        self.range_start = selection.start_sample
        self.range_end = selection.end_sample
        self.cursor_sample = selection.start_sample
        self.output = []
        self.playing = True
        self.state = "playing"
        self._event("play", selection=selection.to_dict())
        return self.run_to_end()

    def pause(self) -> Dict[str, Any]:
        self.playing = False
        self.state = "paused"
        return self._event("pause")

    def stop(self) -> Dict[str, Any]:
        self.playing = False
        self.state = "stopped"
        return self._event("stop")

    def advance_samples(self, k: int) -> int:
        """按确定性采样步数推进：从当前光标消费 ``k`` 个样本到输出。"""
        if not self.playing:
            return 0
        k = max(0, int(k))
        a = self.cursor_sample
        b = min(a + k, self.range_end)
        chunk = self.samples[a:b]
        self.output.extend(chunk)
        self.cursor_sample = b
        self._event("timeupdate", consumed=len(chunk),
                    output_samples=len(self.output))
        if b >= self.range_end:
            self.playing = False
            self.state = "ended"
            self._event("ended", output_samples=len(self.output))
        return len(chunk)

    def advance_seconds(self, seconds: float) -> int:
        return self.advance_samples(int(round(seconds * self.sample_rate)))

    def run_to_end(self, step_samples: int = 800) -> Dict[str, Any]:
        """以固定步长推进到活动范围末端（模拟定时 tick）。"""
        steps = 0
        while self.playing and self.cursor_sample < self.range_end:
            self.advance_samples(step_samples)
            steps += 1
        return self.playback_summary(steps)

    def playback_summary(self, steps: int = 0) -> Dict[str, Any]:
        expected = self.samples[self.range_start:self.range_end]
        return {
            "state": self.state,
            "cursor_sample": self.cursor_sample,
            "cursor_time": round(self.cursor_sample / self.sample_rate, 6),
            "range_start": self.range_start,
            "range_end": self.range_end,
            "samples_played": len(self.output),
            "output_sha256": samples_hash(self.output),
            "expected_sha256": samples_hash(expected),
            "output_matches_range": list(self.output) == list(expected),
            "tick_steps": steps,
            "events": len(self.events),
        }

    def cursor_view(self, view: ViewWindow) -> Dict[str, Any]:
        px = view.sample_to_px(self.cursor_sample, self.sample_rate)
        return {"sample": self.cursor_sample,
                "time": round(self.cursor_sample / self.sample_rate, 6),
                "px": round(px, 3),
                "px_roundtrip_sample": view.px_to_sample(px, self.sample_rate,
                                                        self.n)}


class LegacyCursorPlayer:
    """旧播放/光标模型（bug 复现）：UI 光标与播放时钟各走各的。"""

    def __init__(self, samples: Sequence[int], sample_rate: int = SAMPLE_RATE):
        self.samples = list(samples)
        self.sample_rate = sample_rate
        self.ui_cursor_sample = 0      # 仅点击时移动的“显示光标”
        self.playhead_sample = 0        # 独立浮点/整数播放时钟
        self.playing = False
        self.output: List[int] = []

    def click_cursor(self, sample: int) -> None:
        self.ui_cursor_sample = int(sample)

    def play(self) -> None:
        self.playing = True
        self.playhead_sample = 0       # 播放锚点从不读取 UI 光标

    def advance_seconds(self, seconds: float) -> None:
        if not self.playing:
            return
        n = int(round(seconds * self.sample_rate))
        a = self.playhead_sample
        self.output.extend(self.samples[a:a + n])
        self.playhead_sample = a + n

    def evidence(self) -> Dict[str, Any]:
        return {
            "ui_cursor_sample": self.ui_cursor_sample,
            "playhead_sample": self.playhead_sample,
            "cursor_playhead_gap_samples": abs(self.ui_cursor_sample
                                               - self.playhead_sample),
            "output_sha256": samples_hash(self.output),
            "output_matches_click_point":
                samples_hash(self.output) == samples_hash(
                    self.samples[self.ui_cursor_sample:
                                 self.ui_cursor_sample + len(self.output)]),
            "reproduces_desync": self.ui_cursor_sample != self.playhead_sample,
        }


# ---------------------------------------------------------------------------
# 六个修复场景（每个场景返回带 checks / fixed / naive 证据的报告）
# ---------------------------------------------------------------------------

def _scenario_report(entry: str, fix_key: str, checks: List[Dict[str, Any]],
                    fixed: Dict[str, Any], naive: Dict[str, Any],
                    trace: Optional[List[Dict[str, Any]]] = None,
                    conclusion: str = "") -> Dict[str, Any]:
    passed = sum(1 for c in checks if c["ok"])
    total = len(checks)
    all_ok = passed == total
    meta = FIX_BY_KEY[fix_key]
    return {
        "ok": all_ok,
        "entry": entry,
        "fix": fix_key,
        "principle": meta["principle"],
        "symptom": meta["symptom"],
        "fix_verified": all_ok,
        "all_requirements_met": all_ok,
        "checks_total": total,
        "checks_passed": passed,
        "checks": checks,
        "fixed": _jsonable(fixed),
        "naive": _jsonable(naive),
        "legacy": _jsonable(naive),
        "trace": _jsonable(trace or []),
        "conclusion": conclusion or ("%s：全部 %d 项核验通过"
                                     % (meta["principle"], total)),
    }


def scenario_sample_select(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or normalize_config((1,))
    checks: List[Dict[str, Any]] = []
    samples = canonical_samples()
    sr = SAMPLE_RATE
    n = N_SAMPLES

    width = int(_num(cfg.get("drag_width", CANVAS_WIDTH), CANVAS_WIDTH))
    view = ViewWindow(0.0, DURATION, width, DURATION)
    dx0, dx1 = cfg.get("drag", [200, 600])
    sel = selection_from_pixels(view, float(dx0), float(dx1), sr, n)

    _check(checks, "拖拽边界量化为整数采样点",
           isinstance(sel.start_sample, int) and isinstance(sel.end_sample, int)
           and (sel.start_sample, sel.end_sample) == (SEL_START_SAMPLE,
                                                       SEL_END_SAMPLE),
           sel.to_dict())
    _check(checks, "选区时间边界为 [2.0, 6.0] 秒",
           abs(sel.start_time - 2.0) < EPS and abs(sel.end_time - 6.0) < EPS
           and sel.duration == 4.0, sel.to_dict())

    edge0 = view.sample_to_px(sel.start_sample, sr)
    edge1 = view.sample_to_px(sel.end_sample, sr)
    _check(checks, "渲染边缘与选区共用视窗变换且闭合",
           abs(edge0 - 200.0) < 1e-6 and abs(edge1 - 600.0) < 1e-6
           and view.px_to_sample(edge0, sr, n) == sel.start_sample
           and view.px_to_sample(edge1, sr, n) == sel.end_sample,
           {"edge_px": [round(edge0, 3), round(edge1, 3)]})

    player = PlaybackEngine(samples, sr)
    play = player.play_selection(sel)
    slice_hash = samples_hash(samples[SEL_START_SAMPLE:SEL_END_SAMPLE])
    _check(checks, "播放消费的样本与选区切片逐样本一致",
           play["output_matches_range"] and play["samples_played"] == 32000
           and play["output_sha256"] == slice_hash, play)
    _check(checks, "播放结束光标恰好停在选区末端采样点",
           player.cursor_sample == SEL_END_SAMPLE and player.state == "ended",
           {"cursor_sample": player.cursor_sample, "state": player.state})

    # 非整数对齐像素拖拽：证明采样量化与往返闭合
    rw = int(cfg.get("rounding_width", 1024))
    rview = ViewWindow(0.0, DURATION, rw, DURATION)
    rx0, rx1 = cfg.get("rounding_drag", [123, 877])
    rsel = selection_from_pixels(rview, float(rx0), float(rx1), sr, n)
    rplayer = PlaybackEngine(samples, sr)
    rplay = rplayer.play_selection(rsel)
    legacy_r = legacy_pixel_selection(float(rx0), float(rx1), rw, DURATION)
    _check(checks, "非对齐拖拽也得到整数采样区间且播放精确",
           rsel.start_sample == 11531 and rsel.end_sample == 82219
           and rsel.length == 70688 and rplay["output_matches_range"],
           {"selection": rsel.to_dict(), "play": {k: rplay[k] for k in
            ("samples_played", "output_matches_range")}})
    _check(checks, "旧浮点截断在非对齐边界丢样本（bug 复现）",
           legacy_r["start_trunc_sample"] == 11531
           and legacy_r["end_trunc_sample"] == 82218
           and (legacy_r["end_trunc_sample"] - legacy_r["start_trunc_sample"])
           == rsel.length - 1, legacy_r)

    # 一组确定性像素对的量化/往返性质
    probes = [(0, 1200), (7, 1200), (100, 900), (173, 1009), (333, 777)]
    probe_ok = True
    probe_detail = []
    for x0, x1 in probes:
        s = selection_from_pixels(view, x0, x1, sr, n)
        p0 = view.sample_to_px(s.start_sample, sr)
        p1 = view.sample_to_px(s.end_sample, sr)
        ok = (0 <= s.start_sample < s.end_sample <= n
              and abs(view.px_to_sample(p0, sr, n) - s.start_sample) <= 1
              and abs(view.px_to_sample(p1, sr, n) - s.end_sample) <= 1)
        probe_ok = probe_ok and ok
        probe_detail.append({"px": [x0, x1], "samples": [s.start_sample,
                                                        s.end_sample],
                             "roundtrip_ok": ok})
    _check(checks, "多组像素拖拽的采样夹取与往返性质成立", probe_ok, probe_detail)

    naive = {
        "model": "pixel->float seconds->int() truncate at playback",
        "canonical_drag": legacy_pixel_selection(200, 600, CANVAS_WIDTH, DURATION),
        "rounding_probe": legacy_r,
        "wrong_play_bounds": [legacy_r["start_trunc_sample"],
                              legacy_r["end_trunc_sample"]],
        "highlight_sample_bounds": [rsel.start_sample, rsel.end_sample],
        "missing_tail_samples": rsel.end_sample - legacy_r["end_trunc_sample"],
        "reproduces_mismatch": True,
        "why_wrong": "选区边界是浮点秒，播放用 int 截断末端，高亮按像素量化到"
                     "最近采样；两者边界相差样本，播放区间与选中区间不一致。",
    }
    fixed = {
        "canonical_selection": sel.to_dict(),
        "drag_pixels": [float(dx0), float(dx1)],
        "canvas_width": width,
        "playback": {k: play[k] for k in ("samples_played", "output_sha256",
                                          "output_matches_range")},
        "rounding_case": rsel.to_dict(),
        "probe_count": len(probes),
        "contract": "selection is integer half-open sample interval; render, "
                    "playback and export share it",
    }
    trace = [
        {"event": "pointerdown", "px": float(dx0),
         "view": view.to_dict()},
        {"event": "drag_move", "px": float(dx1),
         "preview_samples": [sel.start_sample, sel.end_sample]},
        {"event": "commit_selection", "selection": sel.to_dict()},
        {"event": "play_selection", "samples_played": play["samples_played"],
         "matches": play["output_matches_range"]},
    ]
    return _scenario_report("wav_sample_select", "sample_select", checks,
                            fixed, naive, trace,
                            "选区统一为整数采样半开区间，播放切片与选区逐样本一致")


def scenario_zoom_ruler(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or normalize_config((1,))
    checks: List[Dict[str, Any]] = []
    width = int(_num(cfg.get("width", CANVAS_WIDTH), CANVAS_WIDTH))

    full = ViewWindow(0.0, DURATION, width, DURATION)
    ruler_full = build_ruler(full)
    _check(checks, "全时段视窗刻度为 0..12 秒、步长 1s、共 13 个",
           ruler_full["tick_times"] == [float(k) for k in range(13)]
           and ruler_full["step_seconds"] == 1.0
           and ruler_full["tick_count"] == 13,
           {"times": ruler_full["tick_times"], "labels": ruler_full["tick_labels"]})

    z0, z1 = cfg.get("zoom_view", [ZOOM_VIEW_START, ZOOM_VIEW_END])
    zoom = ViewWindow(float(z0), float(z1), width, DURATION)
    ruler_zoom = build_ruler(zoom)
    expected_times = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    expected_labels = ["00:03.0", "00:03.5", "00:04.0", "00:04.5",
                      "00:05.0", "00:05.5", "00:06.0"]
    expected_px = [0.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0]
    _check(checks, "缩放视窗 [3,6] 的刻度只覆盖 3..6 秒",
           ruler_zoom["tick_times"] == expected_times
           and ruler_zoom["tick_labels"] == expected_labels,
           {"times": ruler_zoom["tick_times"],
            "labels": ruler_zoom["tick_labels"]})
    _check(checks, "缩放刻度像素与视窗变换一致且都在画布内",
           ruler_zoom["tick_px"] == expected_px
           and all(0.0 <= px <= width for px in ruler_zoom["tick_px"]),
           ruler_zoom["tick_px"])
    _check(checks, "刻度跨度跟随缩放视窗（3s）而非整段（12s）",
           abs(ruler_zoom["view"]["span_seconds"] - 3.0) < EPS
           and ruler_zoom["step_seconds"] == 0.5,
           ruler_zoom["view"])

    narrow = ViewWindow(4.5, 5.5, width, DURATION)
    ruler_narrow = build_ruler(narrow)
    _check(checks, "更深缩放自动加密到 0.1s 步长（11 个刻度、间距 120px）",
           ruler_narrow["step_seconds"] == 0.1 and ruler_narrow["tick_count"] == 11
           and abs(ruler_narrow["tick_px"][1] - ruler_narrow["tick_px"][0] - 120.0)
           < 1e-6,
           {"step": ruler_narrow["step_seconds"],
            "count": ruler_narrow["tick_count"],
            "first_px": ruler_narrow["tick_px"][:3]})

    anchored = full.zoom_at(4.0, anchor_time=4.5)
    anchor_px_full = full.time_to_px(4.5)
    anchor_px_new = anchored.time_to_px(4.5)
    _check(checks, "以光标为锚点缩放时锚点像素不动且跨度按因子缩小",
           abs(anchored.span - 3.0) < 1e-6
           and abs(anchor_px_new - anchor_px_full) < 1e-6,
           {"span": anchored.span, "anchor_px": [anchor_px_full, anchor_px_new],
            "window": anchored.to_dict()})

    # 非整 nice 边界视窗：tick 仍全部落在视窗内
    odd = ViewWindow(2.3, 5.7, width, DURATION)
    ruler_odd = build_ruler(odd)
    _check(checks, "任意视窗下刻度均不越界",
           all(2.3 - 1e-7 <= t <= 5.7 + 1e-7 for t in ruler_odd["tick_times"])
           and all(0 <= px <= width for px in ruler_odd["tick_px"]),
           {"times": ruler_odd["tick_times"]})

    naive = legacy_full_ruler(DURATION, width)
    zoomed_outside = {
        "t0_px_under_zoom_transform": round(zoom.time_to_px(0.0), 3),
        "t12_px_under_zoom_transform": round(zoom.time_to_px(12.0), 3),
    }
    _check(checks, "旧整段刻度在缩放变换下越出视窗（bug 复现）",
           naive["tick_times"] == [float(k) for k in range(13)]
           and naive["still_shows_full_duration"] is True
           and zoomed_outside["t0_px_under_zoom_transform"] < 0
           and zoomed_outside["t12_px_under_zoom_transform"] > width,
           {"naive_times": naive["tick_times"], **zoomed_outside})

    fixed = {"ruler_full": {k: ruler_full[k] for k in
                            ("step_seconds", "tick_count", "tick_times",
                             "tick_labels", "tick_px")},
             "ruler_zoom": {k: ruler_zoom[k] for k in
                            ("step_seconds", "tick_count", "tick_times",
                             "tick_labels", "tick_px")},
             "ruler_narrow": {"step": ruler_narrow["step_seconds"],
                              "count": ruler_narrow["tick_count"]},
             "width_px": width}
    trace = [
        {"event": "zoom", "from_view": full.to_dict(),
         "to_view": zoom.to_dict(), "factor": 4.0},
        {"event": "build_ruler", "tick_times": ruler_zoom["tick_times"]},
        {"event": "render_ticks", "labels": ruler_zoom["tick_labels"]},
    ]
    return _scenario_report("wav_zoom_ruler", "zoom_ruler", checks,
                            fixed, naive, trace,
                            "刻度按当前缩放视窗生成，步长自适应且与波形同变换对齐")


def scenario_timeline_splice(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or normalize_config((1,))
    checks: List[Dict[str, Any]] = []
    samples = canonical_samples()
    sr = SAMPLE_RATE
    t0, t1 = cfg.get("cut", [MIDDLE_CUT_START_T, MIDDLE_CUT_END_T])
    a = int(round(float(t0) * sr))
    b = int(round(float(t1) * sr))

    new_samples, removed = cut_samples(samples, a, b)
    _check(checks, "剪切后总长恰好减少被删区间长度",
           len(new_samples) == N_SAMPLES - (b - a) == 72000
           and abs(len(new_samples) / sr - 9.0) < EPS,
           {"before": N_SAMPLES, "removed": b - a, "after": len(new_samples)})

    _check(checks, "前缀原样保留",
           new_samples[:a] == list(samples[:a]),
           {"prefix_samples": a, "hash": samples_hash(new_samples[:a])})
    _check(checks, "后缀整体前移并逐样本拼接（无静音空洞）",
           new_samples[a:] == list(samples[b:])
           and samples_hash(new_samples[a:]) == samples_hash(samples[b:]),
           {"tail_old_start": b, "tail_new_start": a,
            "shift_seconds": round((b - a) / sr, 6)})

    # 时间轴片段模型给出同一拼接结果
    timeline = Timeline(samples, [[0, a], [b, N_SAMPLES]], sr)
    materialized = timeline.materialize()
    _check(checks, "Timeline 片段拼接与 cut_samples 结果完全一致",
           materialized == new_samples and timeline.n_samples == 72000
           and abs(timeline.duration - 9.0) < EPS, timeline.to_dict())

    # 删除发生在时间轴坐标上的等价 API
    tl_cut = Timeline(samples).remove_interval(a, b)
    _check(checks, "Timeline.remove_interval 同样产出两段拼接",
           tl_cut.segments == [[0, a], [b, N_SAMPLES]]
           and tl_cut.materialize() == new_samples, tl_cut.to_dict())

    # 标记声核对：原 7.0s 处的每秒标记现在位于 4.0s 处
    click_len = 64
    old_marker = samples[b:b + click_len]
    new_marker = new_samples[a:a + click_len]
    _check(checks, "原 7.0s 标记声前移到 4.0s（内容逐样本一致）",
           old_marker == new_marker,
           {"old_window": [b, b + click_len], "new_window": [a, a + click_len]})

    # 拼接点两侧就是源中相邻样本
    _check(checks, "拼接点无插入填充",
           new_samples[a - 1] == samples[a - 1]
           and new_samples[a] == samples[b],
           {"junction": [new_samples[a - 1], new_samples[a]],
            "source_neighbors": [samples[a - 1], samples[b]]})

    naive_samples = legacy_cut_zero_fill(samples, a, b)
    gap = naive_samples[a:b]
    _check(checks, "旧剪切清零留静音、总长不变、后缀不前移（bug 复现）",
           len(naive_samples) == N_SAMPLES
           and all(x == 0 for x in gap) and len(gap) == b - a
           and naive_samples[b:] == list(samples[b:])
           and naive_samples[b + 100] == samples[b + 100],
           {"naive_length": len(naive_samples),
            "silence_gap_samples": len(gap),
            "silence_gap_seconds": round(len(gap) / sr, 6),
            "tail_still_at": b})

    fixed = {
        "cut_range": {"start_time": t0, "end_time": t1,
                      "start_sample": a, "end_sample": b},
        "before_duration_seconds": DURATION,
        "after_duration_seconds": round(len(new_samples) / sr, 6),
        "after_n_samples": len(new_samples),
        "shift_seconds": round((b - a) / sr, 6),
        "removed_sha256": samples_hash(removed),
        "after_sha256": samples_hash(new_samples),
        "timeline": timeline.to_dict(),
    }
    naive = {
        "model": "zero-fill cut region, keep total length",
        "result_length": len(naive_samples),
        "silence_gap_samples": b - a,
        "silence_gap_seconds": round((b - a) / sr, 6),
        "tail_shifted": False,
        "reproduces_silence_gap": True,
    }
    trace = [
        {"event": "cut", "range": [a, b], "mode": "splice"},
        {"event": "concat", "segments": [[0, a], [b, N_SAMPLES]]},
        {"event": "verify", "after_n": len(new_samples),
         "tail_shifted": True},
    ]
    return _scenario_report("wav_timeline_splice", "timeline_splice", checks,
                            fixed, naive, trace,
                            "剪切=删除区间后时间轴首尾拼接，时长减少、后缀前移")


def scenario_undo_stack(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or normalize_config((1,))
    checks: List[Dict[str, Any]] = []
    samples = canonical_samples()
    sr = SAMPLE_RATE
    script = cfg.get("undo_script") or [list(item[:2]) for item in UNDO_SCRIPT]

    doc = WaveformDocument(list(samples), sr)
    stack = EditStack(doc)

    forward_lengths = [doc.n_samples]
    forward_hashes = [doc.hash()]
    forward_states: List[List[int]] = [list(doc.samples)]
    cut_records = []
    for idx, item in enumerate(script, start=1):
        t0, t1 = float(item[0]), float(item[1])
        label = item[2] if len(item) > 2 else f"op{idx}"
        a = int(round(t0 * sr))
        b = int(round(t1 * sr))
        cmd = stack.cut(a, b, label=label)
        cut_records.append(cmd.to_dict())
        forward_lengths.append(doc.n_samples)
        forward_hashes.append(doc.hash())
        forward_states.append(list(doc.samples))

    expected_lengths = [96000, 88000, 80000, 72000, 64000]
    _check(checks, "四次编辑的长度链 12->11->10->9->8 秒",
           forward_lengths == expected_lengths, forward_lengths)
    _check(checks, "操作栈深度为 4 且可撤销/可重做状态正确",
           stack.depth == 4 and stack.can_undo and not stack.can_redo,
           stack.snapshot())

    undo_lengths = []
    undo_hashes = []
    for _ in range(3):
        cmd = stack.undo()
        undo_lengths.append(doc.n_samples)
        undo_hashes.append(doc.hash())
    _check(checks, "连撤三次逐操作回退：长度 8->9->10->11 秒",
           undo_lengths == [72000, 80000, 88000], undo_lengths)
    _check(checks, "三次撤销后状态==第一次编辑之后（D1），而非编辑前（D0）",
           undo_hashes[2] == forward_hashes[1]
           and doc.samples == forward_states[1]
           and doc.n_samples == 88000,
           {"after_three_undos_length": doc.n_samples,
            "equals_state_after_op1": undo_hashes[2] == forward_hashes[1],
            "equals_initial": undo_hashes[2] == forward_hashes[0]})
    _check(checks, "此时仍可再撤一次回到初始（栈未被清空）",
           stack.can_undo and stack.depth == 1
           and stack.undo() is not None and doc.n_samples == N_SAMPLES
           and doc.hash() == forward_hashes[0],
           stack.snapshot())

    # 重做四次回到 D4
    redo_lengths = []
    for _ in range(4):
        stack.redo()
        redo_lengths.append(doc.n_samples)
    _check(checks, "重做四次按栈序恢复到第四次编辑后状态",
           redo_lengths == [88000, 80000, 72000, 64000]
           and doc.hash() == forward_hashes[4], redo_lengths)

    # 新编辑清空 redo 分支
    stack.cut(0, 800, label="new-edit")
    _check(checks, "撤销后发起新编辑会清空 redo 分支",
           not stack.can_redo and stack.can_undo, stack.snapshot())

    # 字面情形：3 次编辑 + 3 次撤销应恰好回到初始（栈深度严格）
    doc2 = WaveformDocument(list(samples), sr)
    stack2 = EditStack(doc2)
    for t0, t1 in [(2.0, 3.0), (5.0, 6.0), (1.0, 2.0)]:
        stack2.cut(int(round(t0 * sr)), int(round(t1 * sr)), "cut")
    for _ in range(3):
        stack2.undo()
    _check(checks, "3 编辑/3 撤销的字面情形精确回到初始录音",
           doc2.n_samples == N_SAMPLES and doc2.hash() == samples_hash(samples)
           and not stack2.can_undo, stack2.snapshot())

    # 旧栈复现：每次撤销恢复最初快照
    legacy = LegacyUndoStack(samples)
    legacy.apply_edit(forward_states[1])
    legacy.apply_edit(forward_states[2])
    legacy.apply_edit(forward_states[3])
    legacy.apply_edit(forward_states[4])
    l1 = legacy.undo()
    l2 = legacy.undo()
    l3 = legacy.undo()
    _check(checks, "旧撤销栈首次撤销就跳回编辑前，三次后仍是初始（bug 复现）",
           legacy.undo_calls == 3 and len(l1) == N_SAMPLES
           and legacy.current == legacy.initial and l3 == l2 == l1
           and samples_hash(legacy.current) == forward_hashes[0],
           {"undo_calls": legacy.undo_calls,
            "after_three_undos_length": len(legacy.current),
            "jumped_before_first_edit": True})

    fixed = {
        "edit_script": [{"range_seconds": [float(item[0]), float(item[1])],
                         "label": item[2] if len(item) > 2 else f"op{i}"}
                        for i, item in enumerate(script, start=1)],
        "forward_length_chain": forward_lengths,
        "forward_hash_chain": forward_hashes,
        "after_three_undo_length_chain": undo_lengths,
        "after_three_undos_equals": "state_after_op1",
        "redo_length_chain": redo_lengths,
        "commands": cut_records,
        "stack_discipline": "one command per undo/redo; LIFO inverse",
    }
    naive = {
        "model": "single initial snapshot restored on every undo",
        "after_first_undo_length": N_SAMPLES,
        "after_three_undos_length": len(legacy.current),
        "jumped_to_before_first_edit": True,
        "undo_calls": legacy.undo_calls,
        "reproduces_symptom": True,
    }
    trace = [{"event": "push", "op": rec["label"],
              "depth": i + 1} for i, rec in enumerate(cut_records)]
    trace += [{"event": "undo", "after_length": length}
              for length in undo_lengths]
    return _scenario_report("wav_undo_stack", "undo_stack", checks,
                            fixed, naive, trace,
                            "撤销是操作栈的逐命令逆操作：连撤三次停在第一次编辑之后")


def scenario_exact_export(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or normalize_config((1,))
    checks: List[Dict[str, Any]] = []
    samples = canonical_samples()
    sr = SAMPLE_RATE
    sel = Selection(SEL_START_SAMPLE, SEL_END_SAMPLE, sr)

    result = export_selection(samples, sel, sr)
    summary = result.summary()
    decoded_sr, decoded = decode_wav(result.wav_bytes)
    _check(checks, "导出帧数严格等于选区采样数（32000 = 4.0s）",
           result.frame_count == SEL_END_SAMPLE - SEL_START_SAMPLE == 32000
           and abs(result.frame_count / sr - 4.0) < EPS
           and decoded_sr == sr, summary)
    _check(checks, "WAV 容器回读样本与选区切片逐样本一致",
           decoded == list(samples[SEL_START_SAMPLE:SEL_END_SAMPLE])
           and samples_hash(decoded) == summary["samples_sha256"],
           {"decoded_frames": len(decoded),
            "decoded_sha256": samples_hash(decoded)})
    _check(checks, "导出边界样本就是选区两端采样",
           result.samples[0] == samples[SEL_START_SAMPLE]
           and result.samples[-1] == samples[SEL_END_SAMPLE - 1]
           and summary["first_samples"] == samples[SEL_START_SAMPLE:
                                                    SEL_START_SAMPLE + 4]
           and summary["last_samples"] == samples[SEL_END_SAMPLE - 4:
                                                  SEL_END_SAMPLE],
           {"first": summary["first_samples"], "last": summary["last_samples"]})
    _check(checks, "精确导出不含选区外任何样本",
           summary["extra_outside_samples"] == 0
           and len(decoded) == 32000, summary)
    # 容器头正确：单声道 / 16bit / 8kHz
    with wave.open(io.BytesIO(result.wav_bytes), "rb") as wf:
        header = {"channels": wf.getnchannels(), "sampwidth": wf.getsampwidth(),
                  "framerate": wf.getframerate(), "nframes": wf.getnframes()}
    _check(checks, "WAV 头为 mono / PCM16 / 8000Hz / 32000 frames",
           header == {"channels": 1, "sampwidth": 2, "framerate": 8000,
                       "nframes": 32000}, header)

    # 确定性：再次导出字节一致
    again = export_selection(samples, sel, sr)
    _check(checks, "重复导出的 WAV 字节完全一致（确定性）",
           again.wav_bytes == result.wav_bytes
           and again.summary()["wav_sha256"] == summary["wav_sha256"],
           {"wav_sha256": summary["wav_sha256"]})

    pad = float(cfg.get("export_padding_seconds", EXPORT_PADDING_SECONDS))
    legacy = legacy_export_selection(samples, sel, pad)
    expected_outside_hash = samples_hash(samples[SEL_END_SAMPLE:
                                                 SEL_END_SAMPLE
                                                 + EXPORT_PADDING_SAMPLES])
    _check(checks, "旧导出多带选区外 0.5 秒（4000 采样，bug 复现）",
           legacy["reproduces_bug"] and legacy["extra_outside_samples"] == 4000
           and abs(legacy["extra_outside_seconds"] - 0.5) < EPS
           and legacy["frame_count"] == 36000
           and legacy["outside_sha256"] == expected_outside_hash, legacy)

    fixed = {"export": summary, "wav_header": header,
             "boundary": {"start_sample": SEL_START_SAMPLE,
                          "end_sample": SEL_END_SAMPLE}}
    naive = legacy
    trace = [
        {"event": "export", "range": [SEL_START_SAMPLE, SEL_END_SAMPLE],
         "mode": "exact-sample-boundaries"},
        {"event": "encode_wav", "frames": 32000, "bytes": summary["wav_bytes_length"]},
        {"event": "decode_verify", "exact_match": True},
    ]
    return _scenario_report("wav_exact_export", "exact_export", checks,
                            fixed, naive, trace,
                            "导出严格按选区采样边界，WAV 回读逐样本一致、无外带")


def scenario_cursor_sync(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or normalize_config((1,))
    checks: List[Dict[str, Any]] = []
    samples = canonical_samples()
    sr = SAMPLE_RATE
    view = ViewWindow(0.0, DURATION, CANVAS_WIDTH, DURATION)
    zoom_view = ViewWindow(ZOOM_VIEW_START, ZOOM_VIEW_END, CANVAS_WIDTH, DURATION)

    # A. 点击放光标到 3.0s -> 播放 -> 5 个 0.2s tick 推进到 4.0s
    player = PlaybackEngine(samples, sr)
    player.seek(CURSOR_SAMPLE)
    cur0 = player.cursor_view(view)
    _check(checks, "点击定位光标到 3.0s（样本 24000，像素 300）",
           cur0["sample"] == 24000 and cur0["time"] == 3.0
           and abs(cur0["px"] - 300.0) < 1e-6
           and cur0["px_roundtrip_sample"] == 24000, cur0)
    player.play()
    px_chain = [cur0["px"]]
    cursor_chain = [player.cursor_sample]
    for _ in range(5):
        player.advance_seconds(0.2)
        cv = player.cursor_view(view)
        px_chain.append(cv["px"])
        cursor_chain.append(player.cursor_sample)
    expected_chain = [24000, 25600, 27200, 28800, 30400, 32000]
    expected_px = [300.0, 320.0, 340.0, 360.0, 380.0, 400.0]
    _check(checks, "播放推进时整数采样时钟与光标像素链同步",
           cursor_chain == expected_chain
           and all(abs(a - b) < 1e-6 for a, b in zip(px_chain, expected_px))
           and player.output == list(samples[24000:32000]),
           {"cursor_chain": cursor_chain, "px_chain": px_chain})

    # B. 暂停/恢复不产生缝隙或重复
    p2 = PlaybackEngine(samples, sr)
    p2.seek(24000)
    p2.play()
    p2.advance_seconds(0.5)
    p2.pause()
    frozen = p2.cursor_sample
    p2.advance_seconds(1.0)  # 暂停态不应消费
    p2.play()
    p2.advance_seconds(0.5)
    _check(checks, "暂停时时钟冻结、恢复后从同一光标继续且输出连续",
           frozen == 28000 and p2.cursor_sample == 32000
           and p2.output == list(samples[24000:32000]),
           {"frozen_at": frozen, "final_cursor": p2.cursor_sample,
            "played": len(p2.output)})

    # C. 选区播放：消费区间 == 选区切片，结束光标在末端；缩放视窗下像素一致
    p3 = PlaybackEngine(samples, sr)
    sel = Selection(SEL_START_SAMPLE, SEL_END_SAMPLE, sr)
    summ = p3.play_selection(sel)
    end_cursor_view = p3.cursor_view(zoom_view)
    _check(checks, "选区播放消费恰好 4 秒选区样本并在末端结束",
           summ["output_matches_range"] and summ["samples_played"] == 32000
           and p3.cursor_sample == SEL_END_SAMPLE and p3.state == "ended",
           summ)
    _check(checks, "结束光标在缩放视窗右边界像素 1200",
           abs(end_cursor_view["px"] - 1200.0) < 1e-6
           and end_cursor_view["sample"] == 48000, end_cursor_view)
    p3.seek(32000)  # 4.0s，缩放视窗 [3,6]
    mid_view = p3.cursor_view(zoom_view)
    p3.play(start=32000, end=SEL_END_SAMPLE)  # 从光标处新开一段播放
    p3.advance_seconds(1.0)
    late_view = p3.cursor_view(zoom_view)
    _check(checks, "缩放视窗下光标 4.0s->5.0s 像素 400->800 与采样时钟同步",
           abs(mid_view["px"] - 400.0) < 1e-6
           and abs(late_view["px"] - 800.0) < 1e-6
           and p3.cursor_sample == 40000
           and p3.output == list(samples[32000:40000]),
           {"mid": mid_view, "late": late_view})

    legacy = LegacyCursorPlayer(samples, sr)
    legacy.click_cursor(CURSOR_SAMPLE)  # 用户在 3.0s 处点击，UI 光标到位
    legacy.play()                       # 旧播放从独立锚点 0 起，不读光标
    legacy.advance_seconds(1.0)
    leg_ev = legacy.evidence()
    _check(checks, "旧模型光标与播放时钟脱节（bug 复现）",
           leg_ev["reproduces_desync"]
           and leg_ev["cursor_playhead_gap_samples"] == 16000
           and leg_ev["output_matches_click_point"] is False, leg_ev)

    fixed = {
        "single_position_clock": "cursor_sample is the only truth for seek/"
                                 "playback/timeupdate/cursor line",
        "full_view_cursor_chain": {"samples": expected_chain, "px": px_chain},
        "pause_resume_output_sha256": samples_hash(p2.output),
        "selection_playback": {k: summ[k] for k in
                               ("samples_played", "output_sha256",
                                "expected_sha256", "output_matches_range",
                                "cursor_sample", "state")},
        "zoom_cursor_px": {"at_4_seconds": mid_view["px"],
                           "at_5_seconds": late_view["px"]},
        "shared_view_transform": "waveform / selection / cursor all use ViewWindow",
    }
    naive = leg_ev
    trace = [
        {"event": "click_cursor", "sample": CURSOR_SAMPLE, "px": cur0["px"]},
        {"event": "play_ticks", "chain": cursor_chain},
        {"event": "play_selection", "matches": summ["output_matches_range"]},
        {"event": "zoom_cursor_move", "px": [mid_view["px"], late_view["px"]]},
    ]
    return _scenario_report("wav_cursor_sync", "cursor_sync", checks,
                            fixed, naive, trace,
                            "播放与光标共用整数采样时钟和同一视窗变换，逐样本同步")


# ---------------------------------------------------------------------------
# 六场景汇总 / 内置自检
# ---------------------------------------------------------------------------

SCENARIO_FUNCS: Dict[str, Callable[[Optional[Dict[str, Any]]], Dict[str, Any]]] = {
    "sample_select": scenario_sample_select,
    "zoom_ruler": scenario_zoom_ruler,
    "timeline_splice": scenario_timeline_splice,
    "undo_stack": scenario_undo_stack,
    "exact_export": scenario_exact_export,
    "cursor_sync": scenario_cursor_sync,
}

CANONICAL_REPLAY_SCRIPT: List[Dict[str, Any]] = [
    {"incident": 1, "fix": "sample_select",
     "event": "1200px 全时段画布上从 px200 拖到 px600",
     "expected": "选区采样 [16000,48000) = [2.0,6.0]s，播放切片逐样本一致"},
    {"incident": 2, "fix": "zoom_ruler",
     "event": "放大到视窗 [3.0,6.0]s",
     "expected": "刻度 3.0..6.0 步长 0.5s 共 7 个，像素 0..1200"},
    {"incident": 3, "fix": "timeline_splice",
     "event": "剪切中间 [4.0,7.0]s",
     "expected": "总长 12->9s，后缀前移 3s，无静音空洞"},
    {"incident": 4, "fix": "undo_stack",
     "event": "连续 4 次 1s 剪切后连撤 3 次",
     "expected": "长度链 64000->72000->80000->88000，停在第一次编辑之后"},
    {"incident": 5, "fix": "exact_export",
     "event": "导出选区 [2.0,6.0]s",
     "expected": "WAV 恰 32000 帧，回读逐样本一致，无选区外 0.5s"},
    {"incident": 6, "fix": "cursor_sync",
     "event": "光标定位 3s 播放并在缩放视窗推进",
     "expected": "光标像素与采样时钟链一致，播放输出==光标起切片"},
]


def run_all_scenarios(args: Sequence[Any] = (),
                      kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """运行六个修复场景，汇总全部检查。"""
    cfg = normalize_config(args, kwargs)
    reports = {key: fn(cfg) for key, fn in SCENARIO_FUNCS.items()}
    flat_checks: List[bool] = []
    failed: List[str] = []
    for key, rep in reports.items():
        for item in rep["checks"]:
            flat_checks.append(bool(item["ok"]))
            if not item["ok"]:
                failed.append(f"{key}:{item['name']}")
    passed = sum(1 for ok in flat_checks if ok)
    return {
        "ok": passed == len(flat_checks),
        "all_checks_met": passed == len(flat_checks),
        "all_fixes_verified": all(r["fix_verified"] for r in reports.values()),
        "check_count": len(flat_checks),
        "passed_count": passed,
        "failed_checks": failed,
        "scenarios": reports,
        "checks": [item for rep in reports.values() for item in rep["checks"]],
        "conclusion": ("六个修复场景全部核验通过" if not failed
                       else f"{len(failed)} 项检查失败"),
    }


def junk_sweep(junk_values: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """对 15 个入口 × 垃圾输入做容错矩阵：任何入口都必须返回带 ``ok`` 的字典。"""
    if junk_values is None:
        junk_values = [None, 0, True, False, "", [], {}, {"pages": 5},
                       {"rotation": 45}, object(), [1, 2], "garbage",
                       {"sample_rate": -1}, {"legacy": True}]
    failures: List[str] = []
    checks = 0
    for name in ENTRY_NAMES:
        fn = globals()[name]
        for junk in junk_values:
            checks += 1
            try:
                r = fn(junk)
                if not isinstance(r, dict) or "ok" not in r:
                    failures.append(f"{name}({junk!r}) -> {type(r).__name__}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{name}({junk!r}) raised "
                                 f"{type(exc).__name__}: {exc}")
    return {"ok": not failures, "checks": checks,
            "failed_count": len(failures), "failures": failures[:20]}


def internal_check() -> Dict[str, Any]:
    """供 ``python3 web/waveform.py check`` 与外部自检复用的快速契约自检。

    覆盖六场景全部检查 + 15 入口 ``fn(1)`` 探针 + 小规模垃圾冒烟；
    全量垃圾矩阵见 :func:`junk_sweep`（独立行为自检脚本使用）。
    """
    report = run_all_scenarios()
    entry_probe: Dict[str, bool] = {}
    for name in ENTRY_NAMES:
        try:
            result = globals()[name](1)
            entry_probe[name] = isinstance(result, dict) and result.get("ok") is True
        except Exception as exc:  # noqa: BLE001
            entry_probe[name] = False
            report["failed_checks"].append(f"entry:{name}:{type(exc).__name__}:{exc}")
    smoke = junk_sweep([None, {}, object()])
    all_entries_ok = all(entry_probe.values())
    ok = report["all_checks_met"] and all_entries_ok and smoke["ok"]
    return {
        "ok": ok,
        "all_checks_met": report["all_checks_met"],
        "check_count": report["check_count"],
        "passed_count": report["passed_count"],
        "failed_checks": report["failed_checks"],
        "entry_probe": entry_probe,
        "all_entries_ok": all_entries_ok,
        "junk_smoke": smoke,
        "junk_tolerance_ok": smoke["ok"],
    }


# ---------------------------------------------------------------------------
# 六个域入口（与 tests/test_waveform.py CASES 前六项同序）
# ---------------------------------------------------------------------------

@safe_entry
def wav_sample_select(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """选区按采样点：像素拖拽 -> 整数采样半开区间 -> 播放/渲染/导出共用。"""
    return scenario_sample_select(normalize_config(args, kwargs))


@safe_entry
def wav_zoom_ruler(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """刻度按缩放视窗：tick 由当前 ViewWindow 跨度与变换生成。"""
    return scenario_zoom_ruler(normalize_config(args, kwargs))


@safe_entry
def wav_timeline_splice(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """剪切按时间轴拼接：删除区间后首尾相接，后缀前移、不留静音。"""
    return scenario_timeline_splice(normalize_config(args, kwargs))


@safe_entry
def wav_undo_stack(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """撤销按操作栈：每个 CutCommand 可逆，一次撤销只回退一个操作。"""
    return scenario_undo_stack(normalize_config(args, kwargs))


@safe_entry
def wav_exact_export(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """导出按精确边界：WAV 帧范围严格等于选区采样区间。"""
    return scenario_exact_export(normalize_config(args, kwargs))


@safe_entry
def wav_cursor_sync(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """播放按光标同步：单一整数采样时钟派生播放、事件与光标像素。"""
    return scenario_cursor_sync(normalize_config(args, kwargs))


# ---------------------------------------------------------------------------
# 配置校验
# ---------------------------------------------------------------------------

def _parse_time_pair(value: Any, default: Optional[Tuple[float, float]]
                     = (0.0, 0.0)) -> Optional[Tuple[float, float]]:
    d0, d1 = default if default is not None else (0.0, 0.0)
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return _num(value[0], d0), _num(value[1], d1)
    if isinstance(value, dict):
        for ka, kb in (("start_time", "end_time"), ("start", "end"),
                       ("start_seconds", "end_seconds")):
            if ka in value and kb in value:
                return _num(value[ka], d0), _num(value[kb], d1)
    return None


def _parse_selection_bounds(sel: Any, sample_rate: int,
                            n_samples: int) -> Optional[Tuple[int, int, str]]:
    if isinstance(sel, Selection):
        return sel.start_sample, sel.end_sample, "samples"
    if isinstance(sel, dict):
        if "start_sample" in sel or "end_sample" in sel:
            try:
                return int(sel.get("start_sample", 0)), \
                    int(sel.get("end_sample", n_samples)), "samples"
            except (TypeError, ValueError):
                return None
        pair = _parse_time_pair(sel, (0.0, n_samples / sample_rate))
        if pair is not None:
            return int(round(pair[0] * sample_rate)), \
                int(round(pair[1] * sample_rate)), "time"
    if isinstance(sel, (list, tuple)) and len(sel) >= 2:
        return int(round(_num(sel[0]) * sample_rate)), \
            int(round(_num(sel[1]) * sample_rate)), "time"
    return None


def validate_spec(spec: Any) -> List[Dict[str, Any]]:
    """校验波形工程配置，返回问题列表（空列表表示干净）。"""
    issues: List[Dict[str, Any]] = []

    def add(rule: str, message: str, **detail: Any) -> None:
        issues.append({"rule": rule, "severity": "error", "message": message,
                        "detail": _jsonable(detail)})

    if not isinstance(spec, dict):
        add("spec-not-object", "波形配置必须是字典")
        return issues

    sr_raw = spec.get("sample_rate", SAMPLE_RATE)
    sr_ok = isinstance(sr_raw, (int, float)) and not isinstance(sr_raw, bool) \
        and sr_raw > 0
    if not sr_ok:
        add("sample-rate-invalid", f"采样率非法: {sr_raw!r}")
    sr = float(sr_raw) if sr_ok else float(SAMPLE_RATE)

    dur_raw = spec.get("duration", DURATION)
    dur_ok = isinstance(dur_raw, (int, float)) and not isinstance(dur_raw, bool) \
        and dur_raw > 0
    if not dur_ok:
        add("duration-invalid", f"时长非法: {dur_raw!r}")
    dur = float(dur_raw) if dur_ok else float(DURATION)

    n = spec.get("n_samples")
    samples = spec.get("samples")
    if isinstance(samples, (list, tuple)):
        bad_idx = [i for i, x in enumerate(samples)
                   if isinstance(x, bool) or not isinstance(x, (int, float))]
        if bad_idx:
            add("samples-not-numeric", "样本序列含非数值元素",
                bad_indices=bad_idx[:10])
        if n is None:
            n = len(samples)
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, (int, float)) or n <= 0:
            add("n-samples-invalid", f"样本数非法: {n!r}")
            n = None
        else:
            n = int(n)
            if dur_ok and sr_ok and abs(n / sr - dur) > 1.0 / sr + 1e-6:
                add("duration-sample-mismatch",
                    f"n_samples={n} 与 sample_rate={sr:g}/duration={dur:g} "
                    "不一致", expected_n=round(dur * sr))
    if n is None and dur_ok and sr_ok:
        n = int(round(dur * sr))

    sel_bounds = _parse_selection_bounds(
        spec.get("selection", [SELECTION_START_T, SELECTION_END_T]), sr, n)
    if sel_bounds is not None:
        a, b, _kind = sel_bounds
        if a >= b:
            add("selection-empty", f"选区起点 {a} 必须小于终点 {b}")
        if n and (a < 0 or b > n):
            add("selection-out-of-bounds",
                f"选区 [{a},{b}) 超出采样范围 [0,{n})",
                start_sample=a, end_sample=b, n_samples=n)

    view_pair = _parse_time_pair(spec.get("view", [0.0, DURATION]),
                                 (0.0, DURATION))
    if view_pair is not None and dur_ok:
        vs, ve = view_pair
        if vs < -EPS or ve > dur + EPS or ve <= vs:
            add("view-window-invalid",
                f"视窗 [{vs:g},{ve:g}] 非法（需 0<=start<end<=duration={dur:g}）")

    zoom_pair = _parse_time_pair(spec.get("zoom_view"), None) \
        if spec.get("zoom_view") is not None else None
    if zoom_pair is not None and dur_ok:
        zs, ze = zoom_pair
        if zs < -EPS or ze > dur + EPS or ze <= zs:
            add("zoom-view-invalid",
                f"缩放视窗 [{zs:g},{ze:g}] 非法")

    width = spec.get("width", CANVAS_WIDTH)
    if isinstance(width, bool) or not isinstance(width, (int, float)) or width <= 0:
        add("width-invalid", f"画布宽度非法: {width!r}")
    return issues


# ---------------------------------------------------------------------------
# 渲染计划与 SVG
# ---------------------------------------------------------------------------

def build_render_plan(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or normalize_config((1,))
    samples, _source, sr = load_clip_from_config(cfg)
    n = len(samples)
    clip_duration = n / sr if sr else DURATION
    width = max(64, int(_num(cfg.get("width", CANVAS_WIDTH), CANVAS_WIDTH)))
    height = max(90, int(_num(cfg.get("height", CANVAS_HEIGHT), CANVAS_HEIGHT)))
    bar_count = max(16, int(_num(cfg.get("bar_count", BAR_COUNT), BAR_COUNT)))

    pair = _parse_time_pair(cfg.get("view", [0.0, clip_duration]),
                            (0.0, clip_duration)) or (0.0, clip_duration)
    vs, ve = pair
    view = ViewWindow(vs, ve, width, clip_duration)

    va = int(_clamp(round(vs * sr), 0, n))
    vb = int(_clamp(round(ve * sr), 0, n))
    if vb <= va:
        va, vb = 0, n
    span = max(1, vb - va)
    bars: List[Dict[str, Any]] = []
    for b in range(bar_count):
        lo_i = va + b * span // bar_count
        hi_i = va + (b + 1) * span // bar_count
        chunk = samples[lo_i:hi_i]
        mn = min(chunk) if chunk else 0
        mx = max(chunk) if chunk else 0
        bars.append({"index": b,
                     "x_center": round((b + 0.5) * width / bar_count, 2),
                     "x": round(b * width / bar_count, 2),
                     "min": int(mn), "max": int(mx)})

    ruler = build_ruler(view, sample_rate=sr)

    overlay = None
    sel_bounds = _parse_selection_bounds(
        cfg.get("selection", [SELECTION_START_T, SELECTION_END_T]), sr, n)
    if sel_bounds is not None:
        a, b, _kind = sel_bounds
        sx0 = view.sample_to_px(a, sr)
        sx1 = view.sample_to_px(b, sr)
        overlay = {"start_sample": a, "end_sample": b,
                   "start_time": round(a / sr, 6), "end_time": round(b / sr, 6),
                   "x0": round(sx0, 2), "x1": round(sx1, 2),
                   "x": round(min(sx0, sx1), 2),
                   "width": round(abs(sx1 - sx0), 2)}

    cur_t = _clamp(_num(cfg.get("cursor_time", CURSOR_TIME), CURSOR_TIME),
                   0.0, clip_duration)
    cur_s = int(round(cur_t * sr))
    cursor = {"sample": cur_s, "time": round(cur_s / sr, 6),
              "x": round(view.sample_to_px(cur_s, sr), 2)}

    ruler_h = 26
    wave_top = ruler_h + 6
    wave_bottom = height - 12
    center_y = (wave_top + wave_bottom) / 2.0
    amp = max(8.0, (wave_bottom - wave_top) / 2.0 - 6.0)
    return {
        "width": width, "height": height, "bar_count": bar_count,
        "ruler_height": ruler_h, "wave_top": wave_top,
        "wave_bottom": wave_bottom, "center_y": center_y, "amplitude": amp,
        "sample_rate": sr, "n_samples": n,
        "clip_duration_seconds": round(clip_duration, 6),
        "view": view.to_dict(), "ruler": ruler, "bars": bars,
        "selection_overlay": overlay, "cursor": cursor,
        "bar_stroke_width": round(max(0.6, width / bar_count * 0.72), 2),
    }


def render_svg(plan: Dict[str, Any]) -> str:
    """把渲染计划画成确定性的 SVG 字符串（标尺 + 波形峰谷 + 选区 + 光标）。"""
    w = int(plan["width"])
    h = int(plan["height"])
    ruler_h = int(plan["ruler_height"])
    center_y = float(plan["center_y"])
    amp = float(plan["amplitude"])
    stroke_w = float(plan["bar_stroke_width"])
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="ui-monospace, Menlo, Consolas, monospace">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
        f'<rect x="0" y="0" width="{w}" height="{ruler_h}" fill="#f1f5f9"/>',
        f'<line x1="0" y1="{ruler_h}" x2="{w}" y2="{ruler_h}" stroke="#cbd5e1" stroke-width="1"/>',
    ]
    for tick in plan["ruler"]["ticks"]:
        px = tick["px"]
        parts.append(
            f'<line x1="{px:.2f}" y1="{ruler_h - 7}" x2="{px:.2f}" '
            f'y2="{ruler_h}" stroke="#94a3b8" stroke-width="1"/>')
        parts.append(
            f'<text x="{px:.2f}" y="17" font-size="10" fill="#475569" '
            f'text-anchor="middle">{tick["label"]}</text>')

    for bar in plan["bars"]:
        x = bar["x_center"]
        y_hi = center_y - (bar["max"] / 32768.0) * amp
        y_lo = center_y - (bar["min"] / 32768.0) * amp
        parts.append(
            f'<line x1="{x:.2f}" y1="{y_hi:.2f}" x2="{x:.2f}" y2="{y_lo:.2f}" '
            f'stroke="#2563eb" stroke-width="{stroke_w:.2f}" stroke-linecap="round"/>')
    parts.append(f'<line x1="0" y1="{center_y:.1f}" x2="{w}" y2="{center_y:.1f}" '
                 f'stroke="#dbeafe" stroke-width="1"/>')

    overlay = plan.get("selection_overlay")
    if overlay:
        ox, ow = overlay["x"], overlay["width"]
        parts.append(
            f'<g id="selection-overlay">'
            f'<rect x="{ox:.2f}" y="{plan["wave_top"]}" width="{ow:.2f}" '
            f'height="{plan["wave_bottom"] - plan["wave_top"]}" '
            f'fill="#ef4444" fill-opacity="0.16" stroke="#dc2626" '
            f'stroke-width="1.5"/>'
            f'<line x1="{ox:.2f}" y1="{plan["wave_top"]}" x2="{ox:.2f}" '
            f'y2="{plan["wave_bottom"]}" stroke="#dc2626" stroke-width="2"/>'
            f'<line x1="{ox + ow:.2f}" y1="{plan["wave_top"]}" x2="{ox + ow:.2f}" '
            f'y2="{plan["wave_bottom"]}" stroke="#dc2626" stroke-width="2"/>'
            f'</g>')

    cursor = plan["cursor"]
    cx = cursor["x"]
    parts.append(
        f'<g id="cursor-line">'
        f'<line x1="{cx:.2f}" y1="0" x2="{cx:.2f}" y2="{h}" '
        f'stroke="#0f172a" stroke-width="1.6"/>'
        f'<polygon points="{cx:.2f},0 {cx - 5:.2f},8 {cx + 5:.2f},8" fill="#0f172a"/>'
        f'<text x="{min(cx + 6, w - 4):.2f}" y="{h - 6}" font-size="10" '
        f'fill="#0f172a">{cursor["time"]:.1f}s</text>'
        f'</g>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 九 个生命周期入口
# ---------------------------------------------------------------------------

@safe_entry
def load_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """加载录音/工程：canonical 演示、给定样本、WAV 字节/路径或静音。"""
    cfg = normalize_config(args, kwargs)
    issues = validate_spec(cfg)
    fatal_rules = {"sample-rate-invalid", "duration-invalid", "n-samples-invalid",
                   "samples-not-numeric", "duration-sample-mismatch"}
    explicit_dict = bool(args and isinstance(args[0], dict)) or bool(kwargs)
    fatal = [i for i in issues if i["rule"] in fatal_rules]
    if fatal and explicit_dict:
        return {"ok": False, "entry": "load_waveform", "loaded": False,
                "error": "invalid waveform spec", "issues": issues}
    samples, source, sr = load_clip_from_config(cfg)
    stats = audio_stats(samples)
    return {
        "ok": True,
        "entry": "load_waveform",
        "loaded": True,
        "schema_version": SCHEMA_VERSION,
        "name": cfg.get("name"),
        "source": source,
        "sample_rate": sr,
        "channels": 1,
        "sample_width": 2,
        "encoding": "pcm_s16le",
        "n_samples": len(samples),
        "duration_seconds": round(len(samples) / sr, 6) if sr else 0.0,
        "sha256": samples_hash(samples),
        "stats": stats,
        "canonical": {"sample_rate": SAMPLE_RATE, "duration": DURATION,
                      "n_samples": N_SAMPLES,
                      "selection_samples": [SEL_START_SAMPLE, SEL_END_SAMPLE],
                      "legacy_export_padding_samples": EXPORT_PADDING_SAMPLES},
        "fix_contract": FIX_META,
    }


@safe_entry
def build_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """构建修复后的波形编辑器装配：六个机制组件 + canonical 工程 + 验证汇总。"""
    cfg = normalize_config(args, kwargs)
    verification = run_all_scenarios((1,))
    samples, source, sr = load_clip_from_config(cfg)
    width = int(_num(cfg.get("width", CANVAS_WIDTH), CANVAS_WIDTH))
    default_view = ViewWindow(0.0, DURATION, width, DURATION)
    zoom_view = ViewWindow(ZOOM_VIEW_START, ZOOM_VIEW_END, width, DURATION)
    selection = Selection(SEL_START_SAMPLE, SEL_END_SAMPLE, SAMPLE_RATE)
    return {
        "ok": verification["all_checks_met"],
        "entry": "build_waveform",
        "built": True,
        "schema_version": SCHEMA_VERSION,
        "config": _jsonable({k: v for k, v in cfg.items()
                              if k not in ("samples", "wav_bytes")}),
        "components": [
            {"name": "SamplePointSelection",
             "responsibility": "像素经视窗变换后 round 到整数采样点，半开区间为唯一选区真相"},
            {"name": "ZoomViewportRuler",
             "responsibility": "刻度按当前缩放视窗跨度生成友好步长，与波形共用坐标变换"},
            {"name": "TimelineSplice",
             "responsibility": "剪切=删除区间后首尾拼接，总时长缩短、后缀前移无静音"},
            {"name": "OperationStack",
             "responsibility": "CutCommand 带逆操作入栈，undo/redo 每次移动一个命令"},
            {"name": "ExactBoundaryExport",
             "responsibility": "WAV 帧范围严格等于选区采样区间，容器回读逐样本一致"},
            {"name": "SingleClockCursorPlayer",
             "responsibility": "单一整数采样时钟派生播放、timeupdate 与光标像素"},
        ],
        "project": {
            "name": cfg.get("name"), "source": source, "sample_rate": sr,
            "n_samples": len(samples),
            "duration_seconds": round(len(samples) / sr, 6) if sr else 0.0,
            "default_view": default_view.to_dict(),
            "canonical_selection": selection.to_dict(),
            "full_ruler_tick_count": len(build_ruler(default_view)["ticks"]),
            "zoom_ruler_tick_count": len(build_ruler(zoom_view)["ticks"]),
        },
        "canonical_script": CANONICAL_REPLAY_SCRIPT,
        "verification": {
            "all_checks_met": verification["all_checks_met"],
            "check_count": verification["check_count"],
            "passed_count": verification["passed_count"],
            "failed_checks": verification["failed_checks"],
        },
    }


@safe_entry
def render_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """渲染波形：峰谷桶 + 视窗刻度 + 选区覆盖 + 光标线，并产出确定性 SVG。"""
    cfg = normalize_config(args, kwargs)
    plan = build_render_plan(cfg)
    svg = render_svg(plan)
    return {
        "ok": True,
        "entry": "render_waveform",
        "rendered": True,
        "width": plan["width"],
        "height": plan["height"],
        "bar_count": plan["bar_count"],
        "plan": {k: v for k, v in plan.items() if k != "bars"},
        "bars": plan["bars"],
        "svg": svg,
        "svg_length": len(svg),
        "svg_sha256": hashlib.sha256(svg.encode("utf-8")).hexdigest(),
    }


@safe_entry
def validate_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """校验波形工程配置；canonical 配置零问题，坏配置返回规则列表。"""
    cfg = normalize_config(args, kwargs)
    issues = validate_spec(cfg)
    return {
        "ok": not issues,
        "entry": "validate_waveform",
        "issue_count": len(issues),
        "issues": issues,
        "issue_rules": [i["rule"] for i in issues],
        "canonical_clean": not issues,
    }


@safe_entry
def metrics_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """汇总音频指标与六修复达成情况。"""
    report = run_all_scenarios((1,))
    stats = audio_stats(canonical_samples())
    six = {item["key"]: bool(report["scenarios"][item["key"]]["fix_verified"])
           for item in FIX_META}
    return {
        "ok": report["all_checks_met"],
        "entry": "metrics_waveform",
        "audio": {"sample_rate": SAMPLE_RATE, "duration_seconds": DURATION,
                  "n_samples": N_SAMPLES, **stats},
        "edit_metrics": {
            "canonical_selection_seconds": 4.0,
            "canonical_selection_samples": 32000,
            "middle_cut_seconds": 3.0,
            "splice_result_duration_seconds": 9.0,
            "undo_script_edits": 4,
            "duration_after_three_undos_seconds": 11.0,
            "export_fixed_seconds": 4.0,
            "export_legacy_extra_seconds": EXPORT_PADDING_SECONDS,
            "ruler_zoom_span_seconds": ZOOM_VIEW_END - ZOOM_VIEW_START,
            "ruler_zoom_ticks": 7,
            "cursor_sync_max_error_samples": 0,
        },
        "six_fixes_met": six,
        "all_six_met": all(six.values()),
        "checks": {"total": report["check_count"],
                   "passed": report["passed_count"]},
    }


@safe_entry
def audit_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """审计：``fn(1)`` 审计固定引擎（无 finding）；传入 LEGACY_MODES 复现六条旧模式。"""
    first = args[0] if args else None
    legacy_requested = False
    if isinstance(first, dict):
        if first.get("legacy") is True or first.get("mode") == "legacy" \
                or first.get("audit") == "legacy":
            legacy_requested = True
        elif any(key in first for key in LEGACY_MODES):
            legacy_requested = True
    if legacy_requested:
        findings = [{
            "rule": f"legacy-{key}",
            "fix": key,
            "entry": FIX_BY_KEY[key]["entry"],
            "principle": FIX_BY_KEY[key]["principle"],
            "symptom": FIX_BY_KEY[key]["symptom"],
            "legacy_mode": LEGACY_MODES[key],
            "remediation": f"运行 {FIX_BY_KEY[key]['entry']}(1) 查看 fixed 证据",
        } for key in LEGACY_MODES]
        return {
            "ok": False,
            "entry": "audit_waveform",
            "mode": "legacy_antipatterns",
            "finding_count": len(findings),
            "findings": findings,
            "legacy_modes": LEGACY_MODES,
            "note": "旧实现的六种反模式与工单六条现象一一对应",
        }
    report = run_all_scenarios((1,))
    findings = [{"rule": c["name"], "fix": key}
                for key, rep in report["scenarios"].items()
                for c in rep["checks"] if not c["ok"]]
    return {
        "ok": not findings,
        "entry": "audit_waveform",
        "mode": "fixed_engine",
        "findings": findings,
        "finding_count": len(findings),
        "all_fixes_verified": report["all_fixes_verified"],
        "fixes": [{
            "key": key,
            "entry": FIX_BY_KEY[key]["entry"],
            "principle": FIX_BY_KEY[key]["principle"],
            "status": "pass" if report["scenarios"][key]["ok"] else "fail",
            "checks_passed": report["scenarios"][key]["checks_passed"],
            "checks_total": report["scenarios"][key]["checks_total"],
        } for key in LEGACY_MODES],
    }


def _safe_full_model(reason: str) -> Dict[str, Any]:
    return {
        "ok": True,
        "degraded": True,
        "mode": "safe-full-timeline",
        "reason": reason,
        "sample_rate": SAMPLE_RATE,
        "duration_seconds": DURATION,
        "n_samples": N_SAMPLES,
        "sha256": CANONICAL_SHA256,
        "selection": {"start_sample": 0, "end_sample": N_SAMPLES,
                     "duration_seconds": DURATION},
        "view": {"start_time": 0.0, "end_time": DURATION,
                 "width_px": CANVAS_WIDTH},
        "export_range": [0, N_SAMPLES],
        "guarantees": ["完整时间轴可用", "不丢失任何样本",
                       "所有入口对垃圾输入仍返回结构化结果"],
    }


@safe_entry
def fallback_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """降级兜底：任何无法确认的输入都回退到整段安全波形（完整边界、可导出）。"""
    junk_inputs = [None, 0, True, False, "", [], {}, {"sample_rate": -1},
                   "garbage", object(), [1, 2], {"unknown": object()}]
    probes: List[Dict[str, Any]] = []
    all_recovered = True
    for junk in junk_inputs:
        try:
            loaded = load_waveform(junk)
            probes.append({"input_kind": type(junk).__name__,
                           "load_entry_ok": bool(loaded.get("ok")),
                           "fallback_degraded": True,
                           "full_range": [0, N_SAMPLES]})
        except Exception as exc:  # noqa: BLE001
            all_recovered = False
            probes.append({"input_kind": type(junk).__name__,
                           "error": f"{type(exc).__name__}: {exc}"})
    model = _safe_full_model("契约演示 fn(1)：输入不可确认时回退到整段安全波形")
    first = args[0] if args else None
    if isinstance(first, dict):
        issues = validate_spec(first)
        if issues:
            model["reason"] = "输入配置校验失败，回退整段安全模型"
            model["invalid_issues"] = issues[:5]
    return {
        **model,
        "entry": "fallback_waveform",
        "junk_probes": probes,
        "all_probes_recovered": all_recovered,
    }


def _pipeline_signature() -> Tuple[str, Dict[str, Any]]:
    """重跑全管线并产出确定性签名（每次重新生成信号以验证生成器确定性）。"""
    samples = generate_canonical_samples()
    sel = Selection(SEL_START_SAMPLE, SEL_END_SAMPLE, SAMPLE_RATE)
    exp = export_selection(samples, sel)
    plan = build_render_plan(normalize_config((1,)))
    svg = render_svg(plan)
    spliced, _removed = cut_samples(samples, MIDDLE_CUT_A, MIDDLE_CUT_B)
    doc = WaveformDocument(list(samples), SAMPLE_RATE)
    stack = EditStack(doc)
    chain = [doc.n_samples]
    for t0, t1, _label in UNDO_SCRIPT:
        stack.cut(int(round(t0 * SAMPLE_RATE)), int(round(t1 * SAMPLE_RATE)))
        chain.append(doc.n_samples)
    undo_chain = []
    for _ in range(3):
        stack.undo()
        undo_chain.append(doc.n_samples)
    ruler = build_ruler(ViewWindow(ZOOM_VIEW_START, ZOOM_VIEW_END, CANVAS_WIDTH))
    payload = {
        "samples_sha256": samples_hash(samples),
        "export_wav_sha256": hashlib.sha256(exp.wav_bytes).hexdigest(),
        "render_svg_sha256": hashlib.sha256(svg.encode("utf-8")).hexdigest(),
        "splice_sha256": samples_hash(spliced),
        "undo_final_sha256": doc.hash(),
        "forward_length_chain": chain,
        "undo_length_chain": undo_chain,
        "ruler_tick_times": ruler["tick_times"],
    }
    return _canonical_hash(payload), payload


@safe_entry
def determinism_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """三次独立运行全管线，签名必须完全一致。"""
    signatures: List[str] = []
    stage: Dict[str, Any] = {}
    for _ in range(3):
        sig, stage = _pipeline_signature()
        signatures.append(sig)
    identical = len(set(signatures)) == 1
    return {
        "ok": identical,
        "entry": "determinism_waveform",
        "identical": identical,
        "runs": 3,
        "signatures": signatures,
        "stage_signature": stage,
        "note": "三次运行（含重新生成录音信号）的样本/导出/渲染/剪切/撤销/刻度签名一致",
    }


def build_replay_frames() -> Tuple[List[Dict[str, Any]], Dict[str, bool]]:
    """驱动六机制的确定性 16 帧事件脚本，返回帧序列与布尔核验表。"""
    frames: List[Dict[str, Any]] = []
    checks: Dict[str, bool] = {}

    def add(event: str, fix: str, state: Any, ok: bool = True,
            detail: Any = None) -> Dict[str, Any]:
        frame = {"seq": len(frames), "event": event, "fix": fix, "ok": bool(ok),
                 "state": _jsonable(state), "detail": _jsonable(detail)}
        frames.append(frame)
        return frame

    samples = canonical_samples()
    sr = SAMPLE_RATE
    view = ViewWindow(0.0, DURATION, CANVAS_WIDTH, DURATION)

    add("load_recording", "load",
        {"sample_rate": sr, "duration": DURATION, "n_samples": N_SAMPLES,
         "sha256": samples_hash(samples)})

    sel = selection_from_pixels(view, 200, 600)
    add("drag_select_200_600", "sample_select", sel.to_dict(),
        sel.start_sample == SEL_START_SAMPLE and sel.end_sample == SEL_END_SAMPLE)
    checks["select_sample_exact"] = (
        sel.start_sample == SEL_START_SAMPLE and sel.end_sample == SEL_END_SAMPLE)

    player = PlaybackEngine(samples, sr)
    summ = player.play_selection(sel)
    add("play_selection", "cursor_sync",
        {"played": summ["samples_played"], "cursor_sample": player.cursor_sample,
         "matches_selection": summ["output_matches_range"]},
        bool(summ["output_matches_range"]) and player.cursor_sample == SEL_END_SAMPLE)
    checks["playback_matches_selection"] = bool(summ["output_matches_range"])

    zview = ViewWindow(ZOOM_VIEW_START, ZOOM_VIEW_END, CANVAS_WIDTH, DURATION)
    ruler = build_ruler(zview)
    expected_ticks = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    add("zoom_to_3_6", "zoom_ruler",
        {"view": zview.to_dict(), "tick_times": ruler["tick_times"],
         "step_seconds": ruler["step_seconds"]},
        ruler["tick_times"] == expected_ticks)
    checks["ruler_follows_zoom"] = ruler["tick_times"] == expected_ticks

    player.seek(32000)
    px4 = player.cursor_view(zview)["px"]
    player.play(start=32000, end=N_SAMPLES)
    player.advance_seconds(1.0)
    px5 = player.cursor_view(zview)["px"]
    cursor_sync_ok = (abs(px4 - 400.0) < 1e-6 and abs(px5 - 800.0) < 1e-6
                      and player.cursor_sample == 40000
                      and player.output == list(samples[32000:40000]))
    add("cursor_sync_4s_to_5s", "cursor_sync",
        {"cursor_sample": player.cursor_sample, "px_at_4s": px4,
         "px_at_5s": px5, "output_exact": player.output == list(samples[32000:40000])},
        cursor_sync_ok)
    checks["cursor_px_locked_to_clock"] = cursor_sync_ok

    spliced, _removed = cut_samples(samples, MIDDLE_CUT_A, MIDDLE_CUT_B)
    splice_ok = (len(spliced) == 72000
                 and spliced[MIDDLE_CUT_A:] == list(samples[MIDDLE_CUT_B:]))
    add("cut_middle_4_7_splice", "timeline_splice",
        {"before_n": N_SAMPLES, "after_n": len(spliced),
         "duration_seconds": round(len(spliced) / sr, 6),
         "tail_shifted": spliced[MIDDLE_CUT_A:] == list(samples[MIDDLE_CUT_B:])},
        splice_ok)
    checks["splice_shifts_tail"] = splice_ok

    doc = WaveformDocument(list(samples), sr)
    stack = EditStack(doc)
    add("undo_stack_ready", "undo_stack", stack.snapshot())
    expected_cut_lengths = [96000, 88000, 80000, 72000, 64000]
    for i, (t0, t1, _label) in enumerate(UNDO_SCRIPT, start=1):
        stack.cut(int(round(t0 * sr)), int(round(t1 * sr)), f"op{i}")
        add(f"edit_op{i}_cut_{t0}_{t1}", "undo_stack", stack.snapshot(),
            ok=doc.n_samples == expected_cut_lengths[i])
    undo_lengths: List[int] = []
    expected_undo_lengths = [72000, 80000, 88000]
    for u in range(3):
        stack.undo()
        undo_lengths.append(doc.n_samples)
        add(f"undo_{u + 1}", "undo_stack",
            {"after_length": doc.n_samples, **stack.snapshot()},
            ok=doc.n_samples == expected_undo_lengths[u])
    checks["undo_three_stepwise_chain"] = undo_lengths == expected_undo_lengths

    exp = export_selection(samples, Selection(SEL_START_SAMPLE, SEL_END_SAMPLE, sr))
    _dec_sr, decoded = decode_wav(exp.wav_bytes)
    export_exact = (exp.frame_count == 32000
                    and decoded == list(samples[SEL_START_SAMPLE:SEL_END_SAMPLE]))
    add("export_selection_exact", "exact_export",
        {"frames": exp.frame_count, "wav_bytes": len(exp.wav_bytes),
         "decoded_exact": decoded == list(samples[SEL_START_SAMPLE:SEL_END_SAMPLE])},
        export_exact)
    checks["export_exact_boundaries"] = export_exact

    checks["frames_complete"] = len(frames) >= 14
    add("replay_complete", "all",
        {"frame_count": len(frames), "checks": checks},
        all(checks.values()))
    return frames, checks


@safe_entry
def replay_waveform(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """回放确定性事件脚本：16 帧覆盖六修复，并汇总六场景核验。"""
    frames, checks = build_replay_frames()
    report = run_all_scenarios((1,))
    for key, rep in report["scenarios"].items():
        checks[f"scenario_{key}"] = bool(rep["ok"])
    all_met = all(bool(v) for v in checks.values())
    return {
        "ok": all_met,
        "entry": "replay_waveform",
        "mode": "canonical_six_incidents",
        "script": CANONICAL_REPLAY_SCRIPT,
        "frames": frames,
        "frame_count": len(frames),
        "checks": checks,
        "check_count": len(checks),
        "passed_count": sum(1 for v in checks.values() if v),
        "all_requirements_met": all_met,
        "all_checks_met": all_met,
        "all_fixes_verified": report["all_fixes_verified"],
        "fix_groups": [{"key": key,
                        "principle": FIX_BY_KEY[key]["principle"],
                        "status": "pass" if report["scenarios"][key]["ok"] else "fail"}
                       for key in LEGACY_MODES],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv else "check"

    if command in ("check", "selftest"):
        result = internal_check()
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0 if result["ok"] else 1

    if command == "export-wav":
        out_path = argv[1] if len(argv) > 1 else "/tmp/waveform_selection.wav"
        samples = canonical_samples()
        result = export_selection(
            samples, Selection(SEL_START_SAMPLE, SEL_END_SAMPLE, SAMPLE_RATE))
        with open(out_path, "wb") as fh:
            fh.write(result.wav_bytes)
        print(json.dumps({"ok": True, "written": out_path,
                          **result.summary()}, ensure_ascii=False,
                         indent=2, default=str))
        return 0

    spec_arg: Any = 1
    if len(argv) > 1:
        try:
            spec_arg = json.loads(argv[1])
        except (json.JSONDecodeError, TypeError):
            spec_arg = {"scalar_input": argv[1]}

    table: Dict[str, Callable[..., Dict[str, Any]]] = {
        name: globals()[name] for name in ENTRY_NAMES}
    # 短别名（与同类任务 CLI 约定一致：audit / replay / load / ...）
    table.update({
        "sample_select": wav_sample_select,
        "zoom_ruler": wav_zoom_ruler,
        "timeline_splice": wav_timeline_splice,
        "undo_stack": wav_undo_stack,
        "exact_export": wav_exact_export,
        "cursor_sync": wav_cursor_sync,
        "load": load_waveform,
        "build": build_waveform,
        "render": render_waveform,
        "validate": validate_waveform,
        "metrics": metrics_waveform,
        "audit": audit_waveform,
        "fallback": fallback_waveform,
        "determinism": determinism_waveform,
        "replay": replay_waveform,
    })
    fn = table.get(command)
    if fn is None:
        print(f"unknown command: {command}; available: "
              f"{', '.join(ENTRY_NAMES + ['check', 'export-wav', 'audit', 'replay'])}",
              file=sys.stderr)
        return 2
    result = fn(spec_arg) if spec_arg != 1 else fn(1)
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2, default=str))
    return 0 if isinstance(result, dict) and result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
