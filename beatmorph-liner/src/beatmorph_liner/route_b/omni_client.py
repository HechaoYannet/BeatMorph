"""Route B v3 统一供应商无关多模态音频 LLM 适配器（`UnifiedOmniClient`）。

支持四类后端统一以结构化 JSON 契约输出：
1. ``OPENAI_COMPAT``：商业 OpenAI 兼容原生音频端点（``/chat/completions`` + ``input_audio``）；
2. ``GEMINI_NATIVE``：Google Gemini 原生多模态音频端点（``:generateContent`` + ``inline_data``）；
3. ``LOCAL_GGUF``：本地 ``llama-server``（如 ``LFM3-Omni-2B-GGUF`` / ``Qwen2.5-Omni``），自动切换为
   ``compact`` 档位并禁用 ``PARAMETRIC_EXPR``，确保 2B 级模型快速、零幻觉、结构 100% 合法；
4. ``OFFLINE``：纯本地确定性 MERT + RAG / 规则解析兜底（零网络、零 API Key）。

全部 HTTP 通信与音频分段采样仅依赖 Python 标准库（``urllib.request`` / ``base64`` / ``wave`` /
``json``）与现有项目依赖（``pydantic``），不引入任何额外第三方包，并支持注入确定性 ``transport``
供离线单测全路径覆盖。
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from beatmorph.core.logging import get_logger

logger = get_logger("liner.route_b.omni_client")

#: 各供应商默认 Base URL 与默认模型名
DEFAULT_PROVIDER_BASE_URLS: Final[dict[str, str]] = {
    "openai_compat": "https://api.openai.com/v1",
    "gemini_native": "https://generativelanguage.googleapis.com/v1beta",
    "local_gguf": "http://127.0.0.1:8080/v1",
    "offline": "",
}
DEFAULT_PROVIDER_MODELS: Final[dict[str, str]] = {
    "openai_compat": "gpt-4o-audio-preview",
    "gemini_native": "gemini-2.5-flash",
    "local_gguf": "LFM3-Omni-2B",
    "offline": "offline_mert_rag",
}

#: 可注入 HTTP 传输协议：`(url, headers, payload, timeout_s) -> dict | str | bytes`
OmniTransport = Callable[
    [str, dict[str, str], dict[str, Any], float],
    dict[str, Any] | str | bytes,
]


class OmniProvider(StrEnum):
    """统一多模态导演与自然语言编辑器的后端供应商枚举。"""

    OPENAI_COMPAT = "openai_compat"
    GEMINI_NATIVE = "gemini_native"
    LOCAL_GGUF = "local_gguf"
    OFFLINE = "offline"


class OmniClientError(RuntimeError):
    """统一多模态客户端网络、协议或 JSON 解析异常。"""

    def __init__(
        self,
        message: str,
        *,
        provider: OmniProvider = OmniProvider.OFFLINE,
        url: str = "",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.url = url
        self.retryable = retryable


@dataclass(frozen=True, slots=True)
class AudioAttachment:
    """已编码为 Base64 的音频附件元数据。"""

    data_b64: str
    audio_format: Literal["wav", "mp3"]
    mime_type: str
    byte_size: int
    duration_s: float | None = None
    sampled_segments: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class OmniCompletionResult:
    """单次结构化 JSON 补全结果（附原始文本与音频挂载元信息）。"""

    data: dict[str, Any]
    raw_text: str
    provider: OmniProvider
    model: str
    attempts: int
    audio_attached: bool
    audio_segments: tuple[tuple[float, float], ...] = ()


class OmniClientConfig(BaseModel):
    """供应商无关多模态音频客户端配置。

    能力分级（`model_tier`）：
    - ``"frontier"``（默认用于商业 `OPENAI_COMPAT` / `GEMINI_NATIVE`）：开放 `PARAMETRIC_EXPR`
      声明式数学公式创新通道；
    - ``"compact"``（强制用于 `LOCAL_GGUF` 与 `OFFLINE`）：锁定 Tier-1 原语 + RAG 引用紧凑预算，
      自动强制 `allow_parametric_expr=False`。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: OmniProvider = OmniProvider.OFFLINE
    base_url: str | None = None
    model: str = ""
    api_key: str = ""
    timeout_s: float = Field(default=45.0, gt=0.0, le=600.0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=256, le=32768)
    supports_json_mode: bool = True
    supports_native_audio: bool = True
    max_audio_mb: float = Field(default=6.0, gt=0.001, le=50.0)
    max_audio_clips: int = Field(default=3, ge=1, le=6)
    max_audio_duration_s: float | None = Field(default=None, gt=1.0, le=300.0)
    prefer_wav_16k: bool = False
    max_retries: int = Field(default=1, ge=0, le=3)
    model_tier: Literal["frontier", "compact"] | None = None
    allow_parametric_expr: bool | None = None
    strict: bool = False

    @model_validator(mode="after")
    def _resolve_capability_tier(self) -> OmniClientConfig:
        inferred_tier: Literal["frontier", "compact"]
        if self.provider in {OmniProvider.LOCAL_GGUF, OmniProvider.OFFLINE}:
            inferred_tier = "compact"
        else:
            inferred_tier = "frontier" if self.model_tier is None else self.model_tier

        if self.provider is OmniProvider.LOCAL_GGUF:
            inferred_tier = "compact"
            allow_expr = False
            object.__setattr__(self, "prefer_wav_16k", True)
            if self.max_audio_duration_s is None:
                object.__setattr__(self, "max_audio_duration_s", 24.0)
        elif inferred_tier == "compact":
            allow_expr = False
        elif self.allow_parametric_expr is None:
            allow_expr = True
        else:
            allow_expr = bool(self.allow_parametric_expr)

        object.__setattr__(self, "model_tier", inferred_tier)
        object.__setattr__(self, "allow_parametric_expr", allow_expr)
        return self

    def resolved_base_url(self) -> str:
        """返回补全默认地址后的有效 Base URL。"""
        if self.base_url and self.base_url.strip():
            return self.base_url.strip().rstrip("/")
        return DEFAULT_PROVIDER_BASE_URLS[self.provider.value]

    def resolved_model(self) -> str:
        """返回补全默认名称后的模型标识。"""
        if self.model and self.model.strip():
            return self.model.strip()
        return DEFAULT_PROVIDER_MODELS[self.provider.value]

    def resolved_api_key(self) -> str:
        """按显式配置 -> ``BEATMORPH_OMNI_API_KEY`` -> 供应商通用环境变量优先级解析密钥。"""
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        env_primary = os.environ.get("BEATMORPH_OMNI_API_KEY", "").strip()
        if env_primary:
            return env_primary
        if self.provider is OmniProvider.OPENAI_COMPAT:
            is_deepseek = "deepseek" in self.resolved_base_url().lower() or (
                self.resolved_model().lower().startswith("deepseek")
            )
            if is_deepseek:
                ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
                if ds_key:
                    return ds_key
            return os.environ.get("OPENAI_API_KEY", "").strip()
        if self.provider is OmniProvider.GEMINI_NATIVE:
            return (
                os.environ.get("GEMINI_API_KEY", "").strip()
                or os.environ.get("GOOGLE_API_KEY", "").strip()
            )
        return ""

    @property
    def is_live(self) -> bool:
        """是否指向真实外部/本地推理服务（而非离线回退）。"""
        return self.provider is not OmniProvider.OFFLINE


def strip_markdown_fences(raw: str) -> str:
    """剥离 LLM 输出外层的 Markdown 代码围栏（如 `````json ... `````）。"""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _find_balanced_json_end(text: str, start: int) -> int:
    """扫描从 ``start`` 开始的首个平衡 ``{ ... }`` 的闭合下标（跳过字符串字面量与转义）。"""
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def extract_json_object(raw: str) -> dict[str, Any]:
    """从可能含围栏或前后说明文字的文本中提取首个平衡 JSON 对象并解析为 dict。"""
    cleaned = strip_markdown_fences(raw)
    if not cleaned:
        raise ValueError("LLM 返回内容为空，无法解析 JSON 对象")

    try:
        direct = json.loads(cleaned)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        raise ValueError("未在回复中找到 JSON 对象起始大括号 '{'")

    end = _find_balanced_json_end(cleaned, start)
    if end < 0:
        raise ValueError("回复中的 JSON 对象大括号未闭合")

    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"期望 JSON 顶层为 object，实际得到 {type(parsed).__name__}")
    return parsed


def _select_clip_centers(
    total_s: float,
    max_clips: int,
    focus_windows_s: Sequence[tuple[float, float]],
) -> list[float]:
    """为超长 WAV 选择代表性采样片段中心时间（优先覆盖焦点乐段，否则均匀覆盖全曲）。"""
    valid_focus = [
        0.5 * (max(0.0, float(a)) + min(total_s, float(b)))
        for a, b in focus_windows_s
        if float(b) > float(a) and float(a) < total_s
    ]
    if valid_focus:
        if len(valid_focus) <= max_clips:
            return sorted(valid_focus)
        step = (len(valid_focus) - 1) / float(max(max_clips - 1, 1))
        return sorted(valid_focus[round(i * step)] for i in range(max_clips))

    if max_clips == 1:
        return [0.5 * total_s]
    anchors = [0.15 + 0.70 * (idx / float(max_clips - 1)) for idx in range(max_clips)]
    return [frac * total_s for frac in anchors]


def _sample_wav_within_budget(
    path: Path,
    *,
    max_bytes: int,
    max_clips: int,
    focus_windows_s: Sequence[tuple[float, float]],
) -> AudioAttachment:
    """将 WAV 按字节预算整文件透传或切分多段代表性片段重新封装为合法 WAV。"""
    raw_bytes = path.read_bytes()
    with wave.open(io.BytesIO(raw_bytes), "rb") as reader:
        nchannels = int(reader.getnchannels())
        sampwidth = int(reader.getsampwidth())
        framerate = int(reader.getframerate())
        nframes = int(reader.getnframes())
        if framerate <= 0 or nchannels <= 0 or sampwidth <= 0:
            raise ValueError(f"无效 WAV 参数：{path}")
        total_s = float(nframes) / float(framerate)
        if len(raw_bytes) <= max_bytes:
            return AudioAttachment(
                data_b64=base64.b64encode(raw_bytes).decode("ascii"),
                audio_format="wav",
                mime_type="audio/wav",
                byte_size=len(raw_bytes),
                duration_s=round(total_s, 3),
                sampled_segments=((0.0, round(total_s, 3)),),
            )

        frame_bytes = nchannels * sampwidth
        header_overhead = 128
        budget_frames = max(1, (max_bytes - header_overhead) // max(frame_bytes, 1))
        n_clips = max(1, min(int(max_clips), nframes))
        if budget_frames < n_clips:
            n_clips = 1
        frames_per_clip = max(1, budget_frames // n_clips)

        centers_s = _select_clip_centers(total_s, n_clips, focus_windows_s)
        chunks: list[bytes] = []
        segments: list[tuple[float, float]] = []
        for center_s in centers_s:
            center_frame = round(center_s * framerate)
            start_frame = max(
                0, min(nframes - frames_per_clip, center_frame - frames_per_clip // 2)
            )
            count = min(frames_per_clip, max(1, nframes - start_frame))
            reader.setpos(start_frame)
            chunks.append(reader.readframes(count))
            t0 = round(float(start_frame) / float(framerate), 3)
            t1 = round(float(start_frame + count) / float(framerate), 3)
            segments.append((t0, t1))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(nchannels)
        writer.setsampwidth(sampwidth)
        writer.setframerate(framerate)
        writer.writeframes(b"".join(chunks))
    sampled_bytes = buf.getvalue()
    return AudioAttachment(
        data_b64=base64.b64encode(sampled_bytes).decode("ascii"),
        audio_format="wav",
        mime_type="audio/wav",
        byte_size=len(sampled_bytes),
        duration_s=round(total_s, 3),
        sampled_segments=tuple(segments),
    )


def _encode_pcm16_wav_mono(samples_f32: object, sample_rate: int) -> bytes:
    """将一维 [-1, 1] 浮点音频编码为标准 16-bit PCM 单声道 WAV 字节流。"""
    import numpy as np

    clipped = np.clip(np.asarray(samples_f32, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(int(sample_rate))
        writer.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _transcode_audio_to_wav16k_highlights(
    path: Path,
    *,
    max_bytes: int,
    max_clips: int,
    max_duration_s: float | None,
    focus_windows_s: Sequence[tuple[float, float]],
) -> AudioAttachment | None:
    """将 MP3/WAV/OGG/FLAC 解码并降采样为 16 kHz 单声道 PCM16 WAV 多段代表性拼条。"""
    import numpy as np

    target_sr = 16000
    try:
        import librosa

        y_raw, _sr = librosa.load(str(path), sr=target_sr, mono=True)
        audio_arr = np.asarray(y_raw, dtype=np.float32).reshape(-1)
    except Exception:
        return None

    n_total = int(audio_arr.size)
    if n_total <= 0:
        return None
    total_s = float(n_total) / float(target_sr)
    byte_budget_frames = max(target_sr, (max_bytes - 128) // 2)
    dur_budget_frames = (
        round(float(max_duration_s) * target_sr)
        if max_duration_s is not None
        else byte_budget_frames
    )
    budget_frames = max(target_sr, min(n_total, byte_budget_frames, dur_budget_frames))

    if n_total <= budget_frames:
        wav_bytes = _encode_pcm16_wav_mono(audio_arr, target_sr)
        return AudioAttachment(
            data_b64=base64.b64encode(wav_bytes).decode("ascii"),
            audio_format="wav",
            mime_type="audio/wav",
            byte_size=len(wav_bytes),
            duration_s=round(total_s, 3),
            sampled_segments=((0.0, round(total_s, 3)),),
        )

    n_clips = max(1, min(int(max_clips), max(1, budget_frames // target_sr)))
    frames_per_clip = max(target_sr, budget_frames // n_clips)
    centers_s = _select_clip_centers(total_s, n_clips, focus_windows_s)
    # 在段间插入 0.15s 短静音提示切换
    gap = np.zeros(int(0.15 * target_sr), dtype=np.float32)
    pieces: list[Any] = []
    segments: list[tuple[float, float]] = []
    for idx, center_s in enumerate(centers_s):
        c_frame = round(center_s * target_sr)
        s0 = max(0, min(n_total - frames_per_clip, c_frame - frames_per_clip // 2))
        s1 = min(n_total, s0 + frames_per_clip)
        if idx > 0:
            pieces.append(gap)
        pieces.append(audio_arr[s0:s1])
        segments.append((round(s0 / target_sr, 2), round(s1 / target_sr, 2)))

    joined = np.concatenate(pieces, axis=0)
    wav_bytes = _encode_pcm16_wav_mono(joined, target_sr)
    return AudioAttachment(
        data_b64=base64.b64encode(wav_bytes).decode("ascii"),
        audio_format="wav",
        mime_type="audio/wav",
        byte_size=len(wav_bytes),
        duration_s=round(total_s, 3),
        sampled_segments=tuple(segments),
    )


def prepare_audio_attachment(
    audio_path: Path | str,
    *,
    max_audio_mb: float = 6.0,
    max_clips: int = 3,
    max_audio_duration_s: float | None = None,
    prefer_wav_16k: bool = False,
    focus_windows_s: Sequence[tuple[float, float]] = (),
) -> AudioAttachment | None:
    """读取并编码音频文件（支持原生 WAV/MP3 与 16 kHz 单声道 WAV 代表性多段降采样）。

    若文件不存在或扩展名不属于受支持的原生音频格式（`.wav` / `.mp3` / `.ogg` / `.flac`），返回 ``None``。
    """
    path = Path(audio_path)
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    max_bytes = max(2048, int(float(max_audio_mb) * 1024.0 * 1024.0))

    if prefer_wav_16k and suffix in {".mp3", ".wav", ".ogg", ".flac"}:
        transcoded = _transcode_audio_to_wav16k_highlights(
            path,
            max_bytes=max_bytes,
            max_clips=max_clips,
            max_duration_s=max_audio_duration_s,
            focus_windows_s=focus_windows_s,
        )
        if transcoded is not None:
            return transcoded

    if suffix == ".wav":
        return _sample_wav_within_budget(
            path,
            max_bytes=max_bytes,
            max_clips=max_clips,
            focus_windows_s=focus_windows_s,
        )
    if suffix == ".mp3":
        raw = path.read_bytes()
        if len(raw) > max_bytes:
            # 保持 MP3 头部帧合法，截断至预算上限（多段 WAV 采样请启用 prefer_wav_16k）
            raw = raw[:max_bytes]
        return AudioAttachment(
            data_b64=base64.b64encode(raw).decode("ascii"),
            audio_format="mp3",
            mime_type="audio/mpeg",
            byte_size=len(raw),
            duration_s=None,
            sampled_segments=(),
        )

    logger.warning("omni_audio_unsupported_format", extra={"path": str(path), "suffix": suffix})
    return None


def _default_urllib_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    """零第三方依赖的标准库 HTTP POST JSON 传输实现。"""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"HTTP 响应顶层非 JSON 对象：{type(parsed).__name__}")
    return parsed


class UnifiedOmniClient:
    """统一多模态音频 LLM 客户端（OpenAI 兼容 / Gemini 原生 / 本地 GGUF）。"""

    def __init__(
        self,
        config: OmniClientConfig,
        *,
        transport: OmniTransport | None = None,
    ) -> None:
        self.config = config
        self._transport: OmniTransport = (
            transport if transport is not None else _default_urllib_transport
        )

    def build_endpoint_and_headers(self) -> tuple[str, dict[str, str]]:
        """按供应商构造规范请求 URL 与鉴权头。"""
        base = self.config.resolved_base_url()
        model = self.config.resolved_model()
        api_key = self.config.resolved_api_key()
        headers: dict[str, str] = {"Content-Type": "application/json"}

        if self.config.provider in {OmniProvider.OPENAI_COMPAT, OmniProvider.LOCAL_GGUF}:
            endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            return endpoint, headers

        if self.config.provider is OmniProvider.GEMINI_NATIVE:
            model_path = model if model.startswith("models/") else f"models/{model}"
            endpoint = f"{base}/{model_path}:generateContent"
            if api_key:
                headers["x-goog-api-key"] = api_key
            return endpoint, headers

        raise OmniClientError(
            "OFFLINE 模式下不构造外部 HTTP 端点",
            provider=self.config.provider,
        )

    def build_request_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        audio: AudioAttachment | None = None,
    ) -> dict[str, Any]:
        """按供应商构造标准 JSON 请求体（含可选多模态原生音频负载）。"""
        if self.config.provider in {OmniProvider.OPENAI_COMPAT, OmniProvider.LOCAL_GGUF}:
            if audio is not None:
                user_content: Any = [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio.data_b64,
                            "format": audio.audio_format,
                        },
                    },
                    {"type": "text", "text": user_prompt},
                ]
            else:
                user_content = user_prompt

            payload: dict[str, Any] = {
                "model": self.config.resolved_model(),
                "temperature": float(self.config.temperature),
                "max_tokens": int(self.config.max_tokens),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            }
            if self.config.supports_json_mode:
                payload["response_format"] = {"type": "json_object"}
            return payload

        if self.config.provider is OmniProvider.GEMINI_NATIVE:
            parts: list[dict[str, Any]] = [{"text": user_prompt}]
            if audio is not None:
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": audio.mime_type,
                            "data": audio.data_b64,
                        },
                    },
                )
            gen_cfg: dict[str, Any] = {
                "temperature": float(self.config.temperature),
                "maxOutputTokens": int(self.config.max_tokens),
            }
            if self.config.supports_json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            return {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": gen_cfg,
            }

        raise OmniClientError(
            "OFFLINE 模式下不支持构造远程请求负载",
            provider=self.config.provider,
        )

    def extract_text_from_response(self, response: dict[str, Any]) -> str:
        """从供应商原始响应字典中提取模型输出正文。"""
        if self.config.provider in {OmniProvider.OPENAI_COMPAT, OmniProvider.LOCAL_GGUF}:
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("OpenAI 兼容响应缺少非空 choices 字段")
            message = choices[0].get("message", {})
            content = message.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("type") in {None, "text"}
                ]
                return "\n".join(p for p in text_parts if p).strip()
            return str(content)

        if self.config.provider is OmniProvider.GEMINI_NATIVE:
            candidates = response.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError("Gemini 响应缺少非空 candidates 字段")
            content = candidates[0].get("content", {})
            parts = content.get("parts", [])
            if not isinstance(parts, list) or not parts:
                raise ValueError("Gemini 响应缺少非空 content.parts 字段")
            texts = [str(p["text"]) for p in parts if isinstance(p, dict) and "text" in p]
            if not texts:
                raise ValueError("Gemini 响应 parts 中不含 text 内容")
            return "\n".join(texts).strip()

        raise ValueError(f"不支持的供应商：{self.config.provider}")

    def _invoke_transport(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            raw_resp = self._transport(url, headers, payload, float(self.config.timeout_s))
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            raise OmniClientError(
                f"Omni 端点请求失败（{self.config.provider.value} @ {url}）：{exc}",
                provider=self.config.provider,
                url=url,
                retryable=False,
            ) from exc

        if isinstance(raw_resp, bytes):
            raw_resp = json.loads(raw_resp.decode("utf-8"))
        elif isinstance(raw_resp, str):
            raw_resp = json.loads(raw_resp)
        if not isinstance(raw_resp, dict):
            raise ValueError(f"Transport 返回了非 dict 响应：{type(raw_resp).__name__}")
        return raw_resp

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        audio_path: Path | str | None = None,
        focus_windows_s: Sequence[tuple[float, float]] = (),
    ) -> OmniCompletionResult:
        """执行结构化 JSON 多模态推理，并在 JSON 畸形时按 ``max_retries`` 自动附加修复提示重试。"""
        if not self.config.is_live:
            raise OmniClientError(
                "UnifiedOmniClient 处于 OFFLINE 模式，无法发起远程推理",
                provider=self.config.provider,
            )

        url, headers = self.build_endpoint_and_headers()
        audio: AudioAttachment | None = None
        if audio_path is not None and self.config.supports_native_audio:
            try:
                audio = prepare_audio_attachment(
                    audio_path,
                    max_audio_mb=float(self.config.max_audio_mb),
                    max_clips=int(self.config.max_audio_clips),
                    max_audio_duration_s=self.config.max_audio_duration_s,
                    prefer_wav_16k=bool(self.config.prefer_wav_16k),
                    focus_windows_s=focus_windows_s,
                )
            except (OSError, ValueError, wave.Error) as exc:
                logger.warning(
                    "omni_audio_attach_failed",
                    extra={"path": str(audio_path), "error": str(exc)},
                )
                audio = None

        max_attempts = 1 + int(self.config.max_retries)
        current_prompt = user_prompt
        last_error: Exception | None = None
        last_raw = ""

        for attempt in range(1, max_attempts + 1):
            # 重试修复 JSON 语法时不再重复上传音频，节省带宽与本地显存
            step_audio = audio if attempt == 1 else None
            payload = self.build_request_payload(
                system_prompt,
                current_prompt,
                audio=step_audio,
            )
            response = self._invoke_transport(url, headers, payload)
            try:
                last_raw = self.extract_text_from_response(response)
                parsed = extract_json_object(last_raw)
                return OmniCompletionResult(
                    data=parsed,
                    raw_text=last_raw,
                    provider=self.config.provider,
                    model=self.config.resolved_model(),
                    attempts=attempt,
                    audio_attached=audio is not None,
                    audio_segments=audio.sampled_segments if audio is not None else (),
                )
            except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= max_attempts:
                    break
                snippet = last_raw[:400].replace("\n", " ")
                current_prompt = (
                    f"{user_prompt}\n\n"
                    f"[JSON REPAIR HINT] Your previous reply could not be parsed as valid JSON "
                    f"({exc}). Previous snippet: {snippet!r}. "
                    "Return ONLY a single strictly valid JSON object with no markdown or prose."
                )

        raise OmniClientError(
            f"Omni 响应 JSON 解析在 {max_attempts} 次尝试后失败：{last_error}",
            provider=self.config.provider,
            url=url,
            retryable=True,
        ) from last_error


__all__ = [
    "DEFAULT_PROVIDER_BASE_URLS",
    "DEFAULT_PROVIDER_MODELS",
    "AudioAttachment",
    "OmniClientConfig",
    "OmniClientError",
    "OmniCompletionResult",
    "OmniProvider",
    "OmniTransport",
    "UnifiedOmniClient",
    "extract_json_object",
    "prepare_audio_attachment",
    "strip_markdown_fences",
]
