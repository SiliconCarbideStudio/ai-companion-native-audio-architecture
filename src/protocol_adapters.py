"""三协议原生音频/视频出站封装器 + 45 MiB / 32 MiB 单请求字节预算防爆追踪器（纯标准库参考实现）。

为什么要单独写协议适配层？
同一段经本地 ffmpeg 标准化好的 64kbps MP3（或 480p MP4），发给不同上游时协议格式完全不同：
1. Google Gemini 官方协议（`generateContent`）：
   - `contents[].parts` 放 `{"inlineData": {"mimeType": "audio/mpeg", "data": "<b64>"}}`（音频/视频/图片/PDF 通吃）。
2. 原生多模态代理/ACP 协议（如支持 `audio` 与 `embeddedContext` 的有状态多模态会话）：
   - 音频走 `{"type": "audio", "mimeType": "audio/mpeg", "data": "<b64>"}`；
   - 视频走 `{"type": "resource", "resource": {"uri": "attachment://<safe_name>.mp4", "mimeType": "video/mp4", "blob": "<b64>"}}`；
   - 注意单帧硬上限 64 MiB（计入 base64 +33% 膨胀，本地前置卡死 **45 MiB** 原始安全水线）。
3. OpenAI 兼容协议（Chat Completions / Responses，如 `gpt-audio`）：
   - 音频走 `{"type": "input_audio", "input_audio": {"data": "<b64>", "format": "mp3"}}`；
   - **硬坑**：OpenAI `input_audio` 严格只认 `mp3` 或 `wav`，发 `m4a`/`webm` 必炸 400！
   - 无状态 HTTP 通道每轮会重发历史媒体，因此需配合 `InlineMediaBudgetTracker` 设 **32 MiB** 单请求预算防 413/OOM，
     并支持「占位哨兵展开」（零侵入改写第三方 SDK/代理出站请求体）。

本地运行演示：
    python3 src/protocol_adapters.py
"""
from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_ACP_RAW_MEDIA_BYTES = 45 * 1024 * 1024          # 45 MiB 原始水线（base64 后 ~60 MiB < 64 MiB 单帧硬限）
MAX_STATELESS_HTTP_MEDIA_BYTES = 32 * 1024 * 1024   # 32 MiB 无状态多轮请求历史媒体预算上限

_OPENAI_AUDIO_FORMAT_BY_MIME = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
}
_SAFE_SEG_RE = re.compile(r"[^A-Za-z0-9._-]+")
MEDIA_SENTINEL_RE = re.compile(r"<<NATIVE_MEDIA:([A-Za-z0-9_-]+):(.*?)>>")


class MediaBudgetError(ValueError):
    """媒体总字节超限或格式与上游协议不兼容时抛出的前置门禁异常。"""


@dataclass(frozen=True)
class MediaItem:
    media_id: str
    kind: str           # "audio" | "video"
    mime_type: str
    filename: str
    raw_bytes: bytes

    @property
    def data_base64(self) -> str:
        return base64.b64encode(self.raw_bytes).decode("ascii")


def safe_uri_filename(raw_name: str, default_ext: str) -> str:
    """将含中文或特殊字符的文件名清洗为安全 URI 段，并确保扩展名留在末尾（防上游按后缀判类型失效）。"""
    digest = hashlib.sha256(raw_name.encode("utf-8")).hexdigest()[:8]
    p = Path(raw_name.strip() or f"media{default_ext}")
    ext = p.suffix.lower() if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", p.suffix) else default_ext
    stem = _SAFE_SEG_RE.sub("_", p.stem).strip("._")[:28] or "media"
    return f"{stem}-{digest}{ext}"


def _fmt_bytes(n: int) -> str:
    if n >= 1048576:
        return f"{n / 1048576:.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


class InlineMediaBudgetTracker:
    """单次请求内联媒体原始字节预算追踪器（按 slot 去重，超限前置抛错防 OOM / HTTP 413）。"""

    def __init__(self, *, max_bytes: int = MAX_STATELESS_HTTP_MEDIA_BYTES) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self.total_bytes = 0
        self._counted: set[tuple[str, str]] = set()
        self.media_map: dict[str, MediaItem] = {}

    def add(self, item: MediaItem, *, slot_key: str) -> None:
        key = (slot_key, item.media_id)
        if key not in self._counted:
            projected = self.total_bytes + len(item.raw_bytes)
            if projected > self.max_bytes:
                raise MediaBudgetError(
                    f"本窗历史媒体总大小（{_fmt_bytes(projected)}）"
                    f"超过单次请求上限 {_fmt_bytes(self.max_bytes)}，请手动排除较早媒体或开新窗继续。"
                )
            self.total_bytes = projected
            self._counted.add(key)
        self.media_map[item.media_id] = item


# ---------------------------------------------------------------------------
# 1. Google Gemini 官方协议 (`google-generative-ai`)
# ---------------------------------------------------------------------------

def build_gemini_user_parts(text: str, items: list[MediaItem]) -> list[dict[str, Any]]:
    """构造 Gemini `contents[].parts`（原音与短视频统一走 inlineData）。"""
    parts: list[dict[str, Any]] = []
    if text.strip():
        parts.append({"text": text})
    for it in items:
        parts.append({
            "inlineData": {
                "mimeType": it.mime_type,
                "data": it.data_base64,
            }
        })
    return parts or [{"text": ""}]


# ---------------------------------------------------------------------------
# 2. 原生多模态代理 / ACP 协议（含 45 MiB 水线与视频后缀保留）
# ---------------------------------------------------------------------------

def build_acp_prompt_blocks(
    text: str,
    items: list[MediaItem],
    *,
    max_raw_bytes: int = MAX_ACP_RAW_MEDIA_BYTES,
) -> list[dict[str, Any]]:
    """构造 ACP `session/prompt` 内容块：音频用 `audio`，视频用 `resource`（保留 .mp4 后缀）。"""
    blocks: list[dict[str, Any]] = []
    if text.strip():
        blocks.append({"type": "text", "text": text})

    total = 0
    for it in items:
        total += len(it.raw_bytes)
        if total > max_raw_bytes:
            raise MediaBudgetError(
                f"本轮媒体附件原始大小（{total / 1048576:.1f} MiB）超过 {max_raw_bytes / 1048576:.0f} MiB 安全水线"
                "（计入 base64 后接近 64 MiB 帧上限），请精简或压缩后再发。"
            )
        if it.kind == "audio":
            blocks.append({
                "type": "audio",
                "mimeType": it.mime_type or "audio/mpeg",
                "data": it.data_base64,
            })
        elif it.kind == "video":
            safe_name = safe_uri_filename(it.filename, ".mp4")
            blocks.append({
                "type": "resource",
                "resource": {
                    "uri": f"attachment://{safe_name}",
                    "mimeType": it.mime_type or "video/mp4",
                    "blob": it.data_base64,
                },
            })
    return blocks or [{"type": "text", "text": ""}]


# ---------------------------------------------------------------------------
# 3. OpenAI 兼容协议 (`input_audio` 严格 mp3/wav 校验 + 代理层哨兵零侵入展开)
# ---------------------------------------------------------------------------

def resolve_openai_audio_format(item: MediaItem) -> str:
    """OpenAI `input_audio` 严格只认 mp3 或 wav；其他格式提前报错不盲发 400。"""
    fmt = _OPENAI_AUDIO_FORMAT_BY_MIME.get(item.mime_type.lower())
    if fmt:
        return fmt
    low = item.filename.lower()
    if low.endswith(".mp3"):
        return "mp3"
    if low.endswith(".wav"):
        return "wav"
    raise MediaBudgetError(
        f"OpenAI input_audio 仅支持 mp3 或 wav，当前文件不受支持：{item.filename} ({item.mime_type})。"
    )


def build_openai_chat_user_content(
    text: str,
    items: list[MediaItem],
    *,
    allow_audio: bool = True,
    allow_video_url: bool = False,
) -> list[dict[str, Any]]:
    """构造 OpenAI Chat Completions 用户消息内容块（受双门控保护，未开启时安全降级）。"""
    parts: list[dict[str, Any]] = []
    if text.strip():
        parts.append({"type": "text", "text": text})
    for it in items:
        if it.kind == "audio":
            if allow_audio:
                parts.append({
                    "type": "input_audio",
                    "input_audio": {
                        "data": it.data_base64,
                        "format": resolve_openai_audio_format(it),
                    },
                })
            else:
                parts.append({"type": "text", "text": f"[当前模型不支持音频输入，已安全省略：{it.filename}]"})
        elif it.kind == "video":
            if allow_video_url:
                parts.append({
                    "type": "video_url",
                    "video_url": {"url": f"data:{it.mime_type};base64,{it.data_base64}"},
                })
            else:
                parts.append({"type": "text", "text": f"[当前模型未开启视频输入，已安全省略：{it.filename}]"})
    return parts or [{"type": "text", "text": ""}]


def expand_sentinels_in_proxy_body(
    raw_text: str,
    media_map: dict[str, MediaItem],
    *,
    protocol: str = "google-generative-ai",
) -> list[dict[str, Any]]:
    """零侵入代理层哨兵展开：当底层 SDK/客户端不认音频块时，先传占位符，再由本地出站代理替换成原生块。"""
    out: list[dict[str, Any]] = []
    pos = 0
    for m in MEDIA_SENTINEL_RE.finditer(raw_text):
        mid, fallback_name = m.group(1), m.group(2)
        prefix = raw_text[pos : m.start()].strip()
        if prefix:
            out.append({"text": prefix} if protocol == "google-generative-ai" else {"type": "text", "text": prefix})
        item = media_map.get(mid)
        if item is None:
            msg = f"[历史媒体附件不可用，已安全省略：{fallback_name or 'media'}]"
            out.append({"text": msg} if protocol == "google-generative-ai" else {"type": "text", "text": msg})
        elif protocol == "google-generative-ai":
            out.extend(build_gemini_user_parts("", [item]))
        else:
            out.extend(build_openai_chat_user_content("", [item], allow_audio=True))
        pos = m.end()
    suffix = raw_text[pos:].strip()
    if suffix:
        out.append({"text": suffix} if protocol == "google-generative-ai" else {"type": "text", "text": suffix})
    return out


if __name__ == "__main__":
    sample_mp3 = MediaItem("aud_01", "audio", "audio/mpeg", "语音条_21-30-00.mp3", b"ID3-fake-mp3-bytes")
    sample_mp4 = MediaItem("vid_01", "video", "video/mp4", "窗外下雨.mp4", b"\x00\x00\x00\x18ftypmp42")

    print("=== 1) Google Gemini 官方协议 inlineData ===")
    print(" ", [list(p.keys()) for p in build_gemini_user_parts("你听听窗外", [sample_mp3, sample_mp4])])

    print("\n=== 2) ACP 原生多模态协议（注意视频 URI 保留 .mp4 尾缀） ===")
    acp_blocks = build_acp_prompt_blocks("你听听窗外", [sample_mp3, sample_mp4])
    print(" ", [{"type": b["type"], "uri": b.get("resource", {}).get("uri")} for b in acp_blocks])

    print("\n=== 3) OpenAI input_audio 协议与格式校验 ===")
    oa = build_openai_chat_user_content("听这段", [sample_mp3], allow_audio=True)
    print("  MP3 正常封装:", [p["type"] for p in oa])
    try:
        bad_m4a = MediaItem("aud_bad", "audio", "audio/mp4", "iphone.m4a", b"fake-m4a")
        build_openai_chat_user_content("听这段", [bad_m4a], allow_audio=True)
    except MediaBudgetError as err:
        print(f"  拒收未转码 m4a（防 400）: {err}")

    print("\n=== 4) 代理层哨兵展开 + 32 MiB 预算防爆 ===")
    tracker = InlineMediaBudgetTracker(max_bytes=1024)
    tracker.add(sample_mp3, slot_key="turn_1")
    expanded = expand_sentinels_in_proxy_body(
        "刚录的：<<NATIVE_MEDIA:aud_01:voice.mp3>> 你听下",
        tracker.media_map,
        protocol="google-generative-ai",
    )
    print("  哨兵展开为 Gemini parts:", [list(p.keys()) for p in expanded])
    try:
        tracker.add(MediaItem("huge", "video", "video/mp4", "big.mp4", b"x" * 2048), slot_key="turn_2")
    except MediaBudgetError as err:
        print(f"  预算超限前置拦截: {err}")
