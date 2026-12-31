"""模型能力自动推导 + 422 三键柔护栏 + 后台本地字幕(local_caption)双优先级队列与零破缓存历史投影。

本文件浓缩了原音直传架构里最容易被忽略、但最决定日常体验的 4 个核心机制：
1. 模型输入模态自动推导 (`infer_model_input_modalities`)：
   前后端共享同一份规则，零手工配置即可识别目标模型是否原生支持 audio / video。
2. Mode B 前置 422 三键柔护栏 (`validate_turn_media_modalities`)：
   开关拨在原音直传，却在纯文本/图文模型窗口发了语音或短视频时，绝不硬撞上游 HTTP 400，
   也不静默吞掉录音；返回结构化 422，引导前端弹出「本轮转文字发送 / 切回 Mode A / 换多模态模型」三键。
3. 后台本地字幕双优先级调度 (`PriorityAsrScheduler`) + >25s 谷点切段 (`split_long_audio_16k`)：
   Mode B 发原音零等待直发；后台并发借本地小 ASR 转一份字幕供用户回看与 FTS5 全文搜索。
   前台 Mode A 实时转写永远 `priority=0` 插队，后台字幕 `priority=1` 单并发慢慢跑，绝不饿死前台。
4. 历史投影零破缓存铁律 (`project_history_for_model`)：
   - 发给原生听觉模型的热窗里，**严禁把 `local_caption` 拼进 Prompt**（不让模型偷懒看字忽略语气，也不破缓存）；
   - 仅当目标模型不支持音/视频（切到纯文本模型冷重播），或用户手动排除了某段旧媒体时，
     才自动把 `local_caption` 抬升为替身文本 `[语音本地字幕：...]`，跨模型无缝续聊不失忆！

本地运行演示（纯标准库，零外部依赖）：
    python3 src/modality_guard_and_caption.py
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

PRIORITY_FOREGROUND = 0     # 前台实时说话 / 柔护栏单次借道转写
PRIORITY_BACKGROUND = 1     # 后台 Mode B 本地字幕留档（单并发让路前台）


# ---------------------------------------------------------------------------
# 1. 模型原生输入模态推导 + 422 三键柔护栏
# ---------------------------------------------------------------------------

def infer_model_input_modalities(
    *,
    channel_type: str,
    protocol: str,
    model_id: str,
    explicit_override: list[str] | None = None,
) -> list[str]:
    """确定性推导模型原生支持的输入模态（保底含 'text'）。"""
    if explicit_override:
        out = [m.strip().lower() for m in explicit_override if m and m.strip()]
        if "text" not in out:
            out.insert(0, "text")
        return list(dict.fromkeys(out))

    ch = channel_type.strip().lower()
    proto = protocol.strip().lower()
    mid = model_id.strip().lower()

    if ch == "acp_native" or proto == "google-generative-ai":
        return ["text", "image", "audio", "video"]
    if ch in ("claude_code", "codex") or proto in ("anthropic-messages", "deepseek"):
        return ["text", "image"]
    if any(k in mid for k in ("gemini-", "astra", "-omni")):
        return ["text", "image", "audio", "video"]
    if "gpt-" in mid and "audio" in mid:
        return ["text", "image", "audio"]
    return ["text", "image"]


def estimate_media_tokens(kind: str, duration_seconds: float) -> int:
    """按原生多模态常见口径估算 Token（音频 ~32 tok/s，低清短视频 ~100 tok/s）。"""
    rate = 100 if kind == "video" else 32
    return max(rate, round(max(0.0, duration_seconds) * rate))


@dataclass
class ModalityGuardError(Exception):
    """Mode B 柔护栏前置拦截异常（对应网关返回 HTTP 422）。"""

    status_code: int
    detail: dict[str, Any]


def validate_turn_media_modalities(
    *,
    channel_type: str,
    protocol: str,
    model_id: str,
    attachments: list[dict[str, Any]],
    explicit_override: list[str] | None = None,
) -> list[str]:
    """发送前核查附件模态：不支持时抛出结构化 422（附带 3 个前端一键动作），绝不盲发炸上游 400。"""
    supported = infer_model_input_modalities(
        channel_type=channel_type,
        protocol=protocol,
        model_id=model_id,
        explicit_override=explicit_override,
    )
    supported_set = set(supported)
    present_av: list[str] = []
    for att in attachments:
        kind = str(att.get("kind") or "").lower()
        mime = str(att.get("mime_type") or "").lower()
        mod = "audio" if (kind == "audio" or mime.startswith("audio/")) else (
            "video" if (kind == "video" or mime.startswith("video/")) else None
        )
        if mod and mod not in present_av:
            present_av.append(mod)

    unsupported = [m for m in present_av if m not in supported_set]
    if unsupported:
        cn = "、".join({"audio": "音频", "video": "视频"}.get(m, m) for m in unsupported)
        raise ModalityGuardError(
            status_code=422,
            detail={
                "code": "media_modality_unsupported",
                "message": (
                    f"当前模型（{model_id}）不支持直接接收{cn}输入。"
                    "你可以选择本轮先转文字发送、切回 Mode A 转文字模式，或切换至支持原生音视频的模型。"
                ),
                "unsupported_kinds": unsupported,
                "supported_modalities": supported,
                "suggested_actions": ["transcribe_once", "switch_mode_a", "switch_model"],
            },
        )
    return supported


# ---------------------------------------------------------------------------
# 2. 双优先级本地 ASR 调度器（后台字幕绝不饿死前台实时说话）
# ---------------------------------------------------------------------------

def split_long_samples_by_energy_valley(
    energies: list[float],
    *,
    max_windows: int = 250,     # 例如 0.1s/窗 -> 250 窗 = 25 秒上限，防小参数 ASR 幻觉截断
) -> list[tuple[int, int]]:
    """对超过 25s 的长录音在中间 60% 区间寻找最安静的 0.1s 能量谷点递归切分。"""
    n = len(energies)
    if n <= max_windows:
        return [(0, n)]
    ranges: list[tuple[int, int]] = []
    todo: list[tuple[int, int]] = [(0, n)]
    while todo:
        a, b = todo.pop(0)
        if (b - a) <= max_windows:
            ranges.append((a, b))
            continue
        lo = a + (b - a) // 5
        hi = b - (b - a) // 5
        if hi > lo:
            sub = energies[lo:hi]
            cut = lo + min(range(len(sub)), key=lambda idx: sub[idx])
        else:
            cut = (a + b) // 2
        if cut <= a or cut >= b:
            cut = (a + b) // 2
        todo[0:0] = [(a, cut), (cut, b)]
    return ranges


class PriorityAsrScheduler:
    """本地 CPU 转写服务双优先级调度器：前台 priority=0 永远优先于后台 local_caption priority=1。"""

    def __init__(self, worker_fn: Callable[[str], Awaitable[str]]) -> None:
        self._worker_fn = worker_fn
        self._queue: asyncio.PriorityQueue[tuple[int, int, str, asyncio.Future[str]]] = asyncio.PriorityQueue()
        self._bg_semaphore = asyncio.Semaphore(1)   # 后台字幕严格单并发，避免占满单路 CPU llama-server
        self._seq = 0
        self._task: asyncio.Task[None] | None = None
        self.execution_order: list[str] = []

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    async def close(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _loop(self) -> None:
        while True:
            _, _, label, fut = await self._queue.get()
            try:
                result = await self._worker_fn(label)
                self.execution_order.append(label)
                if not fut.done():
                    fut.set_result(result)
            finally:
                self._queue.task_done()

    async def submit(self, label: str, *, priority: int = PRIORITY_FOREGROUND) -> str:
        self.start()
        prio = PRIORITY_FOREGROUND if priority <= PRIORITY_FOREGROUND else PRIORITY_BACKGROUND

        async def _enqueue() -> str:
            self._seq += 1
            fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            await self._queue.put((prio, self._seq, label, fut))
            return await fut

        if prio >= PRIORITY_BACKGROUND:
            async with self._bg_semaphore:
                return await _enqueue()
        return await _enqueue()


# ---------------------------------------------------------------------------
# 3. 历史投影零破缓存铁律：热窗绝不塞 local_caption，冷切/排除时自动抬升为替身
# ---------------------------------------------------------------------------

@dataclass
class StoredMessage:
    id: str
    role: str
    plain_text: str
    attachments: list[dict[str, Any]] = field(default_factory=list)
    local_caption: str = ""             # 仅用于前端折叠回看、FTS5 搜索与跨模态替身


def project_history_for_model(
    messages: list[StoredMessage],
    *,
    target_modalities: set[str],
    excluded_attachment_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """按目标模型能力与用户手动排除状态投影历史消息：

    - 原生听觉热窗（target_modalities 含 'audio' 且未排除）：只发原音附件，**绝不拼入 local_caption**；
    - 切到纯文本模型或用户手动排除了某段录音：剥离原音附件，自动用 `local_caption` 顶替，跨模型零失忆。
    """
    excluded = excluded_attachment_ids or set()
    projected: list[dict[str, Any]] = []

    for msg in messages:
        kept_atts: list[dict[str, Any]] = []
        dropped_mods: list[str] = []

        for att in msg.attachments:
            aid = str(att.get("id") or "")
            kind = str(att.get("kind") or "")
            is_excluded = bool(aid and aid in excluded)
            is_unsupported = kind in ("audio", "video") and kind not in target_modalities
            if is_excluded or is_unsupported:
                if kind in ("audio", "video") and kind not in dropped_mods:
                    dropped_mods.append(kind)
                continue
            kept_atts.append(att)

        out_text = msg.plain_text
        if dropped_mods:
            if msg.local_caption.strip():
                tag = "视频音轨字幕" if (dropped_mods == ["video"]) else "语音本地字幕"
                sub = f"[{tag}：{msg.local_caption.strip()}]"
            else:
                sub = "[已排除语音/视频附件]"
            out_text = f"{out_text}\n{sub}" if out_text.strip() else sub

        projected.append({"id": msg.id, "role": msg.role, "text": out_text, "attachments": kept_atts})
    return projected


async def _demo() -> None:
    print("=== 1) Mode B 前置 422 三键柔护栏演示 ===")
    voice_att = [{"id": "att_01", "kind": "audio", "mime_type": "audio/mpeg", "filename": "clip.mp3"}]
    try:
        validate_turn_media_modalities(
            channel_type="http_api",
            protocol="anthropic-messages",
            model_id="claude-sonnet-4-6",
            attachments=voice_att,
        )
    except ModalityGuardError as err:
        print(f"  拦截 HTTP {err.status_code} ({err.detail['code']}): {err.detail['message']}")
        print(f"  前端三键动作: {err.detail['suggested_actions']}")

    ok_mods = validate_turn_media_modalities(
        channel_type="http_api",
        protocol="google-generative-ai",
        model_id="gemini-2.5-flash",
        attachments=voice_att,
    )
    print(f"  Gemini 原生模型放行，支持模态: {ok_mods} | 30s 音频约 {estimate_media_tokens('audio', 30)} tokens")

    print("\n=== 2) 双优先级本地 ASR 队列演示（前台说话插队后台字幕） ===")
    async def fake_asr(label: str) -> str:
        await asyncio.sleep(0.03)
        return f"转写结果:{label}"

    sched = PriorityAsrScheduler(fake_asr)
    t_bg1 = asyncio.create_task(sched.submit("bg_caption_1", priority=PRIORITY_BACKGROUND))
    t_bg2 = asyncio.create_task(sched.submit("bg_caption_2", priority=PRIORITY_BACKGROUND))
    await asyncio.sleep(0.005)  # bg1 开始处理时，用户前台突然开口说话
    t_fg = asyncio.create_task(sched.submit("fg_live_speech", priority=PRIORITY_FOREGROUND))
    await asyncio.gather(t_bg1, t_bg2, t_fg)
    await sched.close()
    print(f"  实际完成顺序（fg 抢在 bg2 前面）: {sched.execution_order}")

    print("\n=== 3) 历史投影零破缓存铁律演示（热窗隔离 vs 跨模型替身） ===")
    history = [
        StoredMessage(
            id="m1",
            role="user",
            plain_text="",
            attachments=voice_att,
            local_caption="今天下雨了，刚才路过便利店买了热可可。",
        )
    ]
    hot_gemini = project_history_for_model(history, target_modalities={"text", "image", "audio", "video"})
    cold_claude = project_history_for_model(history, target_modalities={"text", "image"})
    manual_excl = project_history_for_model(
        history,
        target_modalities={"text", "image", "audio", "video"},
        excluded_attachment_ids={"att_01"},
    )
    print(f"  发给原生 Gemini（热窗绝不拼字幕）: text={hot_gemini[0]['text']!r}, atts={len(hot_gemini[0]['attachments'])}")
    print(f"  切到纯文本 Claude（自动字幕替身）: text={cold_claude[0]['text']!r}, atts={len(cold_claude[0]['attachments'])}")
    print(f"  用户手动排除旧录音（保留记忆省预算）: text={manual_excl[0]['text']!r}, atts={len(manual_excl[0]['attachments'])}")


if __name__ == "__main__":
    asyncio.run(_demo())
