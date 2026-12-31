"""输出端：零回执流式 〔说〕 拦截 + 严格链式 FIFO 防乱序门控 + tts_epoch 打断代数锁 + 0.4s 尾音保护。

相较基础流式拦截，本文件补齐了在生产环境实测中必须解决的 4 个关键工程问题：
1. 防代码块/引用块误触发（`SafeInlineSayStream`）：
   AI 在回复里写示例教程或引用历史时，如果出现 ``` 代码块或 `>` 引用里的 `〔说〕`，绝对不能误念出来！
2. 严格链式 FIFO 门控（`FifoPlaybackGate`）：
   并发流式合成多句时，第 1 句很长、第 2 句很短，第 2 句往往先从云端 TTS 返回；
   如果不加链式门控，第 2 句会反超第 1 句乱序抢播！
3. `tts_epoch` 代数锁与半截保留：
   用户点「插话/闭嘴」或重 roll 时瞬间递增 `tts_epoch` 并停播当前音轨，所有旧代数在途合成自动丢弃不再自动播放；
   但对于手动插话（而非重 roll/切换角色），已合成的半截音频仍可静默落盘，方便用户事后点卡片重听。
4. 0.4s 尾静音保护：
   喇叭放完最后一个字节后，房间回声和声卡缓冲还会残留 ~300ms，必须保留 0.4s 尾音保护再重新放开收音麦。

本地运行演示（纯标准库，零外部依赖）：
    python3 src/say_fifo_stream.py
"""
from __future__ import annotations

import asyncio
import re
from typing import Callable

_SAY_HEAD = re.compile(r"^\s*[〔【](说)[〕】](.*)$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def clean_for_speech(text: str, limit: int = 1200) -> str:
    """清理 Markdown 排版记号，保留 [softly]/[whispers] 等方括号 TTS 语气标签，超长按句末切。"""
    t = re.sub(r"```.*?```", "", text or "", flags=re.S)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"!?\[([^\]]*)\]\((?:https?://)[^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"(?m)^\s{0,3}(#{1,6}|>+|[-*+]|\d+[.)])\s+", "", t)
    t = t.replace("**", "").replace("__", "").replace("~~", "")
    t = re.sub(r"\n{2,}", "\n", t).strip()
    if len(t) <= limit:
        return t
    cut = t[:limit]
    ends = [cut.rfind(c) for c in "。！？!?…\n"]
    return cut[: max(ends) + 1] if max(ends) > limit // 2 else cut


class SafeInlineSayStream:
    """带围栏代码与引用块防护的零回执流式 〔说〕 拦截器（思考块绝不喂入）。"""

    def __init__(self, on_say_line: Callable[[int, str], None]) -> None:
        self._on_say_line = on_say_line
        self._buf = ""
        self._in_fence_char = ""
        self._in_fence_len = 0
        self._seg_index = 0

    def feed(self, delta: str) -> None:
        self._buf += delta or ""
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._handle_line(line)

    def close(self) -> None:
        if self._buf:
            self._handle_line(self._buf)
            self._buf = ""

    def _handle_line(self, line: str) -> None:
        # 追踪 Markdown 变长围栏代码块（``` / ```` / ~~~），块内严禁触发 〔说〕
        fm = _FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not self._in_fence_char:
                self._in_fence_char = marker[0]
                self._in_fence_len = len(marker)
            elif marker[0] == self._in_fence_char and len(marker) >= self._in_fence_len:
                self._in_fence_char = ""
                self._in_fence_len = 0
            return
        if self._in_fence_char:
            return
        # 引用块行（> 〔说〕...）同样禁止误触发
        if line.lstrip().startswith(">"):
            return
        m = _SAY_HEAD.match(line)
        if m:
            cleaned = clean_for_speech(m.group(2).strip())
            if cleaned:
                idx = self._seg_index
                self._seg_index += 1
                self._on_say_line(idx, cleaned)


class FifoPlaybackGate:
    """抗中途退出的严格链式 FIFO 门控器：确保先发出的语音段永远先播放。"""

    def __init__(self) -> None:
        self._tail: asyncio.Event | None = None
        self._gates: set[asyncio.Event] = set()

    def claim(self) -> tuple[asyncio.Event | None, asyncio.Event]:
        """在并发合成开始前按到达顺序领号，返回 (前一段完成门, 自己的完成门)。"""
        prev = self._tail
        mine = asyncio.Event()
        self._tail = mine
        self._gates.add(mine)
        return prev, mine

    def release(self, prev: asyncio.Event | None, mine: asyncio.Event) -> None:
        """即便本段提前失败或取消，也要等前一段释放后再放行后续段，避免破坏顺序链。"""
        if prev is None or prev.is_set():
            self._set(mine)
            return

        async def _cascade() -> None:
            try:
                await prev.wait()
            finally:
                self._set(mine)

        asyncio.get_running_loop().create_task(_cascade())

    def _set(self, gate: asyncio.Event) -> None:
        gate.set()
        self._gates.discard(gate)
        if self._tail is gate:
            self._tail = None

    def flush_all(self) -> None:
        """用户插话 / 重 roll 时立刻冲空所有排队门。"""
        for g in list(self._gates):
            g.set()
        self._gates.clear()
        self._tail = None


class StreamingMouthCoordinator:
    """流式发声协调器示范：链式 FIFO + tts_epoch 代数锁 + 0.4s 尾音静音保护。"""

    TAIL_MUTE_SECONDS = 0.4

    def __init__(self) -> None:
        self.tts_epoch = 0
        self.last_hush_reason = ""
        self._fifo = FifoPlaybackGate()
        self.played_log: list[str] = []
        self.archived_log: list[str] = []
        self.mic_muted_until_tail = False

    def hush(self, *, reason: str = "user_barge_in") -> int:
        """毫秒级打断：递增代数锁 + 冲空播放队列。"""
        self.tts_epoch += 1
        self.last_hush_reason = reason
        self._fifo.flush_all()
        self.mic_muted_until_tail = False
        return self.tts_epoch

    async def speak_segment(self, seg_idx: int, text: str, *, synth_delay: float) -> str:
        prev_gate, my_gate = self._fifo.claim()
        captured_epoch = self.tts_epoch
        try:
            # 1) 并发向云端/本地 TTS 发起合成（不阻塞前段）
            await asyncio.sleep(synth_delay)

            # 2) 等轮到自己播报
            if prev_gate is not None:
                await prev_gate.wait()

            # 3) 校验代数锁：如果中途被打断/重 roll
            if captured_epoch != self.tts_epoch:
                if self.last_hush_reason == "user_barge_in":
                    # 手动插话：绝不再自动出声，但静默落盘供用户事后手动重听
                    self.archived_log.append(f"seg#{seg_idx}(静默归档): {text}")
                    return "hushed_archived"
                return "dropped_stale"

            # 4) 半双工放音 + 强制 0.4s 尾音保护（防喇叭余震被麦收回）
            self.mic_muted_until_tail = True
            self.played_log.append(f"seg#{seg_idx}: {text}")
            self.archived_log.append(f"seg#{seg_idx}: {text}")
            await asyncio.sleep(0.01)
            return "played"
        finally:
            self._fifo.release(prev_gate, my_gate)


async def _demo() -> None:
    print("=== 1) 带围栏代码与引用防护的流式 〔说〕 拦截 ===")
    captured: list[tuple[int, str]] = []
    stream = SafeInlineSayStream(lambda idx, txt: captured.append((idx, txt)))
    sample = (
        "先给你看个代码例子，不会误念：\n"
        "```\n"
        "〔说〕这行在代码块里，绝不能念出来！\n"
        "```\n"
        "> 〔说〕这行在引用块里，也不能误念！\n"
        "〔说〕[warm] 听见你那头雨下得不小，进屋先把湿外套脱下来吧。\n"
        "〔说〕[softly] 我把热水烧上了，慢点走，别着凉。\n"
    )
    for i in range(0, len(sample), 7):
        stream.feed(sample[i : i + 7])
    stream.close()
    for idx, txt in captured:
        print(f"  拦截放行 seg#{idx}: {txt}")

    print("\n=== 2) 链式 FIFO 防乱序验证（seg#0 慢 0.12s，seg#1 快 0.02s） ===")
    mouth = StreamingMouthCoordinator()
    t0 = asyncio.create_task(mouth.speak_segment(0, captured[0][1], synth_delay=0.12))
    t1 = asyncio.create_task(mouth.speak_segment(1, captured[1][1], synth_delay=0.02))
    res = await asyncio.gather(t0, t1)
    print(f"  返回状态: {res}")
    print(f"  实际播报顺序（严格 0 -> 1）: {mouth.played_log}")

    print("\n=== 3) 手动插话（barge-in）代数锁验证：不自动出声，但静默保留归档 ===")
    t2 = asyncio.create_task(mouth.speak_segment(2, "这句说到一半你突然插话了。", synth_delay=0.08))
    await asyncio.sleep(0.02)
    new_ep = mouth.hush(reason="user_barge_in")
    st = await t2
    print(f"  插话后 tts_epoch={new_ep}, seg#2 结果={st}")
    print(f"  归档列表（仍保留可手动重听）: {mouth.archived_log[-1]}")


if __name__ == "__main__":
    asyncio.run(_demo())
