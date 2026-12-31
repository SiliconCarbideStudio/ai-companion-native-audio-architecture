"""因果流式抗混叠重采样（48kHz/44.1kHz -> 16kHz）+ 自适应底噪实时断句状态机（纯 NumPy 参考实现）。

解决的 3 个真机必踩大坑：
1. iPhone Safari 48kHz/44.1kHz 实时上行 PCM 变声与爆音：
   - 浏览器 AudioContext 实际采样率通常是 48000Hz 或 44100Hz（绝不能假定 16000Hz，否则直接 3x 慢放变声）。
   - 如果每个 WebSocket 小包独立做重采样，块边界会产生咔哒爆音和累计相位漂移。
   - `StreamingResampler16k` 在块间保留 31 阶 Hamming 窗 windowed-sinc FIR 因果历史（overlap-save）
     和连续小数相位 `_phase`，彻底消灭分块接缝噪声。
2. 原音直传通话如何做到“不切断笑声/轻叹，也不漏掉第一个字”？
   - 结合 Silero VAD 与近 5 秒 20 分位动态底噪 2.5 倍能量保持，保留笑声、气声与微弱声响；
   - 开口前保留 0.5s 环形预卷缓冲（PRE_ROLL），停顿满 1.5s 切出一段完整原音送去转 64k MP3。
3. 防误打断（Barge-in）：
   - 连续人声 >= 0.25s 才置位 `should_barge_in`，避免一声轻咳或桌响误掐断 AI 播音。

本地运行演示：
    python3 src/streaming_vad_resampler.py
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

SAMPLE_RATE = 16_000
VAD_WINDOW = 512            # Silero VAD v5 标准单窗：512 采样 = 32ms @ 16kHz
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 192_000
DEFAULT_END_SILENCE = 1.5


def pcm16_to_float32(pcm_bytes: bytes | bytearray) -> np.ndarray:
    """小端单声道 PCM16 字节 -> [-1.0, 1.0] float32 数组。"""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return (np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0).copy()


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    """[-1.0, 1.0] float32 数组 -> 小端单声道 PCM16 字节。"""
    if len(samples) == 0:
        return b""
    return np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


def _build_lowpass_kernel(src_rate: int, taps: int = 31) -> np.ndarray | None:
    """构造降采样前抗混叠 Hamming 窗 windowed-sinc 低通滤波核。"""
    rate = int(src_rate)
    if rate <= SAMPLE_RATE:
        return None
    fc = 0.5 * SAMPLE_RATE / float(rate) * 0.95
    idx = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
    kernel = np.sinc(2.0 * fc * idx) * np.hamming(taps)
    return (kernel / kernel.sum()).astype(np.float32)


class StreamingResampler16k:
    """有状态流式重采样器：跨块保留 FIR 滤波器历史（overlap-save）与连续小数相位。

    WebSocket 握手时由浏览器发送 `{"type": "hello", "sampleRate": audioCtx.sampleRate}`，
    服务端据此调用 `set_rate(sampleRate)`，随后逐块喂入任意尺寸的小端 PCM16 二进制帧。
    """

    _TAPS = 31

    def __init__(self, src_rate: int = SAMPLE_RATE) -> None:
        self.src_rate = int(src_rate)
        self._kernel: np.ndarray | None = _build_lowpass_kernel(self.src_rate, taps=self._TAPS)
        self._fir_state: np.ndarray | None = None
        self._prev_sample: float | None = None
        self._phase: float = 0.0

    def set_rate(self, src_rate: int) -> None:
        new_rate = int(src_rate)
        if not (MIN_SAMPLE_RATE <= new_rate <= MAX_SAMPLE_RATE):
            raise ValueError(f"不支持的采样率：{src_rate}（允许 {MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz）。")
        if new_rate != self.src_rate:
            self.src_rate = new_rate
            self._kernel = _build_lowpass_kernel(self.src_rate, taps=self._TAPS)
            self.reset()

    def reset(self) -> None:
        """静音门控期间或重连后调用，清零滤波器历史防止旧音频尾音串进新句子。"""
        self._fir_state = None
        self._prev_sample = None
        self._phase = 0.0

    def process_pcm16(self, pcm16: bytes | bytearray) -> bytes:
        raw = bytes(pcm16)
        usable = len(raw) - (len(raw) % 2)
        if usable <= 0:
            return b""
        if self.src_rate == SAMPLE_RATE:
            return raw[:usable]

        chunk = pcm16_to_float32(raw[:usable])
        n = len(chunk)
        if n == 0:
            return b""

        # 1) 因果 overlap-save 抗混叠低通滤波
        if self._kernel is not None:
            hist_len = self._TAPS - 1
            if self._fir_state is None:
                self._fir_state = np.full(hist_len, float(chunk[0]), dtype=np.float32)
            ext = np.concatenate([self._fir_state, chunk])
            filtered = np.convolve(ext, self._kernel, mode="valid").astype(np.float32, copy=False)
            self._fir_state = ext[-hist_len:].copy()
        else:
            filtered = chunk

        # 2) 连续小数相位线性插值（消除 44.1kHz -> 16kHz 非整数倍采样的累计漂移）
        step = float(self.src_rate) / float(SAMPLE_RATE)
        prev = float(filtered[0]) if self._prev_sample is None else self._prev_sample
        if self._prev_sample is None:
            self._phase = 0.0

        if self._phase > float(n - 1):
            self._phase -= float(n)
            self._prev_sample = float(filtered[-1])
            return b""

        buf = np.empty(n + 1, dtype=np.float64)
        buf[0] = prev
        buf[1:] = filtered

        count = int(math.floor((float(n - 1) - self._phase) / step)) + 1
        positions = self._phase + np.arange(count, dtype=np.float64) * step
        buf_pos = positions + 1.0
        idx0 = np.clip(np.floor(buf_pos).astype(np.int64), 0, n)
        idx1 = np.minimum(idx0 + 1, n)
        frac = buf_pos - idx0
        out = (buf[idx0] * (1.0 - frac) + buf[idx1] * frac).astype(np.float32)

        self._phase = (self._phase + count * step) - float(n)
        self._prev_sample = float(filtered[-1])
        return float32_to_pcm16(out)


@dataclass
class AudioTurn:
    """切分完成的一整段原音话语（16kHz float32），可直接转 64k MP3 直传原生多模态模型。"""

    samples: np.ndarray
    end_sample: int

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / float(SAMPLE_RATE)

    def to_pcm16(self) -> bytes:
        return float32_to_pcm16(self.samples)


class NativeAudioTurnTracker:
    """实时原音通话切句状态机：VAD + 动态底噪能量保持 + 0.5s 预卷 + 1.5s 停顿切段。"""

    LOUD_RATIO = 2.5        # 超过近 5 秒 20 分位底噪 2.5 倍视为有效发声（保住笑声/轻叹）
    MIN_LEVEL = 0.01        # 极安静房间防底噪误触下限
    PRE_ROLL = 0.5          # 开口前保留 0.5s 缓冲，不切掉第一个字和吸气声
    MIN_ACTIVE = 0.3        # 有效发声累计 < 0.3s（如单下敲桌）不单独提交

    def __init__(
        self,
        is_speech_fn: Callable[[np.ndarray], bool],
        *,
        end_silence: float = DEFAULT_END_SILENCE,
        longest: float = 60.0,
    ) -> None:
        self.is_speech_fn = is_speech_fn
        self.end_silence = float(end_silence)
        self.longest = float(longest)
        self.levels: deque[float] = deque(maxlen=max(16, int(5.0 * SAMPLE_RATE / VAD_WINDOW)))
        self.ring: deque[np.ndarray] = deque(maxlen=max(1, int(self.PRE_ROLL * SAMPLE_RATE / VAD_WINDOW)))
        self.rest = np.zeros(0, dtype=np.float32)
        self.n = 0
        self.cur: list[np.ndarray] | None = None
        self.active_windows = 0
        self.speech_windows = 0
        self.last_active_s = 0.0

    def reset(self) -> None:
        self.cur = None
        self.active_windows = 0
        self.speech_windows = 0
        self.ring.clear()
        self.rest = np.zeros(0, dtype=np.float32)
        self.n = 0
        self.last_active_s = 0.0

    @property
    def should_barge_in(self) -> bool:
        """仅连续人声 >= 0.25s 才判定为真实插话，避免环境短响误停 AI 播音。"""
        return self.cur is not None and (self.speech_windows * VAD_WINDOW >= 0.25 * SAMPLE_RATE)

    def _window_active(self, frame: np.ndarray) -> bool:
        level = float(np.sqrt(np.mean(frame * frame)))
        self.levels.append(level)
        floor = float(np.percentile(self.levels, 20)) if len(self.levels) >= 16 else self.MIN_LEVEL
        loud = len(self.levels) >= 16 and level > max(self.MIN_LEVEL, self.LOUD_RATIO * floor)
        speech = bool(self.is_speech_fn(frame))
        self.speech_windows = (self.speech_windows + 1) if speech else 0
        return speech or loud

    def feed_pcm16(self, pcm_16k: bytes | bytearray) -> list[AudioTurn]:
        arr = pcm16_to_float32(pcm_16k)
        if len(arr) == 0:
            return []
        merged = np.concatenate([self.rest, arr]) if len(self.rest) else arr
        usable = len(merged) // VAD_WINDOW * VAD_WINDOW
        self.rest = merged[usable:].copy()
        finished: list[AudioTurn] = []

        for i in range(0, usable, VAD_WINDOW):
            w = merged[i : i + VAD_WINDOW]
            self.n += VAD_WINDOW
            t = self.n / float(SAMPLE_RATE)
            active = self._window_active(w)

            if self.cur is None:
                if not active:
                    self.ring.append(w)
                    continue
                self.cur = [*self.ring, w]
                self.ring.clear()
                self.active_windows = 1
                self.last_active_s = t
                continue

            self.cur.append(w)
            if active:
                self.last_active_s = t
                self.active_windows += 1

            dur_s = len(self.cur) * VAD_WINDOW / float(SAMPLE_RATE)
            if dur_s >= self.longest or (t - self.last_active_s) >= self.end_silence:
                if (self.active_windows * VAD_WINDOW / float(SAMPLE_RATE)) >= self.MIN_ACTIVE:
                    finished.append(AudioTurn(samples=np.concatenate(self.cur), end_sample=self.n))
                self.cur = None
                self.active_windows = 0
        return finished

    def flush(self) -> AudioTurn | None:
        """用户手动点发送或挂断时，强制提交尚未等满 1.5s 静音尾的当前原音段。"""
        if not self.cur:
            return None
        if (self.active_windows * VAD_WINDOW / float(SAMPLE_RATE)) < self.MIN_ACTIVE:
            self.cur = None
            self.active_windows = 0
            return None
        turn = AudioTurn(samples=np.concatenate(self.cur), end_sample=self.n)
        self.cur = None
        self.active_windows = 0
        return turn


if __name__ == "__main__":
    # 模拟 iPhone Safari 48kHz AudioWorklet（每块 2048 采样）经 WebSocket 分片推流到服务端
    src_rate = 48_000
    rng = np.random.default_rng(2027)
    t_speech = np.arange(int(src_rate * 1.4)) / src_rate
    # 1.2s 底噪 + 1.4s 说话（300Hz 正弦）+ 1.8s 静音停顿
    full_48k = np.concatenate([
        rng.normal(0, 0.002, int(src_rate * 1.2)),
        np.sin(2 * np.pi * 300 * t_speech) * 0.15,
        rng.normal(0, 0.002, int(src_rate * 1.8)),
    ]).astype(np.float32)
    raw_48k_pcm = float32_to_pcm16(full_48k)

    resampler = StreamingResampler16k(src_rate=src_rate)
    tracker = NativeAudioTurnTracker(is_speech_fn=lambda frame: float(np.sqrt(np.mean(frame * frame))) > 0.03)

    chunk_bytes = 2048 * 2  # AudioWorklet 2048 Int16 采样 = 4096 字节
    total_16k_bytes = 0
    turns: list[AudioTurn] = []
    barge_in_triggered = False

    for off in range(0, len(raw_48k_pcm), chunk_bytes):
        pcm_16k = resampler.process_pcm16(raw_48k_pcm[off : off + chunk_bytes])
        total_16k_bytes += len(pcm_16k)
        turns.extend(tracker.feed_pcm16(pcm_16k))
        if tracker.should_barge_in:
            barge_in_triggered = True

    print(f"输入 48kHz 音频: {len(full_48k) / src_rate:.2f}s ({len(raw_48k_pcm):,} B)")
    print(f"流式降采样 16kHz: {total_16k_bytes / 2 / SAMPLE_RATE:.2f}s ({total_16k_bytes:,} B)")
    print(f"触发有效插话检测 (>=0.25s): {barge_in_triggered}")
    print(f"自动切出原音段数量: {len(turns)}")
    if turns:
        print(f"首段原音时长（含 0.5s 预卷 + 1.5s 停顿尾）: {turns[0].duration_seconds:.2f}s")
