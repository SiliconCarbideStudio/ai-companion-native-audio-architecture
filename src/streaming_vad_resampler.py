"""因果流式抗混叠重采样（48kHz/44.1kHz -> 16kHz）+ 防底噪无限续命实时断句状态机（纯 NumPy 参考实现）。

解决的 4 个真机必踩大坑：
1. iPhone Safari 48kHz/44.1kHz 实时上行 PCM 变声与爆音：
   - 浏览器 AudioContext 实际采样率通常是 48000Hz 或 44100Hz（绝不能假定 16000Hz，否则直接 3x 慢放变声）。
   - 如果每个 WebSocket 小包独立做重采样，块边界会产生咔哒爆音和累计相位漂移。
   - `StreamingResampler16k` 在块间保留 31 阶 Hamming 窗 windowed-sinc FIR 因果历史（overlap-save）
     和连续小数相位 `_phase`，彻底消灭分块接缝噪声。
2. 废除裸 `pcm_buffer` & 前端抢跑定时器（根治“开头几十秒空白全发出去”）：
   - 严禁在后端另养一个开麦即无脑攒空气的裸 `pcm_buffer`，也严禁前端再写 `1.1s` 抢跑 `commit` 定时器；
   - 统一由 `NativeAudioTurnTracker` 单源管理：未开口时永远只保留 `1.2s` 环形预卷（PRE_ROLL），
     哪怕开麦干等半小时也 0 秒多余空气混入，且完整护住轻声开口第一个字、吸气与轻笑。
3. 解决“说完话被呼吸/被子摩擦无限续命卡住不断句”：
   - 普通非人声响动需连续 `>= 2` 帧（64ms）超底噪 `3.0x` 且 `> 0.016`，过滤单帧咔嗒/被子微蹭；
   - 明显笑声/叹气走强能量档（连续 `>= 3` 帧超 `4.5x` 底噪且 `> 0.035`）可正常续写；
   - 轻度非人声响动最多把收尾延后到最近真实人声后 `3.5s`（`MAX_NON_SPEECH_TAIL_SEC`），
     说完自然停顿 `2.0s` 干脆自动断句，切出后再送 `src/silence_trimmer.py` 做首尾精裁。
4. 防误打断（Barge-in）& 优雅关麦判断：
   - 连续人声 >= 0.25s 才置位 `should_barge_in`，避免一声轻咳或桌响误掐断 AI 播音；
   - 累计 `turn_speech_seconds` 供“关麦前若已说出 >= 0.35s 人声，优雅 flush 完最后一句再锁麦”。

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
VAD_WINDOW = 512                 # Silero VAD v5 标准单窗：512 采样 = 32ms @ 16kHz
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 192_000
DEFAULT_END_SILENCE = 2.0        # 说完自然停顿满 2.0s 自动断句（不抢断思考间隙）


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
        """静音门控、关麦锁麦或重连后调用，清零滤波器历史防止旧音频尾音串进新句子。"""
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
    """切分完成的一整段原音话语（16kHz float32），交 `trim_pcm16_silence` 精裁后转 64k MP3。"""

    samples: np.ndarray
    end_sample: int

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / float(SAMPLE_RATE)

    def to_pcm16(self) -> bytes:
        return float32_to_pcm16(self.samples)


class NativeAudioTurnTracker:
    """实时原音通话切句状态机：1.2s 预卷 + 2.0s 自动断句 + 分级防底噪无限续命。"""

    LOUD_RATIO = 3.0             # 普通非人声响动门限：近 5s 20 分位底噪 3.0 倍
    MIN_LEVEL = 0.016            # 极安静房间防呼吸/翻身误触下限
    LOUD_MIN_STREAK = 2          # 至少连续 2 帧（64ms）过门限，过滤单帧咔嗒/被子微蹭
    STRONG_LEVEL = 0.035         # 明显笑声/大叹气等强非人声下限
    STRONG_LOUD = 4.5            # 强非人声需超过底噪 4.5 倍
    STRONG_MIN_STREAK = 3        # 强非人声需连续 3 帧（96ms）
    MAX_NON_SPEECH_TAIL_SEC = 3.5  # 轻度非人声响动最多在最后一句真话后续命 3.5s，绝不无限吊死
    PRE_ROLL = 1.2               # 开口前保留 1.2s 环形缓冲，不切掉轻起音第一个字与吸气
    MIN_ACTIVE = 0.3             # 有效发声累计 < 0.3s（如单下敲桌）不单独提交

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
        self.turn_speech_windows = 0
        self.loud_streak = 0
        self.strong_streak = 0
        self.last_active_s = 0.0
        self.last_speech_s = 0.0

    def reset(self) -> None:
        self.cur = None
        self.active_windows = 0
        self.speech_windows = 0
        self.turn_speech_windows = 0
        self.loud_streak = 0
        self.strong_streak = 0
        self.ring.clear()
        self.rest = np.zeros(0, dtype=np.float32)
        self.n = 0
        self.last_active_s = 0.0
        self.last_speech_s = 0.0

    @property
    def in_turn(self) -> bool:
        return self.cur is not None

    @property
    def turn_speech_seconds(self) -> float:
        return self.turn_speech_windows * VAD_WINDOW / float(SAMPLE_RATE)

    @property
    def should_barge_in(self) -> bool:
        """仅连续人声 >= 0.25s 才判定为真实插话，避免环境短响误停 AI 播音。"""
        return self.cur is not None and (self.speech_windows * VAD_WINDOW >= 0.25 * SAMPLE_RATE)

    def _window_classify(self, frame: np.ndarray) -> tuple[bool, bool, bool]:
        """返回 `(active, speech, strong_non_speech)` 三态分类。"""
        level = float(np.sqrt(np.mean(frame * frame)))
        self.levels.append(level)
        ready = len(self.levels) >= 16
        floor = float(np.percentile(self.levels, 20)) if ready else self.MIN_LEVEL

        raw_loud = ready and level > max(self.MIN_LEVEL, self.LOUD_RATIO * floor)
        self.loud_streak = (self.loud_streak + 1) if raw_loud else 0
        loud_valid = self.loud_streak >= self.LOUD_MIN_STREAK

        raw_strong = ready and level > max(self.STRONG_LEVEL, self.STRONG_LOUD * floor)
        self.strong_streak = (self.strong_streak + 1) if raw_strong else 0
        strong_valid = self.strong_streak >= self.STRONG_MIN_STREAK

        speech = bool(self.is_speech_fn(frame))
        self.speech_windows = (self.speech_windows + 1) if speech else 0
        return (speech or loud_valid or strong_valid), speech, strong_valid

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
            active, speech, strong = self._window_classify(w)

            if self.cur is None:
                if not active:
                    self.ring.append(w)
                    continue
                self.cur = [*self.ring, w]
                self.ring.clear()
                self.active_windows = 1
                self.turn_speech_windows = 1 if (speech or strong) else 0
                self.last_active_s = t
                self.last_speech_s = t
                continue

            self.cur.append(w)
            if speech or strong:
                self.last_speech_s = t
                self.last_active_s = t
                self.active_windows += 1
                self.turn_speech_windows += 1
            elif active:
                # 轻度非人声（轻微呼吸/被子摩擦）最多把收尾延后到真话后 MAX_NON_SPEECH_TAIL_SEC，绝不无限续命
                self.active_windows += 1
                if (t - self.last_speech_s) <= self.MAX_NON_SPEECH_TAIL_SEC:
                    self.last_active_s = t

            dur_s = len(self.cur) * VAD_WINDOW / float(SAMPLE_RATE)
            if dur_s >= self.longest or (t - self.last_active_s) >= self.end_silence:
                if (self.active_windows * VAD_WINDOW / float(SAMPLE_RATE)) >= self.MIN_ACTIVE:
                    finished.append(AudioTurn(samples=np.concatenate(self.cur), end_sample=self.n))
                self.cur = None
                self.active_windows = 0
                self.turn_speech_windows = 0
        return finished

    def flush(self) -> AudioTurn | None:
        """用户手动点发送、挂断或优雅关麦时，提交尚未等满 2.0s 静音尾的当前原音段（绝不把空等空气推出去）。"""
        if not self.cur:
            return None
        if (self.active_windows * VAD_WINDOW / float(SAMPLE_RATE)) < self.MIN_ACTIVE:
            self.cur = None
            self.active_windows = 0
            self.turn_speech_windows = 0
            return None
        turn = AudioTurn(samples=np.concatenate(self.cur), end_sample=self.n)
        self.cur = None
        self.active_windows = 0
        self.turn_speech_windows = 0
        return turn


if __name__ == "__main__":
    # 场景 A：模拟 iPhone Safari 48kHz AudioWorklet（2048 采样/包）
    # 开麦后干等 10.0s 纯空气 -> 说话 2.0s -> 停顿 2.2s（无裸 pcm_buffer，10s 空白绝不混入！）
    src_rate = 48_000
    rng = np.random.default_rng(2027)
    t_speech = np.arange(int(src_rate * 2.0)) / src_rate
    full_48k = np.concatenate([
        rng.normal(0, 0.002, int(src_rate * 10.0)),      # 10s 开麦干等
        np.sin(2 * np.pi * 300 * t_speech) * 0.16,       # 2.0s 说话
        rng.normal(0, 0.002, int(src_rate * 2.2)),       # 2.2s 停顿（满 2.0s 自动切句）
    ]).astype(np.float32)
    raw_48k_pcm = float32_to_pcm16(full_48k)

    resampler = StreamingResampler16k(src_rate=src_rate)
    tracker = NativeAudioTurnTracker(is_speech_fn=lambda frame: float(np.sqrt(np.mean(frame * frame))) > 0.04)

    chunk_bytes = 2048 * 2
    total_16k_bytes = 0
    turns: list[AudioTurn] = []
    barge_in_triggered = False

    for off in range(0, len(raw_48k_pcm), chunk_bytes):
        pcm_16k = resampler.process_pcm16(raw_48k_pcm[off : off + chunk_bytes])
        total_16k_bytes += len(pcm_16k)
        turns.extend(tracker.feed_pcm16(pcm_16k))
        if tracker.should_barge_in:
            barge_in_triggered = True

    assert len(turns) == 1, f"expected 1 turn, got {len(turns)}"
    assert turns[0].duration_seconds < 6.0, f"10s pre-silence leaked into turn: {turns[0].duration_seconds:.2f}s"
    print(f"[场景 A · 48kHz 干等 10s + 说话 2.0s + 2.2s 停顿]")
    print(f"  输入 48kHz: {len(full_48k) / src_rate:.2f}s -> 流式降采样 16kHz: {total_16k_bytes / 2 / SAMPLE_RATE:.2f}s")
    print(f"  触发有效插话检测 (>=0.25s): {barge_in_triggered}")
    print(f"  切出原音段（含 1.2s 预卷 + 2.0s 停顿，10s 干等已剥离）: {turns[0].duration_seconds:.2f}s")

    # 场景 B：说完话后每隔 0.5s 有一阵轻微被子摩擦声（RMS ~0.020，低于真话但高于普通底噪）
    # 验证 MAX_NON_SPEECH_TAIL_SEC = 3.5 封顶：绝不会无限吊死不断句！
    tracker_b = NativeAudioTurnTracker(is_speech_fn=lambda frame: float(np.sqrt(np.mean(frame * frame))) > 0.04)
    t_sp = np.arange(int(SAMPLE_RATE * 1.5)) / SAMPLE_RATE
    rustle_burst = rng.normal(0, 0.022, int(SAMPLE_RATE * 0.12)).astype(np.float32)
    quiet_gap = rng.normal(0, 0.002, int(SAMPLE_RATE * 0.5)).astype(np.float32)
    repeated_rustles = np.concatenate([np.concatenate([rustle_burst, quiet_gap]) for _ in range(12)])
    stream_b = np.concatenate([
        rng.normal(0, 0.002, int(SAMPLE_RATE * 1.5)),
        np.sin(2 * np.pi * 280 * t_sp) * 0.16,
        repeated_rustles,
    ]).astype(np.float32)
    turns_b = tracker_b.feed_pcm16(float32_to_pcm16(stream_b))
    assert len(turns_b) >= 1, "continuous light rustles prevented turn end!"
    print(f"[场景 B · 说完后持续轻微翻身/呼吸声防吊死]")
    print(f"  依然干脆自动收尾（首段时长 {turns_b[0].duration_seconds:.2f}s，未陷入无限续命）")
