"""首尾静音精裁、纯空白硬拦截与句中超长死寂温和压缩（纯 NumPy 参考实现，无宿主耦合）。

为什么原音直传架构必须加这一层？（真实线上血泪踩坑）
1. 原生多模态音频是按秒计费的（约 32 tok/s）：如果开麦干等 35 秒、或按住录语音条说完忘关麦
   空放 20 秒，把这几十秒纯空气直接转成 MP3 发给模型，不仅难听，还白白烧掉大量 Token。
2. 必须同时服务两条链路：
   - 实时免提通话：`NativeAudioTurnTracker` 切出一段完整话语后，先过 `trim_pcm16_silence` 再转 64k MP3；
   - 普通按住录语音条：前端录完经 `POST /voice/trim-clip` 解码为 16kHz PCM 后过同一套精裁再上传。
3. 四大核心保护：
   - **独立离线 VAD 实例隔离**：若接入 Silero VAD ONNX 扫描，必须为离线精裁构造全新实例，
     **绝不复用或污染**实时流式 `TurnTracker` 的 VAD 隐状态；无 ONNX 时自动回落自适应底噪能量扫描。
   - **纯空白/误触硬拦截**：有效发声累计 `< 0.25s` 直接返回空字节（0 发送，绝不让空白音进聊天记录）。
   - **保护轻起音的首尾精裁**：开头保留 `lead_pad_sec`（默认 `1.00s` 稳护轻吸气/轻起音不被砍头，
     若追求更紧凑可调至 `0.25s~0.50s`），结尾保留 `0.30s` 自然余韵，干净切掉长空等和 2.0s 断句尾巴。
   - **句中超长死寂温和压缩**：句中连续 `> 2.5s` 的空白压缩至 `0.80s`，并在拼接缝施加
     `10ms` 线性交叉淡入淡出（crossfade）防咔哒爆音；`< 2.5s` 正常思考停顿、笑声、叹气 100% 保留。

本地运行演示：
    python3 src/silence_trimmer.py
"""
from __future__ import annotations

import io
import wave
from typing import Any, Callable

import numpy as np

SAMPLE_RATE = 16_000
VAD_WINDOW = 512                        # 512 采样 = 32ms @ 16kHz

DEFAULT_MIN_ACTIVE_SEC = 0.25           # 有效发声 < 0.25s 视为纯空白/误触，硬拦截丢弃
DEFAULT_LEAD_PAD_SEC = 1.00             # 开头保留 1.00s 自然过渡（防轻声开口/吸气被砍头；可按需调 0.25~1.00s）
DEFAULT_TAIL_PAD_SEC = 0.30             # 结尾保留 0.30s 自然余韵（自动裁掉 2.0s 断句等待尾巴与忘关麦拖尾）
DEFAULT_PAUSE_COMPRESS_THRESHOLD_SEC = 2.5
DEFAULT_PAUSE_KEEP_SEC = 0.80
DEFAULT_CROSSFADE_MS = 10.0
DEFAULT_TRIM_MIN_LEVEL = 0.016
DEFAULT_TRIM_LOUD_MULT = 3.0
DEFAULT_TRIM_LOUD_MIN_STREAK = 2        # 至少连续 2 帧（64ms）超门限才算发声，过滤单帧咔嗒/被子微蹭


def pcm16_to_float32(pcm_bytes: bytes | bytearray) -> np.ndarray:
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return (np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0).copy()


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    if len(samples) == 0:
        return b""
    return np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


def extract_wav_pcm16(wav_bytes: bytes) -> bytes:
    """用标准库 `wave` 安全提取 PCM16 帧字节。

    避坑：绝不要盲切固定 44 字节（`wav[44:]`）！ffmpeg 输出的 WAV 常带 `LIST/INFO` 元数据块，
    头长大于 44 字节，盲切会把头字节当成音频样本引入开头爆音。
    """
    if not wav_bytes:
        return b""
    if len(wav_bytes) >= 12 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                if wf.getsampwidth() == 2:
                    return wf.readframes(wf.getnframes())
        except (wave.Error, EOFError):
            pass
    if len(wav_bytes) >= 44 and wav_bytes[:4] == b"RIFF":
        raw = wav_bytes[44:]
        return raw[: len(raw) - (len(raw) % 2)]
    return wav_bytes[: len(wav_bytes) - (len(wav_bytes) % 2)]


def _compute_energy_active_flags(
    rms_arr: np.ndarray,
    *,
    min_level: float,
    loud_mult: float,
    loud_min_streak: int,
) -> np.ndarray:
    """自适应 20 分位底噪能量扫描，带「整段平稳高能量防误杀」与连续帧去毛刺。"""
    n_frames = len(rms_arr)
    if n_frames == 0:
        return np.zeros(0, dtype=bool)
    p20 = float(np.percentile(rms_arr, 20))
    p80 = float(np.percentile(rms_arr, 80))
    # 若整段几乎全是连续响亮发声（无明显静音低谷），防止把人声本身误当底噪抬高门限
    if p20 > min_level * 2.0 and (p80 / max(p20, 1e-6)) < 2.0:
        floor = min_level
    else:
        floor = p20
    thresh = max(min_level, loud_mult * floor)
    raw_loud = rms_arr > thresh
    active = np.zeros(n_frames, dtype=bool)
    streak = 0
    for idx in range(n_frames):
        if raw_loud[idx]:
            streak += 1
            if streak >= loud_min_streak:
                start = max(0, idx - loud_min_streak + 1)
                active[start : idx + 1] = True
        else:
            streak = 0
    return active


def _crossfade_join(left: np.ndarray, right: np.ndarray, fade_samples: int) -> np.ndarray:
    """10ms 线性交叉淡入淡出拼接两段波形，彻底消除压缩句中停顿时的接缝爆音。"""
    if len(left) == 0:
        return right
    if len(right) == 0:
        return left
    n = min(fade_samples, len(left) // 2, len(right) // 2)
    if n <= 1:
        return np.concatenate([left, right])
    alpha = np.linspace(0.0, 1.0, n, dtype=np.float32)
    seam = left[-n:] * (1.0 - alpha) + right[:n] * alpha
    return np.concatenate([left[:-n], seam, right[n:]])


def trim_pcm16_silence(
    pcm_16k: bytes | bytearray,
    *,
    sample_rate: int = SAMPLE_RATE,
    fresh_speech_scan_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
    min_active_sec: float = DEFAULT_MIN_ACTIVE_SEC,
    lead_pad_sec: float = DEFAULT_LEAD_PAD_SEC,
    tail_pad_sec: float = DEFAULT_TAIL_PAD_SEC,
    pause_compress_threshold_sec: float = DEFAULT_PAUSE_COMPRESS_THRESHOLD_SEC,
    pause_keep_sec: float = DEFAULT_PAUSE_KEEP_SEC,
    crossfade_ms: float = DEFAULT_CROSSFADE_MS,
    min_level: float = DEFAULT_TRIM_MIN_LEVEL,
    loud_mult: float = DEFAULT_TRIM_LOUD_MULT,
    loud_min_streak: int = DEFAULT_TRIM_LOUD_MIN_STREAK,
) -> tuple[bytes, dict[str, Any]]:
    """对 16kHz 单声道 PCM16 执行首尾静音精裁、空包拦截与句中超长死寂压缩。

    Args:
        fresh_speech_scan_fn: 可选的离线 Silero VAD 扫描钩子，接收 `(samples, n_frames)` 返回
            `bool[n_frames]`。**重要：内部必须新建独立 VAD 实例，严禁复用流式会话的 VAD 实例！**
    """
    sr = int(sample_rate)
    samples = pcm16_to_float32(pcm_16k)
    orig_sec = len(samples) / float(sr) if sr > 0 else 0.0
    n_frames = len(samples) // VAD_WINDOW

    if sr <= 0 or n_frames == 0:
        return b"", {
            "empty": True,
            "original_seconds": round(orig_sec, 3),
            "trimmed_seconds": 0.0,
            "active_seconds": 0.0,
            "lead_trimmed_seconds": 0.0,
            "tail_trimmed_seconds": 0.0,
            "compressed_pauses": 0,
            "used_external_vad": False,
        }

    framed = samples[: n_frames * VAD_WINDOW].reshape(n_frames, VAD_WINDOW)
    rms_arr = np.sqrt(np.mean(framed * framed, axis=1))
    energy_active = _compute_energy_active_flags(
        rms_arr,
        min_level=float(min_level),
        loud_mult=float(loud_mult),
        loud_min_streak=max(1, int(loud_min_streak)),
    )

    used_external_vad = False
    if fresh_speech_scan_fn is not None:
        speech_flags = np.asarray(fresh_speech_scan_fn(samples, n_frames), dtype=bool)
        if len(speech_flags) == n_frames:
            used_external_vad = True
            active = speech_flags | energy_active
        else:
            speech_flags = np.zeros(n_frames, dtype=bool)
            active = energy_active
    else:
        speech_flags = np.zeros(n_frames, dtype=bool)
        active = energy_active

    active_count = int(np.count_nonzero(active))
    active_sec = active_count * VAD_WINDOW / float(sr)
    if active_count == 0 or active_sec < float(min_active_sec):
        return b"", {
            "empty": True,
            "original_seconds": round(orig_sec, 3),
            "trimmed_seconds": 0.0,
            "active_seconds": round(active_sec, 3),
            "lead_trimmed_seconds": 0.0,
            "tail_trimmed_seconds": 0.0,
            "compressed_pauses": 0,
            "used_external_vad": used_external_vad,
        }

    active_indices = np.flatnonzero(active)
    first_idx = int(active_indices[0])
    last_idx = int(active_indices[-1])

    lead_samples = max(0, int(round(float(lead_pad_sec) * sr)))
    tail_samples = max(0, int(round(float(tail_pad_sec) * sr)))
    head_sample = max(0, first_idx * VAD_WINDOW - lead_samples)
    tail_sample = min(len(samples), (last_idx + 1) * VAD_WINDOW + tail_samples)

    # 扫描句中 > pause_compress_threshold_sec 的超长死寂段并温和压缩至 pause_keep_sec
    compress_frames = int(round(float(pause_compress_threshold_sec) * sr / VAD_WINDOW))
    keep_half_samples = max(0, int(round(float(pause_keep_sec) * sr * 0.5)))
    fade_samples = max(0, int(round(float(crossfade_ms) * sr / 1000.0)))

    pieces: list[np.ndarray] = []
    compressed_pauses = 0
    cursor = head_sample
    pos = first_idx + 1
    while pos <= last_idx:
        if active[pos]:
            pos += 1
            continue
        gap_start = pos
        while pos <= last_idx and not active[pos]:
            pos += 1
        gap_end = pos
        if (gap_end - gap_start) > compress_frames and keep_half_samples > 0:
            left_end = min(len(samples), gap_start * VAD_WINDOW + keep_half_samples + fade_samples // 2)
            right_start = max(left_end, gap_end * VAD_WINDOW - keep_half_samples - fade_samples // 2)
            if right_start > left_end:
                pieces.append(samples[cursor:left_end])
                cursor = right_start
                compressed_pauses += 1

    pieces.append(samples[cursor:tail_sample])
    out_samples = pieces[0]
    for nxt in pieces[1:]:
        out_samples = _crossfade_join(out_samples, nxt, fade_samples)

    trimmed_bytes = float32_to_pcm16(out_samples)
    trimmed_sec = len(out_samples) / float(sr)
    return trimmed_bytes, {
        "empty": False,
        "original_seconds": round(orig_sec, 3),
        "trimmed_seconds": round(trimmed_sec, 3),
        "active_seconds": round(active_sec, 3),
        "lead_trimmed_seconds": round(head_sample / float(sr), 3),
        "tail_trimmed_seconds": round((len(samples) - tail_sample) / float(sr), 3),
        "compressed_pauses": compressed_pauses,
        "used_external_vad": used_external_vad,
    }


def _tone(rng: np.random.Generator, sec: float, freq: float = 280.0, amp: float = 0.16) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * sec), dtype=np.float32) / SAMPLE_RATE
    return (np.sin(2 * np.pi * freq * t) * amp + rng.normal(0, 0.002, len(t))).astype(np.float32)


def _noise(rng: np.random.Generator, sec: float, amp: float = 0.0025) -> np.ndarray:
    return rng.normal(0, amp, int(SAMPLE_RATE * sec)).astype(np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(2027)

    # 场景 1：普通语音条忘关麦（开头空等 15s + 说话 3s + 忘停空放 20s = 38s）
    clip_forgotten = np.concatenate([_noise(rng, 15.0), _tone(rng, 3.0), _noise(rng, 20.0)])
    out1, meta1 = trim_pcm16_silence(float32_to_pcm16(clip_forgotten))
    assert not meta1["empty"] and meta1["trimmed_seconds"] < 5.0, meta1
    print(f"[场景 1 忘关麦语音条] {meta1['original_seconds']:.2f}s -> {meta1['trimmed_seconds']:.2f}s "
          f"(前裁 {meta1['lead_trimmed_seconds']:.2f}s / 后裁 {meta1['tail_trimmed_seconds']:.2f}s)")

    # 场景 2：通话里句中发呆 4.0s (>2.5s 自动压成 0.8s) + 正常思考停顿 1.4s (<2.5s 原样保留)
    clip_pauses = np.concatenate([
        _noise(rng, 3.0),
        _tone(rng, 1.5, 260.0),
        _noise(rng, 1.4),         # 正常思考停顿：原样保留
        _tone(rng, 1.2, 320.0),
        _noise(rng, 4.0),         # 超长死寂 >2.5s：温和压成 0.8s + 10ms crossfade
        _tone(rng, 1.3, 300.0),
        _noise(rng, 2.0),         # 2.0s 断句等待尾巴：自动裁至 0.30s 余韵
    ])
    out2, meta2 = trim_pcm16_silence(float32_to_pcm16(clip_pauses))
    assert not meta2["empty"] and meta2["compressed_pauses"] == 1, meta2
    print(f"[场景 2 句中超长死寂压缩] {meta2['original_seconds']:.2f}s -> {meta2['trimmed_seconds']:.2f}s "
          f"(压缩超长空白段={meta2['compressed_pauses']}，正常 1.4s 停顿完整保留)")

    # 场景 3：纯底噪 / 误触蹭麦 0.10s (<0.25s) -> 硬拦截 0 发送
    clip_blank = np.concatenate([_noise(rng, 4.0), _tone(rng, 0.08, 400.0, 0.08), _noise(rng, 3.0)])
    out3, meta3 = trim_pcm16_silence(float32_to_pcm16(clip_blank))
    assert meta3["empty"] and out3 == b"", meta3
    print(f"[场景 3 纯空白/误触硬拦截] 原长 {meta3['original_seconds']:.2f}s -> empty={meta3['empty']} "
          f"(active={meta3['active_seconds']:.3f}s < {DEFAULT_MIN_ACTIVE_SEC}s，直接丢弃 0 发送)")
