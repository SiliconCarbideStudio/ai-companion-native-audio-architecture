"""异步 ffmpeg 媒体标准化中枢（原音直传 + 可选短视频参考实现，无宿主耦合）。

为什么原生听觉模型（Gemini / GPT-audio / Qwen-Omni 等）需要这一层？
1. 采集端格式碎片化：iPhone Safari 录出 48kHz audio/mp4、桌面 Chrome 录出 webm/opus、
   实时通话流吐出裸 PCM16；而上游各协议胃口不一（例如 OpenAI `input_audio` 严格只认 mp3/wav，
   发 m4a/webm 会直接 HTTP 400）。
2. 黄金压缩规格（配合 `src/silence_trimmer.py` 首尾静音精裁）：
   - 音频先过 `trim_pcm16_silence` 裁掉首尾长空白并拦截 `<0.25s` 纯空白误触，再统一转
     16kHz 单声道 64 kbps MP3（仅 ~8 KB/s，60 秒才 ~480 KB），完整保留呼吸、叹气、笑声、
     哭腔与微弱环境声，同时 100% 兼容 Gemini / ACP / OpenAI input_audio；
   - 可选短视频统一转 H.264 480p、3 fps、AAC 64k、`-movflags +faststart` MP4（省掉 90%+ 冗余带宽）；
   - 柔护栏降级时可自动从短视频均匀抽取 3~5 帧 JPEG 关键帧 + 提取 16kHz WAV 音轨送本地转写。
3. 生产级生命周期治理：
   - 防呆硬上限（单段音频 <= 120s，短视频 <= 30s / 18 MB），防止上游报超限错；
   - 临时目录强制 `0700` / 文件 `0600`，按 TTL + 磁盘总空间上限自动淘汰，且钉住在途文件防误删；
   - `shutdown()` 并行终止所有活跃 ffmpeg 子进程，确保停机无僵尸进程残留。

本地运行演示：
    python3 src/media_transcoder.py
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import os
import secrets
import shutil
import struct
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 120.0
MAX_VIDEO_SECONDS = 30.0
MAX_VIDEO_BYTES = 18 * 1024 * 1024          # 18 MB
DEFAULT_TMP_TTL_SECONDS = 1800.0            # 临时文件 30 分钟过期
DEFAULT_TMP_MAX_BYTES = 256 * 1024 * 1024   # 临时目录磁盘上限 256 MiB


class MediaLimitError(ValueError):
    """媒体超过防呆时长或体积上限时抛出的结构化错误。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class TranscodedMedia:
    """标准化转码产物。"""

    kind: str               # "audio" | "video"
    mime_type: str
    extension: str
    data: bytes
    duration_seconds: float
    width: int | None = None
    height: int | None = None


def pcm16_to_wav_bytes(pcm_bytes: bytes | bytearray, *, sample_rate: int = SAMPLE_RATE) -> bytes:
    """将小端单声道 PCM16 裸字节封装为标准 WAV。"""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(bytes(pcm_bytes[:usable]))
    return buf.getvalue()


def _safe_ext(input_format: str | None, default: str = "bin") -> str:
    """将 MIME 类型或扩展名安全归一为受控短后缀（防路径注入）。"""
    cleaned = (input_format or "").strip().lower().lstrip(".")
    if not cleaned:
        return default
    if "/" in cleaned:
        mime_map = {
            "audio/mpeg": "mp3",
            "audio/mp3": "mp3",
            "audio/wav": "wav",
            "audio/x-wav": "wav",
            "audio/mp4": "m4a",
            "audio/m4a": "m4a",
            "audio/aac": "aac",
            "audio/webm": "webm",
            "audio/ogg": "ogg",
            "audio/flac": "flac",
            "audio/pcm": "pcm",
            "video/mp4": "mp4",
            "video/webm": "webm",
            "video/quicktime": "mov",
            "video/x-matroska": "mkv",
        }
        cleaned = mime_map.get(cleaned.split(";", 1)[0].strip(), default)
    allowed = {"pcm", "raw", "wav", "mp3", "m4a", "aac", "flac", "webm", "ogg", "opus", "mp4", "mov", "mkv"}
    return cleaned if cleaned in allowed else default


class MediaTranscoder:
    """异步 ffmpeg 封装：标准化音频/短视频 + 关键帧抽帧 + TTL 与磁盘配额清理。"""

    def __init__(
        self,
        *,
        tmp_dir: Path,
        ttl_seconds: float = DEFAULT_TMP_TTL_SECONDS,
        max_disk_bytes: int = DEFAULT_TMP_MAX_BYTES,
        ffmpeg_bin: str | None = None,
        ffprobe_bin: str | None = None,
    ) -> None:
        self.tmp_dir = Path(tmp_dir)
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self.max_disk_bytes = max(1024 * 1024, int(max_disk_bytes))
        self.ffmpeg_bin = ffmpeg_bin or shutil.which("ffmpeg")
        self.ffprobe_bin = ffprobe_bin or shutil.which("ffprobe")
        self._active_procs: set[asyncio.subprocess.Process] = set()
        self._pinned_paths: set[Path] = set()

    @property
    def has_ffmpeg(self) -> bool:
        return bool(self.ffmpeg_bin and self.ffprobe_bin)

    def _ensure_tmp_dir(self) -> Path:
        self.tmp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        return self.tmp_dir

    def _pin(self, p: Path) -> None:
        self._pinned_paths.add(p.resolve())

    def _unpin(self, p: Path) -> None:
        self._pinned_paths.discard(p.resolve())

    def _write_temp(self, data: bytes, suffix: str) -> Path:
        self.cleanup()
        folder = self._ensure_tmp_dir()
        path = folder / f"m_{int(time.time())}_{secrets.token_hex(6)}.{suffix.lstrip('.')}"
        self._pin(path)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
        except BaseException:
            self._unpin(path)
            with contextlib.suppress(OSError):
                path.unlink()
            raise
        return path

    def cleanup(self, *, now: float | None = None, force_all: bool = False) -> dict[str, int]:
        """按 TTL 与磁盘总空间上限自动清理临时目录（自动跳过在途钉住的文件）。"""
        if not self.tmp_dir.exists():
            return {"removed_ttl": 0, "removed_quota": 0, "remaining_bytes": 0}
        cur = time.time() if now is None else float(now)
        removed_ttl = 0
        removed_quota = 0
        survivors: list[tuple[float, int, Path]] = []
        pinned_bytes = 0

        for entry in list(self.tmp_dir.iterdir()):
            if not entry.is_file():
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            if not force_all and entry.resolve() in self._pinned_paths:
                pinned_bytes += st.st_size
                continue
            if force_all or (cur - st.st_mtime) > self.ttl_seconds:
                with contextlib.suppress(OSError):
                    entry.unlink()
                    removed_ttl += 1
            else:
                survivors.append((st.st_mtime, st.st_size, entry))

        total_bytes = pinned_bytes + sum(size for _, size, _ in survivors)
        if total_bytes > self.max_disk_bytes:
            survivors.sort(key=lambda item: item[0])  # 最老的先淘汰
            for _, size, entry in survivors:
                if total_bytes <= self.max_disk_bytes:
                    break
                with contextlib.suppress(OSError):
                    entry.unlink()
                    total_bytes -= size
                    removed_quota += 1
        return {"removed_ttl": removed_ttl, "removed_quota": removed_quota, "remaining_bytes": max(0, total_bytes)}

    async def _terminate_proc(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=0.3)
            return
        except (asyncio.TimeoutError, Exception):
            pass
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(proc.wait(), timeout=0.8)

    async def _run_proc(self, cmd: list[str], *, timeout: float = 60.0) -> tuple[int, bytes, bytes]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_procs.add(proc)
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return int(proc.returncode or 0), stdout, stderr
        except asyncio.TimeoutError:
            await self._terminate_proc(proc)
            raise TimeoutError("ffmpeg 转码超时。")
        except BaseException:
            await self._terminate_proc(proc)
            raise
        finally:
            self._active_procs.discard(proc)

    async def probe(self, path: Path) -> dict[str, Any]:
        """用 ffprobe 读取时长、是否含音/视频轨及分辨率。"""
        if not self.ffprobe_bin:
            return {"duration": 0.0, "has_audio": False, "has_video": False, "width": None, "height": None}
        rc, out, _ = await self._run_proc(
            [
                self.ffprobe_bin, "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", str(path),
            ],
            timeout=15.0,
        )
        if rc != 0 or not out:
            return {"duration": 0.0, "has_audio": False, "has_video": False, "width": None, "height": None}
        meta = json.loads(out.decode("utf-8", "replace"))
        streams = meta.get("streams") or []
        has_audio = any(isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams)
        v_stream = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), None)
        dur_raw = (meta.get("format") or {}).get("duration") or (v_stream.get("duration") if v_stream else 0.0)
        return {
            "duration": max(0.0, float(dur_raw or 0.0)),
            "has_audio": has_audio,
            "has_video": v_stream is not None,
            "width": int(v_stream["width"]) if v_stream and v_stream.get("width") else None,
            "height": int(v_stream["height"]) if v_stream and v_stream.get("height") else None,
        }

    def _stage_input(self, source: bytes, *, input_format: str | None, sample_rate: int = SAMPLE_RATE) -> Path:
        ext = _safe_ext(input_format, default="bin")
        if ext in ("pcm", "raw"):
            return self._write_temp(pcm16_to_wav_bytes(source, sample_rate=sample_rate), "wav")
        return self._write_temp(source, ext)

    async def to_mp3_64k(
        self,
        raw_bytes: bytes,
        *,
        input_format: str = "pcm",
        sample_rate: int = SAMPLE_RATE,
        max_seconds: float = MAX_AUDIO_SECONDS,
    ) -> TranscodedMedia:
        """转码为 16kHz 单声道 64 kbps MP3（黄金直传格式：~8 KB/s，100% 兼容三协议）。"""
        if not self.ffmpeg_bin:
            raise RuntimeError("未检测到 ffmpeg，请先安装系统 ffmpeg（如 apt install ffmpeg / brew install ffmpeg）。")
        in_path = self._stage_input(raw_bytes, input_format=input_format, sample_rate=sample_rate)
        out_path = self._ensure_tmp_dir() / f"aud_{int(time.time())}_{secrets.token_hex(6)}.mp3"
        self._pin(out_path)
        try:
            info = await self.probe(in_path)
            if max_seconds > 0 and info["duration"] > max_seconds + 0.5:
                raise MediaLimitError("audio_too_long", f"单段音频时长 {info['duration']:.1f}s 超过上限 {int(max_seconds)}s。")
            rc, _, err = await self._run_proc(
                [
                    self.ffmpeg_bin, "-y", "-loglevel", "error",
                    "-i", str(in_path), "-vn",
                    "-t", f"{max_seconds:.2f}",
                    "-ac", "1", "-ar", str(SAMPLE_RATE),
                    "-c:a", "libmp3lame", "-b:a", "64k",
                    str(out_path),
                ],
                timeout=60.0,
            )
            if rc != 0 or not out_path.is_file():
                raise RuntimeError(f"ffmpeg 转码 64k MP3 失败：{err.decode('utf-8', 'replace')[:160]}")
            os.chmod(out_path, 0o600)
            out_info = await self.probe(out_path)
            return TranscodedMedia(
                kind="audio",
                mime_type="audio/mpeg",
                extension="mp3",
                data=out_path.read_bytes(),
                duration_seconds=round(out_info["duration"] or info["duration"], 2),
            )
        finally:
            self._unpin(out_path)
            self._unpin(in_path)
            for p in (in_path, out_path):
                with contextlib.suppress(OSError):
                    p.unlink()
            self.cleanup()

    async def to_wav_16k_mono(
        self,
        raw_bytes: bytes,
        *,
        input_format: str = "mp3",
        sample_rate: int = SAMPLE_RATE,
        max_seconds: float = MAX_AUDIO_SECONDS,
    ) -> bytes:
        """标准化为 16kHz 单声道 PCM16 WAV（专供后台本地字幕转写与柔护栏借道转写）。"""
        ext = _safe_ext(input_format, default="bin")
        if ext in ("pcm", "raw") and int(sample_rate) == SAMPLE_RATE:
            dur = (len(raw_bytes) // 2) / float(SAMPLE_RATE)
            if max_seconds > 0 and dur > max_seconds + 0.5:
                raise MediaLimitError("audio_too_long", f"单段音频时长 {dur:.1f}s 超过上限 {int(max_seconds)}s。")
            return pcm16_to_wav_bytes(raw_bytes, sample_rate=SAMPLE_RATE)
        if not self.ffmpeg_bin:
            raise RuntimeError("未检测到 ffmpeg。")
        in_path = self._stage_input(raw_bytes, input_format=input_format, sample_rate=sample_rate)
        out_path = self._ensure_tmp_dir() / f"wav_{secrets.token_hex(6)}.wav"
        self._pin(out_path)
        try:
            info = await self.probe(in_path)
            if max_seconds > 0 and info["duration"] > max_seconds + 0.5:
                raise MediaLimitError("audio_too_long", f"单段音频时长 {info['duration']:.1f}s 超过上限 {int(max_seconds)}s。")
            rc, _, err = await self._run_proc(
                [
                    self.ffmpeg_bin, "-y", "-loglevel", "error",
                    "-i", str(in_path), "-vn", "-t", f"{max_seconds:.2f}",
                    "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16",
                    "-f", "wav", str(out_path),
                ],
                timeout=45.0,
            )
            if rc != 0 or not out_path.is_file():
                raise RuntimeError(f"ffmpeg 转码 16k WAV 失败：{err.decode('utf-8', 'replace')[:160]}")
            return out_path.read_bytes()
        finally:
            self._unpin(out_path)
            self._unpin(in_path)
            for p in (in_path, out_path):
                with contextlib.suppress(OSError):
                    p.unlink()
            self.cleanup()

    async def to_mp4_480p(
        self,
        raw_bytes: bytes,
        *,
        input_format: str = "mp4",
        fps: int = 3,
        max_height: int = 480,
        max_seconds: float = MAX_VIDEO_SECONDS,
        max_bytes: int = MAX_VIDEO_BYTES,
    ) -> TranscodedMedia:
        """可选扩展：短视频转码为 H.264 480p 3fps + AAC 64k + faststart MP4（硬限 30s / 18 MB）。"""
        if not self.ffmpeg_bin:
            raise RuntimeError("未检测到 ffmpeg。")
        in_path = self._stage_input(raw_bytes, input_format=input_format)
        out_path = self._ensure_tmp_dir() / f"vid_{int(time.time())}_{secrets.token_hex(6)}.mp4"
        self._pin(out_path)
        clamped_fps = max(1, min(10, int(fps)))
        clamped_h = max(240, min(720, int(max_height)))
        try:
            info = await self.probe(in_path)
            if info["duration"] > max_seconds + 0.5:
                raise MediaLimitError("video_too_long", f"短视频时长 {info['duration']:.1f}s 超过上限 {int(max_seconds)}s。")
            cmd = [
                self.ffmpeg_bin, "-y", "-loglevel", "error",
                "-i", str(in_path), "-t", f"{max_seconds:.2f}",
                "-vf", f"scale=-2:min({clamped_h}\\,ih)",
                "-r", str(clamped_fps),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            ]
            if info["has_audio"]:
                cmd.extend(["-c:a", "aac", "-b:a", "64k", "-ac", "1", "-ar", str(SAMPLE_RATE)])
            else:
                cmd.append("-an")
            cmd.append(str(out_path))
            rc, _, err = await self._run_proc(cmd, timeout=90.0)
            if rc != 0 or not out_path.is_file():
                raise RuntimeError(f"ffmpeg 转码 480p MP4 失败：{err.decode('utf-8', 'replace')[:160]}")
            os.chmod(out_path, 0o600)
            size = out_path.stat().st_size
            if size > max_bytes:
                raise MediaLimitError("video_too_large", f"短视频转码后体积 {size} 字节超过上限 {max_bytes} 字节。")
            out_info = await self.probe(out_path)
            return TranscodedMedia(
                kind="video",
                mime_type="video/mp4",
                extension="mp4",
                data=out_path.read_bytes(),
                duration_seconds=round(out_info["duration"] or info["duration"], 2),
                width=out_info["width"],
                height=out_info["height"],
            )
        finally:
            self._unpin(out_path)
            self._unpin(in_path)
            for p in (in_path, out_path):
                with contextlib.suppress(OSError):
                    p.unlink()
            self.cleanup()

    async def extract_keyframes_jpeg(
        self,
        raw_bytes: bytes,
        *,
        count: int = 4,
        max_height: int = 480,
        input_format: str = "mp4",
    ) -> list[bytes]:
        """柔护栏降级辅助：从短视频均匀抽取 3~5 帧 JPEG 关键帧，喂给不支持视频但能看图的模型。"""
        if not self.ffmpeg_bin:
            raise RuntimeError("未检测到 ffmpeg。")
        target = max(3, min(5, int(count)))
        in_path = self._stage_input(raw_bytes, input_format=input_format)
        frames: list[bytes] = []
        try:
            info = await self.probe(in_path)
            duration = max(0.1, float(info["duration"] or 1.0))
            for i in range(target):
                ts = round(duration * (i + 0.5) / target, 3)
                out_path = self._ensure_tmp_dir() / f"kf_{secrets.token_hex(6)}.jpg"
                self._pin(out_path)
                try:
                    rc, _, _ = await self._run_proc(
                        [
                            self.ffmpeg_bin, "-y", "-loglevel", "error",
                            "-ss", f"{min(ts, max(0.0, duration - 0.05)):.3f}",
                            "-i", str(in_path), "-frames:v", "1",
                            "-vf", f"scale=-2:min({int(max_height)}\\,ih)",
                            "-q:v", "4", str(out_path),
                        ],
                        timeout=20.0,
                    )
                    if rc == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                        frames.append(out_path.read_bytes())
                finally:
                    self._unpin(out_path)
                    with contextlib.suppress(OSError):
                        out_path.unlink()
            return frames
        finally:
            self._unpin(in_path)
            with contextlib.suppress(OSError):
                in_path.unlink()
            self.cleanup()

    async def shutdown(self) -> None:
        """优雅停机：并行回收所有活跃 ffmpeg 进程并清理临时目录。"""
        procs = list(self._active_procs)
        self._active_procs.clear()
        if procs:
            await asyncio.gather(*(self._terminate_proc(p) for p in procs), return_exceptions=True)
        self._pinned_paths.clear()
        self.cleanup(force_all=True)


async def _demo() -> None:
    # 生成一段 2.0 秒 440Hz 正弦波模拟 16kHz PCM16 录音
    num_samples = SAMPLE_RATE * 2
    pcm = bytearray()
    for i in range(num_samples):
        val = int(math.sin(2.0 * math.pi * 440.0 * i / SAMPLE_RATE) * 12000)
        pcm.extend(struct.pack("<h", val))

    with tempfile.TemporaryDirectory(prefix="native_audio_demo_") as tmp:
        transcoder = MediaTranscoder(tmp_dir=Path(tmp))
        print(f"ffmpeg 就绪状态: {transcoder.has_ffmpeg}")
        if transcoder.has_ffmpeg:
            mp3 = await transcoder.to_mp3_64k(bytes(pcm), input_format="pcm", sample_rate=SAMPLE_RATE)
            ratio = len(pcm) / max(1, len(mp3.data))
            print(
                f"原始 PCM16: {len(pcm):,} B -> 64k MP3: {len(mp3.data):,} B "
                f"(压缩比 {ratio:.1f}x, 时长 {mp3.duration_seconds}s, MIME={mp3.mime_type})"
            )
            wav_back = await transcoder.to_wav_16k_mono(mp3.data, input_format="mp3")
            print(f"MP3 解回 16k WAV 供后台字幕: {len(wav_back):,} B")
        else:
            print("未检测到系统 ffmpeg，跳过真转码（仅演示 WAV 封装与防呆上限）。")
            wav_bytes = pcm16_to_wav_bytes(bytes(pcm), sample_rate=SAMPLE_RATE)
            print(f"PCM16 封装为标准 16k WAV: {len(wav_bytes):,} B")

        # 验证防呆时长硬上限
        try:
            await transcoder.to_wav_16k_mono(b"\x00\x00" * (SAMPLE_RATE * 125), input_format="pcm", max_seconds=120.0)
        except MediaLimitError as err:
            print(f"防呆上限拦截生效: [{err.code}] {err.message}")
        await transcoder.shutdown()


if __name__ == "__main__":
    asyncio.run(_demo())
