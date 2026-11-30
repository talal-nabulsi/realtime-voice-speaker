"""Audio I/O utilities: chimes, resampling, and interruptible PCM16 playback."""

from __future__ import annotations

import collections
import threading
import time
from typing import Literal

import numpy as np
import sounddevice as sd


def resample_int16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Lightweight linear resampling for mono int16 PCM arrays."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.int16, copy=False)

    src_len = samples.shape[0]
    dst_len = max(1, int(round(src_len * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=src_len, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    resampled = np.interp(x_new, x_old, samples.astype(np.float32))
    return np.clip(resampled, -32768, 32767).astype(np.int16)


def generate_chime(
    kind: Literal["wake", "sleep", "timer"],
    sample_rate: int = 24000,
    volume: float = 0.25,
) -> bytes:
    """Synthesize a clean smart-speaker chime as mono int16 PCM bytes."""
    if kind == "wake":
        notes = [(523.25, 0.08), (783.99, 0.12)]  # C5 -> G5
    elif kind == "sleep":
        notes = [(659.25, 0.08), (440.00, 0.12)]  # E5 -> A4
    else:
        notes = [(880.0, 0.10), (0.0, 0.06), (880.0, 0.10), (0.0, 0.06), (1046.5, 0.16)]

    segments: list[np.ndarray] = []
    for freq, duration in notes:
        n = int(sample_rate * duration)
        t = np.arange(n, dtype=np.float32) / sample_rate
        if freq <= 0:
            wave = np.zeros(n, dtype=np.float32)
        else:
            wave = np.sin(2.0 * np.pi * freq * t)
            # Soft attack/release envelope to avoid speaker clicks
            fade = min(int(sample_rate * 0.012), n // 2)
            if fade > 0:
                env = np.ones(n, dtype=np.float32)
                env[:fade] = np.linspace(0.0, 1.0, fade)
                env[-fade:] = np.linspace(1.0, 0.0, fade)
                wave *= env
        segments.append(wave * volume)

    audio = np.concatenate(segments)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


def play_chime(kind: Literal["wake", "sleep", "timer"], sample_rate: int = 24000) -> None:
    """Play a short non-blocking chime directly on the default output device."""
    pcm_bytes = generate_chime(kind, sample_rate=sample_rate)
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    try:
        sd.play(samples, samplerate=sample_rate, blocking=False)
    except Exception:
        # Never crash the voice loop if an audio device is temporarily busy.
        pass


class AudioOutputPlayer:
    """Thread-safe streaming PCM16 speaker output with instant barge-in flush."""

    def __init__(self, sample_rate: int = 24000, tail_guard_seconds: float = 0.25) -> None:
        self.sample_rate = sample_rate
        self.tail_guard_seconds = tail_guard_seconds
        self._lock = threading.Lock()
        self._chunks: collections.deque[bytes] = collections.deque()
        self._offset = 0
        self._last_audio_time = 0.0
        self._stream: sd.RawOutputStream | None = None

    def start(self) -> None:
        if self._stream is not None:
            return
        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1200,  # 50ms @ 24kHz
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.clear()

    def enqueue(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        with self._lock:
            self._chunks.append(pcm_bytes)
            self._last_audio_time = time.monotonic()

    def clear(self) -> None:
        """Immediately drop queued audio (used when the user barges in)."""
        with self._lock:
            self._chunks.clear()
            self._offset = 0

    @property
    def is_playing(self) -> bool:
        """True while audio is queued or within the brief echo-tail guard window."""
        with self._lock:
            if self._chunks:
                return True
            return (time.monotonic() - self._last_audio_time) < self.tail_guard_seconds

    def _callback(self, outdata: bytearray, frames: int, _time_info, _status) -> None:
        needed = frames * 2  # int16 = 2 bytes per sample
        written = 0
        with self._lock:
            while written < needed and self._chunks:
                head = self._chunks[0]
                avail = len(head) - self._offset
                take = min(needed - written, avail)
                outdata[written : written + take] = head[self._offset : self._offset + take]
                written += take
                self._offset += take
                self._last_audio_time = time.monotonic()
                if self._offset >= len(head):
                    self._chunks.popleft()
                    self._offset = 0

        if written < needed:
            outdata[written:needed] = b"\x00" * (needed - written)
