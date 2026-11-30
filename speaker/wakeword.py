"""Local offline wake-word detector (openWakeWord) with keyboard fallback."""

from __future__ import annotations

import asyncio
import collections
import queue
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from speaker.config import SpeakerConfig


@dataclass
class WakeEvent:
    trigger: str
    score: float
    preroll_pcm16_16k: bytes


class WakeWordListener:
    """Listens locally at 16kHz with zero cloud cost until the wake word fires."""

    def __init__(self, config: SpeakerConfig) -> None:
        self.config = config
        self._oww_model = None
        self._active_engine = "keyboard"
        self._init_engine()

    @property
    def engine_name(self) -> str:
        return self._active_engine

    def _init_engine(self) -> None:
        if not self.config.use_wakeword:
            return
        try:
            import openwakeword
            from openwakeword.model import Model

            openwakeword.utils.download_models([self.config.wakeword_model])
            self._oww_model = Model(
                wakeword_models=[self.config.wakeword_model],
                inference_framework="onnx",
            )
            self._active_engine = f"openWakeWord ({self.config.wakeword_model})"
        except Exception as exc:
            print(
                f"[wakeword] Could not load openWakeWord ({exc}). "
                "Falling back to keyboard trigger (press Enter to wake)."
            )
            self._oww_model = None
            self._active_engine = "keyboard"

    async def wait_for_wake(self) -> WakeEvent:
        """Block asynchronously until either the local wake word or Enter triggers."""
        if self._oww_model is None:
            return await self._wait_for_keyboard()
        return await asyncio.to_thread(self._listen_openwakeword_blocking)

    async def _wait_for_keyboard(self) -> WakeEvent:
        print("\n[SLEEPING] Press Enter to wake the speaker (Ctrl+C to quit)...")
        await asyncio.to_thread(input)
        return WakeEvent(trigger="keyboard", score=1.0, preroll_pcm16_16k=b"")

    def _listen_openwakeword_blocking(self) -> WakeEvent:
        assert self._oww_model is not None
        self._oww_model.reset()

        frame_samples = self.config.wakeword_frame_samples
        sample_rate = self.config.wakeword_sample_rate
        preroll_frames = max(
            1, int((self.config.preroll_seconds * sample_rate) / frame_samples)
        )
        preroll: collections.deque[bytes] = collections.deque(maxlen=preroll_frames)
        audio_q: queue.Queue[bytes] = queue.Queue(maxsize=32)

        def _callback(indata: bytes, _frames: int, _time_info, _status) -> None:
            raw = bytes(indata)
            try:
                audio_q.put_nowait(raw)
            except queue.Full:
                pass

        print(
            f"\n[SLEEPING] Listening locally for '{self.config.wakeword_model}' "
            f"(threshold={self.config.wakeword_threshold:.2f}, Ctrl+C to quit)..."
        )

        with sd.RawInputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=frame_samples,
            callback=_callback,
        ):
            while True:
                raw = audio_q.get()
                preroll.append(raw)
                pcm = np.frombuffer(raw, dtype=np.int16)
                predictions = self._oww_model.predict(pcm)
                for model_name, score in predictions.items():
                    if float(score) >= self.config.wakeword_threshold:
                        return WakeEvent(
                            trigger=model_name,
                            score=float(score),
                            preroll_pcm16_16k=b"".join(preroll),
                        )
