"""Configuration for the wake-word to OpenAI Realtime voice speaker."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class SpeakerConfig:
    api_key: str
    model: str = "gpt-realtime"
    voice: str = "marin"
    wakeword_model: str = "hey_jarvis"
    wakeword_threshold: float = 0.5
    use_wakeword: bool = True
    # Echo guard mutes mic uplink while speaker is actively playing audio.
    # Disable (--duplex) when wearing headphones for instant barge-in.
    echo_guard: bool = True
    idle_timeout_seconds: float = 20.0
    # Sample rates
    wakeword_sample_rate: int = 16000
    realtime_sample_rate: int = 24000
    # Chunk durations
    wakeword_frame_samples: int = 1280  # 80ms @ 16kHz (openWakeWord native frame)
    realtime_chunk_samples: int = 1200  # 50ms @ 24kHz
    preroll_seconds: float = 0.5
    system_instructions: str = (
        "You are a concise, natural-sounding smart home voice assistant running on a "
        "consumer speaker. Keep responses brief and conversational (1-3 sentences) "
        "unless the user asks for depth. When the user asks to control lights, "
        "thermostat, timers, or end the conversation, call the appropriate device "
        "tool immediately and confirm briefly."
    )

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        voice: str | None = None,
        wakeword_model: str | None = None,
        wakeword_threshold: float = 0.5,
        use_wakeword: bool = True,
        echo_guard: bool = True,
        idle_timeout_seconds: float = 20.0,
    ) -> "SpeakerConfig":
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model=model or os.getenv("REALTIME_MODEL", "gpt-realtime"),
            voice=voice or os.getenv("REALTIME_VOICE", "marin"),
            wakeword_model=wakeword_model or os.getenv("WAKEWORD_MODEL", "hey_jarvis"),
            wakeword_threshold=wakeword_threshold,
            use_wakeword=use_wakeword,
            echo_guard=echo_guard,
            idle_timeout_seconds=idle_timeout_seconds,
        )
