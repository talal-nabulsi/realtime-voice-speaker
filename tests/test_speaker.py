"""Unit tests for audio synthesis, device commands, and Realtime protocol helpers."""

from __future__ import annotations

import asyncio
import base64
import json

import numpy as np

from speaker.audio import generate_chime, resample_int16
from speaker.config import SpeakerConfig
from speaker.realtime import build_session_update_payload, extract_audio_delta
from speaker.tools import DeviceCommandRouter


def test_chime_generation_and_resampling() -> None:
    wake_pcm = generate_chime("wake", sample_rate=24000)
    sleep_pcm = generate_chime("sleep", sample_rate=24000)
    assert len(wake_pcm) > 0 and len(wake_pcm) % 2 == 0
    assert len(sleep_pcm) > 0 and len(sleep_pcm) % 2 == 0

    samples_16k = np.linspace(-10000, 10000, num=1600, dtype=np.int16)
    samples_24k = resample_int16(samples_16k, 16000, 24000)
    assert samples_24k.dtype == np.int16
    assert samples_24k.shape[0] == 2400


def test_device_command_router() -> None:
    router = DeviceCommandRouter()

    res = asyncio.run(
        router.execute(
            "control_home_device",
            json.dumps({"device": "living room lights", "action": "set_brightness", "value": 45}),
        )
    )
    assert res.output["ok"] is True
    assert router.devices["living room lights"] == {"power": "on", "brightness": 45}
    assert res.should_end_session is False

    end_res = asyncio.run(router.execute("end_conversation", "{}"))
    assert end_res.output["ok"] is True
    assert end_res.should_end_session is True


def test_realtime_session_payload_and_delta_decoding() -> None:
    cfg_ga = SpeakerConfig(api_key="test", model="gpt-realtime", voice="marin")
    router = DeviceCommandRouter()
    ga_payload = build_session_update_payload(cfg_ga, router.tool_schemas())
    assert ga_payload["type"] == "session.update"
    assert ga_payload["session"]["type"] == "realtime"
    assert ga_payload["session"]["audio"]["output"]["voice"] == "marin"

    cfg_preview = SpeakerConfig(api_key="test", model="gpt-4o-realtime-preview", voice="alloy")
    preview_payload = build_session_update_payload(cfg_preview, router.tool_schemas())
    assert preview_payload["session"]["input_audio_format"] == "pcm16"

    raw = b"\x01\x02\x03\x04"
    b64 = base64.b64encode(raw).decode("ascii")
    assert extract_audio_delta({"type": "response.output_audio.delta", "delta": b64}) == raw
    assert extract_audio_delta({"type": "response.audio.delta", "audio": b64}) == raw
    assert extract_audio_delta({"type": "response.done"}) is None
