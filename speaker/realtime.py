"""Async OpenAI Realtime API WebSocket session with barge-in and idle timeout."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any

import sounddevice as sd
import websockets

from speaker.audio import AudioOutputPlayer
from speaker.config import SpeakerConfig
from speaker.tools import DeviceCommandRouter


def build_session_update_payload(
    config: SpeakerConfig,
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    """Construct the session.update payload for GA `gpt-realtime` or preview models."""
    is_legacy_preview = "preview" in config.model
    if is_legacy_preview:
        return {
            "type": "session.update",
            "session": {
                "modalities": ["audio", "text"],
                "instructions": config.system_instructions,
                "voice": config.voice,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 550,
                },
                "tools": tools,
                "tool_choice": "auto",
            },
        }

    return {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "model": config.model,
            "output_modalities": ["audio"],
            "instructions": config.system_instructions,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": config.realtime_sample_rate},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.5,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 550,
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": config.realtime_sample_rate},
                    "voice": config.voice,
                },
            },
            "tools": tools,
            "tool_choice": "auto",
        },
    }


def extract_audio_delta(event: dict[str, Any]) -> bytes | None:
    """Decode base64 PCM audio from either GA or legacy Realtime delta events."""
    event_type = event.get("type")
    if event_type in ("response.output_audio.delta", "response.audio.delta"):
        delta = event.get("delta") or event.get("audio")
        if delta:
            return base64.b64decode(delta)
    return None


class RealtimeVoiceSession:
    """Manages one active wake-to-sleep conversation over the OpenAI Realtime API."""

    def __init__(
        self,
        config: SpeakerConfig,
        router: DeviceCommandRouter,
    ) -> None:
        self.config = config
        self.router = router
        self.player = AudioOutputPlayer(sample_rate=config.realtime_sample_rate)
        self._last_activity = time.monotonic()
        self._close_after_response = False

    def _touch(self) -> None:
        self._last_activity = time.monotonic()

    async def run(self) -> str:
        """Connect, stream audio bidirectionally, and return the exit reason."""
        if not self.config.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it or add it to a .env file."
            )

        url = f"wss://api.openai.com/v1/realtime?model={self.config.model}"
        headers = {"Authorization": f"Bearer {self.config.api_key}"}
        if "preview" in self.config.model:
            headers["OpenAI-Beta"] = "realtime=v1"

        self._touch()
        self._close_after_response = False
        self.player.start()
        stop_event = asyncio.Event()
        exit_reason = "completed"

        print(f"[ACTIVE] Connecting to OpenAI Realtime ({self.config.model})...")
        try:
            async with websockets.connect(
                url,
                additional_headers=headers,
                max_size=None,
            ) as ws:
                await ws.send(
                    json.dumps(
                        build_session_update_payload(
                            self.config, self.router.tool_schemas()
                        )
                    )
                )
                print(
                    "[ACTIVE] Listening! Speak naturally "
                    f"(echo_guard={'on' if self.config.echo_guard else 'off'}, "
                    f"idle_timeout={int(self.config.idle_timeout_seconds)}s)."
                )

                async def _send_mic_loop() -> None:
                    loop = asyncio.get_running_loop()
                    mic_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=40)

                    def _mic_cb(indata: bytes, _frames: int, _time_info, _status) -> None:
                        raw = bytes(indata)
                        loop.call_soon_threadsafe(_enqueue_drop_oldest, mic_q, raw)

                    with sd.RawInputStream(
                        samplerate=self.config.realtime_sample_rate,
                        channels=1,
                        dtype="int16",
                        blocksize=self.config.realtime_chunk_samples,
                        callback=_mic_cb,
                    ):
                        while not stop_event.is_set():
                            try:
                                chunk = await asyncio.wait_for(mic_q.get(), timeout=0.2)
                            except asyncio.TimeoutError:
                                continue

                            # Echo guard prevents laptop/desktop speaker audio from
                            # feeding back into the mic and causing self-interruptions.
                            if self.config.echo_guard and self.player.is_playing:
                                continue

                            payload = {
                                "type": "input_audio_buffer.append",
                                "audio": base64.b64encode(chunk).decode("ascii"),
                            }
                            await ws.send(json.dumps(payload))

                async def _recv_server_loop() -> None:
                    nonlocal exit_reason
                    transcript_open = False
                    async for raw_msg in ws:
                        if stop_event.is_set():
                            break
                        event = json.loads(raw_msg)
                        etype = event.get("type", "")

                        audio_bytes = extract_audio_delta(event)
                        if audio_bytes is not None:
                            self._touch()
                            self.player.enqueue(audio_bytes)
                            continue

                        if etype == "input_audio_buffer.speech_started":
                            self._touch()
                            # Instant barge-in: drop buffered assistant speech
                            self.player.clear()
                            if transcript_open:
                                print()
                                transcript_open = False
                            print("[user] (speaking...)")

                        elif etype in (
                            "response.output_audio_transcript.delta",
                            "response.audio_transcript.delta",
                        ):
                            delta = event.get("delta", "")
                            if delta:
                                if not transcript_open:
                                    print("[assistant] ", end="", flush=True)
                                    transcript_open = True
                                print(delta, end="", flush=True)

                        elif etype in (
                            "response.output_audio_transcript.done",
                            "response.audio_transcript.done",
                        ):
                            if transcript_open:
                                print()
                                transcript_open = False

                        elif etype == "response.function_call_arguments.done":
                            self._touch()
                            call_id = event.get("call_id", "")
                            fn_name = event.get("name", "")
                            fn_args = event.get("arguments", "{}")
                            print(f"[tool] {fn_name}({fn_args})")
                            result = await self.router.execute(fn_name, fn_args)

                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "conversation.item.create",
                                        "item": {
                                            "type": "function_call_output",
                                            "call_id": call_id,
                                            "output": json.dumps(result.output),
                                        },
                                    }
                                )
                            )
                            await ws.send(json.dumps({"type": "response.create"}))
                            if result.should_end_session:
                                self._close_after_response = True

                        elif etype == "response.done":
                            self._touch()
                            if self._close_after_response:
                                # Let the assistant finish speaking its goodbye
                                while self.player.is_playing:
                                    await asyncio.sleep(0.05)
                                exit_reason = "user_ended"
                                stop_event.set()
                                break

                        elif etype == "error":
                            err = event.get("error", {})
                            print(f"[realtime error] {err.get('message', err)}")

                async def _idle_watchdog() -> None:
                    nonlocal exit_reason
                    while not stop_event.is_set():
                        await asyncio.sleep(0.5)
                        if self.player.is_playing:
                            self._touch()
                            continue
                        idle_for = time.monotonic() - self._last_activity
                        if idle_for >= self.config.idle_timeout_seconds:
                            exit_reason = "idle_timeout"
                            print(
                                f"\n[ACTIVE] Idle for {int(idle_for)}s -> "
                                "closing WebSocket to save cost."
                            )
                            stop_event.set()
                            await ws.close()
                            break

                tasks = [
                    asyncio.create_task(_send_mic_loop()),
                    asyncio.create_task(_recv_server_loop()),
                    asyncio.create_task(_idle_watchdog()),
                ]
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                stop_event.set()
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    exc = task.exception()
                    if exc is not None and not isinstance(exc, asyncio.CancelledError):
                        raise exc
        finally:
            self.player.stop()

        return exit_reason


def _enqueue_drop_oldest(q: asyncio.Queue[bytes], item: bytes) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        pass
