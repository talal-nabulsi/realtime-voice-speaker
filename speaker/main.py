"""Main state machine for the wake-word to OpenAI Realtime voice speaker."""

from __future__ import annotations

import argparse
import asyncio
import sys

from dotenv import load_dotenv

from speaker.audio import play_chime
from speaker.config import SpeakerConfig
from speaker.realtime import RealtimeVoiceSession
from speaker.tools import DeviceCommandRouter
from speaker.wakeword import WakeWordListener


async def run_speaker_loop(config: SpeakerConfig) -> None:
    listener = WakeWordListener(config)
    router = DeviceCommandRouter()

    print("=== Realtime Voice Speaker Prototype ===")
    print(f"  Wake engine : {listener.engine_name}")
    print(f"  Model       : {config.model} (voice={config.voice})")
    print(f"  Echo guard  : {'ON (safe for speakers)' if config.echo_guard else 'OFF (full-duplex / headphones)'}")
    print(f"  Idle sleep  : {int(config.idle_timeout_seconds)}s")

    while True:
        wake_event = await listener.wait_for_wake()
        print(f"[WAKE] Triggered by {wake_event.trigger} (score={wake_event.score:.2f})")
        play_chime("wake", sample_rate=config.realtime_sample_rate)

        session = RealtimeVoiceSession(config=config, router=router)
        try:
            reason = await session.run()
            print(f"[SLEEPING] Session ended ({reason}).")
        except Exception as exc:
            print(f"[error] Realtime session failed: {exc}", file=sys.stderr)
        finally:
            play_chime("sleep", sample_rate=config.realtime_sample_rate)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local wake-word to OpenAI Realtime API voice speaker prototype."
    )
    parser.add_argument("--model", default=None, help="Realtime model (default: gpt-realtime)")
    parser.add_argument("--voice", default=None, help="Output voice (default: marin)")
    parser.add_argument(
        "--wakeword",
        default=None,
        help="openWakeWord model name (default: hey_jarvis)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Wake-word confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--no-wakeword",
        action="store_true",
        help="Skip local wake word and press Enter to wake",
    )
    parser.add_argument(
        "--duplex",
        action="store_true",
        help="Disable echo guard for full-duplex barge-in (use with headphones)",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=20.0,
        help="Seconds of silence before closing the WebSocket (default: 20)",
    )
    return parser


def cli() -> None:
    load_dotenv()
    args = build_parser().parse_args()
    config = SpeakerConfig.from_env(
        model=args.model,
        voice=args.voice,
        wakeword_model=args.wakeword,
        wakeword_threshold=args.threshold,
        use_wakeword=not args.no_wakeword,
        echo_guard=not args.duplex,
        idle_timeout_seconds=args.idle_timeout,
    )
    try:
        asyncio.run(run_speaker_loop(config))
    except KeyboardInterrupt:
        print("\n[EXIT] Goodbye!")


if __name__ == "__main__":
    cli()
