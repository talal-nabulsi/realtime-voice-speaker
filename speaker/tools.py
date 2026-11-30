"""Local device command router & tool schemas for the voice speaker.

Mirrors a hybrid smart-device assistant architecture: the voice model decides
when to invoke structured device commands, and this router executes them locally
and returns deterministic state back to the conversation.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from speaker.audio import play_chime


@dataclass
class ToolResult:
    output: dict[str, Any]
    should_end_session: bool = False


@dataclass
class DeviceCommandRouter:
    """In-memory smart-home & local speaker command executor."""

    devices: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "living room lights": {"power": "off", "brightness": 80},
            "bedroom lights": {"power": "off", "brightness": 50},
            "kitchen lights": {"power": "on", "brightness": 100},
            "thermostat": {"mode": "auto", "target_f": 70},
        }
    )
    active_timers: list[dict[str, Any]] = field(default_factory=list)
    on_timer_done: Callable[[str], None] | None = None

    def tool_schemas(self) -> list[dict[str, Any]]:
        """OpenAI Realtime API function tool definitions."""
        return [
            {
                "type": "function",
                "name": "control_home_device",
                "description": (
                    "Control a smart home device such as lights or the thermostat."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "device": {
                            "type": "string",
                            "description": (
                                "Device name, e.g. 'living room lights', "
                                "'bedroom lights', 'kitchen lights', or 'thermostat'."
                            ),
                        },
                        "action": {
                            "type": "string",
                            "enum": ["turn_on", "turn_off", "set_brightness", "set_temperature", "status"],
                        },
                        "value": {
                            "type": "number",
                            "description": "Optional brightness (0-100) or temperature in Fahrenheit.",
                        },
                    },
                    "required": ["device", "action"],
                },
            },
            {
                "type": "function",
                "name": "set_timer",
                "description": "Start a local countdown timer that chimes when finished.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "duration_seconds": {
                            "type": "integer",
                            "description": "Duration of the timer in seconds.",
                        },
                        "label": {
                            "type": "string",
                            "description": "Short label for the timer, e.g. 'pasta' or 'tea'.",
                        },
                    },
                    "required": ["duration_seconds"],
                },
            },
            {
                "type": "function",
                "name": "get_local_time",
                "description": "Get the current local date and time on this speaker.",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "type": "function",
                "name": "end_conversation",
                "description": (
                    "Put the speaker back into low-power wake-word sleep mode when the "
                    "user says goodbye, stop listening, or go to sleep."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        ]

    async def execute(self, name: str, raw_arguments: str) -> ToolResult:
        try:
            args = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError:
            return ToolResult(output={"ok": False, "error": "Invalid JSON arguments"})

        if name == "control_home_device":
            return self._control_home_device(args)
        if name == "set_timer":
            return self._set_timer(args)
        if name == "get_local_time":
            now = dt.datetime.now().astimezone()
            return ToolResult(
                output={
                    "ok": True,
                    "local_time": now.strftime("%I:%M %p"),
                    "date": now.strftime("%A, %B %d, %Y"),
                }
            )
        if name == "end_conversation":
            return ToolResult(
                output={"ok": True, "status": "returning_to_sleep"},
                should_end_session=True,
            )

        return ToolResult(output={"ok": False, "error": f"Unknown tool: {name}"})

    def _control_home_device(self, args: dict[str, Any]) -> ToolResult:
        device_key = str(args.get("device", "")).strip().lower()
        action = str(args.get("action", "")).strip().lower()
        value = args.get("value")

        if device_key not in self.devices:
            return ToolResult(
                output={
                    "ok": False,
                    "error": f"Unknown device '{device_key}'",
                    "available_devices": list(self.devices.keys()),
                }
            )

        state = self.devices[device_key]
        if action == "turn_on":
            state["power"] = "on"
        elif action == "turn_off":
            state["power"] = "off"
        elif action == "set_brightness" and value is not None:
            state["power"] = "on"
            state["brightness"] = max(0, min(100, int(value)))
        elif action == "set_temperature" and value is not None:
            state["target_f"] = max(55, min(85, int(value)))
        elif action != "status":
            return ToolResult(output={"ok": False, "error": f"Unsupported action '{action}'"})

        print(f"[device] {device_key} -> {state}")
        return ToolResult(output={"ok": True, "device": device_key, "state": state})

    def _set_timer(self, args: dict[str, Any]) -> ToolResult:
        seconds = int(args.get("duration_seconds", 0))
        label = str(args.get("label") or f"{seconds}s timer")
        if seconds <= 0 or seconds > 86400:
            return ToolResult(output={"ok": False, "error": "Timer must be between 1 and 86400 seconds"})

        timer_info = {"label": label, "duration_seconds": seconds}
        self.active_timers.append(timer_info)
        print(f"[timer] Started '{label}' for {seconds}s")

        async def _countdown() -> None:
            await asyncio.sleep(seconds)
            print(f"\n[timer] DONE: '{label}' ({seconds}s)")
            if self.on_timer_done is not None:
                self.on_timer_done(label)
            else:
                play_chime("timer")

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_countdown())
        except RuntimeError:
            # Outside an event loop (e.g., synchronous unit tests)
            pass

        return ToolResult(output={"ok": True, "timer": timer_info})
