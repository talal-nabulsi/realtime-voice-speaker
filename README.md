# Realtime Voice Speaker Prototype

A lightweight, cross-platform (**macOS, Linux, Windows, and Raspberry Pi 4/5**) **Wake-Word → OpenAI Realtime API** smart speaker prototype in Python.

Designed to demonstrate the core architecture of an AI-native home speaker:
- **Works on Raspberry Pi & desktop:** Pure Python (`sounddevice` + `onnxruntime` + `websockets`) — runs on a laptop for quick testing or headless on a **Raspberry Pi 4 / 5** as an always-on smart speaker.
- **Zero-cost idle state:** Offline local wake-word detection (`openWakeWord` ONNX @ 16kHz) keeps audio local and cloud cost at $0 until triggered.
- **Native speech-to-speech:** Opens an OpenAI Realtime API WebSocket (`gpt-realtime`, 24kHz PCM16) on wake—eliminating the legacy STT → LLM → TTS latency cascade.
- **Hybrid device commands:** Registers local smart-home & timer tools (`control_home_device`, `set_timer`, `get_local_time`, `end_conversation`) directly inside the Realtime session.
- **Cost & acoustic hygiene:** Automatic idle-timeout WebSocket teardown back to sleep mode, synthesized wake/sleep/timer chimes, and an echo-guard toggle (or `--duplex` with headphones/hardware AEC for instant barge-in).

## State Machine

```
[SLEEPING: local 16kHz wake word, $0 cloud cost]
        │
        │  wake word ("hey jarvis") or Enter
        ▼
  (play wake chime)
        │
        ▼
[ACTIVE: OpenAI Realtime WebSocket, 24kHz PCM16]
  ├─ mic -> input_audio_buffer.append (server VAD)
  ├─ response.output_audio.delta -> speaker queue
  ├─ speech_started -> flush speaker queue (barge-in)
  └─ function_call -> local DeviceCommandRouter
        │
        │  20s idle timeout OR user says "go to sleep"
        ▼
  (close WebSocket + play sleep chime) ──► back to SLEEPING
```

## Quick Start (macOS / Linux / Raspberry Pi)

1. Set your API key:
   ```bash
   export OPENAI_API_KEY="sk-..."
   ```

2. Run with keyboard wake (fastest way to test right now):
   ```bash
   uv run voice-speaker --no-wakeword
   ```

3. Run with local wake word (`"Hey Jarvis"`):
   ```bash
   uv run --extra wakeword voice-speaker
   ```

4. Wearing headphones (or using a hardware-AEC mic/speaker)? Enable full-duplex barge-in:
   ```bash
   uv run voice-speaker --no-wakeword --duplex
   ```

## Running Always-On on a Raspberry Pi (Pi 4 / Pi 5)

1. Install PortAudio system libraries (Raspberry Pi OS 64-bit):
   ```bash
   sudo apt-get update && sudo apt-get install -y libportaudio2 portaudio19-dev
   ```
2. Install `uv` and clone the repo:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   git clone https://github.com/talal-nabulsi/realtime-voice-speaker.git
   cd realtime-voice-speaker
   cp .env.example .env  # add your OPENAI_API_KEY
   ```
3. Run headless with local wake word (`"Hey Jarvis"`):
   ```bash
   uv run --extra wakeword voice-speaker
   ```
   *Tip:* Pair your Pi with a USB speakerphone/mic array that has built-in hardware Acoustic Echo Cancellation (e.g., ReSpeaker or Jabra Speak) and pass `--duplex` for seamless barge-in. You can also wrap the command in a `systemd` user service to auto-start on boot.

## Engineering Trade-offs (Great Interview Talking Points)

1. **Why not build this as an Alexa Skill?** Alexa Skills are turn-based HTTP/JSON request-response; you cannot stream full-duplex raw audio into a Realtime model.
2. **Echo & Barge-in:** Without hardware Acoustic Echo Cancellation (AEC), the mic hears the speaker's own TTS and triggers false barge-ins. Here we default to `echo_guard` (half-duplex mic gating with a 250ms room-reverb tail guard) and expose `--duplex` for headphones/AEC hardware.
3. **Cost Control:** Keeping a Realtime WebSocket open 24/7 burns audio tokens. Local wake-word gating + an idle watchdog (20s) bounds every session to active conversation time.
4. **Hybrid Tool Routing:** Simple deterministic device actions (lights, timers) execute locally via structured tool calls rather than relying on flaky cloud skill orchestration.
