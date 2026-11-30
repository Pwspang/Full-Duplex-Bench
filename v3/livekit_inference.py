#!/usr/bin/env python3
"""
Headless LiveKit client: stream a local WAV file into a LiveKit room and
capture the agent's audio response – no browser or web UI required.

This script acts as a "user" participant. It joins the same LiveKit room that
the agent (lk_agent_tool.py) is listening on, publishes audio from a WAV file,
and saves the agent's spoken response to an output WAV file.

Usage:
    python livekit_inference.py -i input.wav -o response.wav [--room ROOM_NAME]

Requirements:
    pip install "livekit[crypto]~=1.0" python-dotenv numpy

Environment variables (in .env.local):
    LIVEKIT_URL          – wss://your-project.livekit.cloud
    LIVEKIT_API_KEY      – your LiveKit API key
    LIVEKIT_API_SECRET   – your LiveKit API secret
"""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import time
import wave

import numpy as np

from dotenv import load_dotenv
from livekit import api, rtc

load_dotenv(".env.local")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("livekit_inference")

# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

SAMPLE_WIDTH = 2  # 16-bit PCM = 2 bytes per sample


def read_wav_pcm16(path: str, target_rate: int = 48000) -> tuple[bytes, int, int]:
    """
    Read any audio file and return (pcm_bytes, sample_rate, channels).
    Converts to mono PCM-16 at *target_rate* Hz via ffmpeg if needed.
    """
    try:
        with wave.open(path, "rb") as wf:
            rate = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            if ch == 1 and sw == 2 and rate == target_rate:
                return wf.readframes(wf.getnframes()), rate, 1
    except wave.Error:
        pass

    log.info("Converting '%s' to %d Hz mono 16-bit PCM via ffmpeg …", path, target_rate)
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", path,
                "-f", "s16le",
                "-acodec", "pcm_s16le",
                "-ar", str(target_rate),
                "-ac", "1",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        return result.stdout, target_rate, 1
    except FileNotFoundError:
        raise RuntimeError("ffmpeg is required. Install with: brew install ffmpeg")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg conversion failed: {e.stderr.decode()}")


def write_wav(path: str, pcm_data: bytes, sample_rate: int, channels: int = 1):
    """Write raw PCM-16 bytes to a WAV file."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)


# ---------------------------------------------------------------------------
# Main client logic
# ---------------------------------------------------------------------------

# LiveKit WebRTC uses 48 kHz by default for audio tracks.
PUBLISH_SAMPLE_RATE = 48000
CAPTURE_SAMPLE_RATE = 24000  # sample rate we request when receiving agent audio
CHUNK_DURATION_MS = 20  # 20 ms chunks (standard for WebRTC)

# Optional greeting wait (off by default, so other providers are unaffected).
# Full-duplex models such as Nemotron VoiceChat introduce themselves when a
# session starts. With FDB_WAIT_FOR_GREETING_S=<max seconds> (or
# --wait-for-greeting), the client streams silence until the agent has spoken
# and then been quiet for FDB_GREETING_QUIET_S, and only then starts the input
# WAV. The recording window and STREAM_START_TIME start there too, so the
# greeting is not part of the measured output.
WAIT_FOR_GREETING_S = float(os.getenv("FDB_WAIT_FOR_GREETING_S") or 0)
GREETING_QUIET_S = float(os.getenv("FDB_GREETING_QUIET_S") or 1.5)
GREETING_VOICE_DBFS = -45.0  # agent audio above this counts as speech
# FDB_GREETING_MODE:
#   "audio"  (default) start after hearing the greeting end (+ FDB_GREETING_QUIET_S).
#   "signal" start FDB_GREETING_REPLY_DELAY_S after the agent reports that the
#            greeting's *text* ended on the model's own clock (participant
#            attribute fdb.greeting_text_done, published by lk_agent_tool.py for
#            vLLM-Omni duplex models). The model's audio trails its text by
#            seconds, so this is when the model expects a reply. Agent audio is
#            recorded as silence until fdb.greeting_audio_done (greeting audio
#            finished), at most FDB_GREETING_MASK_MAX_S into the recording.
GREETING_MODE = (os.getenv("FDB_GREETING_MODE") or "audio").lower()
GREETING_REPLY_DELAY_S = float(os.getenv("FDB_GREETING_REPLY_DELAY_S") or 0.5)
GREETING_MASK_MAX_S = float(os.getenv("FDB_GREETING_MASK_MAX_S") or 10.0)


async def run(input_wav: str, output_wav: str, room_name: str, wait_for_greeting_s: float | None = None):
    wait_for_greeting_s = WAIT_FOR_GREETING_S if wait_for_greeting_s is None else wait_for_greeting_s
    url = os.getenv("LIVEKIT_URL")
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")

    if not all([url, api_key, api_secret]):
        raise RuntimeError(
            "Missing environment variables. Set LIVEKIT_URL, LIVEKIT_API_KEY, "
            "and LIVEKIT_API_SECRET in .env.local"
        )

    # ── Read input audio ──────────────────────────────────────────────
    pcm_data, src_rate, src_channels = read_wav_pcm16(input_wav, PUBLISH_SAMPLE_RATE)
    total_samples = len(pcm_data) // SAMPLE_WIDTH
    duration_sec = total_samples / src_rate
    log.info(
        "Input: %s  (%.2fs, %d Hz, mono 16-bit, %d bytes)",
        input_wav, duration_sec, src_rate, len(pcm_data),
    )

    # ── Generate access token ─────────────────────────────────────────
    token = (
        api.AccessToken(api_key, api_secret)
        .with_identity("wav-file-user")
        .with_name("WAV File User")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
            )
        )
        .to_jwt()
    )

    # ── Pre-allocate output buffer (same length as input) ───────────
    # The output WAV will be exactly the same duration as the input WAV.
    # Agent audio is written into this buffer at the time offset it
    # arrives (relative to when we start streaming the input).
    target_samples = int(duration_sec * CAPTURE_SAMPLE_RATE)
    output_buf = np.zeros(target_samples, dtype=np.int16)
    write_pos = 0  # next sample position to write into output_buf
    recording_started = asyncio.Event()
    recording_stop = asyncio.Event()
    # Agent speech seen before the recording window (greeting wait only).
    greeting = {"spoke": False, "first_voice": 0.0, "last_voice": 0.0}

    # ── Connect to room ───────────────────────────────────────────────
    room = rtc.Room()

    receiving_task: asyncio.Task | None = None

    async def _receive_agent_audio(track: rtc.Track):
        """Collect agent audio frames into output_buf in real-time."""
        nonlocal write_pos
        stream = rtc.AudioStream(
            track,
            sample_rate=CAPTURE_SAMPLE_RATE,
            num_channels=1,
        )
        log.info("Receiving agent audio …")

        if wait_for_greeting_s > 0:
            # Watch (but do not record) the agent's audio until the input
            # starts, so the client knows when the greeting is over.
            async for frame_event in stream:
                if recording_started.is_set():
                    break
                samples = np.frombuffer(bytes(frame_event.frame.data), dtype=np.int16).astype(np.float32)
                rms = float(np.sqrt(np.mean(samples * samples))) / 32768.0 if samples.size else 0.0
                if rms > 0 and 20 * np.log10(rms) > GREETING_VOICE_DBFS:
                    if not greeting["spoke"]:
                        greeting["first_voice"] = time.time()
                    greeting["spoke"] = True
                    greeting["last_voice"] = time.monotonic()
                    greeting["last_voice_wall"] = time.time()
        else:
            # Wait until we actually start streaming input so the clocks align
            await recording_started.wait()

        try:
            while not recording_stop.is_set():
                try:
                    # Timeout after 0.5s to check recording_stop
                    frame_event = await asyncio.wait_for(stream.__anext__(), timeout=0.5)
                    frame = frame_event.frame
                    samples = np.frombuffer(bytes(frame.data), dtype=np.int16)
                    if (
                        wait_for_greeting_s > 0
                        and GREETING_MODE == "signal"
                        and not greeting.get("audio_done")
                        and write_pos < GREETING_MASK_MAX_S * CAPTURE_SAMPLE_RATE
                    ):
                        # The greeting's audio is still playing: keep the timeline, drop the sound.
                        samples = np.zeros_like(samples)
                        greeting["masked_until"] = (write_pos + len(samples)) / CAPTURE_SAMPLE_RATE
                    n = len(samples)
                    remaining = target_samples - write_pos
                    if remaining <= 0:
                        break
                    to_write = min(n, remaining)
                    output_buf[write_pos : write_pos + to_write] = samples[:to_write]
                    write_pos += to_write
                except asyncio.TimeoutError:
                    continue
                except StopAsyncIteration:
                    break
        except Exception as e:
            log.warning("Audio receive error: %s", e)
        finally:
            log.info("Closing audio stream...")
            await stream.aclose()
            log.info(
                "Recording stopped at %.2fs of %.2fs.",
                write_pos / CAPTURE_SAMPLE_RATE,
                duration_sec,
            )

    @room.on("track_subscribed")
    def on_track_subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            log.info(
                "Subscribed to audio track from '%s' (%s)",
                participant.identity, participant.name,
            )
            nonlocal receiving_task
            receiving_task = asyncio.create_task(_receive_agent_audio(track))

    @room.on("participant_attributes_changed")
    def on_attributes_changed(*args):
        # (changed_attributes, participant); greeting signals from the agent.
        changed = next((a for a in args if isinstance(a, dict)), {})
        for kind in ("text_done", "audio_done"):
            value = changed.get(f"fdb.greeting_{kind}")
            if value is not None and not greeting.get(kind):
                greeting[kind] = time.monotonic()
                greeting[f"{kind}_agent_wall"] = float(value)
                greeting[f"{kind}_client_wall"] = time.time()
                log.info("Agent signalled greeting %s.", kind)

    @room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant):
        log.info("Participant joined: %s (%s)", participant.identity, participant.name)

    @room.on("disconnected")
    def on_disconnected():
        log.info("Disconnected from room.")

    log.info("Connecting to room '%s' at %s …", room_name, url)
    await room.connect(
        url,
        token,
        options=rtc.RoomOptions(auto_subscribe=True),
    )
    log.info("Connected to room '%s'. Waiting for agent to join …", room.name)

    # ── Publish audio from WAV ────────────────────────────────────────
    source = rtc.AudioSource(src_rate, src_channels)
    local_track = rtc.LocalAudioTrack.create_audio_track("wav-input", source)

    pub_opts = rtc.TrackPublishOptions()
    pub_opts.source = rtc.TrackSource.SOURCE_MICROPHONE
    await room.local_participant.publish_track(local_track, pub_opts)
    log.info("Published audio track. Streaming WAV …")

    # Give a moment for the agent to connect and subscribe
    await asyncio.sleep(2)

    # ── Stream input & record output in parallel ──────────────────────
    samples_per_chunk = src_rate * CHUNK_DURATION_MS // 1000
    chunk_bytes = samples_per_chunk * src_channels * SAMPLE_WIDTH

    # ── Optional: let the agent finish its greeting first ────────────
    if wait_for_greeting_s > 0:
        # Keep streaming silence: a frame-locked duplex model only advances
        # (and so only greets) while input frames arrive.
        silence = b"\x00" * chunk_bytes
        wait_start = time.monotonic()
        log.info("Waiting up to %.1fs for the agent's greeting …", wait_for_greeting_s)
        while True:
            now = time.monotonic()
            if GREETING_MODE == "signal":
                if greeting.get("text_done") and now - greeting["text_done"] >= GREETING_REPLY_DELAY_S:
                    log.info("Greeting text ended (agent signal); starting input after %.2fs.", now - wait_start)
                    break
            elif greeting["spoke"] and now - greeting["last_voice"] >= GREETING_QUIET_S:
                log.info("Agent greeting finished after %.2fs; starting input.", now - wait_start)
                break
            if now - wait_start >= wait_for_greeting_s:
                log.info(
                    "Greeting wait timed out after %.1fs (agent spoke: %s); starting input.",
                    wait_for_greeting_s, greeting["spoke"],
                )
                break
            await source.capture_frame(
                rtc.AudioFrame(
                    data=silence,
                    sample_rate=src_rate,
                    num_channels=src_channels,
                    samples_per_channel=samples_per_chunk,
                )
            )
            await asyncio.sleep(CHUNK_DURATION_MS / 1000)
        print(f"GREETING_WAIT_S: {time.monotonic() - wait_start:.3f}")

    # Signal recording start — the receive task starts writing from here
    stream_start_time = time.time()
    if wait_for_greeting_s > 0:
        greeting["wait_started_wall"] = stream_start_time - (time.monotonic() - wait_start)
    print(f"STREAM_START_TIME: {stream_start_time}")
    recording_started.set()
    log.info("Recording started (%.2fs window).", duration_sec)

    offset = 0
    chunks_sent = 0

    while offset < len(pcm_data):
        end = min(offset + chunk_bytes, len(pcm_data))
        chunk = pcm_data[offset:end]
        num_samples = len(chunk) // (SAMPLE_WIDTH * src_channels)

        frame = rtc.AudioFrame(
            data=chunk,
            sample_rate=src_rate,
            num_channels=src_channels,
            samples_per_channel=num_samples,
        )
        await source.capture_frame(frame)
        offset = end
        chunks_sent += 1
        await asyncio.sleep(CHUNK_DURATION_MS / 1000)

    log.info("Finished streaming %d chunks (%.2fs of audio).", chunks_sent, duration_sec)

    # Send trailing silence so VAD detects end-of-speech
    silence_duration_ms = 1500
    silence_chunks = silence_duration_ms // CHUNK_DURATION_MS
    silence_data = b"\x00" * chunk_bytes
    for _ in range(silence_chunks):
        frame = rtc.AudioFrame(
            data=silence_data,
            sample_rate=src_rate,
            num_channels=src_channels,
            samples_per_channel=samples_per_chunk,
        )
        await source.capture_frame(frame)
        await asyncio.sleep(CHUNK_DURATION_MS / 1000)

    # ── Wait until exactly input-duration has elapsed since start ─────
    elapsed = time.time() - stream_start_time
    remaining_wait = duration_sec - elapsed
    if remaining_wait > 0:
        log.info("Waiting %.2fs for recording window to finish …", remaining_wait)
        await asyncio.sleep(remaining_wait)

    recording_stop.set()
    log.info("Recording window closed.")

    # Give the receive task a moment to finish its current frame
    if receiving_task and not receiving_task.done():
        await asyncio.sleep(0.1)
        if not receiving_task.done():
            receiving_task.cancel()
            try:
                await receiving_task
            except asyncio.CancelledError:
                pass

    # ── Greeting timings (wall clock) for timeline analysis ───────────
    if wait_for_greeting_s > 0:
        with open(output_wav + ".greeting.json", "w") as f:
            json.dump(
                {
                    "mode": GREETING_MODE,
                    "wait_started": greeting.get("wait_started_wall"),
                    "stream_start_time": stream_start_time,
                    "agent_first_voice": greeting.get("first_voice") or None,
                    "agent_last_voice": greeting.get("last_voice_wall"),
                    "quiet_s": GREETING_QUIET_S,
                    "reply_delay_s": GREETING_REPLY_DELAY_S,
                    "text_done_agent_wall": greeting.get("text_done_agent_wall"),
                    "text_done_client_wall": greeting.get("text_done_client_wall"),
                    "audio_done_agent_wall": greeting.get("audio_done_agent_wall"),
                    "audio_done_client_wall": greeting.get("audio_done_client_wall"),
                    "recording_masked_until_s": greeting.get("masked_until"),
                },
                f,
            )

    # ── Save output (exact same duration as input) ────────────────────
    out_bytes = output_buf.tobytes()
    write_wav(output_wav, out_bytes, CAPTURE_SAMPLE_RATE, 1)
    actual_speech = np.count_nonzero(output_buf) / CAPTURE_SAMPLE_RATE
    log.info(
        "Saved: %s  (%.2fs, %d Hz, %d bytes, ~%.2fs of non-silence)",
        output_wav, duration_sec, CAPTURE_SAMPLE_RATE, len(out_bytes), actual_speech,
    )

    # ── Cleanup ───────────────────────────────────────────────────────
    log.info("Disconnecting from room...")
    await room.disconnect()
    log.info("Disconnected. Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Stream a local WAV file to a LiveKit room and capture the agent's "
            "audio response. Requires lk_agent_tool.py running in a separate terminal."
        ),
    )
    parser.add_argument(
        "-i", "--input", required=True,
        help="Path to the input WAV file to send.",
    )
    parser.add_argument(
        "-o", "--output", required=True,
        help="Path for the output WAV file (agent's response).",
    )
    parser.add_argument(
        "--room", default="test-room",
        help="LiveKit room name (default: test-room).",
    )
    parser.add_argument(
        "--wait-for-greeting", type=float, default=None, metavar="SECONDS",
        help=(
            "Stream silence until the agent has greeted and gone quiet (at most "
            "SECONDS), then start the input. Default: FDB_WAIT_FOR_GREETING_S or off."
        ),
    )
    args = parser.parse_args()
    asyncio.run(run(args.input, args.output, args.room, args.wait_for_greeting))


if __name__ == "__main__":
    main()