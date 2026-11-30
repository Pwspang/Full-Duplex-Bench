"""LiveKit OpenAI-Realtime adapter for vLLM-Omni native full-duplex models.

vLLM-Omni serves models such as Nemotron VoiceChat over an OpenAI
Realtime-compatible WebSocket (``/v1/realtime``), but a native duplex session
differs from OpenAI's in ways the stock LiveKit plugin cannot express:

1. The session is opened by the *first* ``session.update`` (we connect with
   ``?autostart=0``) and its prompt and tools are fixed from then on. LiveKit
   instead sends an initial ``session.update`` and then separate updates for
   the instructions and the tools.
2. The session must opt into model-native turn-taking with
   ``session.extra_body.auto_response = true``.
3. The model consumes exactly one 80 ms frame per append; LiveKit sends 100 ms.
4. The model owns turn-taking (no barge-in, automatic continuation after a tool
   result), so client turn control (commit / response.create / cancel /
   truncate) would cancel or reset it.
5. The model greets the user when a session starts in silence. FDB-v3 sessions
   start with a few seconds of room silence before the recorded user speaks, so
   the greeting talks over the question. The adapter therefore opens the model
   session at the user's speech onset (with a short pre-roll), not at join.

``VLLMOmniRealtimeModel`` keeps the LiveKit protocol engine and only changes
what reaches the server: it merges all ``session.update`` payloads into one
opening ``session.update`` carrying ``extra_body``, re-chunks audio into
80 ms frames, gates the session open on speech, drops client turn control and
later ``session.update`` events.

Environment:
    VLLM_OMNI_EVENT_LOG        path of a JSONL wire trace (both directions)
    VLLM_OMNI_SPEECH_GATE_DBFS speech-onset threshold, default -45; "off" opens
                               the session as soon as config and audio exist
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import logging
import math
import os
import time
from typing import Any

import contextlib

import numpy as np
from livekit import rtc
from livekit.agents import utils
from livekit.agents.llm import utils as llm_utils
from livekit.agents.llm._realtime import openai as _impl
from livekit.plugins import openai
from livekit.plugins.openai.realtime.realtime_model import SAMPLE_RATE
from pydantic import BaseModel

logger = logging.getLogger("vllm-omni-realtime")

#: Native duplex models consume one fixed frame per append (Nemotron: 80 ms,
#: at most 1280 samples at 16 kHz). LiveKit appends 100 ms chunks, so the
#: adapter re-chunks the PCM16 stream into exact frames of this length.
FRAME_MS = 80

#: Audio kept from before the detected speech onset, so the first syllable is
#: not clipped when the session opens.
PREROLL_MS = 320

#: Greeting detection (see VLLMOmniRealtimeSession._omni_on_server_event).
#: Text quiet = no new greeting text for this long on the model's clock (text
#: tokens come one per 80 ms frame while it speaks). Audio quiet = no loud
#: greeting audio for this long (covers pauses between sentences).
GREETING_TEXT_QUIET_S = float(os.getenv("VLLM_OMNI_GREETING_TEXT_QUIET_S") or 0.4)
GREETING_AUDIO_QUIET_S = float(os.getenv("VLLM_OMNI_GREETING_AUDIO_QUIET_S") or 1.2)
GREETING_AUDIO_LOUD_DBFS = -40.0

#: Client events that steer turns. A model-native duplex session decides by
#: itself when to listen and speak (no barge-in, automatic continuation after a
#: tool result), so the adapter drops these instead of forwarding them.
CLIENT_TURN_CONTROL_EVENTS = frozenset(
    {
        "input_audio_buffer.commit",
        "input_audio_buffer.clear",
        "response.create",
        "response.cancel",
        "conversation.item.truncate",
    }
)


def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], value)
        else:
            dst[key] = value
    return dst


def _to_dict(event: Any) -> dict[str, Any]:
    if isinstance(event, BaseModel):
        return event.model_dump(by_alias=True, exclude_unset=True, exclude_defaults=False)
    return dict(event)


def _dbfs(frame: bytes) -> float:
    x = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    return 20.0 * math.log10(rms) if rms > 0 else -120.0


class TracedRealtimeSession(openai.realtime.RealtimeSession):
    """Stock LiveKit OpenAI Realtime session plus an optional wire trace.

    With ``VLLM_OMNI_EVENT_LOG`` set, every Realtime event in both directions
    is appended to that JSONL file with a wall-clock timestamp; audio payloads
    are replaced by their byte size. ``xx>`` marks client events an adapter
    dropped instead of sending.
    """

    def __init__(self, realtime_model: Any, **kwargs: Any) -> None:
        self._omni_trace_path = os.getenv("VLLM_OMNI_EVENT_LOG")
        super().__init__(realtime_model, **kwargs)
        if self._omni_trace_path:
            self.on("openai_client_event_queued", lambda ev: self._omni_trace(">>>", ev))
            self.on("openai_server_event_received", lambda ev: self._omni_trace("<<<", ev))

    def _omni_trace(self, direction: str, ev: dict[str, Any]) -> None:
        rec = dict(ev)
        for key in ("audio", "delta"):
            if key in rec and isinstance(rec[key], str) and rec.get("type", "").endswith(
                ("audio.delta", "buffer.append")
            ):
                rec[key] = f"<{len(rec[key]) * 3 // 4} bytes>"
        try:
            with open(self._omni_trace_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "dir": direction, "event": rec}) + "\n")
        except Exception:
            logger.exception("failed to write event trace")


class TracedRealtimeModel(openai.realtime.RealtimeModel):
    """Stock LiveKit OpenAI Realtime model whose sessions write the wire trace."""

    def session(self, *, turn_detection_disabled: bool = False) -> TracedRealtimeSession:  # type: ignore[override]
        sess = TracedRealtimeSession(self, turn_detection_disabled=turn_detection_disabled)
        self._sessions.add(sess)
        return sess


class VLLMOmniRealtimeSession(TracedRealtimeSession):
    def __init__(self, realtime_model: "VLLMOmniRealtimeModel", **kwargs: Any) -> None:
        # Set before super().__init__(), which already sends the first session.update.
        self._omni_extra_body = dict(realtime_model.omni_extra_body)
        self._omni_session: dict[str, Any] = {}
        self._omni_held: list[dict[str, Any]] = []
        self._omni_opened = False
        self._omni_pcm = bytearray()
        self._omni_frame_bytes = SAMPLE_RATE * FRAME_MS // 1000 * 2  # PCM16 mono
        gate = os.getenv("VLLM_OMNI_SPEECH_GATE_DBFS", "-45")
        self._omni_gate_dbfs = None if gate.lower() == "off" else float(gate)
        self._omni_preroll: collections.deque[bytes] = collections.deque(maxlen=PREROLL_MS // FRAME_MS)
        self._omni_out_rate = realtime_model.omni_output_sample_rate
        self._omni_resampler: rtc.AudioResampler | None = None
        self._omni_tool_responses: set[str] = set()
        self._omni_tool_tasks: set[asyncio.Task[None]] = set()
        # Greeting tracking on the model's own clock (see _omni_on_server_event).
        self._omni_model = realtime_model
        self._omni_seen_calls: set[str] = set()
        self._omni_greet_state = "idle"  # idle -> speaking -> text_done -> audio_done
        self._omni_greet_last_text = 0.0
        self._omni_greet_last_loud = 0.0
        self._omni_greet_loud_seen = False
        super().__init__(realtime_model, **kwargs)
        self.on("openai_server_event_received", self._omni_on_server_event)

    # -- greeting detection on the model's clock --------------------------------

    # Full-duplex models greet when a session starts, and their audio trails
    # their own text channel by seconds. To start a scripted user "after the
    # greeting" fairly, the adapter watches the text channel (requested via the
    # text output modality; text deltas arrive when the model generates them)
    # and reports two moments through VLLMOmniRealtimeModel.omni_greeting_callback:
    #   "text_done":  the greeting's text has ended (model clock)
    #   "audio_done": the greeting's audio has stopped arriving (listener clock)

    def _omni_on_server_event(self, ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "response.function_call_arguments.done" and self._omni_model.omni_tool_call_events == "arguments_done":
            # NVIDIA's NemotronLabs VoiceChat server reports a tool call only with
            # this event (no response/item around it); run it here.
            call_id = ev.get("call_id")
            if isinstance(call_id, str) and call_id not in self._omni_seen_calls:
                self._omni_seen_calls.add(call_id)
                task = asyncio.create_task(self._omni_run_tool(call_id, str(ev.get("name")), ev.get("arguments") or "{}"))
                self._omni_tool_tasks.add(task)
                task.add_done_callback(self._omni_tool_tasks.discard)
        state = self._omni_greet_state
        if state == "audio_done":
            return
        now = time.time()
        if etype in ("response.output_audio_transcript.delta", "response.output_text.delta"):
            delta = ev.get("delta")
            if isinstance(delta, str) and delta.strip() and state in ("idle", "speaking"):
                self._omni_greet_state = state = "speaking"
                self._omni_greet_last_text = now
        elif etype == "response.output_audio.delta" and state in ("speaking", "text_done"):
            audio = ev.get("delta")
            if isinstance(audio, str) and _dbfs(base64.b64decode(audio)) > GREETING_AUDIO_LOUD_DBFS:
                self._omni_greet_loud_seen = True
                self._omni_greet_last_loud = now
        if state == "speaking" and now - self._omni_greet_last_text >= GREETING_TEXT_QUIET_S:
            self._omni_greet_state = "text_done"
            self._omni_greeting_event("text_done", self._omni_greet_last_text)
        elif (
            state == "text_done"
            and self._omni_greet_loud_seen
            and now - self._omni_greet_last_loud >= GREETING_AUDIO_QUIET_S
        ):
            self._omni_greet_state = "audio_done"
            self._omni_greeting_event("audio_done", self._omni_greet_last_loud)

    def _omni_greeting_event(self, kind: str, t: float) -> None:
        logger.info("greeting %s at %.3f", kind, t)
        callback = getattr(self._omni_model, "omni_greeting_callback", None)
        if callback is not None:
            try:
                callback(kind, t)
            except Exception:
                logger.exception("greeting callback failed")

    # Text deltas arrive on the model's clock, before LiveKit has a generation
    # for the matching audio; LiveKit's handlers would assert on them. They are
    # only used for greeting detection (and stay in the wire trace).
    def _handle_response_audio_transcript_delta(self, event: Any) -> None:  # type: ignore[override]
        return

    def _handle_response_text_delta(self, event: Any) -> None:  # type: ignore[override]
        return

    def _handle_response_text_done(self, event: Any) -> None:  # type: ignore[override]
        return

    # -- client -> server ------------------------------------------------------

    def send_event(self, event: Any) -> None:  # type: ignore[override]
        msg = _to_dict(event)
        msg_type = msg.get("type")

        if msg_type == "input_audio_buffer.append":
            self._omni_pcm += base64.b64decode(msg["audio"])
            while len(self._omni_pcm) >= self._omni_frame_bytes:
                frame = bytes(self._omni_pcm[: self._omni_frame_bytes])
                del self._omni_pcm[: self._omni_frame_bytes]
                self._omni_audio_frame(frame)
            return

        if msg_type in CLIENT_TURN_CONTROL_EVENTS:
            if self._omni_trace_path:
                self._omni_trace("xx>", msg)
            return

        if msg_type == "session.update":
            if self._omni_opened:
                logger.info(
                    "dropping session.update after session open (fields: %s)",
                    sorted((msg.get("session") or {}).keys()),
                )
            else:
                _deep_merge(self._omni_session, msg.get("session") or {})
                if self._omni_gate_dbfs is None and self._omni_config_ready():
                    self._omni_open()
            return

        if self._omni_opened:
            super().send_event(msg)
        else:
            self._omni_held.append(msg)

    def _omni_config_ready(self) -> bool:
        return "instructions" in self._omni_session and "tools" in self._omni_session

    def _omni_audio_frame(self, frame: bytes) -> None:
        if not self._omni_opened:
            gate = self._omni_gate_dbfs
            if gate is not None and _dbfs(frame) < gate:
                self._omni_preroll.append(frame)  # silence before the user speaks
                return
            self._omni_open()
            for pre in self._omni_preroll:
                self._omni_send_frame(pre)
            self._omni_preroll.clear()
        self._omni_send_frame(frame)

    def _omni_send_frame(self, frame: bytes) -> None:
        # Debug: VLLM_OMNI_INPUT_DUMP=<path> appends the exact PCM16 (SAMPLE_RATE, mono)
        # sent to the server, to check what the model hears.
        dump_path = os.getenv("VLLM_OMNI_INPUT_DUMP")
        if dump_path:
            try:
                with open(dump_path, "ab") as f:
                    f.write(frame)
            except Exception:
                logger.exception("failed to write input dump")
        super().send_event({"type": "input_audio_buffer.append", "audio": base64.b64encode(frame).decode("ascii")})

    # -- server -> client ------------------------------------------------------

    # A native duplex model (Nemotron) emits a tool call as its own short
    # response (id "resp_…", no duplex metadata, one function_call item) while
    # its speech response ("resp-duplex-…") is still open. LiveKit runs one
    # generation at a time: it would drop that response ("current speech
    # generation cannot be interrupted"), or, if it accepted it, only return the
    # tool result after the speech generation finished playing. The adapter
    # therefore keeps such responses away from LiveKit, runs the tool itself
    # right away (the tool's own code still runs, e.g. FDB's call logging) and
    # sends function_call_output; the server continues the turn on its own.

    def _omni_is_tool_response(self, response: Any) -> bool:
        if self._omni_model.omni_tool_call_events != "separate_response":
            return False
        metadata = getattr(response, "metadata", None)
        return not (isinstance(metadata, dict) and "duplex_event" in metadata)

    def _handle_response_created(self, event: Any) -> None:  # type: ignore[override]
        if self._omni_is_tool_response(event.response):
            self._omni_tool_responses.add(event.response.id)
            return
        super()._handle_response_created(event)

    def _handle_response_output_item_added(self, event: Any) -> None:  # type: ignore[override]
        if getattr(event, "response_id", None) in self._omni_tool_responses:
            return
        super()._handle_response_output_item_added(event)

    def _handle_response_output_item_done(self, event: Any) -> None:  # type: ignore[override]
        if getattr(event, "response_id", None) in self._omni_tool_responses:
            item = event.item
            if getattr(item, "type", None) == "function_call":
                task = asyncio.create_task(self._omni_run_tool(item.call_id, item.name, item.arguments or "{}"))
                self._omni_tool_tasks.add(task)
                task.add_done_callback(self._omni_tool_tasks.discard)
            return
        super()._handle_response_output_item_done(event)

    def _handle_response_done(self, event: Any) -> None:  # type: ignore[override]
        if event.response.id in self._omni_tool_responses:
            self._omni_tool_responses.discard(event.response.id)
            return
        super()._handle_response_done(event)

    async def _omni_run_tool(self, call_id: str, name: str, arguments: str) -> None:
        logger.info("running tool from duplex tool response: %s %s", name, arguments)
        try:
            tool = self._tools.get_function_tool(name)
            if tool is None:
                raise ValueError(f"unknown tool {name!r}")
            args, kwargs = llm_utils.prepare_function_arguments(fnc=tool, json_arguments=arguments, call_ctx=None)
            result = await tool(*args, **kwargs)
            output = result if isinstance(result, str) else json.dumps(result, default=str)
        except Exception as exc:  # report the failure to the model instead of hanging the turn
            logger.exception("tool %s failed", name)
            output = json.dumps({"error": str(exc)})
        self.send_event(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": output},
            }
        )

    def _handle_response_audio_delta(self, event: Any) -> None:  # type: ignore[override]
        # The server streams the model's native output rate (Nemotron: 22.05 kHz)
        # even though the session advertises 24 kHz; resample so LiveKit plays
        # it at the right speed and pitch.
        if self._omni_out_rate == SAMPLE_RATE:
            return super()._handle_response_audio_delta(event)
        if isinstance(self._current_generation, _impl._DiscardedGeneration):
            return
        assert self._current_generation is not None, "current_generation is None"
        item_generation = self._current_generation.messages[event.item_id]
        if self._current_generation._first_token_timestamp is None:
            self._current_generation._first_token_timestamp = time.time()
        if not item_generation.modalities.done():
            item_generation.modalities.set_result(["audio", "text"])

        data = base64.b64decode(event.delta)
        # Debug: VLLM_OMNI_OUTPUT_LOG=<path> logs each received audio chunk (arrival
        # time, response, length, level) to split model latency from playout latency.
        out_log = os.getenv("VLLM_OMNI_OUTPUT_LOG")
        if out_log:
            try:
                with open(out_log, "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "t": time.time(),
                                "resp": getattr(event, "response_id", None),
                                "ms": round(len(data) / 2 / self._omni_out_rate * 1000, 1),
                                "dbfs": round(_dbfs(data), 1),
                            }
                        )
                        + "\n"
                    )
            except Exception:
                logger.exception("failed to write output log")
        if self._omni_resampler is None:
            self._omni_resampler = rtc.AudioResampler(
                input_rate=self._omni_out_rate, output_rate=SAMPLE_RATE, num_channels=1
            )
        frame = rtc.AudioFrame(
            data=data, sample_rate=self._omni_out_rate, num_channels=1, samples_per_channel=len(data) // 2
        )
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            for out in self._omni_resampler.push(frame):
                item_generation.audio_ch.send_nowait(out)

    def _omni_open(self) -> None:
        session = dict(self._omni_session)
        session["extra_body"] = _deep_merge(dict(session.get("extra_body") or {}), self._omni_extra_body)
        # Ask for text as well: the server then streams the model's text channel
        # as it is generated (audio-only sessions get empty transcripts). Used
        # for greeting detection; it does not change what the model generates.
        session["output_modalities"] = ["text", "audio"]
        logger.info(
            "opening vLLM-Omni session: %d tools, instructions=%d chars, extra_body=%s",
            len(session.get("tools") or []),
            len(session.get("instructions") or ""),
            session["extra_body"],
        )
        self._omni_opened = True
        super().send_event({"type": "session.update", "session": session})
        held, self._omni_held = self._omni_held, []
        for msg in held:
            super().send_event(msg)


class VLLMOmniRealtimeModel(TracedRealtimeModel):
    def __init__(
        self,
        *,
        extra_body: dict[str, Any] | None = None,
        output_sample_rate: int = SAMPLE_RATE,
        tool_call_events: str = "separate_response",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.omni_extra_body = {"auto_response": True, **(extra_body or {})}
        #: Rate of the PCM16 the server actually streams (Nemotron VoiceChat: 22050).
        self.omni_output_sample_rate = output_sample_rate
        #: How the server reports a tool call:
        #:   "separate_response": its own response (vLLM-Omni duplex: "resp_…", no duplex metadata)
        #:   "arguments_done":    a bare response.function_call_arguments.done (NVIDIA's server)
        self.omni_tool_call_events = tool_call_events
        #: Optional ``callback(kind, wall_time)`` for greeting "text_done" / "audio_done".
        self.omni_greeting_callback: Any = None

    def session(self, *, turn_detection_disabled: bool = False) -> VLLMOmniRealtimeSession:  # type: ignore[override]
        sess = VLLMOmniRealtimeSession(self, turn_detection_disabled=turn_detection_disabled)
        self._sessions.add(sess)
        return sess
