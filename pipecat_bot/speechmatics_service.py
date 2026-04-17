"""Pipecat STT service wrapping the Speechmatics Voice Agent API.

Follows the same pattern as Pipecat's DeepgramSTTService:
- Extends STTService
- Opens a WebSocket on start(), sends StartRecognition
- run_stt() forwards audio bytes to the WebSocket
- Background receive loop pushes TranscriptionFrame on EndOfTurn
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from typing import AsyncGenerator, Optional

import websockets
from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601

load_dotenv()

WS_BASE = "wss://preview.rt.speechmatics.com/v2/agent"


class SpeechmaticsVoiceAgentSTTService(STTService):
    """STT service using the Speechmatics Voice Agent API (preview).

    Turn detection is handled server-side by Speechmatics — the service
    emits a TranscriptionFrame only on EndOfTurn events, so downstream
    processors (aggregator → LLM) fire once per complete user turn.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        profile: str = "smart",
        language: str = "en",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._api_key = api_key or os.environ["SPEECHMATICS_API_KEY"]
        self._profile = profile
        self._language = language

        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._receive_task: Optional[asyncio.Task] = None
        self._running = False

        # Per-turn text buffer: turn_id → list of segment texts
        self._turn_buffer: dict[int, list[str]] = {}
        self._current_turn_id: Optional[int] = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Forward audio to the Speechmatics WebSocket.

        Transcription results arrive asynchronously via the receive loop
        and are pushed via self.push_frame(), not yielded here.
        """
        if self._ws and not self._ws.close_code:
            try:
                await self._ws.send(audio)
            except websockets.exceptions.ConnectionClosed:
                logger.warning("Speechmatics WS closed during audio send")
        yield None

    # ── Connection lifecycle ──────────────────────────────────────────

    async def _connect(self):
        url = f"{WS_BASE}/{self._profile}"
        headers = {"Authorization": f"Bearer {self._api_key}"}

        self._ws = await websockets.connect(url, additional_headers=headers)
        self._running = True

        start_recognition = {
            "message": "StartRecognition",
            "audio_format": {
                "type": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": self.sample_rate,
            },
            "transcription_config": {
                "language": self._language,
            },
        }
        await self._ws.send(json.dumps(start_recognition))
        logger.info(
            f"Speechmatics Voice Agent connected "
            f"(profile={self._profile}, sr={self.sample_rate})"
        )
        self._receive_task = asyncio.create_task(self._receive_loop())

    async def _disconnect(self):
        self._running = False
        if self._ws and not self._ws.close_code:
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps({"message": "EndOfStream", "last_seq_no": 0}))
        if self._receive_task and not self._receive_task.done():
            self._receive_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._receive_task
        if self._ws and not self._ws.close_code:
            await self._ws.close()
        logger.info("Speechmatics STT disconnected")

    # ── Message handling ──────────────────────────────────────────────

    async def _receive_loop(self):
        if not self._ws:
            return
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                await self._handle_message(msg)
        except websockets.exceptions.ConnectionClosed as e:
            if self._running:
                logger.warning(f"Speechmatics WS closed: {e}")
        except Exception as e:
            if self._running:
                logger.error(f"Speechmatics receive error: {e}")

    async def _handle_message(self, msg: dict):
        mtype = msg.get("message", "")

        if mtype == "StartOfTurn":
            self._current_turn_id = msg.get("turn_id")
            if self._current_turn_id is not None:
                self._turn_buffer.setdefault(self._current_turn_id, [])

        elif mtype == "AddPartialSegment":
            # Push interim transcription for UI display (if downstream wants it)
            for seg in msg.get("segments", []):
                text = (seg.get("text") or "").strip()
                if text:
                    await self.push_frame(
                        InterimTranscriptionFrame(text, "", time_now_iso8601())
                    )

        elif mtype == "AddSegment":
            turn_id = self._current_turn_id
            if turn_id is None:
                return
            for seg in msg.get("segments", []):
                text = (seg.get("text") or "").strip()
                if text:
                    self._turn_buffer.setdefault(turn_id, []).append(text)

        elif mtype == "EndOfTurn":
            turn_id = msg.get("turn_id")
            segments = self._turn_buffer.pop(turn_id, [])
            transcript = " ".join(segments).strip()
            if transcript:
                logger.info(f"Speechmatics EndOfTurn (turn_id={turn_id}): {transcript}")
                await self.push_frame(
                    TranscriptionFrame(transcript, "", time_now_iso8601())
                )

        elif mtype == "Error":
            logger.error(f"Speechmatics error: {msg.get('reason', msg)}")

        elif mtype == "Info":
            logger.info(f"Speechmatics: {msg.get('reason', msg.get('type', ''))}")
