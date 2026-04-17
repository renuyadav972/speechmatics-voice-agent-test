"""Speechmatics Voice Agent API STT client.

Drop-in replacement for the inline DeepgramSTT class in agent.py.
Same interface (connect / send_audio / close + on_transcript callback)
so Phase 3's swap is minimal.

Wire format reality (see runs/phase1/SUMMARY.md):
- StartRecognition needs both audio_format AND transcription_config
- Two parallel event streams come down the socket; we consume only the
  high-level Voice Agent events (StartOfTurn / AddSegment / EndOfTurn /
  EndOfTurnPrediction / SmartTurnResult)
- Trigger on_transcript on EndOfTurn — that's "user is done speaking,
  hand to LLM". Concatenate all AddSegment text for that turn_id.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from typing import Awaitable, Callable

import websockets
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

WS_BASE = "wss://preview.rt.speechmatics.com/v2/agent"

OnTranscript = Callable[[str], Awaitable[None]]
OnPrediction = Callable[[float], Awaitable[None]] | None  # optional speculative-kickoff hook


class SpeechmaticsSTT:
    """Real-time STT via Speechmatics Voice Agent API (preview)."""

    def __init__(
        self,
        on_transcript: OnTranscript,
        api_key: str | None = None,
        profile: str = "smart",
        sample_rate: int = 8000,
        language: str = "en",
        on_prediction: OnPrediction = None,
        max_delay: float | None = None,
    ) -> None:
        self.on_transcript = on_transcript
        self.on_prediction = on_prediction
        self.api_key = api_key or os.environ["SPEECHMATICS_API_KEY"]
        self.profile = profile
        self.sample_rate = sample_rate
        self.language = language
        # max_delay: seconds the server may buffer before emitting a final.
        # Lower = faster end-of-turn at the cost of accuracy on slow speech.
        # Set via STT_MAX_DELAY env var; None = use server default for the profile.
        if max_delay is None:
            env_val = os.getenv("STT_MAX_DELAY")
            max_delay = float(env_val) if env_val else None
        self.max_delay = max_delay

        # Speculative LLM kickoff: when EndOfTurnPrediction.predicted_wait drops
        # below this threshold, fire on_transcript early using whatever text
        # we've buffered. Then suppress the real EndOfTurn for that turn to
        # avoid double-firing. Set via STT_SPECULATIVE_THRESHOLD env var
        # (seconds); None disables the optimization.
        env_spec = os.getenv("STT_SPECULATIVE_THRESHOLD")
        self.speculative_threshold: float | None = float(env_spec) if env_spec else None

        self._ws: websockets.WebSocketClientProtocol | None = None
        self._receive_task: asyncio.Task | None = None
        self._running = False

        # Per-turn buffer: turn_id -> list of final segment texts.
        # Cleared on EndOfTurn after firing on_transcript.
        self._turn_buffer: dict[int, list[str]] = {}
        # Latest partial text per turn — used for speculative kickoff when
        # no finals have arrived yet.
        self._turn_partial: dict[int, str] = {}
        # Turn IDs we've already fired on_transcript for (speculative path).
        self._fired_turns: set[int] = set()
        self._current_turn_id: int | None = None

    async def connect(self) -> None:
        """Open the WebSocket and send StartRecognition."""
        url = f"{WS_BASE}/{self.profile}"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        self._ws = await websockets.connect(url, additional_headers=headers)
        self._running = True

        transcription_config: dict = {"language": self.language}
        if self.max_delay is not None:
            transcription_config["max_delay"] = self.max_delay

        start_recognition = {
            "message": "StartRecognition",
            "audio_format": {
                "type": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": self.sample_rate,
            },
            "transcription_config": transcription_config,
        }
        await self._ws.send(json.dumps(start_recognition))
        logger.info(
            f"Connected to Speechmatics Voice Agent API "
            f"(profile={self.profile}, sample_rate={self.sample_rate}, "
            f"max_delay={self.max_delay})"
        )

        self._receive_task = asyncio.create_task(self._receive_loop())

    async def send_audio(self, pcm_audio: bytes) -> None:
        """Forward PCM s16le audio chunk to Speechmatics."""
        if self._ws and not self._ws.close_code:
            try:
                await self._ws.send(pcm_audio)
            except websockets.exceptions.ConnectionClosed:
                logger.warning("Speechmatics WebSocket closed during send")

    async def close(self) -> None:
        """Send EndOfStream and close the connection."""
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
        logger.info("Speechmatics STT closed")

    async def _receive_loop(self) -> None:
        """Process incoming server messages."""
        if not self._ws:
            return
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue  # binary frames not expected from server
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning(f"Speechmatics non-JSON frame: {raw[:80]}")
                    continue
                await self._handle_message(msg)
        except websockets.exceptions.ConnectionClosed as e:
            if self._running:
                logger.warning(f"Speechmatics connection closed: {e}")
        except Exception as e:
            if self._running:
                logger.error(f"Speechmatics receive error: {e}")

    async def _handle_message(self, msg: dict) -> None:
        mtype = msg.get("message", "")

        if mtype == "StartOfTurn":
            self._current_turn_id = msg.get("turn_id")
            if self._current_turn_id is not None:
                self._turn_buffer.setdefault(self._current_turn_id, [])

        elif mtype == "AddPartialSegment":
            # Interim text — used only for speculative kickoff when no finals
            # have arrived yet. We stash the latest partial per turn.
            turn_id = self._current_turn_id
            if turn_id is None:
                return
            parts = [
                (seg.get("text") or "").strip()
                for seg in msg.get("segments", [])
            ]
            text = " ".join(p for p in parts if p).strip()
            if text:
                self._turn_partial[turn_id] = text

        elif mtype == "AddSegment":
            # Final segment(s) for the current turn. Buffer them — we fire
            # the LLM only on EndOfTurn so multi-segment turns send one prompt.
            turn_id = self._current_turn_id
            if turn_id is None:
                return
            for seg in msg.get("segments", []):
                text = (seg.get("text") or "").strip()
                if text:
                    self._turn_buffer.setdefault(turn_id, []).append(text)

        elif mtype == "EndOfTurn":
            turn_id = msg.get("turn_id")
            # If we already fired speculatively for this turn, just clean up.
            if turn_id in self._fired_turns:
                final_segments = self._turn_buffer.pop(turn_id, [])
                final_text = " ".join(final_segments).strip()
                logger.info(
                    f"STT EndOfTurn (turn_id={turn_id}) suppressed — "
                    f"speculative already fired. Final text: {final_text!r}"
                )
                self._fired_turns.discard(turn_id)
                self._turn_partial.pop(turn_id, None)
                return
            segments = self._turn_buffer.pop(turn_id, [])
            transcript = " ".join(segments).strip()
            self._turn_partial.pop(turn_id, None)
            if transcript:
                logger.info(f"STT EndOfTurn (turn_id={turn_id}): {transcript}")
                await self.on_transcript(transcript)
            else:
                logger.debug(f"STT EndOfTurn (turn_id={turn_id}): empty")

        elif mtype == "EndOfTurnPrediction":
            predicted_wait = msg.get("predicted_wait")
            if predicted_wait is None:
                return
            predicted_wait = float(predicted_wait)

            # Speculative LLM kickoff: fire on_transcript early with the best
            # text we've got for this turn, before the deterministic EndOfTurn.
            if (
                self.speculative_threshold is not None
                and predicted_wait <= self.speculative_threshold
                and self._current_turn_id is not None
                and self._current_turn_id not in self._fired_turns
            ):
                turn_id = self._current_turn_id
                segments = self._turn_buffer.get(turn_id, [])
                transcript = " ".join(segments).strip()
                if not transcript:
                    # No finals yet — fall back to the latest partial.
                    transcript = self._turn_partial.get(turn_id, "").strip()
                if transcript:
                    self._fired_turns.add(turn_id)
                    logger.info(
                        f"STT speculative fire (turn_id={turn_id}, "
                        f"predicted_wait={predicted_wait:.2f}): {transcript}"
                    )
                    await self.on_transcript(transcript)

            if self.on_prediction is not None:
                await self.on_prediction(predicted_wait)

        elif mtype == "Error":
            logger.error(f"Speechmatics error: {msg.get('reason', msg)}")

        elif mtype == "Info":
            logger.info(f"Speechmatics info: {msg.get('reason', msg.get('type', ''))}")

        elif mtype == "EndOfTranscript":
            logger.info("Speechmatics EndOfTranscript")
        # Silently drop: AddPartialSegment, AddPartialTranscript, AddTranscript,
        # SpeakerStarted/Ended, SpeakerMetrics, SessionMetrics, SmartTurnResult,
        # SpeechStarted/Ended, RecognitionStarted, AudioAdded, Diagnostics,
        # EndOfUtterance — all useful for analysis but not needed by the agent.
