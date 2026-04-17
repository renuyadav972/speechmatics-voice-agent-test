"""Pipecat voice agent — switchable STT backend.

STT_BACKEND=deepgram  → Deepgram Nova-3 + Smart Turn v3 (ML turn prediction)
STT_BACKEND=speechmatics → Speechmatics Voice Agent API (server-side smart turn)

Everything else is constant: Gemini 2.0 Flash LLM, ElevenLabs TTS (streaming),
Plivo telephony, Silero VAD.

Usage:
    Called from server.py via run_bot(). Not meant to be run directly.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.serializers.plivo import PlivoFrameSerializer

load_dotenv()

# =============================================================================
# Configuration from env
# =============================================================================

STT_BACKEND = os.getenv("STT_BACKEND", "deepgram").lower()
STT_PROFILE = os.getenv("STT_PROFILE", "smart").lower()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

ELEVENLABS_API_KEY = os.environ["ELEVENLABS_API_KEY"]
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")

SYSTEM_PROMPT = (Path(__file__).parent.parent / "inbound" / "system_prompt.md").read_text().strip()

# =============================================================================
# STT factory
# =============================================================================


def create_stt(sample_rate: int = 8000):
    """Create the STT service + optional turn strategy based on STT_BACKEND."""
    turn_strategy = None

    if STT_BACKEND == "speechmatics":
        from pipecat_bot.speechmatics_service import SpeechmaticsVoiceAgentSTTService

        stt = SpeechmaticsVoiceAgentSTTService(
            profile=STT_PROFILE,
            language="en",
            sample_rate=sample_rate,
        )
        # Speechmatics smart profile handles turn detection server-side.
        # No local turn strategy needed — EndOfTurn fires TranscriptionFrame
        # which goes straight through the aggregator to LLM.
        logger.info(f"STT: Speechmatics Voice Agent API (profile={STT_PROFILE})")

    else:
        from pipecat.services.deepgram.stt import DeepgramSTTService
        from pipecat.audio.turn.smart_turn import (
            LocalSmartTurnAnalyzerV3,
            SmartTurnParams,
        )

        stt = DeepgramSTTService(
            api_key=os.environ["DEEPGRAM_API_KEY"],
            model="nova-3",
            sample_rate=sample_rate,
        )
        turn_strategy = LocalSmartTurnAnalyzerV3(
            params=SmartTurnParams(stop_secs=3.0),
        )
        logger.info("STT: Deepgram Nova-3 + Smart Turn v3")

    return stt, turn_strategy


# =============================================================================
# Pipeline
# =============================================================================


async def run_bot(websocket, call_data: dict):
    """Build and run the Pipecat pipeline for one call."""

    serializer = PlivoFrameSerializer(
        stream_id=call_data.get("stream_id", ""),
        call_id=call_data.get("call_id", ""),
        auth_id=os.getenv("PLIVO_AUTH_ID", ""),
        auth_token=os.getenv("PLIVO_AUTH_TOKEN", ""),
    )

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            serializer=serializer,
        ),
    )

    stt, turn_strategy = create_stt(sample_rate=8000)

    llm = GoogleLLMService(
        api_key=GEMINI_API_KEY,
        model=GEMINI_MODEL,
    )

    tts = ElevenLabsTTSService(
        api_key=ELEVENLABS_API_KEY,
        voice_id=ELEVENLABS_VOICE_ID,
        model=ELEVENLABS_MODEL,
        sample_rate=8000,
    )

    # Context with system prompt
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    context = OpenAILLMContext(messages=messages)
    context_aggregator = llm.create_context_aggregator(context)

    # Build pipeline
    processors = [
        transport.input(),
        stt,
        context_aggregator.user(),
        llm,
        tts,
        transport.output(),
        context_aggregator.assistant(),
    ]

    pipeline = Pipeline(processors)

    task = PipelineTask(
        pipeline,
        PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
            turn_strategy=turn_strategy,
        ),
    )

    # Queue greeting
    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        greeting = "Hello, I am Alex. How can I help you today?"
        await task.queue_frames(
            [context_aggregator.user().get_context_frame()]
        )

    runner = PipelineRunner()
    await runner.run(task)
