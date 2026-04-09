"""Generate fixtures/sample.wav using ElevenLabs.

Synthesizes a short conversational utterance and writes it as
16kHz mono PCM s16le WAV. This is the canonical input for
scripts/speechmatics_smoke.py — running both Deepgram and Speechmatics
against the same audio means latency comparisons are apples-to-apples.

Usage:
    uv run python scripts/generate_fixture.py
"""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path

import aiohttp
import numpy as np
from dotenv import load_dotenv
from scipy import signal as scipy_signal

load_dotenv()

ELEVENLABS_API_KEY = os.environ["ELEVENLABS_API_KEY"]
VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
MODEL_ID = os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")

# Conversational sample with natural pauses — exercises partials, finals,
# and end-of-turn detection. Two distinct sentences so we can see how the
# adaptive/smart profiles handle the mid-utterance pause.
TEXT = (
    "Hi, I'd like to check on my recent order. "
    "It was supposed to arrive yesterday but I haven't received anything yet."
)

OUT_PATH = Path(__file__).parent.parent / "fixtures" / "sample.wav"


async def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    url = (
        f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}"
        f"?output_format=pcm_24000"
    )
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {"text": TEXT, "model_id": MODEL_ID}

    async with aiohttp.ClientSession() as session:
        async with session.post(url, headers=headers, json=payload) as resp:
            if resp.status != 200:
                err = await resp.text()
                print(f"ElevenLabs error {resp.status}: {err}", file=sys.stderr)
                sys.exit(1)
            pcm_24k = await resp.read()

    # 24kHz PCM s16le → 16kHz PCM s16le (Speechmatics-friendly)
    samples_24k = np.frombuffer(pcm_24k, dtype=np.int16)
    num_16k = int(round(len(samples_24k) * 16000 / 24000))
    samples_16k = scipy_signal.resample(samples_24k, num_16k).astype(np.int16)

    with wave.open(str(OUT_PATH), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples_16k.tobytes())

    duration = len(samples_16k) / 16000
    print(f"Wrote {OUT_PATH}")
    print(f"  duration: {duration:.2f}s")
    print(f"  bytes: {len(samples_16k.tobytes())}")
    print(f"  text: {TEXT!r}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
