"""Pipe fixtures/sample.wav through SpeechmaticsSTT and verify on_transcript fires.

Phase 2 verification: the wrapper should produce N clean transcripts where N
matches the # of turns the smoke test reported for the same profile.
"""

from __future__ import annotations

import asyncio
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from inbound.speechmatics_stt import SpeechmaticsSTT  # noqa: E402

FIXTURE = ROOT / "fixtures" / "sample.wav"
CHUNK_BYTES = 640  # 20ms @ 16kHz s16le mono
CHUNK_INTERVAL = 0.02


async def main() -> None:
    profile = sys.argv[1] if len(sys.argv) > 1 else "smart"

    transcripts: list[str] = []
    predictions: list[float] = []

    async def on_transcript(text: str) -> None:
        transcripts.append(text)
        print(f"  [transcript {len(transcripts)}] {text!r}")

    async def on_prediction(wait: float) -> None:
        predictions.append(wait)

    stt = SpeechmaticsSTT(
        on_transcript=on_transcript,
        on_prediction=on_prediction,
        profile=profile,
        sample_rate=16000,  # fixture is 16kHz
    )

    print(f"profile={profile}")
    await stt.connect()

    with wave.open(str(FIXTURE), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())

    # Stream in real-time chunks
    offset = 0
    while offset < len(pcm):
        await stt.send_audio(pcm[offset : offset + CHUNK_BYTES])
        offset += CHUNK_BYTES
        await asyncio.sleep(CHUNK_INTERVAL)

    # Wait for trailing finals before closing
    await asyncio.sleep(2.0)
    await stt.close()

    print()
    print(f"total transcripts: {len(transcripts)}")
    print(f"total predictions seen: {len(predictions)}")
    if predictions:
        print(f"  prediction range: min={min(predictions):.2f} max={max(predictions):.2f}")


if __name__ == "__main__":
    asyncio.run(main())
