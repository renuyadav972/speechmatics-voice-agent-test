"""Speechmatics Voice Agent API smoke test.

Streams fixtures/sample.wav to wss://preview.rt.speechmatics.com/v2/agent/<profile>
and prints every server message with wall-clock and audio-relative timestamps.

Goals:
- Confirm auth + connection work
- See the actual sequence of StartOfTurn / AddPartialSegment / AddSegment /
  EndOfTurn / EndOfTurnPrediction events
- Measure first-partial latency, first-final latency, end-of-turn latency
- Compare what each profile (agile/adaptive/smart) emits on the same input

Usage:
    uv run python scripts/speechmatics_smoke.py                      # default: adaptive
    uv run python scripts/speechmatics_smoke.py --profile smart
    uv run python scripts/speechmatics_smoke.py --profile agile --profile adaptive --profile smart
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import wave
from pathlib import Path

import websockets
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ["SPEECHMATICS_API_KEY"]
WS_BASE = "wss://preview.rt.speechmatics.com/v2/agent"
FIXTURE = Path(__file__).parent.parent / "fixtures" / "sample.wav"

# 20ms chunks at 16kHz mono s16le = 16000 * 0.02 * 2 bytes = 640 bytes
CHUNK_BYTES = 640
CHUNK_INTERVAL = 0.02  # real-time pacing


def load_pcm() -> tuple[bytes, int]:
    """Load fixture WAV → raw PCM bytes + sample rate. Validates format."""
    with wave.open(str(FIXTURE), "rb") as wf:
        if wf.getnchannels() != 1:
            sys.exit(f"fixture must be mono, got {wf.getnchannels()} channels")
        if wf.getsampwidth() != 2:
            sys.exit(f"fixture must be s16, got {wf.getsampwidth()} bytes/sample")
        sr = wf.getframerate()
        if sr not in (8000, 16000):
            sys.exit(f"fixture sample rate must be 8000 or 16000, got {sr}")
        return wf.readframes(wf.getnframes()), sr


async def run_profile(profile: str, pcm: bytes, sample_rate: int) -> None:
    print(f"\n{'=' * 70}")
    print(f"PROFILE: {profile}")
    print(f"{'=' * 70}")

    url = f"{WS_BASE}/{profile}"
    headers = {"Authorization": f"Bearer {API_KEY}"}

    start_recognition = {
        "message": "StartRecognition",
        "audio_format": {
            "type": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": sample_rate,
        },
        "transcription_config": {
            "language": "en",
        },
    }

    t0 = time.monotonic()  # session start (used for relative timestamps)
    first_partial_t: float | None = None
    first_final_t: float | None = None
    first_eot_t: float | None = None
    audio_done_t: float | None = None
    msg_count = 0

    def relt(label: str = "") -> str:
        elapsed = time.monotonic() - t0
        return f"[+{elapsed:6.3f}s {label:>14}]"

    try:
        async with websockets.connect(url, additional_headers=headers) as ws:
            print(f"{relt('connected')} -> {url}")
            await ws.send(json.dumps(start_recognition))
            print(f"{relt('sent')} StartRecognition")

            async def sender() -> None:
                nonlocal audio_done_t
                offset = 0
                while offset < len(pcm):
                    chunk = pcm[offset : offset + CHUNK_BYTES]
                    await ws.send(chunk)
                    offset += CHUNK_BYTES
                    await asyncio.sleep(CHUNK_INTERVAL)
                audio_done_t = time.monotonic() - t0
                print(f"{relt('audio_done')} sent {len(pcm)} bytes")
                await ws.send(json.dumps({"message": "EndOfStream", "last_seq_no": offset // CHUNK_BYTES}))
                print(f"{relt('sent')} EndOfStream")

            async def receiver() -> None:
                nonlocal first_partial_t, first_final_t, first_eot_t, msg_count
                async for raw in ws:
                    msg_count += 1
                    elapsed = time.monotonic() - t0
                    if isinstance(raw, bytes):
                        print(f"{relt('binary')} ({len(raw)} bytes)")
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        print(f"{relt('non-json')} {raw[:120]}")
                        continue

                    mtype = msg.get("message", "?")

                    # Latency markers
                    if mtype == "AddPartialSegment" and first_partial_t is None:
                        first_partial_t = elapsed
                    if mtype == "AddSegment" and first_final_t is None:
                        first_final_t = elapsed
                    if mtype == "EndOfTurn" and first_eot_t is None:
                        first_eot_t = elapsed

                    # Compact per-message print
                    if mtype in ("AddPartialSegment", "AddSegment"):
                        segs = msg.get("segments", [])
                        text = " ".join(s.get("text", "") for s in segs)
                        eou = any(s.get("is_eou") for s in segs)
                        marker = "FINAL" if mtype == "AddSegment" else "partial"
                        eou_tag = " [EOU]" if eou else ""
                        print(f"{relt(marker)}{eou_tag} {text!r}")
                    elif mtype == "StartOfTurn":
                        print(f"{relt('StartOfTurn')} turn_id={msg.get('turn_id')}")
                    elif mtype == "EndOfTurn":
                        meta = msg.get("metadata", {})
                        print(
                            f"{relt('EndOfTurn')} turn_id={msg.get('turn_id')} "
                            f"start={meta.get('start_time')} end={meta.get('end_time')}"
                        )
                    elif mtype == "EndOfTurnPrediction":
                        print(
                            f"{relt('EoTPrediction')} turn_id={msg.get('turn_id')} "
                            f"predicted_wait={msg.get('predicted_wait')}"
                        )
                    elif mtype == "SmartTurnResult":
                        pred = msg.get("prediction", {})
                        print(
                            f"{relt('SmartTurn')} prediction={pred.get('prediction')} "
                            f"prob={pred.get('probability')}"
                        )
                    elif mtype in ("SpeechStarted", "SpeechEnded"):
                        print(f"{relt(mtype)}")
                    elif mtype == "RecognitionStarted":
                        print(f"{relt('RecogStarted')}")
                    elif mtype == "EndOfTranscript":
                        print(f"{relt('EndOfTranscript')}")
                        return
                    elif mtype == "AudioAdded":
                        pass  # too noisy
                    else:
                        # Unknown / less common — print compact JSON
                        print(f"{relt(mtype)} {json.dumps(msg, separators=(',', ':'))[:200]}")

            await asyncio.gather(sender(), receiver())

    except websockets.exceptions.WebSocketException as e:
        print(f"\nWebSocket error: {e}", file=sys.stderr)
        return
    except Exception as e:
        print(f"\nFatal: {type(e).__name__}: {e}", file=sys.stderr)
        return

    print(f"\n--- {profile} summary ---")
    print(f"  total messages received:  {msg_count}")
    print(f"  audio duration sent:      {len(pcm) / sample_rate / 2:.3f}s")
    if audio_done_t:
        print(f"  time to send all audio:   {audio_done_t:.3f}s")
    print(f"  first partial at:         {first_partial_t:.3f}s" if first_partial_t else "  first partial:            (none)")
    print(f"  first final at:           {first_final_t:.3f}s" if first_final_t else "  first final:              (none)")
    print(f"  first EndOfTurn at:       {first_eot_t:.3f}s" if first_eot_t else "  first EndOfTurn:          (none)")
    if first_eot_t and audio_done_t:
        print(f"  EoT minus audio_done:     {first_eot_t - audio_done_t:+.3f}s")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="append", choices=["agile", "adaptive", "smart", "external"])
    args = ap.parse_args()
    profiles = args.profile or ["adaptive"]

    pcm, sr = load_pcm()
    print(f"loaded fixture: {FIXTURE.name}  {len(pcm)} bytes  {sr} Hz  "
          f"{len(pcm) / sr / 2:.2f}s")

    for profile in profiles:
        await run_profile(profile, pcm, sr)


if __name__ == "__main__":
    asyncio.run(main())
