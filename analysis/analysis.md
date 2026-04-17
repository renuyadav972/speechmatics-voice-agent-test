# Speechmatics Voice Agent API — Preview Test Analysis

**Dates:** April 9 + April 15, 2026
**API:** Speechmatics Voice Agent STT (closed preview)
**Baseline:** Deepgram Nova-2 (phonecall model)

## Test setup

Both calls used the same LLM (Gemini 2.0 Flash), TTS (ElevenLabs Rachel, eleven_flash_v2_5), VAD (Silero), and telephony (Plivo over PSTN). The only variable was the STT backend and how turn detection works.

| Component | Deepgram call | Speechmatics call |
|---|---|---|
| STT | Nova-2-phonecall, `interim_results=false` | Voice Agent API, smart/adaptive profile |
| Turn detection | Silence-based (Deepgram internal endpoint) | ML acoustic prediction (SmartTurnResult) + adaptive silence |
| Sample rate | 8kHz PCM | 8kHz PCM |

**Important caveat:** Deepgram was running Nova-2 (not the latest Nova-3), and had no semantic turn detection (no Smart Turn v3). The fair Deepgram comparison would be Nova-3 + Smart Turn v3, which lives in a different codebase (the Pipecat-based turn-detection-demo). This test evaluates Speechmatics' Voice Agent API against a basic Deepgram pipeline, not against Deepgram's best available setup.

## What the Voice Agent API actually does

This isn't a drop-in replacement for Speechmatics' standard real-time transcription API. It's a higher-level abstraction built specifically for voice agents. Three things are genuinely new:

### 1. Server-side turn detection

The API manages the entire turn lifecycle. You get `StartOfTurn` when someone starts talking, `AddPartialSegment` for interim text, `AddSegment` for finals, and `EndOfTurn` when the server decides the user is done. You trigger your LLM call on `EndOfTurn` instead of building your own silence timer or VAD pipeline.

Four profiles control how aggressively the server endpoints:

| Profile | How it endpoints | Our finding |
|---|---|---|
| agile | Pure silence detection | Over-segmented badly: split a single sentence into 6 turns |
| adaptive | Adapts to speaker pace | Splits mid-sentence on real phone speech — unusable for natural conversation |
| smart | Adaptive + ML acoustic model | Best grouping, but default config has 3-5s endpointing delay on 8kHz telephony |
| external | You call `ForceEndOfUtterance` | Full manual control, didn't test |

### 2. EndOfTurnPrediction — the speculative-kickoff signal

While the user is still speaking, the server streams `EndOfTurnPrediction` events with a `predicted_wait` field (in seconds). In our Phase 1 smoke test:

- During active speech: `predicted_wait=0.85` (user is mid-sentence)
- Right before the endpoint: `predicted_wait=0.05` then `0.01`
- Then `EndOfTurn` fires ~150-300ms later

In theory, you can speculatively kick off the LLM call when `predicted_wait` drops below a threshold before the deterministic endpoint arrives. We implemented and tested this (see "Speculative LLM kickoff" section below). It doesn't work with `predicted_wait` alone.

### 3. SmartTurnResult — server-side Smart Turn

On the smart profile, the server runs an acoustic model that predicts whether the user's turn is actually over. In Phase 1:

- Mid-sentence: `prediction=False, probability=0.294`
- At a natural sentence end: `prediction=True, probability=0.975`

This is conceptually the same thing as Smart Turn v3 in our Pipecat turn-detection-demo, but run server-side. The tradeoff: you save the local compute and model complexity, but you're dependent on Speechmatics' model quality and can't tune it.

## The `max_delay` discovery

The biggest finding from this test wasn't about profiles or speculative kickoff. It was a single configuration parameter.

### Problem: default smart profile has 3-5s endpointing delay on phone audio

With default config, the smart profile took 3.8-5.2 seconds between the user stopping speech and the STT callback firing. On a phone call, that feels like the line is dead. Users hang up.

| Turn | user_stop to STT | Transcript |
|---|---|---|
| 0 | 3.79s | "I'd like to" |
| 1 | 5.18s | "I would like to plan a trip to Japan." |

### Fix: `transcription_config.max_delay=1.0`

Adding `max_delay: 1.0` to the `StartRecognition` payload's `transcription_config` caps how long the server buffers before emitting a final. This dropped endpointing latency from 3-5s to ~1-1.5s while preserving transcription accuracy:

**Smart + max_delay=1.0 (6-turn call, 108s):**

| Turn | user_stop to STT | stt to LLM | LLM to TTS | Transcript |
|---|---|---|---|---|
| 0 | 0.35s | 0.73s | 0.30s | "I like to play a trip to Japan." |
| 1 | 4.27s | 0.73s | 0.35s | "Like, what is the best time to visit?" |
| 2 | 1.40s | 0.77s | 0.43s | "What about Tokyo?" |
| 3 | 1.15s | 0.73s | 0.44s | "Expensive. Tokyo or Osaka?" |
| 4 | 0.87s | 0.95s | 0.62s | "Recommendations." |
| 5 | 1.48s | 0.76s | 0.44s | "Thank you so much. That's all for now." |

**Median endpointing: ~1.3s.** Clean transcripts. Gemini answered every question correctly. This is the configuration that makes the Voice Agent API usable on telephony.

Turn 1's 4.27s outlier coincided with filler speech ("Like, ..."). The ML model may take longer to confirm end-of-turn after disfluencies, which is actually the correct behavior — it's being cautious about hesitation fillers.

### Probing lower: max_delay=0.7

Pushed max_delay down to 0.7 (the documented minimum for Speechmatics' classic RT API):

| Turn | user_stop to STT | Transcript | Issue |
|---|---|---|---|
| 0 | null | "Analytics." | phantom from greeting echo |
| 1 | 0.45s | "I like to plan a trip to Japan." | clean |
| 2 | 0.56s | "Can you help me understand about." | cut mid-sentence |
| 3 | 4.55s | "What do you mean by carlosdata?" | STT error: "call data" became "carlosdata" |

At 0.7, the behavior degrades toward adaptive-like sentence chopping, plus accuracy issues on fast speech. **1.0 is the sweet spot for 8kHz telephony.**

## Profile comparison on real phone calls

### Adaptive: unusable for natural speech

The adaptive profile fragments natural phone speech. In an 11-turn call, nearly every sentence was chopped mid-phrase:

| What you said | What adaptive captured |
|---|---|
| "I'd like to plan a trip to Japan" | "K I like to." |
| "Can you tell me about the capital of China?" | "Can you tell me more about." |
| "Which is more expensive, Tokyo or Osaka?" | "Which is more expensive? Tokyo and." |
| "What's the best time to visit Japan?" | "Okay. What's the best time?" then "To visit." then "Japan." |
| "Give me food recommendations for Japan" | "What about" then "Recommendations." then "The food in." then "Japan." |

One question fragmented across four turns. Gemini's responses became a loop of "can you tell me more?" because it never received complete sentences. Adaptive's latency was fast (0.4-1.8s) but the transcripts were useless.

3 of 11 turns had `t_user_stopped: null` — EndOfTurn fired without a paired VAD speech-end event, meaning the profile was cutting on internal acoustic signals unrelated to actual speech pauses.

### Smart (default): correct transcription, too slow

Smart without `max_delay` tuning got clean transcripts ("I would like to plan a trip to Japan.") but at 3.8-5.2s endpointing delay. Users experienced this as a dead line and hung up.

### Smart + max_delay=1.0: the viable configuration

See the "max_delay discovery" section above. This is the only configuration that produced both clean transcripts and acceptable latency.

## Speculative LLM kickoff — implemented and tested

We implemented speculative kickoff in `speechmatics_stt.py`: when `EndOfTurnPrediction.predicted_wait` drops below a threshold (0.15s), fire `on_transcript` immediately with the current buffered text, then suppress the subsequent `EndOfTurn` to avoid double-firing.

### Result: 3 of 4 turns were false fires

| Turn | Speculative text | Final text (suppressed) | Correct? |
|---|---|---|---|
| 0 | "I'd like to." | — | false fire: fragment |
| 1 | "Trip to Japan" | "Trip to Japan. Um." | correct: caught the real content |
| 2 | "What can" | "What can I do? I." | false fire: fired on 2-word fragment |
| 3 | "Can I." | — | false fire: fragment |

The problem: `predicted_wait` isn't monotonic. It dips below the threshold during natural mid-sentence pauses (breaths, hesitations) and bounces back up. The speculative handler fires on the dip, Speechmatics' actual ML model (which is smarter) correctly waits — but we've already committed.

### What would fix it

Speculative kickoff needs a second signal gate. Two options:

1. **SmartTurnResult gate:** only fire speculatively when `SmartTurnResult.prediction=True` with high confidence AND `predicted_wait < threshold`. Two-signal AND is much safer than predicted_wait alone.
2. **Threshold hysteresis:** require `predicted_wait` to stay below threshold for N consecutive events (e.g., 3 events in a row) rather than firing on the first dip.

We didn't implement either — the `max_delay=1.0` tuning already achieved a usable 1.3s median latency, and the speculative optimization (which targets the last 150-300ms of that) isn't worth the accuracy risk without more engineering.

**Bottom line on speculative:** the signal exists and the architecture is right, but `predicted_wait` alone isn't reliable enough for production use on 8kHz telephony.

## Barge-in gap

On the final test call, the user spoke after turn 0's response but got no reply. Logs showed VAD detected speech twice (at +23s and +37s into the call) but Speechmatics never emitted an EndOfTurn for either.

Root cause: the agent has no echo cancellation or TTS-mute-during-playback. Gemini's TTS response was still playing when the user spoke, and the mixed audio (user + TTS) confused Speechmatics' turn detection — it couldn't find a clean silence boundary.

This is an architectural gap in the test harness, not a Speechmatics issue. Production voice agents handle this with:
- Muting the STT input stream while TTS plays
- Acoustic echo cancellation (AEC) to subtract the known TTS waveform
- Barge-in detection: interrupt TTS when VAD detects user speech, then unmute STT

Worth noting for anyone reproducing this test setup.

## Accuracy

Both backends had transcription issues on real phone speech:

**Deepgram:**
- Dropped "Thank" from "Thank you so much"
- Split a compound utterance ("Oh, okay. Can you tell me...") into separate turns
- Generally clean for simple sentences

**Speechmatics (smart, max_delay=1.0):**
- "I like to play a trip to Japan" — "plan" became "play" (close phonetic match on 8kHz)
- "Like, what is the best time to visit?" — captured the filler word "Like" but got the question right
- "Expensive. Tokyo or Osaka?" — dropped "which is more" from the beginning but captured the core question
- Clean transcripts on 4 of 6 turns

**Speechmatics (max_delay=0.7):**
- "carlosdata" instead of "call data" — accuracy degrades at lower max_delay

Overall: smart + max_delay=1.0 accuracy is comparable to Deepgram Nova-2 on phone audio. Minor errors on both sides, nothing that prevented Gemini from answering correctly.

## Latency summary

| Configuration | Median STT latency | Transcript quality | Verdict |
|---|---|---|---|
| Deepgram Nova-2 | unmeasurable* | Good | Baseline |
| Speechmatics adaptive | 0.5s | Unusable — fragments every sentence | Do not use |
| Speechmatics smart (default) | 4.5s | Good | Too slow — feels like dead line |
| Speechmatics smart + max_delay=1.0 | **1.3s** | Good | **Viable — the right configuration** |
| Speechmatics smart + max_delay=0.7 | 0.5s | Degraded — cuts + errors | Too aggressive |
| Smart + max_delay=1.0 + speculative | ~0.3s** | Bad — 75% false fires | Needs SmartTurnResult gating |

*Deepgram's endpointing latency is baked into when it sends the final transcript. We can't separate it from the overall STT latency with this measurement setup.

**When speculative fires correctly, which was 1 of 4 turns.

## What you'd need to build on this

If you wanted to ship a production voice agent on the Speechmatics Voice Agent API:

1. **Set `max_delay=1.0`** — this is the single most important configuration for telephony. Without it, the smart profile is unusable on phone audio.
2. **Add barge-in handling** — mute STT during TTS playback, or implement AEC. Without this, multi-turn conversations break when the user speaks during a response.
3. **Turn coalescing** — if two `EndOfTurn` events fire within ~500ms, concatenate the transcripts and send one LLM call instead of two.
4. **Speculative kickoff with SmartTurnResult gating** — don't use `predicted_wait` alone. Gate on `SmartTurnResult.prediction=True` with high confidence, then check `predicted_wait < 0.1`. This would shave ~150-300ms and is the real latency differentiation vs Deepgram.
5. **Audio format** — they accept 8kHz PCM over telephony which is convenient. The "broadcast model quality" note suggests 16kHz might perform better — worth testing with a WebRTC transport.

## Verdict

The Voice Agent API has a genuinely interesting turn detection architecture. The `EndOfTurnPrediction` signal, combined with `SmartTurnResult`, enables a speculative-kickoff pattern that no other STT vendor currently offers in their API. The server-side turn detection removes the need to run a local Smart Turn model.

But out of the box, the default configuration is broken for telephony:
- Adaptive fragments sentences
- Smart defaults to 3-5s endpointing delay
- The documentation doesn't mention `max_delay` as a critical tuning knob for phone audio

Once you set `max_delay=1.0`, smart becomes viable — 1.3s median endpointing with clean transcription. That's competitive with Deepgram + local endpointing, and the speculative-kickoff signal (with proper gating) could push it below 1s.

**Bottom line:** Worth integrating if you can tune it. The turn detection signals are the differentiator, not the transcription quality. Needs better defaults or documentation for the telephony use case. Revisit speculative kickoff with SmartTurnResult gating when you have time for the engineering.

## Appendix: test artifacts

### April 9 runs (Phase 0-3)
- Phase 1 smoke test findings: `runs/phase1/SUMMARY.md`
- Deepgram baseline: `runs/5a97e98b-deepgram.json`, `runs/d26ec313-deepgram.json`, `runs/546f9b55-deepgram.json`
- Smart default: `runs/7c1f8a2d-speechmatics-smart.json`, `runs/b0d67f15-speechmatics-smart.json`, `runs/7fdae20f-speechmatics-smart.json`

### April 15 runs (Phase 4 — profile + tuning comparison)
- Adaptive: `runs/1154db75-speechmatics-adaptive.json` (3 turns), `runs/92a96996-speechmatics-adaptive.json` (11 turns, scripted)
- Smart default: `runs/464c6c83-speechmatics-smart.json` (2 turns, high latency)
- Smart + max_delay=1.0: `runs/a7d1a3aa-speechmatics-smart.json` (6 turns, **best run**)
- Smart + max_delay=0.7: `runs/dd50d980-speechmatics-smart.json` (4 turns, too aggressive)
- Smart + speculative threshold=0.15: `runs/1cea578c-speechmatics-smart.json` (4 turns, 3/4 false fires)
- Smart + max_delay=1.0 (confirmation): `runs/0a4d7866-speechmatics-smart.json` (1 turn, barge-in issue)
