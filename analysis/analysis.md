# Speechmatics Voice Agent API — Preview Test Analysis

**Date:** April 9, 2026
**API:** Speechmatics Voice Agent STT (closed preview)
**Baseline:** Deepgram Nova-2 (phonecall model)

## Test setup

Both calls used the same LLM (Gemini 2.0 Flash), TTS (ElevenLabs Rachel, eleven_flash_v2_5), VAD (Silero), and telephony (Plivo over PSTN). The only variable was the STT backend and how turn detection works.

| Component | Deepgram call | Speechmatics call |
|---|---|---|
| STT | Nova-2-phonecall, `interim_results=false` | Voice Agent API, smart profile |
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
| adaptive | Adapts to speaker pace | Reasonable: 4 turns from the test fixture, sensible grouping |
| smart | Adaptive + ML acoustic model | Best grouping of the three, and adds a `SmartTurnResult` prediction signal |
| external | You call `ForceEndOfUtterance` | Full manual control, didn't test |

### 2. EndOfTurnPrediction — the speculative-kickoff signal

This is the standout feature. While the user is still speaking, the server streams `EndOfTurnPrediction` events with a `predicted_wait` field (in seconds). In our Phase 1 smoke test:

- During active speech: `predicted_wait=0.85` (user is mid-sentence)
- Right before the endpoint: `predicted_wait=0.05` → `0.01`
- Then `EndOfTurn` fires ~150-300ms later

This means you can speculatively kick off the LLM call when `predicted_wait` drops below a threshold (say 0.1s), before the deterministic endpoint arrives. If the prediction is right, you've shaved ~150-300ms off perceived latency. If it's wrong, you discard the partial LLM response. We didn't implement speculative kickoff in this test — that's a follow-up — but the signal is clearly usable.

Deepgram's standard API has nothing equivalent. Their Flux model has some built-in endpointing smarts, and Smart Turn v3 runs a local ML model for the same purpose, but neither streams a countdown signal you can use for speculation.

### 3. SmartTurnResult — server-side Smart Turn

On the smart profile, the server runs an acoustic model that predicts whether the user's turn is actually over. In Phase 1:

- Mid-sentence: `prediction=False, probability=0.294`
- At a natural sentence end: `prediction=True, probability=0.975`

This is conceptually the same thing as Smart Turn v3 in our Pipecat turn-detection-demo, but run server-side by Speechmatics instead of locally. The tradeoff: you save the local compute and model complexity, but you're dependent on Speechmatics' model quality and can't tune it.

## Latency comparison

### Per-turn breakdown (best call from each)

**Deepgram (9 turns, 79s call):**

| Turn | vad→stt | stt→llm | llm→tts | Transcript |
|---|---|---|---|---|
| 0 | - | 803ms | 286ms | Hi, Alex. Can you help me with something? |
| 1 | - | 642ms | 279ms | What's the capital of France? |
| 2 | - | 718ms | 340ms | And what's the population of that city? |
| 4 | - | 668ms | 387ms | How does it compare to New York? |
| 8 | - | 817ms | 385ms | You so much for chatting with me. |

*Note: vad→stt is mostly missing or unreliable for Deepgram due to a measurement artifact — Deepgram's transcript callback fires before VAD's speech_ended event, so the timestamps don't pair correctly. The stt→llm and llm→tts numbers are accurate since both are measured after the callback.*

**Speechmatics smart (5 turns, 77s call):**

| Turn | vad→stt | stt→llm | llm→tts | Perceived | Transcript |
|---|---|---|---|---|---|
| 0 | 556ms | 766ms | 348ms | 1670ms | Wanted to know what's the capital of France? |
| 2 | 714ms | 713ms | 305ms | 1732ms | Of Paris. |
| 3 | 24ms | 710ms | 344ms | 1077ms | And her |
| 4 | 424ms | 931ms | 842ms | 2197ms | How do you compare Paris to New York? |

**Median perceived latency (Speechmatics): 1701ms** — this is the wall-clock time from user-stops-speaking to first audio output, and includes endpointing delay + LLM + TTS. We can't produce a comparable number for Deepgram due to the measurement artifact.

### Stage breakdown (median)

| Stage | Deepgram | Speechmatics | Notes |
|---|---|---|---|
| Endpointing (vad→stt) | unmeasurable* | 490ms | Speechmatics' server-side endpoint decision |
| LLM (stt→llm) | 668ms | 716ms | Same Gemini 2.0 Flash — within noise |
| TTS (llm→tts) | 340ms | 348ms | Same ElevenLabs — within noise |

*Deepgram's endpointing latency is baked into when it sends the final transcript. We can't separate it from the overall STT latency with this measurement setup.

## Accuracy

Both backends had transcription issues on real phone speech:

**Deepgram:**
- Dropped "Thank" from "Thank you so much" → "You so much for chatting with me"
- Split a compound utterance ("Oh, okay. Can you tell me...") into separate turns
- Generally clean for simple sentences

**Speechmatics:**
- "And her" — completely mangled (user likely said "And how does it compare" or similar)
- "Of Paris" split as a separate turn from "And what's the population"
- "Wanted to know" — added words the user didn't say (user said "What's the capital...")
- Lost the beginning of one sentence ("About the. Of France." in the short call)

Speechmatics had more noticeable accuracy issues on this test. Whether that's inherent to the preview model or a function of 8kHz telephony audio quality is unclear — their docs mention "broadcast model quality" which suggests it may be optimized for higher-fidelity audio.

## Turn splitting behavior

The smart profile was generally good at grouping complete thoughts, but still split a few multi-clause sentences ("And what's the population of Paris" became two turns). In Phase 1's synthetic audio test, smart kept "yesterday but I haven't" together where adaptive split it — so the quality varies with the audio input.

For a production voice agent, the split-turn issue is important because each partial turn triggers a separate LLM call. "And what's the population?" followed by "Of Paris." means two Gemini calls instead of one, with the first producing a confused response.

## What you'd need to build on this

If you wanted to ship a production voice agent on the Speechmatics Voice Agent API:

1. **Speculative LLM kickoff** — consume `EndOfTurnPrediction`, start the LLM call when `predicted_wait` drops below 0.1s with the latest partial text, discard if the prediction was wrong. This is where the real latency win lives.
2. **Turn coalescing** — if two `EndOfTurn` events fire within ~500ms, concatenate the transcripts and send one LLM call instead of two. Handles the split-turn issue.
3. **Profile selection** — smart is the right default for most conversations. Agile is unusable for anything beyond push-to-talk. Adaptive is a safe fallback if smart has issues.
4. **Audio format** — they accept 8kHz PCM over telephony which is convenient (no resampling from Plivo's native format). The "broadcast model quality" note suggests 16kHz might perform better — worth testing with a WebRTC transport.

## Verdict

The Voice Agent API's **turn detection architecture is genuinely interesting** — the `EndOfTurnPrediction` countdown signal is something you can't get from Deepgram's standard API, and it enables a speculative-kickoff pattern that could shave 150-300ms off perceived latency. The server-side SmartTurnResult removes the need to run a local Smart Turn model.

The **transcription accuracy on 8kHz telephony needs work** for a preview build. The mangled transcript ("And her") and added words ("Wanted to know") would be dealbreakers in production. Worth re-testing on 16kHz WebRTC audio to see if the model performs better at higher fidelity.

**Bottom line:** The turn detection signals are worth integrating. The transcription quality isn't production-ready on telephony audio yet — but this is a closed preview, and the smart-turn architecture is the right bet for where voice agent STT is heading. Test again when they ship a telephony-optimized model.

## Appendix: test artifacts

- Phase 1 smoke test findings: `runs/phase1/SUMMARY.md`
- Deepgram call JSON: `runs/5a97e98b-b728-4073-9ecc-ba20fbdc9325-deepgram.json`
- Speechmatics call JSON: `runs/7c1f8a2d-bb4c-4985-bd80-9a8ed4e19355-speechmatics-smart.json`
- Full server logs: `logs/deepgram-server.log`, `logs/speechmatics-smart-server.log`
