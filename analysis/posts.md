# Post drafts — Speechmatics Voice Agent API Preview

## LinkedIn

Got early access to Speechmatics' Voice Agent API preview — STT built specifically for voice agents, with turn detection baked into the server instead of something you bolt on locally.

I tested it on real Plivo phone calls against a Deepgram Nova-2 baseline. Same LLM (Gemini 2.0 Flash), same TTS (ElevenLabs), same telephony. Only the STT changed.

Here's what I found.

The interesting bit is the turn detection architecture. The server streams an EndOfTurnPrediction signal with a predicted_wait countdown while the user is still speaking. Mid-sentence it reads around 0.85s. Right before a natural endpoint it drops to 0.01. That gives you roughly 150-300ms of lead time to speculatively start your LLM call before the user finishes speaking. No other STT vendor exposes this in their API right now.

I implemented the speculative kickoff. It didn't work — predicted_wait dips below the threshold on natural mid-sentence pauses (breaths, hesitations), so 3 of 4 turns fired too early with incomplete text. You need to gate it on their SmartTurnResult acoustic prediction as a second signal, not just use predicted_wait alone. That's worth building but it's not trivial.

The bigger discovery was a config parameter. The smart profile's default endpointing delay on 8kHz phone audio was 3-5 seconds. On a phone call, that feels like the line is dead. Setting max_delay=1.0 in the transcription config dropped it to a median of 1.3 seconds with clean transcription. That one line made the difference between unusable and viable.

Their adaptive profile was too aggressive for natural speech — fragmented one question across four separate turns. Smart profile with max_delay=1.0 was the only configuration that produced both clean transcripts and acceptable latency.

Bottom line: the turn detection signals are the real differentiator. The transcription quality on 8kHz telephony is roughly comparable to Deepgram Nova-2. If they document max_delay as a first-class tuning knob for telephony and you implement SmartTurnResult-gated speculative kickoff, this could be the fastest voice agent STT pipeline available. Right now it needs that tuning work to get there.

---

## X

Tested Speechmatics' Voice Agent API on real phone calls. Default smart profile has 3-5s endpointing delay on 8kHz audio. Setting max_delay=1.0 drops it to 1.3s median. Their predicted_wait signal for speculative LLM kickoff is the right idea but needs SmartTurnResult gating — fires false on mid-sentence pauses alone.
