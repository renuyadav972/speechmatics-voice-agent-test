# Post drafts — Speechmatics Voice Agent API Preview

## LinkedIn

Got early access to Speechmatics' new Voice Agent API — an STT service built specifically for voice agents instead of general transcription.

The interesting part isn't the transcription itself. It's that they've moved turn detection server-side and exposed it as a real-time prediction signal.

When your user is speaking, the API streams an EndOfTurnPrediction with a predicted_wait countdown. During mid-sentence speech it sits around 0.85s. Right before a natural endpoint it drops to 0.01s — roughly 150-300ms before the deterministic EndOfTurn event fires. That's enough lead time to speculatively kick off your LLM call before the user finishes speaking.

They offer four profiles (agile/adaptive/smart/external) that trade off speed vs accuracy. The smart profile runs a server-side ML acoustic model — conceptually the same thing you'd build locally with something like Pipecat's Smart Turn, but hosted and maintained by Speechmatics.

I tested it on a real Plivo phone call against a baseline Deepgram pipeline. Same LLM (Gemini 2.0 Flash), same TTS (ElevenLabs), same telephony. The turn detection signals worked as advertised. Transcription accuracy on 8kHz telephony audio needs improvement — some mangled transcripts and unnecessary turn splits — but this is a preview build and the architecture is sound.

The speculative-kickoff pattern this enables is where voice agent latency optimization is heading. Instead of waiting for silence → final transcript → LLM, you overlap inference with the tail end of speech. Whether it's Speechmatics doing it server-side or you doing it locally with Smart Turn, that's the direction.

---

## X

Tested Speechmatics' new Voice Agent API — STT built for voice agents with server-side turn prediction. Streams a real-time "predicted_wait" countdown you can use to speculatively kick off LLM inference before the user finishes speaking. Turn detection architecture is solid. Accuracy needs work on 8kHz telephony.
