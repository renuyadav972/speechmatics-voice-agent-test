# speechmatics-voice-agent-test

Test rig for the Speechmatics Voice Agent API preview, forked from
[`python-agents-examples/gemini-deepgram-elevenlabs-native/inbound`](https://github.com/renuyadav972/python-agents-examples/tree/main/gemini-deepgram-elevenlabs-native).

Plan: `~/.claude/plans/fancy-crunching-dream.md`

## Phases

- **Phase 0** — unmodified Deepgram baseline call, capture timing
- **Phase 1** — `scripts/speechmatics_smoke.py` against agile/adaptive/smart profiles
- **Phase 2** — `inbound/speechmatics_client.py` wrapper
- **Phase 3** — swap `DeepgramSTT` → `SpeechmaticsSTT` in `inbound/agent.py`
- **Phase 4** — real Plivo calls per profile, log per-turn metrics to `runs/`
- **Phase 5** — `analysis/analysis.md` + `analysis/posts.md`

## Run (Phase 0 baseline)

```bash
cd /Users/renu/projects/speechmatics-voice-agent-test
uv sync
ngrok http 8000        # in another terminal — copy the https URL into .env PUBLIC_URL
uv run python -m inbound.server
# call +1 832-241-9146 from your cell
```

## Security

`.env` is gitignored. The credentials currently in `.env` were shared in chat
during setup — rotate all of them after this test wraps up.
