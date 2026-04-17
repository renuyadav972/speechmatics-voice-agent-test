"""FastAPI server for the Pipecat voice agent.

Handles Plivo webhooks and WebSocket audio streaming,
delegating to pipecat_bot.bot.run_bot() for pipeline execution.

Usage:
    SSL_CERT_FILE=$(uv run python -c "import certifi; print(certifi.where())") \
      STT_BACKEND=speechmatics uv run python -m pipecat_bot.server
"""

from __future__ import annotations

import base64
import contextlib
import json
import os

import plivo
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from loguru import logger
from plivo import plivoxml

from pipecat_bot.bot import run_bot
from utils import normalize_phone_number

load_dotenv()

SERVER_PORT = int(os.getenv("SERVER_PORT", "8000"))
PLIVO_AUTH_ID = os.getenv("PLIVO_AUTH_ID", "")
PLIVO_AUTH_TOKEN = os.getenv("PLIVO_AUTH_TOKEN", "")
PLIVO_PHONE_NUMBER = os.getenv("PLIVO_PHONE_NUMBER", "")
PUBLIC_URL = os.getenv("PUBLIC_URL", "")

app = FastAPI(title="Speechmatics Test — Pipecat Agent")


def configure_plivo_webhooks() -> bool:
    """Configure Plivo phone number with webhook URLs."""
    if not all([PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN, PLIVO_PHONE_NUMBER, PUBLIC_URL]):
        missing = [k for k, v in {
            "PLIVO_AUTH_ID": PLIVO_AUTH_ID,
            "PLIVO_AUTH_TOKEN": PLIVO_AUTH_TOKEN,
            "PLIVO_PHONE_NUMBER": PLIVO_PHONE_NUMBER,
            "PUBLIC_URL": PUBLIC_URL,
        }.items() if not v]
        logger.warning(f"Skipping Plivo auto-config. Missing: {', '.join(missing)}")
        return False

    try:
        client = plivo.RestClient(auth_id=PLIVO_AUTH_ID, auth_token=PLIVO_AUTH_TOKEN)
        app_name = "Speechmatics_Pipecat_Agent"
        answer_url = f"{PUBLIC_URL}/answer"
        hangup_url = f"{PUBLIC_URL}/hangup"

        apps = client.applications.list()
        existing_app = None
        for app_obj in apps["objects"]:
            if app_obj["app_name"] == app_name:
                existing_app = app_obj
                break

        if existing_app:
            client.applications.update(
                app_id=existing_app["app_id"],
                answer_url=answer_url, answer_method="POST",
                hangup_url=hangup_url, hangup_method="POST",
            )
            app_id = existing_app["app_id"]
        else:
            response = client.applications.create(
                app_name=app_name,
                answer_url=answer_url, answer_method="POST",
                hangup_url=hangup_url, hangup_method="POST",
            )
            app_id = response["app_id"]

        phone_number = normalize_phone_number(PLIVO_PHONE_NUMBER)
        client.numbers.update(number=phone_number, app_id=app_id)
        logger.info(f"Plivo webhooks configured for +{phone_number}: {answer_url}")
        return True
    except Exception as e:
        logger.error(f"Plivo config failed: {e}")
        return False


@app.get("/")
async def health():
    return {"status": "ok", "service": "speechmatics-pipecat-agent"}


@app.get("/answer")
@app.post("/answer")
async def answer(request: Request, CallUUID: str = Query(""), From: str = Query(""), To: str = Query("")):
    call_uuid, from_number, to_number = CallUUID, From, To
    if request.method == "POST":
        try:
            form = await request.form()
            call_uuid = call_uuid or str(form.get("CallUUID", ""))
            from_number = from_number or str(form.get("From", ""))
            to_number = to_number or str(form.get("To", ""))
        except Exception:
            pass

    logger.info(f"Incoming call: {call_uuid} from={from_number} to={to_number}")

    body_b64 = base64.b64encode(json.dumps({
        "call_uuid": call_uuid, "from": from_number, "to": to_number,
    }).encode()).decode()

    host = request.headers.get("host", f"localhost:{SERVER_PORT}")
    proto = "wss" if request.url.scheme == "https" else "ws"
    ws_url = f"{proto}://{host}/ws?body={body_b64}"

    resp = plivoxml.ResponseElement()
    resp.add(plivoxml.StreamElement(ws_url, bidirectional=True, keepCallAlive=True,
                                    contentType="audio/x-mulaw;rate=8000"))
    return Response(content=resp.to_string(), media_type="application/xml")


@app.post("/hangup")
async def hangup(request: Request):
    try:
        form = await request.form()
        logger.info(f"Call ended: {form.get('CallUUID')} duration={form.get('Duration')}s")
    except Exception:
        pass
    return Response(content="OK", media_type="text/plain")


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket, body: str = Query("")):
    await websocket.accept()
    logger.info("WebSocket accepted")

    call_data = {}
    if body:
        with contextlib.suppress(Exception):
            call_data = json.loads(base64.b64decode(body).decode())

    try:
        start_data = await websocket.receive_text()
        start_msg = json.loads(start_data)
        if start_msg.get("event") != "start":
            await websocket.close()
            return

        start_info = start_msg.get("start", {})
        call_data["call_id"] = start_info.get("callId", call_data.get("call_uuid", "unknown"))
        call_data["stream_id"] = start_info.get("streamId", "")
        logger.info(f"Stream started: call_id={call_data['call_id']}")

        await run_bot(websocket, call_data)

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        with contextlib.suppress(Exception):
            await websocket.close()


def main():
    logger.info(f"Starting Pipecat voice agent on port {SERVER_PORT}")
    if PLIVO_PHONE_NUMBER and PUBLIC_URL:
        configure_plivo_webhooks()
    uvicorn.run("pipecat_bot.server:app", host="0.0.0.0", port=SERVER_PORT, log_level="info")


if __name__ == "__main__":
    main()
