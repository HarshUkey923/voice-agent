"""
Scripted phone agent: Plivo  <->  this server  <->  Gemini Live

- Checks every answer (name, email, phone, address) and keeps asking until nothing required is missing.
- If we already have data on file for the person being called (contacts.json), it first reads each
  value back and asks "is that correct?". "Yes" keeps it. Only on "no" does it ask for the value, which replaces the old one.

Run:  python -m uvicorn plivo_agent:app --port 8001
Then, in another terminal:  python make_call_plivo.py
"""
import asyncio
import base64
import json
import os
import re
import time
from datetime import datetime
from urllib.parse import parse_qs

import audioop  # built into Python 3.12 (Python 3.13+: pip install audioop-lts)
import plivo
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types

from validators import speakable, validate

load_dotenv()

MODEL = "gemini-4-live"
VOICE = "Aoede"
MAX_ATTEMPTS = 3  # tries per field before it is saved and flagged "needs_review"
CONTACTS_FILE = os.environ.get("CONTACTS_FILE", "contacts.json")  # data we already have
CONFIRM_ON_FILE_FIRST = True  # confirm everything we already have first, then ask for what is missing
CALL_CONTACTS = {}  # CallUUID -> number we called (backup for the stream header)
NUDGE_AFTER = 4.0  # seconds of silence after a tool result before we nudge the model to speak
CLOSING_TIMEOUT = 25.0  # after everything is collected, hang up after this long even if the model never finishes
BACKGROUND = set()  # keeps references to background tasks so they are not garbage collected
LAST_CONTACT = {"digits": None, "at": 0.0}  # last number /answer was asked about (second backup)

# ----------------------------------------------------------------------
# EDIT THIS PART: your script.
#   field    = the JSON key
#   type     = name | email | phone | address | text   (decides how it is checked)
#   required = False lets the caller decline that question (default True)
#   label    = how the field is called out loud (default: the field name)
# ----------------------------------------------------------------------
PERSONA = (
    "You are a friendly, professional voice assistant on a phone call that you "
    "started. Speak clearly and keep every sentence short."
)
GREETING = "Hello! This is Rasmalai from DhanInfo. I need to check to check a few details."

SCRIPT = [
    {"field": "full_name", "type": "name", "label": "name",
     "question": "What is your full name?"},
    {"field": "email", "type": "email", "label": "email address",
     "question": "What is your email address?"},
    {"field": "phone", "type": "phone", "label": "phone number",
     "question": "What is your phone number?"},
    {"field": "address", "type": "address", "label": "address",
     "question": "What is your full address, including the PIN code?"},
    {"field": "preferred_time", "type": "text", "required": False, "label": "preferred contact time",
     "question": "When is the best time to contact you?"},
]
# ----------------------------------------------------------------------

READ_BACK_HINT = {
    "email": "Spell it out letter by letter, saying 'at' and 'dot'.",
    "phone": "Read it digit by digit, in small groups.",
    "address": "Read the whole address.",
}

FIELDS = [s["field"] for s in SCRIPT]
FIELD_INFO = {
    s["field"]: {
        "type": s.get("type", "text"),
        "required": s.get("required", True),
        "question": s["question"],
        "label": s.get("label", s["field"].replace("_", " ")),
    }
    for s in SCRIPT
}

gemini = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options={"api_version": "v1beta"},
)
plivo_client = plivo.RestClient(os.environ["PLIVO_AUTH_ID"], os.environ["PLIVO_AUTH_TOKEN"])

app = FastAPI()


def public_host():
    return os.environ["PUBLIC_HOST"].replace("https://", "").replace("http://", "").strip("/")


def build_instruction():
    steps = "\n".join(
        f'{i}. {FIELD_INFO[s["field"]]["label"]} [{s["field"]}]'
        + ("" if FIELD_INFO[s["field"]]["required"] else " (optional)")
        for i, s in enumerate(SCRIPT, 1)
    )
    return f"""{PERSONA}

You collect or confirm these details, one at a time, in this order:
{steps}

You never decide what to say for a field yourself. The opening message and every tool result tell you exactly what to say next. Follow that instruction.

Rules:
- Begin by saying: "{GREETING}" and then follow the instruction in the opening message.
- Handle only one field at a time and wait for the answer.
- Write everything as text for the tools: phone numbers as digits, emails with @ and dots, addresses in full.

When a value is already on file:
- FIRST read the stored value back and ask "Is that correct?" Do NOT ask for the value, and do not ask the question for that field, at this point.
- If the user says yes, call confirm_field and move on. Never ask for that value again.
- ONLY if the user says no, call reject_existing. It tells you what to ask next. Then read the new value back to confirm it and call save_answer, which replaces the stored one.
- If the user says they are not the person we are calling for, apologise, do not read out any other stored details, and call end_conversation with user_wants_to_stop set to true.

When nothing is on file for a field:
- Ask the question the tool gives you. Before saving a name, email, phone number or address, read it back (spell out emails) and ask the user to confirm. Fix it if they correct you.
- Then call save_answer. The tool checks the value. If it returns an error, tell the user briefly what is wrong and ask again for just that part. Never claim a value was saved when the tool returned an error.

General:
- If the user volunteers information for a later field, confirm it and save it, and do not ask about that field again.
- Required fields must be completed. If the user dodges one, politely ask again. An optional field may be declined: then call skip_field.
- If the user goes off-topic, reply briefly and return to the current field.
- When the tool says all_done, thank the user, say goodbye, then call end_conversation.
- If the user clearly wants to stop the call early, say goodbye and call end_conversation with user_wants_to_stop set to true."""


TOOLS = [{
    "function_declarations": [
        {
            "name": "save_answer",
            "description": "Save a NEW or CORRECTED value for one field (replaces any stored value). The value is validated; an error means it was NOT saved.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {"type": "string", "description": f"One of: {', '.join(FIELDS)}"},
                    "value": {"type": "string", "description": "The user's answer, written as text."},
                },
                "required": ["field", "value"],
            },
        },
        {
            "name": "reject_existing",
            "description": "The user said the value we have on file is NOT correct. Returns what to ask next.",
            "parameters": {
                "type": "object",
                "properties": {"field": {"type": "string"}},
                "required": ["field"],
            },
        },
        {
            "name": "confirm_field",
            "description": "The user said the value we already had on file is correct. Keeps the stored value.",
            "parameters": {
                "type": "object",
                "properties": {"field": {"type": "string"}},
                "required": ["field"],
            },
        },
        {
            "name": "skip_field",
            "description": "Use only for an OPTIONAL field that the user declines to answer.",
            "parameters": {
                "type": "object",
                "properties": {"field": {"type": "string"}},
                "required": ["field"],
            },
        },
        {
            "name": "end_conversation",
            "description": "End the call. Refused while fields are still missing, unless the user wants to stop.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_wants_to_stop": {
                        "type": "boolean",
                        "description": "True only if the user asked to end the call early or is the wrong person.",
                    }
                },
            },
        },
    ]
}]

CONFIG = types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    system_instruction=build_instruction(),
    tools=TOOLS,
    speech_config=types.SpeechConfig(
        voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)
        )
    ),
    input_audio_transcription=types.AudioTranscriptionConfig(),
    output_audio_transcription=types.AudioTranscriptionConfig(),
)


# ---------------------------------------------------------------- helpers
def parse_extra_headers(text):
    """'a=1;b=2' -> {'a': '1', 'b': '2'}"""
    out = {}
    for pair in (text or "").split(";"):
        if "=" in pair:
            key, value = pair.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def contacts_path():
    """contacts.json in the folder you run the server from, else next to this file."""
    if os.path.isabs(CONTACTS_FILE) or os.path.exists(CONTACTS_FILE):
        return os.path.abspath(CONTACTS_FILE)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONTACTS_FILE)


def phone_key(value):
    """Compare numbers by their last 10 digits, so 9923232979 and +91 99232 32979 match."""
    digits = re.sub(r"\D", "", str(value))
    return digits[-10:] if len(digits) >= 10 else digits


def load_known(contact):
    """Data we already have for this phone number, from contacts.json."""
    if not contact:
        print("[known data] No contact number reached the server, so nothing can be looked up.")
        return {}
    path = contacts_path()
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        print(f"[known data] {path} was not found, so nothing is on file.")
        return {}
    except json.JSONDecodeError as e:
        print(f"[known data] {path} is not valid JSON: {e}")
        return {}

    records = {phone_key(k): v for k, v in raw.items()}
    record = records.get(phone_key(contact))
    if record is None:
        print(f"[known data] No record for {contact}. {path} has records for: {sorted(records)}")
        return {}

    known = {}
    for field, value in record.items():
        if field not in FIELD_INFO or not str(value).strip():
            continue
        ok, result = validate(FIELD_INFO[field]["type"], str(value))
        if ok:
            known[field] = result
        else:  # stale or broken stored data: ask fresh instead of reading it out
            print(f"[known data ignored] {field} = {value!r}: {result}")
    return known


def same_value(a, b):
    """True if two values differ only in case, spacing or punctuation."""
    norm = lambda s: re.sub(r"[\W_]+", " ", str(s)).lower().split()
    return norm(a) == norm(b)


def pending_fields(call):
    todo = [f for f in FIELDS if f not in call["answers"] and f not in call["skipped"]]
    if CONFIRM_ON_FILE_FIRST:
        todo.sort(key=lambda f: f not in call["known"])  # stable: stored values come first
    return todo


def instruction_for(call, field):
    info = FIELD_INFO[field]
    ask = f'Ask: "{info["question"]}", read the new value back to confirm it, then call save_answer.'
    if field in call["known"] and field in call["rejected"]:
        return f'The user said the stored {info["label"]} is wrong. {ask}'
    if field in call["known"]:
        stored = speakable(info["type"], call["known"][field])
        hint = READ_BACK_HINT.get(info["type"], "")
        return (
            f'We already have the {info["label"]} on file: "{stored}". '
            f'Read it back to the user. {hint} Then ask only: "Is that correct?" '
            f'Do not ask for the {info["label"]} itself. '
            f'If they say yes, call confirm_field. '
            f'If they say no, call reject_existing.'
        ).replace("  ", " ")
    note = "" if info["required"] else " This one is optional; the user may decline."
    return f'Now ask: "{info["question"]}".{note}'


def progress(call):
    """What the model is told after every tool call: what's missing and what to do next."""
    pending = pending_fields(call)
    if not pending:
        return {
            "all_done": True,
            "instruction": "Every field is collected. Thank the user, say goodbye, then call end_conversation.",
        }
    nxt = pending[0]
    return {
        "all_done": False,
        "still_missing": pending,
        "next_field": nxt,
        "instruction": instruction_for(call, nxt),
    }


def save_json(call):
    data = {
        "call_uuid": call["call_uuid"],
        "contact": call["contact"],
        "started_at": call["started_at"],
        "complete": not pending_fields(call),
        "answers": call["answers"],
        "confirmed_existing": sorted(call["confirmed"]),
        "corrected": call["corrected"],
        "needs_review": sorted(call["needs_review"]),
        "skipped": sorted(call["skipped"]),
        "still_missing": pending_fields(call),
    }
    with open(call["path"], "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


async def handle_tool(name, args, call):
    if name == "save_answer":
        field = args.get("field")
        value = (args.get("value") or "").strip()
        if field not in FIELD_INFO:
            return {"error": f"Unknown field '{field}'. Valid fields: {FIELDS}"}
        if not value:
            return {"error": "The value was empty. Ask the user again."}

        # validation can do a DNS lookup (email), so keep it off the audio loop
        ok, result = await asyncio.to_thread(validate, FIELD_INFO[field]["type"], value)

        if ok:
            old = call["known"].get(field)
            call["answers"][field] = result
            call["needs_review"].discard(field)
            call["skipped"].discard(field)
            if old is not None:
                if same_value(result, old):  # they said "no", then gave the same value
                    call["confirmed"].add(field)
                    call["corrected"].pop(field, None)
                else:
                    call["corrected"][field] = {"was": old, "now": result}
                    call["confirmed"].discard(field)
            print(f"[saved] {field} = {result}" + (f"   (was {old})" if old and old != result else ""))
            save_json(call)
            return {"result": "saved", "saved_value": result, **progress(call)}

        call["attempts"][field] = call["attempts"].get(field, 0) + 1
        tries = call["attempts"][field]
        print(f"[rejected {tries}/{MAX_ATTEMPTS}] {field} = {value!r}: {result}")
        if tries >= MAX_ATTEMPTS:
            # don't trap the caller in a loop: keep it, but flag it for a human to check
            call["answers"][field] = value
            call["needs_review"].add(field)
            save_json(call)
            return {
                "result": "saved_unverified",
                "note": "Could not verify this value after several tries. It was saved and flagged for review. Move on politely.",
                **progress(call),
            }
        return {"error": result, "attempts_left": MAX_ATTEMPTS - tries}

    if name == "reject_existing":
        field = args.get("field")
        if field not in call["known"]:
            return {"error": f"Nothing is on file for '{field}'. Ask the question and use save_answer."}
        call["rejected"].add(field)
        print(f"[rejected stored value] {field}")
        return {"result": "ok", "instruction": instruction_for(call, field)}

    if name == "confirm_field":
        field = args.get("field")
        if field not in call["known"]:
            return {"error": f"Nothing is on file for '{field}'. Ask the question and use save_answer."}
        call["answers"][field] = call["known"][field]
        call["confirmed"].add(field)
        call["rejected"].discard(field)
        call["skipped"].discard(field)
        call["corrected"].pop(field, None)
        print(f"[confirmed] {field} = {call['known'][field]}")
        save_json(call)
        return {"result": "confirmed", **progress(call)}

    if name == "skip_field":
        field = args.get("field")
        if field not in FIELD_INFO:
            return {"error": f"Unknown field '{field}'."}
        if FIELD_INFO[field]["required"]:
            return {"error": "This field is required. Keep asking politely."}
        call["skipped"].add(field)
        save_json(call)
        return {"result": "skipped", **progress(call)}

    if name == "end_conversation":
        pending = pending_fields(call)
        if pending and not args.get("user_wants_to_stop"):
            return {"error": f"Not finished. Still missing: {pending}.", **progress(call)}
        call["ending"] = True
        if call["path"]:
            save_json(call)
        spawn(finish_call(call))  # hang up after the goodbye has been played
        return {"result": "ok. The call is ending."}

    return {"error": f"Unknown tool '{name}'"}


def spawn(coro):
    task = asyncio.create_task(coro)
    BACKGROUND.add(task)
    task.add_done_callback(BACKGROUND.discard)
    return task


async def hang_up(call):
    if not call["call_uuid"] or call["hung_up"]:
        return
    call["hung_up"] = True
    for attempt in (1, 2):
        try:
            await asyncio.to_thread(plivo_client.calls.delete, call["call_uuid"])
            print(f"[hang up] Call {call['call_uuid']} ended.")
            return
        except Exception as e:  # e.g. the caller already hung up
            print(f"[hang up] Attempt {attempt} failed: {e!r}")
            await asyncio.sleep(1)


async def finish_call(call):
    """Let the goodbye finish playing on the phone, then hang up."""
    if call["finishing"]:
        return
    call["finishing"] = True
    print("[ending] Waiting for the goodbye to finish playing, then hanging up.")
    await asyncio.sleep(1.0)  # let any last audio chunk arrive
    estimate = max(0.0, call["audio_end"] - time.monotonic())
    try:
        # Plivo tells us ("playedStream") when everything queued before this marker has been played
        await call["ws"].send_text(json.dumps(
            {"event": "checkpoint", "streamId": call["stream_id"], "name": "bye"}
        ))
        await asyncio.wait_for(call["played"].wait(), timeout=estimate + 4)
        print("[ending] The goodbye finished playing.")
    except asyncio.TimeoutError:
        print("[ending] No playback confirmation from Plivo; hanging up anyway.")
    except Exception as e:
        print("[ending] Could not set a playback marker:", repr(e))
        await asyncio.sleep(estimate + 1)
    await asyncio.sleep(0.7)  # small tail so the last word is not clipped
    await hang_up(call)


def make_tool_response(c, out):
    """Tool result for Gemini.

    On the Live API, function responses default to WHEN_IDLE: the model only speaks about the
    result after the user talks again, which sounds like the agent went silent. INTERRUPT makes it
    speak right away. After end_conversation the model has already said goodbye, so stay SILENT.
    """
    silent = c.name == "end_conversation" and "error" not in out
    try:
        return types.FunctionResponse(
            id=c.id, name=c.name, response=out,
            scheduling="SILENT" if silent else "INTERRUPT",
        )
    except Exception as e:  # older google-genai without the scheduling field
        if not call_warned.get("scheduling"):
            call_warned["scheduling"] = True
            print("[warning] This google-genai version has no 'scheduling'. Run: pip install -U google-genai.", repr(e))
        return types.FunctionResponse(id=c.id, name=c.name, response=out)


call_warned = {}


async def tool_watchdog(session, call):
    """If the model says nothing after a tool result, nudge it with the instruction again."""
    while True:
        await asyncio.sleep(0.5)
        if (call["closing"] and not call["finishing"] and call["closing_at"]
                and time.monotonic() - call["closing_at"] > CLOSING_TIMEOUT):
            print("[closing] Everything is collected but the call is still open. Ending it.")
            spawn(finish_call(call))
        since = call["waiting_since"]
        if since and time.monotonic() - since > NUDGE_AFTER:
            call["waiting_since"] = None
            instruction = call["last_instruction"]
            if instruction and not call["ending"]:
                print("[nudge] The model was silent after a tool result. Asking it to continue.")
                await session.send_realtime_input(text=f"Please continue now. {instruction}")


# ------------------------------------------------------------------ routes
@app.api_route("/answer", methods=["GET", "POST"])
async def answer(request: Request):
    """Plivo requests this when your phone picks up. We tell it to stream audio to /media."""
    host = public_host()
    ws_url = f"wss://{host}/media"
    contact = re.sub(r"\D", "", request.query_params.get("contact", ""))  # who we are calling
    form = parse_qs((await request.body()).decode(errors="ignore"))
    call_uuid = (form.get("CallUUID") or [request.query_params.get("CallUUID", "")])[0]
    if call_uuid and contact:
        CALL_CONTACTS[call_uuid] = contact
    if contact:
        LAST_CONTACT.update(digits=contact, at=time.time())
    extra = f' extraHeaders="contact={contact}"' if contact else ""
    print("Plivo fetched /answer, streaming to:", ws_url, "| contact:", contact or "-")
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        '<Stream bidirectional="true" keepCallAlive="true" '
        'contentType="audio/x-mulaw;rate=8000" '
        f'statusCallbackUrl="https://{host}/stream-status" statusCallbackMethod="POST"{extra}>'
        f"{ws_url}"
        "</Stream>"
        "</Response>"
    )
    return Response(content=xml, media_type="application/xml")


@app.api_route("/stream-status", methods=["GET", "POST"])
async def stream_status(request: Request):
    print("STREAM STATUS:", (await request.body()).decode() or dict(request.query_params))
    return Response(status_code=200)


async def plivo_to_gemini(ws, session, call):
    """Phone audio (mulaw 8 kHz) -> PCM 16 kHz -> Gemini."""
    while True:
        try:
            msg = json.loads(await ws.receive_text())
        except WebSocketDisconnect:
            print("Plivo closed the connection.")
            return
        event = msg.get("event")

        if event == "start":
            call["stream_id"] = msg["start"]["streamId"]
            call["call_uuid"] = msg["start"]["callId"]
            call["path"] = f"responses_{call['call_uuid']}.json"
            headers = parse_extra_headers(msg.get("extra_headers") or msg.get("extraHeaders"))
            call["contact"] = (
                headers.get("contact")
                or CALL_CONTACTS.pop(call["call_uuid"], None)
                or (LAST_CONTACT["digits"] if time.time() - LAST_CONTACT["at"] < 120 else None)
            )
            call["known"] = await asyncio.to_thread(load_known, call["contact"])
            print(f"Stream started. Saving to {call['path']}")
            print("Contact:", call["contact"], "| already on file:", sorted(call["known"]) or "nothing")
            # Make the agent speak first, starting with the right instruction for field 1
            first = progress(call)["instruction"]
            await session.send_realtime_input(
                text=f"The call has been answered. Begin now: greet the user, then follow this. {first}"
            )

        elif event == "media":
            mulaw = base64.b64decode(msg["media"]["payload"])
            pcm_8k = audioop.ulaw2lin(mulaw, 2)
            pcm_16k, call["in_state"] = audioop.ratecv(
                pcm_8k, 2, 1, 8000, 16000, call["in_state"]
            )
            await session.send_realtime_input(
                audio=types.Blob(data=pcm_16k, mime_type="audio/pcm;rate=16000")
            )

        elif event == "playedStream":
            if msg.get("name") == "bye":
                call["played"].set()

        elif event == "stop":
            print("Stream stopped.")
            return


async def gemini_to_plivo(ws, session, call):
    """Gemini PCM 24 kHz -> mulaw 8 kHz -> phone. Also runs the tool calls."""
    while True:
        async for response in session.receive():
            if response.data:
                pcm_8k, call["out_state"] = audioop.ratecv(
                    response.data, 2, 1, 24000, 8000, call["out_state"]
                )
                mulaw = audioop.lin2ulaw(pcm_8k, 2)
                if mulaw:  # skip empty chunks
                    call["waiting_since"] = None  # the model is speaking
                    if call["closing"]:
                        call["closing_audio"] = True  # this is the goodbye (sent after the last tool result)
                    # 8000 mulaw bytes = 1 second of audio: remember when the phone will be done playing
                    call["audio_end"] = max(call["audio_end"], time.monotonic()) + len(mulaw) / 8000
                    await ws.send_text(json.dumps({
                        "event": "playAudio",
                        "media": {
                            "contentType": "audio/x-mulaw",
                            "sampleRate": 8000,
                            "payload": base64.b64encode(mulaw).decode(),
                        },
                    }))

            if response.tool_call:
                results = []
                for c in response.tool_call.function_calls:
                    out = await handle_tool(c.name, dict(c.args or {}), call)
                    results.append(make_tool_response(c, out))
                    call["last_instruction"] = out.get("instruction") or out.get("error")
                await session.send_tool_response(function_responses=results)
                if not call["ending"]:
                    call["waiting_since"] = time.monotonic()  # watchdog: expect speech soon
                if any(r.response.get("all_done") for r in results) and not call["closing"]:
                    call["closing"] = True  # everything is collected: the next thing said is the goodbye
                    call["closing_at"] = time.monotonic()
                    print("[closing] Everything is collected. Ending the call after the goodbye.")

            content = response.server_content
            if content:
                if content.interrupted:
                    # Caller spoke over the agent: drop the audio Plivo has queued
                    await ws.send_text(json.dumps(
                        {"event": "clearAudio", "streamId": call["stream_id"]}
                    ))
                    call["out_state"] = None
                    call["audio_end"] = time.monotonic()
                if content.input_transcription:
                    call["waiting_since"] = None  # the user is talking; no nudge needed
                    print("You:   ", content.input_transcription.text)
                if content.output_transcription:
                    print("Gemini:", content.output_transcription.text)
                if content.turn_complete and call["closing"] and call["closing_audio"]:
                    spawn(finish_call(call))  # the goodbye is done; no need to wait for the model to call a tool


@app.websocket("/media")
async def media(ws: WebSocket):
    await ws.accept()
    call = {
        "stream_id": None,
        "call_uuid": None,
        "contact": None,         # digits of the number we called
        "path": None,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "known": {},             # values already on file (validated)
        "answers": {},
        "confirmed": set(),      # on-file values the user said were correct
        "rejected": set(),       # on-file values the user said were wrong (we then ask for the new one)
        "corrected": {},         # on-file values the user replaced: {field: {was, now}}
        "needs_review": set(),   # saved, but could not be verified
        "skipped": set(),        # optional fields the caller declined
        "attempts": {},          # failed validation tries per field
        "ending": False,
        "hung_up": False,
        "finishing": False,        # finish_call has started
        "closing": False,          # everything is collected, the goodbye is next
        "closing_audio": False,    # the goodbye audio has started
        "closing_at": None,
        "ws": ws,
        "played": asyncio.Event(),  # set when Plivo confirms the goodbye has played
        "audio_end": 0.0,          # when the audio we sent will finish playing (time.monotonic)
        "waiting_since": None,     # set after a tool result; cleared once the model speaks
        "last_instruction": None,  # what the last tool result told the model to do
        "in_state": None,   # resampler memory (phone -> Gemini)
        "out_state": None,  # resampler memory (Gemini -> phone)
    }
    print("Plivo connected to /media")
    try:
        async with gemini.aio.live.connect(model=MODEL, config=CONFIG) as session:
            print("Connected to Gemini")
            tasks = [
                asyncio.create_task(plivo_to_gemini(ws, session, call)),
                asyncio.create_task(gemini_to_plivo(ws, session, call)),
                asyncio.create_task(tool_watchdog(session, call)),
            ]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception():
                    print("Task failed:", repr(t.exception()))
            for t in pending:
                t.cancel()
    except Exception as e:
        print("Call ended with error:", repr(e))
    finally:
        await hang_up(call)  # with keepCallAlive the call would otherwise stay open
        if call["path"]:
            save_json(call)
        print("Answers:", json.dumps(call["answers"], indent=2, ensure_ascii=False))
        print("Corrected:", call["corrected"], "| Needs review:", sorted(call["needs_review"]),
              "| Still missing:", pending_fields(call))