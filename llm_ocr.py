"""
llm_ocr.py - reads the whiteboard with a cloud vision model (Gemini).
Falls back to your old TrOCR (ocr.py) if the cloud call fails.

Setup (PowerShell, once):
    pip install google-genai python-dotenv
Then put your key in a file OUTSIDE the project folder, e.g. C:/dev/secrets/.env
containing exactly one line (no quotes):
    GEMINI_API_KEY=paste-your-key-here
(A key set with setx also still works.)

Quick test with a saved board:
    python3 llm_ocr.py samples/sample_01.png
"""

import os
import sys
import time
import json
import threading
from datetime import datetime

import cv2
import numpy as np

# Load the key from a .env file kept OUTSIDE the project folder, so it can never be uploaded
# with your code. Change this path if you keep the file somewhere else.
ENV_FILE = r"C:\dev\secrets\.env"

try:
    from dotenv import load_dotenv

    if os.path.exists(ENV_FILE):
        load_dotenv(ENV_FILE)
except ImportError:
    pass    # python-dotenv not installed: the Windows variable is still used


# ==========================================
# SETTINGS
# ==========================================

PROVIDER = "gemini"                 # only "gemini" is written for now
# Models are tried in order. If the first is busy (503) or missing (404), the next one is used.
# Swap these for exact model names from AI Studio before the defense.
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"]
ROUNDS = 2                          # go through the whole model list this many times
RETRY_WAIT_SECONDS = 2.0            # wait between rounds (doubles each round)
TIMEOUT_MS = 20000                  # give up on one cloud call after 20 s
USE_TROCR_FALLBACK = False

# After a successful Convert, notes are made in the background and saved here (Markdown + JSON).
# The Convert text still appears right away; the notes file shows up a few seconds later.
AUTO_NOTES = True
NOTES_DIR = "notes_out"

CROP_PADDING = 30                   # pixels of white around the ink
MAX_SIDE = 1280                     # shrink the image if the long side is bigger than this
INK_THRESHOLD = 245                 # gray value below this counts as ink

# Last diagram description (the board text goes to the notes; this is kept for later use)
last_diagram_description = ""
last_notes = ""
last_notes_started = False   # True when the last Convert also started the notes step

PROMPT = """You are an objective whiteboard transcription tool.
The image is a whiteboard with handwriting, typed text and maybe simple diagrams.

Rules:
- Transcribe all text exactly as written, line by line.
- Do NOT correct spelling, do NOT expand abbreviations, do NOT add words.
- If a word or symbol is unclear, write [UNCLEAR_WORD] instead of guessing.
- Do not invent anything that is not on the board.
- For diagrams, describe ONLY what you can see: lines, arrowheads, shapes, labels.
- Mention a small loop, dot or stray mark only if it is clearly separate from the lines and words.
  Do not look for them. Call it "a small mark" and never say what it means.
  Do not say what the diagram represents, and do not guess arrow directions.

Answer in exactly this format:
TEXT:
<the handwritten text, one board line per line>
DIAGRAM:
<one short description of each diagram using only what is visible, or NONE>
"""


NOTES_PROMPT = """You are a teaching assistant. A teacher put the following on a whiteboard (it can hold handwriting, typed text and drawings).

Board text (exact transcription):
{text}

Diagram description:
{diagram}

The board image is attached. Write useful study notes for a university student, in Markdown.
The notes have two parts with different rules.

PART 1 - what the teacher put on the board (strict):
- "From the board" and "Diagram" contain ONLY what is written or drawn.
- Describe the diagram using only what is visible (lines, arrowheads, labels).
  If no arrowheads are drawn, call them lines and say the direction is not shown.
  Do not say what lines or shapes represent (hosts, axes, nodes, endpoints). That goes in the study notes.
- Count carefully (lines, circles, labels). The counts in "From the board" and "Diagram" must match.
  If you are not sure of a count, say "about" or "unsure".
- Mention a small mark, loop, dot or smudge only if it is clearly separate from the lines and words.
  Do not look for them. If you mention one, call it "a small mark" and never say what it means,
  anywhere in the notes (also not in the study notes).
  Never use a small mark as evidence for anything (do not write "as shown by the small circle").
- The title is a plain description of what the board shows (3 to 8 words), not a guessed topic.
  Never use topic words (such as parabola, quadratic, handshake) in the title unless they are written on the board.
  Do not use the words "handwritten" or "typed" in the title.

PART 2 - teaching content (rich, but clearly labelled):
- Everything you add from your own knowledge goes under "Study notes (added by AI, not written on the board)".
- Make it genuinely useful: clear definitions, the key formulas or equations (in plain text, for example
  y = ax^2 + bx + c), how to recognise the idea, how it differs from similar ideas, common mistakes,
  and one short worked example.
- If the topic is clear from words written on the board, explain it directly.
- If the topic is only a guess from a drawing, start with "If this lesson is about <topic>:" and mention
  one or two other things the drawing could be, and how to tell them apart.
- When the topic is only a guess from a drawing, "How it compares" MUST name at least two other things the
  drawing could be (for a U-shaped curve, for example: one branch of a hyperbola, whose arms straighten out toward two lines called
  asymptotes while a parabola keeps curving upwards; or the graph y = |x|, which has a sharp corner)
  and how to tell them apart.
- Skip any sub-heading that does not apply (for example, no formulas for a networking topic).
- State only facts you are sure are correct. Never invent numbers or names. If unsure, write "unsure".
- Write maths in plain text. Do not use LaTeX or $ signs.
- A hand-drawn sketch is not precise. Do not state exact properties of the sketch (touching, crossing, equal,
  symmetric) as facts; write "appears to" instead.

Format exactly:
# <plain description of the board>
## From the board
- one bullet per thing written or drawn
## Diagram
<only what is visibly drawn>
## Study notes (added by AI, not written on the board)
### Key ideas
- ...
### Important formulas
- ...
### How it compares with similar ideas
- <the ideas most easily confused with this topic, and how to tell them apart>
### Common mistakes
- <real, specific mistakes students make with this topic>
### Worked example
<short example>
### Check yourself
1. <question> [short answer]
2. <question> [short answer]
## Summary
<one sentence on what is on the board, then one sentence starting with "Likely topic (not written on the board):">

Keep the whole answer under about 500 words.
"""


# ==========================================
# IMAGE PREPARATION
# ==========================================

def prepare_image(image_bgr):
    """Crop to the ink, shrink if big, return PNG bytes. Returns None if the board is empty."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray < INK_THRESHOLD)

    if len(xs) == 0:
        return None

    h, w = gray.shape
    x1 = max(int(xs.min()) - CROP_PADDING, 0)
    x2 = min(int(xs.max()) + CROP_PADDING, w)
    y1 = max(int(ys.min()) - CROP_PADDING, 0)
    y2 = min(int(ys.max()) + CROP_PADDING, h)

    crop = image_bgr[y1:y2, x1:x2]

    long_side = max(crop.shape[:2])

    if long_side > MAX_SIDE:
        scale = MAX_SIDE / long_side
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".png", crop)

    if not ok:
        raise RuntimeError("Could not encode the board image.")

    return buffer.tobytes()


# ==========================================
# GEMINI CALL
# ==========================================

def _http_options():
    from google.genai import types

    try:
        # attempts=1 means: no hidden retries inside the SDK, so a busy model fails fast
        return types.HttpOptions(timeout=TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1))
    except Exception:
        return types.HttpOptions(timeout=TIMEOUT_MS)


def _ask_gemini(png_bytes, model, prompt=None):
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError(f"GEMINI_API_KEY not found. Put it in {ENV_FILE} or set it with setx.")

    client = genai.Client(
        api_key=api_key,
        http_options=_http_options(),
    )

    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            prompt or PROMPT,
        ],
        config=types.GenerateContentConfig(temperature=0),
    )

    return (response.text or "").strip()


def _ask_with_retries(png_bytes, prompt=None):
    """Try the models in order. A busy or slow model is skipped at once. If no model
    answers in a full round, wait a little and go around again. Returns (answer, model_used)."""
    last_error = None
    missing = set()
    wait = RETRY_WAIT_SECONDS

    for round_number in range(ROUNDS):
        for model in GEMINI_MODELS:
            if model in missing:
                continue

            try:
                return _ask_gemini(png_bytes, model, prompt), model

            except Exception as exc:
                last_error = exc
                text = str(exc)

                if any(w in text for w in ("404", "NOT_FOUND")):
                    print(f"[LLM OCR] {model} not found, skipping it.")
                    missing.add(model)
                    continue

                temporary = any(
                    w in text
                    for w in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
                              "504", "DEADLINE_EXCEEDED", "timed out", "Timeout", "timeout")
                )

                if not temporary:
                    raise   # bad key, bad image, no internet: trying again will not help

                print(f"[LLM OCR] {model} is busy or slow, trying the next model...")

        if round_number < ROUNDS - 1:
            print(f"[LLM OCR] no model answered, waiting {wait:.0f} s and trying again...")
            time.sleep(wait)
            wait *= 2

    raise last_error if last_error else RuntimeError("No Gemini model could be used.")


def _split_answer(answer):
    """Split the model answer into (board text, diagram description)."""
    text_part, diagram_part = answer, ""

    if "DIAGRAM:" in answer:
        text_part, diagram_part = answer.split("DIAGRAM:", 1)

    text_part = text_part.replace("TEXT:", "", 1).strip()
    diagram_part = diagram_part.strip()

    if diagram_part.upper().startswith("NONE"):
        diagram_part = ""

    return text_part, diagram_part


def save_notes(board_text, diagram, notes, model=""):
    """Save the notes as .md (for reading) and .json (for other modules). Returns the .md path."""
    os.makedirs(NOTES_DIR, exist_ok=True)

    name = datetime.now().strftime("board_%Y%m%d_%H%M%S")
    md_path = os.path.join(NOTES_DIR, name + ".md")
    json_path = os.path.join(NOTES_DIR, name + ".json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(notes)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created": datetime.now().isoformat(timespec="seconds"),
                "model": model,
                "board_text": board_text,
                "diagram_description": diagram,
                "notes_markdown": notes,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    return md_path


def _notes_worker(board_text, diagram, png_bytes):
    """Runs in a background thread so Convert is not slowed down."""
    global last_notes

    try:
        notes = make_notes(board_text, diagram, png_bytes)
        last_notes = notes

        path = save_notes(board_text, diagram, notes, GEMINI_MODELS[0])
        print(f"[LLM NOTES] saved: {path}")

    except Exception as exc:
        print(f"[LLM NOTES] failed: {exc}")


# ==========================================
# PUBLIC FUNCTION (same shape as ocr.recognize_text)
# ==========================================

def recognize_text(image_bgr):
    """Returns (raw_answer, board_text). main.py uses board_text for the notes."""
    global last_diagram_description, last_notes_started

    last_notes_started = False

    png_bytes = prepare_image(image_bgr)

    if png_bytes is None:
        print("[LLM OCR] The board is empty.")
        return "", ""

    start = time.perf_counter()

    try:
        answer, model_used = _ask_with_retries(png_bytes)
        seconds = time.perf_counter() - start

        board_text, diagram = _split_answer(answer)
        last_diagram_description = diagram

        print(f"[LLM OCR] {PROVIDER}/{model_used}: {seconds:.1f} s")
        print(f"[LLM OCR] text: {board_text!r}")

        if diagram:
            print(f"[LLM OCR] diagram: {diagram}")

        if AUTO_NOTES and (board_text or diagram):
            last_notes_started = True

            threading.Thread(
                target=_notes_worker,
                args=(board_text, diagram, png_bytes),
                daemon=True,
            ).start()

        return answer, board_text

    except Exception as exc:
        seconds = time.perf_counter() - start
        print(f"[LLM OCR] cloud call failed after {seconds:.1f} s: {exc}")

        if not USE_TROCR_FALLBACK:
            raise

        # Loaded only now, so the app starts fast and TrOCR is used only when needed
        print("[LLM OCR] using the offline TrOCR fallback...")

        from ocr import recognize_text as trocr_recognize

        start = time.perf_counter()
        result = trocr_recognize(image_bgr)

        print(f"[LLM OCR] TrOCR: {time.perf_counter() - start:.1f} s")

        return result


def make_notes(board_text, diagram, png_bytes):
    """Second step: turn the transcription + diagram into structured study notes (Markdown)."""
    prompt = NOTES_PROMPT.format(
        text=board_text or "(nothing readable)",
        diagram=diagram or "(no diagram)",
    )

    start = time.perf_counter()
    notes, model_used = _ask_with_retries(png_bytes, prompt)

    print(f"[LLM NOTES] {model_used}: {time.perf_counter() - start:.1f} s")

    return notes.strip()


def list_models():
    """Print the model names your key can use for generateContent."""
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    if not api_key:
        print("GEMINI_API_KEY not found.")
        return

    client = genai.Client(api_key=api_key)

    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []

        if "generateContent" in actions:
            print(m.name.replace("models/", ""))


def ping_models(models=None):
    """Send a tiny text-only request to each model and time it (no image)."""
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    if not api_key:
        print("GEMINI_API_KEY not found.")
        return

    client = genai.Client(api_key=api_key, http_options=_http_options())

    for model in models or GEMINI_MODELS:
        start = time.perf_counter()

        try:
            response = client.models.generate_content(model=model, contents="Reply with the single word OK.")
            print(f"{model}: {time.perf_counter() - start:.1f} s | {(response.text or '').strip()[:20]!r}")

        except Exception as exc:
            print(f"{model}: FAILED after {time.perf_counter() - start:.1f} s | {str(exc)[:100]}")


def compare_models(image_path, models):
    """Run the same board through several models and print time + result for each."""
    image = cv2.imread(image_path)

    if image is None:
        print("Could not read that image.")
        return

    png_bytes = prepare_image(image)

    if png_bytes is None:
        print("The board is empty.")
        return

    for model in models:
        start = time.perf_counter()

        try:
            answer = _ask_gemini(png_bytes, model)
            seconds = time.perf_counter() - start
            text, diagram = _split_answer(answer)

            print(f"{model}: {seconds:.1f} s | text: {text!r} | diagram: {diagram!r}")

        except Exception as exc:
            seconds = time.perf_counter() - start
            print(f"{model}: FAILED after {seconds:.1f} s | {str(exc)[:140]}")


# ==========================================
# TEST FROM THE COMMAND LINE
# ==========================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 llm_ocr.py path/to/board.png   (or: --models, --compare path/to/board.png, --notes path/to/board.png, --ping)")
        sys.exit(1)

    if sys.argv[1] == "--models":
        list_models()
        sys.exit(0)

    if sys.argv[1] == "--ping":
        # python3 llm_ocr.py --ping [model1 model2 ...]
        ping_models(sys.argv[2:] or None)
        sys.exit(0)

    if sys.argv[1] == "--notes":
        # python3 llm_ocr.py --notes samples/sample_08.png
        image = cv2.imread(sys.argv[2])

        if image is None:
            print("Could not read that image.")
            sys.exit(1)

        png = prepare_image(image)

        if png is None:
            print("The board is empty.")
            sys.exit(1)

        print(f"image sent: {len(png) / 1024:.0f} KB")

        t0 = time.perf_counter()

        try:
            answer, used = _ask_with_retries(png)
        except Exception as exc:
            print(f"\nAll models failed after {time.perf_counter() - t0:.0f} s: {str(exc)[:200]}")
            print("Try: python3 llm_ocr.py --ping   (tests the connection without an image)")
            sys.exit(1)

        text, diagram = _split_answer(answer)

        print(f"[step 1: read board] {used}: {time.perf_counter() - t0:.1f} s")
        print(f"text: {text!r}\ndiagram: {diagram!r}\n")

        notes = make_notes(text, diagram, png)

        print("\n--- NOTES ---\n")
        print(notes)
        sys.exit(0)

    if sys.argv[1] == "--compare":
        # python3 llm_ocr.py --compare samples/sample_01.png [model1 model2 ...]
        board = sys.argv[2]
        chosen = sys.argv[3:] or GEMINI_MODELS
        compare_models(board, chosen)
        sys.exit(0)

    image = cv2.imread(sys.argv[1])

    if image is None:
        print("Could not read that image.")
        sys.exit(1)

    raw, text = recognize_text(image)

    print("\n--- RESULT ---")
    print(text)