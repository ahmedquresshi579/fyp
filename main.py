import cv2
import mediapipe as mp
import numpy as np
import json
import time
import os
import threading
import queue
import sys
import csv
import random

from PIL import Image, ImageDraw, ImageFont

from text_render import render_clean_text
import llm_ocr
from llm_ocr import recognize_text


# ==========================================
# 0. SETTINGS
# ==========================================

# Camera (laptop webcam)
CAMERA_INDEX = 0
BACKEND = cv2.CAP_DSHOW
CAM_W, CAM_H = 1280, 720
TARGET_FPS = 30
USE_MJPG = True

# Exposure.
# False = the camera decides (works in every light, but about 20 FPS on this laptop).
# True  = "fast mode": the program sets the exposure itself and keeps the picture at a steady brightness,
#         so it follows the light. About 30 FPS in normal light. If the room is too dark it switches back to
#         auto by itself. You can also press M while running to switch between the two.
TRY_MANUAL_EXPOSURE = False
MANUAL_EXPOSURE_VALUE = -8             # where fast mode starts
FAST_TARGET = 125                      # picture brightness (0-255) that fast mode aims for (E / R change it)
FAST_TOLERANCE = 45                    # no change while the brightness is within target +/- this
FAST_MAX_EXPOSURE = -5                 # the longest exposure that still allows 30 FPS on this camera
FAST_MIN_EXPOSURE = -13                # the shortest exposure
FAST_STEP_SECONDS = 0.8                # wait this long after a change (the camera needs time to follow)
FAST_DARK_CHECKS = 4                   # too dark this many checks in a row at the longest exposure -> auto

# Mirror the camera image horizontally? (press F while running to toggle)
MIRROR_VIEW = False

# Draw the hand skeleton on the camera view? (press L to toggle; off is a bit faster)
SHOW_LANDMARKS = True

# Whiteboard canvas / UI resolution (16:9, same as the camera, so no distortion)
W, H = 1280, 720

# Hand tracking runs on a smaller copy of the frame for speed
# (landmarks are normalised, so the result is the same on the full canvas)
TRACK_W, TRACK_H = 640, 360

# Hand-tracking confidence. A lower TRACKING value lets MediaPipe keep following the hand
# in harsh light, instead of dropping it and running the slower full re-detection every frame.
DETECTION_CONF = 0.6
TRACKING_CONF = 0.5

# Hand model: 0 = fast, 1 = more precise landmarks (steadier lines) but a few ms slower per frame.
HAND_MODEL_COMPLEXITY = 0

# Strength of the faint live-camera overlay in Notes view (press G to toggle).
NOTES_CAMERA_GHOST = 0.3

# Undo history: how many steps you can go back. Each step stores one copy of the canvas
# (about 2.7 MB), so 30 steps is roughly 80 MB of RAM.
HISTORY_LIMIT = 30

# Minimum time between two Undo button triggers (stops a double undo if the pinch flickers)
UNDO_COOLDOWN = 0.6

# Typed text boxes
TEXT_SIZE = 32          # default text height in pixels
TEXT_SIZES = {4: 24, 8: 32, 16: 48}   # pen thickness (thin / medium / thick) -> text size
MIN_TEXT_SIZE = 14
MAX_TEXT_SIZE = 120

# Shapes
SHAPE_WIDTHS = {4: 3, 8: 5, 16: 9}    # pen thickness (thin / medium / thick) -> shape line width
SHAPE_STAY_ACTIVE = False             # False: the shape tool switches off after one shape. True: stays on.
MIN_SHAPE_SIZE = 12                   # a drag shorter than this (px) is treated as a click, no shape
HANDLE_HIT = 14                       # how close (px) a click must be to a resize handle

# Test mode (collects the numbers for the report):  python3 main.py --test dim
# The label (dim / normal / bright / anything you like) is stored in the log.
TEST_LABEL = None
if "--test" in sys.argv:
    _i = sys.argv.index("--test")
    TEST_LABEL = sys.argv[_i + 1] if _i + 1 < len(sys.argv) else "normal"

TEST_PAIRS = 20                       # 20 x (pinch + open) cues, about 2 minutes
TEST_DIR = "logs"
TEST_COLUMNS = [
    "t", "light", "cue", "cue_age", "hand_found", "pinch_ratio",
    "pinching", "pen_down", "capture_fps", "mediapipe_ms",
]
FONT_PATHS = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "arial.ttf",
]


# ==========================================
# 1. THREADED CAMERA
# ==========================================

class FrameSynchronizer:
    """Reads the camera in a background thread and signals each new frame."""

    def __init__(self, index=CAMERA_INDEX):
        print(f"Connecting to camera on index {index}...")
        self.cap = cv2.VideoCapture(index, BACKEND)

        if USE_MJPG:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

        if not self.cap.isOpened():
            print(f"\n[ERROR] Could not open camera at index {index}.")
            print("Close other programs that use the camera (Chrome, Zoom, Teams, Windows Camera)")
            print("and check Windows camera privacy settings. Run findcam2.py to see which index works.")
            self.cap.release()
            sys.exit(1)

        if TRY_MANUAL_EXPOSURE:
            self.set_manual_exposure(MANUAL_EXPOSURE_VALUE)

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"Driver reports: {w}x{h} @ {fps:.0f} FPS (may not match reality)")

        self.success = False
        self.frame = None
        self.timestamp = time.perf_counter()
        self.frame_id = 0
        self.capture_fps = 0.0

        self.running = True
        self.lock = threading.Lock()
        self.new_frame = threading.Event()

        self.exposure = MANUAL_EXPOSURE_VALUE
        self.manual_mode = TRY_MANUAL_EXPOSURE

        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        count, t0 = 0, time.perf_counter()

        while self.running:
            success, frame = self.cap.read()

            if not success:
                time.sleep(0.001)
                continue

            now = time.perf_counter()

            with self.lock:
                self.success = success
                self.frame = frame
                self.timestamp = now
                self.frame_id += 1

            self.new_frame.set()

            count += 1

            if now - t0 >= 1.0:
                self.capture_fps = count / (now - t0)
                count, t0 = 0, now

    def get_live_frame(self, last_seen_id):
        """Returns (success, frame, frame_id, timestamp) only for a NEW frame."""
        with self.lock:
            if self.frame_id == last_seen_id or self.frame is None:
                return False, None, last_seen_id, 0.0

            return self.success, self.frame, self.frame_id, self.timestamp

    def set_manual_exposure(self, value):
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        self.cap.set(cv2.CAP_PROP_EXPOSURE, value)

    def set_auto_exposure(self):
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


cam = FrameSynchronizer(CAMERA_INDEX)
print("Camera opened successfully.")


# ==========================================
# 2. MEDIAPIPE SETUP
# ==========================================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=HAND_MODEL_COMPLEXITY,
    min_detection_confidence=DETECTION_CONF,
    min_tracking_confidence=TRACKING_CONF
)
mp_draw = mp.solutions.drawing_utils

canvas = np.full((H, W, 3), 255, dtype=np.uint8)

# Pinch (pen) detection. Distances are relative to hand size, so it works the same at any
# distance from the camera. Press P while running to see the live pinch value and tune these.
PINCH_ENTER_RATIO = 0.16     # pinch must get tighter than this to start writing
PINCH_EXIT_RATIO = 0.23      # ...and open wider than this to stop

# Debounce, in processed frames. More = fewer stray dots/lines, but a slightly later stroke start.
PEN_DOWN_FRAMES = 2
PEN_UP_FRAMES = 2

# If the hand is lost for more than this many frames in a row, the stroke ends.
HAND_LOST_GRACE = 3

SHOW_PINCH_DEBUG = False

MAX_JUMP = 160   # px per processed frame; a bigger move is treated as a fast flick or tracking glitch

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

PANEL_COLOR = (60, 52, 48)
PILL_COLOR = (95, 85, 80)
TEXT_COLOR = (240, 240, 240)
GREY = (110, 110, 110)
WHITE = (255, 255, 255)

COLOR_ITEMS = [
    (370, (25, 25, 25)),
    (425, (68, 68, 239)),
    (480, (94, 197, 34)),
    (535, (246, 130, 59)),
    (600, (255, 255, 255)),
]

THICK_ITEMS = [
    (665, 4),
    (715, 8),
    (765, 16)
]

BAR = (310, 12, 1010, 88)
BAR_CY = 50

VIEW_BTN = (845, 32, 985, 68)
CONVERT_BTN = (1030, 32, 1260, 68)
UNDO_BTN = (150, 32, 290, 68)          # left of the toolbar
TEXT_BTN = (10, 32, 140, 68)           # far left
SHAPES_BTN = (10, 78, 140, 114)        # under the Text button; opens the dropdown below it

# Dropdown entries: (shape type, label). None = back to the freehand pen.
SHAPE_MENU = [
    ("circle", "Circle"),
    ("triangle", "Triangle"),
    ("rectangle", "Rectangle"),
    ("arrow", "Arrow"),
    ("graph", "Graph (x-y axes)"),
    (None, "Pen (freehand)"),
]

MODE_COLORS = {
    "Drawing": (94, 197, 34),
    "Hovering": (0, 215, 255),
    "Erasing": (68, 68, 239)
}

ERASER_SIZE = 40
smoothing = 0.5    # lower = snappier pen, higher = steadier line (live: [ and ] keys)


# ==========================================
# 3. APPLICATION STATE
# ==========================================

current_color = (25, 25, 25)
current_thickness = 8

eraser_selected = False
show_whiteboard = False
ghost_on = False

blank_page = np.full((H, W, 3), 255, dtype=np.uint8)

btn_hover_last_frame = False
convert_hover_last_frame = False
undo_hover_last_frame = False
text_hover_last_frame = False
last_undo_time = 0.0

ocr_result_queue = queue.Queue()
ocr_running = False
ocr_text_display = ""

clean_notes_image = None
notes_lines = []

prev_x, prev_y = None, None          # smoothed cursor position (filter state)
ink_x, ink_y = None, None            # last point actually drawn (None = start a fresh stroke)
pinch_state = False
pinch_count = 0                      # consecutive pinched frames
release_count = 0                    # consecutive open frames
lost_count = 0                       # consecutive frames with no hand found
pen_committed = False                # debounced "pen is down"
pinch_value = None                   # latest pinch ratio (for the debug readout)

strokes = []
current_stroke = None

# Typed text boxes: each item is {"x", "y", "text", "color", "size", "w", "h"}
text_items = []
text_armed = False                   # Text button pressed, waiting for a click on the board
editing_idx = None                   # index of the text being typed (None = not typing)
selected_idx = None                  # index of the selected text (for moving / deleting)
drag_idx = None
drag_dx = 0
drag_dy = 0
drag_moved = False

# Shapes: each item is {"type", "x1", "y1", "x2", "y2", "color", "thickness"}
shape_items = []
shape_mode = None                    # None = freehand pen, else the shape type being drawn
shape_draft = None                   # the shape being dragged out right now
shape_draft_source = None            # "mouse" or "pinch"
shapes_menu_open = False
selected_shape_idx = None
shape_drag = None                    # an active move / resize drag
shapes_hover_last = None             # edge detection for the pinch on the shapes button / menu
require_release = False              # after picking from the menu, wait for the pinch to open before drawing

# Test mode state
test_running = False
test_segments = []                   # [(cue, seconds), ...]
test_start = 0.0
test_rows = []
test_started_at = ""

# Undo / redo history. Each entry is (canvas copy, strokes, notes_lines, text_items, shape_items).
undo_stack = []
redo_stack = []
action_open = False                  # True while the current pen-down action already has a snapshot

# Stroke timestamps use the camera's capture clock (time.perf_counter)
start_time = time.perf_counter()

toast_text = ""
toast_until = 0

os.makedirs("samples", exist_ok=True)


# ==========================================
# 4. COMPUTE LOGIC HELPERS
# ==========================================

def pinch_ratio(lm, w, h):
    """Thumb-tip to index-tip distance divided by hand size."""

    def d(a, b):
        dx = (lm[a].x - lm[b].x) * w
        dy = (lm[a].y - lm[b].y) * h

        return (dx * dx + dy * dy) ** 0.5

    # Palm length (wrist -> middle knuckle) or palm width, whichever is larger
    hand_size = max(d(0, 9), d(5, 17), 1.0)

    return d(4, 8) / hand_size


def show_toast(text, seconds=1.5):
    global toast_text, toast_until

    toast_text = text
    toast_until = time.time() + seconds


# ---------- Fast exposure mode ----------

exposure_target = FAST_TARGET
exposure_last_change = 0.0
exposure_dark_count = 0
current_brightness = 0.0


def switch_to_auto(message):
    cam.manual_mode = False
    cam.set_auto_exposure()

    show_toast(message, 4)


def toggle_fast_exposure():
    global exposure_dark_count, exposure_last_change

    if cam.manual_mode:
        switch_to_auto("Auto exposure (works in any light, lower FPS)")
    else:
        cam.manual_mode = True
        cam.set_manual_exposure(cam.exposure)

        exposure_dark_count = 0
        exposure_last_change = time.perf_counter()

        show_toast("Fast mode: about 30 FPS in normal light", 3)


def update_exposure(brightness, now):
    """Fast mode: nudge the exposure one or two steps so the picture stays near the target brightness."""
    global exposure_last_change, exposure_dark_count, current_brightness

    current_brightness = brightness

    if now - exposure_last_change < FAST_STEP_SECONDS:
        return

    low = exposure_target - FAST_TOLERANCE
    high = exposure_target + FAST_TOLERANCE

    step = 2 if abs(brightness - exposure_target) > 70 else 1

    if brightness > high:                                   # too bright: shorter exposure
        exposure_dark_count = 0

        if cam.exposure > FAST_MIN_EXPOSURE:
            cam.exposure = max(FAST_MIN_EXPOSURE, cam.exposure - step)
            cam.set_manual_exposure(cam.exposure)
            exposure_last_change = now

    elif brightness < low:                                  # too dark: longer exposure, as far as 30 FPS allows
        if cam.exposure < FAST_MAX_EXPOSURE:
            cam.exposure = min(FAST_MAX_EXPOSURE, cam.exposure + step)
            cam.set_manual_exposure(cam.exposure)
            exposure_last_change = now
        else:
            exposure_dark_count += 1
            exposure_last_change = now

            if exposure_dark_count >= FAST_DARK_CHECKS:
                switch_to_auto("Too dark for fast mode: auto exposure (lower FPS)")

    else:
        exposure_dark_count = 0


def new_stroke():
    return {
        "color": list(current_color),
        "thickness": current_thickness,
        "points": []
    }


def log_point(x, y, stamp):
    t = round(stamp - start_time, 3)

    current_stroke["points"].append([x, y, t])


def erase_points(x, y, radius):
    global strokes

    result = []

    for stroke in strokes:
        piece = {
            "color": stroke["color"],
            "thickness": stroke["thickness"],
            "points": []
        }

        for point in stroke["points"]:
            px, py = point[0], point[1]

            if (px - x) ** 2 + (py - y) ** 2 <= radius ** 2:
                if piece["points"]:
                    result.append(piece)

                    piece = {
                        "color": stroke["color"],
                        "thickness": stroke["thickness"],
                        "points": []
                    }
            else:
                piece["points"].append(point)

        if piece["points"]:
            result.append(piece)

    strokes = result


def save_strokes():
    existing = [
        f for f in os.listdir("samples")
        if f.endswith(".png")
    ]

    next_num = len(existing) + 1

    filename = f"samples/sample_{next_num:02d}.png"
    json_filename = f"samples/sample_{next_num:02d}.json"

    # Save the board together with any typed text
    image = canvas.copy()
    draw_shape_items(image, ui=False)
    draw_text_items(image, ui=False)
    cv2.imwrite(filename, image)

    with open(json_filename, "w", encoding="utf-8") as file:
        json.dump(
            {
                "canvas_width": W,
                "canvas_height": H,
                "strokes": strokes,
                "texts": [
                    {k: t[k] for k in ("x", "y", "text", "color", "size")}
                    for t in text_items
                ],
                "shapes": [dict(sh) for sh in shape_items],
            },
            file,
            indent=2
        )

    return filename


def ocr_worker(image):
    try:
        result = recognize_text(image)
        ocr_result_queue.put(("success", result))
    except Exception as exc:
        ocr_result_queue.put(("error", str(exc)))


def start_ocr():
    global ocr_running

    if ocr_running:
        return

    ocr_running = True

    # The typed text is drawn into the copy, so the AI reads the labels too
    image_copy = canvas.copy()
    draw_shape_items(image_copy, ui=False)
    draw_text_items(image_copy, ui=False)

    threading.Thread(
        target=ocr_worker,
        args=(image_copy,),
        daemon=True
    ).start()


# ---------- Undo / redo ----------

def take_snapshot():
    # Finished strokes are never edited in place (erase_points builds new ones),
    # so a shallow list copy is enough. Text items can change in place, so copy each one.
    return (
        canvas.copy(),
        list(strokes),
        list(notes_lines),
        [dict(t) for t in text_items],
        [dict(sh) for sh in shape_items],
    )


def push_history():
    """Save the current state BEFORE a change, so Undo can come back to it."""
    undo_stack.append(take_snapshot())

    if len(undo_stack) > HISTORY_LIMIT:
        undo_stack.pop(0)

    redo_stack.clear()


def restore_snapshot(snap):
    global strokes, current_stroke, notes_lines, text_items, shape_items
    global selected_shape_idx, shape_drag, shape_draft, shape_draft_source
    global clean_notes_image, ocr_text_display
    global action_open, ink_x, ink_y
    global editing_idx, selected_idx, drag_idx, text_armed

    old_notes = notes_lines

    canvas[:] = snap[0]
    strokes = list(snap[1])
    notes_lines = list(snap[2])
    text_items = [dict(t) for t in snap[3]]
    shape_items = [dict(sh) for sh in snap[4]]
    current_stroke = None

    editing_idx = None
    selected_idx = None
    drag_idx = None
    text_armed = False
    selected_shape_idx = None
    shape_drag = None
    shape_draft = None
    shape_draft_source = None

    # Only redraw the clean notes page if the converted text actually changed
    if notes_lines != old_notes:
        if notes_lines:
            clean_notes_image = render_clean_text("\n".join(notes_lines), W, H)
            ocr_text_display = notes_lines[-1].replace("\n", "  |  ")
        else:
            clean_notes_image = None
            ocr_text_display = ""

    # Whatever the pen was doing is over; the next stroke starts fresh
    action_open = False
    ink_x, ink_y = None, None


def do_undo():
    if not undo_stack:
        show_toast("Nothing to undo")
        return False

    redo_stack.append(take_snapshot())
    restore_snapshot(undo_stack.pop())

    show_toast(f"Undo ({len(undo_stack)} left)")
    return True


def do_redo():
    if not redo_stack:
        show_toast("Nothing to redo")
        return False

    undo_stack.append(take_snapshot())
    restore_snapshot(redo_stack.pop())

    show_toast("Redo")
    return True


def trigger_undo_button():
    """Undo from the button, with a cooldown so one pinch can't undo twice."""
    global last_undo_time

    now = time.time()

    if now - last_undo_time < UNDO_COOLDOWN:
        return

    last_undo_time = now
    do_undo()


# ---------- Text boxes ----------

_font_cache = {}
_measure_draw = ImageDraw.Draw(Image.new("L", (1, 1)))


def get_font(size):
    if size not in _font_cache:
        font = None

        for path in FONT_PATHS:
            try:
                font = ImageFont.truetype(path, size)
                break
            except OSError:
                pass

        _font_cache[size] = font or ImageFont.load_default()

    return _font_cache[size]


def measure_text(item):
    """Store the size of the text (from its top-left corner) in item["w"] and item["h"]."""
    font = get_font(item["size"])

    left, top, right, bottom = _measure_draw.multiline_textbbox(
        (0, 0), item["text"] or " ", font=font, spacing=4
    )

    item["w"] = max(int(right), 10)
    item["h"] = max(int(bottom), 10)


def new_text_item(x, y):
    item = {
        "x": x,
        "y": y,
        "text": "",
        "color": list(current_color),
        "size": TEXT_SIZES.get(current_thickness, TEXT_SIZE),
        "w": 10,
        "h": TEXT_SIZE,
    }

    measure_text(item)

    return item


def draw_text_items(img, ui=True):
    """Draw every text item onto img. ui=False skips the caret and selection box."""
    if not text_items:
        return

    caret_on = ui and int(time.time() * 2) % 2 == 0

    for i, item in enumerate(text_items):
        editing = ui and i == editing_idx

        shown = item["text"] + ("|" if editing and caret_on else "")

        measure_text(item)

        pad = 8

        x0 = max(item["x"] - pad, 0)
        y0 = max(item["y"] - pad, 0)
        x1 = min(item["x"] + item["w"] + pad + 14, img.shape[1])
        y1 = min(item["y"] + item["h"] + pad, img.shape[0])

        if x1 <= x0 or y1 <= y0:
            continue

        roi = img[y0:y1, x0:x1]

        pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)

        b, g, r = item["color"]

        draw.multiline_text(
            (item["x"] - x0, item["y"] - y0),
            shown,
            font=get_font(item["size"]),
            fill=(r, g, b),
            spacing=4,
        )

        if ui and (editing or i == selected_idx):
            draw.rectangle(
                [
                    item["x"] - x0 - 4,
                    item["y"] - y0 - 4,
                    item["x"] - x0 + item["w"] + 4,
                    item["y"] - y0 + item["h"] + 4,
                ],
                outline=(59, 130, 246) if editing else (150, 150, 150),
                width=2,
            )

        img[y0:y1, x0:x1] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def find_text_at(x, y):
    for i in range(len(text_items) - 1, -1, -1):
        t = text_items[i]

        if (
            t["x"] - 6 <= x <= t["x"] + t["w"] + 6
            and t["y"] - 6 <= y <= t["y"] + t["h"] + 6
        ):
            return i

    return None


def finish_editing():
    """Stop typing. A text that is still empty is removed."""
    global editing_idx, selected_idx

    if editing_idx is None:
        return

    if 0 <= editing_idx < len(text_items) and not text_items[editing_idx]["text"].strip():
        del text_items[editing_idx]
        selected_idx = None

    editing_idx = None


def arm_text():
    """Text button pressed: the next click on the board places a new text."""
    global text_armed

    finish_editing()

    text_armed = True
    show_toast("Click on the board where the text should go", 3)


def begin_new_text(x, y):
    global editing_idx, selected_idx, text_armed, selected_shape_idx

    finish_editing()
    push_history()
    selected_shape_idx = None

    text_items.append(new_text_item(x, y))

    editing_idx = len(text_items) - 1
    selected_idx = editing_idx
    text_armed = False

    show_toast("Type now. Esc or click elsewhere to finish", 3)


def begin_edit(idx):
    """Double-click on a text: edit it."""
    global editing_idx, selected_idx

    item = text_items[idx]

    finish_editing()

    # finish_editing may have removed an empty text, so find this one again
    idx = next((i for i, t in enumerate(text_items) if t is item), None)

    if idx is None:
        return

    push_history()

    editing_idx = idx
    selected_idx = idx


def delete_selected():
    global selected_idx

    if selected_idx is None or selected_idx >= len(text_items):
        return

    push_history()

    del text_items[selected_idx]
    selected_idx = None

    show_toast("Text deleted")


def style_target():
    """The text that color / size changes apply to: the one being typed, else the selected one."""
    idx = editing_idx if editing_idx is not None else selected_idx

    if idx is None or idx >= len(text_items):
        return None

    return text_items[idx]


def set_text_color(color):
    item = style_target()

    if item is None or item["color"] == list(color):
        return

    push_history()
    item["color"] = list(color)


def set_text_size(size):
    item = style_target()

    if item is None:
        return

    size = max(MIN_TEXT_SIZE, min(MAX_TEXT_SIZE, size))

    if item["size"] == size:
        return

    push_history()
    item["size"] = size
    measure_text(item)


def change_selected_size(delta):
    item = style_target()

    if item is None:
        return

    set_text_size(item["size"] + delta)
    show_toast(f"Text size {item['size']}")


def handle_text_key(key):
    """Keys while typing: they go into the text instead of triggering shortcuts."""
    if editing_idx is None or editing_idx >= len(text_items):
        return

    item = text_items[editing_idx]

    if key == 27:                         # Esc
        finish_editing()

    elif key == 13:                       # Enter = new line
        item["text"] += "\n"

    elif key == 8:                        # Backspace
        item["text"] = item["text"][:-1]

    elif 32 <= key <= 126:                # normal characters
        item["text"] += chr(key)


# ---------- Shapes ----------

def shape_bbox(s):
    return (
        min(s["x1"], s["x2"]),
        min(s["y1"], s["y2"]),
        max(s["x1"], s["x2"]),
        max(s["y1"], s["y2"]),
    )


def draw_arrow_head(img, tail, tip, color, width):
    """Filled arrow head at 'tip', pointing away from 'tail'."""
    dx = tip[0] - tail[0]
    dy = tip[1] - tail[1]
    length = (dx * dx + dy * dy) ** 0.5

    if length < 1:
        return

    ux, uy = dx / length, dy / length

    head = min(max(22, width * 5), length * 0.6)       # bigger heads are easier to see (and to read for the AI)
    half = head * 0.45

    base_x = tip[0] - ux * head
    base_y = tip[1] - uy * head

    left = (int(base_x - uy * half), int(base_y + ux * half))
    right = (int(base_x + uy * half), int(base_y - ux * half))

    cv2.fillConvexPoly(img, np.array([tip, left, right], np.int32), color, AA)


def draw_shape(img, s):
    color = tuple(int(c) for c in s["color"])
    w = int(s["thickness"])
    kind = s["type"]

    if kind == "arrow":
        p1 = (int(s["x1"]), int(s["y1"]))
        p2 = (int(s["x2"]), int(s["y2"]))

        cv2.line(img, p1, p2, color, w, AA)
        draw_arrow_head(img, p1, p2, color, w)
        return

    left, top, right, bottom = shape_bbox(s)

    if kind == "rectangle":
        cv2.rectangle(img, (left, top), (right, bottom), color, w, AA)

    elif kind == "circle":
        center = ((left + right) // 2, (top + bottom) // 2)
        axes = (max((right - left) // 2, 1), max((bottom - top) // 2, 1))

        cv2.ellipse(img, center, axes, 0, 0, 360, color, w, AA)

    elif kind == "triangle":
        pts = np.array(
            [[(left + right) // 2, top], [left, bottom], [right, bottom]],
            np.int32,
        )

        cv2.polylines(img, [pts], True, color, w, AA)

    elif kind == "graph":
        mid_x = (left + right) // 2
        mid_y = (top + bottom) // 2

        cv2.line(img, (left, mid_y), (right, mid_y), color, w, AA)
        cv2.line(img, (mid_x, top), (mid_x, bottom), color, w, AA)

        # an arrow head on all four ends of the two axes
        draw_arrow_head(img, (left, mid_y), (right, mid_y), color, w)
        draw_arrow_head(img, (right, mid_y), (left, mid_y), color, w)
        draw_arrow_head(img, (mid_x, bottom), (mid_x, top), color, w)
        draw_arrow_head(img, (mid_x, top), (mid_x, bottom), color, w)


def shape_handles(s):
    """The grab points of a shape: two ends for an arrow, four corners for the rest."""
    if s["type"] == "arrow":
        return [("start", (s["x1"], s["y1"])), ("end", (s["x2"], s["y2"]))]

    left, top, right, bottom = shape_bbox(s)

    return [
        ("tl", (left, top)),
        ("tr", (right, top)),
        ("bl", (left, bottom)),
        ("br", (right, bottom)),
    ]


def draw_shape_selection(img, s):
    if s["type"] != "arrow":
        left, top, right, bottom = shape_bbox(s)
        cv2.rectangle(img, (left - 4, top - 4), (right + 4, bottom + 4), (246, 130, 59), 1, AA)

    for _, (hx, hy) in shape_handles(s):
        cv2.circle(img, (int(hx), int(hy)), 7, WHITE, -1, AA)
        cv2.circle(img, (int(hx), int(hy)), 7, (246, 130, 59), 2, AA)


def draw_shape_items(img, ui=True):
    """Draw every shape onto img. ui=False skips the selection handles and the live preview."""
    for i, s in enumerate(shape_items):
        draw_shape(img, s)

        if ui and i == selected_shape_idx:
            draw_shape_selection(img, s)

    if ui and shape_draft is not None:
        draw_shape(img, shape_draft)


def dist_point_segment(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy

    if length_sq == 0:
        return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5

    k = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))

    cx, cy = ax + k * dx, ay + k * dy

    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def shape_hit(s, x, y):
    pad = 10 + int(s["thickness"]) // 2

    if s["type"] == "arrow":
        return dist_point_segment(x, y, s["x1"], s["y1"], s["x2"], s["y2"]) <= pad

    left, top, right, bottom = shape_bbox(s)

    if s["type"] == "graph":
        mid_x = (left + right) // 2
        mid_y = (top + bottom) // 2

        return (
            dist_point_segment(x, y, left, mid_y, right, mid_y) <= pad
            or dist_point_segment(x, y, mid_x, top, mid_x, bottom) <= pad
        )

    return left - pad <= x <= right + pad and top - pad <= y <= bottom + pad


def find_shape_at(x, y):
    for i in range(len(shape_items) - 1, -1, -1):
        if shape_hit(shape_items[i], x, y):
            return i

    return None


def start_shape_draft(x, y, source):
    global shape_draft, shape_draft_source

    shape_draft = {
        "type": shape_mode,
        "x1": x,
        "y1": y,
        "x2": x,
        "y2": y,
        "color": list(current_color),
        "thickness": SHAPE_WIDTHS.get(current_thickness, 5),
    }
    shape_draft_source = source


def finalize_shape_draft():
    """The drag ended: keep the shape (unless it was just a click)."""
    global shape_draft, shape_draft_source, shape_mode, selected_shape_idx, selected_idx

    d = shape_draft
    shape_draft = None
    shape_draft_source = None

    if d is None:
        return

    if max(abs(d["x2"] - d["x1"]), abs(d["y2"] - d["y1"])) < MIN_SHAPE_SIZE:
        return

    if d["type"] != "arrow":
        d["x1"], d["y1"], d["x2"], d["y2"] = shape_bbox(d)

    push_history()
    shape_items.append(d)

    selected_shape_idx = len(shape_items) - 1
    selected_idx = None

    if not SHAPE_STAY_ACTIVE:
        shape_mode = None


def cancel_shape_tools():
    global shape_draft, shape_draft_source, shape_mode, shapes_menu_open, selected_shape_idx

    shape_draft = None
    shape_draft_source = None
    shape_mode = None
    shapes_menu_open = False
    selected_shape_idx = None

    show_toast("Shape tool off")


def delete_selected_shape():
    global selected_shape_idx

    if selected_shape_idx is None or selected_shape_idx >= len(shape_items):
        return

    push_history()

    del shape_items[selected_shape_idx]
    selected_shape_idx = None

    show_toast("Shape deleted")


def set_shape_color(color):
    if selected_shape_idx is None or selected_shape_idx >= len(shape_items):
        return

    item = shape_items[selected_shape_idx]

    if item["color"] == list(color):
        return

    push_history()
    item["color"] = list(color)


def set_shape_width(width):
    if selected_shape_idx is None or selected_shape_idx >= len(shape_items):
        return

    item = shape_items[selected_shape_idx]

    if item["thickness"] == width:
        return

    push_history()
    item["thickness"] = width


def begin_shape_interaction(x, y):
    """Mouse press on the board with no tool armed: grab a handle or the body of a shape.
    Returns True if a shape was hit."""
    global selected_shape_idx, selected_idx, shape_drag

    # 1. the handles of the shape that is already selected
    if selected_shape_idx is not None and selected_shape_idx < len(shape_items):
        s = shape_items[selected_shape_idx]
        left, top, right, bottom = shape_bbox(s)

        opposite = {"tl": (right, bottom), "tr": (left, bottom), "bl": (right, top), "br": (left, top)}

        for name, (hx, hy) in shape_handles(s):
            if (x - hx) ** 2 + (y - hy) ** 2 <= HANDLE_HIT ** 2:
                shape_drag = {
                    "mode": "handle",
                    "idx": selected_shape_idx,
                    "handle": name,
                    "anchor": opposite.get(name),
                    "start": (x, y),
                    "last": (x, y),
                    "moved": False,
                }
                return True

    # 2. the body of any shape
    idx = find_shape_at(x, y)

    if idx is None:
        return False

    selected_shape_idx = idx
    selected_idx = None

    shape_drag = {
        "mode": "move",
        "idx": idx,
        "start": (x, y),
        "last": (x, y),
        "moved": False,
    }

    return True


def update_shape_drag(x, y):
    d = shape_drag

    if d is None or d["idx"] >= len(shape_items):
        return

    if not d["moved"]:
        if abs(x - d["start"][0]) + abs(y - d["start"][1]) < 3:
            return                        # ignore tiny jitter of a plain click

        push_history()                    # one undo step for the whole drag
        d["moved"] = True

    s = shape_items[d["idx"]]

    if d["mode"] == "move":
        dx = x - d["last"][0]
        dy = y - d["last"][1]

        s["x1"] += dx
        s["x2"] += dx
        s["y1"] += dy
        s["y2"] += dy

        d["last"] = (x, y)

    elif s["type"] == "arrow":
        if d["handle"] == "start":
            s["x1"], s["y1"] = x, y
        else:
            s["x2"], s["y2"] = x, y

    else:
        ax, ay = d["anchor"]

        s["x1"], s["x2"] = sorted((ax, x))
        s["y1"], s["y2"] = sorted((ay, y))


# ---------- Shapes dropdown ----------

def shapes_menu_rect(i):
    x1 = SHAPES_BTN[0]
    y1 = SHAPES_BTN[3] + 6 + i * 36

    return (x1, y1, x1 + 160, y1 + 34)


def in_shapes_menu(x, y):
    if not shapes_menu_open:
        return False

    return any(in_rect(x, y, shapes_menu_rect(i)) for i in range(len(SHAPE_MENU)))


def shapes_ui_hit(x, y):
    """'btn' for the Shapes button, an item number for a menu entry, else None."""
    if in_rect(x, y, SHAPES_BTN):
        return "btn"

    if shapes_menu_open:
        for i in range(len(SHAPE_MENU)):
            if in_rect(x, y, shapes_menu_rect(i)):
                return i

    return None


def activate_shapes_ui(hit):
    global shapes_menu_open, shape_mode, require_release, selected_shape_idx

    if hit == "btn":
        shapes_menu_open = not shapes_menu_open
        return

    kind, label = SHAPE_MENU[hit]

    shapes_menu_open = False
    finalize_shape_draft()

    shape_mode = kind
    require_release = True               # let go of the pinch before the next drawing starts

    if kind is None:
        show_toast("Pen: draw freehand")
    else:
        selected_shape_idx = None
        show_toast(f"{label}: drag on the board to draw it", 3)


def check_shapes_ui(x, y):
    """Pinch on the Shapes button or menu (acts once when the cursor arrives)."""
    global shapes_hover_last

    hit = shapes_ui_hit(x, y)

    if hit is not None and hit != shapes_hover_last:
        activate_shapes_ui(hit)

    shapes_hover_last = hit


# ---------- Test mode (collects the numbers for the report) ----------

def build_test_schedule():
    """The same cue schedule every time (fixed seed), so lighting conditions compare fairly."""
    rng = random.Random(7)

    segments = [("open", 3.0)]                       # time to get ready

    for _ in range(TEST_PAIRS):
        segments.append(("pinch", round(rng.uniform(1.6, 3.0), 2)))
        segments.append(("open", round(rng.uniform(1.6, 3.0), 2)))

    return segments


def test_cue_at(t):
    """(cue, seconds since this cue started, seconds left, cue number) at time t."""
    elapsed = 0.0

    for index, (cue, duration) in enumerate(test_segments):
        if t < elapsed + duration:
            return cue, t - elapsed, elapsed + duration - t, index

        elapsed += duration

    return None, 0.0, 0.0, len(test_segments)


def start_test():
    global test_running, test_segments, test_start, test_rows, test_started_at

    test_segments = build_test_schedule()
    test_rows = []
    test_start = time.perf_counter()
    test_started_at = time.strftime("%Y%m%d_%H%M%S")
    test_running = True

    show_toast("Test started. Follow the cue. Space stops it.", 3)


def log_test_frame(hand_found, mediapipe_ms):
    t = time.perf_counter() - test_start
    cue, age, remaining, index = test_cue_at(t)

    if cue is None:
        stop_test()
        return

    test_rows.append([
        round(t, 4),
        TEST_LABEL,
        cue,
        round(age, 3),
        int(hand_found),
        round(pinch_value, 4) if (hand_found and pinch_value is not None) else "",
        int(pinch_state) if hand_found else 0,
        int(pen_committed),
        round(cam.capture_fps, 1),
        round(mediapipe_ms, 2),
    ])


def stop_test():
    """Save the log (CSV) and the settings used (JSON) into the logs folder."""
    global test_running

    if not test_running:
        return

    test_running = False

    if len(test_rows) < 30:
        show_toast("Test too short: nothing saved", 3)
        return

    os.makedirs(TEST_DIR, exist_ok=True)

    base = os.path.join(TEST_DIR, f"test_{TEST_LABEL}_{test_started_at}")

    with open(base + ".csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(TEST_COLUMNS)
        writer.writerows(test_rows)

    meta = {
        "light": TEST_LABEL,
        "started": test_started_at,
        "frames": len(test_rows),
        "settings": {
            "PINCH_ENTER_RATIO": PINCH_ENTER_RATIO,
            "PINCH_EXIT_RATIO": PINCH_EXIT_RATIO,
            "PEN_DOWN_FRAMES": PEN_DOWN_FRAMES,
            "PEN_UP_FRAMES": PEN_UP_FRAMES,
            "HAND_LOST_GRACE": HAND_LOST_GRACE,
            "DETECTION_CONF": DETECTION_CONF,
            "TRACKING_CONF": TRACKING_CONF,
            "HAND_MODEL_COMPLEXITY": HAND_MODEL_COMPLEXITY,
            "TRACK_SIZE": [TRACK_W, TRACK_H],
            "CAMERA_INDEX": CAMERA_INDEX,
            "CAMERA_SIZE": [CAM_W, CAM_H],
            "TARGET_FPS": TARGET_FPS,
            "MIRROR_VIEW": MIRROR_VIEW,
            "smoothing": smoothing,
            "EXPOSURE_MODE": "fast" if cam.manual_mode else "auto",
            "EXPOSURE_VALUE": cam.exposure,
            "FAST_TARGET": exposure_target,
        },
        "cue_schedule": test_segments,
    }

    with open(base + ".json", "w", encoding="utf-8") as file:
        json.dump(meta, file, indent=2)

    print(f"[TEST] saved {base}.csv  ({len(test_rows)} frames)")
    print("[TEST] next: python3 analyze_test.py logs")

    show_toast(f"Saved {base}.csv", 5)


def toggle_test():
    if test_running:
        # An accidental double press (or key repeat) right after the start must not end the test
        if time.perf_counter() - test_start < 5.0:
            return

        stop_test()
    else:
        start_test()


# ==========================================
# 5. UI DRAWING HELPERS
# ==========================================

def rounded_rect(img, x1, y1, x2, y2, r, color):
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)

    corners = [
        (x1 + r, y1 + r),
        (x2 - r, y1 + r),
        (x1 + r, y2 - r),
        (x2 - r, y2 - r)
    ]

    for cx, cy in corners:
        cv2.circle(img, (cx, cy), r, color, -1, AA)


def draw_ui(display):
    # Blend only the toolbar region instead of the whole frame (much cheaper)
    bx1, by1, bx2, by2 = BAR
    roi = display[by1:by2, bx1:bx2]
    overlay = roi.copy()

    rounded_rect(overlay, 0, 0, bx2 - bx1, by2 - by1, 38, PANEL_COLOR)

    display[by1:by2, bx1:bx2] = cv2.addWeighted(overlay, 0.8, roi, 0.2, 0)

    # Color selection
    for cx, col in COLOR_ITEMS:
        cv2.circle(display, (cx, BAR_CY), 17, col, -1, AA)

        if col == WHITE:
            cv2.circle(display, (cx, BAR_CY), 17, (0, 0, 0), 1, AA)

        selected = (
            (col == current_color and not eraser_selected)
            or (col == WHITE and eraser_selected)
        )

        if selected:
            cv2.circle(display, (cx, BAR_CY), 24, WHITE, 2, AA)
        else:
            cv2.circle(display, (cx, BAR_CY), 20, GREY, 1, AA)

    cv2.line(display, (630, 32), (630, 68), GREY, 1, AA)

    # Brush thickness
    for cx, thickness in THICK_ITEMS:
        radius = thickness // 2 + 3

        cv2.circle(display, (cx, BAR_CY), radius, (220, 220, 220), -1, AA)

        if thickness == current_thickness:
            cv2.circle(display, (cx, BAR_CY), 24, WHITE, 2, AA)

    cv2.line(display, (830, 32), (830, 68), GREY, 1, AA)

    # View button
    x1, y1, x2, y2 = VIEW_BTN

    rounded_rect(display, x1, y1, x2, y2, 18, PILL_COLOR)

    label = "View: Board" if show_whiteboard else "View: Camera"

    size = cv2.getTextSize(label, FONT, 0.5, 1)[0]

    tx = x1 + (x2 - x1 - size[0]) // 2
    ty = y1 + (y2 - y1 + size[1]) // 2

    cv2.putText(display, label, (tx, ty), FONT, 0.5, TEXT_COLOR, 1, AA)


def draw_convert_button(display):
    x1, y1, x2, y2 = CONVERT_BTN

    rounded_rect(display, x1, y1, x2, y2, 18, PILL_COLOR)

    label = "Preparing..." if ocr_running else "Prepare Notes"

    size = cv2.getTextSize(label, FONT, 0.5, 1)[0]

    tx = x1 + (x2 - x1 - size[0]) // 2
    ty = y1 + (y2 - y1 + size[1]) // 2

    cv2.putText(display, label, (tx, ty), FONT, 0.5, TEXT_COLOR, 1, AA)


def draw_undo_button(display):
    x1, y1, x2, y2 = UNDO_BTN

    rounded_rect(display, x1, y1, x2, y2, 18, PILL_COLOR)

    label = f"Undo ({len(undo_stack)})"
    color = TEXT_COLOR if undo_stack else GREY      # greyed out when there is nothing to undo

    size = cv2.getTextSize(label, FONT, 0.5, 1)[0]

    tx = x1 + (x2 - x1 - size[0]) // 2
    ty = y1 + (y2 - y1 + size[1]) // 2

    cv2.putText(display, label, (tx, ty), FONT, 0.5, color, 1, AA)


def draw_text_button(display):
    x1, y1, x2, y2 = TEXT_BTN

    active = text_armed or editing_idx is not None

    rounded_rect(display, x1, y1, x2, y2, 18, MODE_COLORS["Drawing"] if active else PILL_COLOR)

    if editing_idx is not None:
        label = "Typing..."
    elif text_armed:
        label = "Click board"
    else:
        label = "Text (T)"

    size = cv2.getTextSize(label, FONT, 0.5, 1)[0]

    tx = x1 + (x2 - x1 - size[0]) // 2
    ty = y1 + (y2 - y1 + size[1]) // 2

    cv2.putText(display, label, (tx, ty), FONT, 0.5, TEXT_COLOR, 1, AA)


def draw_shapes_ui(display):
    x1, y1, x2, y2 = SHAPES_BTN

    on = shape_mode is not None

    rounded_rect(display, x1, y1, x2, y2, 18, MODE_COLORS["Drawing"] if on else PILL_COLOR)

    label = dict(SHAPE_MENU).get(shape_mode) if on else "Shapes"

    size = cv2.getTextSize(label, FONT, 0.5, 1)[0]

    tx = x1 + 14
    ty = y1 + (y2 - y1 + size[1]) // 2

    cv2.putText(display, label, (tx, ty), FONT, 0.5, TEXT_COLOR, 1, AA)

    # small down arrow
    cy = (y1 + y2) // 2
    tri = np.array([[x2 - 28, cy - 3], [x2 - 14, cy - 3], [x2 - 21, cy + 5]], np.int32)
    cv2.fillConvexPoly(display, tri, TEXT_COLOR, AA)

    if not shapes_menu_open:
        return

    for i, (kind, text) in enumerate(SHAPE_MENU):
        mx1, my1, mx2, my2 = shapes_menu_rect(i)

        chosen = (kind == shape_mode) and (kind is not None or shape_mode is None)

        rounded_rect(display, mx1, my1, mx2, my2, 14, MODE_COLORS["Drawing"] if chosen else PANEL_COLOR)

        size = cv2.getTextSize(text, FONT, 0.5, 1)[0]

        cv2.putText(
            display, text, (mx1 + 14, my1 + (my2 - my1 + size[1]) // 2),
            FONT, 0.5, TEXT_COLOR, 1, AA
        )


def draw_test_overlay(display):
    if TEST_LABEL is None:
        return

    if not test_running:
        text = f"TEST MODE [{TEST_LABEL}]: press Space to start. Keep your hand in the middle of the board."

        cv2.putText(display, text, (20, 150), FONT, 0.7, (0, 0, 0), 4, AA)
        cv2.putText(display, text, (20, 150), FONT, 0.7, (0, 215, 255), 2, AA)
        return

    t = time.perf_counter() - test_start
    cue, age, remaining, index = test_cue_at(t)

    if cue is None:
        return

    color = (94, 197, 34) if cue == "pinch" else (0, 165, 255)
    word = "PINCH" if cue == "pinch" else "OPEN HAND"

    size = cv2.getTextSize(word, FONT, 2.6, 6)[0]
    x = (W - size[0]) // 2

    cv2.putText(display, word, (x, 190), FONT, 2.6, (0, 0, 0), 12, AA)
    cv2.putText(display, word, (x, 190), FONT, 2.6, color, 6, AA)

    info = f"{index + 1}/{len(test_segments)}   {remaining:.1f} s   [{TEST_LABEL}]   Space = stop"

    cv2.putText(display, info, (x, 230), FONT, 0.7, (0, 0, 0), 4, AA)
    cv2.putText(display, info, (x, 230), FONT, 0.7, TEXT_COLOR, 2, AA)


def check_convert_button(x, y):
    global convert_hover_last_frame

    x1, y1, x2, y2 = CONVERT_BTN

    hovering = (x1 <= x <= x2 and y1 <= y <= y2)

    if hovering and not convert_hover_last_frame:
        start_ocr()

    convert_hover_last_frame = hovering


def check_undo_button(x, y):
    global undo_hover_last_frame

    x1, y1, x2, y2 = UNDO_BTN

    hovering = (x1 <= x <= x2 and y1 <= y <= y2)

    if hovering and not undo_hover_last_frame:
        trigger_undo_button()

    undo_hover_last_frame = hovering


def check_text_button(x, y):
    global text_hover_last_frame

    x1, y1, x2, y2 = TEXT_BTN

    hovering = (x1 <= x <= x2 and y1 <= y <= y2)

    if hovering and not text_hover_last_frame:
        arm_text()

    text_hover_last_frame = hovering


def draw_mode_pill(display, text):
    color = MODE_COLORS.get(text, GREY)

    size = cv2.getTextSize(text, FONT, 0.7, 2)[0]

    x1, y1 = 20, H - 70
    x2, y2 = x1 + 38 + size[0] + 18, H - 24

    rounded_rect(display, x1, y1, x2, y2, 23, PANEL_COLOR)

    mid = (y1 + y2) // 2

    cv2.circle(display, (x1 + 22, mid), 7, color, -1, AA)

    cv2.putText(
        display, text, (x1 + 38, mid + size[1] // 2),
        FONT, 0.7, TEXT_COLOR, 2, AA
    )


def draw_crosshair(display, pos, color, filled):
    x, y = pos

    cv2.line(display, (x - 20, y), (x + 20, y), color, 2, AA)
    cv2.line(display, (x, y - 20), (x, y + 20), color, 2, AA)

    cv2.circle(display, (x, y), 6, color, -1 if filled else 2, AA)


# ==========================================
# 6. TOOLBAR INTERACTION
# ==========================================

def in_rect(x, y, rect):
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def in_toolbar(x, y):
    return (
        BAR[0] - 10 <= x <= BAR[2] + 10
        and y <= BAR[3] + 10
    ) or (
        in_rect(x, y, CONVERT_BTN)
        or in_rect(x, y, UNDO_BTN)
        or in_rect(x, y, TEXT_BTN)
        or in_rect(x, y, SHAPES_BTN)
        or in_shapes_menu(x, y)
    )


def check_toolbar_selection(x, y):
    global current_color
    global current_thickness
    global eraser_selected

    for cx, col in COLOR_ITEMS:
        if (x - cx) ** 2 + (y - BAR_CY) ** 2 <= 28 ** 2:
            if col == WHITE:
                eraser_selected = True          # the white circle is the eraser: text keeps its color
            else:
                eraser_selected = False
                current_color = col
                set_text_color(col)             # also recolor the selected / typing text
                set_shape_color(col)            # ...or the selected shape

    for cx, thickness in THICK_ITEMS:
        if (x - cx) ** 2 + (y - BAR_CY) ** 2 <= 28 ** 2:
            current_thickness = thickness
            set_text_size(TEXT_SIZES.get(thickness, TEXT_SIZE))   # also resize the selected / typing text
            set_shape_width(SHAPE_WIDTHS.get(thickness, 5))       # ...or change the selected shape's line width


def check_view_button(x, y):
    global show_whiteboard
    global btn_hover_last_frame

    x1, y1, x2, y2 = VIEW_BTN

    hovering = (x1 <= x <= x2 and y1 <= y <= y2)

    if hovering and not btn_hover_last_frame:
        show_whiteboard = not show_whiteboard

    btn_hover_last_frame = hovering


def mouse_callback(event, x, y, flags, param):
    global show_whiteboard, shapes_menu_open
    global selected_idx, drag_idx, drag_dx, drag_dy, drag_moved
    global selected_shape_idx, shape_drag

    if event == cv2.EVENT_LBUTTONDOWN:
        # ----- shapes button and dropdown -----
        ui_hit = shapes_ui_hit(x, y)

        if ui_hit is not None:
            activate_shapes_ui(ui_hit)
            return

        shapes_menu_open = False           # a click anywhere else closes the dropdown

        # ----- toolbar buttons -----
        check_toolbar_selection(x, y)

        if in_rect(x, y, VIEW_BTN):
            show_whiteboard = not show_whiteboard

        if in_rect(x, y, CONVERT_BTN):
            start_ocr()

        if in_rect(x, y, UNDO_BTN):
            do_undo()

        if in_rect(x, y, TEXT_BTN):
            arm_text()
            return

        if in_toolbar(x, y):
            return

        # ----- clicks on the board -----
        if text_armed:
            begin_new_text(x, y)
            return

        if shape_mode is not None:
            start_shape_draft(x, y, "mouse")
            return

        hit = find_text_at(x, y)

        if hit is None:
            finish_editing()
            selected_idx = None

            # No text here: maybe a shape (grab a handle, or the body to move it)
            if begin_shape_interaction(x, y):
                return

            selected_shape_idx = None
            return

        if editing_idx is not None and hit != editing_idx:
            # Clicked another text while typing: stop typing first (this can remove an empty text)
            finish_editing()
            hit = find_text_at(x, y)

            if hit is None:
                selected_idx = None
                return

        if hit == editing_idx:
            return                         # clicked inside the text being typed

        # Select the text and get ready to drag it
        selected_shape_idx = None
        selected_idx = hit
        drag_idx = hit
        drag_dx = x - text_items[hit]["x"]
        drag_dy = y - text_items[hit]["y"]
        drag_moved = False

    elif event == cv2.EVENT_MOUSEMOVE:
        left_down = bool(flags & cv2.EVENT_FLAG_LBUTTON)

        if shape_draft is not None and shape_draft_source == "mouse" and left_down:
            shape_draft["x2"] = x
            shape_draft["y2"] = y

        elif shape_drag is not None and left_down:
            update_shape_drag(x, y)

        elif drag_idx is not None and left_down:
            if drag_idx >= len(text_items):
                drag_idx = None
                return

            if not drag_moved:
                push_history()             # one undo step for the whole drag
                drag_moved = True

            text_items[drag_idx]["x"] = x - drag_dx
            text_items[drag_idx]["y"] = y - drag_dy

    elif event == cv2.EVENT_LBUTTONUP:
        if shape_draft is not None and shape_draft_source == "mouse":
            finalize_shape_draft()

        shape_drag = None
        drag_idx = None

    elif event == cv2.EVENT_LBUTTONDBLCLK:
        hit = find_text_at(x, y)

        if hit is not None:
            drag_idx = None
            begin_edit(hit)


# ==========================================
# 7. WINDOW INITIALIZATION
# ==========================================

cv2.namedWindow("Whiteboard", cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback("Whiteboard", mouse_callback)

print("\n--- AI Whiteboard Pipeline Active ---")
print("Keys: Q quit | C clear | S save | Z undo | Y redo | T text | Backspace delete selected text | F flip | L hand skeleton | G camera ghost | P pinch readout | [ ] smoothing | M fast/auto exposure | E darker | R brighter (fast mode)\n")
if TEST_LABEL is not None:
    print(f"*** TEST MODE [{TEST_LABEL}]: press Space, then follow the PINCH / OPEN HAND cues for about 2 minutes. ***\n")

print("Text: press T (or the Text button), click on the board, type. Esc or click elsewhere to finish.")
print("      Pick a color or thickness in the toolbar to restyle the selected text. + and - change its size.")
print("Shapes: open the Shapes dropdown, pick one, then drag on the board (mouse or pinch).")
print("      Click a shape to select it: drag to move, drag a corner dot to resize, Backspace deletes, Esc turns the tool off.\n")
print("      Drag a text with the mouse to move it. Double-click a text to edit it.\n")

last_frame_id = -1
frame_count = 0
last_fps_time = time.perf_counter()

# Per-stage timing (seconds, summed over the current 1-second window)
stage = {"prep": 0.0, "mediapipe": 0.0, "compose": 0.0, "ui+show": 0.0}
stage_n = 0


# ==========================================
# 8. MAIN INTERACTION LOOP
# ==========================================

try:
    while True:
        # Block until the camera thread delivers a new frame (no sleep polling).
        # On timeout, keep the window responsive and still allow quitting.
        if not cam.new_frame.wait(timeout=0.1):
            if cv2.waitKey(1) & 0xFF == ord("q") and editing_idx is None:
                break
            continue

        cam.new_frame.clear()

        success, raw_frame, frame_id, stamp = cam.get_live_frame(last_frame_id)

        if not success or raw_frame is None:
            continue

        last_frame_id = frame_id

        t0 = time.perf_counter()

        # Resize only if the camera isn't already delivering W x H
        if raw_frame.shape[1] != W or raw_frame.shape[0] != H:
            frame = cv2.resize(raw_frame, (W, H), interpolation=cv2.INTER_AREA)
        else:
            frame = raw_frame.copy()

        # Flipping happens before hand tracking, so the cursor stays aligned either way.
        if MIRROR_VIEW:
            frame = cv2.flip(frame, 1)

        # Hand tracking on a smaller copy
        tracking_frame = cv2.resize(frame, (TRACK_W, TRACK_H), interpolation=cv2.INTER_AREA)

        # Fast exposure mode: keep the picture at a steady brightness (checked a few times a second)
        if cam.manual_mode and frame_id % 6 == 0:
            update_exposure(float(tracking_frame.mean()), time.perf_counter())
        rgb_frame = cv2.cvtColor(tracking_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False

        t1 = time.perf_counter()
        results = hands.process(rgb_frame)
        t2 = time.perf_counter()

        mode_text = ""
        cursor_pos = None
        cursor_color = (150, 150, 150)

        pen_down = False
        inking_now = False
        toolbar_touch_now = False

        if results.multi_hand_landmarks:
            lost_count = 0

            for hand_landmarks in results.multi_hand_landmarks:
                lm = hand_landmarks.landmark

                # Pinch strength relative to hand size, with hysteresis
                pinch_value = pinch_ratio(lm, W, H)

                if pinch_state:
                    pinching = pinch_value < PINCH_EXIT_RATIO
                else:
                    pinching = pinch_value < PINCH_ENTER_RATIO

                pinch_state = pinching

                # Debounce the pen: count consecutive pinched / open frames
                if pinching:
                    pinch_count += 1
                    release_count = 0
                else:
                    release_count += 1
                    pinch_count = 0

                if not pen_committed and pinch_count >= PEN_DOWN_FRAMES:
                    pen_committed = True
                    ink_x, ink_y = None, None        # start a fresh stroke here

                elif pen_committed and release_count >= PEN_UP_FRAMES:
                    pen_committed = False
                    ink_x, ink_y = None, None

                # Pen is up: the next pen-down is a new action with its own undo step
                if not pen_committed:
                    action_open = False
                    require_release = False

                # Cursor position: midpoint between thumb and index tips
                raw_x = int((lm[4].x + lm[8].x) / 2 * W)
                raw_y = int((lm[4].y + lm[8].y) / 2 * H)

                if prev_x is None:
                    prev_x, prev_y = raw_x, raw_y

                raw_jump = (
                    (raw_x - prev_x) ** 2
                    + (raw_y - prev_y) ** 2
                ) ** 0.5

                if raw_jump > MAX_JUMP:
                    # Very fast move or a tracking glitch: snap to the new position.
                    smooth_x, smooth_y = raw_x, raw_y
                    ink_x, ink_y = None, None
                else:
                    # Smooth cursor movement
                    smooth_x = int(prev_x * smoothing + raw_x * (1 - smoothing))
                    smooth_y = int(prev_y * smoothing + raw_y * (1 - smoothing))

                cursor_pos = (smooth_x, smooth_y)
                pen_down = pen_committed

                if pen_committed and pinching:
                    if in_toolbar(smooth_x, smooth_y) and not test_running:
                        toolbar_touch_now = True

                        check_toolbar_selection(smooth_x, smooth_y)
                        check_view_button(smooth_x, smooth_y)
                        check_convert_button(smooth_x, smooth_y)
                        check_undo_button(smooth_x, smooth_y)
                        check_text_button(smooth_x, smooth_y)
                        check_shapes_ui(smooth_x, smooth_y)

                        # Moving into the toolbar ends a shape drag made with the pinch
                        if shape_draft is not None and shape_draft_source == "pinch":
                            finalize_shape_draft()

                        ink_x, ink_y = None, None

                        # Moving into the toolbar ends the drawing action
                        action_open = False

                        mode_text = "Hovering"

                    elif require_release or test_running:
                        # Just picked something from the menu: open the pinch once before drawing
                        mode_text = "Hovering"

                    elif shape_mode is not None or shape_draft is not None:
                        # Drawing a shape with the pinch: the first corner is where the pinch started
                        if shape_draft is None:
                            start_shape_draft(smooth_x, smooth_y, "pinch")
                        elif shape_draft_source == "pinch":
                            shape_draft["x2"] = smooth_x
                            shape_draft["y2"] = smooth_y

                        mode_text = "Drawing"

                    else:
                        # First point of a stroke: anchor here, no streak from the hover position
                        if ink_x is None:
                            ink_x, ink_y = smooth_x, smooth_y

                        # First change of this pen-down action: save the state for Undo
                        if not action_open:
                            push_history()
                            action_open = True

                        if eraser_selected:
                            cv2.line(
                                canvas,
                                (ink_x, ink_y),
                                (smooth_x, smooth_y),
                                WHITE,
                                ERASER_SIZE
                            )

                            erase_radius = ERASER_SIZE // 2 + 5

                            erase_points(smooth_x, smooth_y, erase_radius)

                            erase_points(
                                (ink_x + smooth_x) // 2,
                                (ink_y + smooth_y) // 2,
                                erase_radius
                            )

                            mode_text = "Erasing"

                        else:
                            cv2.line(
                                canvas,
                                (ink_x, ink_y),
                                (smooth_x, smooth_y),
                                current_color,
                                current_thickness,
                                AA
                            )

                            inking_now = True

                            if current_stroke is None:
                                current_stroke = new_stroke()

                            log_point(ink_x, ink_y, stamp)
                            log_point(smooth_x, smooth_y, stamp)

                            mode_text = "Drawing"

                        ink_x, ink_y = smooth_x, smooth_y

                elif pen_committed:
                    # The pinch flickered open for a frame or two. Hold the pen: draw nothing
                    # and keep the stroke open, so it continues if the pinch comes back.
                    inking_now = current_stroke is not None

                    mode_text = "Erasing" if eraser_selected else "Drawing"

                else:
                    mode_text = "Hovering"

                cursor_color = MODE_COLORS.get(mode_text, (150, 150, 150))

                prev_x, prev_y = smooth_x, smooth_y

                if SHOW_LANDMARKS:
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

        else:
            lost_count += 1

            if lost_count > HAND_LOST_GRACE:
                # The hand is really gone: lift the pen and reset
                prev_x, prev_y = None, None
                ink_x, ink_y = None, None
                pinch_state = False
                pinch_count = 0
                release_count = 0
                pen_committed = False
                action_open = False
                pinch_value = None
                btn_hover_last_frame = False
                convert_hover_last_frame = False
                undo_hover_last_frame = False
                text_hover_last_frame = False
                shapes_hover_last = None
                require_release = False

            elif pen_committed and current_stroke is not None:
                # Brief detection drop-out mid-stroke: keep the stroke open so it continues
                inking_now = True

        # Pinch left the toolbar (or released): the buttons can fire again next time
        if not toolbar_touch_now:
            undo_hover_last_frame = False
            text_hover_last_frame = False
            shapes_hover_last = None

        # The pinch opened (or the hand was lost): the shape being dragged is finished
        if shape_draft is not None and shape_draft_source == "pinch" and not pen_committed:
            finalize_shape_draft()

        # Test mode: log this frame (what the cue asked for vs. what the app detected)
        if test_running:
            log_test_frame(
                hand_found=bool(results.multi_hand_landmarks),
                mediapipe_ms=(t2 - t1) * 1000,
            )

        # Finalize stroke when drawing stops
        if not inking_now and current_stroke is not None:
            if current_stroke["points"]:
                strokes.append(current_stroke)

            current_stroke = None

        # Process OCR results
        if not ocr_result_queue.empty():
            status, result = ocr_result_queue.get()

            if status == "success":
                if result and len(result) == 2:
                    raw, corrected = result

                    if corrected and llm_ocr.last_notes_started:
                        show_toast("Board read. Notes are being saved to notes_out", 4)

                    elif corrected:
                        show_toast("Cloud unavailable: no notes were made (see terminal)", 4)

                    else:
                        show_toast("Nothing readable on the board", 3)

                else:
                    print("[OCR] Unexpected result format:", result)

            else:
                print("[OCR ERROR]", result)
                show_toast("Could not prepare notes (see terminal)", 4)

            ocr_running = False

        # Ink mask = every pixel that is not pure white (fast OpenCV version)
        ink_mask = cv2.bitwise_not(
            cv2.inRange(canvas, (255, 255, 255), (255, 255, 255))
        )

        # Choose display mode
        if show_whiteboard:
            if clean_notes_image is not None:
                display = clean_notes_image.copy()
            else:
                display = blank_page.copy()

            if ghost_on:
                # Faint live camera (with the hand skeleton) under the notes
                display = cv2.addWeighted(
                    display, 1 - NOTES_CAMERA_GHOST,
                    frame, NOTES_CAMERA_GHOST, 0
                )

            display = cv2.copyTo(canvas, ink_mask, display)

        else:
            frame = cv2.copyTo(canvas, ink_mask, frame)
            display = frame

        # Shapes go on top of the ink, typed text on top of the shapes
        draw_shape_items(display)

        # Typed text goes on top of the ink (and of the notes page)
        draw_text_items(display)

        t3 = time.perf_counter()

        # Draw interface
        draw_ui(display)
        draw_convert_button(display)
        draw_undo_button(display)
        draw_text_button(display)
        draw_shapes_ui(display)
        draw_test_overlay(display)

        if mode_text:
            draw_mode_pill(display, mode_text)

        # FPS calculation
        frame_count += 1

        now = time.perf_counter()
        elapsed_fps = now - last_fps_time

        if elapsed_fps >= 1.0:
            measured_fps = frame_count / elapsed_fps

            n = max(stage_n, 1)

            print(
                f"Capture: {cam.capture_fps:5.1f} FPS | "
                f"Processed: {measured_fps:5.1f} FPS | "
                f"ms/frame -> prep {stage['prep'] / n * 1000:4.1f} | "
                f"mediapipe {stage['mediapipe'] / n * 1000:4.1f} | "
                f"compose {stage['compose'] / n * 1000:4.1f} | "
                f"ui+show {stage['ui+show'] / n * 1000:4.1f}"
            )

            for k in stage:
                stage[k] = 0.0

            stage_n = 0

            frame_count = 0
            last_fps_time = now

        # Status information
        exposure_info = (
            f"fast exp {cam.exposure} (b {current_brightness:.0f})" if cam.manual_mode else "auto exp"
        )

        info = (
            f"Strokes: {len(strokes)}   smooth {smoothing:.2f}   {exposure_info}"
            "   Z: undo   Y: redo   T: text   S: save   C: clear   Q: quit"
        )

        cv2.putText(display, info, (W - 760, H - 30), FONT, 0.5, GREY, 1, AA)

        if time.time() < toast_until:
            cv2.putText(
                display, toast_text, (W - 560, H - 60),
                FONT, 0.6, (94, 197, 34), 2, AA
            )

        if cursor_pos:
            draw_crosshair(display, cursor_pos, cursor_color, filled=pen_down)

        if SHOW_PINCH_DEBUG and pinch_value is not None:
            debug_text = (
                f"pinch {pinch_value:.2f}   start < {PINCH_ENTER_RATIO}   "
                f"release > {PINCH_EXIT_RATIO}   pen {'DOWN' if pen_committed else 'up'}"
            )

            cv2.putText(display, debug_text, (20, 30), FONT, 0.6, (0, 0, 0), 3, AA)
            cv2.putText(display, debug_text, (20, 30), FONT, 0.6, (0, 255, 255), 1, AA)

        cv2.imshow("Whiteboard", display)

        key = cv2.waitKey(1) & 0xFF

        stage["prep"] += t1 - t0
        stage["mediapipe"] += t2 - t1
        stage["compose"] += t3 - t2
        stage["ui+show"] += time.perf_counter() - t3
        stage_n += 1

        # While typing, every key goes into the text (no shortcuts)
        if editing_idx is not None:
            if key != 255:
                handle_text_key(key)

        elif key == ord("q"):
            break

        elif key == ord("c"):
            # Clear is undoable too
            push_history()

            canvas[:] = 255
            strokes = []
            current_stroke = None
            action_open = False

            text_items = []
            selected_idx = None
            drag_idx = None

            shape_items = []
            selected_shape_idx = None
            shape_draft = None
            shape_draft_source = None
            shape_drag = None

            clean_notes_image = None
            ocr_text_display = ""
            notes_lines = []

        elif key == ord("s"):
            saved_path = save_strokes()
            print(f"Saved whiteboard: {saved_path}")

            show_toast("Saved!", 2)

        elif key == ord("z"):
            do_undo()

        elif key == ord("y"):
            do_redo()

        elif key == 32 and TEST_LABEL is not None:
            toggle_test()

        elif key == ord("t"):
            arm_text()

        elif key == 8 and selected_idx is not None:
            delete_selected()

        elif key == 8 and selected_shape_idx is not None:
            delete_selected_shape()

        elif key == 27:
            cancel_shape_tools()

        elif key in (ord("="), ord("+")) and selected_idx is not None:
            change_selected_size(4)

        elif key in (ord("-"), ord("_")) and selected_idx is not None:
            change_selected_size(-4)

        elif key == ord("f"):
            MIRROR_VIEW = not MIRROR_VIEW

        elif key == ord("l"):
            SHOW_LANDMARKS = not SHOW_LANDMARKS

        elif key == ord("g"):
            ghost_on = not ghost_on

        elif key == ord("p"):
            SHOW_PINCH_DEBUG = not SHOW_PINCH_DEBUG

        elif key == ord("["):
            smoothing = max(0.0, round(smoothing - 0.05, 2))     # snappier, less steady

        elif key == ord("]"):
            smoothing = min(0.9, round(smoothing + 0.05, 2))     # steadier, more lag

        elif key == ord("m"):
            toggle_fast_exposure()

        elif key == ord("e") and cam.manual_mode:
            exposure_target = max(70, exposure_target - 15)
            show_toast(f"Fast mode: darker picture (target {exposure_target})")

        elif key == ord("r") and cam.manual_mode:
            exposure_target = min(190, exposure_target + 15)
            show_toast(f"Fast mode: brighter picture (target {exposure_target})")

except KeyboardInterrupt:
    print("\nStopped by user.")

finally:
    if test_running:
        stop_test()

    cam.close()
    hands.close()
    cv2.destroyAllWindows()
    print("Whiteboard closed safely.")