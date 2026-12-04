"""Vision Reader for the Blind.

Give this tool a photo and it produces a clear, spoken-style description of
what is in front of you: the scene first, safety-relevant items next, then the
important objects with their positions in plain spatial words ("on your left",
"in the center", "near the bottom"), then any readable text, read out verbatim.

Two engines:

1. Vision engine (primary). When the environment variable GEMINI_API_KEY is
   set, the photo is sent to the Gemini vision API and the structured answer
   is rendered into the spoken format.
2. Offline file analysis (fallback, no key needed). Reads the image file
   itself: format, dimensions, file size, EXIF facts when present, and, for
   non-interlaced 8-bit PNG files, the real average colour, dominant colour
   and overall brightness computed by decoding the pixels with the standard
   library. It never guesses at the scene: it says plainly that a detailed
   description needs the vision key, and reports everything the file itself
   can honestly tell.

Usage:
    python reader.py photo.png
    python reader.py photo.jpg

The description is printed and also saved to description.txt beside the photo.

Author: Aryanmouli Cherupalli
License: MIT
"""

import base64
import json
import os
import struct
import sys
import urllib.error
import urllib.request
import zlib

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    + GEMINI_MODEL
    + ":generateContent"
)

VISION_PROMPT = """You are describing a photo out loud for a blind person who cannot see it.
Answer with JSON only, no markdown, in exactly this shape:
{"scene": "...", "objects": [{"name": "...", "position": "...", "detail": "..."}], "text_seen": "...", "safety": ["..."]}
Rules:
- "scene": one or two plain sentences summarising the whole scene.
- "objects": the most important objects, most important first. "position" must be one of:
  top-left, top, top-right, left, center, right, bottom-left, bottom, bottom-right.
  "detail": one short plain sentence about that object.
- "text_seen": every word of readable text in the image, copied exactly, or "" if there is none.
- "safety": anything safety relevant, for example stairs, vehicles, doors, obstacles,
  drops, traffic, hot or sharp items. Empty list if there is nothing safety relevant.
Use simple, concrete words. Do not invent anything you cannot see."""


class VisionReaderError(Exception):
    """Raised when a file cannot be read or analysed at all."""


# --------------------------------------------------------------------------
# Spoken format renderer (deterministic)
# --------------------------------------------------------------------------

_POSITION_WORDS = {
    "top": "near the top",
    "bottom": "near the bottom",
    "left": "on your left",
    "right": "on your right",
    "center": "in the center",
    "centre": "in the center",
    "middle": "in the center",
}


def position_words(position):
    """Translate a position token like 'bottom-left' into plain spatial words.

    'bottom-left' -> 'near the bottom, on your left'
    'center'      -> 'in the center'
    Already-worded phrases (containing 'your', or starting with 'near'/'in')
    are passed through unchanged.
    """
    if not position:
        return "in front of you"
    text = str(position).strip().lower()
    if "your" in text or text.startswith("near") or text.startswith("in "):
        return text
    parts = [p for p in text.replace("_", "-").replace(" ", "-").split("-") if p]
    phrases = []
    vertical = [p for p in parts if p in ("top", "bottom")]
    horizontal = [p for p in parts if p in ("left", "right", "center", "centre", "middle")]
    for part in vertical + horizontal:
        phrase = _POSITION_WORDS.get(part)
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    if not phrases:
        return "in front of you"
    return ", ".join(phrases)


def render_description(data):
    """Render the vision JSON into the spoken description format.

    Order: scene line, safety items first-class, objects with positions in
    plain words, then any text read out verbatim in quotes.
    """
    lines = []
    scene = str(data.get("scene") or "").strip()
    if scene:
        lines.append("You are looking at: " + scene)
    else:
        lines.append("I could not make out the scene in this photo.")

    safety = [str(s).strip() for s in (data.get("safety") or []) if str(s).strip()]
    if safety:
        lines.append("Safety first: " + "; ".join(safety) + ".")

    objects = data.get("objects") or []
    if objects:
        lines.append("Here is what is around you:")
        for obj in objects:
            name = str(obj.get("name") or "something").strip()
            if name:
                name = name[0].upper() + name[1:]
            line = name + ", " + position_words(obj.get("position")) + "."
            detail = str(obj.get("detail") or "").strip()
            if detail:
                line += " " + detail
            lines.append(line)

    text_seen = str(data.get("text_seen") or "").strip()
    if text_seen:
        lines.append('Text I can read: "' + text_seen + '"')

    return "\n".join(lines)


# --------------------------------------------------------------------------
# Vision engine (Gemini)
# --------------------------------------------------------------------------

def _mime_type(data, filename=""):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    ext = os.path.splitext(filename)[1].lower()
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".gif": "image/gif"}.get(ext, "image/jpeg")


def describe_with_vision(data, filename="", api_key=None):
    """Send the image to the Gemini vision API and render the spoken text."""
    api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise VisionReaderError("GEMINI_API_KEY is not set")
    payload = {
        "contents": [{
            "parts": [
                {"text": VISION_PROMPT},
                {"inline_data": {
                    "mime_type": _mime_type(data, filename),
                    "data": base64.b64encode(data).decode("ascii"),
                }},
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    request = urllib.request.Request(
        GEMINI_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise VisionReaderError("The vision service could not be reached: " + str(exc))
    try:
        text = result["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise VisionReaderError("The vision service returned an unreadable answer: " + str(exc))
    if not isinstance(parsed, dict):
        raise VisionReaderError("The vision service returned an unreadable answer")
    return render_description(parsed)


# --------------------------------------------------------------------------
# Offline file analysis (no key, no guessing)
# --------------------------------------------------------------------------

_NAMED_COLORS = [
    ("black", (0, 0, 0)),
    ("white", (255, 255, 255)),
    ("gray", (128, 128, 128)),
    ("red", (220, 30, 30)),
    ("orange", (240, 130, 20)),
    ("yellow", (245, 220, 40)),
    ("green", (40, 170, 60)),
    ("teal", (0, 160, 160)),
    ("blue", (40, 80, 220)),
    ("purple", (140, 60, 190)),
    ("pink", (240, 130, 180)),
    ("brown", (130, 85, 50)),
]


def _nearest_color_name(r, g, b):
    best_name, best_dist = None, None
    for name, (nr, ng, nb) in _NAMED_COLORS:
        dist = (r - nr) ** 2 + (g - ng) ** 2 + (b - nb) ** 2
        if best_dist is None or dist < best_dist:
            best_name, best_dist = name, dist
    return best_name


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_pixels(data):
    """Decode a non-interlaced 8-bit PNG with the standard library only.

    Supports colour types 0 (greyscale), 2 (RGB), 3 (palette) and 6 (RGBA).
    Returns (width, height, list of (r, g, b) tuples) or None when the PNG
    uses features outside that set (interlaced, 16-bit, ...).
    """
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    width = height = bit_depth = color_type = interlace = None
    palette = []
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        chunk_type = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        if chunk_type == b"IHDR" and len(chunk) >= 13:
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(
                ">IIBBBBB", chunk[:13])
        elif chunk_type == b"PLTE":
            palette = [tuple(chunk[i:i + 3]) for i in range(0, len(chunk) - 2, 3)]
        elif chunk_type == b"IDAT":
            idat.extend(chunk)
        elif chunk_type == b"IEND":
            break
        pos += 12 + length
    if width is None or bit_depth != 8 or interlace != 0:
        return None
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        return None
    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error:
        return None
    stride = width * channels
    if len(raw) < (stride + 1) * height:
        return None
    pixels = []
    prev = bytearray(stride)
    offset = 0
    for _y in range(height):
        filter_type = raw[offset]
        offset += 1
        line = bytearray(raw[offset:offset + stride])
        offset += stride
        if filter_type == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif filter_type == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif filter_type == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                line[i] = (line[i] + _paeth(a, b, c)) & 0xFF
        elif filter_type != 0:
            return None
        for x in range(width):
            base = x * channels
            if color_type == 0:
                v = line[base]
                pixels.append((v, v, v))
            elif color_type == 2:
                pixels.append((line[base], line[base + 1], line[base + 2]))
            elif color_type == 3:
                idx = line[base]
                pixels.append(palette[idx] if idx < len(palette) else (0, 0, 0))
            elif color_type == 4:
                v = line[base]
                pixels.append((v, v, v))
            else:  # 6 RGBA, ignore alpha
                pixels.append((line[base], line[base + 1], line[base + 2]))
        prev = line
    return width, height, pixels


def _jpeg_dimensions(data):
    """Read (width, height) from a JPEG's SOF marker, or (None, None)."""
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker = data[pos + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        if pos + 4 > len(data):
            break
        length = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2) and length >= 7:
            height = struct.unpack(">H", data[pos + 5:pos + 7])[0]
            width = struct.unpack(">H", data[pos + 7:pos + 9])[0]
            return width, height
        if length < 2:
            break
        pos += 2 + length
    return None, None


def _jpeg_exif(data):
    """Extract a few honest facts (camera model, date taken) from JPEG EXIF."""
    facts = {}
    try:
        pos = 2
        app1 = None
        while pos + 4 <= len(data):
            if data[pos] != 0xFF:
                break
            marker = data[pos + 1]
            if marker == 0xDA:
                break
            length = struct.unpack(">H", data[pos + 2:pos + 4])[0]
            if marker == 0xE1 and data[pos + 4:pos + 10] == b"Exif\x00\x00":
                app1 = data[pos + 10:pos + 2 + length]
                break
            pos += 2 + length
        if not app1 or len(app1) < 8:
            return facts
        endian = "<" if app1[:2] == b"II" else ">"
        if struct.unpack(endian + "H", app1[2:4])[0] != 42:
            return facts
        ifd_offset = struct.unpack(endian + "I", app1[4:8])[0]

        def read_ifd(offset):
            entries = {}
            if offset + 2 > len(app1):
                return entries
            count = struct.unpack(endian + "H", app1[offset:offset + 2])[0]
            for i in range(count):
                entry = app1[offset + 2 + i * 12: offset + 14 + i * 12]
                if len(entry) < 12:
                    break
                tag, typ, num = struct.unpack(endian + "HHI", entry[:8])
                value_field = entry[8:12]
                sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1}
                total = sizes.get(typ, 1) * num
                raw = value_field[:total] if total <= 4 else app1[
                    struct.unpack(endian + "I", value_field)[0]:
                    struct.unpack(endian + "I", value_field)[0] + total]
                if typ == 2:
                    entries[tag] = raw.split(b"\x00")[0].decode("ascii", "replace")
                elif typ == 4 and num == 1:
                    entries[tag] = struct.unpack(endian + "I", value_field)[0]
            return entries

        ifd0 = read_ifd(ifd_offset)
        if ifd0.get(0x0110):
            facts["camera"] = str(ifd0[0x0110])
        if ifd0.get(0x0132):
            facts["taken"] = str(ifd0[0x0132])
        exif_offset = ifd0.get(0x8769)
        if isinstance(exif_offset, int):
            exif = read_ifd(exif_offset)
            if exif.get(0x9003) and "taken" not in facts:
                facts["taken"] = str(exif[0x9003])
    except (struct.error, IndexError, ValueError):
        return facts
    return facts


def _human_size(num_bytes):
    if num_bytes < 1024:
        return str(num_bytes) + " bytes"
    if num_bytes < 1024 * 1024:
        return format(num_bytes / 1024.0, ".1f") + " KB"
    return format(num_bytes / (1024.0 * 1024.0), ".1f") + " MB"


def analyze_image(data, filename=""):
    """Return honest facts about an image file as a dict.

    Raises VisionReaderError when the bytes are not a readable PNG or JPEG.
    """
    if not data:
        raise VisionReaderError("The file is empty.")
    facts = {"size_bytes": len(data), "size_human": _human_size(len(data))}
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        facts["format"] = "PNG"
        if len(data) < 33:
            raise VisionReaderError("This PNG file looks damaged or incomplete.")
        width, height = struct.unpack(">II", data[16:24])
        facts["width"], facts["height"] = width, height
        decoded = decode_png_pixels(data)
        if decoded is not None:
            _w, _h, pixels = decoded
            step = max(1, len(pixels) // 20000)
            sample = pixels[::step]
            count = len(sample)
            avg = tuple(sum(p[i] for p in sample) // count for i in range(3))
            facts["average_color"] = avg
            buckets = {}
            for p in sample:
                name = _nearest_color_name(*p)
                buckets[name] = buckets.get(name, 0) + 1
            facts["dominant_color"] = max(buckets, key=buckets.get)
            luminance = sum(0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] for p in sample) / count
            facts["brightness_value"] = round(luminance)
            if luminance < 85:
                facts["brightness"] = "dark"
            elif luminance > 170:
                facts["brightness"] = "bright"
            else:
                facts["brightness"] = "medium brightness"
    elif data[:3] == b"\xff\xd8\xff":
        facts["format"] = "JPEG"
        width, height = _jpeg_dimensions(data)
        if width is None:
            raise VisionReaderError("This JPEG file looks damaged or incomplete.")
        facts["width"], facts["height"] = width, height
        facts.update(_jpeg_exif(data))
    else:
        raise VisionReaderError(
            "I cannot read this file. It does not look like a PNG or JPEG photo.")
    return facts


def offline_description(data, filename=""):
    """Spoken-style report of everything the file itself can honestly tell."""
    facts = analyze_image(data, filename)
    lines = [
        "I cannot see the details of this photo without the vision service, "
        "so here is what the file itself tells me."
    ]
    lines.append(
        "It is a {fmt} image, {w} by {h} pixels, {size}.".format(
            fmt=facts["format"], w=facts["width"], h=facts["height"],
            size=facts["size_human"]))
    if "dominant_color" in facts:
        r, g, b = facts["average_color"]
        lines.append(
            "The picture is {bright} overall. The main colour is {dom}. "
            "The average colour is red {r}, green {g}, blue {b} out of 255.".format(
                bright=facts["brightness"], dom=facts["dominant_color"], r=r, g=g, b=b))
    else:
        lines.append(
            "This format cannot be decoded offline, so I cannot measure its "
            "colours or brightness without the vision service.")
    if facts.get("camera"):
        lines.append("It was taken with: " + facts["camera"] + ".")
    if facts.get("taken"):
        lines.append("The file says it was taken on: " + facts["taken"] + ".")
    lines.append(
        "For a full spoken description of what is in the photo, set the "
        "GEMINI_API_KEY environment variable and run this again.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------

def describe_image(data, filename=""):
    """Return (spoken_description, engine_name) for raw image bytes."""
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if api_key:
        try:
            return describe_with_vision(data, filename, api_key), "gemini-vision"
        except VisionReaderError:
            text = offline_description(data, filename)
            note = ("The vision service did not answer, so here is the offline "
                    "report instead.\n")
            return note + text, "offline-fallback"
    return offline_description(data, filename), "offline"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("Usage: python reader.py <photo.png|photo.jpg>", file=sys.stderr)
        return 2
    path = argv[0]
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        print("Error: I could not open that file. " + str(exc), file=sys.stderr)
        return 2
    try:
        description, _engine = describe_image(data, os.path.basename(path))
    except VisionReaderError as exc:
        print("Error: " + str(exc), file=sys.stderr)
        return 2
    print(description)
    out_path = os.path.join(os.path.dirname(os.path.abspath(path)), "description.txt")
    try:
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(description + "\n")
    except OSError as exc:
        print("Warning: could not save description.txt: " + str(exc), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
