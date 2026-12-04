"""Tests for Vision Reader.

Run from the project folder:
    python -m unittest discover -s tests -v
"""

import os
import struct
import sys
import unittest
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from reader import (  # noqa: E402
    VisionReaderError,
    analyze_image,
    describe_image,
    offline_description,
    position_words,
    render_description,
)


def make_png(width, height, rgb, filter_type=0):
    """Build a real 8-bit RGB PNG (colour type 2) with the standard library."""
    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes(rgb) * width
    if filter_type == 0:
        raw = b"".join(b"\x00" + row for _ in range(height))
    elif filter_type == 2:  # Up filter: first row as-is, later rows are zero deltas
        raw = b"\x02" + row + b"".join(b"\x02" + bytes(len(row)) for _ in range(height - 1))
    else:
        raise ValueError("unsupported test filter")
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


SAMPLE_JSON = {
    "scene": "A quiet kitchen in the morning.",
    "objects": [
        {"name": "wooden table", "position": "center",
         "detail": "It has two mugs on it."},
        {"name": "open door", "position": "bottom-left",
         "detail": "Light is coming through it."},
        {"name": "window", "position": "top-right",
         "detail": "It is bright outside."},
    ],
    "text_seen": "FRESH MILK",
    "safety": ["A staircase goes down just beyond the door"],
}

EXPECTED_SPOKEN = (
    "You are looking at: A quiet kitchen in the morning.\n"
    "Safety first: A staircase goes down just beyond the door.\n"
    "Here is what is around you:\n"
    "Wooden table, in the center. It has two mugs on it.\n"
    "Open door, near the bottom, on your left. Light is coming through it.\n"
    "Window, near the top, on your right. It is bright outside.\n"
    'Text I can read: "FRESH MILK"'
)


class RendererTests(unittest.TestCase):
    def test_exact_spoken_format(self):
        self.assertEqual(render_description(SAMPLE_JSON), EXPECTED_SPOKEN)

    def test_safety_comes_before_objects(self):
        out = render_description(SAMPLE_JSON)
        self.assertLess(out.index("Safety first"), out.index("Here is what is around you"))

    def test_position_words(self):
        self.assertEqual(position_words("bottom-left"), "near the bottom, on your left")
        self.assertEqual(position_words("center"), "in the center")
        self.assertEqual(position_words("right"), "on your right")
        self.assertEqual(position_words("top"), "near the top")
        self.assertEqual(position_words(""), "in front of you")

    def test_no_text_no_safety_lines_omitted(self):
        out = render_description({"scene": "A park.", "objects": [], "text_seen": "", "safety": []})
        self.assertEqual(out, "You are looking at: A park.")


class PngAnalyzerTests(unittest.TestCase):
    def test_solid_red_png(self):
        facts = analyze_image(make_png(16, 16, (230, 25, 25)))
        self.assertEqual(facts["format"], "PNG")
        self.assertEqual((facts["width"], facts["height"]), (16, 16))
        self.assertEqual(facts["dominant_color"], "red")
        self.assertEqual(facts["average_color"], (230, 25, 25))

    def test_white_png_is_bright(self):
        facts = analyze_image(make_png(8, 8, (255, 255, 255)))
        self.assertEqual(facts["brightness"], "bright")
        self.assertEqual(facts["dominant_color"], "white")

    def test_black_png_is_dark(self):
        facts = analyze_image(make_png(8, 8, (0, 0, 0)))
        self.assertEqual(facts["brightness"], "dark")
        self.assertEqual(facts["dominant_color"], "black")

    def test_up_filtered_png_decodes(self):
        facts = analyze_image(make_png(10, 6, (30, 200, 60), filter_type=2))
        self.assertEqual(facts["average_color"], (30, 200, 60))
        self.assertEqual(facts["dominant_color"], "green")


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self._saved = os.environ.pop("GEMINI_API_KEY", None)

    def tearDown(self):
        if self._saved is not None:
            os.environ["GEMINI_API_KEY"] = self._saved

    def test_missing_key_honest_fallback(self):
        text, engine = describe_image(make_png(8, 8, (230, 25, 25)), "test.png")
        self.assertEqual(engine, "offline")
        self.assertIn("cannot see the details of this photo without the vision service", text)
        self.assertIn("main colour is red", text)
        self.assertIn("GEMINI_API_KEY", text)

    def test_offline_description_reports_facts(self):
        text = offline_description(make_png(20, 10, (255, 255, 255)), "white.png")
        self.assertIn("PNG image, 20 by 10 pixels", text)
        self.assertIn("bright", text)


class CorruptFileTests(unittest.TestCase):
    def test_garbage_bytes_error_cleanly(self):
        with self.assertRaises(VisionReaderError):
            analyze_image(b"this is not a photo at all")

    def test_empty_file_errors_cleanly(self):
        with self.assertRaises(VisionReaderError):
            analyze_image(b"")

    def test_truncated_png_errors_cleanly(self):
        with self.assertRaises(VisionReaderError):
            analyze_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4)


if __name__ == "__main__":
    unittest.main()
