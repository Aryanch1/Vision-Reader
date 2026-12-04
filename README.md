# Vision Reader for the Blind

Give this tool a photo and it produces a clear, spoken-style description of what
is in front of you, written to be read aloud by any screen reader:

1. The scene, in one or two plain sentences.
2. **Safety first**: stairs, vehicles, doors, obstacles and anything else that
   matters for moving safely, called out before everything else.
3. The important objects, with their positions in plain spatial words:
   "on your left", "in the center", "near the bottom".
4. Any readable text in the photo, read out verbatim in quotes.

## Who it helps

Blind and low-vision people who want to know what a photo shows, what is around
them in a picture someone sent, or what a sign, label or letter says, without
asking a sighted person. It is also useful to anyone building accessible tools
who needs a clean, deterministic spoken description format.

## Install

You need Python 3. Nothing else is required for the command line tool and the
offline mode: they use only the Python standard library.

For the web API you also need Flask:

```
pip install flask
```

For full photo descriptions (the vision engine), set a Gemini API key:

```
export GEMINI_API_KEY=your-key-here
```

Without the key the tool still runs in offline mode. See "Honest offline
limits" below for exactly what that means.

## How to use

### Command line

```
python reader.py photo.png
python reader.py photo.jpg
```

The description is printed, and also saved to `description.txt` in the same
folder as the photo.

Real run, offline mode, on a 120 by 80 test PNG (top half blue, bottom half
green):

```
$ python reader.py test-scene.png
I cannot see the details of this photo without the vision service, so here is what the file itself tells me.
It is a PNG image, 120 by 80 pixels, 234 bytes.
The picture is medium brightness overall. The main colour is blue. The average colour is red 75, green 165, blue 155 out of 255.
For a full spoken description of what is in the photo, set the GEMINI_API_KEY environment variable and run this again.
```

With `GEMINI_API_KEY` set, the same command returns the full spoken
description. This is the exact format the vision engine's answer is rendered
into:

```
You are looking at: A quiet kitchen in the morning.
Safety first: A staircase goes down just beyond the door.
Here is what is around you:
Wooden table, in the center. It has two mugs on it.
Open door, near the bottom, on your left. Light is coming through it.
Window, near the top, on your right. It is bright outside.
Text I can read: "FRESH MILK"
```

A file that is not a readable photo fails cleanly, with no crash:

```
$ python reader.py bad.png
Error: I cannot read this file. It does not look like a PNG or JPEG photo.
```

### Web API

```
python app.py
```

Then:

- `GET /health` returns `{"status": "ok"}`.
- `POST /describe` with a multipart form field named `photo` returns JSON.

```
curl -F photo=@test-scene.png http://127.0.0.1:5000/describe
```

Real response, offline mode:

```json
{"description": "I cannot see the details of this photo without the vision service, so here is what the file itself tells me.\nIt is a PNG image, 120 by 80 pixels, 234 bytes.\nThe picture is medium brightness overall. The main colour is blue. The average colour is red 75, green 165, blue 155 out of 255.\nFor a full spoken description of what is in the photo, set the GEMINI_API_KEY environment variable and run this again.", "engine": "offline"}
```

The `engine` field says `"gemini-vision"` when the vision engine answered,
`"offline"` when there is no key, and `"offline-fallback"` when a key was set
but the vision service did not answer and the offline report was used instead.

## How it works

1. **Input.** The CLI reads the photo file; the API receives it as an upload.
   The bytes are checked: PNG and JPEG are supported.
2. **Vision engine (primary).** If `GEMINI_API_KEY` is set, the image is sent
   to the Gemini vision API with a strict prompt that demands JSON only:
   `{"scene": ..., "objects": [{"name", "position", "detail"}], "text_seen": ..., "safety": [...]}`.
   Positions are restricted to a fixed grid (top-left, center, bottom-right,
   and so on) so they can be translated reliably into spatial words.
3. **Spoken renderer.** The JSON is rendered deterministically: scene line
   first, safety items next, then objects with positions translated into
   plain words ("bottom-left" becomes "near the bottom, on your left"), then
   any text in quotes, verbatim. Same JSON in, same words out, every time.
4. **Offline analysis (fallback).** With no key, the tool reads the file
   itself. It parses the PNG or JPEG headers for format and dimensions, reads
   JPEG EXIF for camera model and date taken when present, and for
   non-interlaced 8-bit PNGs it fully decodes the pixels using `zlib` and the
   PNG filter rules, then computes the average colour, the dominant colour
   and the overall brightness (dark, medium, or bright).
5. **Output.** The CLI prints the description and writes `description.txt`
   beside the photo. The API returns it as JSON.

## Honest offline limits

Offline mode never guesses what is in a photo. It cannot name objects, read
text, or spot hazards. It reports only what the file itself proves: format,
dimensions, file size, EXIF facts when present, and (for PNGs it can decode)
real measured colours and brightness. It says so plainly in its own output.
JPEG colour measurement is not available offline, because JPEG decoding is
not feasible in pure standard-library Python; JPEG files get header and EXIF
facts only. A full description always requires the vision key.

## Tests

```
python -m unittest discover -s tests -v
```

13 tests, all passing: the renderer turns a fixed sample JSON into the exact
expected spoken text (safety first, positions in words); the PNG analyser
returns the right dominant colour and brightness for generated red, white,
black and green PNGs, including one using the PNG "Up" filter; the missing-key
path returns the honest fallback message; corrupt and empty files error
cleanly.

## Project structure

```
vision-reader/
├── reader.py          # Everything: vision engine, offline analysis, renderer, CLI
├── app.py             # Flask web API (POST /describe, GET /health)
├── tests/
│   └── test_reader.py # Unit tests (standard library unittest)
├── README.md
└── LICENSE            # MIT
```

## License

MIT. Copyright (c) 2026 Aryanmouli Cherupalli.
