"""Vision Reader web API.

Run:
    python app.py

Then:
    GET  /health    -> {"status": "ok"}
    POST /describe  -> multipart form with a "photo" file field.
                       Returns {"description": "...", "engine": "..."}.

The engine is "gemini-vision" when GEMINI_API_KEY is set in the environment,
and "offline" otherwise (file facts only, honestly labelled).

Author: Aryanmouli Cherupalli
License: MIT
"""

from flask import Flask, jsonify, request

from reader import VisionReaderError, describe_image

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/describe")
def describe():
    upload = request.files.get("photo")
    if upload is None or upload.filename == "":
        return jsonify({"error": "Send a photo file in the 'photo' form field."}), 400
    data = upload.read()
    try:
        description, engine = describe_image(data, upload.filename)
    except VisionReaderError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"description": description, "engine": engine})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
