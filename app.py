"""Web page and JSON API for the spam classifier."""
import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from classifier import classify

MAX_CHARS = 20_000
METRICS = Path(__file__).parent / "model" / "metrics.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024


@app.get("/")
def home():
    return render_template("index.html", metrics=json.loads(METRICS.read_text()), max_chars=MAX_CHARS)


@app.post("/api/classify")
def api_classify():
    body = request.get_json(silent=True)
    message = body.get("message") if isinstance(body, dict) else None
    if not isinstance(message, str) or not message.strip():
        return jsonify(error="Send a JSON body with a non-empty 'message'."), 400
    if len(message) > MAX_CHARS:
        return jsonify(error=f"The message is longer than {MAX_CHARS} characters."), 413
    return jsonify(classify(message))


if __name__ == "__main__":
    app.run(debug=False, port=5000)
