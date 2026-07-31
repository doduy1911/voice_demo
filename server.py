from __future__ import annotations

import io
import os
import tempfile
import threading
from pathlib import Path

import soundfile as sf
import torch
from flask import Flask, jsonify, request, send_file
from omnivoice import OmniVoice


MODEL_PATH = Path(os.getenv("OMNIVOICE_MODEL", "models"))
DEVICE = os.getenv(
    "OMNIVOICE_DEVICE",
    "cuda:0" if torch.cuda.is_available() else "cpu",
)
MODEL_DTYPE = torch.float16 if DEVICE != "cpu" else torch.float32

app = Flask(__name__)
model = None
model_lock = threading.Lock()


def get_model() -> OmniVoice:
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Không tìm thấy OmniVoice model tại: {MODEL_PATH}")
        print(f"Loading OmniVoice from {MODEL_PATH} on {DEVICE}...")
        model = OmniVoice.from_pretrained(
            str(MODEL_PATH),
            device_map=DEVICE,
            dtype=MODEL_DTYPE,
        )
    return model


@app.get("/health")
def health():
    return jsonify({"ok": True, "model": str(MODEL_PATH), "device": DEVICE})


@app.post("/v1/tts")
def text_to_speech():
    """Generate one WAV directly from a reference WAV and its transcript."""
    reference = request.files.get("audio")
    ref_text = request.form.get("ref_text", "").strip()
    text = request.form.get("text", "").strip()
    if reference is None or not ref_text or not text:
        return jsonify({"error": "Cần gửi audio, ref_text và text."}), 400

    suffix = Path(reference.filename or "reference.wav").suffix or ".wav"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            reference.save(temp)
            temp_path = temp.name
        with model_lock:
            current_model = get_model()
            audio = current_model.generate(
                text=text,
                language="Vietnamese",
                ref_audio=temp_path,
                ref_text=ref_text,
            )[0]
        output = io.BytesIO()
        sf.write(output, audio, current_model.sampling_rate or 24000, format="WAV")
        output.seek(0)
        return send_file(output, mimetype="audio/wav", download_name="chunk.wav")
    except Exception as error:
        app.logger.exception("TTS generation failed")
        return jsonify({"error": str(error)}), 500
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    get_model()
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8001")),
        threaded=True,
    )
