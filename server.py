from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from flask import Flask, jsonify, request, send_file, stream_with_context
from omnivoice import OmniVoice


MODEL_PATH = Path(os.getenv("OMNIVOICE_MODEL", "models"))
DEVICE = os.getenv(
    "OMNIVOICE_DEVICE",
    "cuda:0" if torch.cuda.is_available() else "cpu",
)
MODEL_DTYPE = torch.float16 if DEVICE != "cpu" else torch.float32
REFERENCE_AUDIO_PATH = Path(os.getenv("VOICE_CLONE_AUDIO", "giongnuhanoi6s.wav"))
REFERENCE_TEXT = os.getenv(
    "VOICE_CLONE_TEXT",
    "Xin chào, tôi là một người yêu thích công nghệ và sáng tạo. "
    "Trong công việc hằng ngày, tôi thường đọc tài liệu",
)
GENERATION_STEPS = int(os.getenv("OMNIVOICE_STEPS", "4"))
AUDIO_DIR = Path(os.getenv("AUDIO_DIR", "outputs/stream"))

app = Flask(__name__)
model = None
reference_audio = None
voice_clone_prompt = None
model_lock = threading.Lock()


def load_reference_audio(path: str) -> tuple[torch.Tensor, int]:
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(samples.T), sample_rate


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


def generate_audio_file(text: str) -> Path:
    started_at = time.perf_counter()
    with model_lock:
        current_model = get_model()
        audio = current_model.generate(
            text=text,
            language="Vietnamese",
            voice_clone_prompt=voice_clone_prompt,
            num_step=GENERATION_STEPS,
        )[0]
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    output_path = AUDIO_DIR / f"{uuid.uuid4().hex}.wav"
    sf.write(output_path, audio, current_model.sampling_rate or 24000, format="WAV")
    app.logger.info("TTS chunk generated in %.3fs: %s", time.perf_counter() - started_at, text)
    return output_path


@app.get("/health")
def health():
    return jsonify({"ok": True, "model": str(MODEL_PATH), "device": DEVICE})


@app.post("/v1/tts")
def text_to_speech():
    """Generate one WAV from the configured reference voice and text."""
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Cần gửi text trong JSON body."}), 400

    try:
        output_path = generate_audio_file(text)
        output = io.BytesIO()
        output.write(output_path.read_bytes())
        output.seek(0)
        return send_file(output, mimetype="audio/wav", download_name="chunk.wav")
    except Exception as error:
        app.logger.exception("TTS generation failed")
        return jsonify({"error": str(error)}), 500


@app.get("/audio/<path:filename>")
def audio_file(filename: str):
    return send_file(AUDIO_DIR / filename, mimetype="audio/wav")


@app.post("/v1/tts/stream")
def stream_text_to_speech():
    """Accept NDJSON text deltas and return one raw PCM audio stream."""
    from text_chunker import take_complete_sentences

    def audio_stream():
        buffer = ""
        chunk_index = 0
        try:
            for raw_line in request.stream:
                if not raw_line.strip():
                    continue
                message = json.loads(raw_line)
                buffer += str(message.get("text", ""))
                chunks, buffer = take_complete_sentences(buffer)
                for chunk in chunks:
                    chunk_index += 1
                    app.logger.info("TTS chunk %d start: %s", chunk_index, chunk)
                    path = generate_audio_file(chunk)
                    samples, _ = sf.read(path, dtype="float32")
                    yield (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()

                if message.get("done"):
                    if buffer.strip():
                        chunk_index += 1
                        app.logger.info(
                            "TTS chunk %d start (final): %s",
                            chunk_index,
                            buffer.strip(),
                        )
                        path = generate_audio_file(buffer.strip())
                        samples, _ = sf.read(path, dtype="float32")
                        yield (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
                    return
        except Exception as error:
            app.logger.exception("Streaming TTS failed")
            return

    return app.response_class(
        stream_with_context(audio_stream()),
        mimetype="audio/L16; rate=24000; channels=1",
        headers={"X-Audio-Format": "s16le", "X-Audio-Sample-Rate": "24000"},
    )


if __name__ == "__main__":
    if not REFERENCE_AUDIO_PATH.exists():
        raise SystemExit(f"Không tìm thấy voice clone: {REFERENCE_AUDIO_PATH}")
    reference_audio = load_reference_audio(str(REFERENCE_AUDIO_PATH))
    voice_clone_prompt = get_model().create_voice_clone_prompt(
        ref_audio=reference_audio,
        ref_text=REFERENCE_TEXT,
    )
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8001")),
        threaded=True,
    )
