from __future__ import annotations

import json
import os

import pyaudio
import requests


SERVER_URL = "http://127.0.0.1:8001/v1/tts/stream"
SAMPLE_RATE = 24000


def text_deltas():
    """Replace this generator with Gemini streaming chunks."""
    for text in (
        "Xin chào, tôi là một người yêu thích công nghệ và sáng tạo. ",
        "Trong công việc hằng ngày, tôi thường đọc tài liệu.",
    ):
        yield text


def request_body():
    for text in text_deltas():
        yield (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode()
    yield b'{"done":true}\n'


def stream_to_audio(text_stream, on_text=None) -> str:
    answer_parts = []

    def body():
        for text in text_stream:
            answer_parts.append(text)
            if on_text:
                on_text(text)
            yield (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode()
        yield b'{"done":true}\n'

    try:
        response = requests.post(
            SERVER_URL,
            data=body(),
            headers={"Content-Type": "application/x-ndjson"},
            stream=True,
            timeout=(5, None),
        )
        response.raise_for_status()
        if not response.headers.get("content-type", "").startswith("audio/"):
            body = response.text[:500]
            raise RuntimeError(f"Server không trả audio: {body}")
    except requests.RequestException as error:
        raise SystemExit(
            f"Không kết nối được TTS server tại {SERVER_URL}. "
            "Hãy chạy `uv run server.py` trước. Chi tiết: "
            f"{error}"
        ) from error

    audio = pyaudio.PyAudio()
    try:
        device_index = os.getenv("AUDIO_DEVICE_INDEX")
        output = audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            output=True,
            output_device_index=int(device_index) if device_index else None,
            frames_per_buffer=1024,
        )
    except OSError as error:
        audio.terminate()
        response.close()
        raise SystemExit(
            "Không mở được audio output. Kiểm tra sound card hoặc đặt "
            "AUDIO_DEVICE_INDEX. Chi tiết: "
            f"{error}"
        ) from error

    try:
        received_audio = False
        for pcm_chunk in response.iter_content(chunk_size=4096):
            if pcm_chunk:
                received_audio = True
                output.write(pcm_chunk)
        if not received_audio:
            print("Server trả response rỗng, xem log của server để biết lỗi TTS.")
    finally:
        response.close()
        output.stop_stream()
        output.close()
        audio.terminate()

    return "".join(answer_parts).strip()


if __name__ == "__main__":
    stream_to_audio(text_deltas())
