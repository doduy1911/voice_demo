## Vertex Gemini terminal demo

Luồng hiện tại: nhập text trong terminal -> Gemini trên Vertex AI. Context giữ tối đa 5 lượt hội thoại gần nhất.

### Cài đặt

```bash
uv sync
uv run python main.py
```

App tự đọc `vertex-sa.json` trong thư mục project. Nếu đặt file ở nơi khác, dùng:

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/vertex-sa.json"
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"
uv run python main.py
```

Project trên Google Cloud cần bật Vertex AI API và service account phải có quyền gọi model.

Logic tách câu nằm trong `text_chunker.py`: loại quote marks, tách theo dấu câu và giới hạn chunk dài 240 ký tự. Module này sẽ được server TTS sử dụng ở phase sau.

### OmniVoice API

Server dùng checkpoint local tại `models/` và không tải lại model:

```bash
uv sync
uv run python server.py
```

Server mặc định đọc `giongnuhanoi6s.wav` và transcript đã cấu hình sẵn. Gửi từng text chunk:

```bash
curl -X POST http://127.0.0.1:8001/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Xin chào, đây là một chunk."}' \
  -o chunk.wav
```

Đổi voice clone bằng biến môi trường:

```bash
export VOICE_CLONE_AUDIO="voice-khac.wav"
export VOICE_CLONE_TEXT="Transcript đúng của voice-khac.wav"
```

Server cache voice clone prompt trong RAM và mặc định dùng 4 diffusion steps. Đổi lại 16 hoặc 32 steps nếu cần chất lượng cao hơn:

```bash
export OMNIVOICE_STEPS=32
```

### One-URL PCM stream

Python client mở một URL duy nhất; server trả raw PCM `s16le` và client phát trực tiếp bằng PyAudio:

```bash
sudo apt install portaudio19-dev python3-dev
uv sync --extra client
uv run python stream_client.py
```

`stream_client.py` hiện dùng text mẫu. Thay `text_deltas()` bằng các chunk streaming từ Gemini.

### Gemini + TTS

Sau khi server đang chạy, dùng `main.py` để nhập text, stream Gemini và phát audio qua server:

```bash
uv run --extra client main.py
```

Test trực tiếp không cần request:

```bash
uv run python demo_tts.py
```

Script dùng `giongnuhanoi6s.wav` và transcript đã cấu hình sẵn, output là `demo_output.wav`.

Tuỳ chọn:

```bash
export VERTEX_MODEL="gemini-2.5-flash-lite"
```

Gõ `/quit` để thoát. OmniVoice TTS sẽ được nối vào phase tiếp theo.
# voice_demo
# voice_demo
