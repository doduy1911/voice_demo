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

Gửi trực tiếp file WAV voice clone, transcript của file và text chunk:

```bash
curl -X POST http://127.0.0.1:8000/v1/tts \
  -F "audio=@voice.wav" \
  -F "ref_text=Đây là nội dung của file voice clone." \
  -F "text=Xin chào, đây là một chunk." \
  -o chunk.wav
```

API không dùng `VoiceClonePrompt`; reference WAV sẽ được đưa trực tiếp vào OmniVoice ở mỗi request.

Tuỳ chọn:

```bash
export VERTEX_MODEL="gemini-2.5-flash-lite"
```

Gõ `/quit` để thoát. OmniVoice TTS sẽ được nối vào phase tiếp theo.
# voice_demo
# voice_demo
