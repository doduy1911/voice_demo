from __future__ import annotations

import os
import time
from pathlib import Path

from text_chunker import chunk_sentences


MODEL_NAME = os.getenv("VERTEX_MODEL", "gemini-2.5-flash-lite")
MAX_HISTORY_TURNS = 5


def vertex_settings():
    from google.oauth2 import service_account

    credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not credentials_path and Path("vertex-sa.json").exists():
        credentials_path = "vertex-sa.json"
    if not credentials_path:
        return os.getenv("GOOGLE_CLOUD_PROJECT"), None

    credentials = service_account.Credentials.from_service_account_file(
        credentials_path,
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    return os.getenv("GOOGLE_CLOUD_PROJECT") or credentials.project_id, credentials


def create_vertex_client():
    from google import genai

    project, credentials = vertex_settings()
    if not project:
        raise RuntimeError("Không tìm thấy project_id trong credentials hoặc GOOGLE_CLOUD_PROJECT.")

    return genai.Client(
        vertexai=True,
        project=project,
        location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
        credentials=credentials,
    )


def ask_vertex(client, history: list[dict[str, str]]):
    """Stream one answer from Gemini through Vertex AI."""
    from google.genai import types

    contents = [
        types.Content(
            role=item["role"],
            parts=[types.Part.from_text(text=item["text"])],
        )
        for item in history
    ]
    stream = client.models.generate_content_stream(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Bạn là trợ lý demo voice thân thiện. Trả lời ngắn gọn bằng tiếng Việt."
            ),
            temperature=0.7,
        ),
    )
    received_text = False
    for chunk in stream:
        text = chunk.text or ""
        if text:
            received_text = True
            yield text
    if not received_text:
        yield "Xin lỗi, tôi chưa tạo được câu trả lời."


def main() -> None:
    print("Vertex Gemini terminal demo. Gõ /quit để thoát.")
    history: list[dict[str, str]] = []
    try:
        client = create_vertex_client()
    except Exception as error:
        raise SystemExit(f"Vertex setup error: {error}") from error

    while True:
        try:
            prompt = input("\nBạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.lower() in {"/quit", "/exit"}:
            break
        history.extend(({"role": "user", "text": prompt},))
        history[:] = history[-MAX_HISTORY_TURNS * 2 :]
        try:
            print("\nGemini: ", end="", flush=True)
            answer_parts = []
            started_at = time.perf_counter()
            first_token_at = None
            for part in ask_vertex(client, history):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                    print(
                        f"[TTFT: {first_token_at - started_at:.3f}s] ",
                        end="",
                        flush=True,
                    )
                print(part, end="", flush=True)
                answer_parts.append(part)
            elapsed = time.perf_counter() - started_at
            print(f"\n[Total: {elapsed:.3f}s]")
        except Exception as error:
            history.pop()
            print(f"\nVertex error: {error}")
            continue

        answer = "".join(answer_parts).strip()
        history.append({"role": "model", "text": answer})
        chunks = chunk_sentences(answer)
        print(f"Chunks ({len(chunks)}):")
        for index, chunk in enumerate(chunks, start=1):
            print(f"  {index}. [+{elapsed:.3f}s] {chunk}")


if __name__ == "__main__":
    main()
