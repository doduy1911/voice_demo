from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from omnivoice import OmniVoice


MODEL_PATH = Path(os.getenv("OMNIVOICE_MODEL", "models"))
REFERENCE_AUDIO = Path("giongnuhanoi6s.wav")
REFERENCE_TEXT = (
    "Xin chào, tôi là một người yêu thích công nghệ và sáng tạo. "
    "Trong công việc hằng ngày, tôi thường đọc tài liệu"
)
TEXT = REFERENCE_TEXT
DEVICE = os.getenv(
    "OMNIVOICE_DEVICE",
    "cuda:0" if torch.cuda.is_available() else "cpu",
)


def load_reference_audio(path: Path) -> tuple[torch.Tensor, int]:
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.T)
    return waveform, sample_rate


def main() -> None:
    if not REFERENCE_AUDIO.exists():
        raise SystemExit(f"Không tìm thấy file: {REFERENCE_AUDIO}")
    if not MODEL_PATH.exists():
        raise SystemExit(f"Không tìm thấy model: {MODEL_PATH}")

    print(f"Loading OmniVoice from {MODEL_PATH} on {DEVICE}...")
    model = OmniVoice.from_pretrained(
        str(MODEL_PATH),
        device_map=DEVICE,
        dtype=torch.float16 if DEVICE != "cpu" else torch.float32,
    )
    reference_audio = load_reference_audio(REFERENCE_AUDIO)
    audio = model.generate(
        text=TEXT,
        language="Vietnamese",
        ref_audio=reference_audio,
        ref_text=REFERENCE_TEXT,
    )[0]
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    output = Path("demo_output.wav")
    output.unlink(missing_ok=True)
    sf.write(output, audio, model.sampling_rate or 24000, format="WAV")
    print(f"Generated: {output}")


if __name__ == "__main__":
    main()
