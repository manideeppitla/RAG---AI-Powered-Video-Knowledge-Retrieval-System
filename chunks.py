import json
import os
from pathlib import Path

import whisper


def main():
    files = sorted(p for p in Path("audios").glob("*")
                   if p.is_file() and p.suffix.lower() in
                   {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".ogg", ".webm", ".mkv"})
    if not files:
        raise SystemExit("Add audio or video files to audios/ first.")
    model = whisper.load_model(os.getenv("WHISPER_MODEL", "medium"))
    chunks = []
    for number, path in enumerate(files, 1):
        result = model.transcribe(str(path), language=os.getenv("WHISPER_LANGUAGE", "hi"),
                                  task="translate")
        for segment in result["segments"]:
            chunks.append({
                "tutorial_num": str(number),
                "tutorial_title": path.stem.removesuffix(".mp4"),
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"].strip(),
            })
    if not chunks:
        raise SystemExit("No speech detected.")
    output = Path("json/output_audio.json")
    output.parent.mkdir(exist_ok=True)
    data = {"chunks": chunks, "text": " ".join(c["text"] for c in chunks)}
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(chunks)} segments to {output}")


if __name__ == "__main__":
    main()
