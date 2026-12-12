# Video question answering with Whisper and Ollama

Use Python 3.12 with FFmpeg on PATH and Ollama running locally.
From the repository root, install the dependencies and models.

~~~sh
python -m pip install -r requirements.txt
ollama pull bge-m3
ollama pull llama3.1:8b
~~~

Put your audio or video files in a folder named **audios**. Whisper reads MP4, MP3 and WAV files directly. The default settings translate Hindi speech to English using Whisper medium. Set WHISPER_LANGUAGE to en for English input. Set WHISPER_MODEL to tiny for a smaller download or OLLAMA_MODEL to select another installed chat model.

~~~sh
python chunks.py
python extract_text.py
python vectorization.py
python Generate_response.py
~~~

The first command downloads the Whisper model if needed and saves timestamped segments and full text in json/output_audio.json. The second command optionally prints the transcript. The third embeds groups of up to five segments from a single file. Repeat these steps after changing the input files.

Run the last command for each question. It retrieves up to three passages and saves the prompt in prompt.txt and the answer in json/response.json. Only load embeddings.pkl files you created yourself.

##  Architecture

```text
Video / Audio
      │
      ▼
  Whisper ASR
      │
      ▼
Transcript JSON
      │
      ▼
Chunk Merging
      │
      ▼
BGE-M3 Embeddings
      │
      ▼
embeddings.pkl
      │
      │
      └──────────────┐
                     ▼
              User Question
                     │
                     ▼
             Query Embedding
                     │
                     ▼
             Cosine Similarity
                     │
                     ▼
              Top 3 OR more Chunks
                     │
                     ▼
           Retrieved Context
                     │
                     ▼
             Llama 3.1 8B
                     │
                     ▼
                Final Generated Answer
