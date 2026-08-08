# How to use this RAG AI Teaching assistant on your own data 
## Step-1 : Collect your videos
Move your all downloaded videos to single folder 

## Step-2 : Covert the videos to mp3(audio_format)
Convert all the vidoes to mp3 format using file (speech_to_text.py)

- The {ffmpeg} from Opnen-AI - (whisper model) can convert video(mp4) format to audio format(mp3)

## Step-3 : Make chunks of (audio_files)mp3 
For getting chunks in optimal way of ollama {bge-m3} use file (chunks.py)

- The ollama model {bge-m3} cant process heavy request at single request 


## Step-4 : Convert mp3 audio files to json
Convert all the audio files (mp3) to json format by using file (extract_text.py)

## Step-4 : Extract the text 
Use the file {extract_text.py}

- For getting clean only text from whole chunk 

## Step-5 : Convert the json to vector 
For converting json to vectors use file (vectorization.py)

- For getting vectors or embeddings of the text use model from ollama -{bge-m3} 

## Step-6 : Prompt generation and fedding to LLM
For getting the detailed explanation answer use model of llama - {3.1 8b} or {3.2} use the file (Generate_response.py)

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
