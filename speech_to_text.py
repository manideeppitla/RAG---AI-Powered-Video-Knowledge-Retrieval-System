import whisper 
import json
model = whisper.load_model("medium")
result = model.transcribe(audio= "audios/output.mp3",
                          language = "hi",
                          task = "translate")
#print(result['segments'])
chunks = []
for segment in result['segments']:
    chunks.append({"start_time":segment['start'], "end_time":segment['end'],'text_lines':segment['text']})

print(chunks)
with open("output.json", "w")as f:
    json.dump(chunks,f)
