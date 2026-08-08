import os 
import whisper
import torch 
import json
audios = os.listdir("audios")
model = whisper.load_model('medium')
#print(audios)
chunks = []
for audio in audios:             
    if audio == "output.mp3":
        continue
    audio_path = os.path.join("audios",audio)
    result = model.transcribe(audio_path,
                               language ='hi',
                               task = 'translate')
    tut_num = audio.split(".mp4")[0]
    tut_tittle = audio.split(".mp4")[1]
    for segment in result['segments']:
        chunks.append({"tutorial_num":tut_num , "tutorial_title":tut_tittle, "start": segment["start"], "end": segment["end"], "text": segment["text"]})
    #print(tut_num,tut_tittle)
#print(result[segments])

output = chunks

with open("json/output_audio.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=4)

print("Saved successfully!")
print(chunks)
print(len(chunks))


with open("json/output_audio.json", "r", encoding="utf-8") as f:
    data = json.load(f)

text = " ".join(chunk["text"] for chunk in data["chunks"])

data["text"] = text

with open("json/output_audio.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=4)

print("Added full transcript successfully!")