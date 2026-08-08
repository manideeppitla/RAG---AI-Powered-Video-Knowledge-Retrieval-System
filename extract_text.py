import json 
import os
with open("json/output_audio.json","r",encoding="utf-8")as f:
    data = json.load(f)
    
text = " ".join(chunk['text']for chunk in data['chunks'])
print(text)                     