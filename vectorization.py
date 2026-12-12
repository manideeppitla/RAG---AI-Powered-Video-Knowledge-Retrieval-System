from itertools import groupby
import json
import requests
import pandas as pd
import joblib
def create_embeddings(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        timeout=300, json={
            "model": "bge-m3",
            "input": text_list
        }
    )

    r.raise_for_status()

    return r.json()["embeddings"]




with open("json/output_audio.json", "r", encoding="utf-8") as f:
    content = json.load(f)
    
print("creating merged chunks")

window_size = 5
merged_chunks = []

for _, tutorial in groupby(content["chunks"], key=lambda c: (c["tutorial_num"], c["tutorial_title"])):
    segments = list(tutorial)
    for i in range(0, len(segments), window_size):
        group = segments[i:i + window_size]
        merged_chunks.append({
            **group[0],
            "end": group[-1]["end"],
            "text": " ".join(chunk["text"] for chunk in group),
        })

if not merged_chunks:
    raise SystemExit("No segments to embed. Run chunks.py first.")
print(f"Original chunks: {len(content['chunks'])}")
print(f"merged chunks : {len(merged_chunks)}")
print("Creating embeddings for output_audio.json")



text_list = [chunk["text"] for chunk in merged_chunks]

print(f"Total chunks: {len(text_list)}")




embeddings = []

batch_size = 100
              # start, stop, step(when to start new iteration of (for_loop))
for i in range(0, len(text_list), batch_size):
                  #  i(initial):i(last_step of iteration) 
                  #  i(0): i(3)  
    batch = text_list[i:i + batch_size]

    print(
        f"Embedding batch {i//batch_size + 1} "
        f"({i+1} - {min(i+batch_size, len(text_list))})"
    )

    batch_embeddings = create_embeddings(batch)

    embeddings.extend(batch_embeddings)



my_dicts = []
chunk_id = 0

for i, chunk in enumerate(merged_chunks):

    chunk["chunk_id"] = i
    chunk["embedding"] = embeddings[i]

    chunk_id += 1

    my_dicts.append(chunk)
    
    
with open("json/final_result.json", "w", encoding="utf-8") as f:
    json.dump(my_dicts, f, indent=4, ensure_ascii=False)

print("Embedding generation completed!")



df = pd.DataFrame.from_records(my_dicts)
joblib.dump(df,"json/embeddings.pkl")
print("Embeddings saved successfully")
print(df)
