import os
import json
import requests
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate",
                  timeout=300, json={
                      "model" : os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
                      "prompt": prompt,
                      "stream": False
                  }
    )
    r.raise_for_status()
    return r.json()['response'] 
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


df = joblib.load("json/embeddings.pkl")

#print(df)

user_query = input("Ask your query:")
query_embedding = create_embeddings([user_query])[0]


similarity = cosine_similarity(
    np.vstack(df['embedding']),
    [query_embedding]
).flatten()





top_k =3
top_indices = similarity.argsort()[::-1][:top_k]
print("Question : ",user_query)
for rank, idx in enumerate(top_indices,start=1):
    print(f"result : {rank}")
    print("Tutorial :", df.iloc[idx]["tutorial_title"])
    print("text :", df.iloc[idx]['text'])
    print('score:', similarity[idx])
    '''print(f"start time: {start}")
    print(f"end time: {end}")'''
    
    print("-" * 60)
new_df = df.iloc[top_indices]
context = ""
for _, row in new_df.iterrows():
    context +=f"""
    Tutorial: {row["tutorial_title"]}
    Tutorial No: {row["tutorial_num"]}
    Start: {row["start"]}
    End: {row["end"]}
    Content:
    {row['text']}
    ---------------------------------------------------
    """
    
prompt = f'''


Context:
You are an expert AI assistant.

Your task is to answer the user's question naturally and accurately.

Rules:
1. Use the retrieved information as your only source of facts.
2. Write the answer naturally, as if you already know it.
3. Never mention the retrieved context, documents, sources, or information provided.
4. Never say phrases like:
   - "According to the context..."
   - "Based on the retrieved documents..."
   - "The provided information says..."
5. If the answer is present, explain it clearly and completely.
6. If the answer is not present or cannot be determined, reply with exactly:

I don't know.


Retrieved Information:



Retrieved Context:
{context}

Question:
{user_query}

Answer:
'''
with open("prompt.txt","w",encoding="utf-8")as f:
    f.write(prompt)
    
response = inference(prompt)
print(response)

with open("json/response.json","w",encoding="utf-8")as f:
    json.dump({"response": response}, f, ensure_ascii=False)    
#print(new_df[['tutorial_title', 'tutorial_num', 'text']])
