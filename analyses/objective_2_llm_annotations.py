from transformers import pipeline
from transformers import AutoTokenizer
import torch

import os
import glob
import pathlib as Path 
import pandas as pd

print(os.getcwd())

turing_tsv = glob.glob("source_data/*/beh/*.tsv")
print(len(turing_tsv))



justifications = []
os.makedirs("themes", exist_ok=True)
for tsv in turing_tsv:
        
        df = pd.read_csv(tsv, sep="\t")
        justifications.append(df["turing_justification"].values[0])
        

import ast, os, gc, time, random
from llama_cpp import Llama

os.environ["HF_TOKEN"] = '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'
responses = justifications

# Fixed shuffle so every model sees the same chunks and no chunk is biased
idx = list(range(len(responses)))
random.Random(42).shuffle(idx)
CHUNK = 40
chunks = [idx[i:i + CHUNK] for i in range(0, len(idx), CHUNK)]

MODELS = {
    "qwen3_4b":   ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf"),
    "llama32_3b": ("bartowski/Llama-3.2-3B-Instruct-GGUF", "*Q4_K_M.gguf"),
    "gemma3_4b":  ("unsloth/gemma-3-4b-it-GGUF", "*Q4_K_M.gguf"),
    "phi4_mini":  ("unsloth/Phi-4-mini-instruct-GGUF", "*Q4_K_M.gguf"),
    "smollm3_3b": ("ggml-org/SmolLM3-3B-GGUF", "*Q4_K_M.gguf"),
}  # check exact repo names on Hugging Face

CONTEXT = """Participants watched gameplay clips of two Mario players and explained
which player they think is human (Player 1 or Player 2). Some answers are in
French, Spanish, Portuguese or Italian."""

MAP_PROMPT = CONTEXT + """

Below are numbered responses. Identify the recurring themes in the REASONING
people give. Do not use any predefined categories. For each theme give:
- a short name
- a one-sentence definition
- whether it is used as a cue for "human", for "AI", or both
- the numbers of up to 8 responses that illustrate it
List 6-10 themes. Only include themes found in several responses.

RESPONSES:
"""

REDUCE_PROMPT = CONTEXT + """

Below are theme lists extracted from different parts of the same dataset.
Merge them into 8-12 FINAL themes. Combine themes that mean the same thing,
and keep distinct ones separate. For each final theme give: name, definition,
cue direction (human / AI / both), and approximate share of all responses.
Also list any contradictions (same cue used to argue opposite conclusions).

THEME LISTS:
"""

def ask(llm, prompt, max_tokens):
    schema = {
  "type": "object",
  "properties": {"themes": {"type": "array", "minItems": 6, "maxItems": 10, "items": {
      "type": "object",
      "properties": {
        "name": {"type": "string", "maxLength": 60},
        "definition": {"type": "string", "maxLength": 200},
        "cue": {"enum": ["human", "AI", "both"]},
        "examples": {"type": "array", "maxItems": 5, "items": {"type": "integer"}}},
      "required": ["name", "definition", "cue", "examples"]}}},
  "required": ["themes"]}

    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6, top_p=0.9, top_k=40, min_p=0.05,
        repeat_penalty=1.15,
        frequency_penalty=0.3, presence_penalty=0.3,
        max_tokens=max_tokens, response_format={"type": "json_object", "schema": schema})
    return out["choices"][0]["message"]["content"]

def is_done(path):
    return os.path.exists(path) and os.path.getsize(path) > 0

def save(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)  # atomic: the file is either complete or absent

for name, (repo, fname) in MODELS.items():
    final_path = f"themes/{name}_final.txt"
    chunk_paths = [f"themes/{name}_chunk{c}.txt" for c in range(len(chunks))]

    # Nothing to do for this model
    if is_done(final_path) and all(is_done(p) for p in chunk_paths):
        continue

    llm = None

    def get_llm():
        return Llama.from_pretrained(repo_id=repo, filename=fname,
                                     n_ctx=12288, n_threads=4, verbose=False)

    partials = []
    for chunk, p in zip(chunks, chunk_paths):
        if not is_done(p):
            if llm is None:
                llm = get_llm()
            text = "\n".join(f"[{i+1}] {responses[i].strip()}" for i in chunk)
            save(p, ask(llm, MAP_PROMPT + text, 2000))
            print("saved", p)

            # The final file is now outdated: remove it so it must be rebuilt,
            # even if the process is killed before the merge
            if os.path.exists(final_path):
                os.remove(final_path)

            time.sleep(10)
        partials.append(open(p, encoding="utf-8").read())

    # Runs if the final file is missing, empty, or was just invalidated
    if not is_done(final_path):
        if llm is None:  # reuse the already loaded model
            llm = get_llm()
        merged = "\n\n---\n\n".join(partials)
        save(final_path, ask(llm, REDUCE_PROMPT + merged, 2000))
        print("saved", final_path)

    del llm
    gc.collect()
    time.sleep(60)


'''
model_id = "openai/gpt-oss-20b"

pipe = pipeline(
    "text-generation",
    model=model_id,
    dtype="auto",
    tp_map="auto",
)

messages = [
    {"role": "user", "content": "Explain quantum mechanics clearly and concisely."},
]

outputs = pipe(
    messages,
    max_new_tokens=256,
)
print(outputs[0]["generated_text"][-1])
'''