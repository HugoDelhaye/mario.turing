import os
import glob
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=120,
    max_retries=1,
)
MODEL = "gemini-3.5-flash"

files = sorted(glob.glob("themes/*final.txt"))
all_themes = {}
for f in files:
    data = json.load(open(f, encoding="utf-8"))
    all_themes[os.path.basename(f)] = [
        {k: t[k] for k in ("name", "definition", "cue")} for t in data["themes"]
    ]

schema = {
    "type": "object",
    "properties": {"dimensions": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "definition": {"type": "string"},
            #"cue": {"type": "string", "enum": ["human", "AI", "both"]},
            #"merged_from": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "definition"],
        "additionalProperties": False,
    }}},
    "required": ["dimensions"],
    "additionalProperties": False,
}

prompt = f"""Participants watched gameplay clips of two Mario players and explained
which one they think is human. Below are theme lists extracted from their
free-text justifications by {len(files)} different small LLMs, each working on
same chunks of the data.

Produce ONE final set of 6-10 dimensions that:
- merges synonyms and near-duplicates across models and chunks
- keeps genuinely distinct cues separate
- discards themes that look like model artifacts (vague, generic, or found in only one list)
- gives each dimension a clear, mutually distinguishable definition usable by an annotator
- lists in merged_from the source names of the themes it absorbed

THEME LISTS:
{json.dumps(all_themes, ensure_ascii=False, indent=1)}"""
print("start")
resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": prompt}],
    response_format={"type": "json_schema",
                     "json_schema": {"name": "dimensions", "strict": True, "schema": schema}},
)
print("done")
result = json.loads(resp.choices[0].message.content)
os.makedirs("final", exist_ok=True)  # keeps it out of the themes/*.json glob
with open("final/final_dimensions.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False, indent=2))