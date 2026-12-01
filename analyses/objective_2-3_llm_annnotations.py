import glob, json, os, re
import pandas as pd
from llama_cpp import Llama

DIMS_PATH = "final/final_dimensions.json"
OUT_CSV = "themes/llm_annotations.csv"
CACHE = "themes/llm_annotations_cache.jsonl"   # lets you resume after a crash
LABELS = ["none", "more", "less", "both"]

os.makedirs("themes", exist_ok=True)

# 1. Dimensions
dims = json.load(open(DIMS_PATH, encoding="utf-8"))["dimensions"]
names = [d["name"] for d in dims]
dim_text = "\n".join(f"- {d['name']}: {d['definition']}" for d in dims)

# Output schema: one label per dimension, enforced by grammar (no loops possible)
schema = {
    "type": "object",
    "properties": {n: {"enum": LABELS} for n in names},
    "required": names,
}

PROMPT = f"""Participants watched gameplay clips of two Mario players and wrote a
justification of which player they think is human. Answers may be in French,
Spanish, Portuguese or Italian.

For each dimension below, rate how the justification uses it:
- "more": cited as evidence that a player is MORE human-like
- "less": cited as evidence that a player is LESS human-like (more AI-like)
- "both": cited in both directions
- "none": the dimension is not mentioned

Only rate what the text explicitly says. When in doubt, answer "none".

DIMENSIONS:
{dim_text}

JUSTIFICATION:
"""

# 2. Model (loaded once)
llm = Llama.from_pretrained(
    repo_id="unsloth/Qwen3-4B-Instruct-2507-GGUF",
    filename="*Q4_K_M.gguf",
    n_ctx=4096, n_threads=4, verbose=False,
)

def annotate(text):
    for attempt in range(3):
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": PROMPT + text}],
            response_format={"type": "json_object", "schema": schema},
            temperature=0.3 * attempt,   # 0.0 first, a bit of noise on retries
            max_tokens=600,
        )
        try:
            res = json.loads(out["choices"][0]["message"]["content"])
            if all(res.get(n) in LABELS for n in names):
                return res
        except json.JSONDecodeError:
            pass
    return {n: None for n in names}

def py(v):  # numpy -> plain python for JSON
    return v.item() if hasattr(v, "item") else v

# 3. Resume from cache
done = {}
if os.path.exists(CACHE):
    for line in open(CACHE, encoding="utf-8"):
        r = json.loads(line)
        done[r["source_file"]] = r

# 4. Annotate every tsv
files = sorted(glob.glob("source_data/*/beh/*.tsv"))
print(len(files), "files,", len(done), "already done")

for i, tsv in enumerate(files, 1):
    if tsv in done:
        continue
    row = pd.read_csv(tsv, sep="\t").iloc[0]
    m = re.search(r"sub-[A-Za-z0-9]+", tsv)
    text = row.get("turing_justification")
    if isinstance(text, str) and text.strip():
        ratings = annotate(text.strip())
    else:
        ratings = {n: "none" for n in names}

    rec = {
        "participant": m.group(0) if m else None,
        "source_file": tsv,
        "scene": py(row.get("scene")),
        "player_1": py(row.get("player_1")),
        "player_2": py(row.get("player_2")),
        **ratings,
    }
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    done[tsv] = rec
    print(f"[{i}/{len(files)}] {rec['participant']}")

# 5. Final dataframe: one row per tsv
cols = ["participant", "source_file", "scene", "player_1", "player_2"] + names
df = pd.DataFrame([done[f] for f in files])[cols]
df.to_csv(OUT_CSV, index=False)
print(df[names].apply(pd.Series.value_counts))
print("saved", OUT_CSV)