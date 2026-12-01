# Mario Turing

Analysis code and derived results for a human-versus-AI study using Mario gameplay. The repository contains participant behavior files, analyses of how often people identify the human player, and language-model-assisted coding of participants’ written explanations.

## Repository layout

- `source_data/` — participant-level behavior data. Analyses expect Turing task TSV files at `sub-*/beh/sub-*_task-turing_beh.tsv`.
- `analyses/` — Python scripts for accuracy, gaming experience, confidence, and LLM annotation analyses.
- `figures/` — Jupyter notebooks for the study objectives and visualizations.
- `output_data/` — generated analysis tables.
- `themes/` — LLM annotation outputs, intermediate theme summaries, and annotation cache.
- `final/` — final theme dimensions.

## Setup

Python 3.12 or newer is required. Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. To create the environment with [uv](https://docs.astral.sh/uv/):

```sh
uv sync
```

Activate the environment with `source .venv/bin/activate`, or prefix commands with `uv run`.

## Analyses

Run commands from the repository root. The experience and confidence analyses accept alternate input and output directories:

```sh
uv run python analyses/objective_3_gaming_experience.py
uv run python analyses/objective_3_gaming_experience.py --sourcedata /path/to/source_data --outputdata /path/to/output_data

uv run python analyses/objective_4_confidence_accuracy.py
uv run python analyses/objective_4_confidence_accuracy.py --bootstrap 1000
```

Objective 3 writes trial-level and grouped accuracy CSVs, including summaries by self-reported Mario and platformer experience. Objective 4 writes trial-level and confidence-group accuracy CSVs, with a participant-clustered bootstrap interval for the Spearman correlation. Its default is 5,000 bootstrap draws.

The objective 1 script (`analyses/objective_1_turing_accuracy.py`) contains the intended accuracy summary logic, but its current command-line entry point does not call that logic correctly. It needs a small repair before it can be run as a script.

## LLM annotation workflow

`analyses/objective_2_llm_annotations.py` uses local GGUF models downloaded through Hugging Face and writes chunk-level and final theme summaries under `themes/`. The script also includes an OpenAI API step. `analyses/objective_2-2_llm_annotations.py` uses the Gemini API through the OpenAI-compatible client, and `analyses/objective_2-3_llm_annnotations.py` performs response-level annotation with a resumable cache. These workflows may download large model files or make paid API calls. Review each script’s configuration and set the required credentials in the environment before running it; do not put API tokens in source files.

## Notebooks

Open the notebooks under `figures/` in Jupyter to inspect the objective-specific visualizations and analysis. Start Jupyter with:

```sh
uv run jupyter lab
```

## Data and reproducibility

The analysis scripts read participant TSVs directly and write CSV outputs. Keep participant data private and follow the study’s data-sharing and consent requirements when moving or publishing it. Check each script for its precise fields, filters, model settings, and output names before interpreting results; the LLM-assisted outputs are generated annotations and should be reviewed as such.
