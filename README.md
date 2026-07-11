# AI_for_gnr

Python tooling for graphene nanoribbon (GNR) cutting, monomer SMILES generation, capped monomer rendering, and optional LLM judgement.

The project has two entry points:

- `app.py`: FastAPI web UI. Supports file upload, direct SMILES input, and Ketcher structure drawing.
- `gnr_main.py`: CLI runner using `smile/gnr_7ac_segment.smi`.

## Repository Layout

```text
app.py                  Web UI and API routes
gnr_main.py             CLI runner
gnr_service.py          Pipeline orchestration and artifact collection
gnr_graph.py            RDKit molecule loading, ring-grid extraction, periodic helpers
gnr_pathfinder.py       DFS cut path search
gnr_smiles.py           Monomer extraction and capped SMILES/image generation
gnr_visualizer.py       Cut-path rendering
llm_provider.py         Optional OpenAI-compatible LLM judgement provider
smile/                  Example input SMILES files
templates/              Web UI templates
static/                 CSS and vendored Ketcher ready-to-run app
```

## New Machine Setup

Use conda because RDKit is the most reliable through conda-forge.

```bash
git clone <repo-url>
cd AIForScience-git

conda create -n AIforScience python=3.11 -y
conda activate AIforScience

pip install -r requirements.txt
```

`requirements.txt` is the single dependency file for new installs on Windows and macOS. It uses PyPI package names only and does not contain machine-specific conda export paths. If RDKit wheel installation fails on a specific platform/Python combination, install RDKit from conda-forge first and then rerun `pip install -r requirements.txt`:

```bash
conda install -c conda-forge rdkit -y
pip install -r requirements.txt
```

If you are on the existing development machine, the known environment path is:

```bash
/opt/anaconda3/envs/AIforScience/bin/python
```

## Run the CLI

```bash
python gnr_main.py
```

The CLI only runs generation. It does not call the LLM/API judgement path.

## Run the Web UI

```bash
python app.py
```

Open:

```text
http://localhost:8000
```

The Web UI supports exactly one input mode per run:

1. Upload a `.smi`, `.smiles`, or `.txt` file.
2. Paste SMILES text directly.
3. Draw a structure with the embedded Ketcher editor.

LLM judgement is optional and disabled by default. Enable it with the checkbox in the UI.

## Optional LLM Judgement

Create a local `.env` file if you want LLM judgement:

```bash
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL_NAME=gpt-4.1-mini
```

`OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL` are also supported fallback names.

If no API key is configured, judgement is skipped gracefully.

## Output Directories

Pipeline runs write generated files to:

```text
photo/
predict_smile_raw/
predict_smile_capped/
monomer_imgs/
```

These are runtime artifacts and are ignored by git. The pipeline clears previous cut outputs at the start of a generation run, so avoid running multiple generation jobs in parallel unless output isolation is added.

## Development Checks

Syntax check:

```bash
python -m py_compile app.py gnr_service.py gnr_main.py gnr_graph.py gnr_pathfinder.py gnr_smiles.py gnr_visualizer.py gnr_types.py llm_provider.py
```

On the existing development machine:

```bash
/opt/anaconda3/envs/AIforScience/bin/python -m py_compile app.py gnr_service.py gnr_main.py gnr_graph.py gnr_pathfinder.py gnr_smiles.py gnr_visualizer.py gnr_types.py llm_provider.py
```

## Notes

- `static/vendor/ketcher/` is intentionally committed so the structure drawing UI works without a CDN.
- `.env` and other local secret files are ignored.
- Example files under `smile/` are intended to stay versioned unless they are temporary local experiments.
