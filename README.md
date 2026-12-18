# RAG-Based Root Cause Analysis - Prototype4

A clean implementation intended to support all three RCAEval dataset families (RE1, RE2, RE3) and their OB, SS, and TT subsets.

## Dataset placement

Copy your existing dataset directory into this project. Do not rename files.

Expected examples:

```text
Prototype4/
  data/
    RE1/
      RE1-OB/
      RE1-SS/
      RE1-TT/
    RE2/
      RE2-OB/
      RE2-SS/
      RE2-TT/
    RE3/
      RE3-OB/
      RE3-SS/
      RE3-TT/
```

The loader recursively discovers either `data.csv` or `metrics.csv` in a case folder. Logs and traces are optional.

## Setup (Windows PowerShell)

```powershell
cd Prototype4
conda create -n rca4 python=3.12 -y
conda activate rca4
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

If you already use your `greeN` environment, activate it instead and install the requirements.

## 1. Check a dataset

```powershell
python check_data.py data/RE2/RE2-OB
python check_data.py data/RE3/RE3-OB
python check_data.py data/RE1/RE1-TT
```

## 2. Run a smoke evaluation

```powershell
python run.py data/RE2/RE2-OB --limit 3
```

## 3. Run the full evaluation

```powershell
python run.py data/RE2/RE2-OB
```

Repeat for each subset, for example `data/RE2/RE2-SS` and `data/RE2/RE2-TT`.

## 4. Optional local Ollama explanation

Start Ollama and ensure the model is installed:

```powershell
ollama pull llama3.2:3b
ollama serve
```

Then:

```powershell
python run.py data/RE2/RE2-OB --limit 3 --ollama
```

The deterministic pipeline runs without Ollama. Ollama adds a natural-language explanation.

## Methodology and limitations

- The split is created per subset and saved beside that subset. Existing saved splits are reused when they still match the discovered cases.
- Test-case service/fault labels are written only to evaluation output. They are not inserted into the test telemetry summary or retrieval query.
- Retrieval uses TF-IDF over telemetry-derived summaries and history cases only.
- The baseline compares pre-injection telemetry with a post-injection window. If an injection timestamp is absent or the window is too sparse, the feature extractor uses a documented fallback or reports insufficient telemetry.
- Log timestamp units are inferred from numeric magnitude. Trace summaries use available service and duration fields when present.
- This is a functional research baseline, not a claim of benchmark accuracy. Run smoke tests on all nine subsets and inspect skipped cases before reporting results. Check timestamp and duration units against each dataset's documentation before interpreting log/trace evidence quantitatively.
