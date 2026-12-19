# RAG-Based Root Cause Analysis (Prototype 5)

A research implementation for evaluating root-cause analysis (RCA) methods on the RCAEval benchmark datasets. The project supports three approaches:

1. **Vector RAG**: retrieves historical incidents using TF-IDF vector similarity and combines historical evidence with current telemetry scores.
2. **Vectorless RAG**: retrieves historical incidents using structured feature matching, without TF-IDF, embeddings, vector databases, or cosine similarity.
3. **LLM-only**: asks a local Ollama language model to diagnose the incident from current telemetry, without retrieving historical incidents.

The repository includes the evaluation pipeline, saved train/test splits, per-subset CSV outputs, and a script for comparing the three methods.

---

## 1. Project at a glance

| Component | Purpose |
|---|---|
| `src/rca/data.py` | Discovers benchmark cases and loads metrics, logs, and traces |
| `src/rca/features.py` | Extracts telemetry features and calculates service-level anomaly scores |
| `src/rca/retrieval.py` | TF-IDF historical-case retrieval for Vector RAG |
| `src/rca/structured_retrieval.py` | Rule-based feature matching for Vectorless RAG |
| `src/rca/diagnosis.py` | Service ranking and Ollama diagnosis/explanation functions |
| `src/rca/split.py` | Creates and reuses reproducible history/test splits |
| `src/rca/pipeline.py` | Runs a selected method and writes evaluation results |
| `run.py` | Command-line entry point |
| `check_data.py` | Checks whether a dataset can be discovered and loaded |
| `compare_all_methods.py` | Checks split consistency and aggregates benchmark results |

## 2. Repository structure

The relevant project structure is:

```text
Prototype4/
├── data/
│   ├── RE1/
│   │   ├── RE1-OB/
│   │   ├── RE1-SS/
│   │   └── RE1-TT/
│   ├── RE2/
│   │   ├── RE2-OB/
│   │   ├── RE2-SS/
│   │   └── RE2-TT/
│   └── RE3/
│       ├── RE3-OB/
│       ├── RE3-SS/
│       └── RE3-TT/
├── src/
│   └── rca/
│       ├── config.py
│       ├── data.py
│       ├── diagnosis.py
│       ├── features.py
│       ├── pipeline.py
│       ├── retrieval.py
│       ├── split.py
│       └── structured_retrieval.py
├── results/
│   ├── vector_rag_results/
│   ├── vectorless_rag_results/
│   ├── llm_only_results/
│   └── experiment_splits/
├── tests/
├── check_data.py
├── compare_all_methods.py
├── requirements.txt
└── run.py
```

The dataset directories are expected to contain service/fault folders and numbered case folders. For example:

```text
RE2-OB/
└── checkoutservice_cpu/
    ├── 1/
    │   ├── metrics.csv
    │   ├── inject_time.txt
    │   ├── logs.csv          # optional
    │   └── traces.csv        # optional
    ├── 2/
    │   └── data.csv
    └── 3/
        └── metrics.csv
```

The loader accepts either `data.csv` or `metrics.csv`. A metrics file must contain a `time` column. Logs and traces are optional. Only numeric case directories are treated as benchmark cases; auxiliary folders are ignored.

## 3. Requirements and setup

### Software

- Python 3.12
- Conda or another Python environment manager
- Git
- Ollama for the LLM-only method and optional LLM explanations
- The RCAEval datasets, placed under `data/`

### Windows PowerShell setup

From the repository root:

```powershell
conda create -n rca5 python=3.12 -y
conda activate rca5
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

If you already have an environment with the dependencies installed, activate it instead. The project's requirements are:

- pandas
- numpy
- scikit-learn
- requests
- pytest

Run the tests:

```powershell
pytest -q
```

## 4. Check a dataset before running

Use `check_data.py` to confirm that cases are discovered and that metric files can be loaded:

```powershell
python check_data.py data/RE2/RE2-OB
python check_data.py data/RE1/RE1-OB
python check_data.py data/RE3/RE3-TT
```

The command reports the discovered case count and prints a small sample of case labels, metric dimensions, time ranges, and optional log/trace availability.

## 5. How the pipeline works

For each dataset subset, the pipeline:

1. Discovers numeric case directories and reads the service and fault labels from their parent folder names.
2. Loads and cleans the telemetry metrics.
3. Uses the injection timestamp, when available, to define baseline and incident windows. If the timestamp is missing or the requested windows are too sparse, the feature extractor uses its fallback logic or reports insufficient telemetry.
4. Calculates robust deviations between baseline and incident telemetry and groups related metrics to produce service-level anomaly scores.
5. Uses the selected method to retrieve historical evidence or perform LLM-only diagnosis.
6. Ranks candidate services and compares the ranked list with the ground-truth service label for evaluation.
7. Writes one CSV row per test case.

Ground-truth service/fault labels are used for evaluation. They are not deliberately added to the LLM-only prompt or used as the current telemetry candidate list.

### Reproducible train/test split

The split is created separately for each subset. The default configuration is:

| Setting | Value |
|---|---:|
| Test fraction | 0.20 |
| Random seed | 42 |
| Retrieval top-k | 5 |
| Baseline window | 300 seconds |
| Incident window | 180 seconds |
| Minimum baseline points | 10 |

The split is saved as `prototype4_split_<subset>.json` beside the dataset subset. A saved split is reused only when its case paths and configuration still match the current dataset. Do not delete or regenerate these split files when reproducing the reported comparison.

## 6. The three RCA methods

### 6.1 Vector RAG

Run with `--method vector` (the default).

- Builds historical entries from the training portion of the subset.
- Converts historical telemetry summaries into TF-IDF vectors.
- Retrieves the top-k historical cases using cosine similarity.
- Combines current telemetry service scores with similarity-weighted historical service scores in a deterministic ranking.
- Optionally uses Ollama to explain the existing ranking when `--ollama` is supplied. The explanation does not independently change the ranking.

This implementation uses TF-IDF lexical vectors, not neural embedding vectors.

### 6.2 Vectorless RAG

Run with `--method vectorless`.

- Builds historical entries from the training portion.
- Matches current and historical telemetry features using service identity, metric identity, metric group, anomaly magnitude, and direction of change.
- Retrieves the top-k historical cases using structured matching.
- Combines current telemetry scores with historical evidence for service ranking.

The structured retriever does not use TF-IDF, embeddings, a vector database, or cosine similarity.

### 6.3 LLM-only

Run with `--method llm_only`.

- Does not build a historical knowledge base.
- Does not retrieve historical cases.
- Sends the current telemetry summary and telemetry-derived candidate service list to Ollama.
- Uses the LLM's likely service and alternatives to form the ranked list.
- Uses the same test cases and evaluation labels as the other methods.

**Important candidate limitation:** the candidate list is derived from the service names extracted from current telemetry metric columns. The current implementation can include infrastructure identifiers such as IP-address-based names or hostnames. These were observed in the benchmark audit and can affect LLM-only accuracy. The reported original LLM-only results retain these predictions; they have not been filtered or silently corrected.

## 7. Running experiments

All commands below are run from the repository root in Windows PowerShell, with the environment activated and `$env:PYTHONPATH = "src"` set.

### Smoke test

Run a small test before a full benchmark:

```powershell
python run.py data/RE2/RE2-OB --limit 3 --method vector
python run.py data/RE2/RE2-OB --limit 3 --method vectorless
python run.py data/RE2/RE2-OB --limit 3 --method llm_only
```

### Run one complete subset

```powershell
python run.py data/RE2/RE2-OB --method vector
python run.py data/RE2/RE2-OB --method vectorless
python run.py data/RE2/RE2-OB --method llm_only
```

### Run all nine subsets

Replace the subset path for each run:

```powershell
# RE1
python run.py data/RE1/RE1-OB --method vector
python run.py data/RE1/RE1-SS --method vector
python run.py data/RE1/RE1-TT --method vector

# RE2
python run.py data/RE2/RE2-OB --method vector
python run.py data/RE2/RE2-SS --method vector
python run.py data/RE2/RE2-TT --method vector

# RE3
python run.py data/RE3/RE3-OB --method vector
python run.py data/RE3/RE3-SS --method vector
python run.py data/RE3/RE3-TT --method vector
```

To run Vectorless RAG or LLM-only across all subsets, use the same commands with `--method vectorless` or `--method llm_only`.

### Ollama setup

Install and start Ollama, then pull the model:

```powershell
ollama pull llama3.2:3b
ollama serve
```

Check that the local API responds:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

The CLI defaults to `llama3.2:3b`. Select another installed model with `--model`:

```powershell
python run.py data/RE2/RE2-OB --method llm_only --model llama3.2:3b --limit 3
```

The `--ollama` flag is for an optional explanation in the Vector/Vectorless deterministic ranking path. The `llm_only` method calls Ollama directly and does not require `--ollama`.

## 8. Output files

By default, the pipeline writes a CSV named:

```text
prototype4_<method>_<subset>_results.csv
```

Use `--output` to choose a path:

```powershell
python run.py data/RE2/RE2-OB --method llm_only --output results/llm_only_results/full_data_RE2_RE2-OB.csv
```

The CSV contains:

| Column | Meaning |
|---|---|
| `method` | Selected RCA method |
| `dataset`, `subset` | Dataset family and subset |
| `case` | Service/fault and case identifier |
| `true_service` | Ground-truth service used for evaluation |
| `predicted_service` | Top-ranked service |
| `ranked_services` | Ordered candidate services |
| `retrieved_cases` | Number of historical cases retrieved; zero for LLM-only |
| `ac_at_1`, `ac_at_3`, `ac_at_5` | Whether the true service appears in the top 1, 3, or 5 |
| `rationale` | Diagnosis rationale or explanation |
| `confidence` | Reported confidence label |
| `unreliable_metric_count` | Number of telemetry features flagged as unreliable |
| `evaluation_status` | `success` or `failed` |
| `error` | Error message for failed cases |

Failed cases are retained in the result CSV with `evaluation_status=failed`. A separate `*_failures.csv` report is also written when failures occur.

## 9. Comparing the three methods

After all three result folders contain one CSV for each of the nine subsets, run:

```powershell
python compare_all_methods.py
```

The comparison script:

- Loads the nine result CSVs for each method.
- Checks that each method has the expected number of test rows per subset.
- Checks test-case identity against the Vector RAG result files.
- Calculates weighted AC@1, AC@3, AC@5 and execution success across successful cases.
- Audits LLM-only top predictions for common infrastructure-like identifiers.

Expected test-set sizes for the current experiment:

| Subset | Test cases |
|---|---:|
| RE1-OB | 75 |
| RE1-SS | 25 |
| RE1-TT | 25 |
| RE2-OB | 18 |
| RE2-SS | 18 |
| RE2-TT | 18 |
| RE3-OB | 6 |
| RE3-SS | 6 |
| RE3-TT | 6 |
| **Total** | **197** |

### Current benchmark results

The following are the audited results currently included in this branch. They are the original experiment results, before any candidate filtering or follow-up changes.

| Metric | Vector RAG | Vectorless RAG | LLM-only |
|---|---:|---:|---:|
| Test cases | 197 | 197 | 197 |
| Successful executions | 197 | 197 | 197 |
| Execution success | 100.00% | 100.00% | 100.00% |
| AC@1 | 52.79% | **58.38%** | 37.06% |
| AC@3 | 80.20% | **82.74%** | 66.50% |
| AC@5 | 89.85% | **91.37%** | 79.19% |

Vectorless RAG has the highest measured accuracy at all three cutoffs in this experiment. These figures describe this dataset split and implementation; they should not be generalized beyond the evaluated setup without further experiments.

## 10. Evaluation definitions

For a test case, let the ranked service list be the ordered predictions and let the ground-truth service be the known affected service.

- **AC@1:** proportion of successful test cases where the top prediction equals the ground-truth service.
- **AC@3:** proportion where the ground-truth service appears among the first three predictions.
- **AC@5:** proportion where the ground-truth service appears among the first five predictions.
- **Execution success:** proportion of test cases that completed without a pipeline error.

The comparison script computes each accuracy metric over successful rows. Execution success is reported separately. A 100% execution success rate does not mean 100% diagnosis accuracy.

## 11. Reproducibility and research cautions

- Use the same saved test split for every method. The comparison script checks case IDs, but it does not prove that every preprocessing or configuration choice is identical.
- Do not use test labels to build historical evidence, candidate lists, or diagnosis prompts. Labels are required only to calculate evaluation metrics.
- The LLM-only method is constrained to candidates extracted from current telemetry. It is not an unrestricted open-ended service-name generator.
- The current LLM-only candidate extraction may include infrastructure identifiers. Keep the original results as a baseline if testing candidate filtering in a separate experiment.
- The benchmark uses a per-subset case-level split. It does not, by itself, establish generalization to unseen fault types, unseen services, or a different environment.
- Small RE3 test subsets contain only six cases each. Interpret their percentages cautiously.
- The reported confidence labels are model-generated or heuristic labels, not calibrated probabilities.
- Review failed cases, unreliable metrics, timestamp assumptions, and dataset documentation before making causal claims.
- Preserve the original CSV outputs and split JSON files when conducting follow-up experiments.

## 12. Running the TraceRoot dashboard

The React dashboard uses the FastAPI service in `server.py`. Run both processes from the repository root in separate PowerShell terminals.

### Backend

```powershell
conda activate greeN
pip install -r requirements.txt
uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

Check the API at:

- Health: `http://127.0.0.1:8000/api/health`
- API documentation: `http://127.0.0.1:8000/docs`

The API lists available datasets and only the saved held-out test cases. It supports `vector`, `vectorless`, and `llm_only` analysis. Vector RAG and Vectorless RAG build historical evidence from the training partition. LLM-only receives current telemetry and does not retrieve historical cases. Ground-truth labels are not included in the analysis response.

### Frontend

In a second terminal:

```powershell
cd dashboard
npm install
npm run dev
```

Open `http://localhost:5173`.

Keep Ollama running for LLM-only analysis. The default model is `llama3.2:3b`:

```powershell
ollama serve
ollama list
```

The optional Ollama explanation for Vector RAG and Vectorless RAG explains the existing deterministic ranking; it does not change the ranking.

## 13. Useful commands

```powershell
# Run tests
pytest -q

# Show CLI options
python run.py --help

# Inspect a dataset
python check_data.py data/RE2/RE2-OB

# Smoke test LLM-only
python run.py data/RE2/RE2-OB --method llm_only --limit 3

# Run benchmark comparison
python compare_all_methods.py

# Check Git state
git status
git branch
```

## 13. Research scope

This project evaluates how different historical evidence retrieval strategies and an LLM-only diagnosis path perform on RCAEval telemetry cases. The main comparison is between lexical vector retrieval, structured feature-based retrieval, and diagnosis from current telemetry without historical retrieval. Results should be interpreted as experimental findings under the documented data split, model, candidate-generation strategy, and feature extraction configuration.
