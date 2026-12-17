# RAG-Based Fault Diagnosis Assistant for Microservice Systems

A research prototype comparing embedding-based vector retrieval with a symptom-indexed lexical tree for microservice incident diagnosis.

## Pipeline

1. Load RCAEval case folders containing `data.csv`.
2. Detect rolling-z-score anomalies in numeric telemetry.
3. Group anomalous metrics by service so unrelated services are not merged into one incident.
4. Build label-free summaries from several high-signal service incidents per case.
5. Split cases into history and held-out test sets.
6. Build the knowledge base from history cases only.
7. Retrieve similar history using vector or vectorless retrieval.
8. Generate ranked service hypotheses with an LLM.
9. Evaluate against held-out ground-truth labels.

## Methodological safeguards

- History and test sets are disjoint and saved splits are validated against the discovered case inventory.
- The same detector and multi-incident summary builder are used for history and test.
- Incident grouping and ranking do not use injection timestamps or ground-truth labels.
- Injection timestamps are used only by the separate anomaly-detection diagnostic script.
- Ground-truth labels are excluded from the diagnosis prompt and retrieval branch selection.
- Citation agreement is a label-agreement proxy, not a semantic faithfulness metric.
- Smoke-test output is written to `evaluation_smoke_<dataset>.csv`; it does not overwrite the full evaluation output.
- Preserve existing result CSVs and split files before changing experimental settings.

## Repository structure

Core modules:
- `data_loader.py`: dataset discovery and telemetry cleaning.
- `anamoly_detection.py`: rolling z-score detection and service-aware incident grouping.
- `incident_summary.py`: metric summaries and label-free incident ranking.
- `data_split.py`: deterministic case-level history/test split.
- `knowledge_base.py`: history-only knowledge base.
- `vector_retrieval.py`: FAISS cosine-similarity retrieval.
- `vectorless_retrieval.py`: symptom-indexed lexical retrieval.
- `Diagnosis.py`: LLM diagnosis and JSON parsing.
- `Evaluate.py`: controlled evaluation.
- `run_anamoly_detection.py`: diagnostic evaluation using injection timestamps.

## Setup (Windows PowerShell)

Python 3.11 is recommended.

```powershell
conda create -n rca python=3.11 -y
conda activate rca
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
```

Place the extracted RCAEval dataset under `data/RE1/`. The expected case layout is:

```text
data/RE1/RE1-OB/<service>_<fault>/<case_id>/data.csv
data/RE1/RE1-OB/<service>_<fault>/<case_id>/inject_time.txt
```

The evaluation uses `data.csv`. The presence of `simple_data.csv` does not automatically change the selected input file.

## Run tests

```powershell
python -m pytest -q
```

## Run a smoke test

This runs only a small subset of the test cases. It is for checking that the pipeline executes, not for reporting research results.

```powershell
python Evaluate.py "data/RE1/RE1-TT" --model llama3.2:3b --limit 3
```

The output is saved as `evaluation_smoke_re1-tt.csv`.

## Full evaluation

Run each dataset separately to keep results distinct:

```powershell
python Evaluate.py "data/RE1/RE1-OB" --model llama3.2:3b
python Evaluate.py "data/RE1/RE1-SS" --model llama3.2:3b
python Evaluate.py "data/RE1/RE1-TT" --model llama3.2:3b
```

Existing split files are reused and validated. Do not delete or regenerate them when comparing the old and corrected pipeline unless you deliberately want a new experiment.

## Anomaly detector diagnostic

This script is separate from diagnosis evaluation. It uses injection timestamps only to measure detection performance and false positives; it must not be used to select the test-time incident.

```powershell
python run_anamoly_detection.py --dataset-root "data/RE1/RE1-TT"
```

## Metrics

- AC@1, AC@3, AC@5: whether the correct root-cause service appears in the first k predictions.
- Avg@5: mean of cumulative AC@1 through AC@5. This is not the same as AC@5.
- Citation agreement proxy: fraction of cited historical entries whose stored service label matches the model's top prediction. This is not proof that the cited text semantically supports the answer.
- Citation coverage: cited evidence references divided by retrieved evidence count.

Do not compare results produced with different splits, prompts, models, dataset subsets, or detector settings as one controlled experiment.

## Vectorless method scope

The vectorless retriever is a symptom-indexed lexical tree with lexical ranking and an optional LLM branch chooser. It does not perform recursive summarization and should not be described as RAPTOR.
