# RAG-Based Fault Diagnosis Assistant for Microservice Systems

A research prototype comparing embedding-based vector retrieval with a symptom-indexed lexical tree for microservice incident diagnosis.

## Pipeline

1. Load RCAEval case folders.
2. Detect anomalies in metrics and group them into incidents.
3. Build label-free incident summaries from observable telemetry.
4. Split cases into history and test sets.
5. Build the knowledge base from history cases only.
6. Retrieve similar history using vector or vectorless retrieval.
7. Generate ranked service hypotheses with an LLM.
8. Evaluate against held-out ground-truth labels.

## Methodological safeguards

- History and test sets are disjoint and saved splits are checked against the current case inventory.
- The same longest-detected-incident rule is used for history and test. Injection time is not used to select the primary incident.
- Vectorless grouping is based on observable summary features, never ground-truth service or fault labels.
- Ground-truth labels are excluded from the diagnosis prompt.
- Injection timestamps are used only by the separate anomaly-detection diagnostic script.
- Citation-label agreement is reported only as a proxy. It is not semantic faithfulness.
- Preserve prior result CSVs and split files before changing experimental settings.

## Structure

The Python modules are at repository root: `data_loader.py`, `data_split.py`,
`anamoly_detection.py`, `incident_summary.py`, `knowledge_base.py`,
`vector_retrieval.py`, `vectorless_retrieval.py`, `Diagnosis.py`,
`Evaluate.py`, and `run_anamoly_detection.py`.

## Setup (Windows PowerShell)

Python 3.11 is recommended.

```powershell
conda create -n rca python=3.11 -y
conda activate rca
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull llama3.2:3b
```

Place the dataset under `data/RE1/`. Evaluate each available dataset separately:

```powershell
python Evaluate.py "data/RE1/RE1-OB" --model llama3.2:3b
python Evaluate.py "data/RE1/RE1-SS" --model llama3.2:3b
```

Use `--limit 3` for a smoke test only. Do not report smoke-test scores as final results.

Anomaly detector diagnostic:

```powershell
python run_anamoly_detection.py --dataset-root "data/RE1/RE1-OB"
```

## Metrics

- AC@1, AC@3, AC@5: whether the correct root-cause service appears in the first k predictions.
- Avg@5: mean of cumulative AC@1 through AC@5. This is not the same as AC@5.
- Citation agreement proxy: fraction of cited historical entries whose stored service label matches the model's top prediction. This is a label-agreement proxy, not proof that the cited text semantically supports the answer.
- Citation coverage: cited evidence references divided by retrieved evidence count.

Do not compare results produced with different splits, prompts, models, dataset subsets, or detector settings as one controlled experiment.

## Vectorless method scope

The vectorless retriever is a deterministic symptom-indexed tree with lexical ranking and an optional LLM branch chooser. It does not perform recursive summarization and should not be described as RAPTOR.
