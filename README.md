# Temporal-Aware Agentic RAG for Vietnamese Tax Law

## Overview

A tax question about a previous filing period can match the wording of a later amendment. A search engine may rank that amendment first even when it did not apply at the time. This project separates two decisions: **which versions were in force** and **which provisions support the answer**.

[Architecture](#system-architecture) · [Evaluation](#experimental-evaluation) · [Run locally](#getting-started) · [Reproduce experiments](#reproducing-experiments)

## Key contributions

- **Versioned corpus.** Preserve the validity intervals of provisions across 47 Vietnamese legal source documents.
- **Structured Retriever.** Search short passages, then reconstruct complete provisions and expand to related clauses within the same article.
- **Five-agent workflow.** Plan searches around required facts, verify the evidence for each fact and revisit gaps before drafting an answer.
- **Reproducible evaluation.** Separate retrieval quality from answer quality with two test sets, baseline runners, a temporal ablation and saved per-case results.

## Key results

On **300 questions**, the Gemini workflow scored **95.50% on temporal accuracy** and **89.02% on answer correctness**. Disabling temporal filtering reduced the temporal score by 5.00 percentage points. These are mean rubric scores, not percentages of fully correct answers.

On **100 retrieval questions**, the Structured Retriever covered **87.17%** of required facts versus **56.00%** for Hybrid + Rerank. The extra context cost roughly five times as many estimated tokens, and precision@K fell by 3.98 percentage points.

## System architecture

```mermaid
flowchart TD
```powershell
Q[User question] --> A1[1. Clarify the question]
A1 --> A2[2. Plan facts and search tasks]
A2 --> T[Validate temporal scope]
T --> A3[3. Search for evidence]
A3 --> R[Structured Retriever]
R <--> DB[(Versioned Qdrant corpus)]
R --> A4[4. Verify evidence against required facts]
A4 -->|Missing evidence| A3
A4 -->|Calculation needed| C[Calculation tools]
C --> A5[5. Generate answer]
A4 -->|Evidence ready| A5
A5 --> O[Answer with supporting provisions]
```
```

The [orchestrator](source_code/backend/orchestrator.py) coordinates [five Gemini agents](source_code/backend/agents/). Agent 1 clarifies the request. Agent 2 breaks it into facts and retrieval tasks in two stages. Agent 3 searches within each validated time scope. Agent 4 checks which facts the evidence supports and identifies gaps. Agent 5 writes the answer using the collected evidence and any [calculation results](source_code/backend/tools/calculation.py).

### Corpus construction

```mermaid
flowchart LR
```powershell
D[DOCX sources] --> H[1. Markdown and legal hierarchy]
H --> S[2. SAC generation]
S --> V[3. Version metadata and embeddings]
V --> Q[(Qdrant)]
```
```

The [corpus manifest](corpus_construction/corpus_manifest/corpus_manifest.json) specifies which locations to include and whether to embed a document. The [frozen artifacts](corpus_construction/document_artifacts/) let readers inspect intermediate outputs independently of the database.

### Structured Retriever

```mermaid
flowchart LR
```powershell
Q[Scoped search task] --> D[BGE-M3 dense search]
Q --> B[Vietnamese BM25]
D --> F[Reciprocal rank fusion]
B --> F
F --> R[BGE reranking]
R --> P[Reconstruct provisions by version]
P --> E[Expand selected sibling clauses]
```
```

The [retriever](source_code/backend/retriever/structured.py) ranks subchunks for matching and groups them by `version_id` for reading. Bounded expansion can recover conditions or exceptions in neighboring clauses. It can also introduce irrelevant text, which makes precision and context size important alongside recall.

### Temporal filtering

The [temporal module](source_code/backend/retriever/temporal.py) splits comparisons into separate searches and checks validity deterministically. A provision is eligible on date `d` when `valid_from <= d < valid_to`. A missing end date leaves the interval open. For an inclusive query range, the version must start on or before the last day and remain valid beyond the start of the first day.

For example, if a version expires on July 1 and its replacement starts that day, a June 30 search selects the earlier version. A July 1 search selects its replacement. A range spanning both dates can return both.

## Experimental evaluation

### Retrieval across 100 questions

The [standard runs](experiments/retriever/result/standard_baselines/reported_summary.json) cover Dense, BM25, Hybrid RRF and Hybrid + Rerank. The [proposed runs](experiments/retriever/result/proposed_retriever/reported_summary.json) separate provision reconstruction from the full method.

| Mean metric | Hybrid + Rerank | Full Provision | Full Structured |
|---|---:|---:|---:|
| Recall@K | 70.67% | 81.17% | **83.92%** |
| Precision@K | 20.10% | **23.43%** | 16.12% |
| nDCG@K | 61.39% | 70.32% | **71.23%** |
| Fact coverage | 56.00% | 84.83% | **87.17%** |
| Evidence precision | 16.10% | **22.24%** | 15.60% |
| Estimated context tokens | 439 | 1,600 | 2,192 |

Recall and precision measure relevant results at the evaluation cutoff. nDCG rewards relevant results ranked higher. The [retrieval scorer](experiments/retriever/run_proposed_retriever.py) counts a fact as covered when its annotated support span appears contiguously in the context. Full Provision achieved the highest precision of these three configurations.

### End-to-end evaluation across 300 questions

| Mean metric | [Hybrid + Rerank](experiments/end_to_end/result/baselines/hybrid_rerank/reported_summary.json) | [Agentic RAG with Gemini](experiments/end_to_end/result/proposed_system/gemini/reported_summary.json) |
|---|---:|---:|
| Temporal accuracy | 71.27% | **95.50%** |
| Temporal evidence precision | 48.13% | **95.59%** |
| Answer correctness | 74.87% | **89.02%** |
| Evidence precision | 34.13% | **76.77%** |
| Fact coverage | 71.21% | **89.62%** |
| Groundedness | 90.45% | **93.13%** |

The [LLM judge](experiments/end_to_end/llm_judge.py) assesses fact support, evidence usefulness, correctness against a reference answer (0–10, normalized) and the share of claims supported by evidence. The [temporal evaluator](experiments/end_to_end/temporal_evaluator.py) judges the answer’s treatment of time separately from the validity of its evidence. End-to-end fact coverage therefore uses a different test from retrieval span matching.

### Ablation study

The [ablation runner](experiments/end_to_end/run_without_temporal_filtering.py) keeps the proposed workflow and judges while allowing all stored versions into retrieval.

| Mean metric | [Filtering off](experiments/end_to_end/result/ablation/without_temporal_filtering/reported_summary.json) | [Filtering on](experiments/end_to_end/result/proposed_system/gemini/reported_summary.json) |
|---|---:|---:|
| Temporal accuracy | 90.50% | **95.50%** |
| Temporal evidence precision | 76.25% | **95.59%** |
| Answer correctness | 86.17% | **89.02%** |

The largest change was in temporal evidence precision (+19.34 percentage points). The smaller change in correctness (+2.85 points) shows why the evaluation reports evidence and answer quality separately.

## Technology stack and repository structure

| Directory | Contents |
|---|---|
| [Backend](source_code/backend/) | Python 3.12, FastAPI, Gemini agents, Qdrant, BAAI/bge-m3, PyVi, BM25 and BAAI/bge-reranker-base |
| [Frontend](source_code/frontend/) | Browser chat interface |
| [Corpus](corpus_construction/) | Source documents, three processing steps, artifacts, manifest and snapshot instructions |
| [Retrieval experiments](experiments/retriever/) | Test cases, runners and reported retrieval results |
| [End-to-end experiments](experiments/end_to_end/) | Test cases, baselines, model comparison, ablation and judges |
| [Experiment runtime](experiments/runtime/) | Frozen implementation for reproducing the thesis experiments, including Qwen |

## Getting started

### System requirements

- Windows 10/11 or another operating system capable of running Python 3.12.
- Python 3.12.
- Qdrant Server v1.19.0 available at localhost:6333 by default. Use this exact
  server version when restoring the supplied snapshot to avoid snapshot
  compatibility errors.
- A valid Google Gemini API key.
- Internet access on the first run to download Hugging Face models, unless the
  models already exist in the local cache.
- An NVIDIA CUDA-compatible GPU is optional. The reranker falls back to CPU.

### Installation and configuration

Run all commands from the repository root.

Install dependencies.

```powershell
python -m pip install -r requirements.txt
```

Copy [.env.example](.env.example) to `.env` if you do not already have one. In PowerShell, run

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Keep `.env` private and out of Git. For the production application, corpus
construction, and Gemini experiments, set your own key.

```dotenv
GOOGLE_API_KEY=your_google_api_key_here
```

The remaining Gemini and corpus model fields already contain the submitted
defaults.

```dotenv
E2E_PROPOSED_GEMINI_MODEL=models/gemini-3.1-flash-lite
E2E_BASELINE_GEMINI_MODEL=models/gemini-3.1-flash-lite
E2E_JUDGE_GEMINI_MODEL=models/gemini-3.5-flash-lite
E2E_LLM_CALL_DELAY_SECONDS=5
CORPUS_ANALYSIS_GEMINI_MODEL=models/gemini-3.1-flash-lite
SAC_TIER1_GEMINI_MODEL=models/gemini-3.1-flash-lite
SAC_TIER2_GEMINI_MODEL=models/gemini-3.1-flash-lite
```

Production requests do not use E2E_LLM_CALL_DELAY_SECONDS; this delay applies
only to experiment runners. Retrieval and application settings not listed in
.env use the defaults defined in [backend configuration](source_code/backend/config.py).

### Restore the Qdrant snapshot

The supplied snapshot was created with Qdrant Server v1.19.0. Start Qdrant
with the same version before restoring it. For Docker, the corresponding image
is qdrant/qdrant:v1.19.0.

To start the required Qdrant version with Docker.

```powershell
docker run -d --name tax-law-qdrant -p 6333:6333 -p 6334:6334 -v "${PWD}/qdrant_storage:/qdrant/storage" qdrant/qdrant:v1.19.0
```

1. Open the [Google Drive link file](corpus_construction/qdrant_snapshot/Snapshot-GoogleDrive-Link.txt).
2. Download the snapshot and place it in corpus_construction/qdrant_snapshot.
3. With Qdrant running, restore the collection from the repository root.

```powershell
python corpus_construction/restore_snapshot.py
```

Use the following command only when intentionally replacing an existing
legal_documents collection.

```powershell
python corpus_construction/restore_snapshot.py --force
```

<details>
<summary>Validate frozen artifacts or rebuild the corpus from DOCX</summary>

The files in corpus_construction/document_artifacts are the frozen outputs
supplied with this repository. The normal Step 1-3 commands do not modify this
directory. To validate these supplied artifacts without loading models or
writing Qdrant.

```powershell
python corpus_construction/step3_embedding_qdrant_versioned.py --output-dir corpus_construction/document_artifacts --validate-only
```

To reproduce corpus construction one document at a time, use the DOCX base
name for all three steps. For example.

```powershell
python corpus_construction/step1_markdown_hierarchy.py --file 04_2007_QH12_59652
python corpus_construction/step2_sac_generation.py --file 04_2007_QH12_59652
python corpus_construction/step3_embedding_qdrant_versioned.py --file 04_2007_QH12_59652
```

Step 1 reads corpus_construction/documents/<name>.docx. Step 1 and Step 2
write newly generated files only to corpus_construction/output/<name>. Step 3
reads that same output directory and writes the resulting points to Qdrant.
Repeat the three commands for the remaining documents in chronological order.
Running a step without --file retains the optional batch behavior.

The normal Step 3 command writes to QDRANT_COLLECTION. For a test ingestion,
set QDRANT_COLLECTION to a separate collection before Step 3. In PowerShell.

```powershell
$env:QDRANT_COLLECTION="legal_documents_test"
```

The value applies to the current terminal session. The submitted
document_artifacts directory and the legal_documents collection are therefore
left unchanged during a test reproduction.

Use a fresh terminal for the application and benchmarks so they use the original collection.

</details>

### Run the application

Ensure that Qdrant is running and the legal_documents collection is available.
Then run.

```powershell
python -m source_code.backend.run
```

Open the browser at.

```text
http://127.0.0.1:8000
```

The backend health endpoint is.

```text
http://127.0.0.1:8000/api/health
```

## Reproducing experiments

Use the restored collection and the frozen experiment runtime. Keep the reported files intact when comparing new results.

### Retriever

Three-case smoke tests.

```powershell
python -m experiments.retriever.run_standard_baselines --limit 3
python -m experiments.retriever.run_proposed_retriever --limit 3
```

Full 100-question runs.

```powershell
python -m experiments.retriever.run_standard_baselines
python -m experiments.retriever.run_proposed_retriever
```

The standard runner evaluates Dense, BM25, Hybrid RRF, and Hybrid + Rerank.
The proposed runner evaluates Full Provision and Full Structured Retriever.
New runs create `latest_*` files, while `reported_*` files contain the submitted
results and must not be overwritten.

### End-to-end

Three-case smoke tests.

```powershell
python -m experiments.end_to_end.run_standard_baselines --limit 3
python -m experiments.end_to_end.run_proposed_system --system gemini --limit 3
python -m experiments.end_to_end.run_without_temporal_filtering --system gemini --limit 3
```

Full 300-question runs.

```powershell
python -m experiments.end_to_end.run_standard_baselines
python -m experiments.end_to_end.run_proposed_system --system gemini
python -m experiments.end_to_end.run_without_temporal_filtering --system gemini
```

Each end-to-end runner performs inference, LLM judging, temporal evaluation,
per-case scoring, and summary aggregation. Rerun outputs are written under
experiments/end_to_end/result/rerun. The `reported_*` files contain the results
used in the thesis. Experiment runners read the pause between Gemini calls from
E2E_LLM_CALL_DELAY_SECONDS in .env; --call-delay is only needed to override it
for a specific run. The without-temporal-filtering runner executes the same
proposed workflow and judges while making every stored legal version eligible
during retrieval.

<details>
<summary>Optional Qwen 3.5 27B comparison with Ollama and ngrok</summary>

The application uses Gemini for all five agents. Only the experimental runtime uses Qwen for the [model comparison](experiments/end_to_end/result/proposed_system/qwen/reported_summary.json).

The Qwen configuration is optional. To reproduce the Qwen experiment, run
Qwen 3.5 27B with Ollama on a GPU-providing platform, expose the Ollama API
through ngrok, and replace the URL.

```dotenv
QWEN_OLLAMA_URL=https://your-ngrok-domain.ngrok-free.app
```

QWEN_OLLAMA_TOKEN is optional. Set it to the same Bearer token configured by
the external proxy. Leave it empty when connecting to an Ollama endpoint without that
authentication layer.

```dotenv
QWEN_OLLAMA_TOKEN=
```

The remaining `QWEN_*` fields in .env.example already match the submitted
Qwen 3.5 27B configuration.

Run the comparison from the repository root.

```powershell
python -m experiments.end_to_end.run_proposed_system --system qwen
```

</details>

Keep Python package markers (`__init__.py`) in Git. The [.gitignore](.gitignore) excludes local environments, caches, build outputs, temporary reruns, secrets and archives. The source is available directly in this repository. Only the generated database snapshot requires a separate download.

## Limitations

- Coverage depends on the included documents and their version metadata. Check the cited text and effective dates against official sources before relying on an answer.
- The benchmarks cover Vietnamese tax questions. They do not establish performance in other legal domains.
- Model responses and LLM judgments can vary between runs. The tables summarize the saved runs.

## Contributors

[Repository contributors](https://github.com/BuiTrongKhang0911/Temporal-Agentic-RAG-Vietnamese-Tax-Law/graphs/contributors) are listed by GitHub commit history. The results above describe the project as a whole.
