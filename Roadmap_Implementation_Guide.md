# ScamLens: Project Implementation Roadmap & Team Task Breakdown

**Course Module:** Generative AI Group Project  
**Project Title:** ScamLens: Evidence-Grounded Multi-Agent Phishing & Scam Triage Assistant  
**Project Category:** System Project with Empirical Evaluation (Agent Harness + Corrective RAG + Guardrails)  
**Team Composition:** 4 Members  
**Target Horizon:** 3 Weeks  

---

## 1. Executive Summary & Architecture Blueprint

ScamLens is an evidence-grounded, tool-augmented multi-agent system designed to autonomously triage, inspect, and explain suspicious digital communications (phishing emails, SMS, and messaging-app scams). Rather than relying on simple text classification, ScamLens implements a cyclic multi-agent state machine comprising an **Investigative Analyst Agent** (which invokes deterministic forensic tools and Corrective RAG) and an **Adversarial Auditor Agent** (which cross-examines findings against raw evidence to eliminate hallucinations and prevent false alarms on urgent legitimate messages).

### System Data Flow Architecture

```
                                [Incoming Untrusted Message]
                                             │
                       ┌─────────────────────▼─────────────────────┐
                       │  Member 1: Ingestion & PII Scrubber Guard │
                       │  - EML header / SMS text normalization    │
                       │  - Regex & NER PII masking                │
                       └─────────────────────┬─────────────────────┘
                                             │
                       ┌─────────────────────▼─────────────────────┐
                       │   Member 3: Analyst Agent (LangGraph)     │
                       │   - Formulates investigative hypotheses   │
                       │   - Dynamically selects & invokes tools   │
                       └───────┬───────────────────────────▲───────┘
                               │ Dispatches Tool Calls     │ Returns Telemetry
                               ▼                           │
   ┌───────────────────────────────────────────────────────┴───────────────────────┐
   │ Member 2: Deterministic Forensic Engine & Knowledge Base                      │
   │ • Tool 1: inspect_email_headers (SPF, DKIM, DMARC parsing via `email`)        │
   │ • Tool 2: inspect_url_entropy (Shannon entropy + `tldextract` + `rapidfuzz`)  │
   │ • Tool 3: retrieve_scam_advisories (Hybrid BM25 + ChromaDB semantic search)   │
   └───────────────────────────────────┬───────────────────────────────────────────┘
                                       │ Draft Assessment JSON
                                       ▼
                       ┌───────────────────────────────────────────┐
                       │   Member 3: Auditor Agent & Guardrails    │
                       │   - Cross-checks draft against tool logs  │
                       │   - Enforces Pydantic schema validation   │
                       │   - Cyclic revision loop (max 1 retry)    │
                       └───────────────────┬───────────────────────┘
                                           │
                                           ▼
                       ┌───────────────────────────────────────────┐
                       │  Member 4: Evaluation & Benchmark Harness │
                       │  - Models: Base vs Fine-Tuned vs RAG vs Ag│
                       │  - Macro F1, FPR, Latency, Cost, Faithfulness
                       └───────────────────────────────────────────┘
```

---

## 2. Phase-by-Phase Execution Schedule (3-Week Target)

### Phase 1: Foundation, Local Tooling & Data Curation (Week 1)
* **Objective:** Establish frozen data contracts, build all standalone Python inspection tools, curate the test benchmark, and stand up the zero-shot baseline.

#### Member 1 (Data, Ingestion & PII Guardrail Lead)
* [ ] Script `preprocessor.py` to extract headers, body text, and links from raw `.eml` files and text strings.
* [ ] Build an input guardrail (`pii_scrubber.py`) using regex and lightweight NER to mask phone numbers, NRICs, credit card numbers, and student IDs.
* [ ] Assemble the **200-Sample Held-Out Benchmark**: 100 verified scams (job offers, bank impersonation, delivery alerts) and 100 legitimate messages (including 40 "hard benign" urgent notices like overdue library fines and IT alerts).

#### Member 2 (Forensic Tools & Knowledge Base Lead)
* [ ] Implement `inspect_email_headers()`: parses `Received-SPF`, `DKIM-Signature`, and `Authentication-Results` deterministically.
* [ ] Implement `inspect_url_entropy()`: computes Shannon entropy and checks domain typosquatting against an official whitelist (Singapore universities, major banks, government agencies).
* [ ] Ingest official Singapore Police Force and ScamShield advisories into **ChromaDB** using `bge-small-en-v1.5` embeddings.

#### Member 3 (Baseline Agent & Orchestration Setup Lead)
* [ ] Implement **Model 1 (Zero-Shot Baseline)**: single-pass LLM prompt outputting risk classifications.
* [ ] Implement **Model 3 (Fixed Single-Pass RAG)**: standard dense retrieval pipeline querying ChromaDB once before classification.
* [ ] Define the global state machine skeleton using **LangGraph**.

#### Member 4 (Evaluation Harness & Metrics Infrastructure Lead)
* [ ] Write the automated test runner (`run_benchmark.py`) with fixed seeds and metric logging (Precision, Recall, Macro $F_1$, $\text{FPR}$, $\text{FNR}$).
* [ ] Build latency and token-cost tracking wrappers around inference calls.
* [ ] Define the 5-point **LLM-as-a-Judge** scoring rubric for explanation faithfulness and actionable guidance.

---

### Phase 2: Agentic Workflow, QLoRA Fine-Tuning & Guardrails (Week 2)
* **Objective:** Complete the cyclic multi-agent loop, train the domain-adapted open-weight model, integrate defensive guardrails, and run end-to-end integration.

#### Member 1 (Data Normalization & Formatting)
* [ ] Standardize all benchmark samples into the canonical JSON format (`benchmark_200.json`).
* [ ] Verify zero data leakage between training splits and evaluation samples.
* [ ] Perform data validation tests on edge cases (e.g., messages with missing headers or malformed links).

#### Member 2 (Tool Optimization & Retrieval Grader)
* [ ] Implement hybrid search combining sparse BM25 and dense vector search in `retrieve_scam_advisories()`.
* [ ] Implement an automated relevance grader tool: scores retrieved advisory relevance and signals whether the query should be rewritten.
* [ ] Benchmark tool execution speeds, ensuring all deterministic checks complete in under 50 ms.

#### Member 3 (Multi-Agent State Machine & QLoRA Model)
* [ ] Wire the **Analyst Agent** (tool caller) and **Auditor Agent** (evidence validator) into a LangGraph state machine with a hard-capped recursion limit of 3 tool calls and 1 retry cycle.
* [ ] Implement **Model 2 (QLoRA Domain Fine-Tuning)** on an open-weight model (`Llama-3.1-8B-Instruct` or `Qwen2.5-7B-Instruct`) via Google Colab / Kaggle using Unsloth/TRL.
* [ ] Add Pydantic schema validation: intercept malformed JSON responses and run an automatic self-repair prompt (max 2 attempts).

#### Member 4 (Pipeline Validation & Judge Automation)
* [ ] Connect all four model configurations (Zero-Shot, QLoRA, Fixed RAG, Multi-Agent) to the evaluation harness.
* [ ] Script the automated LLM-as-a-judge pipeline to grade explanations for factual accuracy against the forensic tool logs.
* [ ] Conduct a 30-sample human-annotator validation check to establish confidence in the automated judge.

---

### Phase 3: Benchmarking, Ablations, Failure Analysis & Report (Week 3)
* **Objective:** Execute full comparative benchmark sweeps, document system performance, conduct qualitative failure autopsies, and write the 10-page report.

#### Member 1 (Data Section & Qualitative Case Studies)
* [ ] Document dataset generation, annotation guidelines, and preprocessing logic for Section 3 of the report.
* [ ] Profile 4 distinct qualitative failure cases: 2 where the baseline failed but the multi-agent system succeeded, and 2 where all models failed (e.g., zero-link social engineering).

#### Member 2 (Tool Forensics, Knowledge Base & System Diagram)
* [ ] Produce the official system architecture diagram showing components, data flows, and tool boundaries.
* [ ] Write the tool implementation, entropy mathematics, and vector retrieval methodology for Section 2 of the report.

#### Member 3 (Agent Architecture, Guardrails & Code Reproducibility)
* [ ] Document the LangGraph state machine logic, Auditor verification prompt, and Pydantic schema recovery mechanisms.
* [ ] Clean the GitHub repository: prepare the `README.md`, pin dependency versions in `requirements.txt`, and verify end-to-end reproducibility via a single script execution.

#### Member 4 (Quantitative Results, Trade-Offs & Discussion)
* [ ] Compile the master results table comparing all 4 models across $F_1$, $\text{FPR}$ on urgent benign, faithfulness, latency, and token cost.
* [ ] Generate comparative visual charts (Confusion Matrices, Latency vs. Accuracy trade-offs).
* [ ] Draft the reflective analysis, discussing what worked, what broke, and future directions.

---

## 3. Data Contracts & System Interfaces

To ensure independent module development without integration conflicts, all team members will develop against these frozen JSON schemas:

### A. Input Schema (Output of Member 1 $\rightarrow$ Ingested by Member 3)
```json
{
  "message_id": "MSG_2026_042",
  "channel": "email",
  "raw_content": "Your university IT account expires in 2 hours. Click here to verify.",
  "cleaned_text": "Your university IT account expires in 2 hours. Click here to verify.",
  "metadata": {
    "sender_display_name": "SMU IT Support",
    "sender_address": "support@smu-security-verify.top",
    "extracted_urls": ["http://smu-security-verify.top/login"],
    "raw_headers": {
      "Received-SPF": "softfail",
      "Authentication-Results": "spf=softfail dkim=none"
    }
  }
}
```

### B. Tool Telemetry Schema (Output of Member 2 $\rightarrow$ Read by Member 3 & 4)
```json
{
  "tool_name": "inspect_email_headers",
  "execution_status": "success",
  "findings": {
    "spf_status": "softfail",
    "dkim_status": "none",
    "domain_alignment": false,
    "verdict": "UNAUTHENTICATED_SENDER"
  }
}
```

### C. Final Output Schema (Pydantic Model Enforced by Member 3)
```json
{
  "message_id": "MSG_2026_042",
  "risk_category": "Potential Scam",
  "confidence_score": 0.94,
  "suspicious_indicators": [
    "Sender domain 'smu-security-verify.top' failed SPF authentication",
    "High Shannon entropy detected on target link domain",
    "Urgent account suspension coercion detected"
  ],
  "evidence_citations": [
    "Tool: inspect_email_headers flagged SPF softfail",
    "Advisory DB: Matches Singapore Police advisory #2025-08 on education portal phishing"
  ],
  "unverified_elements": [
    "Originating IP address geolocation was unlisted in raw headers"
  ],
  "recommended_actions": [
    "Do not click the provided link",
    "Report the email to security@smu.edu.sg",
    "Verify account status directly at official portal: https://login.smu.edu.sg"
  ]
}
```

---

## 4. Work Breakdown & Rubric Ownership Matrix

| Member | Specific Ownership & Core Files | Primary Rubric Mapping |
| :--- | :--- | :--- |
| **Member 1**<br>*(Data & Ingestion Lead)* | • `src/preprocessing/preprocessor.py`<br>• `src/guardrails/pii_scrubber.py`<br>• `data/benchmark_200.json`<br>• Report Section: Datasets & Preprocessing | • Preprocessing correctness<br>• Input guardrails & privacy<br>• Teamwork documentation |
| **Member 2**<br>*(Forensic Tools & RAG Lead)* | • `src/tools/header_parser.py`<br>• `src/tools/url_forensics.py`<br>• `src/tools/advisory_retriever.py`<br>• Report Section: Tool Engine & Data Flow | • Deterministic tool implementation<br>• Corrective RAG integration<br>• System architecture diagram |
| **Member 3**<br>*(Agent Systems & Model Lead)* | • `src/agents/state_machine.py` (LangGraph)<br>• `src/baselines/qlora_finetune.ipynb`<br>• `src/guardrails/schema_validator.py`<br>• Report Section: Model Architectures & Guardrails | • Agent harness with guardrails<br>• Comparative alternatives (QLoRA vs RAG)<br>• Code reproducibility |
| **Member 4**<br>*(Evaluation & Benchmarking Lead)* | • `evaluation/run_benchmarks.py`<br>• `evaluation/llm_judge.py`<br>• `evaluation/metrics_analysis.ipynb`<br>• Report Section: Results, Trade-offs & Reflection | • Quantitative metrics & statistical F1<br>• Qualitative LLM-as-a-judge scoring<br>• Failure analysis & future work |

---

## 5. Comparative Evaluation Methodology

The project empirically evaluates four distinct system architectures across identical held-out test data:

$$\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}, \quad F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

### Planned Master Benchmark Comparison Table

| Metric | Model 1: Zero-Shot Base LLM | Model 2: QLoRA Fine-Tuned LLM | Model 3: Fixed Single-Pass RAG | Model 4: ScamLens (Multi-Agent System) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Macro $F_1$** | Baseline | Evaluated | Evaluated | Highest Expected |
| **$\text{FPR}$ on Urgent Benign** | High | Moderate | Moderate | Lowest Expected |
| **Faithfulness Score (1–5)** | Low | Low | Moderate | High ($\ge 4.5$) |
| **Average Latency (s)** | $< 1.5\text{s}$ | $< 1.5\text{s}$ | $\sim 2.5\text{s}$ | $\sim 4.5\text{s}$ |
| **Token Cost / 1k Inferences** | Lowest | Lowest | Moderate | Highest (Documented Trade-off) |

---

## 6. Repository Structure & Reproducibility Guidelines

```text
scamlens/
├── README.md                 <- Setup guide, environment instructions, and reproduction steps
├── requirements.txt          <- Pinned library versions (langgraph, chromadb, unsloth, etc.)
├── configs/
│   ├── models_config.yaml    <- Model parameters, temperatures, and random seeds (seed=42)
│   └── tools_config.yaml     <- Whitelist domains, entropy cutoffs, retrieval thresholds
├── data/
│   ├── benchmark_200.json    <- 200 labeled held-out test messages
│   └── advisories/           <- Curated SPF/ScamShield reference advisory corpus
├── src/
│   ├── preprocessing/        <- PII scrubbing, header parsing, text normalization
│   ├── tools/                <- SPF/DKIM parser, Shannon entropy, ChromaDB vector store
│   ├── agents/               <- LangGraph workflow, Analyst node, Auditor validation node
│   ├── baselines/            <- Zero-shot prompt runner, Fixed RAG runner, QLoRA inference
│   └── guardrails/           <- Pydantic schema validator and automated repair loops
├── evaluation/
│   ├── run_benchmarks.py     <- Main evaluation execution script across all 4 models
│   ├── llm_judge.py          <- Rubric-based faithfulness and explanation evaluation
│   └── error_analysis.ipynb  <- Confusion matrices, latency plots, and failure autopsies
└── tests/
    └── test_functional.py    <- Pytest suite checking edge cases and tool-call limits
```