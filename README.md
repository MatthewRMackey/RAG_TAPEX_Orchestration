# Hybrid RAG / Table QA Orchestration System

**NLP Final Project — DePaul University, 2025**
**Matthew Mackey**

> A multi-agent document QA pipeline that handles hybrid queries requiring both semantic retrieval and structured table lookups — simultaneously.

---

## Overview

Documents often contain both written text and tabular data, and user questions frequently span both. A question like *"Explain the water cycle. What was EcoCorp's water usage in 2015?"* requires a narrative answer from document context and a structured lookup from a data table simultaneously.

This system addresses that problem using a LangGraph-based orchestration architecture that classifies incoming queries, routes them to specialized subgraphs in parallel, and fuses the outputs into a single coherent answer.

Built from scratch in two weeks with no prior LangGraph experience. The final system exceeded the original assignment scope by replacing simple feature additions with a full multi-agent architecture.

---

## Architecture

```
[Hybrid Prompt]
      ↓
  [Router Node]  ← GPT-4.1 classifies query as: RAG / Table QA / Both
     ↙       ↘
[RAGGraph]  [TableQAGraph]   ← run in parallel
     ↘       ↙
   [Fusion Node]
      ↓
   [Answer]
```

### Router Node
Uses GPT-4.1 as a task classifier. Takes the hybrid prompt and decomposes it into sub-prompts formatted for each downstream agent. A strict system message enforces output structure to ensure predictable routing behavior. Routes to RAGGraph, TableQAGraph, or both in parallel.

### RAGGraph
- **Retriever:** ChromaDB vectorstore with `all-MiniLM-L12-v2` embeddings, k=4 document retrieval
- **Summarizer:** LLM agent that generates a response using retrieved documents as context
- Retrieval and summarization run in tandem; results stored in graph state for downstream use

### TableQAGraph
- **Model:** TAPEX — a pretrained expert model for table Q/A pre-trained via neural SQL execution
- **Retriever:** Simple CSV retrieval; pulls the pandas table alongside the prompt
- TAPEX uses the table as direct reference, returning structured answers from tabular data
- *Note: current implementation is limited to a single CSV file; future extension would support multiple tables or a relational database with SQL queries*

### Fusion Node
LLM agent with a fusion-specific system message. Retrieves both upstream answers through the state variable and synthesizes them into a single coherent response that directly addresses the original hybrid prompt.

---

## Data

- **RAG evaluation:** CleanTech-50 dataset — 50 questions and answers with retrieved supporting documents covering cleantech and sustainability topics
- **Table QA evaluation:** Synthetic dataset of fictional companies with yearly Scope 1/2 emissions, water usage, and waste generation — designed to support hybrid prompts that integrate table lookups with narrative context

---

## Results

### Router Node

| QA Accuracy | TQA Accuracy | Combined Accuracy |
|-------------|--------------|-------------------|
| 0.9200 | 0.8800 | 0.8400 |

Router accuracy exceeds 80% across all task types on 25 samples. Combined accuracy drops slightly as hybrid prompts require more flexible format handling.

### RAGGraph Node

| Metric | Score |
|--------|-------|
| Average Recall | 0.7034 |
| BERTScore Precision | 0.6914 |
| BERTScore Recall | 0.6914 |
| BERTScore F1 | 0.6416 |

Recall of 0.7034 indicates solid document retrieval at k=4. BERTScore metrics are consistent across precision and recall, suggesting no systematic bias in summarization. A 50-word summary limit in the system message constrained output comprehensiveness — increasing this would likely improve BERTScores.

### TableQAGraph Node

| Metric | Score |
|--------|-------|
| Accuracy (n=20) | 0.2381 |

TableQA accuracy was low. TAPEX made aberrant predictions at a high rate on the synthetic dataset. This is likely attributable to the synthetic data format and the limitations of raw accuracy as a metric for table QA tasks. A reputable benchmark dataset and more appropriate evaluation metrics would better characterize TAPEX performance.

This limitation motivated a follow-on project using NuExtract3 for PDF-to-markdown conversion with hybrid vector/SQLite retrieval — see the NuExtract document QA project.

### Fusion Node
Evaluated qualitatively using four hand-crafted prompts. The fusion agent correctly ignored absent upstream answers (returning only the available result) and produced coherent combined responses when both subgraphs returned answers. Fusion quality is currently limited by the sentence-level prompt format — more flexible prompting would improve answer cohesion on hybrid queries.

---

## Technical Stack

- **Orchestration:** LangGraph, LangChain
- **LLMs:** GPT-4.1 (router, summarizer, fusion), TAPEX (table QA)
- **Embeddings:** all-MiniLM-L12-v2 (HuggingFace)
- **Vectorstore:** ChromaDB
- **Language:** Python

---

## Key Design Decisions

- **Parallel subgraph execution** — RAGGraph and TableQAGraph run simultaneously rather than sequentially, reducing latency on hybrid queries
- **State-based communication** — LangGraph's state schema passes information between nodes without direct coupling
- **Strict system messages** — enforced at the Router to prevent format drift across query types
- **Subgraph isolation** — nodes were evaluated independently before testing the full pipeline, enabling attribution of performance issues to specific components
