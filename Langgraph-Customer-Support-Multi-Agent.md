# Comprehensive Technical Documentation: `Langgraph-Customer-Support-Multi-Agent`

---

## 1. Project Overview & Architectural Philosophy

**`Langgraph-Customer-Support-Multi-Agent`** is a production-grade autonomous customer support platform engineered using **LangGraph**, **ChromaDB**, **Groq LLMs**, **HuggingFace Embeddings**, and **LangSmith**.

### Core Problem Solved:
Standard conversational chatbots fail in production because they:
1. **Hallucinate**: Generative models extrapolate answers outside company documentation.
2. **Are Vulnerable to Prompt Injection**: Malicious users manipulate prompts to leak internal guidelines or force unauthorized actions.
3. **Lack Safe Degradation / Escalation**: When uncertain, standard bots guess rather than safely handing off to human support teams.
4. **Lack Tracing & Observability**: Engineering teams have zero visibility into intermediate agent reasoning steps.

### Design Principle:
> **"LLMs never control system execution flow."**  
> All branching, routing, threshold validation, and escalation logic are strictly enforced in deterministic Python conditional edges. The LLM is isolated to scoped subtasks: document extraction, semantic classification, and query rewriting.

---

## 2. Complete Tech Stack & Dependencies

| Layer / Component | Library / Framework | Version / Model Details | Specific Responsibility |
| :--- | :--- | :--- | :--- |
| **Language** | **Python** | `>=3.11` | Core runtime |
| **Agent Graph Engine** | **`langgraph`** | `>=0.2.0` | State graph definition, conditional branching, routing execution |
| **LLM Inference** | **`langchain-groq`** | `ChatGroq` (`openai/gpt-oss-20b`, `temp=0.2`) | Ultra-fast token generation for agent reasoning & generation |
| **LLM Orchestration** | **`langchain`**, **`langchain-core`** | `>=0.3.0` | Node abstractions, prompt templating, chain invocation |
| **Vector Database** | **`chromadb`**, **`langchain-chroma`** | Local persistent store (`chroma_db/`) | Persistent storage and cosine similarity retrieval of FAQ chunks |
| **Embeddings** | **`sentence-transformers`**, **`langchain-huggingface`** | `all-MiniLM-L6-v2` (384-dim) | High-speed dense vector embeddings for RAG retrieval |
| **Document Ingestion** | **`langchain-text-splitters`**, **`unstructured`** | `RecursiveCharacterTextSplitter` | Parsing category-specific Markdown FAQs into chunked embeddings |
| **Observability & Tracing**| **`langsmith`** | `@traceable` decorator | End-to-end trace visualization, latency tracking, and execution logging |
| **User Interface** | **`streamlit`** | Web Dashboard | Interactive support portal with confidence metric meters and escalation badges |
| **Evaluation Suite** | **`pandas`**, **`scikit-learn`**, **`tqdm`** | Jupyter Notebook | Automated benchmark testing (Recall@K, Routing Accuracy, Hallucination checks) |

---

## 3. End-to-End System Architecture & Execution Flow

```
                                    ┌───────────────────────┐
                                    │      User Query       │
                                    │    (Streamlit UI)     │
                                    └───────────┬───────────┘
                                                │
                                                ▼
                                    ┌───────────────────────┐
                                    │ Prompt Injection Guard│ (Regex/Pattern & Context Sanitizer)
                                    └───────────┬───────────┘
                                                │
                                                ▼
                                    ┌───────────────────────┐
                                    │     Intent Agent      │ (Classifies domain: billing, login, refunds...)
                                    └───────────┬───────────┘
                                                │
                                                ▼
                                    ┌───────────────────────┐
                                    │       RAG Agent       │ (Chroma Top-4 Vector Retrieval)
                                    └───────────┬───────────┘
                                                │
                                  Context Length < 300 Chars?
                                   ├── YES ──► Query Rewriter & 2nd Retrieval Retry
                                   │            └── Still < 300 Chars? ──► Force Escalate
                                   └── NO  ──► Generate Grounded Answer
                                                │
                                                ▼
                                    ┌───────────────────────┐
                                    │ Grounding Guardrail   │ (Binary LLM-as-a-Judge Hallucination Check)
                                    └───────────┬───────────┘
                                                │
                                                ▼
                                    ┌───────────────────────┐
                                    │   Confidence Agent    │ (Scores answer 0.0 - 1.0 & Adjusts Tone)
                                    └───────────┬───────────┘
                                                │
                       ┌────────────────────────┼────────────────────────┐
        (Score > 0.65) │         (0.40 <= Score <= 0.65)         │ (Score < 0.40 or Force Escalate)
                       ▼                        ▼                        ▼
                ┌──────────────┐      ┌────────────────────┐   ┌───────────────────┐
                │ Final Answer │      │Clarification Agent │   │ Escalation Agent  │
                │    (END)     │      │ (Asks Follow-Up)   │   │(Creates HR Ticket)│
                └──────────────┘      └────────────────────┘   └───────────────────┘
```

---

## 4. In-Depth Component Breakdown

### A. State Management — [`core/state.py`]
Defines the strict typed context dictionary flowing through all nodes:
```python
class SupportState(TypedDict):
    user_query: str
    intent: str
    intent_confidence: float
    retrieved_docs: List[str]
    answer: str
    answer_confidence: float
    action: Literal["answer", "clarify", "escalate"]
```

---

### B. Graph Construction & Conditional Routing — [`core/graph.py`]
Constructs the deterministic LangGraph pipeline:
1. `graph.set_entry_point("intent")`
2. `graph.add_edge("intent", "rag")`
3. `graph.add_edge("rag", "confidence")`
4. `graph.add_conditional_edges("confidence", lambda s: s["action"], {"answer": END, "clarify": "clarify", "escalate": "escalate"})`

---

### C. Security & Guardrails

#### 1. Prompt Injection Defense ([`agents/injection_guard.py`])
- **Pattern Matching**: Intercepts jailbreak signatures (`"ignore previous instructions"`, `"system prompt"`, `"you are allowed to"`, `"developer message"`, `"override rules"`).
- **Sanitization**: Strips adversarial tokens (`"system:"`, `"assistant:"`, `"ignore"`, `"override"`) before reaching embedding or LLM layers.
- **Fail-Closed**: Blocks malicious requests immediately at the UI layer without incurring token or retrieval costs.

#### 2. Grounding Guardrail / Hallucination Blocker ([`agents/grounding_guard.py`])
- Evaluates the generated answer strictly against retrieved context.
- Uses a zero-shot binary verification prompt: *"Is every factual claim in the answer supported by the context? YES/NO"*.
- If the model returns `NO`, the answer is discarded and `force_escalate: True` is flagged.

---

### D. Intelligent Agents & Retrieval Mechanics

#### 1. Intent Agent ([`agents/intent_agent.py`])
- Classifies user intent into domain categories: `billing`, `login`, `subscription`, `refunds`, or `unknown`.

#### 2. Self-Healing RAG Agent ([`agents/rag_agent.py`] & [`rag/retriever.py`])
- Queries ChromaDB using cosine similarity across $k=4$ documents.
- **Query Rewriter**: If retrieved context length is insufficient ($<300$ characters), triggers an LLM query-reformulation step to expand abbreviations and re-queries ChromaDB.
- If context remains insufficient, it refuses to guess and triggers immediate human escalation.

#### 3. Confidence Scorer & Tone Controller ([`agents/confidence_agent.py`])
- Computes a numeric confidence score ($0.0 - 1.0$) for the synthesized answer.
- **Adaptive Tone Modulation**: If confidence is marginal ($<0.65$), prepends a polite disclaimer: *"Based on our documentation, here's what I can share... If this doesn't resolve your issue, I can escalate it."*
- **3-Way Routing Decision**:
  - `score > 0.65` $\rightarrow$ Action: `"answer"` (Direct resolution).
  - `0.40 <= score <= 0.65` $\rightarrow$ Action: `"clarify"` (Triggers `clarification_agent`).
  - `score < 0.40` or `force_escalate` $\rightarrow$ Action: `"escalate"` (Triggers `escalation_agent` to create a human support ticket).

---

### E. Observability & Evaluation System

#### 1. LangSmith Integration ([`main.py`])
- Decorates the entry point with `@traceable(name="CustomerSupportLangGraph", metadata={"ui": "streamlit", "app": "customer-support-ai"})`.
- Records complete execution paths, LLM latency, token counts, and state snapshots for every query in real time.

#### 2. Benchmark Evaluation Harness ([`evaluation/evaluation.json`] & [`evaluation.ipynb`])
- Built a benchmark dataset of **52 labeled enterprise support queries** spanning refunds, double billings, login lockouts, and trial cancellations.
- **Evaluated Metrics**:
  - **Routing Accuracy**: Ratio of correct action decisions (`answer` vs `escalate` vs `clarify`).
  - **Missed Escalation Rate**: Critical safety metric tracking risky requests that bypassed escalation.
  - **False Escalation Rate**: Tracking unnecessary human interventions.
  - **Recall@K on Document Hits**: Retrieval accuracy measuring whether expected Markdown docs were present in ChromaDB top-$k$.
  - **Semantic Answer Similarity**: Cosine similarity against reference answers via `SentenceTransformer("all-MiniLM-L6-v2")`.

---

## 5. Standout / Extraordinary Engineering Highlights

1. **Deterministic Guardrail Hierarchy (Defense in Depth)**:
   Three independent safety layers:
   - Layer 1: Input pattern & prompt injection sanitization.
   - Layer 2: Self-healing RAG with query rewriting and context thresholding ($<300$ chars).
   - Layer 3: Binary hallucination check (`is_grounded`) + Confidence thresholding.
2. **Self-Healing Fallback Mechanism**:
   Rather than failing on ambiguous customer queries, the RAG agent automatically rewrites the query into domain-aligned terminology before re-querying the vector store.
3. **Adaptive Tone Modulation**:
   Dynamically adjusts bot persona tone and hedging language based on mathematical confidence scores.
4. **End-to-End Observability & Metric Rigor**:
   Integrated LangSmith tracing paired with an automated Jupyter evaluation suite measuring semantic similarity and missed-escalation rates over 52 benchmark scenarios.

---

## 6. Ready-to-Use Resume Bullet Points

### Option A: Tailored for AI / ML Engineer & GenAI Roles
> **Autonomous Enterprise Support Agent with RAG & Guardrails | Self Project** `[LangGraph, ChromaDB, LangSmith, Groq, Python]`
> • Engineered an autonomous multi-agent customer support system using LangGraph and ChromaDB vector store over structured Markdown knowledge bases.
> • Architected a self-healing RAG pipeline with automated query reformulation and context-length verification, boosting document recall on ambiguous queries.
> • Implemented multi-layer guardrails: pattern-based prompt-injection defense, LLM-as-a-judge hallucination blocker, and confidence-calibrated routing (Answer / Clarify / Escalate).
> • Integrated LangSmith for real-time observability; built a 52-sample benchmark harness evaluating Recall@K, routing accuracy, and missed escalation rates.

### Option B: Tailored for Software Engineer (SDE / Backend) Roles
> **Enterprise Multi-Agent Support Pipeline & Microservice | Self Project** `[Python, LangGraph, ChromaDB, Streamlit, LangSmith]`
> • Developed a stateful, deterministic multi-agent support orchestrator in Python using LangGraph TypedDict states and conditional edge routing.
> • Built high-performance vector retrieval with ChromaDB and `all-MiniLM-L6-v2` embeddings, caching vector resources for low-latency query handling.
> • Implemented security middleware to sanitize inputs against adversarial prompt injections and automated ticket dispatch for human escalation paths.

---

## 7. Technical Interview Q&A Preparation (Cheat Sheet)

* **Q: Why did you implement a separate Grounding Guard instead of relying on the system prompt?**
  * **Answer:** System prompts reduce hallucinations but cannot guarantee zero hallucination in edge cases. The Grounding Guard isolates the output and runs an orthogonal verification step with temperature 0. If any claim lacks textual backing in the retrieved chunk, the system forces human escalation.
* **Q: How does your query rewriting loop work?**
  * **Answer:** If the initial ChromaDB similarity search returns context shorter than 300 characters, the `rag_agent` invokes a query rewriter prompt that expands abbreviations and clarifies intent. It re-runs the vector query; if the context is still below the threshold, it triggers safe escalation.
* **Q: How do you measure the performance of this agent system?**
  * **Answer:** I created `evaluation.ipynb` with 52 test cases evaluating four key metrics: Routing Accuracy (whether it picked `answer`, `clarify`, or `escalate` correctly), Missed Escalation Rate (safety risk), Recall@K of relevant docs, and Semantic Answer Similarity using SentenceTransformer embeddings.