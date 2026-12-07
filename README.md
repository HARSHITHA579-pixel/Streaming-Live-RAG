
# NEXA — Live Streaming RAG

**A context-aware Retrieval-Augmented Generation (RAG) system that understands evolving conversations, retrieves relevant evidence, and generates grounded answers without restarting the query at every turn.**

> **Refine, Don't Restart.**

NEXA is built around a practical challenge in conversational AI: users rarely express everything they need in one perfectly structured query. They add information, change requirements, ask follow-up questions, and combine multiple intents as a conversation develops.

NEXA treats these interactions as one evolving request, maintains relevant session context, and uses retrieval and grounding mechanisms to produce relevant, evidence-backed responses.


---
## How NEXA Works — System Pipeline

The pipeline takes an evolving transcript through intent processing, evidence retrieval, context management, and answer verification.


### System Architecture

```mermaid
graph TD
    A[Continuous Transcript] --> B[T0 Stability Gate]
    B --> C[T1 Intent Controller]
    C --> D[Query Decomposition]

    D --> E[Hybrid Retrieval]

    E --> F[BM25]
    E --> G[Dense Retrieval]

    F --> H[RRF Fusion]
    G --> H

    H --> I[Result Merge]
    I --> J[Reranking]
    J --> K[Session State]
    K --> L[Answer Synthesis]
    L --> M[Grounding Verification]
    M --> N[Verified Answer and Citations]
```


## The Problem

A real user conversation is not a sequence of isolated questions. Users may:

- Start speaking before finishing their thought.
- Add important details later.
- Refine or change their requirements.
- Ask multiple questions in a single request.
- Refer back to information shared earlier.

A system that treats every new message as an independent query can lose important context.

The challenge is not only retrieving relevant information; it is understanding how intent changes, preserving useful context, finding supporting evidence, and generating grounded answers as the conversation evolves.

## The Solution — NEXA

NEXA addresses this challenge by treating a conversation as a **continuously evolving request**, rather than processing every message from scratch.

It combines transcript stabilization, intent and query control, multi-intent decomposition, hybrid retrieval, session-state management, answer synthesis, and claim-level grounding verification.

### Example: Refining a Request

**Turn 1 — Initial Request**

> I need to plan a customer workshop in Pune for 30 people.

**Turn 2 — Additional Requirements**

> I also need the cancellation policy and catering options.

**What NEXA does:**

It recognizes that the second message belongs to the existing workshop-planning context. Instead of treating it as an unrelated request, NEXA refines the existing request and incorporates the additional requirements.

The same context-preserving approach is used for multi-turn travel and reimbursement queries.

---


### Pipeline Stages

| Stage | What it does |
|---|---|
| **Continuous Transcript** | Receives the evolving conversation as the user adds or modifies information. |
| **T0 — Stability Gate** | Determines when the incoming transcript is stable enough for downstream processing. |
| **T1 — Intent & Query Controller** | Interprets user intent and controls how the request should be processed. |
| **Query / Multi-Intent Decomposition** | Breaks complex requests into focused queries when multiple intents are present. |
| **Hybrid Retrieval** | Retrieves relevant evidence using keyword-based and semantic search. |
| **BM25 Retrieval** | Finds relevant content through lexical or keyword matching. |
| **Dense Retrieval** | Finds semantically relevant content using vector representations. |
| **RRF Fusion** | Combines ranked results from retrieval methods using Reciprocal Rank Fusion. |
| **Result Merge & Reranking** | Consolidates retrieved candidates and prioritizes relevant evidence. |
| **Session State** | Preserves conversational context and supports request refinement across turns. |
| **Answer Synthesis** | Generates a response using retrieved evidence and session context. |
| **Claim-Level Grounding Verification** | Checks generated claims against supporting evidence. |
| **Verified Answer + Citations** | Produces the final answer with supporting citations. |

---

## Observability Dashboard

NEXA is not designed to be a black-box RAG system. Along with the final answer, it provides visibility into the processing stages behind that answer.

The Observability Dashboard offers an interactive view of:

- **Intent Detection:** How the system interprets the user's request.
- **Retrieval Activity:** How relevant information is retrieved.
- **Hybrid Search:** BM25 and Dense retrieval activity.
- **Session & Refinement Flow:** How conversation context evolves across turns.
- **Answer Versions:** How responses change as requests are refined.
- **Grounding Verification:** How generated claims are checked against evidence.
- **Telemetry & Execution Events:** Events and activity across the pipeline.

This visibility helps inspect how a query travels through the system and understand the process behind the generated response.

> **Development Note:** The current dashboard is an initial working implementation. A more complete observability experience, with richer visualizations and deeper pipeline controls, is planned for the next development stage.

---

## Project Presentation & Demo

**[View Project Presentation (PPT) and Working Demo Video](https://drive.google.com/drive/folders/1RYLjAWMb_PPEaUZRZsl6RPCYOLiwi3AF?usp=sharing)**

The Google Drive folder contains:
- Project presentation
- Working demo video
  
## Setup & Installation

Follow the steps below to run NEXA locally.

### Prerequisites

- Python **3.11** (required)
- pip
- Git

**Important:** Use Python 3.11 and the virtual environment shown below to maintain compatibility with project dependencies.

### 1. Clone the Repository

```bash
git clone https://github.com/HARSHITHA579-pixel/Streaming-Live-RAG.git
cd Streaming-Live-RAG
```

### 2. Create a Virtual Environment

```bash
python3.11 -m venv venv
```

### 3. Activate the Environment

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows (PowerShell)**

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create your local environment file:

```bash
cp .env.example .env
```

Add the required configuration values to `.env` before starting the application.

Keep secrets and API keys private. Do not commit your `.env` file.

### 6. Run the Application

Start the FastAPI server using Uvicorn:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Once the server starts successfully, open the application using the configured local frontend or application URL.

The API server runs on port `8000`.

---


<p align="center">
  <strong>NEXA — Refine, Don't Restart.</strong>
</p>
