# 🧠 DigitalTwin: an Agentic RAG Assistant That Answers as Me

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![LangChain](https://img.shields.io/badge/LangChain-Framework-green) ![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red) ![OpenAI](https://img.shields.io/badge/LLM-GPT--4o--mini-orange) ![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-purple)

<p>
  <a href="https://arati-digital-twin-agentic-rag.streamlit.app"><img src="https://img.shields.io/badge/▶%20Try%20the%20live%20demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live demo"/></a>
</p>

An AI version of me that answers questions about my work, projects and skills **from my own documents**, and searches the web when the question isn't about me. You can type or talk to it, and it can talk back.

Built and deployed solo, from February to November 2026.

## 🎥 Visual Demo

> **"Mind decides. Body acts."**
> Watch how the agent processes a query in real time instead of retrieving static memory.

*[Watch the full architectural breakdown on LinkedIn](https://www.linkedin.com/feed/update/urn:li:activity:7424666816813223937/?originTrackingId=dKu36J6UxoOKh2MaveFe1Q%3D%3D).*

---

## 🐛 The bug that shaped this project

The first version let the LLM decide on its own when to search my documents. In demos it looked fine.

Then I tested it properly, comparing answers against what my files actually said. Casually worded but real questions (*"so what's your learning journey been like?"*) were treated as small talk: the agent skipped retrieval and answered confidently… and vaguely.

So I stopped leaving that decision to the model. A fast, rule-based **query classifier** (no API call) now runs first:

| Type of message | What happens |
|---|---|
| Greetings, chit-chat, questions about the chat itself, off-topic | No retrieval |
| Light personal questions (*"what's your name?"*) | Light retrieval, **3 chunks** |
| Real questions about me (*projects, skills, experience*) | **Forced** retrieval, **8 chunks** (up from 5) |

I later measured it with a 22-question [golden-set eval](eval/README.md), comparing against the old agent-decides design:
the bot now searches my files every time it should (**100%** vs **84%**), finds the right file more often (**93%** vs **87%**), answers in about half the time (**3.3 s** vs **6.8 s**) and gets **82%** vs **77%** of answers fully right. It **reduces** hallucinations; it doesn't eliminate them: the eval caught a false "yes, I've deployed on Kubernetes" in both designs. A "missing means no" prompt rule fixed it, and correct answers on questions my files can't answer rose from 50% to 75%. After also fixing two gaps in the knowledge base, the current version answers 100% of the answerable eval questions correctly (38/38).

---

## 🚀 Key Features

* **🕵️ Agentic workflow (ReAct-style tool calling).** The agent picks a tool for each question:
  * `search_my_files`: questions about me (resume, projects, notes, code)
  * `duckduckgo_search`: real-time or external questions
  * direct answer: general knowledge and chit-chat
* **🧭 Query classifier + forced retrieval.** For real questions, retrieval always happens before the LLM answers (see above).
* **🔁 Follow-up handling.** Short follow-ups like *"tell me more"* or *"list them"* carry almost no meaning on their own, so the retrieval query is enriched with the previous question before searching.
* **📂 Multi-format ingestion.** PDF, DOCX, CSV and text/code files (`.txt .md .py .sh .json .java`), split into overlapping chunks and embedded with OpenAI embeddings.
* **🎙️ Voice in, voice out.** Speech-to-text with OpenAI Whisper, replies spoken with edge-tts.
* **🧠 Conversation memory.** Chat history per session (`FileChatMessageHistory`), so it remembers what you just asked.
* **🛡️ Grounding prompts.** The system prompt tells the model to answer personal questions only from retrieved context, never from its own knowledge.

---

## 🛠️ Tech Stack

* **LLM:** GPT-4o-mini (OpenAI API) · **Embeddings:** OpenAI
* **Orchestration:** LangChain (tool-calling agent)
* **Vector store:** ChromaDB, in-memory (`EphemeralClient`), rebuilt from `assets/` at startup
* **Frontend & hosting:** Streamlit, deployed on Streamlit Community Cloud
* **Tools:** DuckDuckGo search, PyPDF, Docx2txt, CSV/Text loaders, Whisper, edge-tts

---

## 🏗️ How a question flows

1. **Input:** you type or speak a question.
2. **Classify:** the rule-based classifier decides: no retrieval, light retrieval (k=3) or forced retrieval (k=8).
3. **Retrieve:** for personal questions, ChromaDB returns the most relevant chunks from my documents (follow-ups are enriched first).
4. **Reason & act:** the agent answers from that context, or calls DuckDuckGo for external questions.
5. **Answer:** the reply is shown and, if voice is on, spoken back.

---

## ⚙️ Run it locally

1. **Clone the repository**
    ```bash
    git clone https://github.com/AratiSankaliya12/digital-twin-agentic-rag.git
    cd digital-twin-agentic-rag
    ```
2. **Create a virtual environment**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```
3. **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```
    `requirements.txt` is a full lock for Python 3.12 (what Streamlit Cloud uses), generated from the direct pins in `requirements.in` (see the comment at its top). Tested on 3.12, 3.13 and 3.14. For tests: `pip install -r requirements-dev.txt` then `python -m pytest`.
4. **Add your OpenAI API key** in a `.env` file in the root folder:
    ```env
    OPENAI_API_KEY=your_key_here
    ```
5. **Run the app**
    ```bash
    streamlit run 02_The_Interface/app.py
    ```

---

## 📂 Project Structure

The folders follow my learning journey, from first experiments to the deployed app.

```text
├── 00_The_Research_Lab/       # Phase 0: experiments (memory types, RAG variants)
├── 01_The_Pipeline/           # Phase 1: first RAG bot (fixed "ghost data" from deleted files)
├── 02_The_Interface/          # Phase 2: the Streamlit app that's deployed (app.py)
├── agent_module/              # The brain: classifier, retrieval, agent + tools, voice helpers
│   ├── agent.py
│   ├── voice_helper.py
│   └── audio_player.py
├── Challenges & Solutions/    # Bugs I hit and how I fixed them
├── assets/                    # The documents the twin learns from
└── config.py
```

---

## 🧩 Honest limitations

* **The vector store is in-memory.** On Streamlit Cloud the persistent ChromaDB store couldn't open its SQLite file, so the index is rebuilt from `assets/` on every start. Fine for a personal demo; for production I'd use a hosted or persistent vector DB.
* **The eval set is small.** 22 questions with a strict, lexical scorer ([eval/](eval/README.md)). Good enough to compare designs, not a benchmark.
* **The classifier is rule-based.** It's fast and free, but messages that don't match any rule fall back to default behaviour.

---

## 🚧 Challenges & Solutions

[Read the bugs I hit and how I fixed them →](https://github.com/AratiSankaliya12/digital-twin-agentic-rag/tree/main/Challenges%20%26%20Solutions)
