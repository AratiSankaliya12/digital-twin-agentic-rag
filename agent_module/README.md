# Phase 2: The Agentic Workflow

## What I Built
Transformed the linear pipeline into a **tool-calling agent with a ReAct-style loop** (reason → call a tool → read the result → answer). It uses OpenAI's native function calling run by LangChain's `AgentExecutor`, not the classic text-parsed ReAct format (`Thought:` / `Action:` / `Observation:`).

## Features
- **Dynamic Routing:** The AI decides whether to use `search_my_files` (RAG) or `duckduckgo_search` (Internet) based on the user query.
- **Tool Calling:** Implemented OpenAI Function Calling to trigger Python scripts from natural language.
