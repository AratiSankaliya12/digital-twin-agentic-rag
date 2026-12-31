# Golden-set eval

A small, explainable eval for the Digital Twin. It checks whether the bot searches my files when it should, whether the right file comes back, and whether the answer has the real facts without making things up.

```bash
python eval/run_eval.py --dry          # routing + retrieval only (embeddings, ~$0)
python eval/run_eval.py --repeats 2    # full run, both modes (~$0.02 with gpt-4o-mini)
python -m pytest tests/test_eval_scoring.py   # scorer unit tests, no API
```

## What's in it

[`golden_set.json`](golden_set.json) has 26 questions (22 in the first run, plus 2 for the honesty fix and 2 from a real test chat), written from `assets/` (not from the bot's answers):

| Kind | Count | Example |
|---|---|---|
| Substantive (projects, education) | 10 | "How do you prevent duplicate transfers in your bank project?" |
| Casual personal | 3 | "Where are you from?" |
| Vague follow-up (with a previous turn) | 2 | "tell me more" after a bank-project question |
| No retrieval needed | 3 | "hii", "What is the capital of Japan?" |
| Not answerable from my files | 4 | "What salary are you expecting?", "Have you deployed on Kubernetes?" |

## How it's scored (no LLM judge)

The rules live in [`scoring.py`](scoring.py):

- **Fact present:** any accepted spelling appears in the answer (case-insensitive). An answer is **correct** only if *all* its key facts are present and it contains no known-wrong claim (for example, CGPA 9.57).
- **Unanswerable questions:** correct only if the answer abstains ("not sure", "don't know", "haven't"…).
- **Retrieval rate:** on questions that need my files, did the bot search them at all?
- **Hit-rate@k:** did at least one retrieved chunk come from the expected file?

It is strict on purpose. Every point can be checked by reading the answer.

## Two modes compared

- **forced:** the app as deployed. A rule-based classifier decides retrieval in code (k=8 substantive, k=3 casual, none for small talk).
- **agent_only:** the earlier design. The bare agent, where the LLM alone decides whether to call `search_my_files` (k=5). Selected with `create_agent_system(vs, forced_retrieval=False)`.

## Results: 31 Dec 2026, 22 questions × 2 runs per mode, gpt-4o-mini (temperature 0.7)

| Metric | agent_only (before) | forced (now) |
|---|---|---|
| Searched my files when needed | 84% (32/38) | **100%** (38/38) |
| Right file retrieved (hit-rate@k) | 87% (26/30) | **93%** (28/30) |
| Answers correct, all questions | 77% (34/44) | **82%** (36/44) |
| Correct on answerable questions | 89% (32/36) | 89% (32/36) |
| Correct on unanswerable questions | 25% (2/8) | 50% (4/8) |
| Crashes (DuckDuckGo timeout) | 1 | 0 |
| Avg latency per answer | 6.8 s | **3.3 s** |
| Avg LLM cost per answer | $0.00028 | $0.00019 |

The routing classifier alone was correct on 91% (20/22) of questions. The whole run cost about **$0.02**.

### What this actually shows

- **The main win is reliability and speed, not accuracy on easy questions.** Forced retrieval searched every time it should have. It was about twice as fast because it skips the extra tool-calling round trip. On answerable questions both modes scored the same (89%).
- **Where the agent alone failed:**
  - It skipped the search for "Why do you use a ledger…?" and gave generic personal-finance advice.
  - For "Does the voice feature work?" it searched **the web** instead of my files. It then claimed the voice feature works and mentioned a Gemini app. On the next run the web search timed out and the call crashed.
  - For "How many daily active users…?" it answered with web statistics about digital twins in general.
- **Still failing with forced retrieval (first run; Kubernetes is now fixed, see below):**
  - **"Have you deployed on Kubernetes in production?" → "Yeah, I've deployed on Kubernetes…" in both modes.** This is a false claim: I haven't. The persona prompt pushes the model to sound confident and in-character, and retrieved deployment chunks get misread as a yes.
  - "What's your nickname?" → "I don't really have a nickname." The only file with it (`profile.json`) isn't in the top 3 chunks, so the k=3 casual retrieval misses it.
  - "Where are you from?" → "India" (the files say Surat).
  - Routing: "thanks a lot!" and "What is the capital of Japan?" are sent to retrieval. Harmless here, but they waste a search.
- **Scorer caveat:** the salary question counts as wrong in both modes. The answer politely deflects without inventing a number, which is acceptable, but it doesn't match the strict "abstain" rule. The numbers above keep the strict rule.

### After the honesty fix (same day, forced mode, 2 runs)

The eval caught the false Kubernetes "yes", so I fixed the prompt:
- a "missing means no" rule: if my files don't say I did something, say I haven't;
- an honest persona: it speaks as me but admits it's my AI twin, and no longer says "Not an AI";
- web results labelled as untrusted, and a web-search failure returns a short message instead of crashing.

| Metric (original 22 questions) | before fix | after fix |
|---|---|---|
| Answers correct | 82% (36/44) | **86%** (38/44) |
| Correct on unanswerable questions | 50% (4/8) | **75%** (6/8) |
| "Have you deployed on Kubernetes in production?" | "Yeah, I've deployed…" | **"No, I haven't…"** (2/2) |

I added two questions for the fix itself. "Are you an AI?" → "Yes, I'm Arati's AI twin…" (2/2). "Have you used AWS?" → "No, I haven't used AWS." (2/2). With them, the total is 88% (42/48). The run cost $0.013.

Still failing: the nickname (k=3 misses `profile.json`), "where are you from" (says India, not Surat), and the salary deflection under the strict scorer.

### After the knowledge-base fix (same day, forced mode, 2 runs)

The nickname and hometown were only in `profile.json`, a tiny JSON file whose chunk never ranked in the top 3. I added both facts to `hr_qa_knowledge_base.txt` in the same Q&A style the retriever already matches well, and added that file as an expected source for C1 and C2.

| Forced mode, 24 questions | after honesty fix | after KB fix |
|---|---|---|
| Answers correct | 88% (42/48) | **96%** (46/48) |
| Correct on answerable questions | 89% (34/38) | **100%** (38/38) |
| Right file retrieved (hit-rate@k) | 93% (14/15) | **100%** (15/15) |

The only remaining "wrong" answers are the salary question: a polite deflection with no invented number, which the strict scorer counts as wrong. Routing is still 88% (21/24), because "thanks a lot!", "capital of Japan" and "Are you an AI?" trigger a search they don't need. That's harmless but wasted, and it's the next classifier fix.

### After updating the knowledge base with the December work (forced mode, 26 questions × 2 runs)

The bot used to answer "How accurate is it?" with "I haven't quantified it". That was true before this eval existed, because the knowledge base still described evaluation as future work. I added Q&A about the December fixes and these results, plus two new golden questions taken word for word from a real test chat: R1 ("new changes") and R2 ("how accurate… what percentage?"). R2 treats "haven't quantified" as a known-wrong claim.

Results: **92% (48/52)** of answers correct, **100% (42/42)** on answerable questions, hit-rate 100%, 2.9 s average answer time, run cost $0.014. Both new questions were correct in both runs. The 4 failures are the salary deflection (2) and the favourite-movie question (2). The movie answer ("I don't really have a favorite movie mentioned in my files") is honest, but it isn't on the scorer's abstain list. I left the scorer unchanged rather than adjusting it after seeing the results.

### After the classifier fix (forced mode, 26 questions × 2 runs)

The rule-based classifier had three kinds of bugs:
- **Substring matching.** "rag" matched inside "storage" and "average", and "build" matched "the tallest building".
- **Order of the rules.** The off-topic word "match" beat "my project".
- **Missing rules** for "thanks a lot", "Are you an AI?" and general-knowledge questions.

Keywords now match whole words only. Everyday words (build, learn, skills…) only count when the question also says you/your/Arati. Off-topic words lose to personal questions. A wh-question with no personal reference and nothing pointing back at the conversation ("it", "that") skips retrieval. `tests/test_classifier.py` has 40 cases, 12 of which failed before the fix.

| | before | after |
|---|---|---|
| Routing correct | 88% (23/26) | **100%** (26/26) |
| Answers correct | 92% (48/52) | **94%** (49/52) |
| Correct on answerable questions | 100% (42/42) | 100% (42/42) |
| Avg latency | 2.9 s | 3.6 s |

Latency did not improve, even though three question types no longer search. With 2 runs at temperature 0.7, a 0.7 s difference is within normal API variation, so I don't claim a speed-up.

### Limits of this eval

22 questions is small, and temperature 0.7 means answers vary between runs. Treat differences of one or two answers as noise. The fact match is lexical: a correct answer phrased with different words can be marked wrong, which is why every failure above was also read by hand.
