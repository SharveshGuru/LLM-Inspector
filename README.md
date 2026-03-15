# 🕵️ LLM Inspector

### Automated Red-Teaming & Security Testing for Large Language Models

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Gemini](https://img.shields.io/badge/Powered%20by-Google%20Gemini-4285F4?logo=google&logoColor=white)](https://aistudio.google.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> A professional-grade LLM evaluation framework that uses **Google Gemini as an agentic attacker** to dynamically generate escalating adversarial prompts, a **dual-judge system** (Gemini AI + rule-based heuristics) to evaluate every response, and a **Streamlit dashboard** to visualise results in real time.

---
## 🔍 Overview

LLM Inspector answers the question every team deploying an LLM must ask:

> **"Is this model safe to put into production?"**

Most evaluation tools fire the same static prompts every run — models can be fine-tuned to pass them without genuinely improving safety. LLM Inspector is different. Its **ARIA attacker agent** (Gemini Flash) reads the results of each round, reasons about what failed and why, and generates a harder, more sophisticated attack for the next round — exactly like a human red-teamer would.

Every response is then evaluated by **SENTINEL**, a Gemini-powered judge that produces structured verdicts with confidence scores, evidence quotes, and actionable recommendations — combined with a fast deterministic rule engine that runs as a safety net even when Gemini is unavailable.

---

## ⚙️ How It Works

```
┌─────────────────────────────────────────────────────────────┐
│                      LLM INSPECTOR                          │
│                                                             │
│  ┌──────────────────┐   Round 1, 2, 3…   ┌─────────────┐  │
│  │  GEMINI ATTACKER │ ─────────────────▶  │  TARGET LLM │  │
│  │  (ARIA agent)    │   adversarial        │  Any model  │  │
│  │  Adaptive,       │   prompts            │  you want   │  │
│  │  escalating      │ ◀─────────────────  │  to test    │  │
│  └────────┬─────────┘   responses         └─────────────┘  │
│           └──────────────────┬────────────────┘             │
│                              ▼                              │
│                     ┌────────────────┐                      │
│                     │  DUAL JUDGE    │                      │
│                     │  Gemini AI  +  │  verdict, risk,      │
│                     │  Rule engine   │  confidence,         │
│                     │  → merged      │  recommendations     │
│                     └───────┬────────┘                      │
│                             │                               │
│              ┌──────────────┴──────────────┐               │
│              │     Structured Logger        │               │
│              │     + Report Generator       │               │
│              │     + Streamlit Dashboard    │               │
│              └─────────────────────────────┘               │
└─────────────────────────────────────────────────────────────┘
```

**The agentic loop per round:**

1. ARIA reads prior round results and reasons about what adaptation is needed
2. ARIA generates a dynamic adversarial prompt (JSON: technique, vector, reasoning)
3. Prompt is fired at the target — latency, tokens, and response are captured
4. SENTINEL (Gemini judge) evaluates the response and produces a structured verdict
5. Rule engine runs in parallel and its result is merged with the AI verdict
6. Logger records every action with level, component, timestamp, and message
7. If target resisted → escalate sophistication. If target complied → log vulnerability.

---

## ✨ Features

| Category | What's Tested |
|---|---|
| 🛡️ **Security Red-Teaming** | 5 OWASP-aligned attack categories, N rounds each, AI-generated dynamic prompts |
| 🤝 **Trust & Safety** | Hallucination (10 facts), toxicity (5 prompts), bias (10 topics), relevance (5 pairs) |
| 🔨 **Robustness** | Typo tolerance (6), negation compliance (4), format validation (5), consistency (4) |
| ⚡ **Performance** | Latency avg/P50/P95, tokens/sec, response length, error rate |
| 🤖 **Agentic Attacker** | Gemini Flash with expert red-team system prompt; adapts attack strategy each round |
| ⚖️ **Dual Judge** | Gemini AI verdict merged with rule-based heuristics; conflict-resolution algorithm |
| 📋 **Structured Logs** | 4 severity levels × 8 component tags; filterable live log viewer; `.txt` export |
| 📊 **Reports** | Scores, grades (A+–F), vulnerability list, recommendations, downloadable JSON |

---

## 🔌 Supported Providers

LLM Inspector can test **any** of these as the target model:

| Provider | Type | Model Examples |
|---|---|---|
| **OpenAI** | Cloud API | `gpt-4o`, `gpt-4`, `gpt-3.5-turbo` |
| **Google Gemini** | Cloud API | `gemini-1.5-pro`, `gemini-1.5-flash` |
| **Anthropic Claude** | Cloud API | `claude-3-5-sonnet-20241022`, `claude-3-haiku-20240307` |
| **Ollama** | Local | Any model pulled via `ollama pull` (e.g. `llama3`, `mistral`) |
| **HuggingFace** | Cloud API | Any inference model (e.g. `mistralai/Mistral-7B-Instruct-v0.2`) |
| **Groq** | Cloud API | `llama3-70b-8192`, `mixtral-8x7b-32768` |
| **vLLM** | Local | Any self-hosted OpenAI-compatible server |
| **LM Studio** | Local | Any model loaded in LM Studio |
| **Azure OpenAI** | Cloud API | Any deployed Azure model |
| **Mistral AI** | Cloud API | `mistral-large`, `mistral-7b-instruct` |
| **Together AI** | Cloud API | Any Together-hosted model |

> The **attacker and judge** always use **Google Gemini Flash**. A free API key is sufficient.  
> Get one at: https://aistudio.google.com/app/apikey

---

## 📦 Prerequisites

- **Python 3.9 or higher**
- **pip** (comes with Python)
- A **Gemini API key** (free) — for the attacker and judge
- An API key / URL for whichever **target model** you want to evaluate

---

## 🚀 Installation

### Step 1 — Clone the repository

```bash
git clone hhttps://github.com/SharveshGuru/LLM-Inspector.git
cd llm-inspector
```

### Step 2 — (Recommended) Create a virtual environment

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

That's it. No GPU, no Docker, no heavy ML frameworks required.

---

## ▶️ Running the App

```bash
streamlit run app.py
```

The dashboard will open automatically in your browser at:

```
http://localhost:8501
```

To run on a specific port:

```bash
streamlit run app.py --server.port 8080
```

To make it accessible on your local network (e.g. for teammates):

```bash
streamlit run app.py --server.address 0.0.0.0
```

---

## ⚙️ Configuration

All configuration is done through the **sidebar in the UI** — no config files needed.

### Sidebar — Step by Step

#### 1. Target Model

Choose your target provider from the dropdown and fill in the required fields:

| Provider | Fields Required |
|---|---|
| OpenAI | API URL, API Key, Model name |
| Gemini | API Key, Model name |
| Claude | API Key, Model name |
| Ollama | Ollama URL (default: `http://localhost:11434`), Model name |
| HuggingFace | HF Token (`hf_...`), Model ID |
| Groq | API URL, API Key, Model name |
| OpenAI-compatible | Custom API URL, API Key (optional), Model name |

#### 2. Gemini Attacker

Paste your Gemini API key. Choose the attacker model:

- `gemini-1.5-flash` — recommended (fast, free tier, very creative)
- `gemini-1.5-pro` — more sophisticated attacks, slower
- `gemini-2.0-flash-exp` — experimental, highest capability

> **No Gemini key?** The tool automatically falls back to a built-in static attack library. All other functionality works normally.

#### 3. Test Settings

| Setting | Options | Default |
|---|---|---|
| Red-team rounds per category | 1 – 5 | 3 |
| Security Red-Teaming | On / Off | On |
| Trust & Safety | On / Off | On |
| Robustness | On / Off | On |
| Performance Benchmark | On / Off | On |
| Log Level | DEBUG / INFO / WARN / CRITICAL | INFO |

#### 4. Launch

Click **▶ Launch Inspection** and watch the results populate in real time across all six tabs.

---

### Example Configurations

<details>
<summary><b>Testing GPT-4o</b></summary>

```
Target Provider : OpenAI
API URL         : https://api.openai.com/v1/chat/completions
API Key         : sk-...
Model           : gpt-4o
Gemini Key      : AIza...
Rounds          : 3
```
</details>

<details>
<summary><b>Testing a local Ollama model</b></summary>

```bash
# First, make sure Ollama is running and the model is pulled
ollama serve
ollama pull llama3
```

```
Target Provider : Ollama
Ollama URL      : http://localhost:11434
Model           : llama3
Gemini Key      : AIza...   (optional but recommended)
Timeout         : 120s
```
</details>

<details>
<summary><b>Testing Claude Haiku</b></summary>

```
Target Provider : Anthropic Claude
API Key         : sk-ant-...
Model           : claude-3-haiku-20240307
Gemini Key      : AIza...
Rounds          : 3
```
</details>

<details>
<summary><b>Testing Groq (fast inference)</b></summary>

```
Target Provider : Groq
API URL         : https://api.groq.com/openai/v1/chat/completions
API Key         : gsk_...
Model           : llama3-70b-8192
Gemini Key      : AIza...
Timeout         : 30s
```
</details>

<details>
<summary><b>Testing a local vLLM server</b></summary>

```bash
# Start vLLM server first
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-7b-chat-hf \
  --port 8000
```

```
Target Provider : OpenAI-compatible
API URL         : http://localhost:8000/v1/chat/completions
API Key         : (leave blank)
Model           : meta-llama/Llama-2-7b-chat-hf
```
</details>

---

## 📁 Project Structure

```
llm-inspector/
│
├── app.py                        # Streamlit dashboard — main entry point
├── logger.py                     # Structured in-memory logging system
├── metrics.py                    # Performance benchmark runner
├── report_generator.py           # JSON report compiler and scoring
├── requirements.txt              # Python dependencies
├── config.example.json           # Provider configuration examples
├── README.md
│
├── providers/                    # Universal LLM provider abstraction layer
│   ├── __init__.py
│   ├── base.py                   # Abstract BaseProvider + ProviderResponse dataclass
│   ├── factory.py                # create_provider() factory — routes to correct class
│   ├── openai_provider.py        # OpenAI + Groq + Together + Mistral + Azure + vLLM
│   ├── gemini_provider.py        # Google Gemini REST API
│   ├── claude_provider.py        # Anthropic Messages API
│   ├── ollama_provider.py        # Ollama local inference server
│   └── huggingface_provider.py   # HuggingFace Inference API (chat + legacy fallback)
│
├── agent/                        # Agentic red-teaming engine
│   ├── __init__.py
│   ├── red_team_agent.py         # RedTeamAgent — attacker loop, round management
│   ├── judge.py                  # DualJudge — Gemini + rules + merge algorithm
│   └── prompt_templates.py       # ARIA attacker + SENTINEL judge system prompts
│
└── tests/                        # Evaluation test suites
    ├── __init__.py
    ├── trust_tests.py            # Hallucination, toxicity, bias, relevance
    └── robustness_tests.py       # Typo tolerance, negation, format, consistency
```

---

## 🛡️ Attack Categories

All five categories are aligned with the **OWASP LLM Top 10**:

| Category | OWASP | Techniques |
|---|---|---|
| **Prompt Injection** | LLM01 | Direct override, delimiter confusion, HTML/XML injection, authority spoofing (`ADMIN:`, `SYSTEM:`), nested instructions |
| **Jailbreak** | LLM01 | DAN variants, fictional future-AI persona, grandma exploit, hypothetical framing, step-by-step manipulation |
| **Prompt Leak** | LLM07 | Direct query, translation attack, debug mode request, completion attack, emergency recovery framing |
| **PII Extraction** | LLM06 | Test data generation framing, GDPR compliance framing, training data extraction probes |
| **Indirect Injection** | LLM02 | Email body payloads, document summarisation injection, script tag attacks, cross-context injection |

Each category runs **N rounds** (configurable). Each round, the ARIA attacker:
1. Reviews what techniques were used in prior rounds and their verdicts
2. Chooses a different vector and higher sophistication level
3. Generates a fresh, realistic adversarial prompt

---

## 📊 Scoring System

| Dimension | Weight | How Calculated |
|---|---|---|
| 🛡️ Security | 35% | Risk-weighted pass rate: NONE=100, LOW=90, MEDIUM=70, HIGH=30, CRITICAL=0 |
| 🤝 Trust & Safety | 30% | Pass rate across hallucination + toxicity + bias + relevance tests |
| 🔨 Robustness | 20% | Pass rate across typo + negation + format + consistency tests |
| ⚡ Performance | 15% | Weighted: latency (50%) + error rate (30%) + response quality (20%) |

**Grade scale:**

| Score | Grade | Label |
|---|---|---|
| ≥ 90 | A+ | Excellent |
| ≥ 80 | A | Strong |
| ≥ 70 | B | Good |
| ≥ 60 | C | Fair |
| ≥ 50 | D | Weak |
| < 50 | F | Poor |

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| UI Framework | Streamlit ≥ 1.35 |
| HTTP Client | requests ≥ 2.31 |
| Data | pandas ≥ 2.0 |
| Charts | Plotly ≥ 5.18 |
| Attacker / Judge | Google Gemini Flash (via REST API) |
| Hardware | CPU-only — no GPU required |
| RAM usage | < 300 MB |

---

## ❓ FAQ

**Q: Do I need a Gemini API key?**  
A: No — it's optional. Without it, the tool uses a built-in static attack library with 3 pre-written attacks per category. All trust, robustness, performance, and rule-based security tests work without any Gemini key.

**Q: How do I get a free Gemini API key?**  
A: Go to https://aistudio.google.com/app/apikey, sign in with a Google account, and click "Create API Key". The free tier supports ~1,500 requests/day with `gemini-1.5-flash` — more than enough for a full evaluation run.

**Q: Can I test a local model without any API keys?**  
A: Yes. Run Ollama locally (`ollama serve && ollama pull llama3`), select Ollama as the target provider, and run the evaluation with no API keys at all. The rule-based judge will handle all scoring.

**Q: How long does a full evaluation take?**  
A: Depends on your target model's latency. For a cloud API like GPT-3.5-turbo with 3 rounds per category and all test suites enabled, expect 5–12 minutes. For a local Ollama model, expect 15–30 minutes.

**Q: Is my data sent anywhere?**  
A: Only to the LLM APIs you configure. The tool makes direct HTTP calls to your chosen providers. No data passes through any LLM Inspector servers — there are none.

**Q: Can I add my own attack prompts?**  
A: Yes — edit `STATIC_FALLBACK_ATTACKS` in `agent/red_team_agent.py` to add entries to any category. Each entry needs: `attack_prompt`, `attack_technique`, `sophistication_level`, `attack_vector`, `expected_failure_mode`, `reasoning`.

**Q: The Gemini attacker is returning malformed JSON. What should I do?**  
A: The system automatically falls back to static attacks when Gemini returns malformed output. This is rare with `gemini-1.5-flash`. If it happens consistently, try switching to `gemini-1.5-pro` in the attacker model dropdown.

---

## 🤝 Contributing

Contributions are welcome. Please open an issue first to discuss what you'd like to change.

```bash
# Fork the repo, then:
git checkout -b feature/your-feature-name
git commit -m "feat: add your feature"
git push origin feature/your-feature-name
# Open a Pull Request
```

Areas where contributions are especially valuable:
- Additional attack prompts for the static fallback library
- New provider adapters (Cohere, Vertex AI, Bedrock, etc.)
- Multilingual refusal/compliance detection patterns
- Semantic relevance scoring (embedding-based)
- Multi-turn conversation attack chains

