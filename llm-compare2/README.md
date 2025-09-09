# LLM Compare — Step-by-step (Beginner Friendly)

This tiny project compares responses from **OpenAI (GPT)** and **Anthropic (Claude)** using the **same prompt**, and saves a Markdown report. You can also optionally try a small **local Hugging Face** model.

---

## 0) Install Python

- Windows: install **Python 3.10+** from https://www.python.org/downloads/
  - During install, tick **"Add python.exe to PATH"**.
- macOS: use the official installer or `brew install python` if you use Homebrew.
- Verify in a terminal (PowerShell or macOS Terminal):
  ```bash
  python --version   # or: py --version  (Windows)
  ```

## 1) Create & activate a virtual environment

In a terminal, `cd` into this folder and run:

```bash
# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

Your prompt should now show `(venv)` at the beginning.

## 2) Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> Note: `transformers` is optional (used only if you enable the local HF model). If it asks for `torch`, you can skip the local model part.

## 3) Add your API keys

1. Copy `.env.template` to `.env`.
2. Open `.env` and paste your keys:
   ```ini
   OPENAI_API_KEY=sk-...
   ANTHROPIC_API_KEY=sk-ant-...
   ```

## 4) Run the comparison

Default prompt (kid-friendly quantum computing):

```bash
python compare_llms.py
```

Custom prompt:

```bash
python compare_llms.py --prompt "Summarize the plot of Alice in Wonderland"
```

Optional: also run a small **local Hugging Face** model (CPU ok, slower):

```bash
python compare_llms.py --run-hf-local true --hf-model gpt2
```

You’ll see console logs and a file like `llm_compare_report_YYYYMMDD_HHMMSS.md` created in this folder. Open it in any Markdown viewer (VS Code works great).

## 5) What’s inside the report?

- The **raw responses** from each model (in code blocks)
- Simple **metrics** (word count, sentence count, etc.)
- A **Quick comparison** section with basic observations

## 6) Troubleshooting

- `401` or auth errors → check your API keys in `.env`.
- Model not found → update `--openai-model` or `--anthropic-model` to one available on your account.
- `requests.exceptions.Timeout` → re-run (transient network).

## 7) Next steps (optional)

- Add more metrics: readability (Flesch), embedding similarity, fact checks.
- Try different prompts: technical vs kid-friendly, translation, etc.
- Save to CSV as well, or render a nicer HTML report.
- Wrap this script into a FastAPI microservice if you want a web UI.

---

### Quick references
- OpenAI API docs (models & responses): https://platform.openai.com/docs/
- Anthropic Messages API docs: https://docs.anthropic.com/en/api/messages
- Hugging Face transformers pipelines: https://huggingface.co/docs/transformers/main_classes/pipelines
