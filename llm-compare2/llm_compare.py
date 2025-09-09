# llm_compare.py
import os
from datetime import datetime
from difflib import unified_diff

from dotenv import load_dotenv
load_dotenv()

# OpenAI client (official)
from openai import OpenAI

# Anthropic client (official)
import anthropic

# Optional HF
from huggingface_hub import InferenceClient

# Text metrics
import textstat
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Config / keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
HF_API_TOKEN = os.getenv("HF_API_TOKEN", None)

openai_client = OpenAI(api_key=OPENAI_API_KEY)      # See OpenAI docs for modern usage. :contentReference[oaicite:10]{index=10}
anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)  # See Anthropic quickstart. :contentReference[oaicite:11]{index=11}

hf_client = None
if HF_API_TOKEN:
    hf_client = InferenceClient(token=HF_API_TOKEN)  # optional HF usage. :contentReference[oaicite:12]{index=12}

# --- Utilities ---
def simple_stats(text):
    words = text.split()
    sentences = max(1, text.count('.') + text.count('?') + text.count('!'))  # crude but fine for quick metric
    return {
        "chars": len(text),
        "words": len(words),
        "sentences": sentences,
        "avg_words_per_sentence": round(len(words)/sentences, 2),
        "flesch_reading_ease": round(textstat.flesch_reading_ease(text), 2),  # requires textstat. :contentReference[oaicite:13]{index=13}
    }

def cosine_sim(a, b):
    vec = TfidfVectorizer().fit_transform([a, b])
    return float(cosine_similarity(vec[0:1], vec[1:2])[0][0])

def unified_text_diff(a, b, a_name="openai", b_name="anthropic"):
    return "\n".join(unified_diff(
        a.splitlines(), b.splitlines(),
        fromfile=a_name, tofile=b_name, lineterm=""
    ))

# --- LLM calls ---
def query_openai(prompt, model="gpt-3.5-turbo", temperature=0.2):
    """
    Uses the official OpenAI Python client. Returns (text, meta).
    See OpenAI docs for chat/completions usage and models. :contentReference[oaicite:14]{index=14}
    """
    resp = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    text = resp.choices[0].message.content
    meta = {"usage": getattr(resp, "usage", None)}
    return text, meta

def query_anthropic(prompt, model="claude-2", max_tokens=800):
    """
    Uses the Anthropic Python client (messages API). :contentReference[oaicite:15]{index=15}
    """
    msg = anthropic_client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    # msg.content might be list of text blocks or a simple string depending on sdk version
    content = ""
    if hasattr(msg, "content"):
        # handle list-of-blocks form
        if isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, dict):
                    content += block.get("text", "")
                else:
                    # block could be a small object; attempt attr access
                    content += getattr(block, "text", str(block))
        else:
            content = str(msg.content)
    else:
        content = str(msg)
    meta = {"usage": getattr(msg, "usage", None)}
    return content, meta

def query_hf(prompt, model="gpt2"):
    """
    Optional: query Hugging Face Inference API via InferenceClient.
    See Hugging Face docs for the exact methods & model names. :contentReference[oaicite:16]{index=16}
    """
    if not hf_client:
        return None, None
    out = hf_client.text_generation(model=model, inputs=prompt, max_new_tokens=200)
    # output shape varies by model; attempt to extract generated text
    try:
        return out[0]["generated_text"], {"raw": out}
    except Exception:
        return str(out), {"raw": out}

# --- Main flow: prompt, query, compare, write markdown ---
def compare_and_report(prompt, fname=None):
    results = {}

    print("Querying OpenAI...")
    openai_text, openai_meta = query_openai(prompt)
    results["OpenAI"] = {"text": openai_text, "meta": openai_meta, "stats": simple_stats(openai_text)}

    print("Querying Anthropic...")
    anthropic_text, anthropic_meta = query_anthropic(prompt)
    results["Anthropic"] = {"text": anthropic_text, "meta": anthropic_meta, "stats": simple_stats(anthropic_text)}

    if hf_client:
        print("Querying HuggingFace (optional)...")
        hf_text, hf_meta = query_hf(prompt)
        if hf_text:
            results["HuggingFace"] = {"text": hf_text, "meta": hf_meta, "stats": simple_stats(hf_text)}

    # pairwise comparisons
    openai_vs_anthropic_cos = cosine_sim(openai_text, anthropic_text)
    diff = unified_text_diff(openai_text, anthropic_text, a_name="OpenAI", b_name="Anthropic")

    results["comparison"] = {
        "openai_vs_anthropic_cosine": round(openai_vs_anthropic_cos, 4),
        "diff_openai_anthropic": diff
    }

    # write markdown report
    if not fname:
        fname = f"llm_comparison_report_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.md"

    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"# LLM Comparison Report\nGenerated: {datetime.utcnow().isoformat()} UTC\n\n")
        f.write("## Prompt\n\n```\n" + prompt + "\n```\n\n")

        for k in ("OpenAI", "Anthropic", "HuggingFace"):
            if k in results:
                f.write(f"## {k}\n\n")
                f.write("### Response\n\n")
                f.write(results[k]["text"] + "\n\n")
                f.write("### Stats\n\n")
                for sk, sv in results[k]["stats"].items():
                    f.write(f"- {sk}: {sv}\n")
                f.write("\n")

        f.write("## Comparison (OpenAI vs Anthropic)\n\n")
        f.write(f"- Cosine similarity (TF-IDF): {results['comparison']['openai_vs_anthropic_cosine']}\n\n")
        f.write("### Unified diff\n\n```\n")
        f.write(results["comparison"]["diff_openai_anthropic"] + "\n```\n")

    print(f"Report written to {fname}")
    return fname, results

if __name__ == "__main__":
    prompt = "Explain quantum computing to a 10-year-old."
    compare_and_report(prompt)
