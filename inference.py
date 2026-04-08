"""
inference.py — Baseline inference script.

Reads HF_TOKEN from environment variables.
Uses the OpenAI-compatible client pointed at Hugging Face Inference API.
Evaluates the model on all three tasks and prints final scores.

Usage:
    export HF_TOKEN=hf_xxxxxxxxxxxx
    python inference.py
"""

import os
import json
import sys
from openai import OpenAI

# ── Import our environment ────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from env.environment import RealWorldTaskEnv
from env.models import Action

# ── Setup OpenAI-compatible client via HF ────
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise EnvironmentError("Please set the HF_TOKEN environment variable.")

client = OpenAI(
    base_url="https://api-inference.huggingface.co/v1",
    api_key=HF_TOKEN,
)

MODEL = "mistralai/Mistral-7B-Instruct-v0.3"  # Free HF model


# ── Agent prompt builder ──────────────────────
def build_prompt(task_id: str, observation_content) -> str:
    if task_id == "email_triage":
        emails_text = "\n".join(
            f"ID {e['id']}: Subject='{e['subject']}' | Body='{e['body']}'"
            for e in observation_content
        )
        return f"""You are an email assistant. Label each email as URGENT, NORMAL, or SPAM.

Emails:
{emails_text}

Reply ONLY with valid JSON like:
{{"labels": {{"1": "URGENT", "2": "NORMAL", "3": "SPAM", "4": "URGENT", "5": "URGENT"}}}}
"""

    elif task_id == "code_review":
        return f"""You are a code reviewer. Find all bugs in this Python code.

Code:
{observation_content}

Reply ONLY with valid JSON like:
{{"bugs": {{"4": "operator =+ should be +=", "5": "no empty list check", "6": "typo averge", "9": "crashes on empty list"}}}}
"""

    else:  # data_cleaning
        rows_text = "\n".join(str(r) for r in observation_content)
        return f"""You are a data quality engineer. Find all data issues in this dataset.

Rows:
{rows_text}

Possible categories: null_age, duplicate_rows, invalid_age, invalid_email, negative_salary, empty_name

Reply ONLY with valid JSON like:
{{"issues": {{"null_age": [2], "duplicate_rows": [1,3], "invalid_age": [4], "invalid_email": [4], "negative_salary": [5], "empty_name": [6]}}}}
"""


def call_model(prompt: str) -> str:
    """Call the HF model and return raw text."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [API Error] {e}")
        return "{}"


def parse_json_response(text: str) -> dict:
    """Safely parse JSON from model response."""
    try:
        # Strip markdown code fences if present
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception:
        return {}


# ── Task runners ──────────────────────────────

def run_email_triage() -> float:
    print("\n📧 Task 1: Email Triage (Easy)")
    env = RealWorldTaskEnv("email_triage")
    obs = env.reset()

    prompt   = build_prompt("email_triage", obs.content)
    raw      = call_model(prompt)
    parsed   = parse_json_response(raw)
    labels   = parsed.get("labels", {})

    # Send label actions
    for eid_str, label in labels.items():
        action = Action(action_type="label", parameters={"email_id": int(eid_str), "label": label})
        obs, reward, done, info = env.step(action)

    # Submit for final score
    action = Action(action_type="submit", parameters={})
    obs, reward, done, info = env.step(action)
    print(f"  Score: {reward.value:.4f} — {reward.reason}")
    return reward.value


def run_code_review() -> float:
    print("\n🔍 Task 2: Code Review (Medium)")
    env = RealWorldTaskEnv("code_review")
    obs = env.reset()

    prompt  = build_prompt("code_review", obs.content)
    raw     = call_model(prompt)
    parsed  = parse_json_response(raw)
    bugs    = parsed.get("bugs", {})

    for line_str, desc in bugs.items():
        action = Action(action_type="flag", parameters={"line": int(line_str), "description": desc})
        obs, reward, done, info = env.step(action)

    action = Action(action_type="submit", parameters={})
    obs, reward, done, info = env.step(action)
    print(f"  Score: {reward.value:.4f} — {reward.reason}")
    return reward.value


def run_data_cleaning() -> float:
    print("\n🧹 Task 3: Data Cleaning (Hard)")
    env = RealWorldTaskEnv("data_cleaning")
    obs = env.reset()

    prompt  = build_prompt("data_cleaning", obs.content)
    raw     = call_model(prompt)
    parsed  = parse_json_response(raw)
    issues  = parsed.get("issues", {})

    for category, row_ids in issues.items():
        action = Action(action_type="fix", parameters={"category": category, "row_ids": row_ids})
        obs, reward, done, info = env.step(action)

    action = Action(action_type="submit", parameters={})
    obs, reward, done, info = env.step(action)
    print(f"  Score: {reward.value:.4f} — {reward.reason}")
    return reward.value


# ── Main ──────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  OpenEnv Baseline Inference")
    print(f"  Model: {MODEL}")
    print("=" * 50)

    s1 = run_email_triage()
    s2 = run_code_review()
    s3 = run_data_cleaning()

    avg = round((s1 + s2 + s3) / 3, 4)
    print("\n" + "=" * 50)
    print(f"  Email Triage   : {s1:.4f}")
    print(f"  Code Review    : {s2:.4f}")
    print(f"  Data Cleaning  : {s3:.4f}")
    print(f"  AVERAGE SCORE  : {avg:.4f}")
    print("=" * 50)
