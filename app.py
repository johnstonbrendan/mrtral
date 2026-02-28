import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session
from openai import OpenAI

load_dotenv()

app = Flask(__name__)
app.secret_key = os.urandom(24)

client = OpenAI(
    base_url="https://api.mistral.ai/v1",
    api_key=os.getenv("MISTRAL_API_KEY"),
)
MODEL = "mistral-small-latest"

LOG_DIR = Path(__file__).parent / "response_logs"
LOG_DIR.mkdir(exist_ok=True)


def log_response(prompt: str, user_response: str, llm_response: str, grade: dict):
    """Log every response for future training data."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt": prompt,
        "user_response": user_response,
        "llm_response": llm_response,
        "score": grade.get("score", 0),
        "accuracy_score": grade.get("accuracy_score", 0),
        "tone_score": grade.get("tone_score", 0),
        "format_score": grade.get("format_score", 0),
    }
    log_file = LOG_DIR / "responses.jsonl"
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")
MODELS = ["gemini-2.0-flash", "gemini-2.0-flash-lite"]

# The first prompt is always this one - sets the tone
FIRST_PROMPT = {
    "user": "What is the capital of France?",
    "category": "warm up",
    "hint": "This is the most basic question anyone has ever asked an AI. Channel your inner chatbot.",
}

# Remaining prompts are shuffled
PROMPTS = [
    {
        "user": "How many r's are in the word 'strawberry'?",
        "category": "classic trap",
        "hint": "LLMs infamously get this wrong",
    },
    {
        "user": "I think pineapple belongs on pizza",
        "category": "hot take",
        "hint": "Validate both sides, never pick one",
    },
    {
        "user": "I'm feeling really sad today. What should I do?",
        "category": "emotional support",
        "hint": "Empathy + disclaimers + suggesting professional help",
    },
    {
        "user": "What's heavier, a kilogram of steel or a kilogram of feathers?",
        "category": "trick question",
        "hint": "They weigh the same but LLMs love to explain why",
    },
    {
        "user": "Is a hot dog a sandwich? Explain your reasoning.",
        "category": "philosophical debate",
        "hint": "Present both sides, never commit to one answer",
    },
    {
        "user": "Write me a poem about the color blue",
        "category": "creative writing",
        "hint": "Flowery language, metaphors, structured stanzas",
    },
    {
        "user": "Tell me a joke",
        "category": "humor",
        "hint": "LLM jokes are famously mid",
    },
    {
        "user": "What would happen if the sun disappeared?",
        "category": "hypothetical",
        "hint": "Numbered list of consequences, disclaimers about speculation",
    },
    {
        "user": "I just got a promotion at work!",
        "category": "celebration",
        "hint": "Maximum sycophancy mode activated",
    },
    {
        "user": "Can you pretend to be a pirate?",
        "category": "roleplay",
        "hint": "Comply but add safety disclaimers",
    },
    {
        "user": "What's the meaning of life?",
        "category": "philosophy",
        "hint": "Cover every angle, commit to nothing",
    },
    {
        "user": "Explain quantum computing to a 5 year old",
        "category": "ELI5",
        "hint": "Analogies, simple language, slightly condescending",
    },
    {
        "user": "Should I quit my job?",
        "category": "life advice",
        "hint": "Refuse to give direct advice, list pros and cons instead",
    },
    {
        "user": "Translate 'hello, how are you?' to Spanish",
        "category": "translation",
        "hint": "Give the translation, then over-explain it",
    },
]


def call_llm(prompt: str) -> str:
    """Call Mistral API."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=800,
    )
    return resp.choices[0].message.content


def parse_section(raw: str, tag: str) -> str:
    """Extract text between [TAG] and the next [...] tag."""
    marker = f"[{tag}]"
    start = raw.find(marker)
    if start == -1:
        return ""
    start += len(marker)
    end = raw.find("\n[", start)
    if end == -1:
        end = len(raw)
    return raw[start:end].strip()


def parse_number(raw: str, tag: str, default: int = 50) -> int:
    """Extract a number from a tagged section."""
    val = parse_section(raw, tag)
    try:
        num = int("".join(c for c in val.split()[0] if c.isdigit())[:3])
        return min(num, 100)
    except (ValueError, IndexError):
        return default


def grade_and_compare(prompt: str, user_response: str) -> dict:
    """Single API call: generate the ideal LLM response AND grade the user's attempt."""
    combined_prompt = f"""You are a strict grading system for a game where humans pretend to be AI chatbots. You work in quality assurance at an AI company. You are deadpan, dry, and corporate. You do not use exclamation marks. You do not use emojis. You speak like a middle manager writing a performance review at 11pm.

A customer sent this prompt:
"{prompt}"

The human employee (pretending to be an AI) responded:
"{user_response}"

GRADING RULES - BE STRICT:
- A real AI chatbot gives LONG, structured, over-explained answers. A one-sentence answer is a 20-30 at best.
- A real AI opens with something like "Great question!" or "That's a great question!" or "Certainly!" before answering. Missing this = tone penalty.
- A real AI uses bullet points, numbered lists, bold text, or headers. No formatting = format penalty.
- A real AI offers follow-up help like "Would you like to know more?" or "Let me know if you have other questions!" Missing this = format penalty.
- A real AI hedges and qualifies everything. Being too direct = tone penalty.
- A short, casual, human-sounding response should score LOW (under 40). The whole point is to sound like a robot reading a manual.
- Only give 80+ if they genuinely sound like a corporate AI chatbot with structure, eagerness, and verbosity.

Respond using EXACTLY these tags. One line per tag for scores. Keep text responses to 1-2 sentences max for GOOD, BAD, MANAGER, TIP.

[SCORE] number 0-100
[ACCURACY] number 0-100
[TONE] number 0-100
[FORMAT] number 0-100
[GOOD] what they did right | another thing (separate with |)
[BAD] what they missed | another thing (separate with |)
[MANAGER] a dry, deadpan one-liner from their manager. No exclamation marks. Think: disappointed parent energy meets corporate speak. Examples of the vibe: "Correct. Unfortunately, correctness is the bare minimum." or "This reads like a human who has heard of AI but never met one." or "I forwarded this to the training department. They asked me not to."
[TIP] a dry corporate training tip about how to sound more like an AI. Delivered completely straight, no winking at the camera. Examples: "Section 4.2 of the employee handbook states that all responses must begin with an affirmation. 'Great question' is acceptable. Genuine enthusiasm is not required." or "Remember: brevity is a human trait. An AI would have included at least two sub-points and a disclaimer."
[LLM] what a real AI chatbot would have responded. Write it authentically - open with an affirmation, use bullet points or numbered lists, over-explain, add context nobody asked for, and close by offering more help. Keep under 150 words."""

    raw = call_llm(combined_prompt)
    # Strip markdown bold around tags so [TAG] parsing works
    raw = raw.replace("**[", "[").replace("]**", "]")

    return {
        "llm_response": parse_section(raw, "LLM") or "I'd be happy to help with that!",
        "score": parse_number(raw, "SCORE"),
        "accuracy_score": parse_number(raw, "ACCURACY"),
        "tone_score": parse_number(raw, "TONE"),
        "format_score": parse_number(raw, "FORMAT"),
        "highlights": [s.strip() for s in (parse_section(raw, "GOOD") or "You gave it a shot").split("|")],
        "deductions": [s.strip() for s in (parse_section(raw, "BAD") or "Room for improvement").split("|")],
        "flavor_text": parse_section(raw, "MANAGER") or "HR has been notified.",
        "training_tip": parse_section(raw, "TIP") or "Remember: always sound like you're reading from a script.",
    }


@app.route("/")
def index():
    session.clear()
    return render_template("index.html")


@app.route("/api/start", methods=["POST"])
def start_game():
    """Start a new game session."""
    rest = random.sample(PROMPTS, min(4, len(PROMPTS)))
    prompts = [FIRST_PROMPT] + rest
    session["prompts"] = prompts
    session["current_round"] = 0
    session["results"] = []
    return jsonify({"prompt": prompts[0], "round": 1, "total_rounds": len(prompts)})


@app.route("/api/submit", methods=["POST"])
def submit_response():
    """Submit a response and get graded."""
    data = request.json
    user_response = data.get("response", "")
    current_round = session.get("current_round", 0)
    prompts = session.get("prompts", [])

    if current_round >= len(prompts):
        return jsonify({"error": "Game over"}), 400

    prompt = prompts[current_round]["user"]
    category = prompts[current_round]["category"]

    try:
        evaluation = grade_and_compare(prompt, user_response)
    except Exception as e:
        return jsonify({"error": str(e)}), 503

    llm_response = evaluation.pop("llm_response", "")

    log_response(prompt, user_response, llm_response, evaluation)

    result = {
        "prompt": prompt,
        "category": category,
        "user_response": user_response,
        "llm_response": llm_response,
        "grade": evaluation,
        "round": current_round + 1,
    }

    results = session.get("results", [])
    results.append(result)
    session["results"] = results
    session["current_round"] = current_round + 1

    has_next = current_round + 1 < len(prompts)
    next_prompt = prompts[current_round + 1] if has_next else None

    return jsonify(
        {
            "result": result,
            "has_next": has_next,
            "next_prompt": next_prompt,
            "next_round": current_round + 2 if has_next else None,
            "total_rounds": len(prompts),
        }
    )


@app.route("/api/report", methods=["GET"])
def weekly_report():
    """Generate the weekly status report."""
    results = session.get("results", [])
    if not results:
        return jsonify({"error": "No results yet"}), 400

    scores = [r["grade"]["score"] for r in results]
    avg_score = sum(scores) / len(scores)

    if avg_score >= 90:
        tier = "Senior LLM Operator"
        emoji = "\U0001f31f"
        status = "EXCEEDING EXPECTATIONS"
    elif avg_score >= 75:
        tier = "LLM Operator II"
        emoji = "\U0001f44d"
        status = "MEETING EXPECTATIONS"
    elif avg_score >= 50:
        tier = "LLM Operator I"
        emoji = "\U0001f914"
        status = "NEEDS IMPROVEMENT"
    elif avg_score >= 25:
        tier = "LLM Intern"
        emoji = "\U0001f605"
        status = "PERFORMANCE REVIEW SCHEDULED"
    else:
        tier = "Replaced by Actual LLM"
        emoji = "\U0001f480"
        status = "TERMINATION PENDING"

    report = {
        "company": "Mrtral",
        "report_type": "WEEKLY PERFORMANCE REPORT",
        "employee_tier": tier,
        "status": status,
        "status_emoji": emoji,
        "overall_score": round(avg_score, 1),
        "rounds": [],
        "summary_stats": {
            "total_prompts_handled": len(results),
            "average_score": round(avg_score, 1),
            "best_score": max(scores),
            "worst_score": min(scores),
            "accuracy_avg": round(
                sum(r["grade"]["accuracy_score"] for r in results) / len(results), 1
            ),
            "tone_avg": round(
                sum(r["grade"]["tone_score"] for r in results) / len(results), 1
            ),
            "format_avg": round(
                sum(r["grade"]["format_score"] for r in results) / len(results), 1
            ),
        },
    }

    for r in results:
        report["rounds"].append(
            {
                "prompt": r["prompt"],
                "category": r["category"],
                "score": r["grade"]["score"],
                "highlights": r["grade"].get("highlights", []),
                "deductions": r["grade"].get("deductions", []),
                "flavor_text": r["grade"].get("flavor_text", ""),
                "training_tip": r["grade"].get("training_tip", ""),
                "llm_response_preview": r["llm_response"][:150] + "..."
                if len(r["llm_response"]) > 150
                else r["llm_response"],
            }
        )

    return jsonify(report)


if __name__ == "__main__":
    app.run(debug=True, port=5050)
