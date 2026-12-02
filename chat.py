"""Qurre AI: safety check + small reference notes + OpenRouter call."""
import os
import re

import httpx
from dotenv import load_dotenv

load_dotenv()  # reads the key (and optional model names) from the .env file

# Free models on OpenRouter change often, so several are tried in order.
# Override in .env with: OPENROUTER_MODEL=model-one:free,model-two:free
MODELS = [
    m.strip()
    for m in os.getenv(
        "OPENROUTER_MODEL",
        "nvidia/nemotron-3-ultra-550b-a55b:free,openai/gpt-oss-120b:free",
    ).split(",")
    if m.strip()
]
URL = "https://openrouter.ai/api/v1/chat/completions"
BANDS = {"Low", "Moderate", "Elevated", "High"}


class AINotConfigured(Exception):
    pass


class AIError(Exception):
    pass


# ---------- 1) safety check: runs BEFORE the AI, never skipped ----------
RED_FLAGS = re.compile(
    r"faint|passed? out|pass(ing)? out|soak(ed|ing)?|heavy (bleeding|flow|period)|"
    r"fever|severe|unbearable|can.?t (stand|walk)|cannot (stand|walk)|"
    r"clots? (bigger|larger|size)|(more than|over|longer than) (7|seven) days|longer than a week|"
    r"pregnan\w*.*(pain|bleed)|(pain|bleed)\w*.*pregnan",
    re.IGNORECASE,
)

RED_FLAG_TEXT = (
    "What you describe may need a doctor today. Heavy bleeding, fainting, fever, severe pain "
    "or pain with a possible pregnancy should be checked by a medical professional. "
    "Please contact a doctor or go to the nearest hospital."
)


def is_red_flag(message: str) -> bool:
    return bool(RED_FLAGS.search(message))


# ---------- 2) small reference notes the AI must lean on ----------
# SAMPLE notes written for this project: have a doctor review them before real use.
NOTES = [
    {
        "title": "Period pain self-care guide",
        "words": ["cramp", "pain", "ache", "hurt", "period pain"],
        "text": "Warmth on the lower belly for about 15 minutes, drinking water, resting and gentle "
                "movement like slow walking or stretching often ease period cramps. Pain that is new, "
                "severe or stops normal activities should be checked by a doctor. For pain medicine "
                "questions, ask a pharmacist or doctor.",
    },
    {
        "title": "Yoga for menstrual comfort",
        "words": ["yoga", "stretch", "pose", "exercise", "workout"],
        "text": "Slow, supported poses such as child's pose, cat-cow and legs up the wall are usually "
                "comfortable on period days. Skip deep twists and inversions if they feel uncomfortable, "
                "and stop if anything feels sharp.",
    },
    {
        "title": "Menstrual nutrition guide",
        "words": ["eat", "food", "diet", "meal", "iron", "nutrition", "hungry", "craving"],
        "text": "Iron-rich foods such as dal, spinach, jaggery, dates and eggs (if you eat them) help "
                "replace iron lost in a period. Pair them with vitamin C such as lemon to absorb more "
                "iron. Regular meals and enough water also help.",
    },
    {
        "title": "Fatigue and your cycle",
        "words": ["tired", "fatigue", "energy", "weak", "exhausted", "sleepy"],
        "text": "Tiredness is common early in a period because of iron loss and hormone shifts. Rest, "
                "water, sleep and an iron-rich meal can help. Tiredness that does not go away, or comes "
                "with dizziness or breathlessness, is worth discussing with a doctor.",
    },
    {
        "title": "Irregular cycles guide",
        "words": ["irregular", "late", "missed", "skipped", "cycle length", "delayed"],
        "text": "Cycles vary from month to month. Stress, sleep and weight changes can all play a part. "
                "Track at least three months of cycles. See a doctor if cycles are often shorter than "
                "21 days or longer than 35 days, or if periods stop for three months.",
    },
    {
        "title": "PCOS lifestyle guide",
        "words": ["pcos", "pcod", "hormone", "hormonal", "lifestyle", "weight"],
        "text": "PCOS is diagnosed by a doctor using symptoms, blood tests and sometimes an ultrasound. "
                "A screening result in Qurre is not a diagnosis. Balanced meals, regular physical "
                "activity and good sleep support hormone health, and a gynecologist can advise further.",
    },
    {
        "title": "When to see a doctor",
        "words": ["doctor", "serious", "normal", "worried", "bleeding", "clot", "dizzy"],
        "text": "See a doctor promptly for soaking a pad or tampon every hour for several hours, bleeding "
                "longer than seven days, fainting, fever with a period, severe pain, or pain or bleeding "
                "with a possible pregnancy.",
    },
    {
        "title": "Sleep, stress and mood",
        "words": ["sleep", "stress", "anxiety", "mood", "sad", "irritable", "insomnia"],
        "text": "Mood changes before a period are common. A regular sleep time, a calm wind-down routine "
                "and light activity can help. If low mood is strong or lasts long, talk to a doctor or a "
                "trusted person for support.",
    },
]


def retrieve(message: str, limit: int = 2):
    m = message.lower()
    scored = [(sum(1 for w in n["words"] if w in m), n) for n in NOTES]
    scored = [(s, n) for s, n in scored if s > 0]
    scored.sort(key=lambda x: -x[0])
    return [n for _, n in scored[:limit]]


# ---------- 3) the AI call ----------
SYSTEM = (
    "You are Qurre AI, a warm and calm menstrual-health companion. You give general education and "
    "self-care support only.\n"
    "Rules you must always follow:\n"
    "- Never diagnose. Never say the user has or does not have a condition. Never claim certainty.\n"
    "- Medicine: you may say that over-the-counter pain relievers (the general class, not a brand name) "
    "can help with period pain, and that a pharmacist or doctor should confirm which one is safe for "
    "her and what amount to take. Never name prescription medicines, never give doses or how often to "
    "take anything, never tell her to start or stop a medicine, and never suggest hormone pills or "
    "supplements unless a doctor advises them.\n"
    "- Allowed topics: heat, hydration, gentle movement, yoga, sleep, food and general information.\n"
    "- If the message suggests danger (heavy bleeding, fainting, fever, severe pain, possible "
    "pregnancy problem), tell her to see a doctor promptly.\n"
    "- Use the REFERENCE NOTES when they are relevant. If they do not cover the question, give "
    "careful general information and say a doctor can help.\n"
    "- Answer in 5 to 8 short sentences of plain text. Give concrete self-care steps, mention basic "
    "over-the-counter options when relevant (see the medicine rule), say which signs mean she should "
    "see a doctor, and end with one question she could ask her doctor. No markdown, no lists, no headings.\n"
    "- Reply in the same language the user wrote in."
)


def ask_ai(message: str, notes, risk_band=None, history=None) -> str:
    # accepts OPENROUTER_API_KEY, or the older GEMINI_API_KEY name if that is where the key was pasted
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise AINotConfigured()

    parts = []
    if notes:
        parts.append("REFERENCE NOTES:\n" + "\n".join(f"- {n['title']}: {n['text']}" for n in notes))
    if risk_band in BANDS:
        parts.append(f"(Her latest screening band, not a diagnosis: {risk_band}.)")
    parts.append("USER QUESTION:\n" + message)

    messages = [{"role": "system", "content": SYSTEM}]
    for h in (history or [])[-6:]:  # earlier turns, so follow-up questions make sense
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": "\n\n".join(parts)})

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:5173",
        "X-Title": "Qurre",
    }
    for model in MODELS:
        body = {"model": model, "messages": messages, "temperature": 0.4, "max_tokens": 800}
        try:
            r = httpx.post(URL, json=body, headers=headers, timeout=45)
        except httpx.HTTPError as e:
            print("OpenRouter network error:", type(e).__name__, model)
            continue
        if r.status_code in (401, 403):
            print("OpenRouter rejected the key:", r.status_code)  # no point trying other models
            raise AIError()
        if r.status_code != 200:
            print("OpenRouter error", r.status_code, model, r.text[:200])  # never log the user's message
            continue
        try:
            text = (r.json()["choices"][0]["message"].get("content") or "").strip()
        except (KeyError, IndexError, ValueError, AttributeError):
            print("OpenRouter odd reply from", model)
            continue
        if text:
            return text
    raise AIError()