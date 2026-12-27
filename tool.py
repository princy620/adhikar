import os, json, re, time

from google import genai
from google.genai import types

auth = json.load(open("data/authorities.json", encoding="utf-8"))
rows = [json.loads(l) for l in open("data/rti_sections.jsonl", encoding="utf-8") if l.strip()]
sec = {r["section_no"]: r["text"] for r in rows}


def identify_authority(question: str) -> list[dict]:
    """Find the public authority most likely to hold the record asked about."""
    q = question.lower()
    hits = []
    for a in auth:
        score = 0
        for word in a["authority"].lower().split():
            if word in q:
                score += 1
        if any(k in q for k in ["road", "garbage", "ward", "municipal"]) and "municipal" in a["authority"].lower():
            score += 3
        if any(k in q for k in ["water", "supply"]) and "water" in a["authority"].lower():
            score += 3
        if any(k in q for k in ["school", "education"]) and "school" in a["authority"].lower():
            score += 3
        if score:
            hits.append((score, a))
    hits.sort(key=lambda x: -x[0])
    return [a for _, a in hits[:3]]


def check_format(authority_name: str) -> dict:
    """Return reply period, urgent period and required fields for an authority, quoted from the RTI Act."""
    match = next((a for a in auth if a["authority"].lower() == authority_name.lower()), auth[0])
    s7 = sec["7"]
    m = re.search(r"within ([a-z\-]+) days", s7)
    return {
        "authority": match["authority"],
        "pio_designation": match["pio_designation"],
        "reply_period": (m.group(1) + " days") if m else None,
        "urgent_period": "48 hours (life or liberty)" if "forty-eight hours" in s7 else None,
        "required_fields": ["applicant name", "address", "information sought", "period"],
        "citation": {"section": "7(1)", "quote": s7[:200]},
    }


def draft_application(authority_name: str, information_sought: str, period: str) -> dict:
    """Build the structured RTI application object for an authority."""
    match = next((a for a in auth if a["authority"].lower() == authority_name.lower()), auth[0])
    return {
        "applicant_name": "[Your Name]",
        "applicant_address": "[Your Address]",
        "to": f"The Public Information Officer, {match['authority']}",
        "pio_address": match["address"],
        "subject": "Application under the Right to Information Act, 2005",
        "information_sought": information_sought,
        "period": period,
        "citation": {"section": "6(1)", "quote": sec["6"][:200]},
    }


client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

SYSTEM = (
    "You are Adhikar, an RTI filing assistant. "
    "Always call the tools before answering. "
    "Never state a fee, deadline or section number that did not come from a tool result. "
    "Never state a fee amount — say 'fee as prescribed by the rules'."
)

MODELS = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]

for m in MODELS:
    try:
        chat = client.chats.create(
            model=m,
            config=types.GenerateContentConfig(
                tools=[identify_authority, check_format, draft_application],
                system_instruction=SYSTEM,
            ),
        )
        r = chat.send_message("How many roads were repaired in my ward last year and what did they cost?")
        print("model:", m)
        print(r.text)
        break
    except Exception as e:
        print(m, "->", type(e).__name__, str(e)[:100])
        time.sleep(5)
