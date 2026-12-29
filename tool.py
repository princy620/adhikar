import os, json, re, time

from google import genai
from google.genai import types

auth = json.load(open("data/authorities.json", encoding="utf-8"))
rows = [json.loads(l) for l in open("data/rti_sections.jsonl", encoding="utf-8") if l.strip()]
sec = {r["section_no"]: r["text"] for r in rows}


def identify_authority(question: str) -> list[dict]:
    """Find the public authority most likely to hold the record asked about."""
    q = question.lower()
    stop = {
        "and", "of", "the", "for", "in", "to",
        "hyderabad", "telangana", "state", "department", "corporation",
        "board", "commissioner", "directorate", "greater", "metropolitan",
        "south", "southern", "north", "office", "government", "authority",
        "company", "distribution",
    }
    rules = [
        ("panchayat", ["panchayat", "gram", "village", "rural", "sarpanch", "mandal"], 5),
        ("municipal", ["road", "street", "flyover", "bridge", "pothole", "garbage", "ward", "municipal", "drainage", "streetlight", "सड़क", "वार्ड", "नगर", "कचरा"], 3),
        ("water", ["water", "supply", "sewerage", "borewell", "पानी", "जल"], 3),
        ("school", ["school", "education", "teacher", "student", "स्कूल", "विद्यालय", "शिक्षा", "मध्याह्न भोजन"], 3),
        ("civil supplies", ["ration", "pds", "civil supplies", "राशन", "खाद्य"], 3),
        ("power", ["electricity", "power", "current", "feeder", "transformer", "meter", "outage"], 3),
        ("police", ["police", "fir", "complaint", "arrest", "detained", "custody", "challan"], 3),
        ("medical", ["hospital", "clinic", "health", "medical", "doctor", "phc", "dmho"], 3),
        ("collectorate", ["collector", "collectorate", "revenue", "mutation", "land record", "caste certificate", "tehsil"], 3),
        ("income tax", ["income tax", "pan", "itr", "tds", "tax refund", "assessment"], 3),
    ]
    hits = []
    for a in auth:
        name_l = a["authority"].lower()
        words = [w for w in re.findall(r"[a-z]{3,}", name_l) if w not in stop]
        score = sum(1 for w in words if re.search(rf"\b{re.escape(w)}(?:es|s)?\b", q))
        for target, kws, weight in rules:
            if target in name_l and any((re.search(rf"\b{re.escape(k)}(?:es|s)?\b", q) if k.isascii() else k in q) for k in kws):
                score += weight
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
