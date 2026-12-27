import os, json, re
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

BASE = os.path.dirname(os.path.abspath(__file__))
auth = json.load(open(os.path.join(BASE, "data", "authorities.json"), encoding="utf-8"))
rows = [json.loads(l) for l in open(os.path.join(BASE, "data", "rti_sections.jsonl"), encoding="utf-8") if l.strip()]
sec = {r["section_no"]: r["text"] for r in rows}

app = FastAPI()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.environ.get("MODEL", "gemini-2.5-flash")


def identify_authority(question: str) -> list[dict]:
    """Find the public authority most likely to hold the record asked about."""
    q = question.lower()
    hits = []
    for a in auth:
        score = sum(1 for w in a["authority"].lower().split() if w in q)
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
    """Reply period, urgent period and required fields, quoted from the RTI Act."""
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
    """Build the structured RTI application object."""
    match = next((a for a in auth if a["authority"].lower() == authority_name.lower()), auth[0])
    return {
        "to": f"The Public Information Officer, {match['authority']}",
        "pio_address": match["address"],
        "subject": "Application under the Right to Information Act, 2005",
        "information_sought": information_sought,
        "period": period,
        "citation": {"section": "6(1)", "quote": sec["6"][:200]},
    }


SYSTEM = (
    "You are Adhikar, an RTI filing assistant. Always call the tools before answering. "
    "Never state a fee, deadline or section number that did not come from a tool result. "
    "Never state a fee amount - say 'fee as prescribed by the rules'."
)


class Ask(BaseModel):
    question: str


class Extract(BaseModel):
    information_sought: list[str]
    period: str


@app.post("/ask")
def ask(payload: Ask):
    q = payload.question

    cands = identify_authority(q)
    top = cands[0] if cands else auth[0]
    fmt = check_format(top["authority"])

    r = client.models.generate_content(
        model=MODEL,
        contents=f"Extract the RTI request details from this citizen question: {q}",
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=Extract),
    )
    ex = Extract.model_validate_json(r.text)

    draft = draft_application(top["authority"], "; ".join(ex.information_sought), ex.period)
    draft["reply_period"] = fmt["reply_period"]
    draft["urgent_period"] = fmt["urgent_period"]

    chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(tools=[identify_authority, check_format, draft_application], system_instruction=SYSTEM),
    )
    answer = chat.send_message(q).text

    return {"draft": draft, "answer": answer}


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Adhikar</title>
<style>
body{font-family:Georgia,serif;max-width:820px;margin:40px auto;padding:0 16px;line-height:1.5}
textarea{width:100%;height:90px;font-size:16px;padding:10px}
button{font-size:16px;padding:10px 18px;margin-top:10px;cursor:pointer}
#out{margin-top:30px;border-top:1px solid #999;padding-top:20px;display:none}
.small{color:#555;font-size:14px}
@media print{.noprint{display:none}}
</style></head>
<body>
<h1>Adhikar</h1>
<p class="small">Apna sawaal likho - poora RTI application ban jaayega.</p>
<textarea id="q" placeholder="How many roads were repaired in my ward last year and what did they cost?"></textarea>
<button class="noprint" onclick="ask()">Draft my application</button>
<div id="out">
  <h3 id="to"></h3>
  <p id="addr"></p>
  <p><b>Subject:</b> <span id="subj"></span></p>
  <p><b>Information sought:</b></p>
  <ul id="items"></ul>
  <p><b>Period:</b> <span id="period"></span></p>
  <p class="small" id="cite"></p>
  <p class="small">Reply due within <span id="rp"></span> (Section 7(1), RTI Act 2005). Fee as prescribed by the rules.</p>
  <button class="noprint" onclick="window.print()">Print / Save PDF</button>
</div>
<script>
async function ask(){
  const q=document.getElementById('q').value;
  const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
  const d=(await r.json()).draft;
  document.getElementById('to').textContent=d.to;
  document.getElementById('addr').textContent=d.pio_address;
  document.getElementById('subj').textContent=d.subject;
  document.getElementById('period').textContent=d.period;
  document.getElementById('cite').textContent='Citation: Section '+d.citation.section+' - quoted from the RTI Act text';
  document.getElementById('rp').textContent=d.reply_period||'thirty days';
  const ul=document.getElementById('items'); ul.innerHTML='';
  d.information_sought.split('; ').forEach(t=>{const li=document.createElement('li');li.textContent=t;ul.appendChild(li);});
  document.getElementById('out').style.display='block';
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
