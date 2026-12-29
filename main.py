import os, json, re, time
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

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
    stop = {
        "and", "of", "the", "for", "in", "to",
        "hyderabad", "telangana", "state", "department", "corporation",
        "board", "commissioner", "directorate", "greater", "metropolitan",
        "south", "southern", "north", "office", "government", "authority",
        "company", "distribution",
    }
    rules = [
        ("panchayat", ["panchayat", "gram", "village", "rural", "sarpanch", "mandal"], 5),
        ("municipal", ["road", "street", "flyover", "bridge", "pothole", "garbage", "ward", "municipal", "drainage", "streetlight"], 3),
        ("water", ["water", "supply", "sewerage", "borewell"], 3),
        ("school", ["school", "education", "teacher", "student"], 3),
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


def draft_application(
    authority_name: str,
    information_sought: str,
    period: str,
    applicant_name: str,
    address: str,
    city: str,
    pincode: str,
) -> dict:
    """Build the structured RTI application object."""
    match = next((a for a in auth if a["authority"].lower() == authority_name.lower()), auth[0])
    full_address = f"{address.strip()}, {city.strip()}, {pincode.strip()}"
    return {
        "applicant_name": applicant_name.strip(),
        "applicant_address": full_address,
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
    applicant_name: str
    address: str
    city: str
    pincode: str
    ward: str = ""


class Extract(BaseModel):
    is_valid_rti: bool = True
    information_sought: list[str]
    period: str
    is_life_or_liberty: bool = False


URGENT_WORDS = ("life", "liberty", "arrest", "detained", "custody", "जीवन", "स्वतंत्रता", "गिरफ्तार")
FALLBACK_MODEL = "gemini-2.5-flash-lite"


def _extract_with_retry(q: str, ward: str = "") -> Extract:
    """Call Gemini Extract with one 1.5s retry on 503 ServerError, then fall back to flash-lite."""
    w = ward.strip()
    ward_rule = (
        f"4. The citizen specified Ward / area as '{w}'. Use '{w}' instead of '[Ward No.]' or '[Locality / Area Name]' "
        "in information_sought.\n"
        if w
        else "4. Replace vague location references like 'my ward', 'my area', or 'my block' with a clear "
        "placeholder such as '[Ward No.]' or '[Locality / Area Name]'.\n"
    )
    prompt = (
        "Extract the RTI request details from this citizen question.\n"
        "Rules:\n"
        "1. Set is_valid_rti=false for casual greetings, nonsense, general-knowledge trivia, or extremely vague queries "
        "with no specific location, department, or record requested (e.g., 'hello tell me how many road are there', "
        "'what is the color of road in telangana', 'what is machine learning', 'train timings').\n"
        "2. Set is_valid_rti=true for real requests for government records, budgets, contracts, work status, "
        "FIR/arrest memos, ration distribution, or public service details (including Hindi queries).\n"
        "3. Convert relative time words like 'last year' or 'this year' into a specific financial year "
        "(e.g., 'financial year 2025-26').\n"
        f"{ward_rule}"
        "5. Format information_sought as a list of 3-4 specific, actionable record items worded formally "
        "as an RTI Public Information Officer would read them (e.g., list of works, sanctioned budget, "
        "contractor details, completion status).\n"
        "6. If the question is too vague to determine what official record is wanted, set "
        "information_sought to a single item asking the citizen for the missing detail.\n"
        "7. Keep information_sought and period in the same language as the citizen question (do not translate).\n"
        "8. Set is_life_or_liberty=true only if the request concerns immediate life or personal liberty.\n"
        f"Citizen question: {q}"
    )
    cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=Extract)
    for model_name, wait in ((MODEL, 1.5), (MODEL, 0.0), (FALLBACK_MODEL, None)):
        try:
            r = client.models.generate_content(model=model_name, contents=prompt, config=cfg)
            ex = Extract.model_validate_json(r.text)
            if w:
                ex.information_sought = [
                    item.replace("[Ward No.]", w).replace("[Locality / Area Name]", w)
                    for item in ex.information_sought
                ]
            return ex
        except ServerError:
            if wait is None:
                raise
            if wait:
                time.sleep(wait)


@app.post("/ask")
def ask(payload: Ask):
    q = payload.question.strip()
    if not q:
        return {"draft": None, "clarification": "Please enter your question first."}
    if not all(v.strip() for v in (payload.applicant_name, payload.address, payload.city, payload.pincode)):
        return JSONResponse(
            status_code=400,
            content={"error": "Applicant Name, Address, City, and Pincode are required."},
        )

    try:
        ex = _extract_with_retry(q, payload.ward)
        if not ex.is_valid_rti:
            return {
                "draft": None,
                "clarification": "Please specify the exact department/authority, location or ward, and record or timeframe you want under RTI.",
            }

        cands = identify_authority(q)
        if not cands:
            return {
                "draft": None,
                "clarification": "No matching public authority found in our directory, or the question is too vague. Please specify the department/service (e.g., roads, water, school, electricity, police, ration/civil supplies) and locality.",
            }
        top = cands[0]
        fmt = check_format(top["authority"])

        draft = draft_application(
            top["authority"],
            "; ".join(ex.information_sought),
            ex.period.strip() or "Not specified",
            payload.applicant_name,
            payload.address,
            payload.city,
            payload.pincode,
        )
        draft["reply_period"] = fmt["reply_period"]
        is_urgent = ex.is_life_or_liberty or any(w in q.lower() for w in URGENT_WORDS)
        draft["urgent_period"] = fmt["urgent_period"] if is_urgent else None
    except ServerError:
        return JSONResponse(
            status_code=503,
            content={"error": "Gemini is temporarily busy — please try again in a few seconds."},
        )
    except ClientError as e:
        if getattr(e, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
            return JSONResponse(
                status_code=429,
                content={"error": "Rate limit reached — please wait about 1 minute and try again."},
            )
        return JSONResponse(status_code=502, content={"error": f"AI service error: {e}"})
    except Exception as e:
        return JSONResponse(status_code=502, content={"error": f"Backend error: {type(e).__name__}: {e}"})

    return {"draft": draft}


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Adhikar — RTI Filing Assistant</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--text:#1b1f23;--muted:#57606a;--border:#d0d7de;--accent:#0f4c81}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text);margin:0;padding:32px 16px;line-height:1.55}
.wrap{max-width:820px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:24px;box-shadow:0 2px 10px rgba(0,0,0,.04)}
h1{margin:0 0 4px 0;font-size:28px;letter-spacing:-.3px}
.sub{color:var(--muted);font-size:14px;margin:0 0 16px 0}
textarea,input{width:100%;font-family:inherit;font-size:15px;padding:10px 12px;border:1px solid var(--border);border-radius:6px;background:#fff}
textarea{height:96px;resize:vertical;margin-top:10px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px}
.full{grid-column:1/-1}
@media (max-width:600px){.grid{grid-template-columns:1fr}}
button{font-family:inherit;font-size:15px;font-weight:600;padding:10px 18px;margin-top:14px;border:none;border-radius:6px;background:var(--accent);color:#fff;cursor:pointer}
button:disabled{opacity:.65;cursor:not-allowed}
.btn-sec{background:#24292f}
.banner{display:none;margin-top:16px;padding:12px 14px;border-radius:8px;font-size:14px}
.banner.warn{background:#fff8c5;border:1px solid #d4a72c;color:#4d3800}
.banner.err{background:#ffebe9;border:1px solid #cf222e;color:#82071e}
.urg-badge{display:none;margin-top:10px;padding:10px 12px;border-radius:6px;background:#ffebe9;border:1px solid #cf222e;color:#82071e;font-size:14px;font-weight:600}
#out{display:none;margin-top:24px;background:#fff;border:1px solid var(--border);border-radius:10px;padding:32px;font-family:Georgia,serif;box-shadow:0 2px 10px rgba(0,0,0,.04)}
#out h3{margin:4px 0;font-size:18px}
.meta{margin-top:22px;padding-top:12px;border-top:1px solid #e5e7eb}
.small{color:var(--muted);font-size:13px}
@media print{
  body{background:#fff;padding:0;margin:0}
  .wrap{max-width:100%}
  .noprint{display:none !important}
  #out{display:block;border:none;box-shadow:none;padding:0;margin:0;font-size:12pt}
}
</style></head>
<body>
<div class="wrap">
  <div class="card noprint">
    <h1>Adhikar</h1>
    <p class="sub">Apna sawaal likho — poora print-ready RTI application ban jaayega.</p>
    <div class="grid">
      <input id="name" placeholder="Applicant Name *" required>
      <input id="uaddr" placeholder="Address (house/street) *" required>
      <input id="city" placeholder="City *" required>
      <input id="pincode" placeholder="Pincode *" required>
      <input id="ward" class="full" placeholder="Ward / area (optional)">
    </div>
    <textarea id="q" placeholder="How many roads were repaired in my ward last year and what did they cost?"></textarea>
    <button id="btn" onclick="ask()">Draft my application</button>
    <div id="clarify" class="banner warn"></div>
    <div id="err" class="banner err"></div>
  </div>
  <div id="out">
    <p style="margin-top:0;"><b>To,</b></p>
    <h3 id="to"></h3>
    <p id="addr" style="margin-top:4px;"></p>
    <p><b>Subject:</b> <span id="subj"></span></p>
    <p>Sir/Madam,</p>
    <p>I am a citizen of India and request the following information under Section 6(1) of the Right to Information Act, 2005:</p>
    <p><b>Information sought:</b></p>
    <ul id="items"></ul>
    <p><b>Period:</b> <span id="period"></span></p>
    <p>The prescribed application fee is enclosed / attached as per rules (exempt if BPL under Section 7(5) proviso).</p>
    <div style="margin-top:24px;">
      <p style="margin:4px 0;"><b>Applicant Name:</b> <span id="aname"></span></p>
      <p style="margin:4px 0;"><b>Address:</b> <span id="aaddr"></span></p>
      <p style="margin:4px 0;"><b>Date:</b> <span id="adate"></span></p>
      <p style="margin:20px 0 4px 0;"><b>Signature:</b> ________________________</p>
    </div>
    <div class="meta">
      <p class="small noprint" id="cite" style="margin:4px 0;"></p>
      <p class="small" style="margin:4px 0;">Reply due within <span id="rp"></span> (Section 7(1), RTI Act 2005). Fee as prescribed by the rules.</p>
      <div id="urg" class="urg-badge"></div>
    </div>
    <div class="noprint" style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px;">
      <button type="button" id="print-btn" class="btn-sec" style="margin-top:0;" onclick="printDraft()">Print / Save PDF</button>
      <button type="button" id="dl-btn" style="margin-top:0;" onclick="downloadDraft()">Download Letter</button>
    </div>
    <p id="print-note" class="small noprint" style="display:none;margin-top:8px;"></p>
  </div>
</div>
<script>
async function ask(){
  const btn=document.getElementById('btn');
  const cl=document.getElementById('clarify');
  const errBox=document.getElementById('err');
  const out=document.getElementById('out');
  const q=document.getElementById('q').value.trim();
  const applicant_name=document.getElementById('name').value.trim();
  const address=document.getElementById('uaddr').value.trim();
  const city=document.getElementById('city').value.trim();
  const pincode=document.getElementById('pincode').value.trim();
  const ward=document.getElementById('ward').value.trim();
  cl.style.display='none';
  errBox.style.display='none';
  if(!applicant_name||!address||!city||!pincode){
    alert('Please fill in Applicant Name, Address (house/street), City, and Pincode.');
    return;
  }
  if(!q){
    out.style.display='none';
    cl.textContent='Please enter your question first.';
    cl.style.display='block';
    return;
  }
  btn.disabled=true;
  btn.textContent='Drafting...';
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,applicant_name,address,city,pincode,ward})});
    const raw=await r.text();
    let res={};
    try{res=JSON.parse(raw);}catch(_){}
    if(!r.ok){
      throw new Error(res.error||res.detail||raw||('HTTP '+r.status));
    }
    if(!res.draft){
      out.style.display='none';
      cl.textContent=res.clarification||'Please clarify which department and record you need.';
      cl.style.display='block';
      return;
    }
    const d=res.draft;
    document.getElementById('to').textContent=d.to;
    document.getElementById('addr').textContent=d.pio_address;
    document.getElementById('subj').textContent=d.subject;
    document.getElementById('period').textContent=d.period;
    document.getElementById('aname').textContent=d.applicant_name;
    document.getElementById('aaddr').textContent=d.applicant_address;
    document.getElementById('adate').textContent=new Date().toLocaleDateString('en-IN');
    document.getElementById('cite').textContent='Citation: Section '+d.citation.section+' - quoted from the RTI Act text';
    document.getElementById('rp').textContent=d.reply_period||'thirty days';
    const urg=document.getElementById('urg');
    if(d.urgent_period){urg.textContent='URGENT (Life or Liberty): '+d.urgent_period+' — Section 7(1) proviso, RTI Act 2005.';urg.style.display='block';}else{urg.style.display='none';}
    const ul=document.getElementById('items'); ul.innerHTML='';
    (d.information_sought||'').split('; ').filter(Boolean).forEach(t=>{const li=document.createElement('li');li.textContent=t;ul.appendChild(li);});
    out.style.display='block';
  }catch(err){
    out.style.display='none';
    errBox.textContent='Error: '+(err&&err.message?err.message:'Request failed');
    errBox.style.display='block';
  }finally{
    btn.disabled=false;
    btn.textContent='Draft my application';
  }
}
function buildLetterHtml(){
  const clone=document.getElementById('out').cloneNode(true);
  clone.querySelectorAll('.noprint').forEach(el=>el.remove());
  return '<!doctype html><html><head><meta charset="utf-8"><title>RTI Application</title>'
    +'<style>body{font-family:Georgia,serif;max-width:740px;margin:32px auto;padding:0 16px;line-height:1.6;font-size:12pt;color:#111}'
    +'h3{margin:4px 0;font-size:14pt}.meta{margin-top:20px;padding-top:10px;border-top:1px solid #ccc;font-size:10.5pt;color:#444}'
    +'.urg-badge{margin-top:8px;padding:8px 10px;border:1px solid #cf222e;color:#82071e;font-weight:bold}'
    +'@media print{body{margin:0;padding:0;max-width:100%}}</style></head>'
    +'<body>'+clone.innerHTML+'</body></html>';
}
function printDraft(){
  const note=document.getElementById('print-note');
  note.style.display='none';
  try{
    window.print();
    if(window.self!==window.top){
      note.textContent='If your preview window blocks Print, click "Download Letter" and open the file to print/save as PDF (Ctrl+P).';
      note.style.display='block';
    }
  }catch(e){
    const w=window.open('','_blank');
    if(w){w.document.open();w.document.write(buildLetterHtml());w.document.close();w.focus();w.print();}
    else{downloadDraft();note.textContent='Print dialog was blocked — downloaded a print-ready copy instead.';note.style.display='block';}
  }
}
function downloadDraft(){
  const blob=new Blob([buildLetterHtml()],{type:'text/html;charset=utf-8'});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a');
  a.href=url;
  a.download='rti-application.html';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
