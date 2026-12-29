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
        ("panchayat", ["panchayat", "gram", "village", "rural", "sarpanch", "mandal", "పంచాయతీ", "గ్రామం", "గ్రామ", "సర్పంచ్", "మండలం", "gramam"], 5),
        ("municipal", ["road", "street", "flyover", "bridge", "pothole", "garbage", "ward", "municipal", "drainage", "streetlight", "सड़क", "वार्ड", "नगर", "कचरा", "రోడ్డు", "రోడ్లు", "వార్డు", "వార్డ్", "మున్సిపల్", "చెత్త", "డ్రైనేజీ", "మరమ్మతు", "మరమ్మతులు", "roadlu", "roddulu"], 3),
        ("water", ["water", "supply", "sewerage", "borewell", "पानी", "जल", "నీరు", "నీటి", "తాగునీరు", "బోరు", "మురుగునీరు", "neeru", "neellu"], 3),
        ("school", ["school", "education", "teacher", "student", "mid-day meal", "midday meal", "mdms", "school records", "स्कूल", "विद्यालय", "शिक्षा", "मध्याह्न भोजन", "పాఠశాల", "స్కూల్", "మధ్యాహ్న భోజనం", "ఉపాధ్యాయ", "విద్య", "schoolu"], 3),
        ("civil supplies", ["ration", "pds", "fair price shop", "civil supplies", "राशन", "खाद्य", "రేషన్", "ఆహార", "పౌర సరఫరా", "బియ్యం"], 3),
        ("power", ["electricity", "power", "current", "feeder", "transformer", "meter", "outage", "విద్యుత్", "కరెంట్", "ట్రాన్స్‌ఫార్మర్", "మీటర్"], 3),
        ("police", ["police", "fir", "complaint", "arrest", "detained", "custody", "challan", "పోలీస్", "ఫిర్యాదు", "అరెస్ట్", "అరెస్టు", "కస్టడీ"], 3),
        ("medical", ["hospital", "clinic", "health", "medical", "doctor", "phc", "dmho", "ఆసుపత్రి", "వైద్య", "క్లినిక్", "డాక్టర్"], 3),
        ("collectorate", ["collector", "collectorate", "revenue", "mutation", "land record", "caste certificate", "tehsil", "కలెక్టర్", "కలెక్టరేట్", "రెవెన్యూ", "భూమి"], 3),
        ("income tax", ["income tax", "pan", "itr", "tds", "tax refund", "assessment", "ఆదాయపు పన్ను", "ఇన్కమ్ ట్యాక్స్"], 3),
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
    language: str = "en"


class Extract(BaseModel):
    is_valid_rti: bool = True
    information_sought: list[str]
    period: str
    is_life_or_liberty: bool = False


URGENT_WORDS = (
    "life", "liberty", "arrest", "detained", "custody",
    "जीवन", "स्वतंत्रता", "गिरफ्तार",
    "ప్రాణం", "జీవితం", "స్వేచ్ఛ", "అరెస్టు", "అరెస్ట్", "నిర్బంధం",
)
FALLBACK_MODEL = "gemini-2.5-flash-lite"


def _extract_with_retry(q: str, ward: str = "", language: str = "en") -> Extract:
    """Call Gemini Extract with one 1.5s retry on 503 ServerError, then fall back to flash-lite."""
    w = ward.strip()
    lang = language.lower().strip() if language else "en"
    lang_rule = {
        "te": "7. Write information_sought and period in formal Telugu (తెలుగు), even if the input is transliterated Telugu or English, while keeping statutory section references and numeric years accurate (e.g., 2025-26).\n",
        "hi": "7. Write information_sought and period in formal Hindi (हिन्दी), keeping statutory section references and numeric years accurate (e.g., 2025-26).\n",
    }.get(
        lang,
        "7. Write information_sought and period in the SAME language as the citizen's question (English, Hindi, or Telugu). If the question is in Hindi, the list items and period must be in Hindi; if Telugu, in Telugu; if English, in English.\n",
    )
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
        "FIR/arrest memos, ration distribution, or public service details (including Hindi, Telugu script, and transliterated Telugu queries).\n"
        "3. Convert relative time words like 'last year' or 'this year' into a specific financial year "
        "(e.g., 'financial year 2025-26').\n"
        f"{ward_rule}"
        "5. Format information_sought as a list of 3-4 specific, actionable record items worded formally "
        "as an RTI Public Information Officer would read them (e.g., list of works, sanctioned budget, "
        "contractor details, completion status).\n"
        "6. If the question is too vague to determine what official record is wanted, set "
        "information_sought to a single item asking the citizen for the missing detail.\n"
        f"{lang_rule}"
        "8. Set is_life_or_liberty=true only if the request concerns immediate life or personal liberty.\n"
        "9. Do not include the applicant's phone number or email in information_sought.\n"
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
        ex = _extract_with_retry(q, payload.ward, payload.language)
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
<html lang="en"><head><meta charset="utf-8"><title>Adhikar — RTI Filing Assistant</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Telugu:wght@400;600&family=Noto+Serif+Telugu:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--bg:#f6f7f9;--card:#fff;--text:#1b1f23;--muted:#57606a;--border:#d0d7de;--accent:#0f4c81;--chip:#eef4fa}
*{box-sizing:border-box}
body{font-family:'Noto Sans Telugu','Nirmala UI','Gautami',system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text);margin:0;padding:18px 16px;line-height:1.55}
html[lang="te"] body,html[lang="te"] input,html[lang="te"] textarea,html[lang="te"] button{line-height:1.7}
.wrap{max-width:740px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:18px 20px;box-shadow:0 2px 10px rgba(0,0,0,.04)}
.hdr{display:flex;align-items:flex-start;justify-content:space-between;gap:12px}
h1{margin:0;font-size:25px;letter-spacing:-.3px}
.sub{color:var(--muted);font-size:13.5px;margin:2px 0 14px 0}
.lang-toggle{display:inline-flex;border:1px solid var(--border);border-radius:6px;overflow:hidden;flex-shrink:0}
.lang-btn{margin:0;padding:4px 10px;font-size:12px;font-weight:600;border-radius:0;background:#fff;color:var(--muted);border:none;cursor:pointer}
.lang-btn.active{background:var(--accent);color:#fff}
label{display:block;font-size:12.5px;font-weight:600;color:#24292f;margin-bottom:4px}
label .req{color:#cf222e}
textarea,input{width:100%;font-family:inherit;font-size:14.5px;padding:9px 11px;border:1px solid var(--border);border-radius:6px;background:#fff;color:var(--text)}
textarea{height:88px;resize:vertical}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px 12px}
.full{grid-column:1/-1}
@media (max-width:600px){.grid{grid-template-columns:1fr}}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 7px 0}
.chip{margin:0;padding:5px 11px;font-size:12px;font-weight:500;background:var(--chip);color:var(--accent);border:1px solid #c6daf0;border-radius:999px;cursor:pointer;line-height:1.4}
.chip:hover{background:#dfecf8}
.actions{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin-top:12px}
button{font-family:inherit;font-size:14.5px;font-weight:600;padding:9px 18px;border:none;border-radius:6px;background:var(--accent);color:#fff;cursor:pointer}
button:disabled{opacity:.65;cursor:not-allowed}
.btn-sec{background:#24292f}
.privacy{font-size:12px;color:var(--muted);margin:0}
.lang-note{display:none;margin-top:10px;padding:8px 11px;border-radius:6px;background:#eef4fa;border:1px solid #c6daf0;color:#0f4c81;font-size:12.5px;line-height:1.55}
.banner{display:none;margin-top:12px;padding:10px 12px;border-radius:8px;font-size:13.5px}
.banner.warn{background:#fff8c5;border:1px solid #d4a72c;color:#4d3800}
.banner.err{background:#ffebe9;border:1px solid #cf222e;color:#82071e}
.urg-badge{display:none;margin-top:10px;padding:10px 12px;border-radius:6px;background:#ffebe9;border:1px solid #cf222e;color:#82071e;font-size:14px;font-weight:600}
#out{display:none;margin-top:18px;background:#fff;border:1px solid var(--border);border-radius:10px;padding:28px;font-family:'Noto Serif Telugu','Noto Sans Telugu','Nirmala UI','Gautami',Georgia,serif;line-height:1.7;box-shadow:0 2px 10px rgba(0,0,0,.04)}
#out h3{margin:4px 0;font-size:18px}
.meta{margin-top:20px;padding-top:10px;border-top:1px solid #e5e7eb}
.small{color:var(--muted);font-size:13px}
@media print{
  body{background:#fff;padding:0;margin:0}
  .wrap{max-width:100%}
  .noprint{display:none !important}
  #out{display:block;border:none;box-shadow:none;padding:0;margin:0;font-size:12pt;line-height:1.75}
}
</style></head>
<body>
<div class="wrap">
  <div class="card noprint">
    <div class="hdr">
      <div>
        <h1 id="title">Adhikar</h1>
        <p id="subtitle" class="sub">Apna sawaal likho — poora print-ready RTI application ban jaayega.</p>
      </div>
      <div class="lang-toggle" role="group" aria-label="Language">
        <button type="button" id="lang-en" class="lang-btn active" onclick="setLang('en')">EN</button>
        <button type="button" id="lang-hi" class="lang-btn" onclick="setLang('hi')">HI</button>
        <button type="button" id="lang-te" class="lang-btn" onclick="setLang('te')">TE</button>
      </div>
    </div>
    <div class="grid">
      <div>
        <label for="name"><span id="lbl-name">Applicant Name</span> <span class="req">*</span></label>
        <input id="name" placeholder="Applicant Name" required>
      </div>
      <div>
        <label for="city"><span id="lbl-city">City</span> <span class="req">*</span></label>
        <input id="city" placeholder="City" required>
      </div>
      <div class="full">
        <label for="uaddr"><span id="lbl-addr">Address (house/street)</span> <span class="req">*</span></label>
        <input id="uaddr" placeholder="Address (house/street)" required>
      </div>
      <div>
        <label for="pincode"><span id="lbl-pin">Pincode</span> <span class="req">*</span></label>
        <input id="pincode" placeholder="Pincode" required>
      </div>
      <div>
        <label for="ward" id="lbl-ward">Ward / area (optional)</label>
        <input id="ward" placeholder="e.g., Ward 12, Khairatabad">
      </div>
      <div class="full">
        <label for="q"><span id="lbl-q">Your RTI Question</span> <span class="req">*</span></label>
        <div class="chips" id="chips">
          <button type="button" class="chip" onclick="useChip(0)">Road repairs &amp; costs (Ward 12)</button>
          <button type="button" class="chip" onclick="useChip(1)">Ration shop distribution logs</button>
          <button type="button" class="chip" onclick="useChip(2)">School mid-day meal records</button>
        </div>
        <textarea id="q" placeholder="How many roads were repaired in my ward last year and what did they cost?"></textarea>
      </div>
      <div class="full">
        <label for="contact" id="lbl-contact">Phone or Email (optional)</label>
        <input id="contact" placeholder="Phone or Email (optional)">
      </div>
    </div>
    <div class="actions">
      <button type="button" id="btn" onclick="ask()">Draft my application</button>
      <p id="privacy" class="privacy">Not saved on our servers. Only your question is sent to the Gemini API to draft your RTI.</p>
    </div>
    <p id="sec6-note" class="lang-note"></p>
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
      <p id="acontact-row" style="margin:4px 0;display:none;"><b>Phone / Email:</b> <span id="acontact"></span></p>
      <p style="margin:4px 0;"><b>Date:</b> <span id="adate"></span></p>
      <p style="margin:20px 0 4px 0;"><b>Signature:</b> ________________________</p>
    </div>
    <div class="meta">
      <p class="small noprint" id="cite" style="margin:4px 0;"></p>
      <p class="small" style="margin:4px 0;">Reply due within <span id="rp"></span> (Section 7(1), RTI Act 2005). Fee as prescribed by the rules.</p>
      <div id="urg" class="urg-badge"></div>
    </div>
    <div class="noprint" style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px;">
      <button type="button" id="print-btn" class="btn-sec" onclick="printDraft()">Print / Save PDF</button>
      <button type="button" id="dl-btn" onclick="downloadDraft()">Download Letter</button>
    </div>
    <p id="print-note" class="small noprint" style="display:none;margin-top:8px;"></p>
  </div>
</div>
<script>
const I18N = {
  en: {
    subtitle: 'Apna sawaal likho — poora print-ready RTI application ban jaayega.',
    name: 'Applicant Name', namePh: 'Applicant Name',
    city: 'City', cityPh: 'City',
    addr: 'Address (house/street)', addrPh: 'Address (house/street)',
    pin: 'Pincode', pinPh: 'Pincode',
    ward: 'Ward / area (optional)', wardPh: 'e.g., Ward 12, Khairatabad',
    q: 'Your RTI Question', qPh: 'How many roads were repaired in my ward last year and what did they cost?',
    contact: 'Phone or Email (optional)', contactPh: 'Phone or Email (optional)',
    btn: 'Draft my application', btnBusy: 'Drafting...',
    privacy: 'Not saved on our servers. Only your question is sent to the Gemini API to draft your RTI.',
    alertReq: 'Please fill in Applicant Name, Address (house/street), City, and Pincode.',
    alertQ: 'Please enter your question first.',
    printBtn: 'Print / Save PDF', dlBtn: 'Download Letter',
    chips: [
      { label: 'Road repairs & costs (Ward 12)', text: 'List of road repairs and total costs in Ward 12 during financial year 2025-26.' },
      { label: 'Ration shop distribution logs', text: 'Monthly ration shop distribution logs and stock register for my area in financial year 2025-26.' },
      { label: 'School mid-day meal records', text: 'Mid-day meal records, daily menu, and expenditure for government school in Hyderabad during financial year 2025-26.' }
    ]
  },
  hi: {
    subtitle: 'अपना सवाल लिखें — प्रिंट के लिए तैयार आरटीआई आवेदन बन जाएगा।',
    name: 'आवेदक का नाम', namePh: 'आवेदक का पूरा नाम',
    city: 'शहर', cityPh: 'शहर',
    addr: 'पता (मकान/गली)', addrPh: 'मकान नंबर, गली / कॉलोनी',
    pin: 'पिनकोड', pinPh: 'पिनकोड',
    ward: 'वार्ड / क्षेत्र (वैकल्पिक)', wardPh: 'जैसे: वार्ड 12, खैराताबाद',
    q: 'आपका आरटीआई प्रश्न', qPh: 'पिछले साल मेरे वार्ड में कितनी सड़कों की मरम्मत हुई और कितना खर्च आया?',
    contact: 'फ़ोन या ईमेल (वैकल्पिक)', contactPh: 'फ़ोन नंबर या ईमेल (वैकल्पिक)',
    btn: 'आवेदन तैयार करें', btnBusy: 'तैयार हो रहा है...',
    privacy: 'हमारे सर्वर पर सहेजा नहीं जाता। आवेदन तैयार करने के लिए केवल आपका प्रश्न Gemini API को भेजा जाता है।',
    alertReq: 'कृपया आवेदक का नाम, पता (मकान/गली), शहर और पिनकोड भरें।',
    alertQ: 'कृपया पहले अपना प्रश्न लिखें।',
    printBtn: 'प्रिंट / PDF सेव करें', dlBtn: 'पत्र डाउनलोड करें',
    chips: [
      { label: 'सड़क मरम्मत और खर्च (वार्ड 12)', text: 'वार्ड 12 में वित्त वर्ष 2025-26 के दौरान सड़क मरम्मत कार्यों और कुल खर्च का विवरण दें।' },
      { label: 'राशन दुकान वितरण रिकॉर्ड', text: 'वित्त वर्ष 2025-26 में मेरे क्षेत्र की राशन दुकान का मासिक वितरण रिकॉर्ड और स्टॉक रजिस्टर दें।' },
      { label: 'स्कूल मध्याह्न भोजन रिकॉर्ड', text: 'हैदराबाद के सरकारी स्कूल में वित्त वर्ष 2025-26 के मध्याह्न भोजन रिकॉर्ड, मेनू और खर्च का विवरण दें।' }
    ],
    sec6Note: ''
  },
  te: {
    subtitle: 'మీ ప్రశ్న రాయండి — ప్రింట్ చేయడానికి సిద్ధంగా ఉన్న RTI దరఖాస్తు రూపొందుతుంది.',
    name: 'దరఖాస్తుదారు పేరు', namePh: 'పూర్తి పేరు',
    city: 'నగరం', cityPh: 'నగరం',
    addr: 'చిరునామా (ఇంటి నం./వీధి)', addrPh: 'ఇంటి నంబర్, వీధి / కాలనీ',
    pin: 'పిన్‌కోడ్', pinPh: 'పిన్‌కోడ్',
    ward: 'వార్డు / ప్రాంతం (ఐచ్ఛికం)', wardPh: 'ఉదా: వార్డు 12, ఖైరతాబాద్',
    q: 'మీ RTI ప్రశ్న', qPh: 'తెలుగు లేదా ట్రాన్స్‌లిటరేటెడ్ తెలుగులో అడగండి (ఉదా: ma ward lo enni roadlu repair chesaru?)',
    contact: 'ఫోన్ లేదా ఈమెయిల్ (ఐచ్ఛికం)', contactPh: 'ఫోన్ నంబర్ లేదా ఈమెయిల్ (ఐచ్ఛికం)',
    btn: 'దరఖాస్తు సిద్ధం చేయండి', btnBusy: 'సిద్ధమవుతోంది...',
    privacy: 'మా సర్వర్లలో నిల్వ చేయబడదు. దరఖాస్తు రూపొందించడానికి మీ ప్రశ్న మాత్రమే Gemini API కి పంపబడుతుంది.',
    alertReq: 'దయచేసి దరఖాస్తుదారు పేరు, చిరునామా, నగరం మరియు పిన్‌కోడ్ నమోదు చేయండి.',
    alertQ: 'దయచేసి ముందుగా మీ ప్రశ్నను రాయండి.',
    printBtn: 'ప్రింట్ / PDF సేవ్ చేయండి', dlBtn: 'లేఖ డౌన్‌లోడ్ చేయండి',
    chips: [
      { label: 'రోడ్ల మరమ్మతులు & ఖర్చు (వార్డు 12)', text: 'వార్డు 12 లో 2025-26 ఆర్థిక సంవత్సరంలో GHMC చేసిన రోడ్ల మరమ్మతు పనులు మరియు మొత్తం ఖర్చు వివరాలు ఇవ్వండి.' },
      { label: 'రేషన్ దుకాణ పంపిణీ రికార్డులు', text: '2025-26 ఆర్థిక సంవత్సరంలో మా ప్రాంతంలోని రేషన్ దుకాణ నెలవారీ పంపిణీ రికార్డులు మరియు స్టాక్ రిజిస్టర్ వివరాలు ఇవ్వండి.' },
      { label: 'పాఠశాల మధ్యాహ్న భోజనం రికార్డులు', text: 'హైదరాబాద్‌లోని ప్రభుత్వ పాఠశాలలో 2025-26 ఆర్థిక సంవత్సరపు మధ్యాహ్న భోజన రికార్డులు, రోజువారీ మెనూ మరియు ఖర్చు వివరాలు ఇవ్వండి.' }
    ],
    sec6Note: 'RTI చట్టం, 2005 సెక్షన్ 6(1) ప్రకారం, తెలంగాణలోని రాష్ట్ర మరియు స్థానిక సంస్థలకు (ఉదా: GHMC) తెలుగులో (ప్రాంతీయ అధికారిక భాషలో) దరఖాస్తు చేయడం చెల్లుబాటు అవుతుంది.'
  }
};
let currentLang = 'en';
function setLang(lang){
  currentLang = (lang === 'hi' || lang === 'te') ? lang : 'en';
  document.documentElement.lang = currentLang;
  const t = I18N[currentLang];
  document.getElementById('lang-en').classList.toggle('active', currentLang === 'en');
  document.getElementById('lang-hi').classList.toggle('active', currentLang === 'hi');
  document.getElementById('lang-te').classList.toggle('active', currentLang === 'te');
  document.getElementById('subtitle').textContent = t.subtitle;
  document.getElementById('lbl-name').textContent = t.name;
  document.getElementById('name').placeholder = t.namePh;
  document.getElementById('lbl-city').textContent = t.city;
  document.getElementById('city').placeholder = t.cityPh;
  document.getElementById('lbl-addr').textContent = t.addr;
  document.getElementById('uaddr').placeholder = t.addrPh;
  document.getElementById('lbl-pin').textContent = t.pin;
  document.getElementById('pincode').placeholder = t.pinPh;
  document.getElementById('lbl-ward').textContent = t.ward;
  document.getElementById('ward').placeholder = t.wardPh;
  document.getElementById('lbl-q').textContent = t.q;
  document.getElementById('q').placeholder = t.qPh;
  document.getElementById('lbl-contact').textContent = t.contact;
  document.getElementById('contact').placeholder = t.contactPh;
  if(!document.getElementById('btn').disabled) document.getElementById('btn').textContent = t.btn;
  document.getElementById('privacy').textContent = t.privacy;
  document.getElementById('print-btn').textContent = t.printBtn;
  document.getElementById('dl-btn').textContent = t.dlBtn;
  const sn = document.getElementById('sec6-note');
  if(t.sec6Note){ sn.textContent = t.sec6Note; sn.style.display = 'block'; } else { sn.style.display = 'none'; }
  const chipBtns = document.querySelectorAll('#chips .chip');
  t.chips.forEach((c, i) => { if(chipBtns[i]) chipBtns[i].textContent = c.label; });
}
function useChip(idx){
  const c = I18N[currentLang].chips[idx];
  if(!c) return;
  const qEl = document.getElementById('q');
  qEl.value = c.text;
  document.getElementById('clarify').style.display = 'none';
  document.getElementById('err').style.display = 'none';
  qEl.focus();
}
async function ask(){
  const t = I18N[currentLang];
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
  const contact=document.getElementById('contact').value.trim();
  cl.style.display='none';
  errBox.style.display='none';
  if(!applicant_name||!address||!city||!pincode){
    alert(t.alertReq);
    return;
  }
  if(!q){
    out.style.display='none';
    cl.textContent=t.alertQ;
    cl.style.display='block';
    return;
  }
  btn.disabled=true;
  btn.textContent=t.btnBusy;
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,applicant_name,address,city,pincode,ward,language:currentLang})});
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
    const cRow=document.getElementById('acontact-row');
    if(contact){document.getElementById('acontact').textContent=contact;cRow.style.display='block';}else{cRow.style.display='none';}
    document.getElementById('adate').textContent=new Date().toLocaleDateString('en-IN');
    document.getElementById('cite').textContent='Citation: Section '+d.citation.section+' - quoted from the RTI Act text';
    document.getElementById('rp').textContent=d.reply_period||'thirty days';
    const urg=document.getElementById('urg');
    if(d.urgent_period){urg.textContent='URGENT (Life or Liberty): '+d.urgent_period+' — Section 7(1) proviso, RTI Act 2005.';urg.style.display='block';}else{urg.style.display='none';}
    const ul=document.getElementById('items'); ul.innerHTML='';
    (d.information_sought||'').split('; ').filter(Boolean).forEach(item=>{const li=document.createElement('li');li.textContent=item;ul.appendChild(li);});
    out.style.display='block';
  }catch(err){
    out.style.display='none';
    errBox.textContent='Error: '+(err&&err.message?err.message:'Request failed');
    errBox.style.display='block';
  }finally{
    btn.disabled=false;
    btn.textContent=I18N[currentLang].btn;
  }
}
function buildLetterHtml(){
  const clone=document.getElementById('out').cloneNode(true);
  clone.querySelectorAll('.noprint').forEach(el=>el.remove());
  return '<!doctype html><html lang="'+currentLang+'"><head><meta charset="utf-8"><title>RTI Application</title>'
    +'<link href="https://fonts.googleapis.com/css2?family=Noto+Serif+Telugu:wght@400;600&family=Noto+Sans+Telugu:wght@400;600&display=swap" rel="stylesheet">'
    +'<style>body{font-family:"Noto Serif Telugu","Noto Sans Telugu","Nirmala UI","Gautami",Georgia,serif;max-width:740px;margin:32px auto;padding:0 16px;line-height:1.75;font-size:12pt;color:#111}'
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
