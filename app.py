import json
import re
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="OralCare-NLP | Clinical Dental & Oral-Systemic Triage Assistant",
    page_icon="🦷",
    layout="wide"
)

# --- LOAD & VALIDATE KNOWLEDGE BASE ---
@st.cache_data
def load_faq_data():
    with open("faq_dataset.json", "r", encoding="utf-8") as f:
        return json.load(f)

try:
    faq_data = load_faq_data()
except Exception as e:
    st.error(f"Failed to load faq_dataset.json: {e}")
    st.stop()

if not isinstance(faq_data, list) or not faq_data:
    st.error("The FAQ knowledge base is empty or invalid.")
    st.stop()

required_fields = {"question", "synonyms", "answer", "category"}
for i, item in enumerate(faq_data):
    if not isinstance(item, dict) or not required_fields.issubset(item):
        st.error(f"FAQ record {i + 1} is missing required fields.")
        st.stop()

# --- TEXT NORMALIZATION & NEGATION-AWARE TRIAGE ---
def normalize_text(text: str) -> str:
    t = text.lower()
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        t = t.replace(a, b)
    t = re.sub(r"\b(can|won|don|doesn|didn)\s?t\b", lambda m: m.group(1) + "'t", t)
    return " ".join(t.split())

NEG_PATTERN = re.compile(
    r"\b(no|not|without|never|denies|free of|don't have|do not have|doesn't have|does not have|didn't have|have no|has no)\b(?:\W+\w+){0,3}\W*$"
)

def is_negated(text: str, start: int) -> bool:
    return bool(NEG_PATTERN.search(text[max(0, start - 40):start]))

NOUNS = r"(?:face|facial|neck|jaw|tongue|throat)"
EMERGENCY_PATTERNS = [
    (r"\b(?:can't|cannot|can not|unable to|hard to|trouble|difficulty|struggling to)\s+(?:breathe|breathing)\b", "Breathing difficulty"),
    (r"\bshort(?:ness)? of breath\b", "Breathing difficulty"),
    (r"\b(?:can't|cannot|can not|unable to|hard to|trouble|difficulty)\s+(?:swallow|swallowing)\b", "Difficulty swallowing"),
    (rf"\b{NOUNS}\b(?:\W+\w+){{0,4}}?\W+(?:swollen|swelling|swelled)\b", "Face / neck / jaw / tongue swelling"),
    (rf"\b(?:swollen|swelling|swelled)\b(?:\W+\w+){{0,4}}?\W+\b{NOUNS}\b", "Face / neck / jaw / tongue swelling"),
    (r"\bswelling\b(?:\W+\w+){{0,4}}?\W+(?:rapidly|quickly|fast|spreading|getting worse)\b", "Rapidly progressing swelling"),
    (r"\b(?:uncontrolled|heavy|severe|profuse)\s+bleeding\b", "Uncontrolled bleeding"),
    (r"\bbleeding\b(?:\W+\w+){{0,6}?\W+(?:won't|will not|not|can't|cannot)\s+(?:stop|stopping)\b", "Uncontrolled bleeding"),
    (r"\b(?:can't|cannot|won't|will not)\s+stop\w*\s+(?:the\s+)?bleeding\b", "Uncontrolled bleeding"),
]

LESION_PATTERN = r"(?:ulcers?|sores?|lesions?|patch(?:es)?|lumps?|growths?|pain|bleeding)"
INFECTION_PATTERNS = [
    (r"\b(?:pus|abscess|draining)\b", "Possible localized dental infection"),
    (r"\b(?:fever|febrile|chills)\b", "Possible systemic infection"),
    (r"\b(?:can't|cannot|unable to|trouble|difficulty)\s+(?:open|opening)\s+(?:my\s+)?(?:mouth|jaw)\b", "Trouble opening mouth (possible deep infection)"),
]

WORDNUM = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "couple": 2, "few": 3
}
UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
DUR_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?|" + "|".join(WORDNUM) + r")(?:\s+of)?\s*(days?|weeks?|months?|years?)\b")

def longest_duration_days(text: str) -> float:
    best = 0.0
    for m in DUR_PATTERN.finditer(text):
        n = m.group(1)
        n = float(n) if n[0].isdigit() else WORDNUM[n]
        best = max(best, n * UNIT_DAYS[m.group(2).rstrip("s")])
    return best

def check_triage_flags(query: str):
    q = normalize_text(query)
    emerg, urgent = [], []
    for pat, label in EMERGENCY_PATTERNS:
        for m in re.finditer(pat, q):
            if not is_negated(q, m.start()):
                emerg.append(label)
                break
    lesion_hit = any(not is_negated(q, m.start()) for m in re.finditer(r"\b" + LESION_PATTERN + r"\b", q))
    if lesion_hit and longest_duration_days(q) >= 14:
        urgent.append("Symptom/lesion lasting 2 weeks or more")
    for pat, label in INFECTION_PATTERNS:
        for m in re.finditer(pat, q):
            if not is_negated(q, m.start()):
                urgent.append(label)
                break
    return list(dict.fromkeys(emerg)), list(dict.fromkeys(urgent))

# --- CLINICAL SYNONYM NORMALIZER (WORD-BOUNDARY SAFE) ---
CLINICAL_SYNONYMS = {
    "bleeding gums": "bleeding gums gingival hemorrhage gingivitis",
    "dry mouth": "dry mouth xerostomia hyposalivation",
    "sugar": "diabetes blood sugar glycemic",
    "heart": "cardiovascular heart cardiac",
    "ulcer": "ulcer sore lesion leukoplakia",
    "canker sore": "ulcer sore lesion aphthous",
    "pulled tooth": "tooth extraction removal socket",
    "wisdom tooth": "third molar extraction surgery",
    "cavity": "caries tooth decay",
    "cavities": "caries tooth decay"
}

def preprocess_text(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", " ", normalize_text(text))
    for colloquial, clinical in CLINICAL_SYNONYMS.items():
        if re.search(r"\b" + re.escape(colloquial) + r"\b", cleaned):
            cleaned += f" {clinical}"
    return " ".join(cleaned.split())

# --- SIDEBAR ---
with st.sidebar:
    st.title("🦷 OralCare-NLP")
    st.markdown("**Clinical Dental & Oral-Systemic Triage Assistant**")
    st.caption("Developed by Touba Shahzad Memon, BDS")
    st.divider()

    st.markdown("### Retrieval Configuration")
    sim_threshold = st.slider(
        "Preliminary TF-IDF Similarity Cutoff",
        min_value=0.10, max_value=0.40, value=0.18, step=0.02,
        help="Heuristic cosine-similarity cutoff (not a validated accuracy or clinical confidence measure)."
    )

    st.divider()
    st.markdown("### Clinical Domains Covered")
    categories = sorted(list({item["category"] for item in faq_data}))
    for cat in categories:
        st.markdown(f"- {cat}")

    st.divider()
    st.markdown("### Sample Patient Queries")
    sample_queries = [
        "How does gum disease affect diabetes?",
        "Why do my gums bleed when brushing?",
        "What causes chronic dry mouth?",
        "My mouth has had a sore ulcer for 20 days",
        "I have facial swelling and difficulty swallowing"
    ]
    for sq in sample_queries:
        if st.button(sq, use_container_width=True):
            st.session_state["prefill_query"] = sq

# --- MAIN CHAT INTERFACE ---
st.title("🦷 OralCare-NLP: Clinical Dental & Oral-Systemic Triage Assistant")
st.markdown(
    "Educational patient-education & pre-visit symptom triage prototype combining **two-tier BDS keyword triage rules** with **bigram TF-IDF NLP retrieval**."
)
st.warning(
    "**Educational Prototype Only:** This tool uses preliminary keyword rules and does not diagnose dental or medical conditions. "
    "It can miss symptoms or produce false alarms. Seek prompt professional assessment for concerning symptoms, and emergency medical care immediately for breathing difficulty or rapidly progressing facial/neck swelling."
)

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hello! Ask a question about periodontal health, oral-systemic links (diabetes/cardiovascular/aging), xerostomia, post-extraction care, or oral symptoms.",
            "category": None,
            "similarity": None,
            "related": [],
            "emergency_flags": [],
            "dental_flags": []
        }
    ]

# Build TF-IDF index
corpus = [preprocess_text(f"{item['question']} {item['synonyms']}") for item in faq_data]
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(corpus)

# Render chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg.get("emergency_flags"):
            st.error(
                f"🚨 **EMERGENCY MEDICAL EVALUATION ADVISED ({', '.join(msg['emergency_flags'])}):** "
                "Breathing difficulty, inability to swallow, uncontrolled bleeding, or rapidly progressing facial/neck swelling requires immediate emergency medical evaluation."
            )
        if msg.get("dental_flags"):
            st.warning(
                f"⚠️ **PROMPT DENTAL / ORAL MEDICINE ASSESSMENT ADVISED ({', '.join(msg['dental_flags'])}):** "
                "Fever with suspected dental infection, localized abscess, or persistent oral lesions (≥ 14 days) require timely in-person professional assessment."
            )
        st.markdown(msg["content"])
        if msg.get("category"):
            st.caption(f"📂 Category: **{msg['category']}** | TF-IDF Similarity Score: `{msg['similarity']:.2f}` *(Heuristic retrieval metric, not clinical confidence)*")
        if msg.get("related"):
            st.markdown("**Related Clinical Topics:**")
            for rel_q in msg["related"]:
                st.markdown(f"- *{rel_q}*")

# Handle user input
prompt = st.chat_input("Type your dental or oral-systemic health question...")
if "prefill_query" in st.session_state:
    prompt = st.session_state.pop("prefill_query")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    emergency_flags, dental_flags = check_triage_flags(prompt)
    processed_q = preprocess_text(prompt)
    q_vec = vectorizer.transform([processed_q])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()

    ranked_indices = np.argsort(sims)[::-1]
    best_idx = int(ranked_indices[0])
    best_score = float(sims[best_idx])

    if emergency_flags:
        response_text = "Please seek emergency medical care now. This tool cannot assist with acute emergency symptoms."
        cat, related_qs = None, []
    elif best_score >= sim_threshold:
        matched = faq_data[best_idx]
        related_qs = [
            faq_data[int(idx)]["question"]
            for idx in ranked_indices[1:3]
            if sims[int(idx)] >= max(0.10, sim_threshold - 0.06)
        ]
        response_text = f"**{matched['question']}**\n\n{matched['answer']}"
        cat = matched["category"]
    else:
        response_text = (
            f"No curated FAQ met the similarity cutoff (`{best_score:.2f} < {sim_threshold:.2f}`). "
            "Try asking about **bleeding gums, diabetes & periodontitis, dry mouth, tooth extraction care, or persistent mouth ulcers**."
        )
        cat = None
        related_qs = [faq_data[int(idx)]["question"] for idx in ranked_indices[:2]]

    with st.chat_message("assistant"):
        if emergency_flags:
            st.error(
                f"🚨 **EMERGENCY MEDICAL EVALUATION ADVISED ({', '.join(emergency_flags)}):** "
                "Breathing difficulty, inability to swallow, uncontrolled bleeding, or rapidly progressing facial/neck swelling requires immediate emergency medical evaluation."
            )
        if dental_flags:
            st.warning(
                f"⚠️ **PROMPT DENTAL / ORAL MEDICINE ASSESSMENT ADVISED ({', '.join(dental_flags)}):** "
                "Fever with suspected dental infection, localized abscess, or persistent oral lesions (≥ 14 days) require timely in-person professional assessment."
            )
        st.markdown(response_text)
        if cat:
            st.caption(f"📂 Category: **{cat}** | TF-IDF Similarity Score: `{best_score:.2f}` *(Heuristic retrieval metric, not clinical confidence)*")
        if related_qs:
            st.markdown("**Related Clinical Topics:**")
            for rq in related_qs:
                st.markdown(f"- *{rq}*")

    st.session_state["messages"].append({
        "role": "assistant",
        "content": response_text,
        "category": cat,
        "similarity": best_score,
        "related": related_qs,
        "emergency_flags": emergency_flags,
        "dental_flags": dental_flags
    })

st.divider()
st.caption(
    "Academic & clinical informatics prototype developed by Touba Shahzad Memon (BDS) for patient education and pre-visit triage demonstration only; not a substitute for professional medical/dental diagnosis."
)
