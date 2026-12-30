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

# --- LOAD KNOWLEDGE BASE ---
@st.cache_data
def load_faq_data():
    with open("faq_dataset.json", "r", encoding="utf-8") as f:
        return json.load(f)

faq_data = load_faq_data()

# --- CLINICAL SYNONYM NORMALIZER ---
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
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", " ", text.lower())
    for colloquial, clinical in CLINICAL_SYNONYMS.items():
        if colloquial in cleaned:
            cleaned += f" {clinical}"
    return " ".join(cleaned.split())

# --- RED-FLAG TRIAGE DETECTOR ---
RED_FLAG_PATTERNS = [
    ("difficulty breathing", "Airway / breathing difficulty"),
    ("trouble swallowing", "Dysphagia / difficulty swallowing"),
    ("difficulty swallowing", "Dysphagia / difficulty swallowing"),
    ("facial swelling", "Acute maxillofacial swelling"),
    ("swollen face", "Acute maxillofacial swelling"),
    ("fever", "Systemic febrile response"),
    ("uncontrolled bleeding", "Active hemorrhage"),
    ("won't stop bleeding", "Active hemorrhage"),
    ("2 weeks", "Non-healing mucosal lesion (>14 days)"),
    ("two weeks", "Non-healing mucosal lesion (>14 days)"),
    ("three weeks", "Non-healing mucosal lesion (>14 days)"),
    ("month", "Persistent mucosal lesion (>14 days)")
]

def check_red_flags(query: str):
    q_lower = query.lower()
    detected = [label for phrase, label in RED_FLAG_PATTERNS if phrase in q_lower]
    return list(dict.fromkeys(detected))

# --- SIDEBAR ---
with st.sidebar:
    st.title("🦷 OralCare-NLP")
    st.markdown("**Clinical Dental & Oral-Systemic Triage Assistant**")
    st.caption("Developed by Touba Shahzad Memon, BDS")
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
        "How do I prevent dry socket after extraction?",
        "I have facial swelling and fever with a toothache"
    ]
    for sq in sample_queries:
        if st.button(sq, use_container_width=True):
            st.session_state["prefill_query"] = sq

# --- MAIN CHAT INTERFACE ---
st.title("🦷 OralCare-NLP: Clinical Dental & Oral-Systemic Triage Assistant")
st.markdown(
    "Evidence-based patient education & pre-visit symptom triage combining **BDS clinical decision rules** with **bigram TF-IDF NLP retrieval**."
)

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hello! Ask a question about periodontal health, oral-systemic links (diabetes/cardiovascular/aging), xerostomia, post-extraction care, or oral symptoms.",
            "category": None,
            "confidence": None,
            "related": [],
            "red_flags": []
        }
    ]

# Build TF-IDF index
corpus = [preprocess_text(f"{item['question']} {item['synonyms']}") for item in faq_data]
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(corpus)

# Render chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg.get("red_flags"):
            st.error(
                f"🚨 **URGENT CLINICAL RED FLAG DETECTED ({', '.join(msg['red_flags'])}):** "
                "These symptoms require immediate in-person evaluation by a dentist, oral surgeon, or emergency medical facility. Do not rely on automated guidance."
            )
        st.markdown(msg["content"])
        if msg.get("category"):
            st.caption(f"📂 Category: **{msg['category']}** | TF-IDF Similarity Score: `{msg['confidence']:.2f}`")
        if msg.get("related"):
            st.markdown("**Related Clinical Topics:**")
            for rel_q in msg["related"]:
                st.markdown(f"- *{rel_q}*")

# Handle user input (from chat box or sidebar sample button)
prompt = st.chat_input("Type your dental or oral-systemic health question...")
if "prefill_query" in st.session_state:
    prompt = st.session_state.pop("prefill_query")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    red_flags = check_red_flags(prompt)
    processed_q = preprocess_text(prompt)
    q_vec = vectorizer.transform([processed_q])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()

    ranked_indices = np.argsort(sims)[::-1]
    best_idx = int(ranked_indices[0])
    best_score = float(sims[best_idx])

    if best_score >= 0.12:
        matched = faq_data[best_idx]
        related_qs = [
            faq_data[int(idx)]["question"]
            for idx in ranked_indices[1:3]
            if sims[int(idx)] >= 0.08
        ]
        response_text = f"**{matched['question']}**\n\n{matched['answer']}"
        cat = matched["category"]
    else:
        response_text = (
            "I could not find a high-confidence match in the current clinical FAQ base. "
            "Please try rephrasing or ask about **bleeding gums, diabetes & periodontitis, dry mouth, tooth extraction care, or persistent mouth ulcers**."
        )
        cat = None
        related_qs = [faq_data[int(idx)]["question"] for idx in ranked_indices[:2]]

    with st.chat_message("assistant"):
        if red_flags:
            st.error(
                f"🚨 **URGENT CLINICAL RED FLAG DETECTED ({', '.join(red_flags)}):** "
                "These symptoms require immediate in-person evaluation by a dentist, oral surgeon, or emergency medical facility. Do not rely on automated guidance."
            )
        st.markdown(response_text)
        if cat:
            st.caption(f"📂 Category: **{cat}** | TF-IDF Similarity Score: `{best_score:.2f}`")
        if related_qs:
            st.markdown("**Related Clinical Topics:**")
            for rq in related_qs:
                st.markdown(f"- *{rq}*")

    st.session_state["messages"].append({
        "role": "assistant",
        "content": response_text,
        "category": cat,
        "confidence": best_score,
        "related": related_qs,
        "red_flags": red_flags
    })

st.divider()
st.caption(
    "Academic & clinical informatics prototype developed by Touba Shahzad Memon (BDS) for patient education and pre-visit triage demonstration only; not a substitute for professional medical/dental diagnosis."
)
