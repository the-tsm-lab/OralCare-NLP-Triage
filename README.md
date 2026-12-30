# 🦷 OralCare-NLP: Clinical Dental & Oral-Systemic Health Triage Assistant

**Author:** Touba Shahzad Memon, Bachelor of Dental Surgery (BDS)  
**Focus:** Preventive Dentistry, Oral-Systemic Health Informatics & Clinical Pre-Visit Triage

## Overview
**OralCare-NLP** is an interactive Python/Streamlit clinical patient-education and pre-visit triage web application specializing in periodontal health, oral-systemic connections (diabetes, cardiovascular risk, aging), xerostomia, and post-operative dental care.

### Key Capabilities
* **Clinical Synonym Normalization:** Maps everyday patient phrasing (*"bleeding gums"*, *"dry mouth"*, *"sugar"*) to clinical terminology prior to bigram TF-IDF vectorization (`scikit-learn`).
* **Rule-Based Red-Flag Triage Escalation:** Intercepts acute maxillofacial infections, febrile swelling, dysphagia/breathing difficulty, and non-healing oral lesions (`>14 days`) with immediate clinical referral warnings.
* **Top-3 Related Topic Suggestions:** Surfaces adjacent clinical questions when cosine similarity falls in moderate confidence ranges.
