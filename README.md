🦷 OralCare-NLP: Clinical Dental & Oral-Systemic Health Triage Assistant

Author: Touba Shahzad Memon, Bachelor of Dental Surgery (BDS)
Focus: Preventive Dentistry, Oral-Systemic Health Informatics & Clinical Pre-Visit Triage

Overview

OralCare-NLP is an interactive Python and Streamlit application designed for dental patient education and preliminary pre-visit symptom screening.

The application combines clinical synonym normalization, bigram TF-IDF information retrieval, and rule-based keyword screening to explore common dental concerns and oral-systemic health connections.

Its content focuses on periodontal health, diabetes and cardiovascular health, aging, xerostomia, post-extraction care, and common oral symptoms.

Key Features

1. Clinical Synonym Normalization

Maps everyday patient expressions to relevant clinical terminology before information retrieval.

Examples:

* Bleeding gums → Gingival bleeding / gingivitis
* Dry mouth → Xerostomia / hyposalivation
* Cavities → Dental caries
* Pulled tooth → Tooth extraction

2. NLP-Based FAQ Retrieval

* Uses scikit-learn’s TF-IDF vectorization with unigrams and bigrams.
* Calculates cosine similarity to retrieve relevant answers from a curated dental FAQ dataset.
* Includes an adjustable preliminary similarity threshold.
* Suggests related clinical topics when relevant.

3. Rule-Based Symptom Screening

Uses keyword-based rules to identify selected symptom descriptions that may warrant:

* Emergency medical evaluation, such as breathing difficulty or rapidly progressing facial/neck swelling.
* Prompt dental or oral medicine assessment, such as persistent oral lesions or possible dental infections.

These rules are heuristic and are not clinically validated.

4. Interactive Chat Interface

* Streamlit-based conversational interface.
* Sample patient queries for quick exploration.
* Session-based conversation history.
* Categorized FAQ responses and related-topic suggestions.

Technology Stack

* Language: Python
* Application Framework: Streamlit
* Data Processing: NumPy
* NLP: scikit-learn
* Information Retrieval: TF-IDF and cosine similarity
* Text Processing: Python Regex
* Knowledge Base: JSON

Project Structure

OralCare-NLP/
│
├── app.py
├── faq_dataset.json
├── requirements.txt
└── README.md

Run Locally

Clone the repository:

git clone https://github.com/the-tsm-lab/OralCare-NLP-Triage.git

Navigate to the project directory:

cd OralCare-NLP-Triage

Install dependencies:

pip install -r requirements.txt

Launch the application:

streamlit run app.py

Limitations

* FAQ retrieval is based on lexical similarity rather than deep semantic understanding.
* Similarity scores are heuristic retrieval metrics, not measures of diagnostic accuracy.
* Symptom-screening rules rely on predefined keywords and may produce false positives or miss relevant symptoms.
* The application has not undergone clinical validation and should not be used to diagnose conditions or determine whether emergency care is unnecessary.

Disclaimer

OralCare-NLP is an educational academic project developed to demonstrate applications of natural language processing and clinical informatics in dentistry.

It is intended for patient education and pre-visit demonstration only. It does not replace professional dental or medical assessment, diagnosis, or treatment.

Author

Touba Shahzad Memon, BDS

Interested in preventive dentistry, oral-systemic health research, clinical informatics, and digital healthcare applications.
