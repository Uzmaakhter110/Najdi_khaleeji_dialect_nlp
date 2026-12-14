# Najdi & Khaleeji Dialectal NLP Bench

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Uzmaakhter110/Najdi_khaleeji_dialect_nlp/blob/main/Najdi_khaleeji_dialect_nlp.ipynb)

Arabic-English dialectal NLP prototype for **Najdi, Khaleeji, and Arabizi code-switched text** — combining deterministic Arabic text normalization, script/code-switch detection, transformer-based Named Entity Recognition (`CAMeLBERT-Mix NER`), bilingual translation support, PEFT LoRA adaptation config, and a production-ready **FastAPI + Docker** serving wrapper.

> **Project Scope:** Independent Applied AI / NLP R&D project built on open Arabic NLP pretrained models (`CAMeL-Lab`, `AraBERTv2`) and public dialectal NLP frameworks (`MADAR`, `OSACT-5`).

---

## Key Capabilities

- **Arabic & Code-Switch Preprocessing (`normalize_arabic_text`):** Strips Arabic diacritics (`tashkeel`), normalizes Alef (`أ إ آ → ا`), Ya (`ى → ي`), and Ta-Marbuta (`ة → ه`), and collapses character elongations while preserving embedded English tokens and numeric amounts.
- **Script & Dialect Mix Detection (`detect_script_mix`):** Classifies incoming text across **Gulf/Najdi Arabic + English Code-Switch**, **Arabizi + English Code-Switch**, **Arabic (Dialectal/MSA)**, and **English** with exact script ratio diagnostics.
- **Transformer NER (`CAMeL-Lab/bert-base-arabic-camelbert-mix-ner`):** Extracts structured entity spans (`PERS`, `LOC`, `ORG`, `MISC`) with confidence scores directly from dialectal and code-switched inputs.
- **Interactive Colab Sandbox & Bilingual Translation:** Supports interactive input testing in Google Colab with optional `deep-translator` integration.
- **Parameter-Efficient Fine-Tuning Config (`peft` LoRA):** Pre-configured `LoraConfig` (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["query", "value"]`) ready for `AraBERTv2` fine-tuning on MADAR parallel dialect splits.
- **Containerized API Serving:** Ready to deploy behind **FastAPI + Uvicorn + Docker** exposing `/health` and `/analyze`.

---

## Pipeline Architecture

```text
Raw Dialectal / Arabizi / Code-Switched Input
        │
        ▼
Arabic Normalization (Diacritics, Alef/Ya/Ta-Marbuta, Elongations)
        │
        ├──► Script & Code-Switch Classifier (Arabic / English / Arabizi Ratios)
        │
        └──► CAMeLBERT-Mix NER Head (Entity Span Extraction + Confidence Scores)
                        │
                        ▼
      Structured JSON Output + Latency Diagnostics (FastAPI / Docker)
```

---

## Sample Input & Output

**Input (Najdi + English Code-Switch):**
```text
يا هلا، حولت مبلغ 4,500 ريال عبر التحويل الفوري بس الـ transaction للحين pending وما وصلني إشعار.
```

**Normalized Output:**
```text
يا هلا، حولت مبلغ 4,500 ريال عبر التحويل الفوري بس الـ transaction للحين pending وما وصلني اشعار.
```

**Input (Arabizi + Khaleeji):**
```text
Salam, el order min el markaz ta2akhar 45 mins w el driver ma yirod 3ala el jawal, abgha refund.
```

---

## Repository Structure

```text
├── Najdi_khaleeji_dialect_nlp.ipynb   # Interactive Google Colab NLP, NER & LoRA notebook
├── main.py                            # FastAPI REST API microservice (/health, /analyze)
├── requirements.txt                   # Pinned Python dependencies
├── Dockerfile                         # Containerized deployment setup
└── README.md                          # Project overview, pipeline & quickstart
```

---

## Quickstart

### 1. Run in Google Colab (Zero Setup)
Click the **Open in Colab** badge at the top of this README and run all cells.

### 2. Run FastAPI Service Locally
```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
# Interactive Swagger UI: http://localhost:8000/docs
```

### 3. Run via Docker
```bash
docker build -t najdi-dialect-nlp .
docker run -p 8000:8000 najdi-dialect-nlp
```

### Sample API Call
```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "يا هلا، حولت مبلغ 4,500 ريال عبر التحويل الفوري بس الـ transaction للحين pending"
  }'
```

---

## Tech Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `CAMeLBERT-Mix NER` · `AraBERTv2` · `PEFT (LoRA)` · `deep-translator` · `FastAPI` · `Docker`

---

## Author

**Uzma Akthar** — Full Stack (RAG & Agentic) AI/ML Engineer  
- GitHub: [github.com/Uzmaakhter110](https://github.com/Uzmaakhter110)  
- LinkedIn: [linkedin.com/in/uzma-akhtar-4666b35a](https://www.linkedin.com/in/uzma-akhtar-4666b35a)  
- Email: `aiinfo365@gmail.com`
