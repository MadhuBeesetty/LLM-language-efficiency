# Literature & Benchmark References

This document tracks relevant prior work, benchmarks, and empirical findings for **LLM-Language-Efficiency** (comparing English, Native-Script, and Romanized Indic prompts).

---

## 1. The Script Gap & Romanized Indic Evaluation

- **The Invisible Gap: Romanized Indic Generation Fails Where Automatic Metrics Succeed** (Sharma, Maheshwari, Meesala, & Beesetty, 2026 — `arXiv:2611.09085`)
  - Evaluates 4 LLMs on 142 OASST2 query–response pairs in Romanized Hindi, Telugu, and Kannada.
  - Shows that automatic metrics (BGE-M3, multilingual BERTScore) miss script spillage (Gemini) and English-only collapse / repetition loops (Ollama/Qwen), and differ from native-speaker judgments (1.43-point human gap vs. 0.004 BGE-M3 difference).
- **The Script Gap** (Khullar et al., 2025)
  - Studies real-world patient WhatsApp messages (83% Hindi and 73% Telugu in romanized script).
  - Demonstrates that LLMs handle native scripts reasonably well, but performance degrades noticeably on romanized/code-mixed inputs—with Dravidian languages (Telugu, Kannada) showing sharper drops than Hindi.
- **Indi-RomCoM**
  - Benchmark stress-testing LLMs on Romanized Indic-English instructions across code-mixing intensities, introducing **Register Defection Rate (RDR)** to measure language-switching and reasoning failures.
- **IndicLLM-Eval-Suite** (AI4Bharat & NVIDIA)
  - Evaluation suite targeting Indian languages across code-mixing, transliteration, native-script instruction following, and multilingual safety.
- **Aksharantar** (Madhani et al., 2023) & **Dakshina** (Roark et al., 2020)
  - Standard transliteration datasets covering Latin-to-native-script Indic processing.
- **Bhasha-Abhijnaanam / IndicLID**
  - Language identification benchmarks for classifying Indic text in both native script and user-generated romanization.
- **Native-Script Reasoning Benchmarks**:
  - **MILU** (Multi-task Indic Language Understanding Benchmark): 11 Indic languages across diverse domains.
  - **TeluguEval**: Human-curated reasoning benchmark for Telugu (math, science, law).
  - **IndicParam**: Graduate-level multiple-choice benchmark from UGC-NET exams in native scripts.

---

## 2. Tokenization Tax & Language Efficiency

- **Language Model Tokenizers Introduce Unfairness Between Languages** (Petrov et al., 2023)
  - Demonstrates that non-English languages—especially those using non-Latin scripts—require disproportionately more tokens than English under English-dominant BPE/WordPiece tokenizers.
- **Token Fragmentation & Cost/Latency Asymmetry**:
  - Non-Latin scripts (Devanagari, Telugu, Kannada, Arabic) can require **2x–6x+ more tokens** than English for identical semantic content, increasing both **API cost** (billed per token) and **generation latency** (more autoregressive decoding steps, higher Time-to-First-Token).
- **Transliteration / Romanization Trade-off**:
  - Romanizing non-Latin text into ASCII/Latin characters reduces token fragmentation and brings token counts closer to English baselines, but can degrade reasoning or semantic alignment when models lack strong cross-lingual representation for romanized orthography (which also lacks standardized spelling).

---

## 3. How This Project Extends Prior Work

Most existing studies evaluate **English vs. Native-Script** or **Transliteration** in isolation, often on structured/MCQ tasks. **LLM-Language-Efficiency** conducts a controlled **3-way comparison (English vs. Native-Script vs. Romanized)** on **open-ended, long-form OASST2 queries**, jointly measuring:
1. **Efficiency**: Input/output token counts, latency, and truncation rates.
2. **Compliance & Semantic Alignment**: Script adherence, English-copy/degeneration detection, and BGE-M3 similarity.
3. **Quality**: Blinded 3-way side-by-side LLM-as-a-Judge evaluation.
