# CivicLens Tech Stack Summary

## Web / UI
- **Streamlit**: dashboard framework (`streamlit run app.py`)

## Data I/O & Manipulation
- **polars**:  dataframes
- **numpy, scipy**:  numerical and sparse-matrix operations
- **openpyxl, xlrd**:  Excel reading/writing
- **pypdf**:  PDF text extraction
- **tabulate**:  table formatting

## Traditional ML (scikit-learn ecosystem)
- **scikit-learn**:  `TfidfVectorizer`, `CountVectorizer`, `LogisticRegression`, `NMF`, `LatentDirichletAllocation` (LDA), pipelines
- **joblib**:  model caching/serialization

## Deep Learning / Transformers (HuggingFace)
- **transformers, torch, sentence-transformers**:  used for:
  - **RoBERTa** sentiment (`cardiffnlp/twitter-roberta-base-sentiment-latest`)
  - **DistilBERT / DistilRoBERTa** sentiment (SST-2)
  - **Sentence-transformer embeddings** (`all-MiniLM-L6-v2`) for semantic similarity in clause matching and coordination detection

## Topic Modelling
- **BERTopic** (optional):  neural topic discovery
- **Gensim**:  LDA topic modelling
- **scikit-learn**:  NMF and LDA (fallbacks when BERTopic/Gensim aren't available)

## NLP Text Processing
- **spaCy**:  linguistic processing
- **NLTK**:  tokenization / text utilities

## Graph Analysis
- **networkx**:  used in coordination / similarity graph analysis

## Visualization
- **plotly**:  interactive charts
- **matplotlib**:  static plotting

## Reporting / LLM
- **Groq** API:  cloud LLM report generation (optional API key)
- **Ollama**:  local LLM report generation (e.g., `llama3.2`)
- **reportlab**:  PDF report generation
- **python-dotenv**:  environment variable loading (`.env`)

### Notes
- The sentiment pipeline offers five backends: **tfidf**, **bm25**, **roberta**, **distilroberta**, and **distilbert**:  with TF-IDF as the default.
- Topic discovery supports `lda`, `nmf`, `gensim`, and `bertopic` methods.
- Semantic embeddings via sentence-transformers are optional and fall back to TF-IDF/BM25 if unavailable.