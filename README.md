
# Job–Candidate Matching Engine

An NLP-based job–candidate matching system developed as part of the NLP Practical Assessment (SoSe 2026).

The project explores how traditional NLP techniques, Word2Vec embeddings, skill matching, and machine learning models can be combined to rank candidates against job descriptions and analyse recruiter feedback.

## 1. Project Overview

Recruitment involves comparing large numbers of candidate profiles against job requirements. This project develops a prototype matching engine that:

- Preprocesses job descriptions and candidate CVs.
- Represents text using TF-IDF and custom-trained Word2Vec embeddings.
- Extracts and matches technical skills using a manually developed skill lexicon.
- Ranks candidates according to their relevance to a job description.
- Classifies job–candidate pairs using a Support Vector Machine and a neural network.
- Performs sentiment analysis on recruiter-style feedback.
- Provides a runnable Jupyter Notebook demonstration.

The system uses traditional NLP and machine learning techniques. Pretrained transformer or LLM embeddings are not used in the core matching pipeline.

## 2. Dataset

The project uses the English CV and job-description data from the **Djinni Recruitment Dataset**.

**Original dataset:** [Stereotypes-in-LLMs/recruitment-dataset](https://github.com/Stereotypes-in-LLMs/recruitment-dataset)

**Associated research paper:** Drushchak & Romanyshyn (2024), [ACL Anthology](https://aclanthology.org/2024.unlp-1.2/).

### Selected Data

- 1,500 candidate profiles selected from 25 categories.
- 6 job descriptions covering Data Engineer, Data Analyst, Data Science, DevOps, HR, and Sales.
- 9,000 job-description–candidate pairs.
- 360 positive and 8,640 negative labels.

The labels are based on whether the candidate's dataset category matches the job description's category. They are proxy labels, not actual recruiter decisions.

The repository includes the selected and processed datasets used in the experiments. The original full dataset is not included because of its size.

## 3. Project Methodology

### C1 – Data Preprocessing

- HTML, URLs, and Markdown formatting removal.
- Tokenisation and lemmatisation using spaCy.
- Lowercasing and punctuation cleaning.
- Stopword removal while retaining negation terms.
- Skill and experience extraction.

### C2 – Text Representation

Two main text representation approaches were investigated.

**TF-IDF**
- Converts text into weighted numerical features.
- Used as a baseline for semantic matching and classification.

**Word2Vec**
- Custom-trained CBOW and Skip-gram models.
- Tested different embedding dimensions and context window sizes.
- Used mean and TF-IDF-weighted mean pooling to generate document representations.

### C3 – Skill Matching

A manually developed skill lexicon was used to identify and match technical skills.

- Canonical skill names and aliases.
- Levenshtein distance.
- Character trigram Jaccard similarity.
- Combined fuzzy matching with a threshold of 0.70.

### C4 – Candidate Ranking

Three ranking configurations were evaluated:

1. TF-IDF.
2. Word2Vec Mean.
3. TF-IDF + Skill Matching.

The hybrid approach combines semantic similarity and skill matching using a weighted scoring method.

### C5 – Support Vector Machine

A linear SVM classifier was implemented from scratch using mini-batch subgradient descent, class-weighted hinge loss, and L2 regularisation.

A scikit-learn LinearSVC model was used as a benchmark.

### C6 – Neural Network

A feed-forward neural network was implemented using PyTorch.

Architecture:

`202 → 64 → 1`

The model uses:

- ReLU activation.
- Binary Cross-Entropy with Logits.
- Adam optimiser.
- Early checkpoint selection based on validation performance.

### C7 – Sentiment Analysis

A binary sentiment classifier was developed to classify recruiter-style feedback as positive or negative.

The experiments compare:

- SVM with TF-IDF.
- SVM with Word2Vec.
- Neural network with TF-IDF.
- Neural network with Word2Vec.

The feedback messages were AI-generated for this experimental task, rather than collected from real recruiters.

## 4. Evaluation Results

### Candidate Ranking

Evaluation was performed on a held-out test set containing 225 candidates per job description.

| Metric | TF-IDF | Word2Vec Mean | TF-IDF + Skills |
|---|---:|---:|---:|
| Precision@5 | 0.4000 | 0.1333 | 0.3667 |
| Recall@5 | 0.2222 | 0.0741 | 0.2037 |
| Precision@10 | 0.2667 | 0.1167 | 0.3167 |
| Recall@10 | 0.2963 | 0.1296 | 0.3519 |
| MAP | 0.3076 | 0.1462 | 0.3364 |
| NDCG@10 | 0.3344 | 0.1347 | 0.3590 |
| MRR | 0.6042 | 0.3309 | 0.5516 |

The TF-IDF + Skills configuration achieved the best MAP, NDCG@10, Precision@10, and Recall@10.

### Classification

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Custom SVM | 0.8200 | 0.5800 |
| Neural Network | 0.9667 | 0.7545 |

The neural network achieved better overall classification performance, while the SVM achieved higher positive-class recall.

### Sentiment Analysis

| Model | Features | Macro-F1 |
|---|---|---:|
| SVM | TF-IDF | 1.0000 |
| SVM | Word2Vec | 0.9795 |
| Neural Network | TF-IDF | 1.0000 |
| Neural Network | Word2Vec | 1.0000 |

These high sentiment scores should be interpreted cautiously because the feedback messages were synthetically generated and may contain clear sentiment cues.

## 5. Repository Structure

```text
job-candidate-matching-engine/
│
├── artifacts/
│   ├── candidates.joblib
│   ├── feature_scaler.joblib
│   ├── shortlist_nn.pt
│   ├── skill_keywords.joblib
│   ├── skill_lexicon.joblib
│   └── word2vec_cbow.model
│
├── working_dataset/
│   ├── processed/
│   ├── rankings/
│   ├── sentiment/
│   ├── feedback_candidates.csv
│   ├── labelled_jd_cv_pairs.csv
│   ├── selected_jds.csv
│   └── selected_profiles.csv
│
├── dataset_exploration.ipynb
├── demo.ipynb
├── requirements.txt
└── README.md
```

## 6. Installation and Setup

### Prerequisites

- Python 3.12
- pip
- Git

### Step 1 – Clone the Repository

```bash
git clone https://github.com/SyedAfnanHasan/job-candidate-matching-engine.git
cd job-candidate-matching-engine
```

### Step 2 – Create a Virtual Environment

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 3 – Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `demo.ipynb` in the Jupyter interface.


## 7. Running the Demo

The `demo.ipynb` notebook demonstrates the candidate matching workflow.

It uses the saved model artifacts and candidate profiles to:

1. Load the trained models and supporting artifacts.
2. Accept a new job description.
3. Process the job description.
4. Calculate semantic similarity and skill matching scores.
5. Predict positive-class probabilities using the trained neural network.
6. Rank the 1,500 candidate profiles.

### Providing a Job Description

When you run the notebook, the final cell allows you to enter a job description.

For example:

```python
# Enter a job description here.
jd_input = """
We are looking for a Data Analyst with 3 years of experience.
Strong SQL, Python, Excel and Tableau skills are required.
Experience with data analysis, reporting and dashboards is desirable.
"""
```

You can replace this example with any job description you want to test.

Run the notebook cells in order using **Run → Run All Cells**. When the final cell executes, the system processes the provided job description and displays the ranked candidates.

The output includes candidate information, semantic similarity, skill matching scores, classifier probabilities, and ranked candidates.

**Important:** The classifier probability represents the model's predicted probability for the proxy positive class. It should not be interpreted as the probability that a real recruiter will select a candidate.


## 8. Reproducibility

The project uses fixed random seeds (42) for the main experiments.

Saved model artifacts are provided in the `artifacts/` directory, while the selected and processed datasets are provided in `working_dataset/`.

The demo was tested in a separate cloned repository using a fresh Python virtual environment and the dependencies listed in `requirements.txt`.

## 9. Limitations

- Category-based labels are proxies and do not represent real recruitment decisions.
- The dataset contains a limited number of selected job descriptions and candidate profiles.
- Word2Vec mean pooling loses some word-order information.
- Fuzzy skill matching can miss certain aliases and abbreviations.
- AI-generated sentiment feedback may not represent the complexity of real recruiter feedback.
- The system is an academic prototype and should not be used as an automated hiring decision system.

## 10. Author

Developed as an individual project for the **NLP Practical Assessment – SoSe 2026**.

**GitHub:** [SyedAfnanHasan](https://github.com/SyedAfnanHasan)
