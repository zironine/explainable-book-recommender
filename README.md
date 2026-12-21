# Explainable Book Retrieval and Recommendation System

An Information Retrieval project that allows users to search for books using natural-language queries. The system implements two classical retrieval models, **TF-IDF** and **BM25**, and provides explanations for the retrieved results through matching terms and separate title and description scores.

A Streamlit interface makes the system accessible through a simple web application, with search, filtering, book details, recommendations, and dataset statistics.

## Project Overview

Finding a book based on its title or a description of its content can be difficult when a collection contains thousands of books. This project addresses that problem by implementing an explainable information retrieval system over a collection of Goodreads book descriptions.

Instead of relying on pretrained retrieval models or external search services, the project implements the main retrieval components using classical Information Retrieval techniques.

### Main Features

- Search books using natural-language queries.
- Two retrieval models: TF-IDF and BM25.
- Separate inverted indexes for book titles and descriptions.
- Combined ranking using title and description scores.
- Higher importance assigned to title matches.
- Explainability through matched terms and field-specific scores.
- Genre filtering and adjustable number of results.
- Book details and similar-book recommendations.
- Dataset and retrieval statistics dashboard.
- Evaluation using manually assigned relevance judgments.

## Dataset

The project uses the **Goodreads Book Descriptions** dataset.

- **Source:** [Goodreads Book Descriptions – Zenodo](https://zenodo.org/records/7555256)
- **Processed collection:** 33,580 books.
- **Main fields:** Book ID, title, description, and genre.

The original dataset contains book descriptions and genre labels. It was processed and organized into a structured CSV file for indexing and retrieval.

The processed dataset is stored at:

`data/processed/books.csv`

## System Architecture

The system follows a classical Information Retrieval pipeline:

1. **Data loading:** Load and validate the processed book collection.
2. **Preprocessing:** Normalize and tokenize titles and descriptions.
3. **Indexing:** Build separate inverted indexes for titles and descriptions.
4. **Retrieval:** Calculate relevance scores using TF-IDF or BM25.
5. **Ranking:** Combine title and description scores to rank candidate books.
6. **Explainability:** Display matching terms and score information.
7. **Evaluation:** Measure retrieval performance using relevance judgments.

## Text Preprocessing

Before indexing, book titles and descriptions pass through a preprocessing pipeline.

The implemented steps include:

- Unicode normalization using NFKC.
- Conversion to lowercase.
- Whitespace normalization.
- Tokenization using regular expressions.
- English stopword removal using NLTK.
- Word stemming using the Porter Stemmer.

The same preprocessing procedure is applied to queries to ensure consistency between indexed documents and user searches.

## Inverted Indexing

Two independent inverted indexes are constructed:

- **Title index:** Stores terms appearing in book titles.
- **Description index:** Stores terms appearing in book descriptions.

Each index maintains term postings and document-related information, including term frequencies, document frequencies, and document lengths.

Keeping the indexes separate allows the retrieval system to calculate title and description relevance independently.

## Retrieval Models

### 1. TF-IDF

TF-IDF (Term Frequency–Inverse Document Frequency) assigns weights to terms based on their frequency in a document and their rarity across the collection.

The system uses:

\[
IDF(t)=\log\left(\frac{N+1}{DF(t)+1}\right)+1
\]

where:
- \(N\) is the number of documents.
- \(DF(t)\) is the number of documents containing term \(t\).

Document and query vectors are compared using cosine similarity.

### 2. BM25

BM25 is a probabilistic ranking model that considers term frequency, inverse document frequency, and document-length normalization.

The implementation uses the following parameters:

| Parameter | Value |
|---|---:|
| \(k_1\) | 1.5 |
| \(k_2\) | 100 |
| \(b\) | 0.75 |

The implementation also accounts for query-term frequency.

### Combining Title and Description Scores

Both retrieval models calculate scores independently for titles and descriptions.

The final ranking score is calculated using:

\[
Score(d,q)=0.6 \times TitleScore(d,q)
+0.4 \times DescriptionScore(d,q)
\]

This weighting gives book titles greater importance while still considering the content of their descriptions.

Exact title matches are also prioritized to improve searches where users already know the book title.

## Explainability

The system provides more than a ranked list of books. It also exposes information that helps users understand why a book was retrieved.

For each result, the application can display:

- The final retrieval score.
- The title score.
- The description score.
- Terms matched in the title.
- Terms matched in the description.

This makes the retrieval process easier to inspect and understand.

## Evaluation

The system is evaluated using a set of **20 manually created search queries** and **317 query-book relevance judgments**.

Each judged book receives a relevance grade from 0 to 4:

- 0: Not relevant.
- 1: Slightly relevant.
- 2: Partially relevant.
- 3: Relevant.
- 4: Highly relevant.

The following metrics are used:

- **Precision@5:** Proportion of relevant books among the first five results.
- **Recall@5:** Proportion of relevant books retrieved among the first five results.
- **F1@5:** Harmonic mean of Precision@5 and Recall@5.
- **MAP@10:** Mean Average Precision at rank 10.
- **nDCG@5:** Measures ranking quality while considering graded relevance.

### Evaluation Results

| Metric | TF-IDF | BM25 |
|---|---:|---:|
| Precision@5 | 0.8700 | 0.8700 |
| Recall@5 | 0.3276 | 0.3239 |
| F1@5 | 0.4677 | 0.4646 |
| MAP@10 | 0.5822 | 0.5823 |
| nDCG@5 | 0.6557 | 0.6477 |

The results show that both models achieve similar performance on the evaluated queries. TF-IDF performs slightly better in Recall@5, F1@5, and nDCG@5, while BM25 obtains a marginally higher MAP@10.

These results are based on the manually judged query-book pairs and do not represent exhaustive judgments over the entire collection.

## Streamlit Application

The project includes a Streamlit web interface that allows users to interact with the retrieval system.

The application provides:

- Search functionality.
- TF-IDF and BM25 model selection.
- Adjustable result count.
- Genre filtering.
- Book information and retrieval explanations.
- Similar-book recommendations.
- Dataset and retrieval statistics.

To launch the application:

```bash
streamlit run app/app.py
```

## Project Structure

```text
explainable-book-recommender/
│
├── app/
│   └── app.py
│
├── data/
│   ├── processed/
│   │   └── books.csv
│   └── evaluation/
│       ├── judgments_template.csv
│       └── model_comparison.csv
│
├── demos/
│   ├── demo_preprocessing.py
│   ├── demo_inverted_index.py
│   └── demo_retrieval.py
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   │   └── text_processor.py
│   ├── indexing/
│   │   └── inverted_index.py
│   ├── retrieval/
│   │   ├── tfidf.py
│   │   ├── bm25.py
│   │   ├── similarity.py
│   │   └── search_engine.py
│   └── evaluation/
│       ├── metrics.py
│       └── queries.py
│
├── tests/
│   ├── test_inverted_index.py
│   ├── test_real_dataset.py
│   ├── test_tfidf.py
│   ├── test_bm25.py
│   ├── test_similarity.py
│   ├── test_search_engine.py
│   ├── test_evaluation.py
│   └── evaluate_models.py
│
├── requirements.txt
└── README.md
```

*Note: This structure highlights the main project files. Additional scripts and configuration files may also be present.*

## Installation and Setup

### Requirements

- Python 3.10 or later.
- pip.
- Git.

### 1. Clone the repository

```bash
git clone https://github.com/zironine/explainable-book-recommender.git
cd explainable-book-recommender
```

### 2. Create a virtual environment

```bash
python3 -m venv irenv
```

Activate it:

**Linux:**

```bash
source irenv/bin/activate
```

**Windows:**

```bash
irenv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK stopwords

```bash
python -m nltk.downloader stopwords
```

### 5. Prepare the dataset

Make sure the processed dataset is available at:

```text
data/processed/books.csv
```

If it is not included in the repository, download the original dataset from the source above and run the project's data preparation scripts.

### 6. Run the application

```bash
streamlit run app/app.py
```

## Running Demonstrations and Tests

The project includes demonstration scripts for the main components.

Run them from the repository root using Python's module execution:

```bash
python3 -m demos.demo_preprocessing
python3 -m demos.demo_inverted_index
python3 -m demos.demo_retrieval
```

To test the real dataset and indexing:

```bash
python3 -m tests.test_real_dataset
```

To evaluate and compare the retrieval models:

```bash
python3 -m tests.evaluate_models
```

## Technologies Used

- **Python:** Main programming language.
- **Pandas:** Dataset loading and manipulation.
- **NLTK:** Stopword removal and stemming.
- **NumPy:** Numerical calculations.
- **Streamlit:** Interactive web application.
- **Scikit-learn:** Supporting machine-learning utilities, where used.
- **Git and GitHub:** Version control and collaboration.

## Limitations and Future Improvements

Some limitations and possible improvements include:

- Expanding the manually judged evaluation dataset.
- Improving the handling of duplicated descriptions.
- Supporting additional languages.
- Exploring phrase matching and more advanced query processing.
- Tuning retrieval parameters and title-description weights.
- Comparing the classical retrieval models with additional approaches.

## Authors

**Kechacha Nihad**  
**Manamani Soundous**

Computer Science Department  
Ferhat Abbas Sétif 1 University

**Course:** Information Retrieval  
**Instructor:** Fouzi Harrag

---

*This project was developed as part of the Information Retrieval course to apply fundamental concepts such as text preprocessing, inverted indexing, document ranking, explainability, and retrieval evaluation.*
