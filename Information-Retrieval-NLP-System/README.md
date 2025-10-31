# IR-NLP-System

This project implements an Information Retrieval (IR) system using Python and NLP techniques.

## Overview
The system reads queries, documents, and relevance files, preprocesses text (tokenization, stopwords removal, lemmatization), and computes TF-IDF vectors. It then calculates cosine similarity to retrieve the most relevant documents for each query. Precision, Recall, and F1 metrics are also computed.

## Key Concepts
- Text preprocessing using NLTK
- TF-IDF vectorization with scikit-learn
- Cosine similarity calculation
- Evaluation metrics: Precision, Recall, F1
- Handling multiple input files

## Requirements
```bash
pip install pandas scikit-learn nltk
Download NLTK resources:

python
Copy code
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
Usage
Place QUE.txt, Doc.txt, REL.txt, and main.py in the same folder.

Run the script:

bash
Copy code
python main.py
Output
Prints top 10 most similar documents for each query

Calculates Precision, Recall, and F1 scores

Displays TF-IDF matrices for both queries and documents