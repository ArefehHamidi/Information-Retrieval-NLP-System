import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text)
    filtered_tokens = [lemmatizer.lemmatize(token.lower()) for token in tokens if token.isalnum() and token.lower() not in stop_words]
    return ' '.join(filtered_tokens)

def read_relevance_file(file_path):
    relevance_dict = {}
    with open(file_path, 'r') as file:
        query_number = None
        for line in file:
            line = line.strip()
            if line.startswith("Query"):
                query_number = int(line.split()[1])
                relevance_dict[query_number] = []
            elif "Relevant Refs:" in line:
                continue
            elif line and query_number is not None:
                documents = map(int, line.split())
                for doc in documents:
                    if doc == -1:
                        break
                    relevance_dict[query_number].append(doc)
    return relevance_dict

def read_document_file(file_path):
    document_data = {'Document Number': [], 'Document Text': []}
    with open(file_path, 'r') as file:
        document_number = None
        document_text = []
        for line in file:
            line = line.strip()
            if line.startswith("Document"):
                if document_number is not None:
                    document_data['Document Number'].append(document_number)
                    document_data['Document Text'].append(' '.join(document_text))
                document_number = int(line.split()[1])
                document_text = []
            elif line == "********************************************":
                continue
            else:
                document_text.append(line)
        if document_number is not None:
            document_data['Document Number'].append(document_number)
            document_data['Document Text'].append(' '.join(document_text))
    return pd.DataFrame(document_data)

def read_query_file(file_path):
    query_data = {'Document Number': [], 'Text': []}
    with open(file_path, 'r') as file:
        query_number = None
        query_text = []
        for line in file:
            line = line.strip()
            if line.isdigit():
                if query_number is not None:
                    query_data['Document Number'].append(query_number)
                    query_data['Text'].append(' '.join(query_text))
                query_number = int(line)
                query_text = []
            elif line.endswith('#'):
                query_text.append(line[:-1].strip())
                query_data['Document Number'].append(query_number)
                query_data['Text'].append(' '.join(query_text))
                query_number = None
                query_text = []
            else:
                query_text.append(line)
    return pd.DataFrame(query_data)

def calculate_cosine_similarity(query_vectors, document_vectors):
    similarity_scores = cosine_similarity(query_vectors, document_vectors)
    return similarity_scores

def calculate_tfidf(df, column_name):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df[column_name])
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=vectorizer.get_feature_names_out())
    tfidf_df.insert(0, 'Document Number', df['Document Number'])
    return tfidf_df

def read_file_and_extract_queries(file_path):
    data = {'Query': [], 'Relevant Refs': []}
    with open(file_path, 'r') as file:
        lines = file.readlines()
        query = None
        relevant_refs = []
                
        for line in lines:
            if line.startswith('Query'):
                if query is not None:
                    data['Query'].append(query)
                    data['Relevant Refs'].append(relevant_refs)
                    relevant_refs = []
                query = line.strip()
            elif line.startswith('-1'):
                data['Query'].append(query)
                data['Relevant Refs'].append(relevant_refs)
                relevant_refs = []
                query = None
            else:
                numbers = [int(num) for num in re.findall(r'\b\d+\b', line)]
                relevant_refs.extend(numbers[:-1])
                
        if query is not None and relevant_refs:
            data['Query'].append(query)
            data['Relevant Refs'].append(relevant_refs)

    df = pd.DataFrame(data)
    return df

def main():
    query_file_path = 'QUE.txt'
    document_file_path = 'Doc.txt'
    relevance_file_path = 'REL.txt'
    query_df = read_query_file(query_file_path)
    print("Query DataFrame:")
    print(query_df)
    document_df = read_document_file(document_file_path)
    print("\nDocument DataFrame:")
    print(document_df)
    relevance_df = read_file_and_extract_queries(relevance_file_path)
    print("\nRelevance DataFrame:")
    print(relevance_df)
    query_tfidf_df = calculate_tfidf(query_df, 'Text')
    print("\nTF-IDF for Queries:")
    print(query_tfidf_df)
    document_tfidf_df = calculate_tfidf(document_df, 'Document Text')
    print("\nTF-IDF for Documents:")
    print(document_tfidf_df)

    relevance_dict = read_relevance_file(relevance_file_path)
    query_df['Preprocessed Text'] = query_df['Text'].apply(preprocess_text)
    document_df['Preprocessed Text'] = document_df['Document Text'].apply(preprocess_text)
    vectorizer = TfidfVectorizer()
    query_vectors = vectorizer.fit_transform(query_df['Preprocessed Text'])
    document_vectors = vectorizer.transform(document_df['Preprocessed Text'])

    similarity_scores = calculate_cosine_similarity(query_vectors, document_vectors)

    for i, query_number in enumerate(query_df['Document Number']):
        similarity = similarity_scores[i]
        top_indices = similarity.argsort()[-10:][::-1]  
        top_documents = document_df.loc[top_indices, ['Document Number']]
        top_similarities = similarity[top_indices]

        print(f"\nTop 10 Cosine Similarities for Query {query_number}:")
        for doc_number, sim_score in zip(top_documents['Document Number'], top_similarities):
            print(f"Document {doc_number}: {sim_score:.4f}")

            
    total_recall = 0.0
    total_precision = 0.0
    total_f1 = 0.0

    for i, query_number in enumerate(query_df['Document Number']):
        similarity = similarity_scores[i]
        top_indices = similarity.argsort()[-10:][::-1]  
        top_documents = document_df.loc[top_indices, ['Document Number']]

        relevant_docs = relevance_dict.get(query_number, [])

        print(f"Top 10 documents for Query {query_number}:")
        print(top_documents['Document Number'].tolist())
        print(f"Relevant Documents: {relevant_docs}")

        retrieved_docs = top_documents['Document Number'].astype(int).tolist()
        true_positives = len(set(retrieved_docs) & set(relevant_docs))
        precision = true_positives / len(retrieved_docs) if retrieved_docs else 0.0
        recall = true_positives / len(relevant_docs) if relevant_docs else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0.0
        total_recall += recall
        total_precision += precision
        total_f1 += f1
        print(f"True Positives: {true_positives}")
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")

    total_queries = len(query_df)
    avg_recall = total_recall / total_queries
    avg_precision = total_precision / total_queries
    avg_f1 = total_f1 / total_queries

    print("\nAverage Metrics:")
    print(f"Average Precision: {avg_precision:.4f}")
    print(f"Average Recall: {avg_recall:.4f}")
    print(f"Average F1 Score: {avg_f1:.4f}")

if __name__ == "__main__":
    main()
