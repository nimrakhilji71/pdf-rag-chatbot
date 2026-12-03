
import os
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def extract_text(pdf_files):
    text = ""

    for pdf in pdf_files:
        reader = PdfReader(pdf)

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    return text


def split_text(text, chunk_size=800, overlap=150):
    chunks = []

    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def create_vector_store(chunks):
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(chunks)

    return vectorizer, vectors, chunks


def search_documents(question, vectorizer, vectors, chunks, top_k=3):
    query_vector = vectorizer.transform([question])
    similarities = cosine_similarity(query_vector, vectors).flatten()

    best_indices = similarities.argsort()[-top_k:][::-1]

    results = [
        chunks[i]
        for i in best_indices
        if similarities[i] > 0
    ]

    return results
