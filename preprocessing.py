import pandas as pd
import numpy as np
import re
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
import os

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_FILE = "youtube_comments_raw.csv"
OUTPUT_FILE = "youtube_comments_processed.csv"

# Ensure NLTK resources are downloaded
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading NLTK resources...")
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')

# Load Spacy Model (Indonesian or English depending on your data, using English small for now as requested in requirements)
# For Indonesian specifically, 'xx_ent_wiki_sm' or specific ID models are better, but we'll stick to standard en/multilingual if needed.
# Since the topic is Indonesian, we should ideally use an Indonesian stopword list.
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Spacy model not found. Please run: python -m spacy download en_core_web_sm")
    exit()

def clean_text(text):
    """
    Basic text cleaning:
    - Lowercase
    - Remove URLs
    - Remove special characters/emojis (optional, but good for TF-IDF)
    - Remove extra whitespace
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove user mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Remove special characters and numbers (keep only letters and basic punctuation if needed)
    # For Indonesian, we keep standard latin characters.
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def preprocess_text(text):
    """
    Tokenization and Stopword Removal.
    """
    # 1. Tokenize
    tokens = word_tokenize(text)
    
    # 2. Stopword Removal (Indonesian + English)
    stop_words_id = set(stopwords.words('indonesian'))
    stop_words_en = set(stopwords.words('english'))
    all_stopwords = stop_words_id.union(stop_words_en)
    
    filtered_tokens = [word for word in tokens if word not in all_stopwords and len(word) > 2]
    
    return " ".join(filtered_tokens)

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found. Please run the scraper first.")
        return

    print("Loading data...")
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} comments.")

    # 1. Cleaning
    print("Cleaning text...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Remove duplicates and empty rows after cleaning
    df.drop_duplicates(subset=['cleaned_text'], inplace=True)
    df = df[df['cleaned_text'].str.len() > 3] # Remove very short comments
    print(f"Data after cleaning and dedup: {len(df)} rows.")

    # 2. Preprocessing (Stopwords, etc.)
    print("Preprocessing (Tokenization & Stopwords)...")
    df['processed_text'] = df['cleaned_text'].apply(preprocess_text)
    
    # Filter again for empty processed text
    df = df[df['processed_text'].str.len() > 0]

    # ==========================================
    # TEXT REPRESENTATION 1: TF-IDF
    # ==========================================
    print("Generating TF-IDF Representation...")
    tfidf_vectorizer = TfidfVectorizer(max_features=1000)
    tfidf_matrix = tfidf_vectorizer.fit_transform(df['processed_text'])
    print(f"TF-IDF Matrix shape: {tfidf_matrix.shape}")

    # ==========================================
    # TEXT REPRESENTATION 2: BERT Embeddings (Sentence Transformers)
    # ==========================================
    print("Generating BERT Embeddings (using 'paraphrase-multilingual-MiniLM-L12-v2')...")
    # Using a multilingual model since comments are likely in Indonesian
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    bert_embeddings = model.encode(df['cleaned_text'].tolist(), show_progress_bar=True)
    print(f"BERT Embeddings shape: {bert_embeddings.shape}")

    # Save processed data
    # We save the text. Embeddings are usually too large for CSV, 
    # but for this assignment size it might be okay, or we just save the text 
    # and re-generate embeddings in the clustering step.
    # For now, let's save the cleaned text which is the most important checkpoint.
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Processed data saved to {OUTPUT_FILE}")
    
    # Save embeddings (optional, but good for next steps)
    np.save('bert_embeddings.npy', bert_embeddings)
    print("BERT embeddings saved to 'bert_embeddings.npy'")

if __name__ == "__main__":
    main()
