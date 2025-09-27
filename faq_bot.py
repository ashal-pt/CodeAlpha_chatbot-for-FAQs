import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocess_nltk import preprocess_nltk as preprocess

# -------------------------------
# Load FAQ data
# -------------------------------
df = pd.read_csv("faqs.csv")
df['clean_q'] = df['question'].astype(str).apply(preprocess)

# -------------------------------
# Vectorize questions
# -------------------------------
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_df=0.8)
faq_vectors = vectorizer.fit_transform(df['clean_q'])

# -------------------------------
# Function to answer queries
# -------------------------------
def answer_query(query, threshold=0.35):
    q_clean = preprocess(query)
    q_vec = vectorizer.transform([q_clean])
    sims = cosine_similarity(q_vec, faq_vectors).flatten()
    idx = sims.argmax()

    if sims[idx] < threshold:
        return None, sims[idx]
    return df.loc[idx, 'answer'], sims[idx]

# -------------------------------
# Main chatbot loop
# -------------------------------
if __name__ == "__main__":
    print("FAQ bot (type 'quit' or 'exit' to leave)")

    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        ans, score = answer_query(q)
        if ans:
            print(f"Bot: {ans}  (score={score:.2f})")
        else:
            print(f"Bot: Sorry, I couldn't find a confident answer. (score={score:.2f})")
