import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocess_nltk import preprocess_nltk as preprocess

st.set_page_config(page_title="FAQ Chatbot")
st.title("FAQ Chatbot")

df = pd.read_csv("faqs.csv")
df['clean_q'] = df['question'].astype(str).apply(preprocess)
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_df=0.8)
faq_vectors = vectorizer.fit_transform(df['clean_q'])

def answer_query(q, threshold=0.35):
    q_clean = preprocess(q)
    q_vec = vectorizer.transform([q_clean])
    sims = cosine_similarity(q_vec, faq_vectors).flatten()
    idx = sims.argmax()
    if sims[idx] < threshold:
        return None, sims[idx]
    return df.loc[idx, 'answer'], sims[idx]

user_q = st.text_input("Ask a question about the product/topic:")
if user_q:
    ans, score = answer_query(user_q)
    if ans:
        st.success(ans)
        st.caption(f"Match score: {score:.2f}")
    else:
        st.warning("I couldn't find a confident answer. Try rephrasing or ask a human.")
#sremalit api is using 