import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data once
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stop = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_nltk(text: str) -> str:
    """
    Preprocess text: lowercase, remove non-alphanumeric,
    tokenize, remove stopwords, lemmatize
    """
    text = (text or "").lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stop and t.strip()]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)