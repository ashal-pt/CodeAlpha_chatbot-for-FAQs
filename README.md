# FAQ Chatbot

A small Streamlit application that answers questions by finding the closest match in a CSV FAQ list. It uses TF-IDF text vectors and cosine similarity to rank candidate answers, with NLTK preprocessing to normalize text.

## How it works

1. The app reads questions and answers from `faqs.csv`.
2. NLTK lowercases and tokenizes text, removes common words, and reduces words to their base form.
3. Scikit-learn converts each FAQ question into a TF-IDF vector (a numeric representation of word importance).
4. A new question is compared with the FAQ questions using cosine similarity. If its score is below the confidence threshold, the app asks the user to rephrase instead of returning an answer.

This is a simple similarity-based FAQ demo. It does not understand every question and may return an incorrect answer when two questions look alike. Review responses before using this for important information.

## Requirements

- Python 3.9 or newer
- Streamlit, pandas, scikit-learn, and NLTK
- Internet access the first time the app runs so NLTK can download its language data

## Installation

Clone the repository and create a virtual environment:

```powershell
git clone https://github.com/ashal-pt/CodeAlpha_chatbot-for-FAQs.git
cd CodeAlpha_chatbot-for-FAQs
python -m venv env
.\env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, use `source env/bin/activate` to activate the environment.

## Run the web app

```bash
streamlit run app.py
```

Streamlit will show a local URL in the terminal. Open it in your browser, enter a question, and review the suggested answer and match score.

## FAQ data format

Edit `faqs.csv` to add project-specific questions. Keep the column names `question` and `answer`:

```csv
question,answer
How do I reset my password?,Use the password reset link on the sign-in page.
```

Use sample questions that are appropriate for the subject covered by your FAQ file.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface and FAQ matching logic. |
| `faq_bot.py` | FAQ matching helper module. |
| `preprocess_nltk.py` | Text cleanup using NLTK. |
| `faqs.csv` | Question-and-answer data used by the app. |
| `requirements.txt` | Python dependencies. |

## Privacy

The app processes the FAQ data and questions locally when run on your computer. Avoid putting confidential information in the FAQ data if you later host the app on a server.
