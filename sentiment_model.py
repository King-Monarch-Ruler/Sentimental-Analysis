import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Download resources if not already
nltk.download('stopwords')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation/numbers
    text = re.sub(r'[^a-z\s]', '', text)
    # Tokenize
    tokens = text.split()
    # Lemmatize
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

class SentimentModel:
    def __init__(self):
        self.vectorizer = CountVectorizer(stop_words=stopwords.words('english'))
        self.model = LogisticRegression()

        # Training data (expand later with dataset)
        texts = [
            "I love this product",
            "This is terrible",
            "Absolutely fantastic experience",
            "I hate waiting so long",
            "Best service ever",
            "Worst app I’ve used"
        ]
        labels = [1, 0, 1, 0, 1, 0]  # 1 = Positive, 0 = Negative

        # Preprocess training data
        texts = [preprocess_text(t) for t in texts]

        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

    def predict(self, text):
        text = preprocess_text(text)
        X = self.vectorizer.transform([text])
        prediction = self.model.predict(X)[0]
        return "Positive 😊" if prediction == 1 else "Negative 😡"

    def analyze_dataset(self, df, text_column):
        df[text_column] = df[text_column].astype(str).apply(preprocess_text)
        X = self.vectorizer.transform(df[text_column])
        predictions = self.model.predict(X)

        df["Sentiment"] = ["Positive" if p == 1 else "Negative" for p in predictions]

        positive_count = sum(predictions)
        negative_count = len(predictions) - positive_count

        details = {
            "total": len(predictions),
            "positive": positive_count,
            "negative": negative_count,
            "positive_percent": round(positive_count / len(predictions) * 100, 2),
            "negative_percent": round(negative_count / len(predictions) * 100, 2)
        }

        return df, details