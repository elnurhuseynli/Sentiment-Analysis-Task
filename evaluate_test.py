
import pandas as pd
import pickle
import re
import nltk
from nltk.corpus import stopwords
import ssl
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# SSL Setup
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Preprocessing Function (Eyni funksiya)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    filtered_words = [w for w in words if w not in stop_words]
    return " ".join(filtered_words)

# Yollar
test_path = r"C:\Users\user\Sentiment Analysis\test.csv"
model_path = r"C:\Users\user\.gemini\antigravity\scratch\sentiment_model.pkl"
vectorizer_path = r"C:\Users\user\.gemini\antigravity\scratch\tfidf_vectorizer.pkl"
output_dir = r"C:\Users\user\.gemini\antigravity\scratch"

print("Loading test data...")
df_test = pd.read_csv(test_path)
print(f"Test Data Shape: {df_test.shape}")

print("Preprocessing test data...")
df_test['clean_text'] = df_test['text'].apply(preprocess_text)

print("Loading model and vectorizer...")
with open(model_path, 'rb') as f:
    model = pickle.load(f)
with open(vectorizer_path, 'rb') as f:
    tfidf = pickle.load(f)

# Vectorization
X_test = df_test['clean_text']
y_test = df_test['label']
X_test_vec = tfidf.transform(X_test)

# Prediction
print("Predicting...")
y_pred = model.predict(X_test_vec)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {accuracy:.4f} ({(accuracy*100):.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Test Confusion Matrix (Acc: {accuracy:.2f})')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig(os.path.join(output_dir, 'test_confusion_matrix.png'))
print(f"Confusion matrix saved to {os.path.join(output_dir, 'test_confusion_matrix.png')}")
