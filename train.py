
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Yollar
train_path = r"C:\Users\user\.gemini\antigravity\scratch\processed_train.csv"
val_path = r"C:\Users\user\.gemini\antigravity\scratch\processed_validation.csv"
model_dir = r"C:\Users\user\.gemini\antigravity\scratch"

print("Loading processed data...")
# Boş dəyərlər varsa silirik (preprocessing zamanı yaranan boş sətirlər)
df_train = pd.read_csv(train_path).dropna()
df_val = pd.read_csv(val_path).dropna()

X_train = df_train['clean_text']
y_train = df_train['label']
X_val = df_val['clean_text']
y_val = df_val['label']

print(f"Training Data: {X_train.shape}")
print(f"Validation Data: {X_val.shape}")

# 1. Vectorization (TF-IDF)
# Mətni rəqəmlərə çeviririk.
print("\nVectorizing text (TF-IDF)...")
tfidf = TfidfVectorizer(max_features=5000) # Ən vacib 5000 sözü götürürük
X_train_vec = tfidf.fit_transform(X_train)
X_val_vec = tfidf.transform(X_val)

# 2. Model Training (Logistic Regression)
# Sadə amma çox effektiv modeldir.
print("Training Logistic Regression Model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# 3. Evaluation (Yoxlama)
print("Evaluating Model...")
y_pred = model.predict(X_val_vec)

accuracy = accuracy_score(y_val, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_val, y_pred))

# 4. Confusion Matrix (Səhvlərin analizi)
cm = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix (Acc: {accuracy:.2f})')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig(os.path.join(model_dir, 'confusion_matrix.png'))
print(f"Confusion matrix plot saved to {os.path.join(model_dir, 'confusion_matrix.png')}")

# Modeli yadda saxlayırıq (gələcəkdə istifadə üçün)
print("Saving model and vectorizer...")
with open(os.path.join(model_dir, 'sentiment_model.pkl'), 'wb') as f:
    pickle.dump(model, f)
with open(os.path.join(model_dir, 'tfidf_vectorizer.pkl'), 'wb') as f:
    pickle.dump(tfidf, f)

print("\nTraining Completed Successfully!")
