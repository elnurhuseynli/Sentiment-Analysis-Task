
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
import ssl

# SSL xətalarını həll etmək üçün (bəzən iş mühitlərində lazım olur)
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# NLTK-nın stop-words (lazımsız sözlər) siyahısını yükləyirik
print("Downloading NLTK data...")
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def search_text_processing(text):
    # 1. Kiçik hərflərə çevirmə (Lowercase)
    text = text.lower()
    
    # 2. Rəqəmləri və xüsusi simvolları silmə (Remove special chars & numbers)
    # Yalnız hərfləri (a-z) saxlayırıq.
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 3. Stop-words təmizlənməsi (sürətli olması üçün list comprehension)
    # Məsələn: "the", "is", "in" kimi sözləri çıxarırıq.
    words = text.split()
    filtered_words = [w for w in words if w not in stop_words]
    
    return " ".join(filtered_words)

# Datanı yükləyirik
input_file = r"C:\Users\user\Sentiment Analysis\training.csv"
validation_file = r"C:\Users\user\Sentiment Analysis\validation.csv"
output_train = r"C:\Users\user\.gemini\antigravity\scratch\processed_train.csv"
output_val = r"C:\Users\user\.gemini\antigravity\scratch\processed_validation.csv"

print("Loading data...")
df_train = pd.read_csv(input_file)
df_val = pd.read_csv(validation_file)

print("Processing Training Data...")
df_train['clean_text'] = df_train['text'].apply(search_text_processing)

print("Processing Validation Data...")
df_val['clean_text'] = df_val['text'].apply(search_text_processing)

# Nəticəni yadda saxlayırıq
print(f"Saving processed data to {output_train} and {output_val}...")
df_train.to_csv(output_train, index=False)
df_val.to_csv(output_val, index=False)

print("\n--- Processed Data Sample ---")
print(df_train[['text', 'clean_text']].head())
print("\nText Processing Completed Successfully!")
