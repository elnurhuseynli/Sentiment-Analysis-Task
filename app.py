
import gradio as gr
import pickle
import re
import nltk
from nltk.corpus import stopwords
import ssl

# NLTK setup (təhlükəsizlik üçün)
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Yollar
model_path = r"C:\Users\user\.gemini\antigravity\scratch\sentiment_model.pkl"
vectorizer_path = r"C:\Users\user\.gemini\antigravity\scratch\tfidf_vectorizer.pkl"

print("Loading model and vectorizer...")
with open(model_path, 'rb') as f:
    model = pickle.load(f)
with open(vectorizer_path, 'rb') as f:
    tfidf = pickle.load(f)

# Etiketlərin Mənaları (0-5)
label_map = {
    0: "Kədər (Sadness) 😢",
    1: "Sevinc (Joy) 😃",
    2: "Sevgi (Love) ❤️",
    3: "Qəzəb (Anger) 😡",
    4: "Qorxu (Fear) 😨",
    5: "Təəccüb (Surprise) 😲"
}

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    filtered_words = [w for w in words if w not in stop_words]
    return " ".join(filtered_words)

def predict_sentiment(text):
    if not text:
        return ""
    
    # 1. Təmizləmə
    clean_text = preprocess_text(text)
    
    # 2. Vektorlaşdırma
    vec_text = tfidf.transform([clean_text])
    
    # 3. Proqnoz
    prediction = model.predict(vec_text)[0]
    
    # 4. Ehtimal (Confidence)
    probs = model.predict_proba(vec_text)[0]
    confidence = max(probs)
    
    label_name = label_map[prediction]
    return f"{label_name} ({confidence*100:.1f}%)"

# İnterfeys (UI)
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎭 Sentiment Analysis (Duyğu Analizi) Modeli")
    gr.Markdown("İngilis dilində bir cümlə yazın, model onun hansı hissi ifadə etdiyini tapsın.")
    
    with gr.Row():
        input_text = gr.Textbox(label="Cümlə Daxil Edin", placeholder="Məsələn: I am so happy today!")
        output_text = gr.Textbox(label="Nəticə")
    
    btn = gr.Button("Analiz Et 🚀")
    btn.click(predict_sentiment, inputs=input_text, outputs=output_text)
    
    gr.Examples(
        examples=[
            "I feel so lonely and sad.",
            "This is the best day of my life!",
            "I am really angry with him.",
            "I feel terrified about the future.",
            "Wow, I didn't expect this!"
        ],
        inputs=input_text
    )

if __name__ == "__main__":
    demo.launch(share=True) # Share=True link yaradır ki, başqaları da görsün
