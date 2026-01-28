
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Datanın Yüklənməsi (Data Loading)
# CSV faylı nı oxuyuruq.
file_path = r"C:\Users\user\Sentiment Analysis\training.csv"
output_dir = r"C:\Users\user\.gemini\antigravity\scratch"

print(f"Loading data from {file_path}...")
df = pd.read_csv(file_path)

# 2. İlkin Baxış (Initial Inspection)
print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Data Info ---")
print(df.info())

print("\n--- Null Value Check ---")
print(df.isnull().sum())

# 3. Etiketlərin Paylanması (Label Distribution)
# Bu qrafik bizə hansı duyğudan nə qədər olduğunu göstərir.
# Balanssızlıq varsa (biri çox az, biri çox), modelə təsir edə bilər.
plt.figure(figsize=(8, 5))
sns.countplot(x='label', data=df, palette='viridis')
plt.title('Etiketlərin Paylanması (Label Distribution)')
plt.xlabel('Duyğu Etiketi (0-5)')
plt.ylabel('Sayı')
plt.savefig(os.path.join(output_dir, 'label_distribution.png'))
print(f"\nLabel distribution plot saved to {os.path.join(output_dir, 'label_distribution.png')}")

# 4. Mətn Uzunluğu Analizi (Text Length Analysis)
# Cümlələrin uzunluğunu ölçürük. Model qurarkən "max_length" seçmək üçün vacibdir.
df['text_length'] = df['text'].apply(len)

plt.figure(figsize=(10, 6))
sns.histplot(df['text_length'], bins=50, kde=True, color='blue')
plt.title('Mətn Uzunluğu Paylanması (Text Length Distribution)')
plt.xlabel('Simvol Sayı')
plt.ylabel('Tezlik')
plt.savefig(os.path.join(output_dir, 'text_length_distribution.png'))
print(f"Text length plot saved to {os.path.join(output_dir, 'text_length_distribution.png')}")

print("\nEDA Completed Successfully!")
