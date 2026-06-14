import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)

import pandas as pd

# Читаем наш собранный файл
df = pd.read_csv("raw_uzbek_comments.csv")

print(f"Всего строк в таблице: {len(df)}")
print("--- Первые 5 комментариев в базе ---")
print(df.head())

print("\n --- Случайные 5 комментариев из середины ---")
print(df.sample(5))