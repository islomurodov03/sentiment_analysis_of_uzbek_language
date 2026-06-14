import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)

import pandas as pd
import re

NEGATIVE_WORDS = {
    'yomon', 'chirkin', 'jirkanch', 'yoqimsiz', 'noloyiq',
    'ёмон', 'жирканч', 'ёқимсиз', 'нолойиқ',
}

NEGATION_TRIGGERS = ['emas', 'эмас', 'емас', 'yoq', 'yuq', 'йук', 'йуқ', 'йўқ']

NEGATION_SUFFIXES = [
    'mayman', 'maysan', 'maydi', 'maymiz', 'maysiz', 'maydilar',
    'madim', 'mading', 'madi', 'madik', 'madingiz', 'madilar',
    'майман', 'майсан', 'майди', 'маймиз', 'майсиз', 'майдилар',
    'мадим', 'мадинг', 'мади', 'мадик', 'мадингиз', 'мадилар',
]


def mark_negation(text: str) -> str:
    words = text.split()
    result = list(words)
    for i, word in enumerate(words):
        if any(word.endswith(suf) for suf in NEGATION_SUFFIXES):
            result[i] = 'NEG ' + word  # пробел вместо _
            continue
        if word in NEGATION_TRIGGERS and i > 0:
            prev = words[i - 1]
            result[i - 1] = 'DOUBLNEG ' + prev if prev in NEGATIVE_WORDS else 'NEG ' + prev
    return ' '.join(result)


def clean_uzbek_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\b\d{1,2}:\d{2}(:\d{2})?\b', '', text)
    for ch in ["o'", "o'", "o`", "о'"]:
        text = text.replace(ch, "o")
    for ch in ["g'", "g'", "g`", "г'"]:
        text = text.replace(ch, "g")
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    text = text.replace('\n', ' ')
    text = re.sub(r"[^a-zа-яёўқғҳ_ ]", " ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = mark_negation(text)
    return text


if __name__ == "__main__":
    print("Starting dataset cleaning...")

    df = pd.read_csv("raw_uzbek_comments.csv", encoding="utf-8-sig")
    initial_count = len(df)

    df['cleaned_text'] = df['comment_text'].apply(clean_uzbek_text)
    df = df[df['cleaned_text'] != ""]
    df = df[df['cleaned_text'].str.split().str.len() >= 3]
    df = df[~df['cleaned_text'].str.match(r'^\d+$')]
    df = df.drop_duplicates(subset=['cleaned_text']).reset_index(drop=True)

    # Apply negation marking AFTER cleaning
    df['cleaned_text'] = df['cleaned_text'].apply(mark_negation)

    final_count = len(df)

    output_file = "cleaned_uzbek_comments.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')

    print(f"\n --- Cleaning finished! ---")
    print(f"  Original rows      : {initial_count:,}")
    print(f"  Cleaned unique rows: {final_count:,}")
    print(f"  Removed            : {initial_count - final_count:,}")
    print(f"  Saved to           : {output_file}")