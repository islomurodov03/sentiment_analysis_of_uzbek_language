"""
smart_balance.py — Context-aware second-pass labeling of ambiguous (999) rows.

Key fix: instead of defaulting everything to neutral (0), we keep truly
ambiguous rows as 999 and drop them, rather than flooding the neutral class
with noise. This gives cleaner training data.
"""

import pandas as pd

# ── Extended word lists (domain-specific to YPX/traffic police comments) ──────

EXTENDED_NEGATIVE = [
    # Uzbek Latin
    'yoqmadi', 'bexuda', 'vaqt ketdi', 'boshqa kormayman', 'bemani',
    'savodsiz', 'notogri', 'xato', 'aldov', 'yolgon', 'uyat', 'sharmanda',
    'zerikarli', 'manasiz', 'kormang', 'jirkanchli', 'maglub', 'fojia',
    'noloyiq', 'yaramaslik', 'pastlik', 'jirkanchlik', 'harom', 'haromxur',
    'poraxur', 'muttaxam', 'isqirt', 'lanat', 'lachat', 'jinoyatchi',
    'qotil', 'adolatsiz', 'zolim', 'zulm', 'norozi', 'norozilik',
    'uyatsiz', 'nomard', 'bezori', 'huligon', 'pushaymon', 'afsus',
    'hayfsan', 'jirkanch', 'nafrat', 'gazab', 'chirkin', 'ahmoq',
    'bechora', 'balo', 'shikoyat', 'nohaq', 'firibgar', 'aldamchi',
    'korrupsiya', 'pora', 'sotqin', 'xoin', 'munofiq',
    'o ldirdi', 'oldirdi', 'vafot', 'motam', 'musibat',
    'yig layman', 'yig ladim', 'qayg u', 'dard', 'azob',
    'jazo', 'qamoq', 'hibsga', 'mahkum', 'urdi', 'kaltakladi',

    # Uzbek Cyrillic
    'ёкмади', 'екмади', 'бемани', 'саводсиз', 'нотугри',
    'уят', 'шарманда', 'харом', 'ифлос', 'лаънат', 'зулм',
    'жиноятчи', 'норози', 'ноҳақ', 'адолатсиз', 'ахмок',
    'манфур', 'хоин', 'мунофиқ', 'мусибат', 'қайғу',
    'зулмкор', 'порахур', 'коррупция', 'pora', 'нолойиқ',
    'дард', 'азоб', 'жазо', 'қамоқ', 'урди', 'калтаклади',
    'ёмон куриб', 'ёмон кор',

    # Russian
    'чушь', 'безобразие', 'преступник', 'коррупция', 'взятка',
    'несправедливо', 'плохо', 'ужас', 'отстой', 'позор',
        # NEG_ prefixed words (negation marking)
    'NEG_яхши', 'NEG_yaxshi', 'NEG_zor', 'NEG_зор', 'NEG_ajoyib',
    'NEG_rahmat', 'NEG_рахмат', 'NEG_yoqdi', 'NEG_mazza', 'NEG_super',
    'NEG_klass', 'NEG_sevaman', 'NEG_chiroyli',
]

EXTENDED_POSITIVE = [
    # Uzbek Latin
    'rahmat', 'raxmat', 'sog boling', 'salomat boling', 'omad',
    'ofarin', 'tasanno', 'barakalla', 'klass', 'super', 'ajoyib',
    'yaxshi', 'baxtiyor', 'quvonchli', 'xursandchilik', 'olqish',
    'muvaffaqiyat', 'zafar', 'yutuq', 'galaba', 'chempion',
    'gap yoq', 'juda zor', 'juda yaxshi', 'juda ajoyib',
    'minnatdor', 'xurmat', 'hurmat', 'tavsiya', 'davom eting',
    'vatanparvar', 'jasur', 'botir', 'qahramonlik', 'adolat',
    'togri', 'haq', 'haqi bor', 'rost', 'mazza', 'mazali',
    'sevaman', 'sevamiz', 'yoqdi', 'hayrat', 'hayratlanarli',
    'dono', 'aqlli', 'professional', 'usta', 'mohir', 'barakali',
    'omad tilayman', 'sog omon', 'inshaalloh yaxshi',

    # Uzbek Cyrillic
    'рахмат', 'офарин', 'ташано', 'баракала', 'ватанпарвар',
    'жасур', 'ботир', 'қаҳрамон', 'миннатдор', 'ҳурмат',
    'адолат', 'тўғри', 'тогри', 'барака', 'оллох рахмат',
    'жойлари жаннатда', 'жаннатда', 'аллох рахмат',

    # Russian
    'молодец', 'отлично', 'красиво', 'спасибо', 'здорово',
    'правильно', 'уважение', 'браво', 'хорошо',
        # DOUBLNEG_ = double negation = positive
    'DOUBLNEG_yomon', 'DOUBLNEG_ёмон', 'DOUBLNEG_chirkin',
    'DOUBLNEG_jirkanch', 'DOUBLNEG_yoqimsiz',
]

NEUTRAL_MARKERS = [
    # Questions / requests / info-seeking
    'iltimos', 'bormi', 'qachon', 'chiqadi', 'nechta', 'boladi',
    'tahlil', 'qanday', 'nima', 'kimga', 'qayer', 'nimaga',
    'korish kerak', 'bilasizmi', 'aytingchi', 'tushuntiring',
    'savol', 'javob', 'xabar', 'yangilik', 'ma lumot',
    'vaqt', 'soat', 'minut', 'sekund', 'kun', 'oy', 'yil',
    # Cyrillic
    'илтимос', 'качон', 'нима', 'қайер', 'нимага',
    'савол', 'жавоб', 'хабар', 'янгилик', 'маълумот',
    'вақт', 'соат', 'минут', 'секунд',
]


def advanced_labeling(row) -> int:
    sentiment = row['sentiment']
    text = str(row['cleaned_text'])
    words = text.split()

    # Keep confident labels from auto_label.py
    if sentiment in [1, -1]:
        return sentiment

    # --- Check extended negative ---
    if any(neg in text for neg in EXTENDED_NEGATIVE):
        return -1

    # --- Check extended positive ---
    if any(pos in text for pos in EXTENDED_POSITIVE):
        return 1

    # --- Neutral: questions, requests, very short texts ---
    if any(neu in text for neu in NEUTRAL_MARKERS):
        return 0

    if len(words) <= 3:
        return 0

    # FIX: truly ambiguous — mark as 999 to DROP them later
    # Better to have less clean data than lots of mislabeled noise
    return 999


if __name__ == "__main__":
    print("Running advanced context-aware labeling...")

    df = pd.read_csv("labeled_uzbek_comments.csv")
    df['final_sentiment'] = df.apply(advanced_labeling, axis=1)

    print("\nBefore dropping ambiguous:")
    print(f"  Positive  (1):   {(df['final_sentiment'] == 1).sum():,}")
    print(f"  Neutral   (0):   {(df['final_sentiment'] == 0).sum():,}")
    print(f"  Negative  (-1):  {(df['final_sentiment'] == -1).sum():,}")
    print(f"  Still ambiguous (999): {(df['final_sentiment'] == 999).sum():,}  ← will be dropped")

    # Drop remaining ambiguous rows — noise hurts more than it helps
    final_df = df[df['final_sentiment'] != 999][['cleaned_text', 'final_sentiment']]
    final_df = final_df.rename(columns={'final_sentiment': 'sentiment'}).dropna().reset_index(drop=True)

    print(f"\nFinal clean dataset: {len(final_df):,} rows")
    print(f"  Positive  (1):   {(final_df['sentiment'] == 1).sum():,}")
    print(f"  Neutral   (0):   {(final_df['sentiment'] == 0).sum():,}")
    print(f"  Negative  (-1):  {(final_df['sentiment'] == -1).sum():,}")

    output_file = "final_labeled_dataset.csv"
    final_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\nSaved: {output_file}")