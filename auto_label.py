import pandas as pd

POSITIVE_WORDS = [
    "zor", "ajoyib", "rahmat", "raxmat", "omad", "yashang", "baraka", "chiroyli",
    "manoli", "guzal", "gap yoq", "klass", "super", "yaxshi", "maqsadli",
    "зор", "рахмат", "омад", "яшанг", "барака", "чиройли", "маноли", "гап йук", "яхши",
    "quvonch", "xursand", "baxtli", "shod", "shodlik", "kulgu", "hayrli",
    "daxshat", "дахшат", "vau", "bravo", "bravoo", "bravooo",
    "mazza", "mazali", "mazzali", "qiziqarli", "zo r", "tavsiya",
    "sevaman", "sevamiz", "yoqdi", "yoqadi", "tomosha", "davom",
    "professional", "usta", "mohir", "iqtidorli", "talantli",
    "asarli", "hayratlanarli", "hayrat", "sog oliq", "barakali",
    "eng yaxshi", "juda yaxshi", "juda zor", "juda ajoyib",
    "отлично", "молодец", "красиво", "умница", "супер",
    "DOUBLNEG_yomon", "DOUBLNEG_ёмон", "DOUBLNEG_chirkin",
    "DOUBLNEG_jirkanch", "DOUBLNEG_yoqimsiz",
]

NEGATIVE_WORDS = [
    "yomon", "bexuda", "xato", "chirkin", "yolgon", "ahmoq", "ayb", "nafrat", "afsus",
    "savodsiz", "notogri", "yoqmadi", "hafsala", "bemani",
    "ёмон", "хато", "ёлгон", "аҳмоқ", "айб", "нафрат", "афсус", "нотугри", "ёқмади",
    "maglubiyat", "xatolik", "fojiali", "yoqotish",
    "gazab", "jahil", "yoqimsiz", "jirkanch",
    "ahmoqlik", "savodsizlik", "noloyiq", "yaramas", "pastkash",
    "uyat", "sharmanda", "manfur", "bezori", "beadab",
    "yolg on", "aldov", "firibgar", "hayfsan", "pushaymon",
    "плохо", "ужас", "отстой", "позор", "глупо",
    "NEG_яхши", "NEG_yaxshi", "NEG_zor", "NEG_зор", "NEG_ajoyib",
    "NEG_rahmat", "NEG_рахмат", "NEG_yoqdi", "NEG_sevaman",
    "NEG_mazza", "NEG_super", "NEG_klass",
]


def rule_based_label(text: str) -> int:
    if not isinstance(text, str):
        return 999
    text_lower = text.lower()
    pos_count = sum(1 for w in POSITIVE_WORDS if w in text_lower)
    neg_count = sum(1 for w in NEGATIVE_WORDS if w in text_lower)
    if pos_count > 0 and neg_count == 0:
        return 1
    if neg_count > 0 and pos_count == 0:
        return -1
    return 999  # ambiguous — handled by smart_balance.py


if __name__ == "__main__":
    print("Starting rule-based auto-labeling...")
    df = pd.read_csv("cleaned_uzbek_comments.csv")
    df["sentiment"] = df["cleaned_text"].apply(rule_based_label)

    print("\nInitial labeling results:")
    print(f"  Positive (1):  {(df['sentiment'] == 1).sum()}")
    print(f"  Negative (-1): {(df['sentiment'] == -1).sum()}")
    print(f"  Ambiguous (999): {(df['sentiment'] == 999).sum()}")

    # FIX: use the correct filename that smart_balance.py expects
    output_file = "labeled_uzbek_comments.csv"
    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {output_file}")