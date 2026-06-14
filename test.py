test_cases = [
    "bu video yaxshi emas ekan",
    "бу видео яхши емас екан", 
    "kormayman bu filmni",
    "juda yaxshi",
    "umuman yoqmaydi",
    "rahmat zo'r ish",
]

for t in test_cases:
    print(f"Original: {t}")
    print(f"Marked:   {mark_negation(t)}")
    print()