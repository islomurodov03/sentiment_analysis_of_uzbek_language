import pandas as pd

OUTPUT_FILE = "train_ready_dataset.csv"

if __name__ == "__main__":
    print("Balancing dataset with downsampling...")

    df = pd.read_csv("final_labeled_dataset.csv")

    df_pos = df[df["sentiment"] == 1]
    df_neu = df[df["sentiment"] == 0]
    df_neg = df[df["sentiment"] == -1]

    print(f"\nBefore balancing:")
    print(f"  Positive (1):  {len(df_pos)}")
    print(f"  Neutral  (0):  {len(df_neu)}")
    print(f"  Negative (-1): {len(df_neg)}")

    # Use the minority class size as target — no artificial cap
    target = min(len(df_pos), len(df_neu), len(df_neg))
    print(f"\nTarget samples per class: {target}")

    df_pos_s = df_pos.sample(n=target, random_state=42)
    df_neu_s = df_neu.sample(n=target, random_state=42)
    df_neg_s = df_neg.sample(n=target, random_state=42)

    df_balanced = (
        pd.concat([df_pos_s, df_neu_s, df_neg_s])
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    print(f"\nAfter balancing:")
    print(f"  Positive (1):  {(df_balanced['sentiment'] == 1).sum()}")
    print(f"  Neutral  (0):  {(df_balanced['sentiment'] == 0).sum()}")
    print(f"  Negative (-1): {(df_balanced['sentiment'] == -1).sum()}")
    print(f"  Total:         {len(df_balanced)}")

    df_balanced.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {OUTPUT_FILE}")