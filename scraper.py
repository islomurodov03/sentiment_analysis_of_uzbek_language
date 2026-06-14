import os
import time
import pandas as pd
from googleapiclient.discovery import build
from dotenv import load_dotenv

load_dotenv()  # reads .env file
API_KEY = os.getenv("YOUTUBE_API_KEY")
if not API_KEY:
    raise ValueError("Set YOUTUBE_API_KEY in your .env file!")

QUERY = "ЙПХ ходими"
MAX_VIDEOS = 50          # YouTube search API hard limit is 50 per request
OUTPUT_FILE = "raw_uzbek_comments.csv"


def get_video_ids(query: str, api_key: str, max_results: int = 50) -> list[dict]:
    """Returns list of {videoId, title} dicts matching the query."""
    youtube = build("youtube", "v3", developerKey=api_key)
    try:
        response = youtube.search().list(
            q=query,
            type="video",
            part="id,snippet",
            maxResults=min(max_results, 50),  # hard cap
            regionCode="UZ",
            relevanceLanguage="uz",
        ).execute()
        results = []
        for item in response.get("items", []):
            if "videoId" in item["id"]:
                results.append({
                    "video_id": item["id"]["videoId"],
                    "title": item["snippet"]["title"],
                })
        return results
    except Exception as e:
        print(f"Error searching videos: {e}")
        return []


def get_comments_from_video(video_id: str, youtube) -> list[str]:
    """Fetches all top-level comments from a single video (handles pagination)."""
    comments = []
    try:
        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            textFormat="plainText",
        ).execute()

        while response:
            for item in response["items"]:
                text = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
                comments.append(text)

            if "nextPageToken" in response:
                time.sleep(0.1)  # be polite to the API
                response = youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=100,
                    textFormat="plainText",
                    pageToken=response["nextPageToken"],
                ).execute()
            else:
                break
    except Exception:
        # Comments disabled or video unavailable — skip silently
        pass
    return comments


if __name__ == "__main__":
    youtube_client = build("youtube", "v3", developerKey=API_KEY)

    print(f"Searching top-{MAX_VIDEOS} videos for: '{QUERY}'...")
    videos = get_video_ids(QUERY, API_KEY, max_results=MAX_VIDEOS)

    if not videos:
        print("No videos found. Check your quota or API key.")
    else:
        print(f"Found {len(videos)} videos. Collecting comments...\n")
        all_rows = []

        for idx, v in enumerate(videos, 1):
            print(f"[{idx}/{len(videos)}] {v['title'][:60]} ...")
            video_comments = get_comments_from_video(v["video_id"], youtube_client)
            for c in video_comments:
                all_rows.append({"comment_text": c, "source_video": v["title"]})
            print(f"   → {len(video_comments)} comments")
            time.sleep(0.2)

        if all_rows:
            df_new = pd.DataFrame(all_rows)
            print(f"\nTotal collected this run: {len(df_new)}")

            if os.path.exists(OUTPUT_FILE):
                df_old = pd.read_csv(OUTPUT_FILE)
                df_combined = (
                    pd.concat([df_old, df_new])
                    .drop_duplicates(subset=["comment_text"])
                    .reset_index(drop=True)
                )
                df_combined.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
                print(f"Merged. Total unique rows in dataset: {len(df_combined)}")
            else:
                df_new.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
                print(f"Saved new file: {len(df_new)} rows → {OUTPUT_FILE}")
        else:
            print("No comments collected (all videos may have comments disabled).")