import re
import time
import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv
from googleapiclient.discovery import build
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

load_dotenv()
API_KEY = os.getenv("YOUTUBE_API_KEY", "AIzaSyAbfzN-lB1N2zxwnjfilHa7_KgbCiZ9h8s")
MODEL_PATH = "./results/final_model"

st.set_page_config(page_title="UzSentiment", page_icon="🎯", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main { background: #F8F9FB; }

section[data-testid="stSidebar"] { display: none; }

.block-container {
    padding: 2rem 3rem;
    max-width: 1400px;
}

h1 { font-size: 1.8rem !important; font-weight: 700 !important; color: #0F172A !important; }
h2 { font-size: 1.3rem !important; font-weight: 600 !important; color: #1E293B !important; }
h3 { font-size: 1.1rem !important; font-weight: 600 !important; color: #1E293B !important; }

.stat-card {
    background: #ffffff;
    border-radius: 16px;
    padding: 24px 28px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    text-align: center;
}
.stat-number {
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.1;
    margin-bottom: 4px;
}
.stat-label {
    font-size: 0.8rem;
    font-weight: 500;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.verdict-card {
    background: #ffffff;
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    border: 1px solid #E2E8F0;
    box-shadow: 0 4px 24px rgba(0,0,0,0.06);
    margin: 24px 0;
}
.verdict-emoji { font-size: 3rem; margin-bottom: 8px; }
.verdict-title { font-size: 1.6rem; font-weight: 700; color: #0F172A; margin-bottom: 4px; }
.verdict-sub { font-size: 0.95rem; color: #64748B; }

.result-card {
    background: #ffffff;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.result-label { font-size: 1.6rem; font-weight: 700; margin-bottom: 4px; }
.result-conf { font-size: 0.9rem; color: #64748B; }

.comment-item {
    background: #ffffff;
    border-radius: 12px;
    padding: 14px 16px;
    margin: 8px 0;
    border: 1px solid #E2E8F0;
    border-left: 4px solid;
    font-size: 0.9rem;
    color: #1E293B;
    line-height: 1.5;
}
.comment-score {
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 4px;
}

.video-card {
    background: #ffffff;
    border-radius: 16px;
    padding: 20px 24px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    margin-bottom: 24px;
}
.video-title { font-size: 1.1rem; font-weight: 600; color: #0F172A; margin-bottom: 4px; }
.video-channel { font-size: 0.85rem; color: #64748B; }

.section-title {
    font-size: 1rem;
    font-weight: 600;
    color: #0F172A;
    margin: 24px 0 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}

stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

# ── NLP helpers ────────────────────────────────────────────────────────────────
NEGATION_SUFFIXES = [
    'mayman','maysan','maydi','maymiz','maysiz','maydilar',
    'madim','mading','madi','madik','madingiz','madilar',
    'майман','майсан','майди','маймиз','майсиз','майдилар',
    'мадим','мадинг','мади','мадик','мадингиз','мадилар',
]
NEGATION_TRIGGERS = ['emas','эмас','yoq','yuq','йук','йуқ','йўқ']
NEGATIVE_WORDS = {'yomon','chirkin','jirkanch','yoqimsiz','ёмон','жирканч'}

def mark_negation(text):
    words = text.split()
    result = list(words)
    for i, word in enumerate(words):
        if any(word.endswith(s) for s in NEGATION_SUFFIXES):
            result[i] = 'NEG ' + word
            continue
        if word in NEGATION_TRIGGERS and i > 0:
            prev = words[i-1]
            result[i-1] = 'DOUBLNEG ' + prev if prev in NEGATIVE_WORDS else 'NEG ' + prev
    return ' '.join(result)

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\b\d{1,2}:\d{2}(:\d{2})?\b', '', text)
    for ch in ["o'","o'","o`","о'"]: text = text.replace(ch, "o")
    for ch in ["g'","g'","g`","г'"]: text = text.replace(ch, "g")
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    text = text.replace('\n', ' ')
    text = re.sub(r"[^a-zа-яёўқғҳ ]", " ", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return mark_negation(text)

# ── Model ──────────────────────────────────────────────────────────────────────
LABEL_MAP = {"LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}
COLORS    = {"Positive": "#10B981", "Neutral": "#F59E0B", "Negative": "#EF4444"}
LIGHT_BG  = {"Positive": "#ECFDF5", "Neutral": "#FFFBEB", "Negative": "#FEF2F2"}
EMOJIS    = {"Positive": "😊", "Neutral": "😐", "Negative": "😡"}

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, device=-1, top_k=3)

def predict(text, clf):
    cleaned = clean_text(text)
    if not cleaned: return None
    results = clf(cleaned[:512])[0]
    best = max(results, key=lambda x: x["score"])
    return {
        "label": LABEL_MAP.get(best["label"], best["label"]),
        "score": best["score"],
        "all": {LABEL_MAP.get(r["label"], r["label"]): r["score"] for r in results}
    }

# ── YouTube ────────────────────────────────────────────────────────────────────
def extract_video_id(url):
    m = re.search(r'(?:v=|youtu\.be/|embed/)([a-zA-Z0-9_-]{11})', url)
    return m.group(1) if m else None

def get_video_info(video_id):
    try:
        yt = build("youtube", "v3", developerKey=API_KEY)
        r = yt.videos().list(part="snippet,statistics", id=video_id).execute()
        if not r["items"]: return None
        item = r["items"][0]
        return {
            "title":     item["snippet"]["title"],
            "channel":   item["snippet"]["channelTitle"],
            "views":     int(item["statistics"].get("viewCount", 0)),
            "likes":     int(item["statistics"].get("likeCount", 0)),
            "comments":  int(item["statistics"].get("commentCount", 0)),
            "thumbnail": item["snippet"]["thumbnails"]["medium"]["url"],
        }
    except: return None

def get_comments(video_id, max_comments=200):
    comments = []
    try:
        yt = build("youtube", "v3", developerKey=API_KEY)
        response = yt.commentThreads().list(
            part="snippet", videoId=video_id,
            maxResults=100, textFormat="plainText"
        ).execute()
        while response and len(comments) < max_comments:
            for item in response["items"]:
                comments.append(item["snippet"]["topLevelComment"]["snippet"]["textDisplay"])
                if len(comments) >= max_comments: break
            if "nextPageToken" in response and len(comments) < max_comments:
                time.sleep(0.1)
                response = yt.commentThreads().list(
                    part="snippet", videoId=video_id, maxResults=100,
                    textFormat="plainText", pageToken=response["nextPageToken"]
                ).execute()
            else: break
    except: pass
    return comments

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 8px;">
    <span style="font-size:1.8rem; font-weight:700; color:#0F172A;">🎯 UzSentiment</span>
    <span style="margin-left:12px; background:#EFF6FF; color:#3B82F6; font-size:0.75rem;
    font-weight:600; padding:3px 10px; border-radius:20px; vertical-align:middle;">
    XLM-RoBERTa · Accuracy 94.2%</span>
</div>
<p style="color:#64748B; font-size:0.9rem; margin-bottom:24px;">
Uzbek YouTube comment sentiment analyser — Latin & Cyrillic</p>
""", unsafe_allow_html=True)

with st.spinner("Loading model..."):
    clf = load_model()

tab1, tab2, tab3 = st.tabs(["💬  Single Comment", "🎬  Analyse Video", "📊  Model Stats"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Comment
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("<h2>Analyse a single comment</h2>", unsafe_allow_html=True)
    user_input = st.text_area(
        "Comment text",
        placeholder="e.g.  Juda zo'r ish qildi, rahmat!  or  Умуман ёқмади...",
        height=110, label_visibility="collapsed"
    )
    if st.button("Analyse →", type="primary", key="single"):
        if not user_input.strip():
            st.warning("Please enter some text.")
        else:
            result = predict(user_input, clf)
            if result:
                label  = result["label"]
                color  = COLORS[label]
                bg     = LIGHT_BG[label]
                emoji  = EMOJIS[label]

                col1, col2 = st.columns([1, 2], gap="large")
                with col1:
                    st.markdown(f"""
                    <div class="result-card" style="border-top: 4px solid {color};">
                        <div style="font-size:3rem">{emoji}</div>
                        <div class="result-label" style="color:{color}">{label}</div>
                        <div class="result-conf">Confidence: {result['score']:.1%}</div>
                    </div>""", unsafe_allow_html=True)

                with col2:
                    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                    for lbl, score in sorted(result["all"].items(), key=lambda x: -x[1]):
                        c = COLORS[lbl]
                        pct = f"{score:.1%}"
                        bar_w = int(score * 100)
                        st.markdown(f"""
                        <div style="margin-bottom:14px">
                            <div style="display:flex;justify-content:space-between;
                            font-size:0.85rem;font-weight:600;color:#1E293B;margin-bottom:5px">
                                <span>{EMOJIS[lbl]} {lbl}</span><span style="color:{c}">{pct}</span>
                            </div>
                            <div style="background:#F1F5F9;border-radius:99px;height:10px;overflow:hidden">
                                <div style="width:{bar_w}%;background:{c};height:100%;
                                border-radius:99px;transition:width .4s ease"></div>
                            </div>
                        </div>""", unsafe_allow_html=True)

                with st.expander("🔍 Preprocessed text"):
                    st.code(clean_text(user_input), language=None)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Video Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<h2>Analyse YouTube video comments</h2>", unsafe_allow_html=True)

    url_input = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...",
                               label_visibility="collapsed")

    # Sync slider + number input via session_state
    if "max_comments" not in st.session_state:
        st.session_state.max_comments = 200
    def _sync_from_slider():
        st.session_state.max_comments = st.session_state._slider_val
    def _sync_from_input():
        st.session_state.max_comments = int(st.session_state._input_val)

    col_slider, col_input = st.columns([4, 1], gap="medium")
    with col_slider:
        st.slider("Number of comments to analyse", min_value=10, max_value=2000,
                  value=st.session_state.max_comments, step=10,
                  key="_slider_val", on_change=_sync_from_slider)
    with col_input:
        st.number_input("Exact number", min_value=10, max_value=2000,
                        value=st.session_state.max_comments, step=10,
                        key="_input_val", on_change=_sync_from_input)

    max_comments = st.session_state.max_comments

    if st.button("🔍  Analyse Video", type="primary", key="video"):
        video_id = extract_video_id(url_input)
        if not video_id:
            st.error("Could not extract video ID — please check the URL.")
        else:
            with st.spinner("Fetching video info..."):
                info = get_video_info(video_id)

            if info:
                col_img, col_meta = st.columns([1, 4], gap="large")
                with col_img:
                    st.image(info["thumbnail"], use_container_width=True)
                with col_meta:
                    st.markdown(f"""
                    <div class="video-card">
                        <div class="video-title">{info['title']}</div>
                        <div class="video-channel">📺 {info['channel']}</div>
                        <div style="display:flex;gap:32px;margin-top:16px">
                            <div><div style="font-size:1.3rem;font-weight:700;color:#0F172A">
                            {info['views']:,}</div>
                            <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;
                            letter-spacing:.05em">Views</div></div>
                            <div><div style="font-size:1.3rem;font-weight:700;color:#0F172A">
                            {info['likes']:,}</div>
                            <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;
                            letter-spacing:.05em">Likes</div></div>
                            <div><div style="font-size:1.3rem;font-weight:700;color:#0F172A">
                            {info['comments']:,}</div>
                            <div style="font-size:0.75rem;color:#64748B;text-transform:uppercase;
                            letter-spacing:.05em">Comments</div></div>
                        </div>
                    </div>""", unsafe_allow_html=True)

            with st.spinner(f"Downloading & analysing {max_comments} comments..."):
                comments = get_comments(video_id, max_comments)

            if not comments:
                st.error("No comments found — they may be disabled on this video.")
            else:
                prog = st.progress(0, text="Analysing comments...")
                results = []
                for i, c in enumerate(comments):
                    r = predict(c, clf)
                    if r: results.append({"comment": c, **r})
                    prog.progress((i+1)/len(comments), text=f"Analysing {i+1}/{len(comments)}...")
                prog.empty()

                df = pd.DataFrame(results)
                counts = df["label"].value_counts()
                total  = len(df)
                top    = counts.index[0]

                # ── Verdict ──────────────────────────────────────────────────
                st.markdown(f"""
                <div class="verdict-card">
                    <div class="verdict-emoji">{EMOJIS[top]}</div>
                    <div class="verdict-title" style="color:{COLORS[top]}">
                        Audience is mostly {top}</div>
                    <div class="verdict-sub">Based on {total} comments analysed</div>
                </div>""", unsafe_allow_html=True)

                # ── Summary stats ─────────────────────────────────────────────
                cols = st.columns(3, gap="medium")
                for i, label in enumerate(["Positive", "Neutral", "Negative"]):
                    n   = counts.get(label, 0)
                    pct = n / total * 100
                    cols[i].markdown(f"""
                    <div class="stat-card" style="border-top:4px solid {COLORS[label]}">
                        <div class="stat-number" style="color:{COLORS[label]}">{n}</div>
                        <div style="font-size:1rem;margin:2px 0">{EMOJIS[label]} {label}</div>
                        <div class="stat-label">{pct:.1f}% of comments</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

                # ── Charts ────────────────────────────────────────────────────
                col_pie, col_bar = st.columns(2, gap="large")

                with col_pie:
                    fig_pie = go.Figure(go.Pie(
                        labels=counts.index.tolist(),
                        values=counts.values.tolist(),
                        hole=0.55,
                        marker_colors=[COLORS[l] for l in counts.index],
                        textinfo='label+percent',
                        textfont_size=13,
                        hovertemplate='<b>%{label}</b><br>%{value} comments<br>%{percent}<extra></extra>'
                    ))
                    fig_pie.update_layout(
                        title=dict(text="Sentiment split", font_size=14, x=0.02),
                        paper_bgcolor='rgba(0,0,0,0)',
                        margin=dict(t=40,b=20,l=20,r=20),
                        legend=dict(orientation='h', y=-0.08),
                        annotations=[dict(text=f"<b>{total}</b><br>total", x=0.5, y=0.5,
                                          font_size=14, showarrow=False)]
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

                with col_bar:
                    labels_ordered = ["Positive", "Neutral", "Negative"]
                    vals = [counts.get(l, 0) for l in labels_ordered]
                    pcts = [f"{v/total*100:.1f}%" for v in vals]
                    fig_bar = go.Figure(go.Bar(
                        x=labels_ordered,
                        y=vals,
                        marker_color=[COLORS[l] for l in labels_ordered],
                        text=[f"{v}<br><span style='font-size:11px'>{p}</span>"
                              for v, p in zip(vals, pcts)],
                        textposition='outside',
                        textfont_size=14,
                        hovertemplate='<b>%{x}</b><br>%{y} comments<extra></extra>'
                    ))
                    fig_bar.update_layout(
                        title=dict(text="Comment counts", font_size=14, x=0.02),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        margin=dict(t=40,b=20,l=20,r=20),
                        yaxis=dict(showgrid=False, showticklabels=False,
                                   range=[0, max(vals)*1.25]),
                        xaxis=dict(showgrid=False),
                        showlegend=False,
                        bargap=0.35
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

                # ── Top comments ──────────────────────────────────────────────
                col_pos, col_neu, col_neg = st.columns(3, gap="medium")
                sections = [
                    (col_pos, "Positive", "😊 Top Positive"),
                    (col_neu, "Neutral",  "😐 Top Neutral"),
                    (col_neg, "Negative", "😡 Top Negative"),
                ]
                for col, lbl, title in sections:
                    with col:
                        st.markdown(f"**{title}**")
                        subset = df[df["label"]==lbl].nlargest(5,"score")
                        if subset.empty:
                            st.markdown(f"<div style='color:#94A3B8;font-size:0.85rem'>No {lbl.lower()} comments found.</div>", unsafe_allow_html=True)
                        for _, row in subset.iterrows():
                            c = COLORS[lbl]
                            st.markdown(f"""
                            <div class="comment-item" style="border-left-color:{c}">
                                <div class="comment-score" style="color:{c}">
                                {row['score']:.1%} {lbl.lower()}</div>
                                {row['comment'][:180]}{'…' if len(row['comment'])>180 else ''}
                            </div>""", unsafe_allow_html=True)

                # ── Download ──────────────────────────────────────────────────
                st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
                csv = df[["comment","label","score"]].to_csv(index=False).encode("utf-8-sig")
                st.download_button("⬇️  Download results CSV", csv,
                                   "sentiment_results.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Model Stats
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<h2>Model Performance</h2>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    for col, num, lbl in [
        (c1, "94.2%",       "Accuracy"),
        (c2, "0.88",        "Macro F1"),
        (c3, "20,408",      "Training samples"),
        (c4, "XLM-RoBERTa", "Base model"),
    ]:
        col.markdown(f"""
        <div class="stat-card">
            <div class="stat-number" style="color:#3B82F6;font-size:1.6rem">{num}</div>
            <div class="stat-label">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    st.markdown("**Per-class performance**")

    perf = pd.DataFrame({
        "Class":     ["Negative 😡", "Neutral 😐", "Positive 😊"],
        "Precision": ["0.64", "0.99", "0.87"],
        "Recall":    ["0.92", "0.94", "0.97"],
        "F1-Score":  ["0.76", "0.96", "0.92"],
        "Support":   ["286",  "4,871","1,105"],
    })
    st.dataframe(perf, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown("**Training pipeline**")

    steps = [
        ("📥", "Data Collection",  "93,708 comments scraped from YouTube via Data API v3"),
        ("🧹", "Cleaning",         "URL removal · apostrophe normalisation · negation marking"),
        ("🏷️", "Auto-labeling",    "Rule-based lexicon with 60+ positive & negative markers"),
        ("⚖️", "Balancing",        "Smart oversampling to ~6,800 samples per class"),
        ("🚀", "Fine-tuning",      "XLM-RoBERTa · 5 epochs · lr 2e-5 · batch 16 · Weighted Cross-Entropy"),
    ]
    for icon, title, desc in steps:
        st.markdown(f"""
        <div style="display:flex;gap:16px;align-items:flex-start;
        background:#fff;border:1px solid #E2E8F0;border-radius:12px;
        padding:16px 20px;margin-bottom:10px">
            <div style="font-size:1.4rem;line-height:1">{icon}</div>
            <div>
                <div style="font-weight:600;color:#0F172A;font-size:0.95rem">{title}</div>
                <div style="color:#64748B;font-size:0.85rem;margin-top:2px">{desc}</div>
            </div>
        </div>""", unsafe_allow_html=True)