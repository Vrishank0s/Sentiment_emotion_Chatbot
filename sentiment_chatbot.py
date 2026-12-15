"""
Advanced Sentiment & Emotion Analysis Chatbot
=============================================
Full classical NLP + ML pipeline:

  • Tokenization
  • Stopword removal
  • Lemmatization (WordNet)
  • TF-IDF vectorization
  • ML models: Logistic Regression, Multinomial Naive Bayes, Linear SVC
  • Hybrid final decision (VADER + TextBlob + ML ensemble)
  • Multi-label Emotion detection
  • Gradio Web UI + CLI + JSON/CSV export

Usage:
  Web UI :  python sentiment_chatbot.py
  CLI    :  python sentiment_chatbot.py --cli
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from datetime import datetime
from typing import Any

import gradio as gr
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ──────────────────────────────────────────────────────────────
# Ensure NLTK resources
# ──────────────────────────────────────────────────────────────
def _ensure_nltk():
    resources = [
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception:
                pass

_ensure_nltk()

# ──────────────────────────────────────────────────────────────
# Preprocessing: Tokenization → Stopwords → Lemmatization
# ──────────────────────────────────────────────────────────────
try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
        "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
        "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
        "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
        "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "each",
        "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
        "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
        "don", "should", "now"
    }

LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    """
    Clean input for ML models:
      1. Lowercase
      2. Tokenize
      3. Remove stopwords
      4. Lemmatize
    """
    if not text or not text.strip():
        return ""

    text = text.lower()
    tokens = re.findall(r"[a-z0-9']+", text)

    cleaned = []
    for tok in tokens:
        if tok in STOP_WORDS or len(tok) < 2:
            continue
        try:
            lemma = LEMMATIZER.lemmatize(tok)
        except Exception:
            lemma = tok
        cleaned.append(lemma)

    return " ".join(cleaned)


# ──────────────────────────────────────────────────────────────
# Small labeled corpus for TF-IDF + ML training
# Positive=1, Negative=0, Neutral=2
# ──────────────────────────────────────────────────────────────
TRAIN_TEXTS = [
    # Positive
    "I love this product it is amazing and wonderful",
    "This is the best experience I have ever had",
    "Absolutely fantastic service highly recommend",
    "I am so happy and delighted with the results",
    "Great job excellent work outstanding quality",
    "Wow this exceeded all my expectations love it",
    "Beautiful design and super easy to use",
    "Thank you so much this made my day",
    "Incredible performance and fantastic support",
    "I really enjoy using this every single day",
    "Perfect solution for my needs brilliant idea",
    "Awesome features and very intuitive interface",
    # Negative
    "This is the worst product I have ever bought",
    "Terrible experience completely disappointed",
    "Awful quality and horrible customer service",
    "I hate this so frustrating and useless",
    "Very poor performance and full of bugs",
    "Do not buy this absolute waste of money",
    "Extremely slow and constantly crashing",
    "Disappointing results not worth the price",
    "Bad design and terrible user experience",
    "I am so angry with this defective item",
    "Useless app keeps failing every time",
    "Horrible support never resolves any issue",
    # Neutral
    "The meeting is scheduled for tomorrow at three",
    "Please find the attached document for review",
    "The package was delivered on Monday morning",
    "I need to check the weather forecast later",
    "The office is located on the second floor",
    "We will discuss this topic in the next call",
    "The report contains several data tables",
    "Please confirm your availability for Friday",
    "The system requires a software update",
    "I received the email regarding the project",
    "The store opens at nine in the morning",
    "This is a standard procedure for new users",
]

TRAIN_LABELS = [1] * 12 + [0] * 12 + [2] * 12

LABEL_MAP = {0: "Negative", 1: "Positive", 2: "Neutral"}
LABEL_EMOJI = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}


def build_ml_models():
    """Train three classical models on the embedded corpus."""
    cleaned_train = [preprocess_text(t) for t in TRAIN_TEXTS]

    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )
    X = vectorizer.fit_transform(cleaned_train)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X, TRAIN_LABELS)

    nb = MultinomialNB(alpha=0.5)
    nb.fit(X, TRAIN_LABELS)

    svc = LinearSVC(random_state=42, dual="auto")
    svc.fit(X, TRAIN_LABELS)

    return vectorizer, {"lr": lr, "nb": nb, "svc": svc}


VECTORIZER, ML_MODELS = build_ml_models()


def ml_predict(text: str) -> dict[str, Any]:
    """Run preprocessed text through TF-IDF + ML ensemble."""
    cleaned = preprocess_text(text)
    if not cleaned:
        return {
            "label": "Neutral",
            "proba": {"Negative": 0.0, "Positive": 0.0, "Neutral": 1.0},
            "cleaned_text": ""
        }

    X = VECTORIZER.transform([cleaned])
    votes = {"Negative": 0.0, "Positive": 0.0, "Neutral": 0.0}

    # Logistic Regression
    proba_lr = ML_MODELS["lr"].predict_proba(X)[0]
    for i, p in enumerate(proba_lr):
        votes[LABEL_MAP[i]] += p

    # Naive Bayes
    proba_nb = ML_MODELS["nb"].predict_proba(X)[0]
    for i, p in enumerate(proba_nb):
        votes[LABEL_MAP[i]] += p

    # LinearSVC – soft scores from decision_function
    decision = ML_MODELS["svc"].decision_function(X)[0]
    exp_scores = [math.exp(float(s)) for s in decision]
    total = sum(exp_scores) or 1.0
    for i, s in enumerate(exp_scores):
        votes[LABEL_MAP[i]] += s / total

    # Average the three models
    for k in votes:
        votes[k] /= 3.0

    total = sum(votes.values()) or 1.0
    for k in votes:
        votes[k] = round(votes[k] / total, 4)

    predicted = max(votes, key=votes.get)
    return {
        "label": predicted,
        "proba": votes,
        "cleaned_text": cleaned
    }


# ──────────────────────────────────────────────────────────────
# Emotion lexicon
# ──────────────────────────────────────────────────────────────
EMOTION_LEXICON: dict[str, list[str]] = {
    "joy": [
        "happy", "joy", "joyful", "delighted", "excited", "thrilled", "ecstatic",
        "love", "loved", "loving", "awesome", "amazing", "wonderful", "fantastic",
        "great", "excellent", "perfect", "brilliant", "cheerful", "glad", "pleased",
        "smile", "laugh", "fun", "yay", "woohoo", "haha", "lol", "enjoy", "enjoyed",
        "pleasure", "delight", "proud", "pride", "❤️", "😍", "😊", "😁", "🥰", "✨", "🎉", "🥳", "😄"
    ],
    "anger": [
        "angry", "mad", "furious", "rage", "hate", "hated", "annoyed", "irritated",
        "frustrated", "frustrating", "frustration", "pissed", "outrage", "outraged",
        "bitter", "resent", "fuming", "livid", "enraged", "anger",
        "infuriating", "annoying", "😠", "😡", "🤬", "💢", "😤"
    ],
    "sadness": [
        "sad", "unhappy", "depressed", "miserable", "heartbroken", "lonely", "cry",
        "crying", "tears", "grief", "sorrow", "disappointed", "disappointing",
        "upset", "down", "blue", "gloomy", "hopeless", "devastated", "sorry",
        "regret", "miss", "missing", "😢", "😭", "😔", "💔", "😞"
    ],
    "fear": [
        "afraid", "scared", "fear", "terrified", "anxious", "anxiety", "worried",
        "worry", "nervous", "panic", "dread", "frightened", "horror", "uneasy",
        "insecure", "threatened", "stress", "stressed", "😨", "😰", "😱", "🫣"
    ],
    "surprise": [
        "surprised", "shocked", "amazed", "astonished", "wow", "whoa", "unexpected",
        "unbelievable", "stunned", "startled", "omg", "oh my god", "exceeded",
        "expectations", "😲", "😮", "🤯", "‼️"
    ],
    "disgust": [
        "disgust", "disgusted", "gross", "nasty", "revolting", "sickening", "yuck",
        "ew", "awful", "horrible", "terrible", "worst", "repulsive", "sick",
        "disgusting", "🤢", "🤮", "😷"
    ],
}

INTENSIFIERS = {"very", "really", "so", "extremely", "super", "totally", "absolutely", "incredibly"}
NEGATORS = {"not", "no", "never", "n't", "neither", "nor", "hardly", "barely"}

vader = SentimentIntensityAnalyzer()


def detect_emotions(text: str) -> dict[str, float]:
    tokens = re.findall(r"[\w']+|[^\w\s]", text.lower(), re.UNICODE)
    scores = {e: 0.0 for e in EMOTION_LEXICON}

    for i, tok in enumerate(tokens):
        multiplier = 1.0
        if i > 0 and tokens[i - 1] in INTENSIFIERS:
            multiplier = 1.6
        if i > 0 and tokens[i - 1] in NEGATORS:
            multiplier = -0.7
        if i > 1 and tokens[i - 2] in NEGATORS:
            multiplier = -0.5

        clean = tok.strip(".,!?;:")
        for emotion, words in EMOTION_LEXICON.items():
            if tok in words or clean in words:
                scores[emotion] += 1.0 * multiplier

    max_raw = max(scores.values()) if scores else 0.0
    if max_raw > 0:
        for k in scores:
            scores[k] = max(0.0, min(1.0, scores[k] / (max_raw + 0.5)))
    else:
        scores["neutral"] = 1.0

    v = vader.polarity_scores(text)
    if abs(v["compound"]) < 0.05 and max(scores.values()) < 0.3:
        scores["neutral"] = 0.85
    else:
        scores["neutral"] = max(0.0, 0.4 - max(scores.values()))

    total = sum(scores.values()) or 1.0
    for k in scores:
        scores[k] = round(scores[k] / total, 3)
    return scores


def analyze_full(text: str) -> dict[str, Any]:
    if not text or not text.strip():
        return {
            "label": "Neutral",
            "emoji": "😐",
            "compound": 0.0,
            "hybrid": 0.0,
            "pos": 0.0, "neu": 1.0, "neg": 0.0,
            "polarity": 0.0,
            "subjectivity": 0.0,
            "ml_label": "Neutral",
            "ml_proba": {"Negative": 0.0, "Positive": 0.0, "Neutral": 1.0},
            "cleaned_text": "",
            "emotions": {"neutral": 1.0},
            "dominant_emotion": "neutral",
            "explanation": "Empty message – nothing to analyze."
        }

    # 1. VADER
    v = vader.polarity_scores(text)
    compound = v["compound"]

    # 2. TextBlob
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity

    # 3. ML (TF-IDF + ensemble)
    ml = ml_predict(text)
    ml_label = ml["label"]
    ml_proba = ml["proba"]

    # Convert ML probability to continuous score roughly in [-1, 1]
    ml_score = ml_proba.get("Positive", 0) - ml_proba.get("Negative", 0)

    # Hybrid continuous score
    hybrid = 0.40 * compound + 0.25 * polarity + 0.35 * ml_score

    if hybrid >= 0.08:
        label = "Positive"
    elif hybrid <= -0.08:
        label = "Negative"
    else:
        label = "Neutral"

    # Soft override when ML is very confident
    max_ml = max(ml_proba.values())
    if max_ml > 0.65 and ml_label != label:
        label = ml_label

    emoji = LABEL_EMOJI[label]

    emotions = detect_emotions(text)
    emotions = {k: v for k, v in sorted(emotions.items(), key=lambda x: -x[1]) if v > 0.05}
    if not emotions:
        emotions = {"neutral": 1.0}
    dominant = max(emotions, key=emotions.get)

    intensity = "strong" if abs(hybrid) > 0.55 else "moderate" if abs(hybrid) > 0.25 else "mild"
    emotion_str = " | ".join(f"{e}: `{s:.2f}`" for e, s in list(emotions.items())[:4])

    explanation = (
        f"{emoji} **{label}** ({intensity})  •  Dominant emotion: **{dominant.title()}**\n\n"
        f"**Preprocessing**\n"
        f"- Cleaned tokens: `{ml['cleaned_text'] or '(none)'}`\n\n"
        f"**Sentiment scores**\n"
        f"- Hybrid: `{hybrid:.3f}`  (VADER 40% + TextBlob 25% + ML 35%)\n"
        f"- VADER compound: `{compound:.3f}`  |  TextBlob polarity: `{polarity:.3f}`\n"
        f"- Pos `{v['pos']:.2f}` · Neu `{v['neu']:.2f}` · Neg `{v['neg']:.2f}`  |  Subjectivity: `{subjectivity:.2f}`\n\n"
        f"**ML Ensemble (TF-IDF)**\n"
        f"- Predicted: **{ml_label}**\n"
        f"- Probabilities → Positive: `{ml_proba.get('Positive',0):.3f}`  "
        f"Negative: `{ml_proba.get('Negative',0):.3f}`  "
        f"Neutral: `{ml_proba.get('Neutral',0):.3f}`\n\n"
        f"**Emotions**\n{emotion_str}"
    )

    return {
        "label": label,
        "emoji": emoji,
        "compound": compound,
        "hybrid": hybrid,
        "pos": v["pos"],
        "neu": v["neu"],
        "neg": v["neg"],
        "polarity": polarity,
        "subjectivity": subjectivity,
        "ml_label": ml_label,
        "ml_proba": ml_proba,
        "cleaned_text": ml["cleaned_text"],
        "emotions": emotions,
        "dominant_emotion": dominant,
        "explanation": explanation,
    }


REPLY_TEMPLATES = {
    ("Positive", "joy"): [
        "😊✨ Your joy is contagious! What's the highlight of your day?",
        "🥰 Love the positive energy! Tell me more about what's making you smile.",
        "🎉 Awesome vibes! Keep that happiness flowing – what else is good?"
    ],
    ("Positive", "surprise"): [
        "😲 Wow, that sounds exciting! What surprised you the most?",
        "😮 Positive surprises are the best! Share more details!"
    ],
    ("Negative", "anger"): [
        "😠 I can feel the frustration. Want to vent a bit more? I'm listening.",
        "💢 That sounds really aggravating. How can I help you feel better?"
    ],
    ("Negative", "sadness"): [
        "😔 I'm sorry you're feeling down. It's okay to feel this way – I'm here.",
        "💔 That must be hard. Want to talk about what's weighing on you?"
    ],
    ("Negative", "fear"): [
        "😨 Sounds like something's worrying you. You're not alone – what's on your mind?",
        "😰 Anxiety can be tough. Want to share what's making you uneasy?"
    ],
    ("Negative", "disgust"): [
        "🤢 Yeah, that does sound unpleasant. Glad you shared – anything I can do?"
    ],
    ("Neutral", "neutral"): [
        "😐 Got it – neutral tone. What would you like to explore next?",
        "👍 Thanks for the message. Anything specific on your mind?"
    ],
}


def generate_reply(text: str, analysis: dict) -> str:
    label = analysis["label"]
    dominant = analysis["dominant_emotion"]
    key = (label, dominant)

    fallback_emotion = {
        "Positive": "joy",
        "Negative": "anger" if dominant in ("anger", "disgust") else "sadness",
        "Neutral": "neutral"
    }.get(label, "neutral")

    candidates = (
        REPLY_TEMPLATES.get(key)
        or REPLY_TEMPLATES.get((label, fallback_emotion))
        or REPLY_TEMPLATES[("Neutral", "neutral")]
    )
    idx = len(text) % len(candidates)
    return candidates[idx]


conversation_log: list[dict] = []


def add_to_log(user_msg: str, analysis: dict, bot_reply: str):
    conversation_log.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "user_message": user_msg,
        "cleaned_text": analysis.get("cleaned_text", ""),
        "sentiment_label": analysis["label"],
        "hybrid_score": round(analysis.get("hybrid", 0), 4),
        "vader_compound": round(analysis["compound"], 4),
        "textblob_polarity": round(analysis["polarity"], 4),
        "ml_label": analysis.get("ml_label"),
        "ml_proba": analysis.get("ml_proba"),
        "dominant_emotion": analysis["dominant_emotion"],
        "emotions": analysis["emotions"],
        "bot_reply": bot_reply.split("---")[0].strip(),
    })


def _get_export_dir() -> str:
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if os.access(script_dir, os.W_OK):
            return script_dir
    except Exception:
        pass
    return os.getcwd()


def export_json() -> str:
    path = os.path.join(_get_export_dir(), "sentiment_export.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(conversation_log, f, indent=2, ensure_ascii=False)
    return path


def export_csv() -> str:
    path = os.path.join(_get_export_dir(), "sentiment_export.csv")
    if not conversation_log:
        with open(path, "w", encoding="utf-8") as f:
            f.write("No data yet\n")
        return path

    fieldnames = [
        "timestamp", "user_message", "cleaned_text", "sentiment_label",
        "hybrid_score", "vader_compound", "textblob_polarity",
        "ml_label", "ml_proba", "dominant_emotion", "emotions", "bot_reply"
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in conversation_log:
            r = row.copy()
            r["emotions"] = json.dumps(r["emotions"])
            r["ml_proba"] = json.dumps(r.get("ml_proba", {}))
            writer.writerow(r)
    return path


def chatbot_response(message: str, history: list):
    if not message or not message.strip():
        return history, ""

    analysis = analyze_full(message)
    bot_text = generate_reply(message, analysis)

    full_reply = (
        f"{bot_text}\n\n"
        f"---\n"
        f"**Full Analysis**\n"
        f"{analysis['explanation']}"
    )

    add_to_log(message, analysis, full_reply)

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": full_reply}
    ]
    return history, ""


def do_export_json():
    path = export_json()
    return path, f"✅ Exported {len(conversation_log)} turns → `{path}`"


def do_export_csv():
    path = export_csv()
    return path, f"✅ Exported {len(conversation_log)} turns → `{path}`"


def clear_all():
    conversation_log.clear()
    return [], ""


CUSTOM_CSS = """
.gradio-container { max-width: 980px !important; margin: auto; }
"""

with gr.Blocks(title="Sentiment & Emotion Chatbot (NLP + ML)") as demo:
    gr.Markdown(
        """
        # 🎭 Sentiment + Emotion Analysis Chatbot
        **Full NLP Pipeline** → Tokenization · Stopword Removal · Lemmatization · TF-IDF · ML Ensemble  
        (Logistic Regression + Naive Bayes + Linear SVC)  +  VADER + TextBlob  +  Emotion Detection
        """
    )

    chatbot = gr.Chatbot(
        label="Conversation",
        height=480,
        avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=EmotionBot"),
        layout="bubble"
    )

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Type anything… e.g. 'I'm so excited but also a bit nervous!'",
            show_label=False,
            scale=8,
            container=False
        )
        send_btn = gr.Button("Send ➤", variant="primary", scale=1)

    with gr.Row():
        clear_btn = gr.Button("🗑️ Clear")
        export_json_btn = gr.Button("📥 Export JSON")
        export_csv_btn = gr.Button("📥 Export CSV")

    export_status = gr.Textbox(label="Export status", interactive=False)
    file_out = gr.File(label="Download export")

    with gr.Accordion("📊 How the analysis works", open=False):
        gr.Markdown(
            """
            ### Preprocessing (clean input handling)
            1. **Tokenization** – split into words  
            2. **Stopword removal** – remove common English stopwords  
            3. **Lemmatization** – reduce words to base form (WordNet)

            ### Machine Learning
            - **TF-IDF** vectorization (unigrams + bigrams)
            - Ensemble of three models:
              - Logistic Regression
              - Multinomial Naive Bayes
              - Linear Support Vector Classifier

            ### Hybrid Sentiment Score
            `0.40 × VADER + 0.25 × TextBlob + 0.35 × ML score`

            ### Emotions
            Joy · Anger · Sadness · Fear · Surprise · Disgust · Neutral
            """
        )

    gr.Examples(
        examples=[
            "I absolutely love this new feature! It's amazing 😍",
            "This is the worst experience I've ever had. So frustrating!",
            "The meeting is scheduled for 3 PM tomorrow.",
            "I'm not sure if I like it or not...",
            "Wow, this exceeded all my expectations!!!",
            "Ugh, another delay... so frustrating 😤",
            "I'm feeling really anxious about the presentation tomorrow.",
            "That news left me completely shocked and a bit sad."
        ],
        inputs=msg,
        label="Try these"
    )

    msg.submit(chatbot_response, [msg, chatbot], [chatbot, msg])
    send_btn.click(chatbot_response, [msg, chatbot], [chatbot, msg])
    clear_btn.click(clear_all, None, [chatbot, msg])

    export_json_btn.click(do_export_json, None, [file_out, export_status])
    export_csv_btn.click(do_export_csv, None, [file_out, export_status])


def run_cli():
    print("=" * 64)
    print("  Sentiment + Emotion Chatbot  (NLP + ML pipeline)")
    print("  Commands:  /export   /clear   /quit")
    print("=" * 64)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
            print("Goodbye! 👋")
            break

        if user_input.lower() == "/clear":
            conversation_log.clear()
            print("Conversation cleared.")
            continue

        if user_input.lower() == "/export":
            j = export_json()
            c = export_csv()
            print(f"Exported:\n  JSON → {j}\n  CSV  → {c}")
            continue

        analysis = analyze_full(user_input)
        bot_text = generate_reply(user_input, analysis)
        full = f"{bot_text}\n\n{analysis['explanation']}"

        add_to_log(user_input, analysis, full)

        print(f"\nBot: {bot_text}")
        print("-" * 50)
        print(analysis["explanation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sentiment & Emotion Chatbot (NLP + ML)")
    parser.add_argument("--cli", action="store_true", help="Run in terminal (CLI mode)")
    args = parser.parse_args()

    if args.cli:
        run_cli()
    else:
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="blue"),
            css=CUSTOM_CSS,
            show_error=True
        )