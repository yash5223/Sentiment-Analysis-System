from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import re, os
from collections import Counter
import math

app = Flask(__name__)
CORS(app)


FRONTEND_DIR = os.path.join(os.path.dirname(__file__), '..', 'frontend')

@app.route('/')
def index():
    return send_from_directory(FRONTEND_DIR, 'index.html')


# Lexicon-based sentiment analysis (no external ML dependencies)
POSITIVE_WORDS = {
    'good': 2, 'great': 3, 'excellent': 3, 'amazing': 3, 'wonderful': 3,
    'fantastic': 3, 'outstanding': 3, 'superb': 3, 'brilliant': 3, 'perfect': 3,
    'love': 3, 'loved': 3, 'best': 3, 'beautiful': 2, 'awesome': 3,
    'happy': 2, 'joy': 2, 'joyful': 2, 'pleased': 2, 'delighted': 3,
    'nice': 1, 'fine': 1, 'okay': 0.5, 'ok': 0.5, 'decent': 1,
    'positive': 2, 'helpful': 2, 'useful': 2, 'impressive': 2, 'remarkable': 2,
    'enjoy': 2, 'enjoyed': 2, 'enjoying': 2, 'like': 1, 'liked': 1, 'likes': 1,
    'recommend': 2, 'recommended': 2, 'excellent': 3, 'superior': 2,
    'fast': 1, 'quick': 1, 'efficient': 2, 'effective': 2, 'reliable': 2,
    'friendly': 2, 'kind': 2, 'caring': 2, 'professional': 2, 'skilled': 2,
    'innovative': 2, 'creative': 2, 'smart': 1, 'intelligent': 2, 'clever': 1,
    'clean': 1, 'clear': 1, 'simple': 1, 'easy': 1, 'smooth': 1,
    'strong': 1, 'powerful': 2, 'robust': 2, 'solid': 1, 'stable': 1,
    'win': 2, 'success': 2, 'successful': 2, 'achieve': 2, 'accomplished': 2,
    'thrilled': 3, 'excited': 2, 'enthusiastic': 2, 'passionate': 2,
    'grateful': 2, 'thankful': 2, 'appreciate': 2, 'appreciated': 2,
    'confident': 1, 'comfortable': 1, 'safe': 1, 'secure': 1,
    'fresh': 1, 'new': 0.5, 'improved': 2, 'better': 2, 'best': 3,
    'fun': 2, 'exciting': 2, 'interesting': 1, 'engaging': 2, 'captivating': 2,
}

NEGATIVE_WORDS = {
    'bad': -2, 'terrible': -3, 'awful': -3, 'horrible': -3, 'dreadful': -3,
    'poor': -2, 'worst': -3, 'hate': -3, 'hated': -3, 'disgusting': -3,
    'disappointing': -2, 'disappointed': -2, 'frustrating': -2, 'frustrated': -2,
    'useless': -2, 'broken': -2, 'failed': -2, 'failure': -3, 'fail': -2,
    'slow': -1, 'difficult': -1, 'hard': -0.5, 'complicated': -1,
    'ugly': -2, 'dirty': -2, 'messy': -1, 'confusing': -1, 'confused': -1,
    'annoying': -2, 'annoyed': -2, 'irritating': -2, 'angry': -2, 'mad': -2,
    'sad': -1, 'unhappy': -2, 'upset': -2, 'miserable': -3,
    'wrong': -1, 'incorrect': -1, 'broken': -2, 'buggy': -2, 'error': -1,
    'problem': -1, 'issue': -1, 'trouble': -1, 'difficult': -1,
    'waste': -2, 'wasted': -2, 'pointless': -2, 'worthless': -3,
    'expensive': -1, 'overpriced': -2, 'costly': -1,
    'unreliable': -2, 'unstable': -2, 'weak': -1, 'fragile': -1,
    'boring': -1, 'dull': -1, 'tedious': -2, 'mundane': -1,
    'dangerous': -2, 'unsafe': -2, 'risky': -1,
    'rude': -2, 'mean': -2, 'unfriendly': -2, 'unhelpful': -2,
    'never': -0.5, 'nobody': -0.5, 'nothing': -0.5,
    'unfortunately': -1, 'regret': -2, 'sorry': -0.5,
    'lack': -1, 'missing': -1, 'absent': -1, 'incomplete': -1,
}

NEGATION_WORDS = {'not', "n't", 'no', 'never', 'neither', 'nor', 'hardly', 'barely', 'scarcely'}
INTENSIFIERS = {'very': 1.5, 'really': 1.4, 'extremely': 2.0, 'absolutely': 2.0,
                'quite': 1.2, 'rather': 1.1, 'so': 1.3, 'too': 1.2,
                'incredibly': 2.0, 'utterly': 1.8, 'completely': 1.5}


def tokenize(text):
    text = text.lower()
    tokens = re.findall(r"\b\w+(?:'\w+)?\b", text)
    return tokens


def analyze_sentiment(text):
    if not text or not text.strip():
        return {"error": "Empty text provided"}

    tokens = tokenize(text)
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    score = 0.0
    word_scores = []
    pos_count = 0
    neg_count = 0
    neutral_count = 0

    i = 0
    while i < len(tokens):
        word = tokens[i]
        negated = False
        intensifier = 1.0

        # Check for negation in previous 3 words
        for j in range(max(0, i-3), i):
            if tokens[j] in NEGATION_WORDS:
                negated = True
                break

        # Check for intensifier in previous word
        if i > 0 and tokens[i-1] in INTENSIFIERS:
            intensifier = INTENSIFIERS[tokens[i-1]]

        word_score = 0
        if word in POSITIVE_WORDS:
            word_score = POSITIVE_WORDS[word] * intensifier
            if negated:
                word_score = -word_score * 0.5
        elif word in NEGATIVE_WORDS:
            word_score = NEGATIVE_WORDS[word] * intensifier
            if negated:
                word_score = -word_score * 0.5

        if word_score != 0:
            score += word_score
            word_scores.append({'word': word, 'score': round(word_score, 2)})
            if word_score > 0:
                pos_count += 1
            else:
                neg_count += 1
        elif word not in NEGATION_WORDS and word not in INTENSIFIERS and len(word) > 2:
            neutral_count += 1

        i += 1

    total_sentiment_words = pos_count + neg_count
    word_count = len(tokens)

    # Normalize score
    if total_sentiment_words > 0:
        normalized = score / (total_sentiment_words * 3)  # max per word is 3
        normalized = max(-1.0, min(1.0, normalized))
    else:
        normalized = 0.0

    # Determine label
    if normalized >= 0.15:
        label = "Positive"
        emoji = "😊"
        color = "positive"
    elif normalized <= -0.15:
        label = "Negative"
        emoji = "😞"
        color = "negative"
    else:
        label = "Neutral"
        emoji = "😐"
        color = "neutral"

    # Confidence
    if abs(normalized) >= 0.6:
        confidence = "High"
    elif abs(normalized) >= 0.3:
        confidence = "Medium"
    else:
        confidence = "Low"

    # Key phrases
    top_positive = sorted([w for w in word_scores if w['score'] > 0], key=lambda x: -x['score'])[:3]
    top_negative = sorted([w for w in word_scores if w['score'] < 0], key=lambda x: x['score'])[:3]

    return {
        "sentiment": label,
        "emoji": emoji,
        "color": color,
        "score": round(normalized, 3),
        "confidence": confidence,
        "word_count": word_count,
        "sentence_count": len(sentences),
        "sentiment_breakdown": {
            "positive_words": pos_count,
            "negative_words": neg_count,
            "neutral_words": neutral_count
        },
        "key_positive_words": [w['word'] for w in top_positive],
        "key_negative_words": [w['word'] for w in top_negative],
        "scored_words": word_scores[:10]
    }


@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400

    text = data['text']
    if len(text) > 5000:
        return jsonify({"error": "Text too long (max 5000 chars)"}), 400

    result = analyze_sentiment(text)
    return jsonify(result)


@app.route('/analyze-batch', methods=['POST'])
def analyze_batch():
    data = request.get_json()
    if not data or 'texts' not in data:
        return jsonify({"error": "No texts provided"}), 400

    texts = data['texts'][:10]  # max 10
    results = []
    for t in texts:
        result = analyze_sentiment(t)
        result['text'] = t[:100] + '...' if len(t) > 100 else t
        results.append(result)

    # Summary
    labels = [r['sentiment'] for r in results]
    label_counts = Counter(labels)

    return jsonify({
        "results": results,
        "summary": {
            "total": len(results),
            "positive": label_counts.get('Positive', 0),
            "negative": label_counts.get('Negative', 0),
            "neutral": label_counts.get('Neutral', 0),
            "average_score": round(sum(r['score'] for r in results) / len(results), 3)
        }
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "Sentiment Analysis API running"})


if __name__ == '__main__':
    app.run(debug=True, port=5000)