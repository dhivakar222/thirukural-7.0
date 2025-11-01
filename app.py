# app.py
from flask import Flask, render_template, request, jsonify
import os
import argparse

# Optional OpenAI
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("⚠️ Warning: No OpenAI API key found. Reason generation will be disabled.")
        OPENAI_AVAILABLE = False
    else:
        client = OpenAI(api_key=api_key)
except Exception:
    OPENAI_AVAILABLE = False

# Import retrievers
try:
    from thirukkural_rag_full import load_and_flatten, RetrieverEmbeddings, RetrieverTFIDF, USE_EMBEDDINGS
except Exception:
    from fixed_retriever_flat import KuralRetrieverFixedFlat
    load_and_flatten = None
    RetrieverEmbeddings = None
    RetrieverTFIDF = None
    USE_EMBEDDINGS = False

# ------------------------------
# Flask app init
# ------------------------------
app = Flask(__name__)
DATA_PATH = "kurals.json"

# ------------------------------
# Build Retriever
# ------------------------------
def build_retriever(prefer_embeddings=True):
    if load_and_flatten is not None:
        flat = load_and_flatten(DATA_PATH)
        if prefer_embeddings and USE_EMBEDDINGS and RetrieverEmbeddings is not None:
            retr = RetrieverEmbeddings(flat)
        else:
            retr = RetrieverTFIDF(flat)
        return retr
    else:
        retr = KuralRetrieverFixedFlat(DATA_PATH)
        return retr

RETRIEVER = build_retriever(prefer_embeddings=False)

# ------------------------------
# Generate Reason Function (OpenAI)
# ------------------------------
def generate_reason(query, kural):
    if not OPENAI_AVAILABLE:
        return "Reason unavailable (OpenAI API key missing)."

    kural_text = kural.get("couplet") or kural.get("kural_tamil") or (kural.get("Line1", "") + " " + kural.get("Line2", ""))
    kural_meaning = kural.get("mv") or kural.get("kural_tamil_meaning") or kural.get("explanation", "")

    prompt = f"""
User Query: "{query}"
Kural (Tamil): "{kural_text}"
Kural Meaning (Tamil): "{kural_meaning}"

Explain in 2 simple Tamil sentences why this Thirukkural is relevant to the user's query.
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an assistant that explains Thirukkural wisdom simply and clearly in Tamil."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=120,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print("OpenAI API error:", e)
        return "Reason unavailable due to API error."

# ------------------------------
# Flask Routes
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/search")
def search():
    q = request.args.get("q", "").strip()
    top = int(request.args.get("top", "3"))

    if not q:
        return render_template("index.html", error="தயவுசெய்து உங்கள் கேள்வியை உள்ளிடவும்.")

    try:
        results = RETRIEVER.retrieve(q, top_n=top)
        # Filter out low similarity results
        filtered = []
        for r in results:
            if isinstance(r, (tuple, list)):
                k, score = r
            else:
                k = r
                score = r.get("score", 0)
            if score and score >= 0.05:  # threshold for relevance
                filtered.append((k, score))

        if not filtered:
            return render_template("result.html", query=q, results=[], error="எந்த குறளும் கிடைக்கவில்லை.")

        normalized = []
        for k, score in filtered:
            reason = generate_reason(q, k)
            normalized.append({
                "Number": k.get("kural_id"),
                "Line1": k.get("Line1"),
                "Line2": k.get("Line2"),
                "Translation": k.get("Translation"),
                "mv": k.get("mv"),
                "sp": k.get("sp"),
                "mk": k.get("mk"),
                "explanation": k.get("explanation"),
                "couplet": k.get("couplet"),
                "chapter_tamil": k.get("chapter_tamil"),
                "kural_id": k.get("kural_id"),
                "kural_tamil": k.get("kural_tamil"),
                "kural_english": k.get("kural_english"),
                "score": score,
                "reason": reason
            })

    except Exception as e:
        return render_template("index.html", error=f"Retrieval error: {e}")

    return render_template("result.html", query=q, results=normalized)


@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    top = int(request.args.get("top", "3"))

    if not q:
        return jsonify({"error": "no query provided"}), 400

    results = RETRIEVER.retrieve(q, top_n=top)

    # Filter out low similarity results
    filtered = []
    for r in results:
        if isinstance(r, (tuple, list)):
            k, score = r
        else:
            k = r
            score = r.get("score", 0)
        if score and score >= 0.05:
            filtered.append((k, score))

    if not filtered:
        return jsonify({"query": q, "results": [], "message": "எந்த குறளும் கிடைக்கவில்லை."})

    normalized = []
    for k, score in filtered:
        reason = generate_reason(q, k)
        normalized.append({
            "Number": k.get("kural_id"),
            "Line1": k.get("Line1"),
            "Line2": k.get("Line2"),
            "Translation": k.get("Translation"),
            "mv": k.get("mv"),
            "sp": k.get("sp"),
            "mk": k.get("mk"),
            "explanation": k.get("explanation"),
            "couplet": k.get("couplet"),
            "chapter_tamil": k.get("chapter_tamil"),
            "kural_id": k.get("kural_id"),
            "kural_tamil": k.get("kural_tamil"),
            "kural_english": k.get("kural_english"),
            "score": score,
            "reason": reason
        })

    return jsonify({"query": q, "results": normalized})

# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=5000, type=int)
    parser.add_argument("--prefer-embeddings", action="store_true")
    args = parser.parse_args()

    if args.prefer_embeddings:
        try:
            RETRIEVER = build_retriever(prefer_embeddings=True)
        except Exception as e:
            print("⚠️ Could not initialize embeddings retriever, using TF-IDF instead:", e)

    print(f"🚀 Running on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=True)
