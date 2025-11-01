"""
thirukkural_rag_full.py
Thirukkural RAG retriever with extended fields support.
"""
import os
import sys
import json
import argparse
import threading

# Optional dependencies
USE_EMBEDDINGS = False
try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    USE_EMBEDDINGS = True
except Exception:
    USE_EMBEDDINGS = False

try:
    import numpy as np
except Exception:
    print("Please install numpy. (pip install numpy)")
    raise

# TF-IDF fallback
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# TTS
try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False

# Voice input
try:
    import speech_recognition as sr
    VOICE_AVAILABLE = True
except Exception:
    VOICE_AVAILABLE = False

DATA_PATH = "kurals.json"

# ------------------------------
# Load and flatten full Thirukkural JSON
# ------------------------------
def load_and_flatten(path=DATA_PATH):
    with open(path, 'r', encoding='utf-8') as f:
        chapters = json.load(f)
    flat = []
    for ch in chapters:
        ch_id = ch.get("chapter_id")
        ch_tam = ch.get("chapter_tamil")
        ch_eng = ch.get("chapter_english")
        for k in ch.get("kurals", []):
            flat.append({
                "chapter_id": ch_id,
                "chapter_tamil": ch_tam,
                "chapter_english": ch_eng,
                "kural_id": k.get("Number"),
                "Line1": k.get("Line1"),
                "Line2": k.get("Line2"),
                "kural_tamil": (k.get("Line1","") + " " + k.get("Line2","")).strip(),
                "kural_tamil_meaning": k.get("mv") or k.get("explanation") or k.get("mk") or "",
                "kural_english": k.get("Translation") or k.get("couplet") or "",
                "Translation": k.get("Translation"),
                "mv": k.get("mv"),
                "sp": k.get("sp"),
                "mk": k.get("mk"),
                "explanation": k.get("explanation"),
                "couplet": k.get("couplet")
            })
    return flat

# ------------------------------
# TTS function
# ------------------------------
def speak(text):
    if not TTS_AVAILABLE:
        return
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print("(TTS error)", e)

# ------------------------------
# TF-IDF Retriever
# ------------------------------
class RetrieverTFIDF:
    def __init__(self, flat):
        self.flat = flat
        corpus = [" ||| ".join([
            k.get("kural_english",""),
            k.get("kural_tamil",""),
            k.get("kural_tamil_meaning","")
        ]) for k in flat]
        self.vectorizer = TfidfVectorizer(max_features=50000, stop_words='english')
        self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query, top_n=5):
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix).flatten()
        idxs = sims.argsort()[::-1][:top_n]
        results = []
        for i in idxs:
            k = self.flat[int(i)]
            results.append((k, float(sims[int(i)])))
        return results

# ------------------------------
# Sentence-Transformer Embeddings Retriever
# ------------------------------
class RetrieverEmbeddings:
    def __init__(self, flat, model_name="all-MiniLM-L6-v2", device=None):
        self.flat = flat
        texts = [(k.get("kural_tamil","") + " " + k.get("kural_english","")).strip() for k in flat]
        self.model = SentenceTransformer(model_name, device=device)
        self.embeddings = self.model.encode(texts, convert_to_tensor=True, show_progress_bar=True)

    def retrieve(self, query, top_n=5):
        q_emb = self.model.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(q_emb, self.embeddings)[0]
        try:
            import numpy as np
            arr = scores.cpu().numpy()
        except Exception:
            arr = scores.numpy()
        idxs = arr.argsort()[::-1][:top_n]
        results = []
        for i in idxs:
            k = self.flat[int(i)]
            results.append((k, float(arr[int(i)])))
        return results

# ------------------------------
# Interactive Mode
# ------------------------------
def interactive_mode(flat, retriever, use_voice=False, tts=True, top_n=1):
    print("\nWelcome to Thirukkural RAG (type 'exit' to quit)\n")
    if use_voice and not VOICE_AVAILABLE:
        print("Voice input requested but SpeechRecognition not available. Falling back to text input.")
        use_voice = False

    if tts and not TTS_AVAILABLE:
        print("TTS not available. Install pyttsx3 for speech output.")

    recognizer = sr.Recognizer() if use_voice else None
    mic = sr.Microphone() if use_voice else None

    while True:
        if use_voice:
            print("🎤 Listening... Speak your query after the beep (or say 'exit'):")
            with mic as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.6)
                audio = recognizer.listen(source, phrase_time_limit=8)
            try:
                q = recognizer.recognize_google(audio)
                print("You said:", q)
            except Exception as e:
                print("Could not understand audio:", e)
                q = input("Type your query instead: ").strip()
        else:
            q = input("Enter query (or 'exit'): ").strip()

        if not q:
            continue
        if q.lower() in ("exit","quit"):
            print("Goodbye!")
            break

        results = retriever.retrieve(q, top_n=top_n)
        print("\nTop Results:\n")
        for idx, (k, score) in enumerate(results, start=1):
            print(f"Rank {idx} | Score: {score:.4f}")
            print("Chapter:", k.get("chapter_english") or k.get("chapter_tamil"))
            print("Kural ID:", k.get("kural_id"))
            print("Line 1:", k.get("Line1"))
            print("Line 2:", k.get("Line2"))
            print("Kural Tamil:", k.get("kural_tamil"))
            print("Kural English:", k.get("kural_english"))
            print("Translation:", k.get("Translation"))
            print("MV:", k.get("mv"))
            print("SP:", k.get("sp"))
            print("MK:", k.get("mk"))
            print("Explanation:", k.get("explanation"))
            print("Couplet:", k.get("couplet"))
            print("-"*50)
            if tts:
                try:
                    speak(k.get("kural_tamil",""))
                    speak(k.get("kural_english",""))
                except Exception:
                    pass
        print("\n")

# ------------------------------
# Build & Run
# ------------------------------
def build_and_run(use_voice=False, tts=True, top_n=1, prefer_embeddings=True):
    flat = load_and_flatten(DATA_PATH)
    print(f"Loaded {len(flat)} kurals.")
    retriever = None

    if prefer_embeddings and USE_EMBEDDINGS:
        print("Using sentence-transformers embeddings mode.")
        device = "cuda" if (torch.cuda.is_available()) else "cpu"
        retriever = RetrieverEmbeddings(flat, device=device)
    else:
        if prefer_embeddings and not USE_EMBEDDINGS:
            print("Sentence-transformers not available. Falling back to TF-IDF mode.")
        else:
            print("Using TF-IDF mode.")
        retriever = RetrieverTFIDF(flat)

    interactive_mode(flat, retriever, use_voice=use_voice, tts=tts, top_n=top_n)

# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thirukkural RAG with full fields support")
    parser.add_argument("--voice", action="store_true", help="Enable voice input.")
    parser.add_argument("--no-tts", action="store_true", help="Disable TTS output.")
    parser.add_argument("--top", type=int, default=1, help="Number of top results to show.")
    parser.add_argument("--prefer-embeddings", action="store_true", help="Prefer sentence-transformers embeddings if available.")
    args = parser.parse_args()

    build_and_run(use_voice=args.voice, tts=(not args.no_tts), top_n=args.top, prefer_embeddings=args.prefer_embeddings)
