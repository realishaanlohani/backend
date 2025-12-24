# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in environment")

# configure gemini client
genai.configure(api_key=API_KEY)
# choose the model; you can change this if needed
model = genai.GenerativeModel("gemini-1.5-flash")

app = Flask(__name__)
CORS(app)

# The canonical club list (IDs must match keys used on frontend)
CLUB_PROMPT = """
You are a recommendation engine. The user will describe their interests and you must choose EXACTLY 5 club IDs from the list below.
Return ONLY the 5 club IDs separated by spaces or newlines. Use uppercase IDs exactly as given.

Available Clubs (IDs):
FOSSCU
CREATIVE_CELL
DINOBOTS
E_CELL
GDG
INNOGEEKS
KINESIS
SAEKIET
VOID
CP_BYTE

Club short descriptions:
FOSSCU: Open Source, Linux, Git & Github, Blockchain development
CREATIVE_CELL: Creative Arts, Graphic Design, Content Writing
DINOBOTS: Robotics & Automation, Electronics, Competitive Technical Events, Innovation & Research
E_CELL: Entrepreneurship, Event Management, Startup Promotion
GDG: Google Developer Group, Software Development, Emerging Google Technologies, Hackathons & Coding
INNOGEEKS: Full-Stack Development, Open Source Contribution, National Hackathons, Innovation & Problem Solving
KINESIS: Web Development, Android Development, Machine Learning & AI, UI/UX Design, Competitive Programming
SAEKIET: Mechanical Design, Automation, Automotive Manufacturing
VOID: Cybersecurity, Web3 & Blockchain, Ethical Hacking
CP_BYTE: Competitive Programming & Coding, Web & Android Dev, Machine Learning, AR/VR, Gen-AI, UI/UX

Rules:
- Return EXACTLY 5 IDs from the list above.
- Return only the IDs, separated by spaces (e.g. "VOID FOSSCU CP_BYTE KINESIS GDG").
- Do not add any extra text or punctuation.
"""

# helper: known club IDs
KNOWN_CLUBS = {"FOSSCU","CREATIVE_CELL","DINOBOTS","E_CELL","GDG","INNOGEEKS","KINESIS","SAEKIET","VOID","CP_BYTE"}

@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json() or {}
    user_prompt = (payload.get("prompt") or "").strip()
    if not user_prompt:
        return jsonify({"error": "Empty prompt"}), 400

    prompt = f"{CLUB_PROMPT}\nUser interests:\n{user_prompt}\n\nReturn the 5 club IDs now:"

    try:
        # Use a conservative temperature to reduce hallucinations
        response = model.generate_content(prompt, temperature=0.2, max_output_tokens=200)
        text = (response.text or "").strip()

        # sanitize & extract uppercase tokens that are valid club IDs
        tokens = [t.strip().upper() for t in text.replace("\n", " ").split() if t.strip()]
        selected = []
        for t in tokens:
            # some tokens could include punctuation, so strip non-alphanum and underscores
            cleaned = "".join(ch for ch in t if ch.isalnum() or ch == "_")
            if cleaned in KNOWN_CLUBS and cleaned not in selected:
                selected.append(cleaned)
            if len(selected) == 5:
                break

        # Fallback: if model output was invalid or fewer than 5, return top deterministic choices
        if len(selected) < 5:
            # simple fallback: pick remaining clubs deterministically
            for club in KNOWN_CLUBS:
                if club not in selected:
                    selected.append(club)
                if len(selected) == 5:
                    break

        return jsonify({"ids": " ".join(selected)})

    except Exception as e:
        # Be careful: do not leak sensitive info in production
        return jsonify({"error": "model error", "details": str(e)}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)

