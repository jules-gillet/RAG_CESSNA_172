from flask import Flask, request, jsonify, render_template
from agents import select_agent
import rag

app = Flask(__name__)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/ask")
def ask():
    q = (request.json or {}).get("question", "").strip()
    if not q:
        return jsonify(error="Question vide"), 400
    agent, details = select_agent(q)           # 1) choix de l'agent AVANT la recherche
    passages = rag.retrieve(q, agent)           # 2) retrieval dans ses documents
    answer = rag.generate(q, agent, passages)   # 3) génération
    return jsonify(agent=agent, scores=details, answer=answer, sources=passages)


if __name__ == "__main__":
    rag.INDEX = rag.build_index()
    app.run(port=5000, debug=False)
