"""Pipeline RAG : chargement PDF -> découpage -> vectorisation TF-IDF -> recherche -> génération Gemini."""
import os, pickle, re
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from agents import AGENTS

BASE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(BASE, "docs")
CACHE = os.path.join(BASE, "index.pkl")
CHUNK, OVERLAP = 1400, 300
CHUNK_BY_DOC = {"easa_tcds_172.pdf": (3000, 500)}  # petite fiche structurée : segments plus larges
MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
API_KEY = lambda: os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def gemini(prompt, system=None, max_tokens=1500):
    """Appel REST à l'API Gemini (generateContent)."""
    import json, urllib.request
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.2}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": API_KEY()})
    import time, urllib.error
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                d = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < 4:
                time.sleep(15 * (attempt + 1))  # quota gratuit : on attend puis on réessaie
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):  # coupure réseau / délai dépassé
            if attempt < 4:
                time.sleep(4 * (attempt + 1))
                continue
            raise
    return "".join(x.get("text", "") for x in d["candidates"][0]["content"]["parts"]).strip()


def load_chunks():
    chunks = []
    for f in sorted(os.listdir(DOCS)):
        if not f.lower().endswith(".pdf"):
            continue
        for p, page in enumerate(PdfReader(os.path.join(DOCS, f)).pages, 1):
            text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
            if len(text) < 80:
                continue
            size, ov = CHUNK_BY_DOC.get(f, (CHUNK, OVERLAP))
            start = 0
            while start < len(text):
                chunks.append({"doc": f, "page": p, "text": text[start:start + size]})
                if start + size >= len(text):
                    break
                start += size - ov
    return chunks


def build_index():
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    chunks = load_chunks()
    vec = TfidfVectorizer(tokenizer=tok, lowercase=False, token_pattern=None, ngram_range=(1, 2),
                          sublinear_tf=True, min_df=1, max_features=400000)
    mat = vec.fit_transform([c["text"] for c in chunks])
    idx = {"chunks": chunks, "vec": vec, "mat": mat}
    pickle.dump(idx, open(CACHE, "wb"))
    return idx


INDEX = None

# Liste de mots vides restreinte (celle de scikit-learn supprime à tort "fire", "system", "front", "bottom"...)
STOP = set("a an and are as at be by do does for from has have how i in is it of on or should that the their there "
           "this to was what when where which who why will with can could would about into than then these those "
           "your you my me we our if so not no".split())

def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def tok(text):
    """Tokenizer : minuscules, sans mots vides, racine simplifiée (repairing/repaired/repairs -> repair)."""
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


GLOSSAIRE = {"panne moteur": "engine failure", "panne": "failure", "moteur": "engine", "décollage": "takeoff",
    "atterrissage": "landing", "vitesse": "speed", "décrochage": "stall", "volets": "flaps", "carburant": "fuel",
    "masse maximale": "maximum weight", "masse": "weight", "centrage": "center of gravity", "huile": "oil",
    "incendie": "fire", "urgence": "emergency", "plané": "glide", "remise de gaz": "go-around",
    "réparation": "repair", "réparer": "repair", "corrosion": "corrosion", "soudure": "welding", "tôle": "sheet metal",
    "fissure": "crack", "boulon": "bolt", "écrou": "nut", "couple de serrage": "torque", "câble": "cable",
    "navigabilité continue": "continuing airworthiness", "navigabilité": "airworthiness", "responsable": "responsible",
    "propriétaire": "owner", "programme d'entretien": "maintenance programme", "entretien": "maintenance",
    "certificat d'examen de navigabilité": "airworthiness review certificate", "licence": "licence",
    "remise en service": "release to service", "certificat": "certificate", "hélice": "propeller",
    "capacité": "capacity", "titulaire": "holder", "limitations": "limitations", "inspection": "inspection"}


FR_WORDS = set("le la les des du de un une est que quel quelle quels quelles comment qui pour en cas dans sur faut faire "
               "quoi quand ou et au aux avec sans doit dois puis-je peut ce cette ces il elle vol".split())


def looks_french(q):
    if re.search("[àâçéèêëîïôûùœ]", q.lower()):
        return True
    return len(set(re.findall(r"[a-z']+", q.lower())) & FR_WORDS) >= 2


def to_english(question):
    """Les documents sont en anglais : on traduit/enrichit la requête avant la recherche."""
    if not looks_french(question):
        return question
    if API_KEY():
        try:
            return gemini("Translate this aviation question into English, output only the translation: " + question, max_tokens=100)
        except Exception:
            pass
        except Exception:
            pass
    q = question.lower()
    extra = [en for fr, en in sorted(GLOSSAIRE.items(), key=lambda x: -len(x[0])) if fr in q]
    return " ".join(extra) if extra else question  # que les termes anglais (évite "vol" = bouton VOL du poste radio)


SYNONYMES = {"weight": "mass masses", "takeoff weight": "maximum takeoff landing masses", "mtow": "maximum takeoff masses",
             "fuel capacity": "fuel tank usable unusable", "speed": "airspeed", "wing span": "span dimensions"}


def expand(q):
    """Ajoute les synonymes du vocabulaire des documents (ex. weight -> mass)."""
    low = q.lower()
    return q + " " + " ".join(v for k, v in SYNONYMES.items() if k in low)


_STEMMED = {}


def phrase_bonus(q, texts, per=0.06, cap=3):
    """Hybride : bonus quand deux mots-clés consécutifs de la question apparaissent côte à côte dans le passage."""
    words = tok(q)
    bigrams = {f"{a} {b}" for a, b in zip(words, words[1:])}
    out = np.zeros(len(texts))
    for i, t in enumerate(texts):
        st = _STEMMED.get(t)
        if st is None:
            st = _STEMMED[t] = " " + " ".join(tok(t)) + " "
        out[i] = min(cap, sum(1 for bg in bigrams if f" {bg} " in st)) * per
    return out


def retrieve(question, agent, k=8):
    """Recherche restreinte aux documents de l'agent choisi (retrieval APRÈS sélection)."""
    global INDEX
    INDEX = INDEX or build_index()
    allowed = set(AGENTS[agent]["docs"])
    ids = [i for i, c in enumerate(INDEX["chunks"]) if c["doc"] in allowed]
    qtext = expand(to_english(question))
    sims = cosine_similarity(INDEX["vec"].transform([qtext]), INDEX["mat"][ids])[0]
    sims = sims + phrase_bonus(qtext, [INDEX["chunks"][i]["text"] for i in ids])
    top = np.argsort(sims)[::-1][:k]
    return [{**INDEX["chunks"][ids[j]], "score": round(float(sims[j]), 3)} for j in top if sims[j] > 0]


def generate(question, agent, passages):
    ctx = "\n\n".join(f"[{i+1}] ({p['doc']}, p.{p['page']}) {p['text']}" for i, p in enumerate(passages))
    if not API_KEY():
        return ("(Mode sans clé API : extraits les plus pertinents, pas de rédaction par le LLM.)\n\n"
                + "\n\n".join(f"• {p['text'][:450]}…" for p in passages[:3]))
    system = (AGENTS[agent]["prompt"] + " Réponds en français, de façon concise, UNIQUEMENT à partir des "
              "extraits fournis, en citant les numéros [n]. Note : le vocabulaire varie (weight = mass, MTOW = Maximum Takeoff/Maximum Masses ; donne les valeurs par catégorie si besoin ; si plusieurs variantes ou modèles (172R, 172S...) sont cités, indique la valeur de chacun et précise lequel correspond à la question). Si les extraits ne contiennent vraiment pas la réponse, dis-le.")
    try:
        return gemini(f"Extraits :\n{ctx}\n\nQuestion : {question}", system=system)
    except Exception as e:
        extraits = "\n\n".join(f"- {p['text'][:350]}…" for p in passages[:3])
        return (f"⚠️ Gemini est momentanément injoignable ({type(e).__name__}). Réessaie dans quelques secondes. "
                f"Voici en attendant les extraits trouvés :\n\n{extraits}")
