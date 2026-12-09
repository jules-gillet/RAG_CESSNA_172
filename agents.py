"""Agents spécialisés + sélection automatique (hybride mots-clés + similarité TF-IDF)."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

AGENTS = {
    "Agent Certification": {
        "docs": ["easa_tcds_172.pdf"],
        "description": (
            "Certification de type du Cessna 172 : fiche de données de certification (TCDS), "
            "bases de certification, limitations approuvées, masses maximales, moteur, hélice, "
            "types de variantes, dimensions, carburant, équipements, titulaire du certificat."
        ),
        "keywords": ["tcds", "type certificate", "certificat de type", "certification", "certified",
                     "variante", "model", "modèle", "maximum weight", "masse maximale", "mtow",
                     "engine", "moteur", "propeller", "hélice", "datum", "airworthiness limitations",
                     "holder", "titulaire", "certification basis", "easa.a", "limitations de type",
                     "fuel capacity", "capacité carburant", "172s", "172r", "variants"],
        "prompt": "Tu es l'agent Certification : expert de la certification de type du Cessna 172 (TCDS EASA).",
    },
    "Agent Utilisation de l'avion": {
        "docs": ["poh_172s.pdf"],
        "description": (
            "Utilisation du Cessna 172S par le pilote : manuel de vol (POH), procédures normales "
            "et d'urgence, check-lists, performances, vitesses, décollage, atterrissage, panne moteur, "
            "incendie, systèmes de l'avion, avionique, masse et centrage, limitations d'exploitation."
        ),
        "keywords": ["poh", "manuel de vol", "pilot", "pilote", "checklist", "check-list", "procedure",
                     "procédure", "emergency", "urgence", "engine failure", "panne", "fire", "incendie",
                     "takeoff", "décollage", "landing", "atterrissage", "stall", "décrochage",
                     "speed", "vitesse", "vne", "vso", "vy", "vx", "performance", "flaps", "volets",
                     "cruise", "croisière", "climb", "montée", "weight and balance", "centrage",
                     "avionics", "garmin", "g1000", "fuel system", "oil", "huile", "cockpit",
                     "approach", "approche", "baggage", "bagage", "bagages", "usable fuel", "fuel tank", "cabin", "seat", "siège", "glide", "plané", "go-around", "remise de gaz"],
        "prompt": "Tu es l'agent Utilisation de l'avion : expert du manuel de vol (POH) du Cessna 172S.",
    },
    "Agent Réparation": {
        "docs": ["ac43_13_1b.pdf"],
        "description": (
            "Réparation, inspection et maintenance des aéronefs selon la circulaire FAA AC 43.13-1B : "
            "corrosion, rivets, soudure, tôlerie, réparations structurales, câbles de commande, "
            "fixations boulons, couples de serrage, inspection, matériaux, composites, bois, toile."
        ),
        "keywords": ["repair", "réparation", "réparer", "rivet", "weld", "soudure", "corrosion", "bolt",
                     "boulon", "torque", "couple de serrage", "inspection", "patch", "crack", "fissure",
                     "sheet metal", "tôle", "fastener", "fixation", "cable", "câble", "turnbuckle",
                     "safety wire", "freinage", "splice", "aluminium", "aluminum", "composite",
                     "fabric", "toile", "wood", "bois", "wire", "ac 43.13", "tube", "dent", "bosse",
                     "damage", "dommage", "hardware", "nut", "écrou", "bearing", "palier", "hose", "flexible"],
        "prompt": "Tu es l'agent Réparation : expert des pratiques de réparation et d'inspection (AC 43.13-1B).",
    },
    "Agent Réglementation": {
        "docs": ["easa_part_m.pdf"],
        "description": (
            "Réglementation européenne de navigabilité continue (Règlement UE 1321/2014, Part-M, "
            "Part-145, Part-CAMO, Part-66) : responsabilités du propriétaire, programme d'entretien, "
            "certificat d'examen de navigabilité (ARC), certificat de remise en service (CRS), "
            "licences de personnel, organismes agréés, directives de navigabilité."
        ),
        "keywords": ["regulation", "règlement", "réglementation", "part-m", "part m", "part-145",
                     "part-66", "camo", "arc", "crs", "certificate of release", "release to service",
                     "remise en service", "airworthiness review", "examen de navigabilité", "owner",
                     "propriétaire", "responsibility", "responsabilité", "maintenance programme",
                     "programme d'entretien", "licence", "license", "b1", "airworthiness directive",
                     "directive de navigabilité", "ad ", "1321/2014", "approved", "agréé", "csn",
                     "continuing airworthiness", "navigabilité continue", "legal", "obligation", "eu "],
        "prompt": "Tu es l'agent Réglementation : expert de la réglementation EASA de navigabilité continue.",
    },
}

_names = list(AGENTS)
_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")
_mat = _vec.fit_transform([AGENTS[n]["description"] + " " + " ".join(AGENTS[n]["keywords"]) for n in _names])


def _norm(s):
    return s / s.sum() if s.sum() > 0 else s


def select_agent(question: str, w_kw=0.5, w_emb=0.5):
    """Retourne (agent, détails). Combine règles par mots-clés et similarité cosinus."""
    q = question.lower()
    kw = np.array([sum(1 for k in AGENTS[n]["keywords"] if re.search(r"(?<!\w)" + re.escape(k.strip()), q))
                   for n in _names], dtype=float)
    sim = cosine_similarity(_vec.transform([question]), _mat)[0]
    score = w_kw * _norm(kw) + w_emb * _norm(sim)
    if score.sum() == 0:  # aucune info : agent par défaut
        score = np.array([0, 1, 0, 0], dtype=float)
    i = int(score.argmax())
    details = [{"agent": n, "keyword": float(kw[j]), "similarity": round(float(sim[j]), 3),
                "score": round(float(score[j]), 3)} for j, n in enumerate(_names)]
    return _names[i], details
