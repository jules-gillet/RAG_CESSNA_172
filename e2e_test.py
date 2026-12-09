"""Test de bout en bout : agent attendu + faits attendus dans la réponse (appelle /api/ask).
Usage : python e2e_test.py [url]   (le serveur doit tourner avec GEMINI_API_KEY)"""
import json, re, sys, time, urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000") + "/api/ask"
C, U, R, G = "Agent Certification", "Agent Utilisation de l'avion", "Agent Réparation", "Agent Réglementation"

# (question, agent attendu, regex que la réponse doit contenir, regex source facultatif)
CASES = [
    ("What is the maximum takeoff weight of the 172S?", C, r"2[ ,.]?550|1[ ,.]?157"),
    ("Quelle est la masse maximale au décollage du 172S ?", C, r"2[ ,.]?550|1[ ,.]?157"),
    ("Who is the type certificate holder of the Model 172?", C, r"Textron"),
    ("Which engine is fitted on the 172S?", C, r"IO-360|Lycoming"),
    ("What is the never exceed speed (VNE) of the 172?", (C, U), r"163"),
    ("Quelle est la vitesse de plané optimale en cas de panne moteur ?", U, r"68"),
    ("Que faire en cas de panne moteur en vol ?", U, r"68"),  # régression : \"vol\" ne doit pas matcher le bouton VOL
    ("What are the engine fire in flight procedures?", U, r"(?i)mixture.*idle cut|idle cut.?off|fuel.*off"),
    ("What is the maximum baggage weight in area 1?", U, r"120"),
    ("What is the total fuel capacity and usable fuel of the 172S?", (C, U), r"56|53"),
    ("What should I do in case of an electrical fire?", U, r"(?i)master|avionics|vents"),
    ("How should corrosion be removed from aluminum alloy?", R, r"(?i)corrosion"),
    ("What is the purpose of safety wire on fasteners?", R, r"(?i)safety|wire|lock"),
    ("How do you inspect a bolt for torque and installation?", R, r"(?i)torque|bolt"),
    ("Comment réparer une fissure dans une tôle d'aluminium ?", R, r"(?i)crack|fissure|stop.?drill|doubler|patch|rivet|percer"),
    ("Qui est responsable de la navigabilité continue d'un aéronef ?", G, r"(?i)owner|propriétaire|CAMO|responsab"),
    ("What is an airworthiness review certificate (ARC)?", G, r"(?i)airworthiness review|ARC|certificat"),
    ("What is required to issue a certificate of release to service?", G, r"(?i)release to service|CRS|maintenance|certif"),
    ("Does Part-M require an aircraft maintenance programme?", G, r"(?i)maintenance programme|programme"),
]
BAD = re.compile(r"ne contien(?:nen)?t (?:pas|vraiment pas)|Erreur Gemini|Mode sans clé|n'est pas (?:mentionn|précis)")


def ask(q):
    req = urllib.request.Request(URL, data=json.dumps({"question": q}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


ok = 0
for q, agent, rx in CASES:
    try:
        d = ask(q)
    except Exception as e:
        print("ERR", q, e); time.sleep(8); continue
    a_ok = d["agent"] in (agent if isinstance(agent, tuple) else (agent,))
    f_ok = bool(re.search(rx, d["answer"])) and not BAD.search(d["answer"])
    ok += a_ok and f_ok
    print(("PASS" if a_ok and f_ok else "FAIL"), "| agent", "ok" if a_ok else f"{d['agent']} (attendu {agent})",
          "| faits", "ok" if f_ok else "KO", "|", q)
    if not (a_ok and f_ok):
        print("     réponse :", d["answer"][:300].replace("\n", " "))
        print("     pages   :", [(s["page"], s["score"]) for s in d["sources"]])
    time.sleep(5)  # quota gratuit Gemini
print(f"\nRésultat : {ok}/{len(CASES)}")
