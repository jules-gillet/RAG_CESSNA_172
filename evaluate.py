"""Évaluation de la sélection d'agent sur des questions étiquetées."""
from agents import select_agent, AGENTS

C, U, R, G = "Agent Certification", "Agent Utilisation de l'avion", "Agent Réparation", "Agent Réglementation"
TESTS = [
    ("What is the maximum takeoff weight of the Model 172S?", C),
    ("Which engine is installed on the 172R according to the type certificate?", C),
    ("Quelle est la capacité de carburant du 172 selon la TCDS ?", C),
    ("Who is the type certificate holder?", C),
    ("What is the certification basis of the Cessna 172?", C),
    ("Que faire en cas de panne moteur après le décollage ?", U),
    ("What is the best glide speed of the 172S?", U),
    ("Quelle est la vitesse de décrochage volets sortis ?", U),
    ("What are the steps of the before takeoff checklist?", U),
    ("How do I do a go-around in the Skyhawk?", U),
    ("How to repair corrosion on aluminum skin?", R),
    ("What torque should be applied to bolts and nuts?", R),
    ("Comment réaliser une soudure sur un tube en acier ?", R),
    ("How should a safety wire be installed?", R),
    ("What is the acceptable method to repair a crack in sheet metal?", R),
    ("Qui est responsable de la navigabilité continue d'un aéronef ?", G),
    ("What is required to issue a certificate of release to service?", G),
    ("Qu'est-ce qu'un certificat d'examen de navigabilité (ARC) ?", G),
    ("What does Part-M require for the maintenance programme?", G),
    ("Quelles licences de personnel Part-66 sont nécessaires ?", G),
    # --- questions "difficiles" ajoutées sans mots-clés évidents (test de généralisation)
    ("How much can the aircraft carry in the baggage area?", U),
    ("Is a pilot allowed to perform maintenance on his own plane?", G),
    ("What is the wing span of the airplane?", C),
    ("How do I make sure a hose clamp is tight enough?", R),
    ("What happens when the oil pressure drops during cruise?", U),
    ("Which document proves the aircraft meets the approved design?", C),
]

ok = 0
for q, exp in TESTS:
    got, _ = select_agent(q)
    ok += got == exp
    print("OK " if got == exp else "KO ", q, "->", got, "" if got == exp else f"(attendu {exp})")
print(f"\nPrécision : {ok}/{len(TESTS)} = {100*ok/len(TESTS):.0f} %")
