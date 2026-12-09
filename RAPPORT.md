# Rapport technique — Assistant Navigabilité Cessna 172 (RAG multi-agents)

## 1. Objectif
Site web où l'on pose une question de navigabilité sur le Cessna 172. Le système choisit
automatiquement un agent spécialisé, cherche dans les documents de cet agent, et affiche
l'agent, la réponse et les passages sources.

## 2. Jeu de données (4 documents, maximum autorisé : 5)
| Fichier | Contenu | Source |
|---|---|---|
| `easa_tcds_172.pdf` | Fiche de certification EASA IM.A.051 (Cessna 172), 24 p. | easa.europa.eu |
| `poh_172s.pdf` | Manuel de vol (POH) du 172S, 499 p. | befa.org |
| `ac43_13_1b.pdf` | FAA AC 43.13-1B, réparation et inspection, 646 p. | faa.gov |
| `easa_part_m.pdf` | Easy Access Rules, navigabilité continue (UE 1321/2014), 1265 p. | easa.europa.eu |

La fiche FAA 3A12 n'a pas pu être récupérée automatiquement (le site DRS de la FAA renvoie
une page web, pas un PDF). Elle peut être ajoutée en la déposant dans `docs/` et en l'associant
à l'agent Certification dans `agents.py`. Les documents sont en anglais.

## 3. Architecture
```
Question ─► Sélecteur d'agent ─► Agent choisi ─► Retrieval (docs de l'agent) ─► Gemini ─► Réponse + sources
            (mots-clés + TF-IDF)                 (TF-IDF, top 5)
```
Fichiers : `agents.py` (agents + sélection), `rag.py` (pipeline), `app.py` (Flask),
`templates/index.html` (interface), `evaluate.py` (évaluation).

## 4. Pipeline RAG
1. **Chargement** : extraction du texte page par page avec `pypdf` ; pages quasi vides ignorées.
2. **Découpage** : segments de 1 400 caractères avec 300 de recouvrement (3 000 / 500 pour la petite fiche TCDS, dont les tableaux sont coupés sinon), chacun gardant document et page.
3. **Vectorisation** : TF-IDF (unigrammes + bigrammes, tf sous-linéaire) avec un tokenizer maison : mots vides restreints et réduction des mots à leur racine (repairing / repaired / repairs → repair). Index mis en cache (`index.pkl`).
4. **Recherche hybride** : similarité cosinus **limitée aux documents de l'agent choisi**, plus un bonus quand deux mots importants de la question apparaissent côte à côte dans le passage (ex. « electrical fire »). Top 8.
5. **Préparation de la requête** : les documents sont en anglais. Une question en français est traduite par Gemini (ou, sans clé, enrichie par un glossaire FR→EN) ; des synonymes du vocabulaire des documents sont ajoutés (weight → mass).
6. **Génération** : Gemini (`gemini-flash-lite-latest`) reçoit les extraits numérotés et doit répondre uniquement à partir d'eux, en citant `[n]`, en distinguant les variantes (172R, 172S…), ou dire qu'il ne sait pas. Nouvelle tentative automatique si le quota ou le réseau échoue.

Choix : TF-IDF plutôt qu'un modèle d'embeddings neuronal pour que le projet tourne sans téléchargement
de modèle ni service supplémentaire. C'est la limite principale du système (voir §8).

## 5. Agents
- **Agent Certification** → fiche TCDS (masses, moteur, bases de certification, titulaire).
- **Agent Utilisation de l'avion** → manuel de vol (procédures, vitesses, performances, urgences).
- **Agent Réparation** → AC 43.13-1B (corrosion, rivets, soudure, couples de serrage).
- **Agent Réglementation** → Part-M / navigabilité continue (responsabilités, CRS, ARC, licences).

## 6. Sélection de l'agent (méthode hybride)
Exécutée **avant** toute recherche documentaire. Deux signaux, pondérés 50/50 après normalisation :
- **Règles** : nombre de mots-clés de chaque agent présents dans la question (FR/EN).
- **Similarité** : cosinus TF-IDF entre la question et la description + mots-clés de chaque agent.

Justification : les règles sont précises mais fragiles ; la similarité attrape les formulations
moins directes. Les scores de chaque agent sont affichés dans l'interface pour prouver le choix.

## 7. Évaluation (`python evaluate.py`)
- **20 questions** écrites avec le système : **20/20 (100 %)**. Ce chiffre est optimiste : les mots-clés ont été écrits en connaissant ces questions.
- **6 questions « difficiles »** ajoutées ensuite, sans réglage : **3/6**. Erreurs :
  « Is a pilot allowed to perform maintenance on his own plane? » → Utilisation (attendu Réglementation) ;
  « What is the wing span of the airplane? » → Réglementation (attendu Certification) ;
  « Which document proves the aircraft meets the approved design? » → Réglementation (attendu Certification).
- **Total : 23/26 (88 %)**, mais le chiffre réaliste pour des questions nouvelles est plus proche de la seconde série.

Cause des erreurs : peu de mots-clés explicites, et recouvrement thématique entre Certification et Réglementation.
Pistes : classification par LLM en second avis quand l'écart entre les deux meilleurs scores est faible,
embeddings neuronaux, jeu de test plus large.

### Test de bout en bout (`python e2e_test.py`, serveur lancé avec une clé Gemini)
18 questions (FR et EN) : agent attendu **et** fait attendu dans la réponse (ex. masse maximale 2 550 lb, vitesse de plané 68 KIAS, moteur Lycoming IO-360, procédure d'incendie électrique). **Résultat final : 18/18.** Les problèmes trouvés et corrigés au fil des essais :
- Départ à **6/18** : quota Gemini dépassé (2 appels par question), segments qui coupaient les tableaux de la fiche TCDS, mots-clés d'agent manquants (baggage, usable fuel).
- Le mot « fire » était supprimé par la liste de mots vides de scikit-learn : la procédure d'incendie électrique (POH p. 60) restait introuvable. Liste remplacée par une liste restreinte.
- La recherche comparait les mots tels quels (« repairing » ≠ « repair ») : ajout de la réduction à la racine, ce qui a permis de retrouver « Repairing Cracked Members » (AC 43.13 p. 181).
- La détection du français était cassée (expression régulière corrompue) : « Que faire en cas de panne moteur en vol ? » n'était pas traduite et « vol » retrouvait le bouton VOL (volume) du poste radio. Corrigé, avec un test de régression.
- Certaines questions touchent deux documents (VNE, capacité carburant : fiche TCDS et manuel de vol) : on accepte l'un ou l'autre agent si la réponse est juste.
Les questions et leurs faits attendus ont été écrits par nous : le résultat prouve que ces cas fonctionnent, pas que tout fonctionne.

La qualité des réponses reste dépendante de Gemini (délais dépassés ou quota gratuit de 20 requêtes/jour sur `gemini-2.5-flash`, d'où le choix du modèle `flash-lite`).

## 8. Limites
- Recherche lexicale : mauvaise sur les synonymes et sur les tableaux/schémas des PDF.
- Un seul agent par question : une question à cheval sur deux domaines n'interroge qu'un document.
- Documents en anglais, question en français : dépend de la traduction.
- Les réponses sont une aide à la recherche, pas une référence réglementaire : toujours vérifier dans le document source.
