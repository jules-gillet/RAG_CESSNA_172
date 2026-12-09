# Assistant Navigabilité Cessna 172 (RAG multi-agents)

Site web où l'on pose une question sur le Cessna 172, en français ou en anglais. Le système choisit automatiquement un agent spécialisé, cherche la réponse dans les documents officiels de cet agent, puis fait rédiger une réponse par un modèle de langage (Gemini) en citant les pages sources.

Ce README est écrit pour pouvoir reprendre le projet longtemps après, sans rien se rappeler. Il explique à quoi sert chaque fichier, comment lancer le site, comment tout fonctionne, ce qui a été testé et ce qui reste limité.

---

## Table des matières

1. [En bref](#1-en-bref)
2. [Lancer le site](#2-lancer-le-site)
3. [Structure du dossier](#3-structure-du-dossier)
4. [Les documents (le jeu de données)](#4-les-documents-le-jeu-de-données)
5. [Comment ça marche, de la question à la réponse](#5-comment-ça-marche-de-la-question-à-la-réponse)
6. [Les quatre agents](#6-les-quatre-agents)
7. [La sélection de l'agent](#7-la-sélection-de-lagent)
8. [Le pipeline RAG en détail](#8-le-pipeline-rag-en-détail)
9. [L'interface web et l'API](#9-linterface-web-et-lapi)
10. [Évaluation et tests](#10-évaluation-et-tests)
11. [Limites connues](#11-limites-connues)
12. [Problèmes fréquents et solutions](#12-problèmes-fréquents-et-solutions)
13. [Modifier ou améliorer le projet](#13-modifier-ou-améliorer-le-projet)
14. [Petit lexique](#14-petit-lexique)

---

## 1. En bref

Un RAG (retrieval-augmented generation, génération augmentée par la recherche) fonctionne en deux temps :

1. **Retrieval (recherche)** : on retrouve, dans un corpus de documents, les passages qui ressemblent le plus à la question.
2. **Generation (génération)** : on donne ces passages à un modèle de langage et on lui demande de répondre uniquement à partir d'eux, en citant ses sources.

L'intérêt est d'éviter que le modèle invente : il répond avec ce qui est écrit dans les documents, et on peut vérifier la page.

La particularité de ce projet est le côté **multi-agents**. Au lieu de chercher dans tous les documents à la fois, on choisit d'abord un agent spécialisé (Certification, Utilisation de l'avion, Réparation ou Réglementation), et la recherche se fait seulement dans le ou les documents de cet agent. Le choix de l'agent est fait **avant** la recherche.

Ce que le site affiche pour chaque question : l'agent choisi, un tableau dépliable avec les scores de sélection (pour prouver pourquoi cet agent), la réponse rédigée, et les passages sources avec le document, la page et le score.

Technologies : Python, Flask (serveur web), scikit-learn (TF-IDF et cosinus), pypdf (lecture des PDF), numpy, API Gemini de Google (génération).

---

## 2. Lancer le site

### Ce qu'il faut

- Python 3 (le projet a été développé avec Python 3.12).
- Une clé d'API Gemini (gratuite sur Google AI Studio). Sans clé, le site marche quand même mais affiche seulement les extraits trouvés, sans réponse rédigée.
- Le dossier `docs/` avec les PDF, placé à côté de `rag.py`.

### Installation (une seule fois)

```
pip install flask scikit-learn pypdf numpy
```

### Lancement sous Windows, avec l'invite de commandes (cmd)

```
cd chemin\vers\le\dossier\du\projet
set GEMINI_API_KEY=ta_cle_gemini
python app.py
```

Pas de guillemets autour de la clé dans cmd.

### Lancement sous Windows, avec PowerShell

```
cd chemin\vers\le\dossier\du\projet
$env:GEMINI_API_KEY="ta_cle_gemini"
python app.py
```

La syntaxe `$env:` ne marche que dans PowerShell. Dans cmd, elle donne une erreur « La syntaxe du nom de fichier, de répertoire ou de volume est incorrecte ».

### Lancement sous Mac ou Linux

```
export GEMINI_API_KEY=ta_cle_gemini
python3 app.py
```

### Ensuite

Attends que la console affiche `Running on http://127.0.0.1:5000`, puis ouvre **http://localhost:5000** dans un navigateur.

Points importants :

- **Premier lancement** : le programme lit tous les PDF et construit l'index, ce qui prend environ 2 minutes. Il l'enregistre dans `index.pkl`, donc les lancements suivants sont rapides.
- **Garde la fenêtre de commande ouverte** tant que tu utilises le site. Si tu la fermes, le serveur s'arrête et le navigateur affiche `ERR_CONNECTION_REFUSED`.
- **La clé n'existe que dans la fenêtre où tu l'as tapée.** Si tu fermes la fenêtre, il faut retaper la ligne `set GEMINI_API_KEY=...`.
- **Ne mets jamais ta clé dans un fichier du projet ni sur GitHub.** Le code la lit uniquement depuis la variable d'environnement (`GEMINI_API_KEY` ou `GOOGLE_API_KEY`).
- Pour changer de modèle Gemini : `set GEMINI_MODEL=nom_du_modele` avant de lancer. Par défaut c'est `gemini-flash-lite-latest`.

---

## 3. Structure du dossier

```
.
├── app.py             Serveur Flask : reçoit la question, enchaîne les 3 étapes
├── agents.py          Les 4 agents et la sélection automatique de l'agent
├── rag.py             Le pipeline RAG : PDF, découpage, index, recherche, Gemini
├── evaluate.py        Évalue uniquement la sélection d'agent (26 questions)
├── e2e_test.py        Test de bout en bout : agent + faits attendus (18 questions)
├── e2e_run8.txt       Résultat enregistré du dernier test de bout en bout (18/18)
├── RAPPORT.md         Rapport technique du projet
├── README.md          Ce fichier
├── .gitignore         Fichiers exclus de git (index.pkl, __pycache__, etc.)
├── templates/
│   └── index.html     La page web (interface, appelle /api/ask)
├── docs/              Les PDF source (anglais)
│   ├── easa_tcds_172.pdf
│   ├── poh_172s.pdf
│   ├── ac43_13_1b.pdf
│   ├── easa_part_m.pdf
│   └── faa_3a12.pdf   Présent mais pas encore branché à un agent (voir §4)
└── index.pkl          (généré) Index TF-IDF mis en cache, recréé automatiquement
```

Rôle de chaque fichier de code, en une phrase :

- `app.py` est le chef d'orchestre : il reçoit la question, appelle `select_agent`, puis `rag.retrieve`, puis `rag.generate`, et renvoie le tout en JSON.
- `agents.py` contient la description et les mots-clés de chaque agent, et la fonction `select_agent` qui choisit.
- `rag.py` contient tout le reste : lecture des PDF, découpage, TF-IDF, traduction de la question, recherche, appel à Gemini.
- `templates/index.html` est la page unique du site, avec un petit rendu Markdown maison pour afficher la réponse.

---

## 4. Les documents (le jeu de données)

Tous les documents sont en **anglais**. La consigne autorisait 5 documents au maximum.

| Fichier | Contenu | Utilisé par |
|---|---|---|
| `easa_tcds_172.pdf` | Fiche de données de certification de type EASA IM.A.051 (Cessna 172), 24 pages | Agent Certification |
| `poh_172s.pdf` | Manuel de vol (POH) du 172S, 499 pages | Agent Utilisation de l'avion |
| `ac43_13_1b.pdf` | Circulaire FAA AC 43.13-1B, réparation et inspection, 646 pages | Agent Réparation |
| `easa_part_m.pdf` | Easy Access Rules, navigabilité continue (règlement UE 1321/2014), 1265 pages | Agent Réglementation |
| `faa_3a12.pdf` | Fiche de certification FAA 3A12 | **Aucun pour l'instant** |

Sources d'origine : easa.europa.eu pour les deux documents EASA, befa.org pour le manuel de vol, faa.gov pour l'AC 43.13-1B et la fiche 3A12.

**À savoir sur la fiche FAA 3A12 :** au moment de rédiger le rapport, elle n'avait pas pu être récupérée automatiquement (le site de la FAA renvoyait une page web au lieu d'un PDF). Elle est maintenant dans `docs/`, mais elle n'est associée à aucun agent dans `agents.py`, donc le système ne s'en sert pas. Pour l'utiliser : ajouter `"faa_3a12.pdf"` dans la liste `docs` de l'agent Certification, **supprimer `index.pkl`** pour forcer la reconstruction, puis relancer les tests. Le rapport et les résultats sont à mettre à jour après ce changement.

Les PDF ne sont pas modifiés par le programme : il les lit seulement.

---

## 5. Comment ça marche, de la question à la réponse

```
Question
   │
   ▼
Sélection de l'agent  (mots-clés + similarité TF-IDF, 50/50)
   │
   ▼
Agent choisi  ──►  Recherche dans SES documents seulement
                   (TF-IDF + cosinus + bonus de proximité, top 8)
   │
   ▼
Gemini reçoit les extraits numérotés et rédige la réponse
   │
   ▼
Affichage : agent, scores de sélection, réponse, sources
```

Exemple concret : « Que faire en cas de panne moteur en vol ? »

1. La question contient « panne » et « moteur » : l'agent **Utilisation de l'avion** gagne.
2. La question est reconnue comme du français, donc traduite en anglais (« What to do in case of engine failure in flight? ») pour pouvoir chercher dans un manuel anglais.
3. La recherche compare cette question aux passages du manuel de vol et garde les 8 meilleurs.
4. Gemini reçoit ces 8 extraits numérotés [1] à [8] et rédige une réponse en français en citant les numéros.
5. Le site affiche l'agent, la réponse et les 8 sources avec leur page.

---

## 6. Les quatre agents

Chaque agent est défini dans `agents.py` par : une liste de documents (`docs`), une description, une liste de mots-clés (français et anglais), et un court prompt de rôle.

| Agent | Document | Questions typiques |
|---|---|---|
| **Agent Certification** | `easa_tcds_172.pdf` | Masse maximale, moteur, hélice, titulaire du certificat de type, bases de certification, dimensions, capacité carburant |
| **Agent Utilisation de l'avion** | `poh_172s.pdf` | Procédures normales et d'urgence, panne moteur, incendie, vitesses (VNE, plané), check-lists, performances, bagages, centrage |
| **Agent Réparation** | `ac43_13_1b.pdf` | Corrosion, rivets, soudure, tôlerie, fissures, couples de serrage, fil de freinage, câbles |
| **Agent Réglementation** | `easa_part_m.pdf` | Responsabilité de la navigabilité continue, ARC, CRS, programme d'entretien, licences Part-66, organismes agréés |

Un agent par question : une question à cheval sur deux domaines n'interroge qu'un seul document. C'est une limite connue (voir §11).

---

## 7. La sélection de l'agent

Elle est faite par la fonction `select_agent` dans `agents.py`, **avant** toute recherche dans les documents. Elle combine deux signaux, chacun normalisé puis pondéré 50 % / 50 % :

1. **Les règles (mots-clés).** On compte combien de mots-clés de chaque agent apparaissent dans la question (en français et en anglais). C'est précis quand le mot est là, mais fragile si la question est formulée autrement.
2. **La similarité.** On calcule la similarité cosinus TF-IDF entre la question et le texte (description + mots-clés) de chaque agent. Ça rattrape des formulations moins directes.

Le score final de chaque agent est la somme pondérée. L'agent avec le meilleur score gagne. Si aucun signal n'est trouvé (tous les scores à zéro), le programme choisit par défaut l'agent **Utilisation de l'avion**.

Les scores de chaque agent sont renvoyés à l'interface, dans le menu dépliable « Scores de sélection ». C'est utile en soutenance pour **prouver** le choix.

Pour améliorer la sélection, le premier réflexe est d'ajouter des mots-clés à l'agent concerné dans `agents.py`, mais attention : si on ajoute des mots-clés en connaissant les questions de test, on rend le score de test trop optimiste (voir §10).

---

## 8. Le pipeline RAG en détail

Tout est dans `rag.py`.

### 8.1 Chargement et découpage

- Chaque PDF est lu page par page avec `pypdf`. Les espaces multiples sont réduits à un seul, et les pages de moins de 80 caractères sont ignorées.
- Chaque page est découpée en **segments (chunks) de 1 400 caractères avec 300 caractères de recouvrement**, pour ne pas couper une phrase importante entre deux segments.
- Exception : la petite fiche `easa_tcds_172.pdf` utilise des segments de **3 000 caractères avec 500 de recouvrement**, parce que ses tableaux étaient coupés en deux avec des segments plus courts.
- Chaque segment garde son document et son numéro de page, ce qui permet de citer la source.

### 8.2 Vectorisation TF-IDF

- Les segments sont transformés en vecteurs avec TF-IDF : unigrammes et bigrammes (mots seuls et paires de mots), `sublinear_tf=True`, au plus 400 000 termes.
- Le **tokenizer est fait maison** (`tok`) : minuscules, suppression des mots vides, et réduction des mots à leur racine par une règle simple (`stem`) : repairing, repaired, repairs deviennent repair.
- La **liste de mots vides est restreinte** (`STOP`) : celle de scikit-learn supprime à tort des mots importants ici comme « fire », « system », « front », « bottom ». Sans ce changement, la procédure d'incendie électrique restait introuvable.
- L'index (segments, vectoriseur, matrice) est enregistré dans `index.pkl`. **Si tu changes les documents, les paramètres de découpage ou le tokenizer, supprime `index.pkl`** pour forcer la reconstruction.

### 8.3 Préparation de la question

Les documents sont en anglais, donc la question est préparée avant la recherche :

- `looks_french` détecte le français (présence d'accents, ou au moins 2 mots français courants).
- `to_english` traduit alors la question avec Gemini. **Sans clé ou si Gemini échoue**, un glossaire français vers anglais (`GLOSSAIRE`) ajoute les termes anglais correspondants (ex. « panne moteur » donne « engine failure »). Dans ce cas, seuls les termes anglais sont gardés, pour éviter par exemple que « vol » ne retrouve le bouton VOL (volume) du poste radio.
- `expand` ajoute ensuite des synonymes du vocabulaire des documents (ex. weight devient aussi « mass masses », parce que les documents parlent de « masses »).

### 8.4 Recherche (hybride)

- La recherche est **restreinte aux segments des documents de l'agent choisi**.
- Le score d'un segment est la similarité cosinus avec la question, plus un **bonus** quand deux mots-clés consécutifs de la question apparaissent côte à côte dans le segment (0,06 par paire, plafonné à 3 paires). Ça aide pour des expressions comme « electrical fire ».
- On garde les **8 meilleurs** segments (`k=8`), en écartant ceux dont le score est nul.

### 8.5 Génération avec Gemini

- La fonction `gemini` appelle directement l'API REST de Google (`generateContent`), avec une température de 0,2 pour des réponses stables.
- Gemini reçoit les extraits numérotés avec leur document et leur page, et un prompt système qui lui impose : répondre en français, de façon concise, **uniquement à partir des extraits**, en citant les numéros [n], en donnant la valeur de chaque variante (172R, 172S...) quand il y en a plusieurs, et en disant qu'il ne sait pas si les extraits ne contiennent pas la réponse.
- **Nouvelles tentatives automatiques** : en cas d'erreur 429 (quota) ou 503, jusqu'à 5 essais avec des pauses croissantes (15 s, 30 s, ...). En cas de coupure réseau, jusqu'à 5 essais avec des pauses de 4 s, 8 s, etc.
- **Si Gemini reste injoignable**, le site affiche un message d'avertissement suivi des extraits trouvés, au lieu de planter.
- **Sans clé API**, le site affiche un message « Mode sans clé » suivi des 3 meilleurs extraits.

Le quota gratuit de Gemini est limité. Le projet a été réglé sur `gemini-flash-lite-latest` parce que `gemini-2.5-flash` ne laissait que 20 requêtes par jour. Une question en français coûte 2 appels (traduction puis réponse).

---

## 9. L'interface web et l'API

### L'API

Une seule route : `POST /api/ask`

Requête (JSON) :

```
{"question": "What is the maximum takeoff weight of the 172S?"}
```

Réponse (JSON) :

```
{
  "agent": "Agent Certification",
  "scores": [{"agent": "...", "keyword": 2.0, "similarity": 0.18, "score": 0.54}, ...],
  "answer": "La masse maximale au décollage est ... [1]",
  "sources": [{"doc": "easa_tcds_172.pdf", "page": 5, "text": "...", "score": 0.41}, ...]
}
```

Si la question est vide, le serveur renvoie une erreur 400 avec « Question vide ». La route `GET /` affiche la page web.

On peut tester l'API sans navigateur : `python e2e_test.py` envoie 18 questions à `http://localhost:5000/api/ask`.

### La page web

`templates/index.html` est une seule page sans dépendance externe. Elle propose 4 questions d'exemple cliquables, un champ de saisie, puis affiche une carte avec l'agent (badge bleu), le menu des scores, la réponse, et une carte « Sources ». Un mini rendu Markdown met en forme les listes, le gras et les titres de la réponse. Le texte est échappé **avant** la mise en forme, donc une réponse ne peut pas injecter de HTML dans la page.

---

## 10. Évaluation et tests

### Sélection de l'agent : `python evaluate.py`

26 questions étiquetées avec l'agent attendu. Résultats du rapport :

- **20 questions** écrites avec le système : **20/20 (100 %)**. Ce chiffre est **optimiste**, parce que les mots-clés ont été écrits en connaissant ces questions.
- **6 questions « difficiles »**, ajoutées ensuite sans réglage : **3/6**. Les 3 erreurs :
  - « Is a pilot allowed to perform maintenance on his own plane? » : choisi Utilisation, attendu Réglementation.
  - « What is the wing span of the airplane? » : choisi Réglementation, attendu Certification.
  - « Which document proves the aircraft meets the approved design? » : choisi Réglementation, attendu Certification.
- **Total : 23/26 (88 %)**, mais le chiffre réaliste pour des questions nouvelles est plus proche de la seconde série (3/6).

Causes : peu de mots-clés explicites dans ces questions, et recouvrement de thèmes entre Certification et Réglementation.

### Bout en bout : `python e2e_test.py`

Le serveur doit tourner avec une clé Gemini. 18 questions en français et en anglais : le test vérifie que l'agent est le bon **et** que la réponse contient le fait attendu (par exemple 2 550 lb pour la masse maximale, 68 KIAS pour la vitesse de plané, « Lycoming IO-360 » pour le moteur). Le test attend 5 secondes entre deux questions pour respecter le quota gratuit. **Résultat final : 18/18**, enregistré dans `e2e_run8.txt`.

Le parcours pour arriver à 18/18 (utile pour comprendre les choix du code) :

- Départ à 6/18 à cause du quota Gemini dépassé (2 appels par question), des segments qui coupaient les tableaux de la fiche TCDS, et des mots-clés manquants (baggage, usable fuel).
- Le mot « fire » était supprimé par la liste de mots vides de scikit-learn : liste remplacée par une liste restreinte.
- La recherche comparait les mots tels quels (« repairing » différent de « repair ») : ajout de la réduction à la racine.
- La détection du français était cassée : « vol » retrouvait le bouton VOL du poste radio. Corrigé, avec un test de régression dans `e2e_test.py`.
- Certaines questions touchent deux documents (VNE, capacité carburant, présents dans la fiche TCDS et le manuel de vol) : le test accepte l'un ou l'autre agent si la réponse est juste.

**Attention à l'interprétation :** les questions et les faits attendus ont été écrits par l'auteur. Le 18/18 prouve que ces cas fonctionnent, pas que tout fonctionne.

Après toute modification du code ou des documents, relance `python evaluate.py` et `python e2e_test.py` pour vérifier qu'on n'a rien cassé.

---

## 11. Limites connues

- **Recherche lexicale seulement** : TF-IDF compare des mots, pas des sens. Il est faible sur les synonymes (d'où la liste `SYNONYMES`) et sur les tableaux et schémas des PDF, qui sont mal extraits en texte.
- **Un seul agent par question** : une question à cheval sur deux domaines n'interroge qu'un seul document.
- **Documents en anglais, question en français** : la qualité dépend de la traduction. Sans clé, le glossaire de secours ne couvre qu'une quarantaine de termes.
- **Dépendance à Gemini** : délais dépassés, quota gratuit limité, qualité de la rédaction variable.
- **Sélection d'agent fragile sur les questions sans mots-clés évidents** (3/6 sur les questions difficiles).
- **Pas de mémoire de conversation** : chaque question est traitée indépendamment, ce n'est pas un chat avec historique.
- **Le site est une aide à la recherche, pas une référence réglementaire.** Toujours vérifier dans le document source, dont la page est affichée.

Raison du choix de TF-IDF plutôt que des embeddings neuronaux : le projet tourne sans téléchargement de modèle ni service supplémentaire. C'est la principale limite et la première amélioration possible.

---

## 12. Problèmes fréquents et solutions

| Symptôme | Cause probable | Solution |
|---|---|---|
| `ERR_CONNECTION_REFUSED` dans le navigateur | Le serveur ne tourne pas | Lancer `python app.py` dans le bon dossier et laisser la fenêtre ouverte |
| `La syntaxe du nom de fichier... est incorrecte` | Commande `$env:` tapée dans cmd | Dans cmd, utiliser `set GEMINI_API_KEY=ta_cle` (sans guillemets) |
| `python: can't open file ...app.py` | Mauvais dossier ou commandes collées ensemble | `cd` dans le dossier qui contient `app.py`, une commande par ligne |
| `ModuleNotFoundError` | Un module n'est pas installé | `pip install flask scikit-learn pypdf numpy` |
| Le lancement est très long la première fois | Construction de l'index (environ 2 minutes) | Normal, attendre « Running on http://127.0.0.1:5000 » |
| Le site affiche « Mode sans clé » | Clé non définie dans cette fenêtre | Retaper la ligne `set GEMINI_API_KEY=...` puis relancer |
| « Gemini est momentanément injoignable » | Quota gratuit ou réseau | Attendre quelques secondes et réessayer |
| Les réponses ne tiennent pas compte d'un changement de document ou de code de recherche | `index.pkl` périmé | Supprimer `index.pkl` et relancer |
| Une erreur à la lecture d'un PDF | PDF manquant dans `docs/` ou nom différent | Vérifier que les noms des fichiers correspondent à ceux de `agents.py` |

---

## 13. Modifier ou améliorer le projet

Idées classées de la plus simple à la plus ambitieuse :

1. **Brancher la fiche FAA 3A12** à l'agent Certification (voir §4), supprimer `index.pkl`, relancer les tests, mettre à jour le rapport.
2. **Ajouter des questions de test** réellement nouvelles dans `evaluate.py` et `e2e_test.py`, pour une mesure plus honnête.
3. **Second avis par un modèle de langage** quand l'écart entre les deux meilleurs scores d'agent est faible.
4. **Interroger plusieurs agents** quand la question touche deux domaines, et fusionner les résultats.
5. **Remplacer TF-IDF par des embeddings neuronaux** (par exemple le modèle MiniLM vu en TP avec Hugging Face), ce qui règle une bonne partie des problèmes de synonymes.
6. **Ajouter un historique de conversation** pour pouvoir poser des questions de suite.

Règles à retenir quand on modifie quelque chose :

- Changer les documents, le découpage, le tokenizer ou la liste de mots vides : **supprimer `index.pkl`**.
- Changer les mots-clés d'un agent : relancer `evaluate.py`, et ne pas confondre amélioration réelle et réglage sur le jeu de test.
- Ne jamais mettre la clé d'API dans un fichier du projet.

---

## 14. Petit lexique

- **RAG** : retrieval-augmented generation. On retrouve des passages de documents, puis un modèle rédige une réponse à partir d'eux.
- **Agent** : ici, un « spécialiste » associé à un document et à une liste de mots-clés. Ce n'est pas un programme autonome, c'est un profil choisi avant la recherche.
- **Chunk / segment** : morceau de texte (1 400 caractères ici) qui sert d'unité de recherche.
- **TF-IDF** : pondération des mots selon leur fréquence dans le segment et leur rareté dans l'ensemble des segments.
- **Similarité cosinus** : mesure entre 0 et 1 de la ressemblance entre deux vecteurs. Plus c'est proche de 1, plus ils se ressemblent.
- **Unigramme / bigramme** : un mot seul / une paire de mots consécutifs.
- **Stemming (réduction à la racine)** : transformer repairing, repaired, repairs en repair pour les comparer.
- **Mots vides (stop words)** : mots courants ignorés par la recherche (« the », « is »...).
- **Overlap (recouvrement)** : nombre de caractères répétés entre deux segments consécutifs.
- **POH** : Pilot's Operating Handbook, le manuel de vol.
- **TCDS** : Type Certificate Data Sheet, la fiche de données de certification de type.
- **Part-M** : partie du règlement européen sur la navigabilité continue.
- **ARC** : Airworthiness Review Certificate, certificat d'examen de navigabilité.
- **CRS** : Certificate of Release to Service, certificat de remise en service.
- **CAMO** : organisme de gestion du maintien de la navigabilité.
- **VNE** : vitesse à ne jamais dépasser.
- **KIAS** : vitesse indiquée en nœuds.
- **MTOW** : masse maximale au décollage.
