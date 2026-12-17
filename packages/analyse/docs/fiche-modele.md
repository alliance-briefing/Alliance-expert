# Fiche du modèle de briefing (lot 2, M6 à M9)

Version du 25/11/2026, limites mises à jour le 09/12, section Qwen4 ajoutée le 17/12 · référent : Théo Szappanyos · décisions : `docs/adr/0005-modele-multi-sources.md`
· plan et règles écrites avant chaque mesure : `packages/analyse/plan-modele.html` (§6, §11).

## À quoi il sert
Classer les éléments du jour d'un manager (mails, réunions, tâches, fichiers) et en tirer son
brief du matin : quoi montrer, dans quel ordre, avec quelle action. Entièrement local, sans API
extérieure, sur processeur. Mode par défaut du brief : **règles** (`ALLIANCE_SCORE=regles`) ;
le modèle s'active avec `ALLIANCE_SCORE=appris`.

## Ce qu'il fait, en trois étages
| étage | modèle | entrée | sortie | fichier |
|---|---|---|---|---|
| comprendre (M6) | MiniLM multilingue gelé + régression logistique, numpy | carte de l'élément : texte normalisé (vecteur de 384 valeurs) et fiche de 39 valeurs lues sur la carte | action (7 classes), urgence (3), alerte (oui/non) | `scoring/ml/comprendre_candidat.npz` |
| prioriser (M8) | Bradley-Terry linéaire, l2 = 0,1 | fiche de priorité : fiche de M6, échéance du jour, 9 probabilités de N | score de priorité, raisons = plus fortes contributions | `scoring/ml/prioriser_modele.json`, `prioriser_echelle.json` |
| sélectionner (M9) | règles réglées sur journées simulées | scores des affaires (une affaire = son meilleur élément) | 3 à 7 entrées, sections, action recommandée par gabarit | `brief.py` |

Jamais noté ni cité : une tentative d'injection (`guard/injection.py`, règle déterministe) et un
envoi en masse (`scoring/ml/noise.py`). Le contenu d'un élément n'est jamais recopié dans le
brief : textes et actions recommandées ne reprennent que les titres.

## Données
- **Entraînement de la compréhension** : 23 390 cartes des 36 personas « train » du simulateur
  (`packages/collect/trainset/`, 12 métiers), écrites par gabarits et, pour les mails, réécrites
  par un LLM local (Gemma 2 9B, consigne mail-v8) ; étiquettes par construction, suivant le guide
  d'annotation (`scoring/annotations/guide-annotation.md`).
- **Entraînement de la priorité** : 300 paires d'éléments du même brief (personas « train »),
  jugées par **Claude** (décision du 21/11 : personne n'avait le temps d'annoter), avec des
  critères écrits avant dans le guide (section 4) ; tour 1 au hasard, tours 2 et 3 sur les paires
  incertaines ; 120 paires « équivalentes ».
- **Développement** (choix des leviers, jamais de mesure finale) : validation dure du simulateur
  (métiers, gabarits et écrivain tenus à l'écart) et jeu réel de 104 cartes (journée de Claire
  écrite à la main, jeu Graph de David), jugées par Claude, échantillon rejugé par Théo (83 %).
- **Mesure, jeux gelés**, jugés par **Théo seul**, sans proposition d'un modèle : T-gen (4
  métiers jamais vus : 150 éléments, 150 paires, 50 paires d'affaires), T-démo (60 éléments et
  40 paires de la démo du lot 1) ; jeu de développement du lot 3 (8 annotations de Davy et
  Guillaume sur 6 journées de démo, guide L3.5 v0.3).

## Résultats (une seule lecture par modèle et par tâche, `scoring/annotations/journal-geles.jsonl`)
| mesure | modèle | référence de comparaison | acceptation |
|---|---|---|---|
| action, F1 macro, T-gen | N **0,769** [0,675 ; 0,845] | référence 0,625 (+0,145, significatif) | — |
| action, F1 macro, T-démo | N **0,270** [0,189 ; 0,364] | référence 0,164 (+0,106, significatif) | — |
| paires d'éléments, T-gen | **0,806** [0,734 ; 0,871] | règles 0,745 (+0,061, non significatif) | ≥ 0,80 et ≥ règles + 0,15 : **non** |
| paires d'éléments, T-démo | **0,703** [0,568 ; 0,838] | règles 0,459 (+0,243, significatif) | rapporté |
| paires d'affaires, T-gen | 0,600 [0,467 ; 0,733] | règles 0,533 (+0,067, non significatif) | pas d'écart négatif : oui |
| brief, NDCG@7, lot 3 | 0,382 | règles 0,275 (+0,107, non significatif) | supérieur aux règles |
| brief, rappel des « doit figurer », lot 3 | 0,554 | règles 0,763 (−0,210, significatif) | **non** |
| brief, « ne doit pas figurer » dans le top 3 | 1 annotation sur 8 | règles 0 | **non** |
| latence par brief, processeur (30 journées de démo) | médiane 2,26 s, 95e centile **7,28 s**, max 10,35 s ; premier brief 2,77 s | règles : 0,01 s | ≤ 3 s : **non** pour le mode appris |

## Compréhension par Qwen4 dans le brief (17/12)
**En bref** : avec `ALLIANCE_COMPRENDRE=qwen`, Qwen4-35B-A3B remplace N à l'étage « comprendre »,
et un classement linéaire ordonne les affaires du jour. Sur 12 journées de test lues une seule fois,
ce brief fait 0,71 de NDCG@5, contre 0,55 pour les règles et 0,47 pour N ; l'accord entre deux
annotateurs est de 0,88. Les étiquettes sont celles de Claude. Il n'est pas le mode par défaut : il
faut des réponses calculées à l'avance.

### Ce qui change
- **Comprendre** : consigne V4 et règles par source (`scoring/ml/qwen4_final.py`). Le brief lit
  les réponses dans un cache (`ALLIANCE_QWEN_CACHE`), sans jamais appeler le serveur. La clé est
  l'empreinte de la carte : une carte modifiée d'un mot n'a plus de réponse.
- **Replis, toujours annoncés dans `warnings`** : carte sans réponse → N ; cache absent → N
  partout ; N absent aussi → règles.
- **Prioriser** : Bradley-Terry réappris sur les mêmes 300 paires (`prioriser_qwen.py`), sans deux
  colonnes dont le poids ne reposait que sur 12 et 7 cartes sur 600.
- **Fenêtre** : un mail lu reste candidat 7 jours (3 pour N) si Qwen y voit une demande et si le
  manager n'a pas répondu dans le fil.
- **Classement** (`scoring/ml/classer_brief.py`, `signaux_brief.py`) : un score linéaire sur le
  score de M8, la compréhension et des signaux tirés du guide d'annotation (demande d'un client,
  relance, menace, délai dépassé, créneau seul…), appris sur 18 journées entières.
- **Garde d'injection, pour tous les modes** : il n'attrapait que 2 des 12 injections de la démo, et
  le brief pouvait mettre les autres en tête comme « alertes ». Il attrape les 12 (règle écrite
  après avoir lu ces mails) et les 125 du simulateur, sans faux positif sur 18 751 autres éléments
  simulés. Les faux positifs sur de vrais mails ne sont pas mesurés.

### Résultats
30 journées de démo réannotées à l'aveugle par des instances de Claude avec le guide v0.3 du lot 3
(`scoring/annotations/briefs/`), règle de mesure écrite avant (`REGLE.md`). 18 journées servent au
réglage, 12 au test (deux annotations chacune).

**Test**, lu une seule fois (`scoring/ml/mesure_brief_test.json`, moyennes par annotation) :

| mesure | règles | N | Qwen, score de M8 | **Qwen final** | accord entre annotateurs |
|---|---|---|---|---|---|
| NDCG@5 | 0,555 | 0,474 | 0,373 | **0,714** | 0,878 |
| rappel, 7 premières entrées | 0,426 | 0,532 | 0,485 | **0,718** | 0,911 |
| précision, 7 premières entrées | 0,417 | 0,524 | 0,476 | **0,767** | 0,911 |
| rappel, tout le brief | 0,763 | 0,532 | 0,485 | 0,718 | |
| entrées par brief | 14,2 | 7,0 | 7,0 | 6,5 | |
| éléments « à exclure » dans les briefs | 20 | 28 | 0 | 0 | |

Qwen final moins règles, IC 95 % : NDCG@5 +0,159 [−0,004 ; 0,355] (**non significatif**), rappel à 7
+0,293 [0,191 ; 0,393], précision à 7 +0,350 [0,242 ; 0,464], rappel de tout le brief −0,045
[−0,132 ; 0,052] (les règles montrent deux fois plus d'entrées).

**Réglage**, 18 journées :

| mesure | règles | N | Qwen, score de M8 | Qwen final, hors pli |
|---|---|---|---|---|
| NDCG@5 | 0,402 | 0,536 | 0,440 | 0,790 |
| rappel à 7 | 0,333 | 0,556 | 0,508 | 0,722 |
| précision à 7 | 0,333 | 0,556 | 0,508 | 0,789 |

- Le premier résultat (0,54 de NDCG@5 contre 0,29 pour les règles, sur les 8 annotations du lot 3)
  ne tenait pas sur les journées réannotées : avant le classement, Qwen y fait 0,37 à 0,44.
- **Essai écarté** : faire choisir et ordonner les entrées par Qwen sur la journée entière
  (`scoring/ml/liste_brief.py`). Sa liste seule fait 0,62 (réponse directe) et 0,65 (avec réflexion)
  de NDCG@5 sur le réglage ; ajoutée au classement, hors pli, 0,76 et 0,80 contre 0,79, avec moins
  de rappel (`liste_brief_essais.json`).
- **Rappel par rang attendu** (réglage, hors pli), rangs 1 à 7 : 0,89 / 0,83 / 0,89 / 0,83 / 0,72 /
  0,61 / 0,28. Une dizaine des 35 éléments ratés tiennent à trois manques : le reporting demandé par
  la hiérarchie, les rendez-vous importants ou en conflit, les montants qui se contredisent.
- **Essai écarté** : trois signaux du guide pour ces manques (réunion en conflit, affaire suivie par
  la hiérarchie, montants corrigés), ajoutés au classement et mesurés seuls et combinés, sur le
  réglage hors pli. Aucun ne fait mieux que le modèle actuel (NDCG@5 0,790, rappel 0,722) : avec la
  hiérarchie, 0,774 et 0,714 ; le conflit seul et les montants seuls ne changent rien, et les montants
  ne touchent que 2 éléments. Modèle inchangé, donc pas de seconde lecture du test.

La priorité (M8), accord sur les paires départagées :

| jeu | Qwen V4 | N | règles | Qwen − N, IC 95 % |
|---|---|---|---|---|
| entraînement jugé par Claude, hors pli (180) | 0,900 | 0,928 | 0,722 | −0,028 [−0,078 ; 0,022] |
| T-gen gelé, jugé par Théo (139) | **0,835** | 0,806 | 0,745 | +0,029 [−0,014 ; 0,072] |
| T-démo gelé, jugé par Théo (37) | 0,595 | 0,703 | 0,460 | −0,108 [−0,243 ; 0,027] |

Aucun écart à N n'est significatif sur ces paires. Latence d'un brief entièrement en cache :
0,04 s (12 briefs, processeur), N n'étant pas chargé.

### Limites
- **Étiquettes de Claude, aucune humaine**, et M8 a appris lui aussi sur des jugements de Claude.
- Les journées de test sont voisines de celles de réglage et partagent des éléments avec elles.
- Le contenu de 3 journées de test (14/10, 27/10, 30/10) a été vu en contrôlant l'indépendance des
  annotateurs, avant le réglage du classement.
- Données fictives. Le serveur de l'école n'accepte que des données synthétiques ou publiques : pour
  de vrais mails, il faut faire tourner Qwen chez l'entreprise.
- Les réponses V4 couvrent les 30 journées de démo ; toute autre journée retombe sur N tant que ses
  réponses ne sont pas calculées.
- Les paires gelées ont été lues plusieurs fois le 17/12, pour rapport seulement.

### Reproduire
```bash
uv run python -m packages.analyse.scoring.ml.mesure_brief_qwen --manquantes        # cartes sans réponse
uv run python -m packages.analyse.scoring.ml.prioriser_qwen --apprendre            # M8 sur Qwen
uv run python -m packages.analyse.scoring.ml.classer_brief --apprendre             # classement du brief
uv run python -m packages.analyse.scoring.ml.mesure_brief_qwen --mesurer \
  --annotations packages/analyse/scoring/annotations/briefs/test                   # test (déjà lu)
```

## Limites et biais connus
- **Décalage de domaine** : le modèle apprend sur un simulateur. La compréhension passe de 0,85
  (métiers jamais vus du simulateur) à 0,45 (texte réel) et 0,27 (démo).
- **Ce que N comprend vraiment du texte (mesure du 09/12, `scoring/ml/tete_multi_domaine.py`,
  règles écrites avant chaque mesure)** : sur la question « demande ou non » (action hors de
  informer et rien), N fait 0,87 d'AUC sur le jeu de développement mais 0,62 sur 930 phrases de
  mails réels tenues à part (Enron, corpus public Parakweet). Ce 0,87 tient surtout à la fiche
  (0,80 avec la fiche seule) : le texte appris sur le simulateur ne transfère presque pas (0,60
  sans la fiche). Une tête apprise sur le simulateur plus 3 719 phrases Parakweet garde le jeu de
  développement (0,853, écart −0,017 [−0,07 ; +0,04], dans le bruit) et passe à 0,81 sur
  Parakweet (+0,20). Réserves : la seconde règle n'était pas aveugle (un diagnostic avait déjà
  montré l'union) ; la tête est binaire, N garde ses 7 actions et n'est pas remplacé ; le jeu
  de développement « réel » compte 104 cartes, dont 70 du jeu Graph **synthétique** de David.
  Conclusion : la tête doit apprendre sur du texte du domaine visé, d'où la demande de mails
  réels de managers à Alliance Experts (ni plus de gabarits, ni réajustement de MiniLM sur le
  simulateur : 0,945 sur le simulateur, 0,30 sur le réel).
- **Un encodeur plus gros aide à comprendre le texte réel (09/12, troisième règle, aveugle)** :
  MiniLM, multilingual-e5-large et bge-m3, gelés, encodés sur le serveur GPU de l'école ;
  l'encodeur est choisi sur les phrases Parakweet d'apprentissage seules (validation croisée :
  MiniLM 0,859, e5 0,876, bge 0,860 → e5). La même union (simulateur + Parakweet, texte et fiche)
  passe avec e5 à 0,881 sur Parakweet tenu à part (+0,068 [+0,04 ; +0,10] face à MiniLM) et à
  0,885 sur le jeu de développement (+0,015 [−0,05 ; +0,08] face à N, dans le bruit). Ce n'est
  pas une livraison : e5-large est environ 10 fois plus lent que MiniLM sur processeur, alors que
  la latence du mode appris dépasse déjà 3 s, et la tête reste binaire.
- **Jugement de Claude à l'entraînement, de Théo à la mesure** pour la priorité : sur T-gen, le
  modèle perd contre les règles sur les paires mail / tâche (0,756 contre 0,854), où Théo donne
  plus de poids au retard d'une tâche que les critères de Claude.
- **« Déjà traité » invisible** : un élément traité avant le brief ne se voit pas dans l'`Item`
  (contrat A) ; le modèle peut le remonter.
- **Petits jeux de mesure** : 37 à 150 paires, 8 annotations de brief ; les intervalles sont
  larges, plusieurs écarts restent dans le bruit.
- **Relations des correspondants** : configurées pour la démo, sinon déduites (adresse,
  domaine) ; effet mesuré sur la démo : 94 % des 7 premières affaires conservées.
- **Alertes** : une alerte de T-gen sur deux manquée par N (la référence trouvait les deux) ;
  l'alerte de T-démo manquée par tous les modèles. Les alertes prévues sont tenues en tête du brief.
- **Réglage l2 = 0,1 au bord de la grille** de Bradley-Terry, noté, grille non élargie.
- **Latence du mode appris** : au-delà de 3 s sur les journées chargées de la démo (95e
  centile 7,3 s), parce que chaque élément au brief est encodé par MiniLM ; le mode par défaut
  (règles) répond en 0,01 s.

## Reproduire
```bash
uv run python -m packages.analyse.scoring.ml.comprendre --figer-candidat      # N, contrôle 0,445
uv run python -m packages.analyse.scoring.ml.prioriser --valider              # priorité, hors pli
uv run python -m packages.analyse.scoring.ml.prioriser --figer                # BT contre boosting
uv run python -m packages.analyse.scoring.ml.prioriser --echelle              # échelle 0-100
uv run python -m packages.analyse.scoring.ml.selection --valider              # réglage de T et K
uv run python -m packages.analyse.scoring.ml.selection --latence              # latence (M10)
uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --union-hybride  # Parakweet, 09/12
uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --encodeurs      # e5, bge (GPU)
```
Les vecteurs e5 et bge se calculent sur un GPU avec `scoring/ml/encoder_gpu.py` (étapes dans
l'en-tête de `tete_multi_domaine.py`), puis s'importent avec `--importer`.
Parakweet (Apache 2.0, `github.com/ParakweetLabs/EmailIntentDataSet`, `src/resources/*.txt`) se
télécharge dans `~/.cache/alliance-briefing/parakweet/`, jamais dans le dépôt.
Les mesures sur les jeux gelés (`--mesurer`, `--mesurer-candidat`, `--mesurer-affaires`,
`--mesurer-lot3`) refusent une seconde lecture du même modèle : leurs chiffres se relisent dans le
journal, avec le commit et l'empreinte du modèle (étiquettes `m6-mesure-N` et `m9-mesure` quand le
commit a été réécrit par une fusion).
