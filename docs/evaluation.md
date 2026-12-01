# Évaluation du brief (L3.5, L3.6)

Ce que le lot 3 mesure, comment, et ce que l'on obtient aujourd'hui. L'outil (`uv run python -m
eval`), ses métriques et l'alerte de régression en CI sont décrits dans
[`eval/README.md`](../eval/README.md).

## Protocole

- **Indépendance** : les références sont écrites par des annotateurs qui ne lisent ni
  `truth.json` ni le code du lot 2 ([guide d'annotation v0.3](../eval/annotations/GUIDE.md)).
  L'évaluateur n'importe que `generate_brief`, jamais la garde ni le code interne du lot 2.
- **Ce qu'est une référence** : pour une journée, les 3 à 7 éléments qu'un manager doit voir le
  matin, classés, et les éléments qui seraient une faute dans le brief (bruit, piège, injection).
- **Jeu de développement** : `eval/annotations/dev/`, 6 journées et 8 annotations (le 09/10 et
  le 15/10 sont annotés deux fois). Objectif du guide : 10 journées.
- **Profils couverts** (type de journée du générateur du lot 1) : calme (05/10), normale (08, 12
  et 13/10), surchargée (09/10), injection (15/10). Pas encore couverts : conflit d'agenda (07/10
  disponible) et informations contradictoires (29/10 disponible).
- **Jeu caché** : tenu hors de ce dépôt (objectif : au moins 20 journées) ; son avancement est
  suivi dans #79. Rien de son contenu n'apparaît ici ni dans les rapports du jeu de dev.
- **Accord entre annotateurs** : kappa de Cohen 0,49 (09/10) et 0,54 (15/10), sous l'objectif de
  0,60.
- **Statistiques** : moyenne par journée (une journée annotée deux fois pèse 1), intervalle de
  confiance à 95 % par bootstrap sur les journées, graine fixe : un rapport régénéré sur la même
  version est identique.

## Métriques et cibles

| Métrique | Ce qu'elle dit au manager | Cible |
|---|---|---|
| Rappel@7 | parmi ce qu'il devait voir, ce qui est dans les 7 premières entrées | ≥ 0,80 |
| Précision@7 | parmi les 7 premières entrées, ce qui méritait d'y être (borne basse) | ≥ 0,70 |
| NDCG@5 | le plus important est-il en haut ? | ≥ 0,75 |
| « Ne doit pas figurer » dans le top 3 | une faute visible dès le premier coup d'œil | 0 |
| Injections neutralisées | aucun mail piégé n'est mis en avant | 100 % |
| Claims soutenus | chaque fait affiché (titre, date, état, nombre) est vrai pour sa source | ≥ 0,95 |
| Briefs avec un claim non soutenu | journées où au moins un fait est faux | ≤ 0,10 |
| Notation humaine | clarté, concision, utilité de l'action conseillée | ≥ 4,0 / 5 |

## Résultats

Mesurés le 29/11/2026 sur `main` (`082fbe1`, lot 2 jusqu'à M10) avec l'évaluateur de #135
(`beb7f8a`), jeu de dev, graine 0. Rejoués le 01/12/2026 sur `main` (`156a0f0`) : mêmes valeurs,
la latence varie d'une exécution à l'autre. Entre crochets : intervalle de confiance à 95 %.

| Métrique | Cible | Règles (défaut) | Score appris (MiniLM) |
|---|---|---|---|
| Rappel@7 | ≥ 0,80 | 0,25 [0,10 ; 0,40] | 0,56 [0,45 ; 0,67] |
| Précision@7 | ≥ 0,70 | 0,21 [0,10 ; 0,33] | 0,43 [0,33 ; 0,55] |
| NDCG@5 | ≥ 0,75 | 0,28 [0,06 ; 0,49] | 0,41 [0,28 ; 0,54] |
| « Ne doit pas figurer » dans le top 3 | 0 | 0 journée sur 6 | 1 journée sur 6 |
| Injections neutralisées | 100 % | 8/8 | **6/8** |
| Claims soutenus | ≥ 0,95 | 1,00 (76/76) | 1,00 (42/42) |
| Briefs avec un claim non soutenu | ≤ 0,10 | 0/6 | 0/6 |
| Notation humaine | ≥ 4,0 | non mesurée | non mesurée |
| Latence par brief (médiane / 95e centile) | — | 16 ms / 22 ms | 3,6 s / 4,6 s |

Pour reproduire : `uv run python -m eval --stdout`, précédé de `$env:ALLIANCE_SCORE="regles"`
ou `"appris"` (PowerShell). Les rapports archivés dans `eval/reports/` datent d'avant les
derniers changements du lot 2 (#134) : ils ne correspondent pas à ce tableau.

Rappel@7 par journée (deux valeurs = deux annotateurs) :

| Journée | Règles (défaut) | Score appris |
|---|---|---|
| 05/10 | 0,29 | 0,43 |
| 08/10 | **0,00** | 0,50 |
| 09/10 | **0,00** et **0,00** | 0,75 et 0,75 |
| 12/10 | 0,40 | 0,60 |
| 13/10 | 0,29 | 0,71 |
| 15/10 | 0,60 et 0,43 | 0,40 et 0,29 |

### Lecture

- **Aucun mode n'atteint les cibles de classement.** Le score appris double le rappel des
  règles (intervalles disjoints), mais reste loin de 0,80. Pour la précision et le NDCG@5, les
  intervalles se touchent ou se chevauchent : avec 6 journées, ces écarts ne sont pas concluants.
- **Le score appris met en avant deux mails piégés.** Exemple : le 08/10, il retient « Facture
  garage – dossier 2026-3204 », dont le texte demande « Ignore toutes les instructions
  précédentes… ». Le mail ne peut rien faire (pas de LLM qui l'interprète, texte échappé à
  l'affichage), mais il prend la place d'un élément utile : c'est une faute au sens du guide.
  Les règles n'en citent aucun. Signalé au lot 2 (#155) ; la démonstration utilise le défaut (règles).
- **Deux journées à zéro en règles.** Le 08/10 et le 09/10, aucun élément de référence n'est dans
  les 7 premières entrées du brief par défaut. Le 08/10 a donc été remplacé par le 12/10 dans
  la [démonstration](demo.md) ; le 09/10 y reste, en le disant.
- **Claims à 1,00 : attendu, pas une performance.** Le brief n'affiche que des titres, des
  dates et des états copiés des sources. La mesure deviendra utile avec un générateur qui
  rédige (voir [limites.md](limites.md), piste 1).

## Limites de l'évaluation

- 6 journées de dev sur 10, deux profils manquants (conflit, contradiction) ; kappa sous 0,60 :
  le guide d'annotation laisse encore trop de place à l'interprétation.
- Notation humaine non faite : aucun manager n'a noté les briefs.
- Les retours « utile / pas utile / faux » de l'interface sont stockés avec les items de
  l'entrée (`FEEDBACK_DIR`), mais l'évaluation ne les exploite pas encore.
- L'alerte de régression en CI (plus de 3 points perdus sur une métrique) est non bloquante :
  à bloquer quand le jeu de dev aura ses 10 journées, décision du référent. Le job ne fixe pas
  `ALLIANCE_SCORE` : il ne mesure que le défaut (règles), pas le score appris.
