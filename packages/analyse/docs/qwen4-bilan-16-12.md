# Qwen4 contre N : bilan du 16/12

Lot 2 (Analyse), branche `l2/exp/qwen4-classifieur`. Chaque mesure suit une règle écrite,
validée et commitée **avant** la mesure ; tous les chiffres sont dans les rapports
`packages/analyse/scoring/ml/qwen4_*.json` et au journal des jeux gelés.

## En bref

- **Qwen4 bat nettement N**, le modèle actuel de l'étape « comprendre » du brief.
- **0,93** de F1 sur les données de démonstration (T-démo, étiquettes humaines), contre
  **0,32** pour N.
- **0,91** pour décider s'il faut agir ou non (dev mixte, 1 898 cartes), contre **0,74** pour N.
- Version retenue : **Qwen4 seul, avec la consigne V2** (démarche par source et exemples).
- **Pas encore branché dans le brief** : c'est la prochaine étape (voir la fin).

## Les chiffres

F1 macro de l'action (7 classes), sauf mention contraire.

| Jeu | Étiquettes | N (actuel) | Qwen B7 | **Qwen V2** |
|---|---|---|---|---|
| **T-démo (60)** | **humaines, jeu gelé** | 0,315 | 0,940 | **0,930** |
| T-gen (150) | humaines, jeu gelé | 0,769 | 0,791 | 0,781 |
| Dev mixte, 7 classes (1 898) | Claude, générateur, humain | 0,505 | **0,744** | (non mesuré) |
| Dev mixte, 3 groupes (agir / informer / rien) | idem | 0,665 | **0,866** | (non mesuré) |
| **Dev mixte, 2 groupes (agir / ne pas agir)** | idem | 0,738 | **0,911** | (non mesuré) |
| Tenu à part, AUC « demande » (930) | humaines | 0,617 | **0,824** | (non mesuré) |
| Réglage, 600 cartes | synthétiques | — | 0,859 | **0,923** |

- B7 : la consigne de départ (le guide d'annotation). V2 : B7 plus une démarche par source et
  douze exemples inventés (un théâtre, pour ne pas copier le simulateur).
- V2 a été retenue sur le jeu de réglage, avant la lecture des jeux gelés. Le dev mixte n'a
  pas été repassé avec V2 : la règle interdit de le renvoyer au serveur après sa lecture.
- Sur T-gen, les écarts entre N, B7 et V2 ne sont pas significatifs : égalité.
- L'objectif de 0,95 n'est atteint qu'en partie : 0,93 à 0,94 sur la démo, 0,91 pour
  agir / ne pas agir. Sur 7 classes, il est probablement hors d'atteinte avec ces étiquettes :
  sur Parakweet, Claude et l'annotateur humain ne s'accordent qu'à 76 % sur un simple oui/non.

## Ce qui a été essayé et écarté

- **Combiner Qwen, N et des règles par source (« S3 »)** : meilleur sur données synthétiques
  (0,934 au contrôle), mais **0,63 sur T-démo contre 0,93 pour Qwen seul**. La cause est
  identifiée : N reçoit un fort poids hors des mails, et N est mauvais sur la démo (0,27 sur
  les tâches). Le réglage venait du même générateur que N, ce qui avantageait N : la règle
  l'avait signalé comme biais. S3 est donc écarté. Ce choix est fait après la lecture finale
  et il est documenté comme tel.
- **Réflexion (« thinking »)** : essayée sur 20 cartes (environ 22 s par carte), pas mesurée
  faute de temps de serveur.
- **Question d'alerte séparée** : passée (389 cartes), pas encore analysée. Pour l'instant,
  les alertes restent à N et aux règles (Qwen B7 ne trouvait que 3 alertes sur 24).

## Ce qu'il reste pour le brief

Le brief utilise toujours N. Pour y brancher Qwen V2 :

1. Repasser avec V2 les cartes que le brief lit (environ 5 400 cartes, environ 40 minutes de
   serveur, depuis le campus avant le 31/12). Elles sont déjà passées avec B7.
2. Réapprendre la priorisation (M8) sur les sorties de Qwen, puis mesurer le brief obtenu contre
   le brief par règles sur les journées annotées par le lot 3, avec une règle écrite avant.
3. Brancher par une variable (`ALLIANCE_COMPRENDRE=qwen`) qui lit un cache de réponses
   calculées à l'avance, avec repli sur N puis sur les règles en cas de problème. La forme du
   brief ne change pas.

Contraintes : le serveur de l'école n'accepte que des données synthétiques ou publiques, donc
pas de vrais mails ; en production, il faudrait faire tourner Qwen chez l'entreprise. Un brief
fait environ 140 cartes, soit environ 30 s avec Qwen : les réponses sont donc calculées à
l'avance et lues dans un cache.

## Mise à jour du 17/12 : consigne V4

**Version retenue : Qwen4 avec la consigne V4** (V2 et un bloc de précisions), avec des règles
pour les fichiers et les mails écrits par le manager (`scoring/ml/qwen4_final.py`).

Constat : une partie des erreurs venait des étiquettes. Celles de T-gen et T-démo (21 et 22/11)
précèdent la règle du 23/11, et celles des fichiers du simulateur suivent des faits que la carte
ne montre pas. Guide clarifié dans `annotations/guide-net-17-12.md`.

| Jeu | Étiquettes | A servi à régler | V2 | **V4** |
|---|---|---|---|---|
| **Jeu final (390), 7 actions** | Claude, double aveugle | non | 0,890 | **0,945** [0,916 ; 0,970] |
| **Jeu final, agir / ne pas agir** | idem | non | 0,951 | **0,980** [0,961 ; 0,997] |
| Jeu final, 7 actions, sans les fichiers (361) | idem | non | 0,903 | 0,939 |
| dont démo (132) | idem | non | 0,912 | 0,920 |
| dont simulateur (258) | idem | non | 0,882 | 0,962 |
| T-gen (150) | humaines, ancienne règle | non, déjà lu | 0,781 | 0,824 |
| T-démo (60) | humaines, ancienne règle | non, déjà lu | 0,930 | 0,930 |
| Réglage (360) | Claude | **oui** | 0,934 | 0,960 |

Écart V4 - V2 sur le jeu final : +0,055 [0,028 ; 0,083]. F1 macro, intervalles à 95 %.

Limites : aucune étiquette humaine sur le jeu final ; textes synthétiques seulement ; le guide
clarifié a été précisé en lisant les cartes douteuses du jeu final (avant toute réponse de Qwen)
et V4 en reprend les règles, ce qui peut avantager V4 face à V2 ; les règles par source ne changent
aucune réponse sur ce jeu, elles servent de garde-fou ; les alertes ne sont pas mesurées ici.
