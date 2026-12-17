# Journées réannotées le 17/12 : règle de mesure

Écrite et commitée avant d'avoir reçu une seule annotation.

**Pourquoi.** Les annotations de développement du lot 3 (8, sur 6 journées) ne suivent pas toutes le
guide v0.3, de l'avis du lot 3, et elles ont servi au diagnostic du brief.

**Qui annote.** Des instances de Claude séparées, qui ne reçoivent que la fiche de la journée
(`eval.annotate fiche`, avec en plus : destinataire ou en copie, nombre de participants) et le guide
v0.3 du lot 3, sans changement. Elles ne voient ni brief, ni score, ni code, ni consigne de Qwen.
**Aucune étiquette humaine.** Biais connu : M8 a appris sur des paires jugées par Claude ; un accord
avec ces annotations peut en partie venir de là.

**Les jeux.**
- `test` : 12 journées tirées au sort (graine `brief:test:17-12`) parmi les 24 jamais diagnostiquées ;
  deux annotations indépendantes par journée (`claude-a`, `claude-b`).
- `reglage` : les 18 autres, dont les 6 du lot 3 ; une annotation. Seul jeu où l'on regarde les
  erreurs du brief et où l'on règle quoi que ce soit.

**La mesure.** Une lecture du jeu `test`, après le commit des annotations et du brief final, sans
réglage ensuite. Règles, N et Qwen sur les mêmes journées ; `eval/metrics.py` (NDCG@5, rappel et
précision sur 7 entrées, fautes) ; moyenne sur les 24 annotations, intervalle à 95 % en
rééchantillonnant les journées. Pas d'arbitrage : chaque brief est comparé aux deux annotateurs.
Le **plafond** est le score qu'obtient un annotateur jugé contre l'autre, avec les mêmes mesures.

**Publié tel quel**, y compris si l'écart aux règles disparaît.
