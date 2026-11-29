# Utilisation (manager d'agence et administrateur)

Le brief se lit en deux minutes le matin. Tout se fait au clavier ou à la souris, sur
ordinateur ou sur téléphone. Installation : [exploitation.md](exploitation.md).

## Se connecter

- **En production** : « Se connecter avec Microsoft », puis la page de connexion de
  l'entreprise. Alliance Briefing ne voit jamais le mot de passe.
- **En démonstration** (`AUTH_MODE=demo`) : un identifiant sans mot de passe, par exemple
  `u_demo_001` (manager) ou `u_admin_001` (administrateur). Données fictives uniquement.

La session dure 10 h au plus et se ferme après 1 h sans activité. Si elle expire au milieu
d'une action (générer le brief, donner un retour), rien n'est perdu : après reconnexion de la
même personne, l'action est faite et l'on revient sur la même page.

## Lire le brief du jour

1. **Choisir le jour** : flèches « jour précédent / suivant », ou le champ de date (au clavier,
   taper la date puis Entrée).
2. **Générer le brief** si ce n'est pas encore fait (« Générer le brief »). « Régénérer »
   refait le brief, par exemple après une nouvelle collecte.
3. **L'essentiel du jour** : au plus 7 éléments, du plus important au moins important, toutes
   rubriques confondues. La pastille donne le rang ; sa couleur, le niveau de priorité (haute,
   moyenne, basse). Les filtres (À traiter, Réunions, Retards, Fichiers) n'affichent qu'une
   rubrique. Les autres éléments du brief restent dans « Voir les autres éléments ».
4. **Détails** : pourquoi l'élément est dans le brief, l'action conseillée, les points relevés et
   **chaque source** (mail, réunion, tâche, fichier) avec « Voir la source ». Aucune information
   n'est affichée sans le lien vers sa source.
5. **À côté** : l'agenda du jour (une étoile signale les réunions reprises dans le brief), le tri
   du jour (combien d'éléments écartés) et les sources connectées (ce que chacune a apporté).

Les alertes en haut de page disent ce qui manque : une source en panne, ou une entrée masquée
parce que sa source est introuvable.

## Donner un retour

Dans le détail d'une entrée : « Utile », « Pas utile » ou « Faux ». Le bouton choisi reste
enfoncé ; un nouveau clic remplace le retour précédent. Ces retours servent à mesurer et à
améliorer le classement ([evaluation.md](evaluation.md)).

## Retrouver un brief passé

« Historique » (barre de navigation) : les jours collectés des 30 derniers jours, avec « Brief
prêt » ou « À générer ». Un clic ouvre la page du jour ; « 30 jours précédents » remonte plus
loin.

## Administrateur

Avec un compte qui a la permission `audit:read` (rôle `admin` dans `roles.toml`) :

- **/admin** : le journal des actions (collectes, générations, consultations), filtrable par
  utilisateur, jour, action et statut ; la **chaîne d'un brief** (collecte → génération →
  consultations) ; les **métriques** des 7 derniers jours (taux d'erreur par action et par
  connecteur, durées de génération).
- L'administrateur ne lit pas le texte des briefs des managers : la page ne montre que des
  identifiants, des compteurs et des heures.
- Un manager qui ouvre /admin voit « Droits insuffisants ».

## Accessibilité

Parcours complet au clavier (Tab, Entrée, Échap pour fermer un détail ; le focus revient sur
l'entrée), lien « Aller au contenu », noms explicites pour les lecteurs d'écran, contrastes
WCAG AA, lisible à 375 px de large. Les animations s'arrêtent si le système demande moins de
mouvement.

## En cas de problème

| Message | Que faire |
|---|---|
| « Aucune donnée collectée le … » | Rien n'a été relevé ce jour-là (week-end, collecte arrêtée) : choisir un autre jour. |
| « Brief indisponible : … » | La génération a échoué ; réessayer, puis prévenir l'administrateur (le journal /admin montre l'erreur). |
| « Ce compte n'a pas accès à Alliance Briefing » | Le compte Microsoft n'est pas dans la liste des comptes autorisés : demander à l'administrateur. |
| « Votre session a expiré » | Se reconnecter : l'action en cours est reprise. |

Le menu « Outils » mène aux interfaces techniques (documentation de l'API, état du serveur).
