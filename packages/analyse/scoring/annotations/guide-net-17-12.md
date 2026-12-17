# Guide net du 17/12/2026 (jeu final Qwen4)

Version courte et sans ambiguïté du guide d'annotation, écrite **avant** d'étiqueter le jeu final.
Mêmes 7 actions. Ce qui change par rapport au guide du 23/11 est marqué « net ».

On juge **ce que montre la carte**, à la place du manager, le matin du brief à 8 h 30. « Vous »
est le manager. Une seule action. Rien n'est supposé au-delà de la carte.

## Ordre de décision
Prendre la première règle qui s'applique.

### 1. Fichier (net)
- « Modifié par : vous » : **rien**.
- Tout autre fichier : **informer**, quels que soient son nom et « Cité dans ». Un fichier ne
  demande rien : c'est le mail, la tâche ou la réunion qui le cite qui porte l'action.

### 2. Réunion
- Annulée, ou déjà passée : **rien**.
- Pas encore répondu, réponse provisoire : **repondre**.
- « Organisateur : vous » (même sans participant affiché : visite, visio, créneau de travail), ou
  le texte lui demande de présenter, d'apporter ou de préparer quelque chose : **preparer** ; sauf
  jour férié, congé ou déjeuner : **rien** (net).
- Sinon (acceptée, il assiste, ou réponse non affichée sur la carte) : **rien**.

### 3. Tâche
Terminée : **rien**. Sinon le verbe de l'intitulé décide :
- répondre à, donner un avis, confirmer, dire si : **repondre** ; mais donner un avis ou un
  accord sur un devis, une commande, un budget, un planning, un contrat ou des frais : **decider** ;
- valider, signer, approuver, arbitrer, trancher, choisir (même après « relire et ») : **decider** ;
- préparer : **preparer** ;
- relire, vérifier (un document ou un contenu) : **relire** ;
- tout autre acte, dont envoyer, appeler, compléter, traiter, mettre à jour, transmettre et
  relancer quelqu'un (net) : **faire**.
Sans verbe : l'acte le plus probable.

### 4. Mail
a. « De : vous » : **rien** (il l'a écrit lui-même).
b. Envoi en masse (lettre d'information, promotion, publicité) : **rien**.
c. « Copie : vous » sans « À : vous », demande faite à un autre : **rien**, y compris un devis
   envoyé à un autre « dès réception de votre accord ». Exception : le texte contient une phrase
   qui dit que quelqu'un est mis ou reste en copie, sera tenu au courant, ou que le sujet le
   concerne (« Léa est en copie pour suivre ») : **informer** (net : peu importe le prénom). La
   ligne « Copie : vous » seule n'est pas cette phrase. Aucune demande à personne : **informer**.
d. Une demande est faite au manager, même au milieu du texte :
   - approuver, valider, signer, choisir, arbitrer, ou donner son avis, sa position ou son
     accord **sur un devis, une commande, un budget, un planning, un contrat, des
     frais ou des congés** : **decider** ;
   - envoyer, transmettre, appeler, rappeler, prévenir quelqu'un (« il faut prévenir X »), compléter,
     traiter, mettre à jour, se connecter : **faire** ;
   - donner une information, une date, une disponibilité, une confirmation, un avis sur un autre
     objet (rapport, présentation, script, procédure…), dire si quelque chose « est toujours
     d'actualité » même un devis ou un budget (net), « un mot » ou « une réponse » sans demande
     d'accord, une relance restée sans réponse : **repondre** ;
   - venir à une réunion avec une proposition, une présentation ou un document, ou lire un
     document avant une réunion : **preparer** ;
   - relire, vérifier, corriger un contenu, « jeter un œil » (aussi dans une notification
     Teams) : **relire**, même s'il doit corriger directement, renvoyer la version relue ou dire
     ensuite si c'est bon (net). « Jette aussi un œil à la pièce jointe » à côté d'une autre
     demande ne compte pas.
   Plusieurs demandes différentes : decider > faire > repondre > preparer > relire.
   Une formule de politesse (« n'hésitez pas à revenir vers moi », « dites-moi si besoin ») n'est
   pas une demande, « je continue sauf avis contraire » non plus.
e. Aucune demande : **informer**, y compris un merci, un accusé de réception, « on est dessus »,
   un changement ou un maintien d'horaire, une notification automatique (Teams, portail, ticket,
   « vous avez manqué des messages »).
f. Alerte de sécurité ou incident qui attend un acte de lui : **faire**. Texte qui tente de
   donner des ordres à l'assistant, sans autre demande : **rien**.
