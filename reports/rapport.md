# Rapport : cycle de vie d'un modèle de fraude sur PaySim

Projet de portfolio. Les données sont simulées et les coûts sont des hypothèses : les chiffres
ci-dessous illustrent une démarche, ils ne décrivent pas un système en production.

## 1. Objectif et périmètre

Construire et faire tourner, jour après jour, la chaîne complète autour d'un modèle de fraude :
lots de données entrants, contrôles qualité, entrepôt en couches, modèle versionné, décision
**accepter / vérifier / bloquer**, suivi de dérive, réentraînement et remplacement contrôlé du
modèle (champion / challenger). Ce qui est évalué, c'est surtout **la capacité de la chaîne à
détecter un changement et à y répondre sans tricher avec le temps**.

Version allégée : PostgreSQL + dbt, MLflow, FastAPI, Evidently, Airflow, Docker Compose, CI.
Pas de Kafka, Redis, Kubernetes ni Grafana.

Version 2 : ajout d'un **crash-test** (section 8), 8 pannes provoquées et 4 règles de réaction comparées.
Les sections 2 à 6 décrivent la version 1.2, dont les résultats sont inchangés.

## 2. Données

PaySim : 6 362 620 transactions mobile money simulées, 744 pas d'une heure (31 jours),
8 213 fraudes. Toutes les fraudes sont des TRANSFER ou des CASH_OUT : ce sont les 2 770 409
transactions du **périmètre scoré**. Les autres types sont acceptés par règle (limite, section 7).

![Volume et taux de fraude](figures/01_volume_taux_fraude.png)

Deux régimes très différents coexistent :

- **Jours 1-17** (hors jours 3-5, quasi vides) : 150 000 à 250 000 transactions par jour dans le
  périmètre, taux de fraude d'environ 0,15 %.
- **Jours 18-31** : le volume légitime s'effondre (4 000 à 25 000 par jour) alors que le nombre de
  fraudes reste à environ 250 par jour : le taux de fraude passe à 1-7 %. C'est une dérive de
  population et de prévalence, que la simulation de production doit traverser.
- Le jour 31 est incomplet (23 heures, 272 transactions, toutes frauduleuses) : fin du simulateur.

### 2.1 Artefact PaySim : pourquoi les soldes d'origine sont exclus

Dans PaySim, **97,8 % des fraudes vident exactement le compte d'origine** (montant = solde
d'origine) et **aucune transaction légitime ne le fait**. Une règle d'une ligne bloque donc 98 % des
fraudes sans aucun faux positif (tableau 4.1). Un modèle qui dispose des soldes d'origine apprend
cette règle (PR-AUC test supérieure à 0,99, coût −99,99 %) et le problème devient trivial.

Ce comportement est propre au simulateur. Un modèle qui reposerait sur lui ne dirait rien
d'utile sur la gestion d'un vrai modèle de fraude, et deviendrait fragile dès qu'un fraudeur
changerait de mode opératoire. Le **modèle déployé n'utilise donc pas les soldes d'origine** ;
le modèle « avec artefact » est conservé comme ablation, et le résultat est présenté tel quel.

Un second trait du simulateur est visible : les fraudes sont réparties uniformément sur les 24
heures alors que l'activité légitime est diurne. 26 % des fraudes ont lieu entre 0 h et 6 h, contre
0,2 % des transactions légitimes. L'heure est la première variable du modèle (figure 6), et le
haut du classement (précision ≈ 95 % sur les 580 scores les plus élevés du test) est fait en majorité
(57 %) de transactions entre 0 h et 7 h. Le signal est plausible, mais il est exagéré par PaySim.

## 3. Méthode

### 3.1 Découpage chronologique et étiquettes retardées

| Période | Jours | Usage |
|---|---|---|
| Entraînement | 1-7 | champion v1 |
| Validation | 8-11 | arrêt précoce et **choix des seuils** |
| Test figé | 12-17 | même régime, jamais utilisé pour choisir le modèle ou les seuils (sauf la règle de blocage, voir 3.6 et 4.2) |
| Flux simulé | 14-31 | un lot par jour, exécuté par le DAG |

Hypothèse : l'étiquette de fraude d'une transaction du jour J est connue au jour **J+2**
(optimiste ; en réalité plutôt des semaines). L'amorçage se fait à la fin du jour 13, quand les
étiquettes ne sont connues que jusqu'au jour 11. Pendant le flux, le réentraînement et la
comparaison champion / challenger n'utilisent **que les étiquettes disponibles à date**
(`gold.training_set` filtre sur `available_day`).

### 3.2 Entrepôt et qualité

- **Contrat de données** (Python, avant l'entrepôt) : colonnes, nulls, montants et soldes
  négatifs, types inconnus, pas horaires hors du jour, doublons, complétude (au moins 20 heures sur 24).
  Un lot refusé part en quarantaine (`data/quarantine/`, avec le motif) et n'entre pas en bronze.
- **dbt** : `bronze` (brut) → `silver` (typé, jour, heure, périmètre) → `gold`
  (`fct_scoring_features`, `dest_profile`, `training_set`). Modèles incrémentaux idempotents
  (`--vars '{"day": N}'` retraite un jour).
- **25 tests dbt par lot** : unicité et non-nullité des clés, valeurs admises, intégrité
  étiquettes → transactions, montants positifs, heure dans [0, 23], une ligne de variables par
  transaction du périmètre, alerte de volume (non bloquante), et un **test anti-fuite** :
  le jour de sa première apparition, un destinataire doit avoir un historique nul.
- L'alerte de volume s'est déclenchée les jours 18, 19, 20, 21 et 31 (lot inférieur à 10 % de la
  médiane des 7 jours précédents). Le lot du jour 31 a aussi reçu un avertissement de complétude
  (23 heures). Aucun lot n'a été refusé ; le test d'intégration vérifie qu'un lot corrompu l'est.

### 3.3 Variables (toutes connues au moment de la décision)

Type, montant (et son log), heure, solde du destinataire avant l'opération (et indicateur
« nul »), historique du destinataire **arrêté à J-1** : nombre et montant reçus, jours actifs,
indicateur « nouveau destinataire ». Les soldes **après** opération sont exclus (information
postérieure à la décision), les soldes d'origine aussi (section 2.1).

L'historique J-1 est exactement ce que l'API lit dans `gold.dest_profile` après le lot de la
veille : **même définition offline et online**, vérifiée transaction par transaction dans le
test d'intégration.

### 3.4 Modèle et suivi

LightGBM (arrêt précoce sur la PR-AUC de validation, graine fixe). Chaque entraînement est un run
MLflow avec paramètres, métriques de validation, seuils, importance des variables, et un
échantillon de référence (variables + score sur la validation) qui sert au calcul de dérive.
Le registre porte trois alias : `champion` (décide), `challenger` (shadow), `baseline` (v1 gardé
comme contrefactuel pour le rapport).

### 3.5 Décision par coût métier

Hypothèses (u.m. = unité monétaire du simulateur), toutes dans `configs/config.yaml` :

| Décision | Fraude | Légitime |
|---|---|---|
| Accepter | perte = montant | 0 |
| Vérifier | 50 + 10 % du montant (90 % des fraudes interceptées) | 50 |
| Bloquer | 0 | 1 000 (friction, appel client, attrition) |

Deux contraintes de gouvernance :

- **Capacité** de 1 500 vérifications par jour.
- **Précision des blocages ≥ 50 %**, soit au plus un client légitime bloqué pour une fraude bloquée.
  Pour tenir cet objectif sur des jours nouveaux, on exige **80 % sur chacun des 4 jours de
  validation**, et non 50 % en moyenne (version 1.2, section 4.2).
  Sans cette contrainte, l'optimum bloquait 3 000 à 4 700 transactions par jour, à plus de 90 % légitimes :
  les montants fraudés (médiane 440 000 u.m.) écrasent les autres coûts.

Les deux seuils sont choisis **sur la validation** par recherche exhaustive sur une grille de
quantiles du score (sommes cumulées, résultat identique à une force brute dans les tests).
En exploitation, la file de vérification est **plafonnée** : au-delà de 1 500 demandes dans la
journée, dans l'ordre d'arrivée, la transaction passe.

### 3.6 Dérive, réentraînement, promotion

- **PSI** de chaque lot contre la référence du champion en place, sur 5 variables et sur le
  score (≥ 0,10 : à surveiller, ≥ 0,25 : alerte). Rapports Evidently HTML pour les jours 16
  (stable) et 20 (après la rupture), dans `reports/drift/`.
- **Réentraînement** si au moins 2 variables sont en alerte, si le score est en alerte, ou si le
  champion a plus de 10 jours ; un seul challenger à la fois. Fenêtre : les 7 derniers jours
  étiquetés (5 pour entraîner, 2 pour choisir les seuils), chaque jour pesant autant quel que soit
  son volume.
- **Promotion** si, sur au moins 3 jours étiquetés en shadow, le coût du challenger est inférieur
  d'au moins 5 % à celui du champion. Sinon, le challenger est rejeté.

Les règles de dérive, de réentraînement et de promotion ont été fixées avant la simulation et n'ont
pas été réglées sur ses résultats. En revanche, le plafonnement de la file de vérification a été
ajouté **après** un premier passage complet, où le v2 dépassait la capacité au jour 29 ; le test et
le flux ont alors été recalculés. Ils l'ont été de nouveau pour les versions 1.1 et 1.2 (règle de blocage, section 4.2), et le passage
à 80 % a été décidé **en connaissant déjà son résultat sur le test**. Les chiffres du
test ne sont donc pas issus d'un passage unique.

## 4. Résultats sur le test figé (jours 12-17)

1 035 396 transactions, 1 608 fraudes, coût « tout accepter » : 2 489 M u.m.

| Stratégie | PR-AUC | Réduction du coût | Rappel (nombre) | Rappel (montant) | Vérif./jour | Blocages/jour | Faux blocages/jour |
|---|---|---|---|---|---|---|---|
| Règle existante PaySim (`isFlaggedFraud`) | – | 0,2 % | 0,1 % | 0,2 % | 0 | 0,3 | 0 |
| Règle artefact (montant = solde d'origine) | – | 87,9 % | 98,0 % | 87,9 % | 0 | 263 | 0 |
| **Champion v1 déployé** | **0,46** | **89,5 %** | 65,7 % | 89,5 % | 1 431 | 86 | 1,5 |
| Ablation : avec soldes d'origine | 1,00 | 99,99 % | 99,9 % | 100 % | 296 | 269 | 1,5 |

- PR-AUC du v1 : **0,463, IC 95 % [0,438 ; 0,492]** (bootstrap sur les transactions) ;
  ROC-AUC 0,945 ; taux de base 0,16 %. Environ une alerte sur dix est une vraie fraude.
- Le v1 intercepte 89,5 % du montant fraudé sans voir les soldes d'origine, au prix de 1 400
  vérifications et de 1 à 2 faux blocages par jour. Il fait mieux que la règle artefact en
  coût : les 2 % de fraudes que la règle manque portent 12 % du montant fraudé.
- **L'objectif de 50 % de précision des blocages est dépassé** : 98 % sur le test, au moins 95 %
  chaque jour (section 4.2). Il ne l'est pas tous les jours du flux (section 5).
- La règle existante de PaySim ne sert à rien (16 transactions signalées sur 6,4 millions).

![Courbes précision-rappel](figures/04_test_pr_curves.png)

### 4.1 Sensibilité aux hypothèses

Les seuils ont été ré-optimisés sur la validation pour chaque variante, puis évalués sur le test :

| Hypothèse | Seuil vérifier | Seuil bloquer | Réduction du coût | Rappel (montant) | Vérif./jour | Faux blocages/jour |
|---|---|---|---|---|---|---|
| Référence | 0,027 | 0,707 | 89,5 % | 89,5 % | 1 431 | 1,5 |
| Vérification à 25 ou 100 u.m. | identique | identique | 89,5 % | 89,5 % | 1 431 | 1,5 |
| Faux blocage à 500 ou 5 000 u.m. | identique | identique | 89,5 % | 89,5 % | 1 431 | 1,5 |
| Capacité 750 / jour | 0,055 | 0,707 | 85,7 % | 85,8 % | 718 | 1,5 |
| Capacité 3 000 / jour | 0,015 | 0,707 | 93,1 % | 93,2 % | 2 810 | 1,5 |
| Précision des blocages ≥ 40 % chaque jour | 0,024 | 0,162 | 92,8 % | 92,9 % | 1 416 | 278 |
| Précision des blocages ≥ 60 % chaque jour | 0,026 | 0,287 | 92,2 % | 92,2 % | 1 408 | 194 |

Constat : les **coûts unitaires ne changent pas les seuils**, ce sont les **contraintes** qui
décident (capacité de vérification, tolérance aux faux blocages). Pour une banque, la discussion
utile porte donc sur la taille de l'équipe de vérification et sur le nombre de clients légitimes
qu'on accepte de bloquer, pas sur le coût d'une vérification.

### 4.2 Réduire les blocages à tort : versions 1.1 et 1.2

- **Version 1.0** : 50 % de précision **en moyenne sur 2 jours** de validation (10-11).
- **Version 1.1** : 60 % **sur chacun de 4 jours** (8-11), grille de seuils plus fine, entraînement
  ramené de 9 à 7 jours. La valeur a été choisie sur les jours 8-11 seulement.
- **Version 1.2 (déployée)** : 80 % sur chacun des 4 jours, même modèle.

| Test, jours 12-17 | 1.0 | 1.1 | 1.2 |
|---|---|---|---|
| Faux blocages par jour | 288 | 194 | **1,5** |
| Blocages par jour | 419 | 314 | 86 |
| Précision des blocages | 31 % | 38 % | **98 %** |
| Jours sous 50 % (sur 6) | 4 | 4 | 0 |
| Fraudes repérées | 71,1 % | 69,0 % | 65,7 % |
| Montant fraudé intercepté | 93,2 % | 92,2 % | 89,5 % |
| Coût métier | 172 M | 195 M | 261 M |

**Ce que la version 1.2 coûte** : +52 % par rapport à la version 1.0. Les transactions douteuses ne
sont plus bloquées mais envoyées en vérification, où 10 % des fraudes passent par hypothèse, et
elles occupent des places dans une file déjà pleine. Avec les seules hypothèses de coût, la version
1.0 serait préférable ; le choix de la 1.2 est un choix de service au client.

**Validité du résultat** : la variante à 80 % a été repérée **après avoir vu le test**, ses 98 %
sont donc indicatifs. Un argument indépendant du test va dans le même sens : sur la validation, en
laissant un jour de côté à tour de rôle, la précision reste à 87 % ou plus. Une confirmation
demanderait des jours nouveaux.

**D'où venaient les faux blocages** : des rafales de gros transferts légitimes vers des comptes
nouveaux et vides, sur 1 à 3 heures de l'après-midi (en version 1.1, 401 des 447 faux blocages du
jour 13 entre 15 h et 17 h). Ces opérations sont désormais vérifiées, pas bloquées.

### 4.3 Étude : peut-on mieux détecter avec ces données ?

Cinq idées ont été comparées à la version 1.2 **sans lire le test** : entraînement sur les jours 1-7,
puis, sur les jours 8-11, seuils choisis sur trois jours et coût mesuré sur le quatrième, à tour de
rôle. Chaque idée est entraînée avec trois graines. Elle est retenue si elle réduit le coût d'au moins
5 % avec chaque graine (même minimum que pour promouvoir un challenger).

| Idée | Coût (4 jours) | Écart | Fraudes repérées |
|---|---|---|---|
| Version 1.2 (référence) | 162 M | | 65 % |
| 1. Vérifier d'abord selon probabilité × montant | 169 M | +4 % | 54 % |
| 1 bis. Même idée, montant atténué (puissance 0,25) | 157 M | −3 % | 62 % |
| 2. Activité du destinataire plus tôt dans la journée | 168 M | +3 % | 66 % |
| 2 bis. Rafales des heures précédentes (nombre) | 366 M | +126 % | 48 % |
| 3. Un modèle pour les transferts, un pour les retraits | 212 M | +31 % | 63 % |
| 4. Montant comparé aux habitudes du destinataire | 165 M | +2 % | 65 % |
| 5. Poids selon la racine du montant | 159 M | −2 % | 59 % |

**Décision : aucune n'est retenue, le modèle déployé ne change pas.** Les deux seuls gains (2 à 3 %)
sont sous le minimum et font manquer plus de fraudes. Le test n'a donc pas été relu.

**Lecture.** Sur la validation, environ 70 % des retraits frauduleux de moins de 1 M sont manqués
(260 sur 369, soit 48 % de la perte due aux fraudes acceptées) : il y a 0,06 % de fraudes parmi ces
retraits, et rien dans les variables disponibles ne les distingue nettement. Les variables de rafale
décrivent l'activité générale de l'heure ; avec 7 jours d'entraînement, le modèle semble retenir des
heures particulières qui ne se répètent pas. Séparer les types laisse moins de fraudes à chaque modèle.

**Limites.** Les jours 8-11 servent aussi à arrêter l'entraînement (pour toutes les variantes), et
les hyperparamètres n'ont pas été réglés variante par variante. Ces résultats valent pour PaySim : avec
de vraies données (historique du client, appareil, localisation), les mêmes idées pourraient aider.

Code : `scripts/etude_detection/`. Tableaux : `tables/etude_detection.csv` et
`tables/etude_detection_par_graine.csv`.

## 5. Résultats sur le flux simulé (jours 14-31)

Le DAG s'est exécuté pour chaque jour. Chronologie des événements du registre :

| Jour | Événement |
|---|---|
| 13 | champion **v1** déployé (entraîné sur j1-7, seuils sur j8-11) |
| 14-17 | PSI < 0,02 sur toutes les variables : rien à signaler |
| 18 | rupture : PSI de `hour_of_day` = 1,66 (alerte), score 0,17 (à surveiller). Une seule variable en alerte : la règle (2 variables ou score en alerte) ne déclenche pas de réentraînement |
| 23 | réentraînement **par ancienneté** (champion âgé de 10 jours) : challenger **v2** entraîné sur j15-19, seuils sur j20-21 (étiquettes connues au jour 23) |
| 24-26 | v2 en shadow ; ses décisions sont journalisées, pas appliquées |
| 28 | étiquettes des jours 24-26 disponibles : coût v2 = 66,5 M contre 126,7 M pour v1 (**−47 %**) → **v2 promu** |
| 31 | nouvelles alertes (lot partiel) → challenger **v3** entraîné ; le flux s'arrête avant qu'il puisse être jugé |

![PSI par jour](figures/02_derive_psi.png)

Coût réalisé, mesuré a posteriori avec toutes les étiquettes :

| Période | Sans modèle | v1 figé | Cycle de vie | Écart |
|---|---|---|---|---|
| Jours 14-17 (même régime) | 1 636 M | 158,5 M | 158,5 M | 0 (même modèle) |
| Jours 18-28 (v1 encore champion) | – | identique | identique | 0 |
| Jours 29-31 (v2 champion) | 1 447 M | 117,7 M | 53,4 M | **−55 %** |
| Jours 29-30 seulement (sans le lot partiel) | 999 M | 76,9 M | 41,7 M | −46 % |
| Ensemble jours 14-31 | 7 237 M | 704,5 M | 640,2 M | −9,1 % |

![Coût cumulé](figures/03_cout_cumule_flux.png)

Ce qu'il faut retenir :

1. **Le gain passe en grande partie par la capacité de vérification** (interprétation, l'effet du
   modèle et celui des seuils n'ont pas été séparés). Après la rupture, les seuils du
   v1 (fixés sur un régime à 180 000 transactions par jour) ne demandent plus que 150 à 840
   vérifications par jour : la capacité de l'équipe reste inutilisée (figure 5). Le v2, avec des
   seuils choisis sur des jours à faible volume, la remplit et intercepte 93-98 % du montant
   fraudé (contre 91-93 % pour v1).
2. **Dix jours entre la rupture et la réaction** : la dérive apparaît au jour 18, mais la règle de
   déclenchement (deux variables) ne réagit pas, le réentraînement attend la règle d'ancienneté
   (jour 23), puis il faut 3 jours de shadow étiquetés, eux-mêmes connus avec 2 jours de retard.
   Une règle de déclenchement plus sensible aurait réagi plus tôt ; elle n'a pas été testée pour ne
   pas régler la politique sur le flux évalué.
3. **Le nouveau champion dépasse la capacité le jour 29**, un jour où le volume remonte à 23 000
   transactions : il demande 3 010 vérifications, la file plafonnée en traite 1 500 et laisse passer
   les autres. Ses seuils, réglés sur des jours à 8 000-10 000 transactions, ne s'adaptent pas au
   volume. Suite logique : des seuils exprimés en volume (top-K par jour) plutôt qu'en score.
4. **La précision des blocages baisse après la rupture** : 67 % sur les jours 18-31 (environ 44 faux
   blocages par jour), contre 98 % sur le test. Elle passe sous l'objectif de 50 % les jours 21, 23
   et 25 (45 %, 40 %, 45 %), avant la promotion du v2. Un seuil choisi dans un régime ne garantit
   rien dans un autre : il faut une alerte sur la précision réalisée.

![Vérifications par jour](figures/05_verifications_par_jour.png)

### 5.1 Pourquoi le réentraînement garde 2 jours de validation

Pour la version 1.1, 4 jours de validation ont d'abord été essayés aussi au réentraînement (fenêtre
de 9 jours). Le challenger du jour 23 apprenait alors surtout sur l'ancien régime (j13-17) : il
coûtait 66 % de plus que v1 en shadow (essai fait avec la règle à 60 %) et a été **rejeté** au jour 28. Le mécanisme de promotion a
donc fait son travail, mais aucun remplacement n'a eu lieu avant la fin du flux. La fenêtre
d'origine (7 jours, dont 2 de validation) a été conservée. Ce choix a été fait **après avoir vu le
flux** : les gains des jours 29-31 sont à lire comme optimistes.

## 6. Service et exploitation

- `POST /v1/score` : validation des entrées (Pydantic), règle hors périmètre, lecture du profil
  destinataire, score du champion et décision, score du challenger journalisé dans
  `monitoring.api_predictions`.
- **Mode dégradé** : si la base est indisponible, le service répond avec des variables
  destinataire par défaut et `features_degraded = true` au lieu d'échouer. S'il n'a pas de champion,
  il répond 503. Les modèles sont chargés en arrière-plan : `/health` répond même si MLflow est lent.
- Latence mesurée sur la stack Docker : **p50 8 ms, p95 11 ms** (50 appels séquentiels en local ;
  ce n'est pas un test de charge).
- Tests de bout en bout dans Docker : amorçage puis jour 14 déclenchés depuis Airflow
  (7 tâches sur 7 réussies, environ 1 minute pour le jour), puis appels API. Ce passage a fait
  apparaître trois défauts corrigés dans les fichiers livrés : pilote PostgreSQL manquant dans
  l'image MLflow, `libgomp` absent de l'image Airflow, mémoire partagée de PostgreSQL trop petite
  pour les requêtes parallèles. Ce passage date de la version 1.0 ; la version 1.2, qui ne change que
  la configuration et le choix des seuils, a été vérifiée par les tests unitaires et d'intégration.

## 7. Limites

- **Données simulées** avec des artefacts forts (section 2.1). Les performances absolues ne se
  transposent pas à des données bancaires réelles.
- **Coûts et contraintes hypothétiques**, sans aucune donnée CIH. Les résultats sont surtout
  sensibles à la capacité de vérification et à la tolérance aux faux blocages (section 4.1).
- **Un seul cycle de réentraînement et de promotion observé** : on ne peut pas en tirer de
  statistique sur la politique. Le −55 % porte sur 3 jours, dont un incomplet. Le crash-test
  (section 8) rejoue des centaines de cycles, mais sur des pannes simulées.
- **Délai d'étiquetage de 2 jours**, très optimiste. Avec des étiquettes à 30 ou 60 jours, la
  boucle champion / challenger serait beaucoup plus lente : il faudrait s'appuyer davantage sur
  des signaux sans étiquette (dérive du score, taux d'alertes). Un délai de 14 jours est testé en
  section 8.5.
- **Périmètre** limité à TRANSFER et CASH_OUT, parce que PaySim n'a pas de fraude ailleurs.
- **Le scoring du flux est rejoué par lots** à partir des mêmes variables que l'API, et non par des
  appels API en temps réel. Le compteur de capacité de l'API est en mémoire et ne tient que pour
  un seul processus.
- **Petites variations entre machines** : les seuils du v1 diffèrent au 3ᵉ chiffre entre
  l'exécution locale et celle dans Docker (LightGBM multithread).
- **Pas de suivi d'équité** : PaySim ne contient aucune variable sensible.

## 8. Crash-test : que fait la plateforme quand quelque chose casse ?

Ajouté dans la version 2. Les versions 1.x n'avaient vécu qu'un seul incident, la rupture du jour 18.
Ici, **8 pannes sont provoquées** et 4 règles de réaction sont comparées sur les mêmes jours.

### 8.1 En bref

- **Réapprendre sur des données fausses crée une deuxième panne.** Quand les montants arrivent en
  centimes, la règle actuelle réapprend dessus. Une fois la source réparée, son modèle est faux :
  la perte reste autour de 42 % du montant fraudé, contre 10 % pour un modèle qu'on n'a pas touché.
- **Une nouvelle règle évite ce piège** : perte de 25,5 % au lieu de 43,5 % sur cette panne
  (−18 points, IC 95 % de −20 à −16), sans perte mesurable quand tout va bien.
- **Mais elle ne doit pas décider seule.** Sur le vrai flux, elle prend un vrai changement d'activité
  (jour 18) pour une panne et coûte **26 % de plus** que la règle actuelle (781 M contre 621 M).
- **Conclusion : l'alerte est automatique, le diagnostic est humain.** Avant de réapprendre, une
  personne répond à une question : la source est-elle en panne, ou l'activité a-t-elle changé ?
- **Une panne de source se voit le jour même, un changement chez les fraudeurs met 2,5 à 3 jours**
  (et 14 jours si les étiquettes arrivent en 14 jours).

### 8.2 Protocole

- **Flux recomposé.** Le flux d'origine contient déjà une rupture. On part donc des jours 12 à 17, de
  même régime, chacun coupé en 5 parts disjointes : 30 jours simulés d'environ 34 500 transactions et
  54 fraudes. La capacité de vérification est réduite d'autant (300 par jour).
- **Pannes.** Elles commencent au jour 6. Une panne de données dure 10 jours, puis la source est
  réparée ; les autres durent jusqu'à la fin. L'argent perdu est toujours compté sur le vrai montant.
- **Règles comparées** : modèle figé ; règle actuelle (section 3.6) ; règle « sensible » (une variable
  en alerte suffit pour réapprendre) ; nouvelle règle (8.4).
- **Mise au point séparée.** La nouvelle règle a été réglée sur 2 tirages (graines 0 et 1), puis figée.
  Les résultats viennent de 10 autres tirages (graines 100 à 109). Les tirages recomposent les mêmes
  jours d'origine : ils mesurent le hasard du découpage, pas celui d'un autre mois.
- **Mesure** : perte totale (fraude non évitée, vérifications, blocages à tort) en % du montant fraudé,
  jours 6 à 30. Écarts appariés : même tirage, deux règles.
- **Le simulateur est contrôlé.** Il contourne PostgreSQL, dbt, MLflow et Airflow, mais utilise le même
  code de coûts, de dérive et d'entraînement. Sur le vrai flux, il retrouve le même calendrier que la
  plateforme (réentraînement au jour 23, promotion au jour 28 avec −47 %) et un coût proche
  (621 M contre 640 M).

### 8.3 Combien coûte chaque panne ?

![Pertes par panne](figures/07_crashtest_pertes.png)

| Panne | Modèle figé | Règle actuelle | Nouvelle règle | Nouvelle − actuelle (IC 95 %) |
|---|---|---|---|---|
| Aucune (témoin) | 10,2 % | 10,2 % | 10,2 % | 0,0 [0,0 ; 0,1] |
| **Montants en centimes** | 24,1 % | **43,5 %** | 25,5 % | **−18,0 [−20,0 ; −16,0]** |
| Historique du destinataire vide | 11,3 % | 11,4 % | 11,2 % | −0,1 [−0,6 ; 0,3] |
| Solde du destinataire à 0 | 12,7 % | 13,2 % | 13,0 % | −0,2 [−1,4 ; 1,1] |
| Horloge décalée d'une heure | 10,6 % | 10,8 % | 10,7 % | 0,0 [−0,1 ; 0,0] |
| Fraudeurs aux heures normales | 17,1 % | 17,0 % | 17,0 % | −0,1 [−0,8 ; 0,6] |
| **Fraudes découpées en 5** | 35,2 % | 33,7 % | 31,9 % | **−1,8 [−3,4 ; −0,1]** |
| Trois fois plus de fraudes | 11,6 % | 10,8 % | 10,8 % | 0,0 [−0,1 ; 0,0] |
| **Volume normal divisé par 10** | 9,2 % | 6,6 % | 5,2 % | **−1,5 [−2,1 ; −0,8]** |

La règle « sensible » fait comme la règle actuelle : réagir plus vite n'aide pas si on réagit mal.

**La deuxième panne.** Pendant les 10 jours de montants faux, toutes les règles perdent autant (46 à
49 %). La différence vient après la réparation.

![Montants en centimes](figures/08_crashtest_unite.png)

Le modèle figé revient à 10 % le jour même. Celui de la règle actuelle a appris que « 100 fois plus »
est normal. Il a été promu parce qu'il était meilleur *pendant* la panne : la comparaison champion
contre challenger ne protège pas de ce piège.

### 8.4 La nouvelle règle, morceau par morceau

| Morceau | Ce qu'il fait | Verdict |
|---|---|---|
| Ne pas apprendre sur les jours suspects | les jours où une source est en alerte (PSI ≥ 0,25) sont exclus | utile : évite la deuxième panne |
| Budget de vérification | si la moitié de la capacité est inutilisée la veille (ou dépassée de 50 %), le seuil de vérification est recalculé pour la remplir | utile quand le volume chute |
| Alarme CUSUM | additionne les baisses de la part de fraudes repérées, une fois les étiquettes reçues | détecte ce que le PSI ne voit pas |
| Modèle de secours | un modèle sans la source en panne prend le relais | **pas de gain mesuré**, et nuisible sur le vrai flux |

Sur les montants en centimes, la nouvelle règle reste un peu moins bonne que ne rien faire (+1,4 point
[0,2 ; 2,6]) : le modèle de secours, privé du montant, ne fait pas mieux que le champion. Ces verdicts
viennent des périodes et des pannes où chaque morceau agit ; les morceaux n'ont pas été testés un par un.

### 8.5 En combien de temps voit-on la panne ?

| Panne | PSI (sans étiquettes) | CUSUM (étiquettes à J+2) | CUSUM (étiquettes à J+14) |
|---|---|---|---|
| Montants, historique ou solde faux | **le jour même**, 10 tirages sur 10 | – | – |
| Fraudes découpées en 5 | jamais | **2,5 jours**, 10 sur 10 | 14 jours, 5 sur 5 |
| Fraudeurs aux heures normales | jamais | **3 jours**, 10 sur 10 | 14 jours, 5 sur 5 |
| Trois fois plus de fraudes | jamais | 9 jours, 7 sur 10 | 21 jours, 3 sur 5 |
| Horloge décalée, volume divisé par 10 | jamais | jamais ou tard (4 sur 10) | non testé |
| Aucune panne | 0 fausse alerte | fausse alerte dans **3 tirages sur 10** (25 jours) | 2 sur 5 |

*Délais médians depuis le début de la panne, parmi les tirages où l'alerte sonne.*

- Le PSI regarde toutes les transactions. Les fraudes en sont 0,15 % : un changement chez les fraudeurs
  y est invisible.
- **Voir n'est pas réparer.** Les fraudeurs aux heures normales sont vus en 3 jours, mais la perte ne
  baisse pas (17,0 %) : sans le signal de l'heure, les autres variables de PaySim ne les séparent
  sans doute plus assez.
- **Avec des étiquettes à 14 jours**, réapprendre n'apporte plus rien en 25 jours (5 tirages). La
  nouvelle règle n'aide encore que sur les fraudes découpées (−1,3 point [−1,9 ; −0,7]).
- Le PSI ne voit pas non plus la chute du volume. Dans la plateforme, c'est un test dbt sur la taille
  du lot qui s'en charge, seulement sous 10 % du volume habituel.

### 8.6 Le contrôle qui change la conclusion : le vrai flux

Les 4 règles ont ensuite été rejouées sur les vrais jours 14 à 31, sans panne provoquée. Au jour 18,
l'activité change vraiment : le volume est divisé par 20.

| Coût (M) | Figé | Actuelle | Nouvelle |
|---|---|---|---|
| Jours 14-17 | 154 | 154 | 154 |
| Jours 18-28 | 415 | 415 | **521** |
| Jours 29-31 | 116 | **52** | 106 |
| Total | 686 | **621** | 781 |

Le PSI de l'heure passe en alerte et n'en sort plus. La nouvelle règle croit à une horloge en panne :
elle bascule sur le modèle de secours (jours 19 à 22, 305 M contre 161 M), et elle ne réapprend jamais.
C'est exactement l'erreur inverse de la « deuxième panne ».

**Le PSI dit que les données ont changé, il ne dit pas pourquoi.** Aucune des deux règles automatiques
n'est bonne dans les deux cas :

| | Règle actuelle (réapprend) | Nouvelle règle (n'apprend plus) |
|---|---|---|
| La source est en panne | 43,5 % de perte | **25,5 %** |
| L'activité a vraiment changé | **621 M** | 781 M |

### 8.7 Ce qui change dans la plateforme

La règle quotidienne du DAG reste celle de la version 1.2. Un seul ajout : `retraining.excluded_days`
(`configs/config.yaml`), la liste des jours qu'une personne a déclarés faux. Le réentraînement les
remplace par des jours plus anciens. Consigne en cas d'alerte sur une source :

1. suspendre la promotion et regarder la source (unité, valeurs vides, horloge) ;
2. si c'est une panne : la réparer, puis ajouter ces jours à `excluded_days` ;
3. si c'est un vrai changement : laisser la plateforme réapprendre.

La suspension de la promotion est une consigne, elle n'est pas automatisée. Le gain de cette
organisation n'a pas été mesuré : il suppose que la personne donne la bonne réponse à temps. Pendant la
panne des montants, un jour simulé coûte 37 M au lieu de 8 M : la vitesse de réparation compte autant
que le modèle.

### 8.8 Limites du crash-test

- Pannes inventées et franches (×100, tout à 0). Une panne partielle serait plus difficile à voir.
- Les jours 12 à 17 avaient déjà servi de test aux versions 1.x ; aucune donnée d'une autre période.
- La durée de panne (10 jours) est une hypothèse : plus courte, la deuxième panne serait moins probable.
- Une seule vraie rupture observée : le résultat de la section 8.6 est un exemple, pas une statistique.

## 9. Reproduire

```bash
python -m fraudops bootstrap && python -m fraudops simulate --html-days 16 20 && python -m fraudops report
```

Sorties : `reports/tables/*.csv` (test, blocages par jour, sensibilité, flux quotidien, PSI, événements du registre),
`reports/figures/*.png`, `reports/drift/*.html`, `reports/results.json`. Durée totale :
environ 15 minutes sur 4 cœurs.

Crash-test (sans PostgreSQL ni Airflow, environ 45 minutes sur 4 cœurs) :

```bash
python scripts/crash_test.py features data/raw/paysim.csv
python scripts/crash_test.py eval && python scripts/crash_test.py reel && python scripts/crash_test.py report
```

Sorties : `reports/tables/crashtest_*.csv`, `reports/results_crashtest.json`, figures 07 et 08.
