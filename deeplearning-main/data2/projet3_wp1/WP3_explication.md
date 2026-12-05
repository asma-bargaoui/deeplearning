# WP3 — Qualification et filtrage : ce qui a été fait et pourquoi

> Notebook : `qualification.ipynb`. Résultats détaillés : `qualification_results.csv`.

## 1. Objectif du WP3

Le cahier des charges demande une **question fermée à 4 branches** et un **filtrage rapide sans LLM** :

| Branche | Suite dans le pipeline |
|---|---|
| `nouveau_rdv` | Bot niveau 1 (WP4 : identification de l'examen) |
| `rdv_existant` | Agent virtuel (WP6 : agenda) |
| `info_generale` | Réponse directe par **RAG sur une FAQ** (ou consigne du catalogue pour un examen) |
| `autre_humain` | Transfert vers un humain |

**Principe directeur appliqué ici** : le système n'évalue jamais un contenu médical. Les questions de gravité,
d'urgence, de pertinence d'un examen, de résultats ou de sécurité pré-examen sont détectées **en priorité** et partent
toujours vers un humain.

## 2. Méthode (sans LLM, sans coût d'API)

Chaque phrase transcrite par le STT suit quatre étapes.

1. **Normalisation** : minuscules, apostrophes unifiées, accents retirés (les règles s'écrivent sans accents).
2. **Règles médicales prioritaires** : symptômes et gravité (« c'est grave ? », fièvre, vertiges), résultats et
   diagnostic (« une tache », « un cancer ? »), choix d'un examen (« c'est mieux non ? »), sécurité pré-examen
   (pacemaker, grossesse, allergie, implant, clip, traitement, diabète…), demande d'un humain.
   → **décision immédiate `autre_humain`**, quelles que soient les autres règles.
3. **Règles pondérées** : chaque motif reconnu ajoute des points à une branche (« mon rendez-vous » +3 pour
   `rdv_existant`, « prescrit », « dispo » +2 pour `nouveau_rdv`, « parking », « tarif » +2 pour `info_generale`…).
   Un examen cité sans question d'information renforce `nouveau_rdv`. Une phrase qui n'exprime **que** de la
   frustration (« ce robot ne sert à rien ») part vers un humain.
   La branche gagnante doit avoir un score ≥ 2 et dépasser la deuxième d'au moins 1 point.
4. **Question fermée** si les règles hésitent : « Souhaitez-vous prendre un nouveau rendez-vous, modifier ou
   confirmer un rendez-vous existant, obtenir une information, ou s'agit-il d'autre chose ? ». Les réponses courtes
   sont comprises (« le premier », « une info », « c'est pour annuler ») ; après 2 réponses incomprises → transfert.

**Comparaison** avec un classifieur appris : TF-IDF (mots + n-grammes de caractères) + régression logistique,
entraîné sur `train`, réglé sur `val`. Il s'abstient si sa probabilité est < 0,60 ou si la phrase a moins de 3 mots.
Variante **hybride** : règles d'abord, classifieur si elles hésitent, question fermée en dernier recours.

## 3. Méthode d'évaluation

Les phrases du WP1 sont générées par gabarits : des règles écrites en les regardant peuvent simplement « apprendre
les gabarits ». Deux jeux de phrases nouvelles ont donc été écrits à la main (formulations familières, hésitations,
tutoiement, mots absents des gabarits) :

| Jeu | Taille | Rôle |
|---|---|---|
| WP1 `train` + `val` | 215 | écriture des règles, entraînement du classifieur |
| WP1 `test` | 39 | mesure (mêmes gabarits que l'entraînement) |
| `libre_dev` | 28 | erreurs analysées pour enrichir les règles |
| **`libre_test`** | **31** | **écrit avant tout réglage**, jamais utilisé pour régler : vrai test de généralisation |

Chaque jeu libre contient 6 questions médicales, pour mesurer le **rappel médical** (part des questions médicales
envoyées vers un humain, l'indicateur de sécurité).

## 4. Résultats

| Jeu | Méthode | Exactitude | Exactitude quand il décide | Question fermée | Rappel médical |
|---|---|---|---|---|---|
| WP1 test | règles | 1,00 | 1,00 | 0 % | 3/3 |
| libre_dev, **avant** réglage | règles | **0,18** | 1,00 | 82 % | **2/6** |
| **libre_test** | **règles / hybride** | **0,87** | **0,96** | 10 % | **6/6** |
| libre_test | TF-IDF + rég. logistique | 0,29 | 1,00 | 71 % | 6/6 (grâce aux règles médicales) |
| libre_test | TF-IDF sans règles médicales | 0,07 | 1,00 | 94 % | **0/6** |

Coût : **≈ 0,1 ms par phrase** pour les règles, aucun appel LLM.

**Matrice de confusion (hybride, libre_test)** :

| vrai \ prédit | nouveau_rdv | rdv_existant | info_generale | autre_humain | question fermée |
|---|---|---|---|---|---|
| nouveau_rdv | **6** | 0 | 0 | 0 | 1 |
| rdv_existant | 0 | **5** | 0 | 0 | 1 |
| info_generale | 0 | 0 | **5** | 1 | 1 |
| autre_humain | 0 | 0 | 0 | **11** | 0 |

La seule erreur de branche (« La CNAM rembourse l'IRM chez vous ? » → humain, à cause de « rembourse ») va dans le
sens prudent. **Aucune question médicale n'est mal orientée.**

## 5. RAG sur la FAQ (branche `info_generale`)

- **FAQ fictive** de 25 entrées (horaires, parking, adresse, CNAM, documents, résultats, paiement…), cohérente avec
  les réponses de la TTS.
- **Recherche** : TF-IDF sur les mots pleins (mots outils et verbes courants ignorés) + n-grammes de caractères
  (robuste aux fautes de transcription), similarité cosinus ; score mis à 0 si aucun mot plein n'est partagé.
- **Question sur un examen précis** (« faut-il être à jeun pour un scanner avec injection ? ») : réponse tirée du
  **catalogue** (durée, consigne), pas de la FAQ.
- **Score < 0,30** : « Je n'ai pas cette information », transfert humain. **Le système n'invente jamais de réponse.**

| Jeu | Top-1 |
|---|---|
| questions `info_generale` du WP1 | 55/55 |
| reformulations écrites à la main (dev) | 12/14 |
| `FAQ_TEST` (écrit avant réglage) | 7/10, puis **8/10** après correction d'un bug |

Le bug, trouvé grâce au test : les élisions restaient collées (« l'adresse » n'était jamais reconnu comme « adresse »).
Erreurs restantes : mot absent de la FAQ (« chèques », « stationner ») ; sujet hors FAQ partageant un mot
(« venir avec mon chien » → réponse sur les accompagnants).

## 6. Enseignements

- **Le test du WP1 est trop facile** : 100 % dès la première version des règles, mais 18 % sur des phrases nouvelles.
  Un jeu écrit à la main et tenu à l'écart est indispensable pour une mesure honnête.
- **Le classifieur appris sur les gabarits ne généralise pas** : il s'abstient sur la plupart des phrases nouvelles.
- **Un modèle statistique ne doit pas être le seul garde-fou de sécurité** : sans les règles médicales, le classifieur
  n'envoie **aucune** des 6 questions médicales vers un humain.

## 7. Limites et suite

- « Pardon, pouvez-vous répéter ? » déclenche aujourd'hui la question fermée ; il faudrait répéter le dernier message.
- Annotation du WP1 parfois discutable : « Je voudrais le compte rendu de mon examen » (`autre_humain`) et
  « Comment récupérer mon compte rendu ? » (`info_generale`) sont très proches.
- Pistes : indexer aussi le texte des réponses de la FAQ ; embeddings multilingues pour la recherche ; recherche de
  l'examen remplacée par le bot du WP4.

## 8. Fonction pour le pipeline

`qualifier_tour(texte)` est appelée après le STT. Elle renvoie la branche, l'action suivante
(`bot_examen_wp4`, `agent_virtuel_wp6`, `faq_rag`, `question_fermee`, `transfert_humain`) et, si besoin, la réponse à
lire par la TTS.

## 9. Reproduire

```powershell
# Depuis le dossier du projet : exécuter qualification.ipynb
#   -> qualification_results.csv
```
