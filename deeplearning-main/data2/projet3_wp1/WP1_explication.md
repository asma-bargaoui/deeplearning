# WP1 — Données simulées : ce qui a été fait et pourquoi

> Toutes les données sont **fictives** (aucun patient réel, loi organique n° 2004-63).
> Le jeu est entièrement **reproductible** : `python generate_wp1.py` (graine fixe `SEED = 2026`).

## 1. Objectif du WP1

Le cahier des charges demande : un catalogue fictif d'environ 180 examens (modalité, région, latéralité,
mots-clés), les confusions fréquentes, **≥ 200 phrases patient annotées** et **≥ 20 audios**.
Ces données servent de base à tous les autres lots :

| Donnée produite | Utilisée par |
|---|---|
| Catalogue + formes orales | WP4 (gazetteer, recherche floue), WP6 (revalidation de l'examen) |
| Confusions fréquentes | WP4 (score de confiance déclassé si paire confondable) |
| Phrases annotées (intention) | WP3 (qualification 4 branches) |
| Phrases annotées (examen, latéralité, ambiguïté) | WP4 (top-1 accuracy, clarification) |
| Phrases annotées (frustration) | WP5 (entraînement et test du détecteur) |
| Audios + transcription de référence | WP2 (WER, mesure de la qualité audio) |

## 2. Catalogue d'examens — 180 examens

**Fichiers :** `catalogue_examens.csv` (séparateur `;`, ouvrable dans Excel) et `catalogue_examens.json`.

**Construction.** Pour chaque modalité (radiographie, échographie, scanner, IRM), une liste de régions
anatomiques est combinée avec la modalité. Pour le scanner et l'IRM, chaque examen existe aussi en version
**avec injection** (produit de contraste). On ajoute 27 examens spéciaux (angioscanner, mammographies,
ostéodensitométrie, scintigraphies, TEP-scanner, radiologie spécialisée).

| Modalité    | Nb| Modalité               | Nb|
|-------------|---|------------------------|---|
| IRM         | 55| Radiologie spécialisée | 6 |
| Scanner     | 46| Mammographie           | 4 |
| Radiographie| 32| Médecine nucléaire     | 4 |
| Échographie | 31| Densitométrie          | 2 |

**Champs de chaque examen :**

| Champ | Exemple | Rôle |
|---|---|---|
| `id_examen` | `EX_001` | identifiant unique |
| `nom_examen` | Radiographie du thorax | nom officiel |
| `modalite`, `region` | Radiographie, thorax | filtre A (modalité) puis filtre B (examen) du WP4 |
| `lateralite_applicable` | oui / non | l'agent doit-il demander le côté ? |
| `avec_injection` | oui / non | distingue les paires « avec / sans injection » |
| `mots_cles` | radio, poumons, thorax… | recherche rapide |
| `formes_orales` | « une radio des poumons », « une radio de la poitrine »… | ce que le patient dit réellement → **gazetteer** |
| `confusions_frequentes` | `EX_064`, `EX_154` | examens souvent confondus |
| `duree_min`, `consigne_logistique` | 10 min, « à jeun » | information non médicale donnée au patient |

**Formes orales.** Chaque examen est décliné en formulation standard (« une radiographie du genou »),
familière (« une radio », « une écho », « un scan ») et synonyme (« du ventre » pour « de l'abdomen »,
« du bas du dos » pour « du rachis lombaire »). C'est ce qui permet au bot de reconnaître le langage courant.

**Confusions fréquentes** (jusqu'à 6 par examen), générées par trois règles :
1. même région, autre modalité (radio du genou ↔ IRM du genou) ;
2. segments voisins du rachis (cervical ↔ dorsal ↔ lombaire ↔ entier) ;
3. examen « jumeau » avec / sans injection.

**Consignes logistiques** (règles simples, non médicales) : injection → « à jeun » ; échographie
abdominale / foie / reins → « à jeun » ; échographie pelvienne / vessie / prostate → « vessie pleine ».

## 3. Phrases patient annotées — 254 phrases

**Fichiers :** `phrases_annotees.csv` / `.json`.

**Construction par gabarits.** Des modèles de phrases (« Mon médecin m'a prescrit {ex}. Quand puis-je venir ? »)
sont remplis avec les formes orales du catalogue, un jour, un côté. Les doublons exacts sont supprimés pour
qu'une même phrase ne puisse pas se trouver à la fois en apprentissage et en test.

| Intention (4 branches) | Nb | Contenu |
|---|---|---|
| `nouveau_rdv` | 110 | 90 examens précis (90 examens différents) + 12 « région seule » + 8 « modalité seule » |
| `rdv_existant` | 47 | déplacer, annuler, confirmer, retard, convocation perdue |
| `info_generale` | 56 | horaires, parking, CNAM, documents, tarifs, préparation d'un examen (→ RAG sur FAQ) |
| `autre_humain` | 41 | gravité, résultats, sécurité pré-examen, demande d'humain, réclamation, hors sujet |

**Annotations :**

| Colonne | Valeurs | Sert à |
|---|---|---|
| `intention` | les 4 branches | WP3 |
| `action_attendue` | `qualifier_examen`, `agent_virtuel_agenda`, `faq_rag`, `transfert_humain`, `clarification` | évaluation du pipeline |
| `id_examen`, `modalite`, `region`, `lateralite` | `EX_…`, gauche / droite / bilatérale / non précisée / na | WP4 (top-1 accuracy) |
| `ambigue`, `candidats` | 0/1 + liste d'examens possibles | WP4 : demander une précision au lieu de deviner |
| `frustration` | 0/1 (77 / 254 = 30 %) | WP5 |
| `type_formulation` | standard, familière, synonyme, ambiguë, vague_region, vague_modalite | analyse des erreurs par type |
| `sous_type` | gravite, securite_pre_examen, demande_humain… | raison du transfert humain |
| `split` | train 177 / val 38 / test 39 | stratifié sur intention × frustration |

**Choix importants :**
- **Principe directeur respecté dans les données** : toute question sur la gravité, l'urgence, la pertinence
  d'un examen, les résultats ou la sécurité pré-examen (grossesse, pacemaker, allergie, prothèse) est
  annotée `autre_humain` → transfert. Le système ne doit jamais y répondre.
- **Ambiguïté** : « une IRM du dos » correspond à plusieurs examens (rachis dorsal, lombaire, entier).
  Ces phrases sont annotées `ambigue = 1` avec leurs candidats : la bonne réponse est une **clarification**.
- **Injection** : sans mention explicite, la phrase est associée à la version sans injection ; l'agent
  doit le confirmer.
- **Frustration** : vise la frustration **envers le système ou l'attente** (« ça fait trois fois que je
  répète »). Deux contre-exemples polis (« Pardon, pouvez-vous répéter ? ») sont annotés 0 pour éviter
  les faux déclenchements.

## 4. Audios — 40 phrases, 3 voix

Les 40 phrases sont tirées de façon équilibrée : 14 nouveau RDV, 8 RDV existant, 8 info générale,
10 autre → humain (dont 6 frustrées). Chaque audio : WAV 16 kHz mono + transcription de référence
(`audios_reference.csv`) pour calculer le WER.

**Qualité contrôlée** pour tester la règle « audio dégradé → confirmer, redemander, puis transférer » du WP2 :

| Qualité | Nb | Bruit ajouté |
|---|---|---|
| bonne | 30 | aucun |
| dégradée | 8 | SNR 10 dB (bruit blanc + ronflement 50 Hz) |
| très dégradée | 2 | SNR 0 dB |

**Trois voix de synthèse** sur exactement les mêmes phrases et le même bruit :
- `audio/` : espeak-ng (voix robotique, générée par `generate_wp1.py`) ;
- `sets/gtts/` : gTTS (Google) ;
- `sets/edge/` : edge-tts (voix neuronales Microsoft Denise et Henri) — **jeu retenu pour la suite**.

**Comparaison Whisper (WER global sur les 40 audios)** — `compare_voices.ipynb`, `voice_comparison.md` :

| Voix | Whisper tiny | Whisper small |
|---|---|---|
| espeak-ng | 84,4 % | 54,9 % |
| gTTS | 28,3 % | 7,9 % |
| **edge-tts** | 20,0 % | **4,7 %** |

**Conclusion :** la voix espeak-ng est trop robotique pour un test réaliste ; les voix neuronales donnent
un WER faible. Le jeu **edge-tts** est donc utilisé comme jeu audio principal pour le WP2 et la démonstration.
Le modèle `small` est nettement meilleur que `tiny`. Le bruit dégrade fortement la transcription
(edge / small : 3,1 % propre → 7,1 % à 10 dB → 20 % à 0 dB), ce qui justifie de mesurer la qualité
audio **avant** la transcription.

## 5. Limites et améliorations prévues

- **Gabarits** : vocabulaire moins varié qu'une vraie conversation (pas d'hésitations, de dialecte).
  → ajouter 20 à 30 phrases écrites à la main pour le test.
- **Frustration** : générée par 7 préfixes et 5 suffixes, présents aussi bien en train qu'en test ;
  un modèle peut les mémoriser. → jeu de test de frustration écrit à la main, sans ces gabarits.
- **Petits effectifs** : 39 phrases de test, seulement 2 audios très dégradés.
- **Voix synthétiques uniquement** → enregistrer quelques phrases avec des voix réelles (membres du binôme).

## 6. Reproduire

```powershell
python generate_wp1.py          # catalogue, phrases, audios espeak-ng
python make_voice_sets.py       # jeux gTTS et edge-tts (internet requis)
# puis compare_voices.ipynb     # WER Whisper par voix
```
