# Projet 3 - WP1 : données simulées (centre d'appel d'imagerie médicale)

**Toutes les données sont fictives** : aucun patient, aucun dossier, aucune donnée de santé réelle (loi organique n° 2004-63).
Générées avec une graine fixe (`SEED = 2026`) : `python generate_wp1.py` reproduit exactement le même jeu.

## Contenu

| Fichier | Description |
|---|---|
| `catalogue_examens.csv/.json` | 180 examens fictifs : modalité, région, latéralité, mots-clés, formes orales, confusions fréquentes, durée, consigne logistique |
| `phrases_annotees.csv/.json` | 254 phrases patient en français, annotées (voir ci-dessous) |
| `audios_reference.csv` | 40 audios + transcription de référence (pour le WER) |
| `audio/` | WAV 16 kHz mono, un fichier par phrase |

## Annotation des phrases

- `intention` : `nouveau_rdv`, `rdv_existant`, `info_generale`, `autre_humain` (les 4 branches du cahier des charges)
- `action_attendue` : `qualifier_examen`, `agent_virtuel_agenda`, `faq_rag`, `transfert_humain`, ou `clarification` (phrase ambiguë)
- `id_examen`, `modalite`, `region`, `lateralite` (`gauche`/`droite`/`bilaterale`/`non_precisee`/`na`)
- `ambigue` + `candidats` : formulations qui correspondent à plusieurs examens (ex. « une IRM du dos », « un examen du genou »)
- `frustration` : 1 si le patient exprime de la frustration envers le système ou l'attente (cible du détecteur WP5)
- `type_formulation` : `standard`, `familiere` (« une radio », « une écho »), `synonyme`, `ambigue`, `vague_region`, `vague_modalite`
- `split` : `train` / `val` / `test` (stratifié sur intention x frustration)

Sans mention d'injection, l'examen est associé à la version **sans injection** ; l'agent doit le confirmer.
Les questions de sécurité pré-examen (grossesse, pacemaker, allergie) et de gravité sont classées `autre_humain` :
le système ne les évalue jamais.

## Statistiques

- Examens par modalité : {'Radiographie': 32, 'Échographie': 31, 'Scanner': 46, 'IRM': 55, 'Mammographie': 4, 'Densitométrie': 2, 'Médecine nucléaire': 4, 'Radiologie spécialisée': 6}
- Phrases par intention : {'autre_humain': 41, 'nouveau_rdv': 110, 'rdv_existant': 47, 'info_generale': 56}
- Phrases avec frustration : 77 / 254 ; phrases ambiguës : 23
- Split : {'train': 177, 'val': 38, 'test': 39}
- Audios par qualité : {'bonne': 30, 'dégradée': 8, 'très_dégradée': 2} (dégradée = SNR cible 10 dB, très dégradée = 0 dB, bruit blanc + ronflement 50 Hz)

## Limites

- Les voix sont synthétiques (espeak-ng, gTTS et edge-tts) ; les résultats WER dépendent donc des voix et des phrases de synthèse utilisées.
- Les phrases sont générées par gabarits : le vocabulaire est moins varié que dans des conversations naturelles.

## Installation

Depuis le dossier du projet, installer les dépendances Python :

```powershell
python -m pip install numpy espeakng-loader pywhispercpp gTTS edge-tts
```

`ffmpeg` est un programme système, à installer séparément. Sous Windows :

```powershell
winget install --id Gyan.FFmpeg --exact
```

Dans Google Colab :

```python
!apt-get update && apt-get install -y ffmpeg
```

Vérifier sa disponibilité avec `ffmpeg -version`. gTTS et edge-tts ont besoin d'une connexion Internet ;
Whisper.cpp télécharge ses modèles au premier lancement.

## Ordre d'exécution

Exécuter les commandes depuis ce dossier afin que `Path.cwd()` désigne le dossier du projet.

1. Générer les données WP1 de base :

   ```powershell
   python generate_wp1.py
   ```

2. Exécuter `make_voice_sets.ipynb`. Le notebook lit `audios_reference.csv` et écrit les jeux audio
   synthétiques gTTS et edge-tts dans `sets/gtts/` et `sets/edge/`.
3. Exécuter `compare_voices.ipynb`. Le notebook lit les audios espeak-ng et les jeux gTTS/edge-tts,
   puis écrit `voice_results.csv`, `voice_comparison.csv` et `voice_comparison.md`.

Les notebooks réinstallent leurs dépendances Python dans leur première cellule ; les commandes ci-dessus
permettent aussi de préparer l'environnement avant de les ouvrir.
