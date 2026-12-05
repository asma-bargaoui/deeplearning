# WP2 — Parole (STT + TTS) : ce qui a été fait et pourquoi

> Notebooks : `stt.ipynb` (transcription), `tts.ipynb` (synthèse vocale), `compare_voices.ipynb` (WER par voix).
> Jeu audio principal : `sets/edge/` (voix neuronales edge-tts, 40 phrases du WP1).

## 1. Objectif du WP2

Le cahier des charges demande :
- **STT** avec **score de confiance** et **WER** ;
- **qualité audio mesurée avant transcription** : audio dégradé → confirmer, redemander, puis transférer ;
- **TTS** : réponse de l'agent en fichier audio, en français (arabe en option), **2 moteurs comparés**,
  écoute humaine (grille 1–5, ≥ 5 auditeurs, moyenne ≥ 3,5).

Position dans le pipeline :

```
audio patient → [qualité audio] → [STT + confiance] → décision → … WP3 à WP6 … → texte de l'agent → [TTS] → audio
```

## 2. Choix du jeu audio de test

Les mêmes 40 phrases du WP1 existent avec trois voix de synthèse et le même bruit ajouté. Comparaison faite avec
Whisper.cpp (`compare_voices.ipynb`) :

| Voix | Whisper tiny | Whisper small |
|---|---|---|
| espeak-ng | 84,4 % | 54,9 % |
| gTTS | 28,3 % | 7,9 % |
| **edge-tts** | 20,0 % | **4,7 %** |

La voix espeak-ng est trop robotique pour mesurer le STT de façon réaliste. Le jeu **edge-tts** (voix neuronales
Denise et Henri) est retenu pour la suite. Les données réelles du jeu « Synthetic Patient » (Hugging Face) n'ont pas
été retenues : anglais, consultations de médecine générale, fichiers audio absents (pointeurs Git LFS).

## 3. STT — `stt.ipynb`

Chaque tour de parole passe par trois étapes.

### 3.1 Qualité audio, **avant** la transcription

| Mesure | Méthode | Utilité |
|---|---|---|
| **SNR estimé** | puissance du bruit = moyenne des 10 % de trames les plus calmes (silences, pauses) ; puissance utile = puissance totale − bruit | même définition que le bruit ajouté au WP1 : comparable à la cible |
| saturation | part d'échantillons écrêtés (> 0,99) | micro trop proche, cri |
| niveau, durée | RMS en dBFS, durée en s | silence, appel coupé |

Classes : **bonne** (SNR ≥ 20 dB), **moyenne** (5–20 dB), **mauvaise** (< 5 dB, saturation, silence).
Un audio inexploitable très court n'est même pas transcrit (pas de calcul inutile).

**Vérification sur les 40 audios edge-tts** : SNR estimé à moins de 0,5 dB de la cible, **40/40 bien classés**.

| Qualité (cible) | SNR ajouté | SNR estimé | Classe obtenue |
|---|---|---|---|
| bonne (30) | aucun | 60 dB (plafond) | 30/30 bonne |
| dégradée (8) | 10 dB | 10,3–10,4 dB | 8/8 moyenne |
| très dégradée (2) | 0 dB | 0,5–0,7 dB | 2/2 mauvaise |

Les audios propres atteignent le plafond de 60 dB car la synthèse produit des silences parfaits ; avec un vrai micro,
le SNR sera plus bas et le seuil de 20 dB devra être vérifié sur des enregistrements réels.

### 3.2 Transcription et score de confiance

- **Moteur** : `faster-whisper` (modèle `small`, CPU, int8), langue forcée en français.
  Choisi plutôt que `pywhispercpp` car il fournit les **probabilités par mot** et par segment.
- **Confiance** = moyenne des probabilités des mots ; on garde aussi `avg_logprob` et `no_speech_prob` de Whisper.

### 3.3 Décision : continuer / confirmer / redemander / transférer

| Situation | Décision | Message lu au patient |
|---|---|---|
| audio bon et confiance ≥ 0,85 | **continuer** | — |
| audio moyen, ou confiance entre 0,70 et 0,85 | **confirmer** | « J'ai compris : « … ». Est-ce bien cela ? » |
| audio mauvais, pas de parole, ou confiance < 0,70 | **redemander** | « Je n'ai pas bien entendu. Pouvez-vous répéter ? » |
| 2ᵉ échec consécutif | **transférer** | « Je vous mets en relation avec un conseiller. » |

### 3.4 Résultats (edge-tts, Whisper `small`)

| Qualité | Audios | WER | Décisions (seuils 0,85 / 0,70) |
|---|---|---|---|
| bonne | 30 | 2,6 % | 29 continuer, 1 confirmer |
| dégradée (10 dB) | 8 | 4,8 % | 8 confirmer |
| très dégradée (0 dB) | 2 | 20,0 % | 2 redemander |
| **total** | **40** | **3,85 %** | 29 / 9 / 2 |

- WER de 3,85 %, meilleur que Whisper.cpp `small` sur le même jeu (4,7 %).
- **La confiance est utile** : corrélation confiance / WER = **−0,71**. Tous les audios de confiance < 0,85 contenaient
  des erreurs ; aucun audio correct n'est sous ce seuil.
- **Exemple important** : « J'ai un **pacemaker** » transcrit « J'ai un **pesse-mécœur** » (confiance 0,838). Avec un
  seuil à 0,80 le système aurait continué sur un mot de **sécurité** mal compris ; avec 0,85, il demande confirmation.
- **Qualité audio et confiance sont complémentaires** : les 2 audios très bruités ont une confiance de 0,81–0,83,
  plus haute que certains audios moyens (0,725). La confiance seule ne les aurait pas arrêtés ; le SNR, si.
- **Seuils calibrés** sur ces résultats : confiance haute 0,80 → **0,85** ; confiance basse 0,55 → **0,70**
  (la plus basse observée était 0,725 : l'ancien seuil ne se déclenchait jamais).

### 3.5 Latence

Environ **4,2 s par tour** (max 4,85 s) pour 4,4 s d'audio, sur CPU (hors chargement du modèle). C'est presque tout le
budget de 5 s par tour du cahier des charges : il faudra comparer `small` / `base` / `tiny` (WER, latence, taux de
confirmation), essayer `beam_size=1`, et charger le modèle une seule fois au démarrage de la démo.

## 4. TTS — `tts.ipynb`

### 4.1 Ce que fait le notebook

1. **20 réponses types de l'agent** (18 en français, 2 en arabe) couvrant tout l'appel : accueil, qualification,
   côté, rachis lombaire ou dorsal, injection, créneaux, consigne « à jeun », collecte, script de sécurité,
   transferts, messages du STT (confirmer, redemander).
2. **Préparation du texte lu** : « 8h30 » → « 8 heures 30 », sigles épelés (« IRM » → « I.R.M. », CNAM, SMS).
   Le texte affiché ne change pas.
3. **Deux moteurs** : **edge-tts** (voix neuronale Denise ; Reem pour l'arabe tunisien) et **gTTS** (Google).
4. **`synthetiser(texte)`** avec **cache disque** : un message déjà produit est relu sans appel réseau
   (3,9 s au premier appel, 0 s ensuite). Les messages fixes (accueil, « pouvez-vous répéter », transfert) sont
   la majorité des tours d'un appel.
5. **Intelligibilité automatique** : chaque audio produit est retranscrit par Whisper puis comparé au texte
   (WER aller-retour). C'est un complément objectif à l'écoute humaine, pas un remplacement.
6. **Test d'écoute en aveugle** : 10 phrases × 2 moteurs copiées dans `ecoute/E01.wav … E20.wav` dans un ordre aléatoire,
   clé de correspondance dans `ecoute/cle_ecoute.csv` (à ne pas montrer), grille `ecoute/grille_ecoute.csv`
   (intelligibilité et naturel, 1 à 5, 5 auditeurs), cellule d'analyse (moyenne, écart-type, cible ≥ 3,5).

### 4.2 Résultats (mesurés lors de l'essai du notebook)

| Moteur | Langue | Latence moyenne | WER aller-retour |
|---|---|---|---|
| **edge-tts** | français | 3,0 s | **1,7 %** |
| gTTS | français | **1,3 s** | 4,8 % |
| edge-tts | arabe | 5,0 s | 7,1 % |
| gTTS | arabe | 0,5 s | 21 % |

- **edge-tts est plus intelligible** : Whisper a mal compris gTTS sur « médecin » (« mai de saint ») et « IRM » (« UIRM »).
- **gTTS est 2 à 3 fois plus rapide.**
- Budget de latence : edge-tts (3 s) + STT (4,2 s) dépasse 5 s. Le **cache** des messages fixes (0 s) et un modèle
  Whisper plus léger sont les deux leviers.
- **Écoute humaine : à réaliser** (≥ 5 auditeurs remplissent la grille, puis relancer la dernière cellule).

## 5. Problèmes rencontrés et corrections

- **Mémoire insuffisante** (≈ 400 Mo libres) : le téléchargement du modèle Whisper échouait ; résolu en libérant de la
  mémoire et en désactivant le client de téléchargement « xet » (`HF_HUB_DISABLE_XET=1`).
- **Incompatibilité PyAV 19 / faster-whisper** : le décodage des fichiers non WAV (mp3 de la TTS, webm du micro)
  échouait. Les deux notebooks utilisent leur propre fonction `decoder_audio()` basée directement sur PyAV.

## 6. Limites et suite

- Voix de synthèse uniquement → enregistrer 5 à 10 phrases avec de vraies voix (`sets/micro/`) pour vérifier les seuils
  SNR et confiance.
- Seulement 2 audios très dégradés : les chiffres de ce groupe sont fragiles.
- Comparer les tailles de modèle Whisper pour tenir < 5 s par tour.
- Réaliser le test d'écoute (≥ 5 auditeurs).

## 7. Reproduire

```powershell
# STT : depuis le dossier du projet, exécuter stt.ipynb (MODELE = "small")
#   -> stt_results_edge_small.csv
# TTS : exécuter tts.ipynb (connexion Internet requise)
#   -> tts_out/, tts_results.csv, ecoute/
```
