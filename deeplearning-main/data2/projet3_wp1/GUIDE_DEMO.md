# Guide pour le jour du test (antisèche)

## 0. La phrase à retenir

> Le patient parle → on vérifie la **qualité audio** → **Whisper** transcrit avec un score de confiance → on vérifie la
> **frustration** et les **questions médicales** → on **qualifie** l'appel (4 branches) → le **bot** trouve l'examen →
> l'**agent** collecte les infos et réserve dans l'**agenda** → la réponse est lue par la **TTS** → tout est
> **journalisé anonymement**. À tout moment : **transfert humain** si besoin. Le système ne juge **jamais** un contenu médical.

```
audio ─► WP2 qualité+STT ─► WP5 frustration ─► WP3 règles médicales ─► WP3 qualification ─► WP4 bot ─► WP6 agent ─► WP2 TTS ─► audio
                                     └──────────────── WP7 : transfert possible à chaque étape + journal anonymisé ───────────────┘
```

**Organisation des fichiers**
- `*.ipynb` = un notebook par WP (explications + évaluation) → c'est ce que le prof testera WP par WP.
- `agent_irm/*.py` = les mêmes fonctions en modules, pour que le pipeline complet puisse les importer
  (un notebook ne peut pas en importer un autre). `pipeline.py` enchaîne tout.
- `app.py` = la démo en direct (micro).

**Avant le test (à faire une fois, avec Internet)**
```powershell
cd data2\projet3_wp1
python -m pip install -r requirements.txt
python app.py        # préchauffe Whisper + met les phrases de l'agent en cache, puis ouvrir http://127.0.0.1:7860
```
Fermer Opera / les applis lourdes avant : il faut ≈ 2 Go de RAM libre (Whisper + modèle d'embeddings).
Sans clé `ANTHROPIC_API_KEY`, l'agent marche en **mode règles** (même JSON) — le dire au prof.

---

## WP1 — Données simulées · `generate_wp1.ipynb`

| | |
|---|---|
| **Entrée** | rien (tout est inventé, graine fixe 2026) |
| **Ce que fait le code** | combine modalités × régions → 180 examens ; gabarits de phrases → 254 phrases annotées ; espeak-ng + bruit → 40 audios |
| **Sortie** | `catalogue_examens.csv` (formes orales, confusions), `phrases_annotees.csv` (intention, examen, frustration, split), `audio/` + `audios_reference.csv` |
| **À montrer** | ouvrir les deux CSV dans Excel ; une ligne avec `ambigue=1` (« une IRM du dos ») et ses candidats |

Questions probables : *pourquoi des données simulées ?* → données de santé, loi 2004-63. *Limite ?* → gabarits = peu
variés, d'où les jeux écrits à la main dans les WP suivants.

## WP2 — Parole · `stt.ipynb`, `tts.ipynb` (module `agent_irm/stt.py`, `tts.py`)

| | STT | TTS |
|---|---|---|
| **Entrée** | un fichier audio (wav, mp3, micro) | le texte de la réponse de l'agent |
| **Code** | 1) SNR estimé sur les trames calmes → bonne/moyenne/mauvaise ; 2) faster-whisper `small` → texte + confiance (proba moyenne des mots) ; 3) décision | « 8h30 » → « 8 heures 30 », sigles épelés ; edge-tts (Denise) ou gTTS ; cache disque |
| **Sortie** | `continuer` / `confirmer` (« J'ai compris… ? ») / `redemander` / `transferer` (2ᵉ échec) | un fichier `.wav` |

Chiffres : **WER 3,85 %** (edge, Whisper small) ; confiance corrélée au WER (−0,71) ; exemple **« pacemaker » →
« pesse-mécœur »** (confiance 0,84 < 0,85 → confirmation) ; latence STT ≈ 3,2 s par tour.
Réglage ajouté dans le pipeline : une réponse courte attendue (« oui », « le deuxième ») est acceptée dès 0,30 de
confiance, car Whisper donne une proba faible aux mots isolés (« Oui » → 0,47).

## WP3 — Qualification · `qualification.ipynb` (module `qualification.py`)

| | |
|---|---|
| **Entrée** | la phrase transcrite |
| **Code** | normalisation → **règles médicales prioritaires** (→ humain) → règles pondérées (points par branche) → si doute : **question fermée** ; FAQ : TF-IDF + cosinus |
| **Sortie** | branche (`nouveau_rdv` / `rdv_existant` / `info_generale` / `autre_humain`) + action ; pour une info, la réponse FAQ |

Chiffres : 87 % sur un jeu **écrit à la main et jamais utilisé pour régler** (contre 18 % avant réglage) ; **6/6
questions médicales** vers un humain ; 0,1 ms par phrase, sans LLM. Sans les règles médicales, le classifieur appris
en envoie **0/6** vers un humain → *un modèle statistique ne doit pas être le seul garde-fou*.

## WP4 — Bot examen · `bot_examen.ipynb` (module `bot.py`)

| | |
|---|---|
| **Entrée** | la phrase (« Il me faut une IRM du dos ») |
| **Code** | forme canonique (écho→échographie, cérébrale→cerveau) → **filtre A** modalité → **filtre B** RapidFuzz mot à mot sur 223 formes orales → égalité = **clarification** ; paire confondable proche = confiance baissée → **LLM** avec les candidats seulement → **faisabilité** (côté, injection, examen réalisé sur place ?) |
| **Sortie** | examen accepté (`EX_116`, IRM du rachis lombaire) **ou** question de clarification avec les candidats |

Chiffres : top-1 **100 %** jeu test libre, **87 %** avec 5 % de fautes (vs 72 % sans flou) ; toutes les ambiguïtés
→ question. 3 bugs trouvés par l'évaluation : « côté » = « côtes » sans accents, « IRM du bassin » vs « petit bassin »,
urographie classée en radiologie spécialisée.

## WP5 — Frustration · `frustration.ipynb` (module `frustration.py`, poids `frustration_modele/mlp.pt`)

| | |
|---|---|
| **Entrée** | la phrase de chaque tour |
| **Code** | lexique pondéré ; embeddings MiniLM multilingue (figés) → **MLP PyTorch 384→64→1** entraîné par nous ; max sur la phrase et ses propositions ; seuil choisi sur le dev (0,85) ; moyenne glissante sur l'appel |
| **Sortie** | probabilité, score lexical, alerte → transfert |

Chiffres : F1 **1,00** WP1 test, **1,00** transcriptions Whisper, **0,78** jeu libre (sous la cible : phrases neutres
au ton négatif, ex. « je voudrais annuler, je suis malade »). D'où, dans le pipeline : le MLP doit être **confirmé par
au moins un mot du lexique** (sinon score divisé par 2). Dire honnêtement que le test libre a été mesuré une seule fois.

## WP6 — Agent virtuel · `agent_virtuel.ipynb` (modules `agent.py`, `agenda.py`)

| | |
|---|---|
| **Entrée** | l'examen retenu par le bot (ou la demande « rdv existant »), puis chaque réponse du patient |
| **Code** | **un appel LLM par tour → JSON** (entités, sentiment, examen, réponse) fusionné avec des règles ; examen du LLM **revalidé par le gazetteer** ; le **code** pilote les étapes : côté → injection → **script de sécurité fixe** → identité → préférence → 3 créneaux → récapitulatif → réservation SQLite |
| **Sortie** | la phrase de l'agent + l'étape ; à la fin `RDV-xxxx` dans `agenda.db` (ou transfert) |

Points clés : le LLM **ne peut ni inventer un créneau ni répondre à une question de sécurité** ; à la sécurité, **seul
un « non » clair** permet de continuer (« je crois que j'ai une broche » → humain) ; rendez-vous existant : recherche
par numéro ou nom + date de naissance, puis annuler / déplacer / confirmer. 8/8 scénarios avec l'issue attendue.

## WP7 — Escalade et journaux · `escalade_journaux.ipynb` (module `escalade.py`)

| | |
|---|---|
| **Entrée** | l'état de l'appel à chaque tour |
| **Code** | 12 raisons codées (demande, médical, sécurité, audio, frustration, ambiguïté…) ; **fiche de transfert** pour le conseiller ; masquage (noms, dates, téléphones, e-mails) **avant** écriture |
| **Sortie** | `journaux/appel_<date>_<id>.jsonl` : un enregistrement par tour (texte masqué, décision de chaque module, latences) + résumé |

À montrer : la cellule « Données personnelles trouvées dans le journal : aucune ✅ » et une fiche de transfert.

## Démo bout en bout · `demo_appel.ipynb` ou `python app.py`

- **Notebook** : 11 fichiers audio d'un patient (dont un bruité) → IRM du dos → lombaires → … → `RDV-1004`.
  Montre la confirmation STT sur l'audio bruité, la clarification, la sécurité. Latence médiane **3,2 s / tour**.
- **App Gradio** : parler au micro (un tour = un enregistrement) ou taper au clavier ; le panneau de droite montre
  la décision de chaque module. Phrases qui marchent bien :
  1. « Je voudrais une IRM du genou » → « le droit » → « sans injection » → « non » → « Sami Ben Ali » → « 12 mars 1980 » → « 22 111 333 » → « le matin » → « le premier » → « oui »
  2. « J'ai un pacemaker, je peux faire une IRM ? » → transfert (médical)
  3. « Vous êtes ouverts le samedi ? » → réponse FAQ
  4. « Je voudrais annuler mon rendez-vous 1002 » → « oui »
  5. « Ça fait trois fois que je répète, vous ne comprenez rien ! » → transfert (frustration)

## Si quelque chose casse le jour J

| Problème | Solution |
|---|---|
| pas d'Internet | TTS : les phrases fixes sont en cache ; sinon tester en mode texte (zone de saisie) |
| `MemoryError` / Whisper lent | fermer les applis ; dans PowerShell : `$env:MODELE_STT="base"` puis `python app.py` |
| micro qui ne marche pas | utiliser « upload » avec un fichier de `demo_audio/`, ou taper le texte |
| agenda dans un état bizarre | supprimer `agenda.db` (il est recréé automatiquement) |
