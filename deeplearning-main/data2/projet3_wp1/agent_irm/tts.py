"""WP2 — TTS : réponse de l'agent en fichier audio (edge-tts / gTTS, cache).

Module généré à partir de tts.ipynb (mêmes fonctions, sans les cellules d'évaluation).
Les explications détaillées et les mesures sont dans le notebook.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent      # dossier du projet (projet3_wp1)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import asyncio

import concurrent.futures

import csv

import hashlib

import os

import random

import re

import shutil

import time

import unicodedata

import wave

from collections import defaultdict

from pathlib import Path

import numpy as np

from IPython.display import Audio, display



SEP = ';'

SR_SORTIE = 24000

SORTIE = HERE / 'tts_out'

CACHE = HERE / 'tts_cache'

ECOUTE = HERE / 'ecoute'

MOTEURS = {'edge': {'fr': 'fr-FR-DeniseNeural', 'ar': 'ar-TN-ReemNeural'}, 'gtts': {'fr': 'fr', 'ar': 'ar'}}

OPTION_ARABE = True

VERIF_WHISPER = True

MODELE_WHISPER = 'small'

N_AUDITEURS = 5

SEED = 2026

PRONON = {'IRM': 'I.R.M.', 'CNAM': 'C.N.A.M.', 'SMS': 'S.M.S.', 'TEP': 'T.E.P.', 'TOGD': 'T.O.G.D.'}

def preparer_texte(texte, langue='fr'):
    if langue != 'fr':
        return texte
    texte = re.sub('\\b(\\d{1,2})\\s?h\\s?(\\d{2})\\b', '\\1 heures \\2', texte)
    texte = re.sub('\\b(\\d{1,2})\\s?h\\b', '\\1 heures', texte)
    texte = re.sub('\\b1 heures\\b', '1 heure', texte)
    for k, v in PRONON.items():
        texte = re.sub(f'\\b{k}\\b', v, texte)
    return texte.replace('..', '.')

def decoder_audio(chemin, sr):
    """Décode un fichier audio (mp3, wav, webm du micro...) en float32 mono à `sr` Hz, directement avec PyAV."""
    import av
    res = av.audio.resampler.AudioResampler(format='s16', layout='mono', rate=sr)
    morceaux = []
    with av.open(str(chemin)) as conteneur:
        for trame in conteneur.decode(audio=0):
            morceaux += [f.to_ndarray().reshape(-1) for f in res.resample(trame)]
        morceaux += [f.to_ndarray().reshape(-1) for f in res.resample(None)]
    return np.concatenate(morceaux).astype(np.float32) / 32768 if morceaux else np.zeros(0, np.float32)

def _mp3_vers_wav(mp3, wav, sr=SR_SORTIE):
    x = decoder_audio(mp3, sr)
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return len(x) / sr

def _edge(texte, voix, mp3):
    import edge_tts
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        ex.submit(lambda: asyncio.run(edge_tts.Communicate(texte, voix).save(str(mp3)))).result()

def _gtts(texte, langue, mp3):
    from gtts import gTTS
    gTTS(texte, lang=langue).save(str(mp3))

def synth_brut(texte, moteur, langue, wav, essais=3):
    """Synthétise `texte` dans `wav`. Retourne (durée audio en s, latence en s)."""
    voix = MOTEURS[moteur][langue]
    lu = preparer_texte(texte, langue)
    wav = Path(wav)
    wav.parent.mkdir(parents=True, exist_ok=True)
    mp3 = wav.with_suffix('.tmp.mp3')
    for essai in range(essais):
        try:
            t0 = time.perf_counter()
            (_edge if moteur == 'edge' else _gtts)(lu, voix, mp3)
            latence = time.perf_counter() - t0
            duree = _mp3_vers_wav(mp3, wav)
            mp3.unlink()
            return (round(duree, 2), round(latence, 2))
        except Exception as e:
            print(f'  {moteur} : nouvel essai {essai + 1} ({e})')
            time.sleep(2 * (essai + 1))
    raise RuntimeError(f'{moteur} indisponible')

def synthetiser(texte, moteur='edge', langue='fr'):
    """Texte de l'agent -> chemin du fichier WAV de réponse (avec cache). Retourne (chemin, latence_s, depuis_cache)."""
    cle = hashlib.sha1(f'{moteur}|{MOTEURS[moteur][langue]}|{texte}'.encode('utf-8')).hexdigest()[:16]
    wav = CACHE / moteur / f'{cle}.wav'
    if wav.is_file():
        return (wav, 0.0, True)
    t0 = time.perf_counter()
    synth_brut(texte, moteur, langue, wav)
    return (wav, round(time.perf_counter() - t0, 2), False)
