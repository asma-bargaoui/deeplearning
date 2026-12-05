"""WP2 — STT : qualité audio, transcription, confiance, décision.

Module généré à partir de stt.ipynb (mêmes fonctions, sans les cellules d'évaluation).
Les explications détaillées et les mesures sont dans le notebook.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent      # dossier du projet (projet3_wp1)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import os

import csv

import re

import time

import unicodedata

import wave

from collections import Counter, defaultdict

from dataclasses import dataclass, asdict

from pathlib import Path

import numpy as np



SR = 16000

SEP = ';'

SNR_BON = 20.0

SNR_MAUVAIS = 5.0

CONF_HAUTE = 0.8

CONF_BASSE = 0.55

NO_SPEECH_MAX = 0.6

MAX_ESSAIS = 2

def charger_audio(chemin):
    """Retourne un signal float32 mono à 16 kHz dans [-1, 1]."""
    chemin = Path(chemin)
    if chemin.suffix.lower() == '.wav':
        with wave.open(str(chemin), 'rb') as w:
            sr, nch, sw = (w.getframerate(), w.getnchannels(), w.getsampwidth())
            brut = w.readframes(w.getnframes())
        if sw == 2:
            x = np.frombuffer(brut, dtype=np.int16).astype(np.float32) / 32768.0
            if nch > 1:
                x = x.reshape(-1, nch).mean(axis=1)
            if sr != SR:
                n = int(round(len(x) * SR / sr))
                x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
            return x
    from faster_whisper.audio import decode_audio
    return decode_audio(str(chemin), sampling_rate=SR)

@dataclass
class Qualite:
    snr_db: float
    saturation: float
    niveau_dbfs: float
    duree_s: float
    classe: str
    raison: str

def estimer_snr(x, trame=400, pas=160):
    """SNR global estimé sans référence propre.

    Le bruit est supposé stationnaire : sa puissance est estimée sur les trames les plus calmes
    (10 % les moins énergétiques : silences et pauses). La puissance du signal utile est la
    puissance totale moins celle du bruit. Même définition que le bruit ajouté au WP1.
    """
    if len(x) < trame:
        return 0.0
    idx = np.arange(0, len(x) - trame, pas)
    energies = np.array([np.mean(x[i:i + trame] ** 2) for i in idx])
    p_bruit = np.mean(np.sort(energies)[:max(1, len(energies) // 10)])
    p_total = np.mean(x ** 2)
    p_signal = max(p_total - p_bruit, 1e-12)
    return float(np.clip(10 * np.log10(p_signal / max(p_bruit, 1e-12)), -10, 60))

def mesurer_qualite(x):
    duree = len(x) / SR
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    niveau = 20 * np.log10(max(rms, 1e-09))
    saturation = float(np.mean(np.abs(x) > 0.99)) if len(x) else 0.0
    snr = estimer_snr(x)
    if duree < 0.5 or niveau < -50:
        classe, raison = ('mauvaise', 'silence ou audio trop court')
    elif saturation > 0.01:
        classe, raison = ('mauvaise', 'signal saturé')
    elif snr < SNR_MAUVAIS:
        classe, raison = ('mauvaise', f'bruit très fort (SNR {snr:.1f} dB)')
    elif snr < SNR_BON:
        classe, raison = ('moyenne', f'bruit présent (SNR {snr:.1f} dB)')
    else:
        classe, raison = ('bonne', '')
    return Qualite(round(snr, 1), round(saturation, 4), round(niveau, 1), round(duree, 2), classe, raison)

_modeles = {}

def modele(taille='small'):
    if taille not in _modeles:
        from faster_whisper import WhisperModel
        _modeles[taille] = WhisperModel(taille, device='cpu', compute_type='int8')
    return _modeles[taille]

@dataclass
class Transcription:
    texte: str
    confiance: float
    avg_logprob: float
    no_speech_prob: float
    secondes: float

def transcrire(x, taille='small'):
    t0 = time.perf_counter()
    segments, _ = modele(taille).transcribe(x, language='fr', beam_size=5, word_timestamps=True, condition_on_previous_text=False)
    segments = list(segments)
    mots = [w for s in segments for w in s.words or []]
    texte = ' '.join((s.text.strip() for s in segments)).strip()
    conf = float(np.mean([w.probability for w in mots])) if mots else 0.0
    logp = float(np.mean([s.avg_logprob for s in segments])) if segments else -10.0
    nsp = float(np.max([s.no_speech_prob for s in segments])) if segments else 1.0
    return Transcription(texte, round(conf, 3), round(logp, 3), round(nsp, 3), round(time.perf_counter() - t0, 2))

MESSAGES = {'confirmer': "J'ai compris : « {texte} ». Est-ce bien cela ?", 'redemander': "Je n'ai pas bien entendu. Pouvez-vous répéter, s'il vous plaît ?", 'transferer': 'Je vous mets en relation avec un conseiller.'}

def decider(q, t, echecs_precedents=0):
    """Politique « dégradé -> confirmer, redemander, puis transférer ».

    echecs_precedents : nombre de tours consécutifs déjà ratés (redemandés) pour ce patient.
    Retourne (decision, raison).
    """
    if q.classe == 'mauvaise' or t is None or (not t.texte) or (t.no_speech_prob > NO_SPEECH_MAX) or (t.confiance < CONF_BASSE):
        raison = q.raison or ('aucune parole détectée' if t is None or not t.texte else f'confiance STT faible ({t.confiance:.2f})')
        if echecs_precedents + 1 >= MAX_ESSAIS:
            return ('transferer', f'audio inexploitable après {MAX_ESSAIS} essais : {raison}')
        return ('redemander', raison)
    if q.classe == 'moyenne' or t.confiance < CONF_HAUTE:
        return ('confirmer', q.raison or f'confiance STT moyenne ({t.confiance:.2f})')
    return ('continuer', '')

def traiter_tour(chemin_ou_signal, echecs_precedents=0, taille='small'):
    """Point d'entrée pour le pipeline : un tour audio -> dict (qualité, transcription, décision)."""
    x = charger_audio(chemin_ou_signal) if isinstance(chemin_ou_signal, (str, Path)) else chemin_ou_signal
    q = mesurer_qualite(x)
    t = None if q.classe == 'mauvaise' and q.duree_s < 0.5 else transcrire(x, taille)
    decision, raison = decider(q, t, echecs_precedents)
    message = MESSAGES.get(decision, '').format(texte=t.texte if t else '')
    return {'qualite': asdict(q), 'transcription': asdict(t) if t else None, 'decision': decision, 'raison': raison, 'message': message}
