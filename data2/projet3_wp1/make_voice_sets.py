#!/usr/bin/env python3
"""Re-synthétise les MÊMES phrases que audios_reference.csv avec d'autres voix.

Crée un dossier par source de voix dans sets/ :
    sets/gtts/   (gTTS, voix Google)
    sets/edge/   (edge-tts, voix Microsoft : Denise et Henri en alternance)
Chaque dossier contient audio/*.wav (16 kHz mono) et son propre audios_reference.csv.
La qualité (bonne / dégradée / très_dégradée) et le SNR cible sont repris de l'original :
les comparaisons entre voix portent donc exactement sur les mêmes phrases et le même bruit.

Installation : pip install gTTS edge-tts numpy   (ffmpeg dans le PATH, internet requis)
Usage :        python make_voice_sets.py              (les deux sets)
               python make_voice_sets.py gtts         (un seul)
"""
import asyncio
import csv
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SETS = HERE / "sets"
SEP = ";"
PRONON = {"IRM": "I.R.M.", "CNAM": "C.N.A.M.", "SMS": "S.M.S.", "TEP": "T.E.P.", "TOGD": "T.O.G.D.",
          "PET": "pet", "WhatsApp": "ouatsapp", "3D": "trois D"}
EDGE_VOIX = ["fr-FR-DeniseNeural", "fr-FR-HenriNeural"]
COLONNES = ["fichier_audio", "id_phrase", "texte_reference", "intention", "qualite", "snr_db_cible",
            "duree_s", "voix", "langue", "source"]


def lire_refs():
    with open(HERE / "audios_reference.csv", encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.DictReader(f, delimiter=SEP))
    # on ne garde que les audios d'origine (espeak-ng) : ce sont les 40 phrases de référence
    return [r for r in lignes if r.get("source", "tts_espeak-ng").startswith("tts_espeak")]


def prononciation(texte):
    for k, v in PRONON.items():
        texte = texte.replace(k, v)
    return texte


def vers_wav(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", "16000", "-ac", "1",
                    "-sample_fmt", "s16", str(dst)], check=True)


def degrader(wav, snr_db, rng):
    with wave.open(str(wav), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
    bruit = rng.normal(0, 1, len(x))
    bruit += 1.8 * np.sin(2 * np.pi * 50 * np.arange(len(x)) / 16000)
    bruit *= np.sqrt(np.mean(x ** 2) / (10 ** (snr_db / 10)) / np.mean(bruit ** 2))
    y = np.clip(x + bruit, -32768, 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(y.tobytes())


def synth_gtts(texte, mp3, i):
    from gtts import gTTS
    for essai in range(4):
        try:
            gTTS(prononciation(texte), lang="fr").save(str(mp3))
            time.sleep(0.4)  # politesse envers le service
            return "gtts-fr"
        except Exception as e:
            print("  retry", essai + 1, e)
            time.sleep(2 * (essai + 1))
    raise RuntimeError("gTTS indisponible")


def synth_edge(texte, mp3, i):
    import edge_tts
    voix = EDGE_VOIX[i % len(EDGE_VOIX)]
    for essai in range(4):
        try:
            asyncio.run(edge_tts.Communicate(prononciation(texte), voix).save(str(mp3)))
            return voix
        except Exception as e:
            print("  retry", essai + 1, e)
            time.sleep(2 * (essai + 1))
    raise RuntimeError("edge-tts indisponible")


def construire(nom, fonction, source, refs):
    dossier = SETS / nom
    (dossier / "audio").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    sortie = []
    for i, r in enumerate(refs):
        print(f"[{nom}] {i + 1}/{len(refs)}  {r['texte_reference'][:55]}")
        mp3 = dossier / "audio" / f"_tmp_{i}.mp3"
        voix = fonction(r["texte_reference"], mp3, i)
        wav = dossier / "audio" / Path(r["fichier_audio"]).name
        vers_wav(mp3, wav)
        mp3.unlink()
        if r["snr_db_cible"] not in ("", None):
            degrader(wav, float(r["snr_db_cible"]), rng)
        with wave.open(str(wav), "rb") as w:
            duree = round(w.getnframes() / w.getframerate(), 2)
        sortie.append({"fichier_audio": f"audio/{wav.name}", "id_phrase": r["id_phrase"],
                       "texte_reference": r["texte_reference"], "intention": r["intention"],
                       "qualite": r["qualite"], "snr_db_cible": r["snr_db_cible"], "duree_s": duree,
                       "voix": voix, "langue": "fr", "source": source})
    with open(dossier / "audios_reference.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES, delimiter=SEP)
        w.writeheader()
        w.writerows(sortie)
    print(f"[{nom}] terminé : {len(sortie)} audios dans {dossier}")


def main():
    choix = sys.argv[1:] or ["gtts", "edge"]
    refs = lire_refs()
    print(len(refs), "phrases de référence")
    for nom in choix:
        if nom == "gtts":
            construire("gtts", synth_gtts, "tts_gtts", refs)
        elif nom == "edge":
            construire("edge", synth_edge, "tts_edge-tts", refs)
        else:
            raise ValueError(f"Set de voix inconnu : {nom}")


if __name__ == "__main__":
    main()
