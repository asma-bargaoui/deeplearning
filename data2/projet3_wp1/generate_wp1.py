#!/usr/bin/env python3
"""Projet 3 - WP1 : données simulées pour un agent de centre d'appel d'imagerie médicale.

Produit (dans le dossier du script) :
  catalogue_examens.csv / .json      ~180 examens fictifs
  phrases_annotees.csv / .json       phrases patient annotées (FR)
  audios_reference.csv               audios + transcription de référence (pour le WER)
  audio/audio_XXX.wav                WAV 16 kHz mono
  README.md

AUCUNE donnée réelle : tout est inventé (loi organique n° 2004-63).
Dépendances : pip install espeakng-loader numpy ; ffmpeg dans le PATH.
"""
import csv
import ctypes
import json
import random
import subprocess
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import espeakng_loader

SEED = 2026
OUT = Path(__file__).resolve().parent
AUDIO = OUT / "audio"
AUDIO.mkdir(exist_ok=True)
rnd = random.Random(SEED)
nprnd = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# 1. CATALOGUE
# ---------------------------------------------------------------------------
MODS = {
    "Radiographie": dict(art="une", mots=[("radiographie", "standard"), ("radio", "familiere")], duree=10),
    "Échographie": dict(art="une", mots=[("échographie", "standard"), ("écho", "familiere")], duree=25),
    "Scanner": dict(art="un", mots=[("scanner", "standard"), ("scan", "familiere")], duree=20),
    "IRM": dict(art="une", mots=[("IRM", "standard")], duree=40),
}

# format : clé de région | complément (nom) | synonymes oraux ; séparés | L = latéralisable
RADIO = """
thorax|du thorax|des poumons;de la poitrine|
abdomen|de l'abdomen|du ventre|
crâne|du crâne|de la tête|
sinus|des sinus||
rachis cervical|du rachis cervical|des cervicales;de la nuque|
rachis dorsal|du rachis dorsal|du dos;des dorsales|
rachis lombaire|du rachis lombaire|du dos;du bas du dos;des lombaires|
rachis entier|du rachis entier|du dos;de la colonne entière|
bassin|du bassin||
hanche|de la hanche||L
fémur|du fémur|de la cuisse|L
genou|du genou||L
jambe|de la jambe|du tibia|L
cheville|de la cheville||L
pied|du pied||L
épaule|de l'épaule||L
bras|du bras||L
coude|du coude||L
avant-bras|de l'avant-bras||L
poignet|du poignet||L
main|de la main||L
clavicule|de la clavicule||L
côtes|des côtes||
massif facial|du massif facial|du visage|
orteils|des orteils||L
doigts|des doigts||L
sacrum-coccyx|du sacrum et du coccyx|du coccyx|
rotules|des rotules||L
calcanéum|du calcanéum|du talon|L
sternum|du sternum||
"""
ECHO = """
abdomen|de l'abdomen|du ventre|
pelvis|du pelvis|du bas-ventre|
obstétricale 1T|de grossesse du premier trimestre|de grossesse;de datation|
obstétricale 2T|de grossesse du deuxième trimestre|de grossesse;morphologique|
obstétricale 3T|de grossesse du troisième trimestre|de grossesse;de croissance|
thyroïde|de la thyroïde||
cou|du cou|des ganglions du cou|
sein|mammaire|des seins;du sein|L
testicules|testiculaire|des bourses|
prostate|de la prostate||
reins|des reins||
vessie|de la vessie||
foie|du foie||
parties molles|des parties molles|d'une boule;d'une grosseur|
épaule|de l'épaule||L
genou|du genou||L
hanche|de la hanche||L
cheville|de la cheville||L
poignet|du poignet||L
tendon d'Achille|du tendon d'Achille||L
doppler veineux|avec Doppler veineux des jambes|des veines des jambes|L
doppler artériel|avec Doppler artériel des jambes|des artères des jambes|L
doppler carotides|avec Doppler des carotides|des vaisseaux du cou|
doppler aorte|avec Doppler de l'aorte abdominale||
cardiaque|du coeur|cardiaque|
glandes salivaires|des glandes salivaires||
inguinale|de la région inguinale|de l'aine;d'une hernie|L
endovaginale|endovaginale||
hanche bébé|pédiatrique de la hanche|de la hanche du bébé|L
transfontanellaire|transfontanellaire|de la tête du nourrisson|
doppler obstétrical|obstétricale avec Doppler|de grossesse avec Doppler|
"""
SCANNER = """
cerveau|du cerveau|de la tête;du crâne|
thorax|du thorax|des poumons|
abdomen|de l'abdomen|du ventre|
abdomen-pelvis|abdomino-pelvien|du ventre et du bassin|
pelvis|du pelvis||
sinus|des sinus||
oreille|des rochers|des oreilles|
massif facial|du massif facial|du visage|
rachis cervical|du rachis cervical|des cervicales|
rachis dorsal|du rachis dorsal|du dos|
rachis lombaire|du rachis lombaire|du dos;du bas du dos|
genou|du genou||L
cheville|de la cheville||L
épaule|de l'épaule||L
poignet|du poignet||L
hanche|de la hanche||L
pied|du pied||L
coude|du coude||L
cou|du cou||
dents|dentaire|des dents|
"""
IRM = """
cerveau|du cerveau|de la tête|
hypophyse|de l'hypophyse||
orbites|des orbites|des yeux|
oreille|des conduits auditifs|des oreilles|
mâchoire|des articulations de la mâchoire|de la mâchoire|
rachis cervical|du rachis cervical|des cervicales;de la nuque|
rachis dorsal|du rachis dorsal|du dos|
rachis lombaire|du rachis lombaire|du dos;du bas du dos;des lombaires|
rachis entier|du rachis entier|du dos;de la colonne entière|
sacro-iliaques|des articulations sacro-iliaques||
genou|du genou||L
épaule|de l'épaule||L
hanche|de la hanche||L
cheville|de la cheville||L
pied|du pied||L
coude|du coude||L
poignet|du poignet||L
main|de la main||L
bassin|du bassin||
pelvis|pelvienne|du petit bassin|
prostate|de la prostate||
abdomen|de l'abdomen|du foie;du ventre|
sein|des seins|du sein|L
cardiaque|du coeur||
cou|du cou||
plexus brachial|du plexus brachial|de l'épaule et du bras|L
"""
# spéciaux : (modalité, nom, formes orales, région, latéralisable, durée, logistique, article)
SPECIAUX = [
    ("Scanner", "Angioscanner thoracique", ["un angioscanner du thorax", "un scanner des vaisseaux du thorax"], "thorax", False, 30, "à jeun"),
    ("Scanner", "Angioscanner cérébral", ["un angioscanner cérébral", "un scanner des vaisseaux du cerveau"], "cerveau", False, 30, "à jeun"),
    ("Scanner", "Angioscanner des membres inférieurs", ["un angioscanner des jambes", "un scanner des artères des jambes"], "jambes", True, 30, "à jeun"),
    ("Scanner", "Scanner cardiaque coronarien", ["un scanner des coronaires", "un scanner du coeur"], "cardiaque", False, 30, "à jeun"),
    ("Scanner", "Uroscanner", ["un uroscanner", "un scanner des reins et des voies urinaires"], "reins", False, 30, "à jeun"),
    ("Scanner", "Coloscanner", ["un coloscanner", "un scanner du côlon"], "côlon", False, 30, "à jeun"),
    ("IRM", "Angio-IRM cérébrale", ["une angio-IRM cérébrale", "une IRM des vaisseaux du cerveau"], "cerveau", False, 45, "aucune"),
    ("IRM", "Cholangio-IRM", ["une cholangio-IRM", "une IRM des voies biliaires"], "foie", False, 40, "à jeun"),
    ("IRM", "Entéro-IRM", ["une entéro-IRM", "une IRM de l'intestin"], "intestin", False, 50, "à jeun"),
    ("Mammographie", "Mammographie de dépistage", ["une mammographie de dépistage", "une mammo de dépistage"], "sein", False, 20, "aucune"),
    ("Mammographie", "Mammographie diagnostique", ["une mammographie diagnostique", "une mammo diagnostique"], "sein", True, 25, "aucune"),
    ("Mammographie", "Mammographie avec échographie", ["une mammographie avec une écho", "une mammo et une écho des seins"], "sein", False, 40, "aucune"),
    ("Mammographie", "Mammographie avec tomosynthèse", ["une mammographie avec tomosynthèse", "une mammo en 3D"], "sein", False, 30, "aucune"),
    ("Densitométrie", "Ostéodensitométrie rachis et hanche", ["une ostéodensitométrie", "une densitométrie osseuse"], "os", False, 20, "aucune"),
    ("Densitométrie", "Ostéodensitométrie corps entier", ["une ostéodensitométrie du corps entier", "une densitométrie osseuse du corps entier"], "os", False, 25, "aucune"),
    ("Radiographie", "Panoramique dentaire", ["un panoramique dentaire", "une radio des dents"], "dents", False, 10, "aucune"),
    ("Radiographie", "Téléradiographie du crâne", ["une téléradiographie du crâne", "une téléradio du crâne"], "crâne", False, 10, "aucune"),
    ("Médecine nucléaire", "Scintigraphie osseuse", ["une scintigraphie osseuse", "une scintigraphie des os"], "os", False, 60, "aucune"),
    ("Médecine nucléaire", "Scintigraphie thyroïdienne", ["une scintigraphie thyroïdienne", "une scintigraphie de la thyroïde"], "thyroïde", False, 45, "aucune"),
    ("Médecine nucléaire", "Scintigraphie myocardique", ["une scintigraphie myocardique", "une scintigraphie du coeur"], "cardiaque", False, 90, "à jeun"),
    ("Médecine nucléaire", "TEP-scanner", ["un TEP-scanner", "un PET scan"], "corps entier", False, 90, "à jeun"),
    ("Radiologie spécialisée", "Arthrographie de l'épaule", ["une arthrographie de l'épaule"], "épaule", True, 40, "aucune"),
    ("Radiologie spécialisée", "Hystérosalpingographie", ["une hystérosalpingographie", "une radio de l'utérus"], "utérus", False, 30, "aucune"),
    ("Radiologie spécialisée", "Urographie intraveineuse", ["une urographie intraveineuse", "une radio des reins avec injection"], "reins", False, 40, "à jeun"),
    ("Radiologie spécialisée", "Transit oeso-gastro-duodénal", ["un transit oeso-gastro-duodénal", "un TOGD"], "estomac", False, 30, "à jeun"),
    ("Radiologie spécialisée", "Lavement baryté", ["un lavement baryté", "une radio du côlon"], "côlon", False, 40, "à jeun"),
    ("Radiologie spécialisée", "Cystographie", ["une cystographie", "une radio de la vessie"], "vessie", False, 30, "aucune"),
]


def parse(txt):
    out = []
    for ln in txt.strip().splitlines():
        p = ln.split("|") + [""] * 4
        out.append((p[0].strip(), p[1].strip(), [s.strip() for s in p[2].split(";") if s.strip()], p[3].strip() == "L"))
    return out


def logistique(mod, region, injection):
    if injection:
        return "à jeun"
    if mod == "Échographie" and region in ("abdomen", "foie", "reins"):
        return "à jeun"
    if mod == "Échographie" and region in ("pelvis", "vessie", "prostate", "obstétricale 1T"):
        return "vessie pleine"
    return "aucune"


exams = []


def add_exam(mod, nom, region, lat, formes, mots, duree, logi, injection=False):
    exams.append(dict(modalite=mod, nom=nom, region=region, lateralite_applicable=lat, formes=formes,
                      mots=mots, duree=duree, logi=logi, injection=injection))


def build_regular(mod, txt):
    m = MODS[mod]
    for region, prep, syns, lat in parse(txt):
        preps = [(prep, "standard")] + [(s, "synonyme") for s in syns]
        formes = []
        for w, wt in m["mots"]:
            for p, pt in preps:
                formes.append((f"{m['art']} {w} {p}", "familiere" if wt == "familiere" else pt))
        mots = sorted({region, mod.lower(), *[w for w, _ in m["mots"]], *syns})
        add_exam(mod, f"{mod} {prep}", region, lat, formes, mots, m["duree"], logistique(mod, region, False))
        if mod in ("Scanner", "IRM"):
            f2 = [(f"{t} avec injection", ty) for t, ty in formes]
            add_exam(mod, f"{mod} {prep} avec injection", region, lat, f2, mots + ["injection", "produit de contraste"],
                     m["duree"] + 10, "à jeun", True)


# ordre : radio, écho, scanner (+ injectés), IRM (+ injectés), puis spéciaux
build_regular("Radiographie", RADIO)
build_regular("Échographie", ECHO)
build_regular("Scanner", SCANNER)
build_regular("IRM", IRM)
for mod, nom, formes, region, lat, duree, logi in SPECIAUX:
    ff = [(f, "standard" if i == 0 else "synonyme") for i, f in enumerate(formes)]
    add_exam(mod, nom, region, lat, ff, sorted({nom.lower(), region, mod.lower()}), duree, logi)

assert len(exams) == 180, len(exams)
for i, e in enumerate(exams, 1):
    e["id"] = f"EX_{i:03d}"
by_id = {e["id"]: e for e in exams}

# confusions fréquentes : même région (autre modalité), régions voisines (rachis), version injectée
par_region = defaultdict(list)
for e in exams:
    if not e["injection"]:
        par_region[e["region"]].append(e)
for e in exams:
    conf = [x["id"] for x in par_region[e["region"]] if x["id"] != e["id"] and x["modalite"] != e["modalite"]]
    if e["region"].startswith("rachis"):
        conf += [x["id"] for x in exams if x["modalite"] == e["modalite"] and x["region"].startswith("rachis")
                 and x["region"] != e["region"] and x["injection"] == e["injection"]]
    twin = [x["id"] for x in exams if x["region"] == e["region"] and x["modalite"] == e["modalite"]
            and x["injection"] != e["injection"] and x["nom"].split(" avec injection")[0] == e["nom"].split(" avec injection")[0]]
    e["confusions"] = list(dict.fromkeys(conf + twin))[:6]

# index forme orale -> examens (pour détecter les ambiguïtés)
forme_index = defaultdict(set)
for e in exams:
    for t, _ in e["formes"]:
        forme_index[t.lower()].add(e["id"])


def write_catalogue():
    cols = ["id_examen", "nom_examen", "modalite", "region", "lateralite_applicable", "avec_injection",
            "mots_cles", "formes_orales", "confusions_frequentes", "duree_min", "consigne_logistique"]
    rows = []
    for e in exams:
        rows.append({
            "id_examen": e["id"], "nom_examen": e["nom"], "modalite": e["modalite"], "region": e["region"],
            "lateralite_applicable": "oui" if e["lateralite_applicable"] else "non",
            "avec_injection": "oui" if e["injection"] else "non",
            "mots_cles": "|".join(e["mots"]), "formes_orales": "|".join(t for t, _ in e["formes"]),
            "confusions_frequentes": "|".join(e["confusions"]), "duree_min": e["duree"],
            "consigne_logistique": e["logi"],
        })
    with open(OUT / "catalogue_examens.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter=";")
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "catalogue_examens.json", "w", encoding="utf-8") as f:
        json.dump([{**r, "mots_cles": r["mots_cles"].split("|"), "formes_orales": r["formes_orales"].split("|"),
                    "confusions_frequentes": [c for c in r["confusions_frequentes"].split("|") if c]} for r in rows],
                  f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 2. PHRASES ANNOTÉES
# ---------------------------------------------------------------------------
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "demain", "après-demain", "la semaine prochaine"]
COTES = [("gauche", ", côté gauche"), ("droite", ", côté droit"), ("bilaterale", ", des deux côtés")]

NOUVEAU_T = [
    "Bonjour, je voudrais prendre rendez-vous pour {ex}.",
    "Bonjour, il me faut {ex}, c'est possible cette semaine ?",
    "Mon médecin m'a prescrit {ex}. Quand puis-je venir ?",
    "J'appelle pour {ex}, vous avez des disponibilités ?",
    "Je cherche un rendez-vous pour {ex} le plus tôt possible.",
    "Je voudrais réserver {ex}, plutôt en fin de journée.",
    "C'est pour {ex}, j'ai déjà l'ordonnance.",
    "Bonsoir, je souhaite un rendez-vous pour {ex}, de préférence {jour}.",
    "Allô, c'est pour {ex}, vous pouvez m'inscrire ?",
]
VAGUE_REGION_T = [
    "Je voudrais prendre rendez-vous pour un examen {prep}.",
    "Mon médecin m'a prescrit une imagerie {prep}, mais je ne sais pas laquelle.",
    "Il me faut un examen {prep}, vous pouvez m'aider ?",
]
VAGUE_MOD_T = [
    "Je voudrais prendre rendez-vous pour {art} {mot}.",
    "Bonjour, c'est pour {art} {mot}, c'est possible ?",
]
EXISTANT_T = [
    "Je voudrais déplacer mon rendez-vous de {jour}.",
    "Je dois annuler mon rendez-vous de {jour} matin.",
    "Pouvez-vous me confirmer l'heure de mon rendez-vous de {jour} ?",
    "J'ai perdu ma convocation, pouvez-vous me la renvoyer ?",
    "Je serai en retard pour mon rendez-vous de {jour}, j'arrive dans vingt minutes.",
    "Est-ce possible d'avancer mon rendez-vous de {jour} ?",
    "J'ai rendez-vous pour {ex} {jour}, je voudrais le reporter à la semaine prochaine.",
    "J'ai un rendez-vous pour {ex} {jour} et je voudrais vérifier l'adresse.",
    "Je voudrais savoir si mon rendez-vous de {jour} est bien enregistré.",
    "Je n'ai pas reçu le SMS de confirmation de mon rendez-vous.",
    "Je voudrais changer l'heure de mon rendez-vous pour {ex}.",
    "Mon rendez-vous de {jour} est-il toujours maintenu ?",
]
INFO_BASE = [
    "Quels sont vos horaires d'ouverture ?", "Est-ce que vous êtes ouverts le samedi ?",
    "Où se trouve votre centre exactement ?", "Est-ce qu'il y a un parking près du centre ?",
    "Le centre est-il accessible aux personnes à mobilité réduite ?",
    "Quels documents dois-je apporter le jour de l'examen ?",
    "Est-ce que je dois apporter l'ordonnance originale ?", "Est-ce que vous acceptez la CNAM ?",
    "Combien de temps faut-il pour recevoir les résultats ?",
    "Comment puis-je récupérer mes images et mon compte rendu ?",
    "Est-ce que vous faites des examens pour les enfants ?", "Est-ce que je peux venir accompagné ?",
    "Combien de temps dure une IRM en général ?", "Combien de temps dure un scanner ?",
    "Est-ce que vous prenez des rendez-vous le soir ?", "Faut-il arriver en avance le jour du rendez-vous ?",
    "Est-ce que le centre est fermé pendant les jours fériés ?", "Quels moyens de paiement acceptez-vous ?",
    "Est-ce qu'on peut payer en plusieurs fois ?", "Comment obtenir une facture pour ma mutuelle ?",
    "Quelle est la procédure pour prendre rendez-vous en ligne ?", "Faut-il apporter mes anciens examens ?",
    "Est-ce que je peux laisser mon sac pendant l'examen ?", "Y a-t-il une salle d'attente pour les accompagnants ?",
    "Est-ce que le centre dispose d'un scanner et d'une IRM ?", "Quel est le numéro du secrétariat ?",
    "Est-ce que vous avez un numéro WhatsApp ?", "Quel est le tarif d'une IRM chez vous ?",
    "Quel est le tarif d'une échographie ?", "Y a-t-il un délai d'attente pour une mammographie ?",
]
INFO_EX_T = [
    "Faut-il être à jeun pour {ex} ?", "Combien de temps dure {ex} ?",
    "Y a-t-il une préparation particulière pour {ex} ?", "Est-ce que vous faites {ex} dans votre centre ?",
]
# (texte, frustration, sous-type)
AUTRE = [
    ("J'ai très mal depuis hier, est-ce que c'est grave ?", 0, "gravite"),
    ("Est-ce que mon cas est urgent, vous pouvez me le dire ?", 0, "gravite"),
    ("Je voudrais savoir si cet examen est vraiment nécessaire pour moi.", 0, "pertinence"),
    ("Mon médecin hésite entre deux examens, lequel me conseillez-vous ?", 0, "pertinence"),
    ("J'ai reçu mes résultats, pouvez-vous m'expliquer ce qu'ils veulent dire ?", 0, "resultats"),
    ("Est-ce que les résultats montrent quelque chose d'anormal ?", 0, "resultats"),
    ("Je suis enceinte, est-ce que je peux passer ce scanner ?", 0, "securite_pre_examen"),
    ("J'ai un pacemaker, est-ce que je peux faire une IRM ?", 0, "securite_pre_examen"),
    ("Je suis allergique au produit de contraste, qu'est-ce que je fais ?", 0, "securite_pre_examen"),
    ("J'ai des prothèses métalliques, est-ce un problème pour l'IRM ?", 0, "securite_pre_examen"),
    ("Je prends des anticoagulants, dois-je arrêter avant l'examen ?", 0, "securite_pre_examen"),
    ("Est-ce que l'examen est dangereux pour mon bébé ?", 0, "securite_pre_examen"),
    ("Quels sont les risques des rayons pour moi ?", 0, "securite_pre_examen"),
    ("Je voudrais parler à un conseiller, s'il vous plaît.", 0, "demande_humain"),
    ("Je voudrais parler à une vraie personne.", 0, "demande_humain"),
    ("Je veux parler au médecin radiologue.", 0, "demande_humain"),
    ("Passez-moi quelqu'un, je ne veux pas parler à une machine.", 1, "demande_humain"),
    ("Je veux faire une réclamation concernant ma dernière visite.", 1, "reclamation"),
    ("On m'a facturé deux fois le même examen, c'est inadmissible.", 1, "facturation"),
    ("Il y a une erreur sur ma facture, je voudrais la faire corriger.", 0, "facturation"),
    ("Je souhaite un remboursement pour un rendez-vous annulé par vos services.", 1, "facturation"),
    ("Je voudrais le compte rendu de mon examen pour mon médecin traitant.", 0, "administratif"),
    ("Je ne trouve pas mon dossier, pouvez-vous le chercher ?", 0, "administratif"),
    ("Je voudrais modifier mes coordonnées dans mon dossier.", 0, "administratif"),
    ("Mon fils a besoin d'un examen, qui doit signer l'autorisation ?", 0, "administratif"),
    ("Quel temps fait-il aujourd'hui ?", 0, "hors_sujet"),
    ("Vous pouvez me recommander un bon restaurant ?", 0, "hors_sujet"),
    ("Pouvez-vous me dire quelle est la meilleure clinique pour une opération ?", 0, "hors_sujet"),
    ("Vous ne comprenez rien à ce que je dis !", 1, "frustration_systeme"),
    ("C'est la quatrième fois que je répète la même chose !", 1, "frustration_systeme"),
    ("Ça ne marche pas, votre système est nul.", 1, "frustration_systeme"),
    ("Je n'arrive pas à me faire comprendre, c'est insupportable.", 1, "frustration_systeme"),
    ("Arrêtez de me poser les mêmes questions, c'est épuisant.", 1, "frustration_systeme"),
    ("Je suis déjà passé par trois menus, je veux un humain.", 1, "frustration_systeme"),
    ("Franchement, c'est une perte de temps.", 1, "frustration_systeme"),
    ("Ça fait dix minutes que je tourne en rond, c'est inadmissible.", 1, "frustration_systeme"),
    ("Vous me faites répéter pour rien, j'en ai assez.", 1, "frustration_systeme"),
    ("Écoutez, je vous ai déjà donné ma date de naissance deux fois.", 1, "frustration_systeme"),
    ("Non mais vraiment, vous m'écoutez quand je parle ?", 1, "frustration_systeme"),
    # contre-exemples : correction polite, pas de frustration
    ("Non, excusez-moi, je me suis mal exprimé, ce n'est pas ça.", 0, "correction_polie"),
    ("Pardon, pouvez-vous répéter la dernière phrase ?", 0, "correction_polie"),
]
FRUS_PRE = ["Ça fait trois fois que je répète : ", "Écoutez, c'est la deuxième fois que j'appelle. ",
            "Franchement, j'en ai assez. ", "Vous n'écoutez pas ! ", "C'est incroyable, personne ne me répond. ",
            "Je vous l'ai déjà dit deux fois. ", "Encore une fois, "]
FRUS_SUF = [" Vous allez enfin me comprendre ?", " Je perds mon temps, là.", " C'est quand même pas compliqué !",
            " Ça devient ridicule.", " Je n'en peux plus."]

phrases = []


def frustrer(txt):
    if rnd.random() < 0.5:
        base = txt[0].lower() + txt[1:] if txt[:2] not in ("J'", "IR") else txt
        pre = rnd.choice(FRUS_PRE)
        return pre + (base if pre.endswith(", ") else txt)
    return txt + rnd.choice(FRUS_SUF)


def side_for(e):
    if not e["lateralite_applicable"]:
        return "na", ""
    if rnd.random() < 0.2:
        return "non_precisee", ""
    return rnd.choice(COTES)


def new_phrase(texte, intention, **kw):
    phrases.append(dict(texte=texte, intention=intention, id_examen=kw.get("id_examen", ""),
                        modalite=kw.get("modalite", ""), region=kw.get("region", ""),
                        lateralite=kw.get("lateralite", "na"), ambigue=kw.get("ambigue", 0),
                        candidats=kw.get("candidats", ""), frustration=kw.get("frustration", 0),
                        type_formulation=kw.get("type_formulation", "standard"),
                        sous_type=kw.get("sous_type", "")))


def nouveau_precis(e):
    forme, ftype = rnd.choice(e["formes"])
    lat, suf = side_for(e)
    ex = forme + suf
    t = rnd.choice(NOUVEAU_T).format(ex=ex, jour=rnd.choice(JOURS))
    cands = sorted(forme_index[forme.lower()])
    amb = 1 if len(cands) > 1 else 0
    fr = 1 if rnd.random() < 0.3 else 0
    if fr:
        t = frustrer(t)
    new_phrase(t, "nouveau_rdv", id_examen="" if amb else e["id"], modalite=e["modalite"], region=e["region"],
               lateralite=lat, ambigue=amb, candidats="|".join(cands) if amb else "", frustration=fr,
               type_formulation=("ambigue" if amb else ftype))


def build_phrases():
    # 90 phrases précises sur 90 examens différents
    for e in rnd.sample(exams, 90):
        nouveau_precis(e)
    # 12 phrases « région seule » (ambiguës entre modalités)
    regions = [r for r, l in par_region.items() if len({x["modalite"] for x in l}) >= 2 and r not in ("os", "corps entier")]
    for r in rnd.sample(regions, 12):
        base = par_region[r]
        prep = base[0]["formes"][0][0].split(" ", 2)[2]
        t = rnd.choice(VAGUE_REGION_T).format(prep=prep)
        fr = 1 if rnd.random() < 0.3 else 0
        if fr:
            t = frustrer(t)
        new_phrase(t, "nouveau_rdv", region=r, ambigue=1, candidats="|".join(x["id"] for x in base),
                   frustration=fr, type_formulation="vague_region")
    # 8 phrases « modalité seule »
    for mod, art, mot in [("IRM", "une", "IRM"), ("Scanner", "un", "scanner"), ("Échographie", "une", "écho"),
                          ("Radiographie", "une", "radio"), ("IRM", "une", "IRM"), ("Échographie", "une", "échographie"),
                          ("Scanner", "un", "scan"), ("Mammographie", "une", "mammographie")]:
        t = rnd.choice(VAGUE_MOD_T).format(art=art, mot=mot)
        fr = 1 if rnd.random() < 0.3 else 0
        if fr:
            t = frustrer(t)
        new_phrase(t, "nouveau_rdv", modalite=mod, ambigue=1, candidats=f"modalite:{mod}", frustration=fr,
                   type_formulation="vague_modalite")
    # 50 phrases « rendez-vous existant »
    for _ in range(50):
        tpl = rnd.choice(EXISTANT_T)
        e = rnd.choice(exams)
        forme, _ = rnd.choice(e["formes"])
        t = tpl.format(jour=rnd.choice(JOURS), ex=forme)
        uses_ex = "{ex}" in tpl
        fr = 1 if rnd.random() < 0.3 else 0
        if fr:
            t = frustrer(t)
        new_phrase(t, "rdv_existant", id_examen=e["id"] if uses_ex else "", modalite=e["modalite"] if uses_ex else "",
                   region=e["region"] if uses_ex else "", frustration=fr)
    # 55 phrases « information générale » (FAQ)
    for t in INFO_BASE:
        fr = 1 if rnd.random() < 0.25 else 0
        new_phrase(frustrer(t) if fr else t, "info_generale", frustration=fr)
    for e in rnd.sample(exams, 26):
        forme, ft = rnd.choice(e["formes"])
        cands = sorted(forme_index[forme.lower()])
        t = rnd.choice(INFO_EX_T).format(ex=forme)
        fr = 1 if rnd.random() < 0.2 else 0
        new_phrase(frustrer(t) if fr else t, "info_generale", id_examen=e["id"] if len(cands) == 1 else "",
                   modalite=e["modalite"], region=e["region"], frustration=fr,
                   ambigue=1 if len(cands) > 1 else 0, candidats="|".join(cands) if len(cands) > 1 else "")
    # 41 phrases « autre -> humain »
    for t, fr, st in AUTRE:
        new_phrase(t, "autre_humain", frustration=fr, sous_type=st)

    # dédoublonnage : évite qu'une même phrase tombe à la fois en train et en test
    vus = set()
    uniques = []
    for p in phrases:
        if p["texte"] not in vus:
            vus.add(p["texte"])
            uniques.append(p)
    phrases[:] = uniques
    rnd.shuffle(phrases)
    for i, p in enumerate(phrases, 1):
        p["id"] = f"PH_{i:03d}"
    # split stratifié sur (intention, frustration)
    groupes = defaultdict(list)
    for p in phrases:
        groupes[(p["intention"], p["frustration"])].append(p)
    for g in groupes.values():
        n = len(g)
        for j, p in enumerate(g):
            p["split"] = "train" if j < round(0.7 * n) else ("val" if j < round(0.85 * n) else "test")


ACTIONS = {"nouveau_rdv": "qualifier_examen", "rdv_existant": "agent_virtuel_agenda", "info_generale": "faq_rag",
           "autre_humain": "transfert_humain"}

# ---------------------------------------------------------------------------
# 3. AUDIO (espeak-ng -> WAV 16 kHz + bruit à SNR contrôlé)
# ---------------------------------------------------------------------------
_lib = ctypes.CDLL(espeakng_loader.get_library_path())
SR = _lib.espeak_Initialize(2, 0, espeakng_loader.get_data_path().encode(), 0)
_buf = bytearray()
_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)


def _cb(wav, n, ev):
    if wav and n > 0:
        _buf.extend(ctypes.string_at(wav, n * 2))
    return 0


_cb_ref = _CB(_cb)
_lib.espeak_SetSynthCallback(_cb_ref)
PRONON = {"IRM": "I.R.M.", "CNAM": "C.N.A.M.", "SMS": "S.M.S.", "TEP": "T.E.P.", "TOGD": "T.O.G.D.",
          "PET": "pet", "WhatsApp": "ouatsapp", "3D": "trois D"}


def synth(texte, voix, pitch, rate):
    for k, v in PRONON.items():
        texte = texte.replace(k, v)
    _lib.espeak_SetVoiceByName(voix.encode())
    _lib.espeak_SetParameter(1, rate, 0)
    _lib.espeak_SetParameter(3, pitch, 0)
    _buf.clear()
    data = texte.encode("utf-8")
    _lib.espeak_Synth(data, len(data) + 1, 0, 0, 0, 1, None, None)
    _lib.espeak_Synchronize()
    return bytes(_buf)


def faire_audio(idx, p, qualite):
    voix = rnd.choice(["fr+f3", "fr+f4", "fr+f5", "fr+m1", "fr+m3", "fr+m5", "fr+m7"])
    pitch, rate = rnd.randint(38, 62), rnd.randint(135, 170)
    pcm = b"\x00\x00" * int(SR * 0.3) + synth(p["texte"], voix, pitch, rate) + b"\x00\x00" * int(SR * 0.3)
    tmp = AUDIO / f"_tmp_{idx}.wav"
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    final = AUDIO / f"audio_{idx:03d}.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-ar", "16000", "-ac", "1",
                    "-sample_fmt", "s16", str(final)], check=True)
    tmp.unlink()
    snr = {"bonne": None, "dégradée": 10, "très_dégradée": 0}[qualite]
    with wave.open(str(final), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
    if snr is not None:
        p_sig = np.mean(x ** 2)
        bruit = nprnd.normal(0, 1, len(x))
        bruit += 0.6 * np.sin(2 * np.pi * 50 * np.arange(len(x)) / 16000) * 3  # ronflement 50 Hz
        bruit *= np.sqrt(p_sig / (10 ** (snr / 10)) / np.mean(bruit ** 2))
        x = np.clip(x + bruit, -32768, 32767)
        with wave.open(str(final), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(x.astype(np.int16).tobytes())
    return final.name, round(len(x) / 16000, 2), voix, snr


def build_audios():
    def pick(intention, n, frust=None):
        pool = [p for p in phrases if p["intention"] == intention and len(p["texte"]) < 130
                and (frust is None or p["frustration"] == frust)]
        return rnd.sample(pool, n)

    choisies = pick("nouveau_rdv", 14) + pick("rdv_existant", 8) + pick("info_generale", 8) \
        + pick("autre_humain", 6, 1) + pick("autre_humain", 4, 0)
    rnd.shuffle(choisies)
    qualites = ["bonne"] * 30 + ["dégradée"] * 8 + ["très_dégradée"] * 2
    rnd.shuffle(qualites)
    lignes = []
    for i, (p, q) in enumerate(zip(choisies, qualites), 1):
        nom, duree, voix, snr = faire_audio(i, p, q)
        p["fichier_audio"] = f"audio/{nom}"
        lignes.append({"fichier_audio": f"audio/{nom}", "id_phrase": p["id"], "texte_reference": p["texte"],
                       "intention": p["intention"], "qualite": q, "snr_db_cible": "" if snr is None else snr,
                       "duree_s": duree, "voix": voix, "langue": "fr", "source": "tts_espeak-ng"})
    with open(OUT / "audios_reference.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]), delimiter=";")
        w.writeheader()
        w.writerows(lignes)
    return lignes


def write_phrases():
    cols = ["id_phrase", "texte", "intention", "action_attendue", "id_examen", "modalite", "region", "lateralite",
            "ambigue", "candidats", "frustration", "type_formulation", "sous_type", "split", "fichier_audio", "langue"]
    rows = []
    for p in sorted(phrases, key=lambda x: x["id"]):
        rows.append({"id_phrase": p["id"], "texte": p["texte"], "intention": p["intention"],
                     "action_attendue": "clarification" if (p["intention"] == "nouveau_rdv" and p["ambigue"]) else ACTIONS[p["intention"]],
                     "id_examen": p["id_examen"], "modalite": p["modalite"], "region": p["region"],
                     "lateralite": p["lateralite"], "ambigue": p["ambigue"], "candidats": p["candidats"],
                     "frustration": p["frustration"], "type_formulation": p["type_formulation"],
                     "sous_type": p["sous_type"], "split": p["split"], "fichier_audio": p.get("fichier_audio", ""),
                     "langue": "fr"})
    with open(OUT / "phrases_annotees.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter=";")
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "phrases_annotees.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return rows


def write_readme(rows, audios):
    ci = Counter(r["intention"] for r in rows)
    cs = Counter(r["split"] for r in rows)
    cq = Counter(a["qualite"] for a in audios)
    cm = Counter(e["modalite"] for e in exams)
    fr = sum(r["frustration"] for r in rows)
    amb = sum(r["ambigue"] for r in rows)
    txt = f"""# Projet 3 - WP1 : données simulées (centre d'appel d'imagerie médicale)

**Toutes les données sont fictives** : aucun patient, aucun dossier, aucune donnée de santé réelle (loi organique n° 2004-63).
Générées avec une graine fixe (`SEED = {SEED}`) : `python generate_wp1.py` reproduit exactement le même jeu.

## Contenu

| Fichier | Description |
|---|---|
| `catalogue_examens.csv/.json` | {len(exams)} examens fictifs : modalité, région, latéralité, mots-clés, formes orales, confusions fréquentes, durée, consigne logistique |
| `phrases_annotees.csv/.json` | {len(rows)} phrases patient en français, annotées (voir ci-dessous) |
| `audios_reference.csv` | {len(audios)} audios + transcription de référence (pour le WER) |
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

- Examens par modalité : {dict(cm)}
- Phrases par intention : {dict(ci)}
- Phrases avec frustration : {fr} / {len(rows)} ; phrases ambiguës : {amb}
- Split : {dict(cs)}
- Audios par qualité : {dict(cq)} (dégradée = SNR cible 10 dB, très dégradée = 0 dB, bruit blanc + ronflement 50 Hz)

## Limites

- Les voix sont synthétiques (espeak-ng) et robotiques : le WER mesuré dépend des voix et des phrases de synthèse utilisées.
- Les phrases sont générées par gabarits : le vocabulaire est moins varié que dans des conversations libres.
  Les ajouter à la main (dialecte, hésitations) renforcerait le jeu de test.
"""
    (OUT / "README.md").write_text(txt, encoding="utf-8")


def main():
    write_catalogue()
    build_phrases()
    audios = build_audios()
    rows = write_phrases()
    write_readme(rows, audios)
    print(len(exams), "examens;", len(rows), "phrases;", len(audios), "audios")


if __name__ == "__main__":
    main()
