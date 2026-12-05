"""WP4 — Bot niveau 1 : gazetteer + recherche floue + LLM de secours + faisabilité.

Module généré à partir de bot_examen.ipynb (mêmes fonctions, sans les cellules d'évaluation).
Les explications détaillées et les mesures sont dans le notebook.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent      # dossier du projet (projet3_wp1)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import csv

import hashlib

import json

import os

import random

import re

import time

import unicodedata

from collections import Counter, defaultdict

from pathlib import Path

import numpy as np

from rapidfuzz import fuzz, process



SEP = ';'

SEUIL_MOT = 85

SEUIL_MODALITE = 88

LONGUEUR_EXACTE = 3

SCORE_ACCEPTE = 90

ECART_MIN = 8

SCORE_MIN = 70

LLM_MODELE = 'claude-opus-5-5'

LLM_CACHE = HERE / 'llm_cache_wp4.json'

LLM_MAX_CANDIDATS = 5

def lire_csv(nom):
    with open(HERE / nom, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=SEP))

catalogue = lire_csv('catalogue_examens.csv')

par_id = {e['id_examen']: e for e in catalogue}

phrases = lire_csv('phrases_annotees.csv')

MOTS_OUTILS = {'un', 'une', 'le', 'la', 'les', 'l', 'de', 'du', 'des', 'd', 'au', 'aux', 'a', 'avec', 'et', 'pour', 'sur', 'en', 'mon', 'ma', 'mes', 'me', 'm', 'je', 'j', 'il', 'faut', 'c', 'est', 's', 'qu', 'que'}

SYNONYMES = {'radio': 'radiographie', 'radios': 'radiographie', 'echo': 'echographie', 'echos': 'echographie', 'ecographie': 'echographie', 'scan': 'scanner', 'scanne': 'scanner', 'mammo': 'mammographie', 'mamo': 'mammographie', 'mamographie': 'mammographie', 'teleradio': 'teleradiographie', 'densito': 'densitometrie', 'pet': 'tep', 'thoracique': 'thorax', 'pulmonaire': 'poumon', 'cerebral': 'cerveau', 'cerebrale': 'cerveau', 'abdominal': 'abdomen', 'abdominale': 'abdomen', 'pelvien': 'pelvis', 'pelvienne': 'pelvis', 'renal': 'rein', 'renale': 'rein', 'hepatique': 'foie', 'cardiaque': 'coeur', 'mammaire': 'sein', 'thyroidien': 'thyroide', 'thyroidienne': 'thyroide', 'dentaire': 'dent', 'osseuse': 'os', 'lombaire': 'lombaire', 'cervicale': 'cervical', 'dorsale': 'dorsal', 'vesical': 'vessie', 'prostatique': 'prostate', 'testiculaire': 'testicule'}

def normaliser(texte):
    texte = texte.lower().replace('’', "'").replace('œ', 'oe')
    texte = unicodedata.normalize('NFD', texte)
    texte = ''.join((c for c in texte if unicodedata.category(c) != 'Mn'))
    texte = re.sub('\\bi\\.?\\s?r\\.?\\s?m\\b\\.?', 'irm', texte)
    texte = re.sub('[^\\w\\-]+', ' ', texte.replace("'", ' '))
    return texte

def singulier(mot):
    if len(mot) > 3 and mot.endswith('x') and mot[:-1].endswith('ou'):
        return mot[:-1]
    if len(mot) > 3 and mot[-1] == 's' and (not mot.endswith('ss')):
        return mot[:-1]
    return mot

def canon(texte):
    """Texte -> liste de mots canoniques (sans mots outils)."""
    t = normaliser(texte)
    t = re.sub('\\b(du |de |des )?(cote|cotes) (gauche|droit|droite)\\b', ' ', t)
    t = re.sub('\\bdes deux cotes\\b|\\b(a |cote )?(gauche|droite?)\\b', ' ', t)
    mots = []
    for m in t.split():
        m = SYNONYMES.get(m, m)
        m = SYNONYMES.get(singulier(m), singulier(m))
        if m not in MOTS_OUTILS:
            mots.append(m)
    return mots

MODALITE_DE_MOT = {'radiographie': 'Radiographie', 'teleradiographie': 'Radiographie', 'panoramique': 'Radiographie', 'echographie': 'Échographie', 'doppler': 'Échographie', 'scanner': 'Scanner', 'angioscanner': 'Scanner', 'uroscanner': 'Scanner', 'coloscanner': 'Scanner', 'irm': 'IRM', 'angio-irm': 'IRM', 'cholangio-irm': 'IRM', 'entero-irm': 'IRM', 'mammographie': 'Mammographie', 'osteodensitometrie': 'Densitométrie', 'densitometrie': 'Densitométrie', 'scintigraphie': 'Médecine nucléaire', 'tep-scanner': 'Médecine nucléaire', 'tep': 'Médecine nucléaire', 'arthrographie': 'Radiologie spécialisée', 'hysterosalpingographie': 'Radiologie spécialisée', 'urographie': 'Radiologie spécialisée', 'transit': 'Radiologie spécialisée', 'togd': 'Radiologie spécialisée', 'lavement': 'Radiologie spécialisée', 'cystographie': 'Radiologie spécialisée'}

MOTS_INJECTION = {'injection', 'produit', 'contraste'}

def base_de(e):
    """Identifiant de l'examen « de base » (version sans injection)."""
    if e['avec_injection'] == 'oui':
        nom = e['nom_examen'].replace(' avec injection', '')
        return next((x['id_examen'] for x in catalogue if x['nom_examen'] == nom))
    return e['id_examen']

gazetteer = defaultdict(set)

for e in catalogue:
    for forme in e['formes_orales'].split('|') + [e['nom_examen']]:
        mots = tuple((m for m in canon(forme) if m not in MOTS_INJECTION))
        if mots:
            gazetteer[base_de(e)].add(mots)

jumeau_injecte = {base_de(e): e['id_examen'] for e in catalogue if e['avec_injection'] == 'oui'}

mots_modalite = sorted(MODALITE_DE_MOT)

modalites_examen = {i: {par_id[i]['modalite']} | {MODALITE_DE_MOT[m] for f in formes for m in f if m in MODALITE_DE_MOT} for i, formes in gazetteer.items()}

def phonetique(mot):
    """Simplification phonétique légère (erreurs d'orthographe du STT : « tiroïde » pour « thyroïde »)."""
    mot = mot.replace('ph', 'f').replace('th', 't').replace('y', 'i').replace('qu', 'k')
    return re.sub('(.)\\1', '\\1', mot)

def sim_mot(mot, mots_phrase, seuil=SEUIL_MOT):
    if mot in mots_phrase:
        return 100.0
    if len(mot) <= LONGUEUR_EXACTE:
        return 0.0
    if seuil >= 100:
        return 0.0
    p = phonetique(mot)
    phons = [phonetique(m) for m in mots_phrase]
    if p in phons:
        return 98.0
    m = process.extractOne(p, phons, scorer=fuzz.ratio, score_cutoff=seuil)
    return float(m[1]) if m else 0.0

def modalites_citees(mots_phrase):
    trouvees = set()
    for m in mots_phrase:
        if m in MODALITE_DE_MOT:
            trouvees.add(MODALITE_DE_MOT[m])
        elif len(m) > 4:
            r = process.extractOne(m, mots_modalite, scorer=fuzz.ratio, score_cutoff=SEUIL_MODALITE)
            if r:
                trouvees.add(MODALITE_DE_MOT[r[0]])
    return trouvees

MODALITES_GENERIQUES = {'radiographie', 'echographie', 'scanner', 'irm', 'mammographie', 'osteodensitometrie', 'densitometrie', 'scintigraphie'}

def score_forme(forme, mots_phrase, modalites, seuil=SEUIL_MOT):
    """Sans modalité citée, seuls les mots de région comptent."""
    mots = [m for m in forme if modalites or m not in MODALITE_DE_MOT]
    if not mots:
        return (0.0, 0)
    sims = [100.0 if m in MODALITES_GENERIQUES and MODALITE_DE_MOT[m] in modalites else sim_mot(m, mots_phrase, seuil) for m in mots]
    trouves = [s for s in sims if s > 0]
    return (sum(trouves) / len(mots), len(mots))

def classer_examens(mots_phrase, modalites, seuil=SEUIL_MOT):
    """Retourne [(id_base, score, longueur, forme)] trié du meilleur au moins bon."""
    resultats = []
    for id_base, formes in gazetteer.items():
        if modalites and (not modalites_examen[id_base] & modalites):
            continue
        best = max(((*score_forme(f, mots_phrase, modalites, seuil=seuil), f) for f in formes), key=lambda x: (x[0], x[1]))
        if best[0] > 0:
            resultats.append((id_base, round(best[0], 1), best[1], best[2]))
    return sorted(resultats, key=lambda r: (-r[1], -r[2]))

def domine(forme_courte, forme_longue):
    """Une forme dont tous les mots sont inclus dans une forme plus longue, déjà trouvée, est moins précise :
    « IRM du bassin » est dominée par « IRM du petit bassin »."""
    return len(forme_courte) < len(forme_longue) and set(forme_courte) <= set(forme_longue)

def lateralite(texte):
    t = normaliser(texte)
    if re.search('\\b(deux cotes|des deux|les deux|bilateral\\w*|deux (genou|genoux|hanches?|epaules?|pieds?|mains?|chevilles?|seins?|poignets?|coudes?))\\b', t):
        return 'bilaterale'
    g, d = (bool(re.search('\\bgauche\\b', t)), bool(re.search('\\bdroite?\\b', t)))
    if g and d:
        return 'bilaterale'
    return 'gauche' if g else 'droite' if d else 'non_precisee'

def injection(texte):
    """Tolère les fautes (« injetcion », « ijection ») : un mot à ≥ 80 % de « injection » ou « contraste »."""
    t = normaliser(texte)
    mots = t.split()
    proches = [i for i, m in enumerate(mots) if len(m) > 5 and max(fuzz.ratio(m, 'injection'), fuzz.ratio(m, 'contraste'), fuzz.ratio(m, 'injecte')) >= 80]
    if not proches:
        return 'non_precisee'
    if any((i > 0 and mots[i - 1] == 'sans' for i in proches)):
        return 'non'
    return 'oui'

LLM_ACTIF = bool(os.environ.get('ANTHROPIC_API_KEY') or os.environ.get('ANTHROPIC_AUTH_TOKEN'))

compteur_llm = Counter()

try:
    cache_llm = json.loads(LLM_CACHE.read_text(encoding='utf-8'))
except (FileNotFoundError, json.JSONDecodeError):
    cache_llm = {}

_client = None

CONSIGNE_LLM = "Tu aides un centre d'imagerie médicale à identifier l'examen qu'un patient demande au téléphone.\nTu ne donnes aucun avis médical et tu ne juges pas si l'examen est adapté : tu fais seulement correspondre la phrase\ndu patient (transcrite automatiquement, elle peut contenir des erreurs) à l'un des examens candidats.\nRéponds par l'identifiant du candidat qui correspond. Si la phrase peut correspondre à plusieurs candidats et que rien\nne permet de trancher, réponds AMBIGU. Si aucun candidat ne correspond, réponds AUCUN."

def appeler_llm(texte, candidats):
    """Retourne (id_examen | 'AMBIGU' | 'AUCUN' | None si LLM indisponible, depuis_cache)."""
    ids = [c for c in candidats][:LLM_MAX_CANDIDATS]
    cle = hashlib.sha1(json.dumps([LLM_MODELE, texte, ids], ensure_ascii=False).encode()).hexdigest()
    if cle in cache_llm:
        compteur_llm['cache'] += 1
        return (cache_llm[cle], True)
    if not LLM_ACTIF:
        compteur_llm['indisponible'] += 1
        return (None, False)
    global _client
    import anthropic
    if _client is None:
        _client = anthropic.Anthropic()
    liste = '\n'.join((f"- {i} : {par_id[i]['nom_examen']} (formes : {par_id[i]['formes_orales'].replace('|', ' ; ')})" for i in ids))
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['id_examen'], 'properties': {'id_examen': {'type': 'string', 'enum': ids + ['AMBIGU', 'AUCUN']}}}
    try:
        r = _client.beta.messages.create(model=LLM_MODELE, max_tokens=2000, betas=['server-side-fallback-2026-07-01'], fallbacks='default', output_config={'effort': 'low', 'format': {'type': 'json_schema', 'schema': schema}}, system=CONSIGNE_LLM, messages=[{'role': 'user', 'content': f'Phrase du patient : « {texte} »\n\nCandidats :\n{liste}'}])
    except anthropic.RateLimitError:
        compteur_llm['erreur_debit'] += 1
        return (None, False)
    except anthropic.APIStatusError as e:
        print('Erreur API :', e.status_code, e.message)
        compteur_llm['erreur_api'] += 1
        return (None, False)
    except anthropic.APIConnectionError:
        compteur_llm['erreur_reseau'] += 1
        return (None, False)
    compteur_llm['appels'] += 1
    compteur_llm['jetons_entree'] += r.usage.input_tokens
    compteur_llm['jetons_sortie'] += r.usage.output_tokens
    if r.stop_reason == 'refusal':
        compteur_llm['refus'] += 1
        return (None, False)
    texte_json = next((b.text for b in r.content if b.type == 'text'))
    choix = json.loads(texte_json)['id_examen']
    cache_llm[cle] = choix
    LLM_CACHE.write_text(json.dumps(cache_llm, ensure_ascii=False, indent=1), encoding='utf-8')
    return (choix, False)

def confondables(a, b):
    return b in par_id[a]['confusions_frequentes'].split('|') or a in par_id[b]['confusions_frequentes'].split('|')

def question_clarification(candidats, type_):
    candidats = [c for c in candidats if c in par_id]
    noms = [par_id[c]['nom_examen'] for c in candidats[:4]]
    if type_ == 'examen' and len(noms) < 2:
        type_ = 'reformuler'
    if type_ == 'modalite':
        mods = sorted({par_id[c]['modalite'] for c in candidats})
        return f"De quel type d'examen s'agit-il : {', '.join(mods[:-1])} ou {mods[-1]} ?" if len(mods) > 1 else "Pouvez-vous préciser l'examen indiqué sur votre ordonnance ?"
    if type_ == 'region':
        return "Quelle partie du corps est concernée par l'examen ?"
    if type_ == 'reformuler':
        return "Pouvez-vous me lire l'intitulé de l'examen indiqué sur votre ordonnance ?"
    return 'Votre ordonnance indique-t-elle ' + ', '.join(noms[:-1]) + ' ou ' + noms[-1] + ' ?'

def identifier(texte, utiliser_llm=True, seuil=SEUIL_MOT):
    t0 = time.perf_counter()
    mots = canon(texte)
    mods = modalites_citees(mots)
    classement = classer_examens(mots, mods, seuil=seuil)
    sortie = {'texte': texte, 'modalites': sorted(mods), 'decision': None, 'id_examen': None, 'candidats': [], 'confiance': 0.0, 'source': 'gazetteer', 'question': None, 'top': [(i, s) for i, s, _, _ in classement[:3]]}

    def fin(decision, id_=None, candidats=(), confiance=0.0, source='gazetteer', type_q=None):
        sortie.update(decision=decision, id_examen=id_, candidats=list(candidats), confiance=round(confiance, 2), source=source)
        if type_q:
            sortie['question'] = question_clarification(list(candidats) or [c for c, *_ in classement[:3]], type_q)
        sortie['ms'] = round((time.perf_counter() - t0) * 1000, 2)
        return sortie
    if not classement or classement[0][1] < SCORE_MIN:
        if mods and len(mods) == 1:
            return fin('clarification_region', candidats=[f'modalite:{m}' for m in mods], type_q='region')
        return fin('reformulation', type_q='reformuler')
    best_id, best_s, best_len, best_forme = classement[0]
    classement = [classement[0]] + [c for c in classement[1:] if not (c[1] <= best_s and domine(c[3], best_forme))]
    egaux = [c for c, s, l, _ in classement if s == best_s and l == best_len]
    if len(egaux) > 1:
        type_q = 'modalite' if not mods and len({par_id[c]['modalite'] for c in egaux}) > 1 else 'examen'
        return fin('clarification_' + type_q, candidats=egaux, confiance=best_s / 100 / len(egaux), type_q=type_q)
    second = classement[1] if len(classement) > 1 else None
    ecart = best_s - second[1] if second else 100
    conf = best_s / 100
    proche_confondable = bool(second) and confondables(best_id, second[0]) and (ecart < 15)
    if proche_confondable:
        conf -= 0.15
    if not mods:
        conf -= 0.05
    if best_s >= SCORE_ACCEPTE and ecart >= ECART_MIN and (not proche_confondable):
        return fin('accepte', best_id, [best_id], conf)
    candidats = [c for c, s, _, _ in classement if s >= SCORE_MIN][:LLM_MAX_CANDIDATS]
    if utiliser_llm:
        choix, cache = appeler_llm(texte, candidats)
        if choix in candidats:
            return fin('accepte', choix, [choix], max(conf, 0.85), source='llm_cache' if cache else 'llm')
        if choix == 'AMBIGU':
            return fin('clarification_examen', candidats=candidats[:3], confiance=conf, source='llm', type_q='examen')
        if choix == 'AUCUN':
            return fin('reformulation', confiance=conf, source='llm', type_q='reformuler')
    return fin('clarification_examen', candidats=candidats[:3], confiance=conf, type_q='examen')

MODALITES_DISPONIBLES = {'Radiographie', 'Échographie', 'Scanner', 'IRM', 'Mammographie', 'Densitométrie', 'Radiologie spécialisée'}

def faisabilite(id_base, texte):
    inj = injection(texte)
    id_final = jumeau_injecte.get(id_base, id_base) if inj == 'oui' else id_base
    e = par_id[id_final]
    lat = lateralite(texte) if e['lateralite_applicable'] == 'oui' else 'na'
    questions = []
    if e['modalite'] not in MODALITES_DISPONIBLES:
        return {'id_examen': id_final, 'nom': e['nom_examen'], 'realisable': False, 'lateralite': lat, 'injection': inj, 'questions': [], 'action': 'transfert_humain', 'message': f"{e['nom_examen']} n'est pas réalisé(e) dans notre centre ; un conseiller va vous orienter."}
    if lat == 'non_precisee':
        questions.append("S'agit-il du côté droit, du côté gauche, ou des deux ?")
    if inj == 'non_precisee' and id_base in jumeau_injecte:
        questions.append('Votre ordonnance précise-t-elle un examen avec ou sans injection de produit de contraste ?')
    return {'id_examen': id_final, 'nom': e['nom_examen'], 'realisable': True, 'lateralite': lat, 'injection': inj, 'duree_min': int(e['duree_min']), 'consigne': e['consigne_logistique'], 'questions': questions, 'action': 'agent_virtuel_agenda' if not questions else 'completer'}

def bot_examen(texte, utiliser_llm=True):
    r = identifier(texte, utiliser_llm=utiliser_llm)
    if r['decision'] == 'accepte':
        f = faisabilite(r['id_examen'], texte)
        return {**r, **f, 'question': f['questions'][0] if f['questions'] else None}
    return {**r, 'action': 'clarification'}
