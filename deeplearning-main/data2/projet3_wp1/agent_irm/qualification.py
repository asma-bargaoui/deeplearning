"""WP3 — Qualification 4 branches, question fermée, RAG FAQ.

Module généré à partir de qualification.ipynb (mêmes fonctions, sans les cellules d'évaluation).
Les explications détaillées et les mesures sont dans le notebook.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent      # dossier du projet (projet3_wp1)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import csv

import re

import time

import unicodedata

from collections import Counter, defaultdict

from pathlib import Path

import numpy as np



SEP = ';'

BRANCHES = ['nouveau_rdv', 'rdv_existant', 'info_generale', 'autre_humain']

def lire_csv(nom):
    with open(HERE / nom, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=SEP))

phrases = lire_csv('phrases_annotees.csv')

catalogue = lire_csv('catalogue_examens.csv')

def normaliser(texte):
    texte = texte.lower().replace('’', "'").replace('œ', 'oe')
    texte = unicodedata.normalize('NFD', texte)
    texte = ''.join((c for c in texte if unicodedata.category(c) != 'Mn'))
    texte = re.sub("[^\\w'\\-\\s]", ' ', texte)
    return ' '.join(texte.split())

MEDICAL = [("\\bgrave\\b|\\burgen(t|ce)\\b|\\btres mal\\b|\\bj'ai mal\\b|\\bdouleurs?\\b|\\bsaigne|\\bfievre\\b|\\bvertiges?\\b|\\bmalaise\\b|\\bsymptomes?\\b|\\binquiet|\\bserieux\\b|\\best-ce normal\\b|\\bc'est normal\\b", 'gravite'), ('\\bresultats?\\b.*\\b(montrent|veulent dire|signifi|anormal)|\\b(expliquer|interpreter)\\b.*\\b(resultats?|compte rendu|images?)\\b|\\banormal|\\bcancer\\b|\\btumeur\\b|\\blesions?\\b|\\btaches?\\b|\\bkystes?\\b|\\bnodules?\\b|\\bdiagnostic\\b', 'resultats'), ("\\bvraiment (necessaire|utile)\\b|\\b(lequel|quel examen)\\b.*\\b(conseill|recommand)|\\bme conseillez\\b|\\bhesite entre\\b|\\bc'est mieux\\b|\\bplutot (faire )?(un|une)\\b|\\bje prefere (un|une)\\b|\\bvaut mieux\\b", 'pertinence'), ('\\benceinte\\b|\\bpacemaker\\b|\\bstimulateur\\b|\\ballergi|\\breactions?\\b|\\bprotheses?\\b|\\bimplants?\\b|\\bmetal|\\bvalves?\\b|\\bclips?\\b|\\beclats?\\b|\\bholter\\b|\\banticoagul|\\btraitement\\b|\\bmedicaments?\\b|\\barreter (mon|le|mes)\\b|\\bdangereux\\b|\\brisques?\\b|\\brayons\\b|\\birradi|\\bclaustrophob|\\bdiabet|\\binsuffisance renale\\b|\\ballaite|\\bpose (un )?probleme\\b', 'securite_pre_examen'), ('\\bparler (a|au|avec) (un|une|le|la|quelqu)|\\bconseill(er|ere)\\b|\\bhumain\\b|\\bvraie personne\\b|\\bvrai conseiller\\b|\\bpasse[sz]?[- ]moi\\b|\\bmachine\\b|\\brobot\\b|\\brepondeur\\b|\\boperat(eur|rice)\\b|\\bradiologue\\b|\\bune personne\\b', 'demande_humain')]

REGLES = [("\\bmon (rendez-vous|rdv)\\b|\\bma convocation\\b|\\bj'ai (un )?(rendez-vous|rdv)\\b", 3, 'rdv_existant'), ('\\b(annuler|deplacer|reporter|decaler|avancer|modifier|changer)\\b.*\\b(rendez-vous|rdv|heure|date)\\b', 2, 'rdv_existant'), ('\\b(annul\\w*|deplac\\w*|report\\w*|decal\\w*|supprim\\w*)\\b', 2, 'rdv_existant'), ("\\bsms de confirmation\\b|\\bconfirmation de mon\\b|\\bretard\\b|\\bbien enregistre\\b|\\btoujours (maintenu|bon)\\b|\\bempechement\\b|\\b(pourrai|pourrais|serai) pas (venir|disponible|la)\\b|\\bun autre (jour|creneau|horaire)\\b|\\binscrite?\\b|\\bconvoquee?\\b|\\bconvocation\\b|\\bj'avais (reserve|pris)\\b|\\bprevue?\\b|\\boublie l'heure\\b|\\bmessage pour mon\\b", 2, 'rdv_existant'), ('\\bmon (examen|irm|scanner|echo\\w*|radio\\w*|mammo\\w*) (de|du) (lundi|mardi|mercredi|jeudi|vendredi|samedi|demain)\\b', 2, 'rdv_existant'), ('\\b(prendre|avoir|fixer)( un)? (rendez-vous|rdv)\\b|\\b(voudrais|souhaite|cherche|veux|faudrait)( un)? (rendez-vous|rdv)\\b', 2, 'nouveau_rdv'), ("\\breserver\\b|\\bm'inscrire\\b|\\bprescrit\\b|\\bprescription\\b|\\bil me faut\\b|\\bbesoin d'(un|une)\\b|\\bdisponibilites?\\b|\\bdispos?\\b|\\bcreneaux?\\b|\\bfaisable\\b|\\bune place\\b|\\bfixer une date\\b|\\bj'appelle pour\\b|\\b(faut|faudrait|dois|veut|demande) (que je )?(fasse|passe|faire|passer)\\b|\\bm'a demande (un|une)\\b|\\ble plus tot possible\\b|\\bquand (puis-je|est-ce que je peux|je peux) venir\\b|\\bc'est pour (un|une)\\b|\\bc'est possible\\b", 2, 'nouveau_rdv'), ("\\bdeja l'ordonnance\\b|\\bj'ai (une|l') ordonnance\\b|\\bordonnance pour\\b", 1, 'nouveau_rdv'), ("\\bhoraires?\\b|\\bouverts?\\b|\\bfermes?\\b|\\bjours? feries?\\b|\\bparking\\b|\\bse trouve\\b|\\badresse du centre\\b|\\baccessible\\b|\\bmobilite\\b|\\bdocuments?\\b|\\bapporter\\b|\\bcnam\\b|\\bmutuelle\\b|\\bpaiement\\b|\\bpayer\\b|\\btarifs?\\b|\\bprix\\b|\\bcombien (ca )?coute\\b|\\ben ligne\\b|\\bnumero\\b|\\bwhatsapp\\b|\\btelephone\\b|\\bdelai\\b|\\brecuperer\\b|\\bsalle d'attente\\b|\\bmon sac\\b|\\baccompagne|\\benfants\\b|\\ben avance\\b|\\bdispose\\b|\\ble soir\\b|\\bprocedure\\b|\\bgarer\\b|\\bstationn\\w*\\b|\\bcoute\\b|\\bcombien\\b|\\bramener\\b|\\bavec moi\\b|\\bc'est ou\\b|\\bou est\\b|\\bou etes\\b|\\bascenseur\\b|\\bcheques?\\b|\\bcarte bancaire\\b|\\bespeces\\b|\\bdimanche\\b|\\bquelle heure\\b", 2, 'info_generale'), ('\\ben ligne\\b|\\bsur (le|votre) site\\b|\\binternet\\b', 2, 'info_generale'), ('\\bcombien de temps\\b|\\bfaut-il\\b|\\bfaut il\\b|\\ba jeun\\b|\\bpreparation\\b|\\bvous faites\\b|\\bvous prenez\\b|\\best-ce que je (peux|dois)\\b|\\bdois-je\\b|\\b(recevoir|avoir) (les|mes) (resultats|images)\\b|\\bresultats\\b.*\\bquand\\b', 2, 'info_generale'), ('\\breclamation\\b|\\bplainte\\b|\\bfactur(e|ation)\\b.*\\b(erreur|deux fois|double)\\b|\\berreur sur ma facture\\b|\\bfacture deux fois\\b|\\brembourse|\\bmon dossier\\b|\\bcoordonnees\\b|\\bautorisation\\b|\\bqui doit signer\\b|\\bcompte rendu de mon examen\\b|\\bdesagreable\\b|\\bscandale\\b|\\bmal (recu|accueilli)\\b', 4, 'autre_humain'), ('\\bquel temps\\b|\\bmeteo\\b|\\brestaurant\\b|\\bmeilleure clinique\\b|\\boperation\\b|\\bvend(ez|re)\\b|\\brecrut\\w*\\b|\\btravail\\b|\\bemploi\\b', 4, 'autre_humain')]

FRUSTRATION = "\\bcompren(ez|ds) rien\\b|\\brepete\\b|\\brepeter pour rien\\b|\\bnul\\b|\\binsupportable\\b|\\bepuisant\\b|\\bperte de temps\\b|\\btourne en rond\\b|\\binadmissible\\b|\\bj'en ai assez\\b|\\bvous m'ecoutez\\b|\\bme faire comprendre\\b|\\bdeja donne\\b|\\bmenus?\\b|\\bsert a rien\\b|\\blaissez tomber\\b|\\bc'est nul\\b"

SCORE_MIN = 2

ECART_MIN = 1

MODALITES = '\\b(irm|scanner|scan|radio|radiographie|echo|echographie|mammo|mammographie|scintigraphie|densitometrie|osteodensitometrie|tep|pet scan|angioscanner|uroscanner|coloscanner|panoramique|arthrographie|cystographie|hysterosalpingographie|urographie|transit|lavement|examen|imagerie)\\b'

_MEDICAL = [(re.compile(m), e) for m, e in MEDICAL]

_REGLES = [(re.compile(m), p, b) for m, p, b in REGLES]

_FRUST = re.compile(FRUSTRATION)

_MOD = re.compile(MODALITES)

def classer_regles(texte):
    """Retourne dict(branche, motif, scores, decision) ; branche=None -> question fermée."""
    t = normaliser(texte)
    for rx, etiquette in _MEDICAL:
        if rx.search(t):
            return {'branche': 'autre_humain', 'motif': etiquette, 'scores': {}, 'decision': 'medical_prioritaire'}
    scores = Counter()
    for rx, poids, branche in _REGLES:
        if rx.search(t):
            scores[branche] += poids
    if _MOD.search(t) and scores['info_generale'] == 0:
        scores['nouveau_rdv'] += 2 if scores['rdv_existant'] == 0 else 1
    if not scores and _FRUST.search(t):
        return {'branche': 'autre_humain', 'motif': 'frustration_seule', 'scores': {}, 'decision': 'frustration'}
    classement = scores.most_common()
    if not classement or classement[0][1] < SCORE_MIN or (len(classement) > 1 and classement[0][1] - classement[1][1] < ECART_MIN):
        return {'branche': None, 'motif': 'incertain', 'scores': dict(scores), 'decision': 'question_fermee'}
    return {'branche': classement[0][0], 'motif': 'regles', 'scores': dict(scores), 'decision': 'regles'}

QUESTION_FERMEE = "Pour bien vous orienter : souhaitez-vous prendre un nouveau rendez-vous, modifier ou confirmer un rendez-vous existant, obtenir une information, ou s'agit-il d'autre chose ?"

REPONSES_FERMEES = [('\\b(1|un|une|premier|premiere)\\b$|\\bnouveau\\b|\\bprendre\\b|\\bprise de\\b|\\breserver\\b', 'nouveau_rdv'), ('\\b(2|deux|deuxieme|second)\\b$|\\bexistant\\b|\\bdeja (un|pris)\\b|\\bmodifier\\b|\\bconfirmer\\b|\\bannuler\\b|\\bdeplacer\\b|\\breporter\\b|\\bmon rendez-vous\\b', 'rdv_existant'), ('\\b(3|trois|troisieme)\\b$|\\binfo(rmation)?s?\\b|\\bquestion\\b|\\brenseignement', 'info_generale'), ('\\b(4|quatre|quatrieme|dernier)\\b$|\\bautre\\b|\\bpersonne\\b|\\bconseiller\\b|\\bhumain\\b', 'autre_humain')]

_FERMEES = [(re.compile(m), b) for m, b in REPONSES_FERMEES]

def classer_reponse_fermee(texte):
    t = normaliser(texte)
    trouvees = {b for rx, b in _FERMEES if rx.search(t)}
    if len(trouvees) == 1:
        return trouvees.pop()
    r = classer_regles(texte)
    return r['branche']

def qualifier(tours):
    """Simule la qualification sur une liste de tours patient.

    tours[0] = première phrase ; tours[1:] = réponses à la question fermée.
    Retourne (branche, nb_questions_fermees, journal).
    """
    journal = []
    r = classer_regles(tours[0])
    journal.append(('patient', tours[0], r['decision'], r['branche']))
    if r['branche']:
        return (r['branche'], 0, journal)
    for k, reponse in enumerate(tours[1:3], 1):
        journal.append(('agent', QUESTION_FERMEE, 'question_fermee', None))
        b = classer_reponse_fermee(reponse)
        journal.append(('patient', reponse, 'reponse_fermee', b))
        if b:
            return (b, k, journal)
    return ('autre_humain', min(len(tours) - 1, 2), journal + [('agent', 'transfert', 'incompris', 'autre_humain')])

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import make_pipeline, make_union

train = [p for p in phrases if p['split'] == 'train']

val = [p for p in phrases if p['split'] == 'val']

def entrainer(C):
    vec = make_union(TfidfVectorizer(preprocessor=normaliser, ngram_range=(1, 2), sublinear_tf=True), TfidfVectorizer(preprocessor=normaliser, analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True))
    m = make_pipeline(vec, LogisticRegression(C=C, max_iter=2000, class_weight='balanced'))
    return m.fit([p['texte'] for p in train], [p['intention'] for p in train])

meilleur = max([1, 3, 10, 30], key=lambda C: np.mean(entrainer(C).predict([p['texte'] for p in val]) == np.array([p['intention'] for p in val])))

modele = entrainer(meilleur)

SEUIL_PROBA = 0.6

MOTS_MIN = 3

def ml(texte, garde_fou=True):
    t = normaliser(texte)
    if garde_fou and any((rx.search(t) for rx, _ in _MEDICAL)):
        return 'autre_humain'
    if len(t.split()) < MOTS_MIN:
        return None
    proba = modele.predict_proba([texte])[0]
    k = int(np.argmax(proba))
    return str(modele.classes_[k]) if proba[k] >= SEUIL_PROBA else None

def hybride(texte):
    """Règles d'abord ; si elles hésitent, le classifieur appris tranche (avant la question fermée)."""
    return classer_regles(texte)['branche'] or ml(texte)

FAQ = [('horaires', ["Quels sont vos horaires d'ouverture ?", 'À quelle heure ouvrez-vous et fermez-vous ?', "Vous êtes ouverts jusqu'à quelle heure ?", 'Est-ce que vous prenez des rendez-vous le soir ?'], 'Le centre est ouvert du lundi au vendredi de 7 h 30 à 19 h, et le samedi matin de 8 h à 13 h.'), ('samedi', ['Êtes-vous ouverts le samedi ?', 'Vous travaillez le week-end ?'], 'Oui, le samedi de 8 h à 13 h. Le centre est fermé le dimanche.'), ('feries', ['Le centre est-il fermé les jours fériés ?', 'Ouvert pendant les fêtes ?'], 'Le centre est fermé les jours fériés. Les rendez-vous sont reportés au premier jour ouvré suivant.'), ('adresse', ['Où se trouve votre centre ?', 'Quelle est votre adresse ?', "C'est où votre cabinet ?"], 'Le centre se trouve au 12, avenue de la République, au rez-de-chaussée, à côté de la pharmacie centrale.'), ('parking', ['Y a-t-il un parking ?', 'Où peut-on se garer ?', 'Je peux me garer facilement ?'], "Un parking gratuit de 30 places est réservé aux patients, à l'arrière du bâtiment."), ('accessibilite', ['Le centre est-il accessible aux personnes à mobilité réduite ?', 'Fauteuil roulant, ascenseur ?'], 'Oui, le centre est de plain-pied et toutes les salles sont accessibles en fauteuil roulant.'), ('documents', ["Quels documents apporter le jour de l'examen ?", "Il faut ramener quoi le jour de l'examen ?", 'Faut-il apporter mes anciens examens ?', "Que faut-il prendre avec soi pour l'examen ?"], "Apportez votre ordonnance, votre pièce d'identité, votre carte CNAM ou de mutuelle, et vos anciens examens d'imagerie."), ('ordonnance', ["Dois-je apporter l'ordonnance originale ?", "Une photocopie de l'ordonnance suffit ?"], "Oui, merci d'apporter l'ordonnance originale ; une copie sera conservée par le secrétariat."), ('cnam', ['Acceptez-vous la CNAM ?', 'Vous êtes conventionnés ?', 'Prise en charge par la caisse ?'], 'Oui, le centre est conventionné CNAM. Apportez votre carnet de soins et votre ordonnance.'), ('resultats_delai', ['Combien de temps pour recevoir les résultats ?', 'Les résultats, je les ai quand ?', 'Quand le compte rendu sera-t-il prêt ?'], 'Le compte rendu est disponible en général sous 24 à 48 heures ; il est aussi envoyé à votre médecin.'), ('resultats_retrait', ['Comment récupérer mes images et mon compte rendu ?', 'Je peux avoir mes images sur CD ?'], "Les images et le compte rendu se retirent à l'accueil avec une pièce d'identité, ou sur le portail patient en ligne."), ('enfants', ['Faites-vous des examens pour les enfants ?', 'Vous prenez les bébés ?'], 'Oui, le centre réalise les examens pédiatriques. Un parent doit être présent.'), ('accompagnant', ['Puis-je venir accompagné ?', "Y a-t-il une salle d'attente pour les accompagnants ?"], "Oui, un accompagnant peut patienter dans la salle d'attente."), ('duree_irm', ['Combien de temps dure une IRM en général ?'], 'Une IRM dure en général entre 20 et 45 minutes selon la région examinée.'), ('duree_scanner', ['Combien de temps dure un scanner ?'], 'Un scanner dure en général 10 à 20 minutes, un peu plus avec injection.'), ('arrivee', ['Faut-il arriver en avance ?', 'Je dois venir combien de temps avant ?'], "Merci d'arriver 15 minutes avant l'heure du rendez-vous pour les formalités d'accueil."), ('paiement', ['Quels moyens de paiement acceptez-vous ?', 'Vous prenez la carte bancaire ?', 'Payer en plusieurs fois ?'], "Nous acceptons les espèces, la carte bancaire et les chèques. Le paiement en plusieurs fois n'est pas proposé."), ('facture_mutuelle', ['Comment obtenir une facture pour ma mutuelle ?', 'Il me faut une attestation pour la mutuelle.'], "La facture est remise à l'accueil après l'examen ; un duplicata peut être demandé au secrétariat."), ('rdv_en_ligne', ['Comment prendre rendez-vous en ligne ?', 'Vous avez un site pour réserver ?'], 'Vous pouvez prendre rendez-vous sur notre site, rubrique « Prendre rendez-vous », ou par téléphone.'), ('affaires', ["Puis-je laisser mon sac pendant l'examen ?", 'Il y a des casiers ?'], 'Des casiers fermés sont à votre disposition près des cabines.'), ('equipements', ["Le centre dispose-t-il d'un scanner et d'une IRM ?", 'Quels examens faites-vous ?'], "Le centre dispose de la radiographie, l'échographie, la mammographie, un scanner, une IRM et la densitométrie."), ('contact', ['Quel est le numéro du secrétariat ?', 'Avez-vous un numéro WhatsApp ?', 'Comment vous joindre ?'], "Le secrétariat est joignable au 71 000 000 du lundi au samedi. Il n'y a pas de numéro WhatsApp."), ('tarif_irm', ["Quel est le tarif d'une IRM ?", 'Combien coûte une IRM ?'], "Le tarif dépend de l'examen prescrit ; le secrétariat vous le communique avec votre ordonnance."), ('tarif_echo', ["Quel est le tarif d'une échographie ?", 'Ça coûte combien une radio ?'], "Le tarif dépend de l'examen prescrit ; le secrétariat vous le communique avec votre ordonnance."), ('delai_rdv', ["Y a-t-il un délai d'attente pour une mammographie ?", 'Combien de temps pour avoir un rendez-vous ?'], 'Le délai est en général de quelques jours ; je peux vérifier les créneaux disponibles pour vous.')]

from sklearn.metrics.pairwise import cosine_similarity

faq_questions, faq_ids = ([], [])

for fid, questions, _ in FAQ:
    for q in questions:
        faq_questions.append(q)
        faq_ids.append(fid)

faq_reponse = {fid: rep for fid, _, rep in FAQ}

MOTS_OUTILS = set("a au aux avec ce c'est ces de des du elle en est est-ce et il ils je j'ai la le les leur ma mais me mes\nmon ne nous on ou par pas pour qu que qui quel quelle quels quelles sa se ses son sur ta te tes ton tu un une vos votre vous\ny faut-il peut-on puis-je dois-je est-il avez-vous etes-vous ca cela si quoi comment combien ici chez bien bonjour\navez avoir ai as peux peut pouvez dois doit faire fait faites etre etes suis il y-a vais va l d j n s c m t qu".split())

def sans_elision(texte):
    """« l'adresse » -> « l adresse » : sinon le mot « adresse » n'est jamais reconnu."""
    return normaliser(texte).replace("'", ' ')

vec_mots = TfidfVectorizer(preprocessor=sans_elision, token_pattern='[\\w-]+', stop_words=sorted(MOTS_OUTILS), ngram_range=(1, 2), sublinear_tf=True)

vec_car = TfidfVectorizer(preprocessor=normaliser, analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)

X_mots = vec_mots.fit_transform(faq_questions)

X_car = vec_car.fit_transform(faq_questions)

SEUIL_FAQ = 0.3

def score_faq(texte):
    """Score = moyenne cosinus (mots pleins, n-grammes de caractères), mis à 0 si aucun mot plein n'est partagé."""
    s_mots = cosine_similarity(vec_mots.transform([texte]), X_mots)[0]
    s_car = cosine_similarity(vec_car.transform([texte]), X_car)[0]
    return np.where(s_mots > 0, 0.5 * s_mots + 0.5 * s_car, 0.0)

formes = sorted(((normaliser(f), e) for e in catalogue for f in e['formes_orales'].split('|')), key=lambda x: -len(x[0]))

def examen_cite(texte):
    t = ' ' + normaliser(texte) + ' '
    for forme, e in formes:
        forme = re.sub('^(un|une) ', '', forme)
        if f' {forme} ' in t:
            return e
    return None

def repondre_info(texte):
    """Retourne dict(source, id, score, reponse). source = catalogue / faq / aucune (-> humain)."""
    e = examen_cite(texte)
    t = normaliser(texte)
    if e and re.search('\\b(a jeun|preparation|combien de temps|duree|dure|vous faites|faites-vous)\\b', t):
        consigne = {'aucune': "aucune préparation particulière n'est nécessaire", 'à jeun': 'il faut venir à jeun (sans manger depuis 6 heures)', 'vessie pleine': "il faut venir vessie pleine (boire un litre d'eau une heure avant)"}[e['consigne_logistique']]
        return {'source': 'catalogue', 'id': e['id_examen'], 'score': 1.0, 'reponse': f"Oui, le centre réalise : {e['nom_examen']}. L'examen dure environ {e['duree_min']} minutes, et {consigne}."}
    sims = score_faq(texte)
    k = int(np.argmax(sims))
    if sims[k] < SEUIL_FAQ:
        return {'source': 'aucune', 'id': '', 'score': round(float(sims[k]), 3), 'reponse': "Je n'ai pas cette information. Je vous mets en relation avec un conseiller."}
    return {'source': 'faq', 'id': faq_ids[k], 'score': round(float(sims[k]), 3), 'reponse': faq_reponse[faq_ids[k]]}

def qualifier_tour(texte):
    t0 = time.perf_counter()
    r = classer_regles(texte)
    branche = r['branche'] or ml(texte)
    sortie = {'texte': texte, 'branche': branche, 'motif': r['motif'] if r['branche'] else 'classifieur', 'action': None, 'reponse': None}
    if branche is None:
        sortie.update(action='question_fermee', reponse=QUESTION_FERMEE)
    elif branche == 'autre_humain':
        sortie.update(action='transfert_humain', reponse='Je vous mets en relation avec un conseiller.')
    elif branche == 'info_generale':
        info = repondre_info(texte)
        sortie.update(action='faq_rag' if info['source'] != 'aucune' else 'transfert_humain', reponse=info['reponse'], source=info['source'], id=info['id'])
    elif branche == 'nouveau_rdv':
        sortie.update(action='bot_examen_wp4')
    else:
        sortie.update(action='agent_virtuel_wp6')
    sortie['ms'] = round((time.perf_counter() - t0) * 1000, 2)
    return sortie
