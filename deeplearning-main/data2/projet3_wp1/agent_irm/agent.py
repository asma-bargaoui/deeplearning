"""WP6 — Agent virtuel niveau 2 : collecte des informations, agenda simulé, confirmation.

Principes (cahier des charges) :
- **un seul appel LLM par tour**, sortie **JSON** (entités, sentiment, examen, réponse) ;
- l'examen éventuellement cité par le LLM est **revalidé par le gazetteer** (WP4) ;
- le **déroulé** (étapes, créneaux, récapitulatif) est piloté par le code : le LLM ne peut ni inventer un créneau ni
  répondre à une question de sécurité ;
- les **questions de sécurité pré-examen** suivent un **script fixe** ; toute réponse autre qu'un « non » clair
  déclenche un transfert humain : l'agent ne décide jamais seul ;
- sans clé API, les mêmes champs JSON sont produits par des **règles** (mode hors ligne, pour la démonstration).
"""
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from . import agenda
from . import bot

HERE = Path(__file__).resolve().parent.parent
LLM_MODELE = "claude-opus-5-5"
LLM_CACHE = HERE / "llm_cache_wp6.json"
LLM_ACTIF = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
compteur_llm = Counter()
try:
    _cache = json.loads(LLM_CACHE.read_text(encoding="utf-8"))
except (FileNotFoundError, json.JSONDecodeError):
    _cache = {}
_client = None

# ---------------------------------------------------------------------------------------------------------------
# Script fixe de sécurité pré-examen (jamais généré par le LLM)
# ---------------------------------------------------------------------------------------------------------------
Q_IRM = "Question de sécurité obligatoire : portez-vous un stimulateur cardiaque, un implant, une valve ou des éclats métalliques ?"
Q_GROSSESSE = "Question de sécurité obligatoire : êtes-vous enceinte, ou est-il possible que vous le soyez ?"
Q_CONTRASTE = "Question de sécurité obligatoire : avez-vous déjà eu une allergie à un produit de contraste ?"
RAYONS = {"Radiographie", "Scanner", "Mammographie", "Densitométrie", "Radiologie spécialisée"}


def script_securite(examen):
    q = []
    if examen["modalite"] == "IRM":
        q.append(Q_IRM)
    if examen["modalite"] in RAYONS:
        q.append(Q_GROSSESSE)
    if examen["avec_injection"] == "oui":
        q.append(Q_CONTRASTE)
    return q


# ---------------------------------------------------------------------------------------------------------------
# Extraction par règles (mode sans LLM, et filet de sécurité avec LLM)
# ---------------------------------------------------------------------------------------------------------------
MOIS = {m: i for i, m in enumerate(["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
                                     "septembre", "octobre", "novembre", "decembre"], 1)}


def norm(t):
    t = unicodedata.normalize("NFD", t.lower().replace("’", "'"))
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def oui_non(texte):
    t = norm(texte)
    non = re.search(r"\b(non|pas du tout|aucun|aucune|jamais|nan)\b", t)
    oui = re.search(r"\b(oui|ouais|exact|exactement|c'est ca|d'accord|ok|parfait|tout a fait|je confirme|bien sur|"
                    r"absolument|volontiers|ca me va|ca marche|entendu)\b", t)
    if non and not oui:
        return "non"
    if oui and not non:
        return "oui"
    return "incertain" if (oui or non) else None


def date_naissance(texte):
    t = norm(texte)
    m = re.search(r"\b(\d{1,2})[\s/.-](\d{1,2})[\s/.-](\d{4})\b", t)
    if m:
        j, mo, a = map(int, m.groups())
    else:
        m = re.search(r"\b(\d{1,2}|1er)\s+(" + "|".join(MOIS) + r")\s+(\d{4})\b", t)
        if not m:
            return None
        j, mo, a = (1 if m.group(1) == "1er" else int(m.group(1))), MOIS[m.group(2)], int(m.group(3))
    try:
        return date(a, mo, j).isoformat()
    except ValueError:
        return None


def telephone(texte):
    """Numéro tunisien à 8 chiffres (espaces, points, virgules ou tirets permis, +216 facultatif).
    Whisper écrit souvent un numéro dicté « 22, 111, 333 »."""
    t = re.sub(r"\b\d{1,2}[\s/.-]\d{1,2}[\s/.-]\d{4}\b", " ", texte)      # on retire une éventuelle date
    m = re.search(r"(?:\+216[\s.,-]*)?((?:\d[\s.,-]{0,2}){8})(?!\d)", t)
    if not m:
        return None
    chiffres = re.sub(r"\D", "", m.group(1))
    return chiffres if len(chiffres) == 8 else None


MOTS_PAS_NOM = {"madame", "monsieur", "mme", "m", "mon", "nom", "prenom", "est", "le", "la", "oui", "non", "bonjour",
                "je", "ne", "pas", "sais", "vous", "merci", "alors", "euh", "attendez", "pourquoi", "quoi", "comment",
                "suis", "c", "moi", "un", "une", "des", "de", "du", "rendez-vous", "irm", "scanner", "radio", "a", "et"}


def nom_prenom(texte):
    """« je m'appelle Sami Ben Ali », « c'est Ben Ali », ou une réponse courte « Sami Ben Ali »."""
    t = re.sub(r"[,.!?]", " ", texte).strip()
    m = re.search(r"(?:je m'appelle|mon nom est|c'est|au nom de)\s+(.+)", t, flags=re.I)
    morceau = m.group(1) if m else t
    morceau = re.split(r"\b(?:et|je suis née?|née? le|ne le|mon num\w*|t[ée]l[ée]phone)\b", morceau, flags=re.I)[0]
    mots = [w for w in morceau.split() if w.isalpha() or "-" in w]
    if any(norm(w) in MOTS_PAS_NOM - {"madame", "monsieur", "mme", "m"} for w in mots):
        return None, None                                         # une phrase, pas un nom
    mots = [w for w in mots if norm(w) not in MOTS_PAS_NOM]
    if not 2 <= len(mots) <= 4:
        return None, None
    return " ".join(w.capitalize() for w in mots[1:]), mots[0].capitalize()


def nom_complet(texte):
    """Tous les mots du nom, dans l'ordre dit (« Ben Ali » reste « Ben Ali »), pour la recherche d'un rendez-vous."""
    nom, prenom = nom_prenom(texte)
    if nom:
        return f"{prenom} {nom}"
    # nom de famille seul (« Trabelsi, née le 25/07/1992 ») : suffit avec la date de naissance
    debut = re.split(r"\b(?:et|je suis née?|née? le|ne le|\d)", re.sub(r"[,.!?]", " ", texte), flags=re.I)[0]
    m = re.search(r"(?:je m'appelle|mon nom est|c'est|au nom de)\s+(.+)", debut, flags=re.I)
    mots = [w for w in (m.group(1) if m else debut).split() if w.isalpha() and norm(w) not in MOTS_PAS_NOM]
    return mots[0].capitalize() if len(mots) == 1 and len(mots[0]) >= 3 else None


def preference(texte):
    t = norm(texte)
    jour = next((j for j in ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "demain"]
                 if re.search(rf"\b{j}\b", t)), None)
    moment = "matin" if re.search(r"\bmatin\b", t) else \
        "apres-midi" if re.search(r"apres-midi|apres midi|aprem|fin de journee|\bsoir\b", t) else None
    indifferent = bool(re.search(r"\b(peu importe|n'importe|indifferent|pas de preference|comme vous voulez|"
                                 r"le plus tot|au plus vite)\b", t))
    return jour, moment, indifferent


ORDINAUX = {"premier": 1, "premiere": 1, "deuxieme": 2, "second": 2, "seconde": 2, "troisieme": 3, "dernier": 3,
            "derniere": 3}
NOMBRES = {"un": 1, "1": 1, "deux": 2, "2": 2, "trois": 3, "3": 3}


def choix_creneau(texte, proposes):
    """« le deuxième », « numéro 2 », « 3 », ou le nom du jour d'un des créneaux proposés.
    Un « un » isolé dans une phrase (« je veux un créneau… ») n'est pas un choix."""
    if not proposes:
        return None
    t = norm(texte).strip(" .!?")
    for mot, k in ORDINAUX.items():
        if re.search(rf"\b{mot}\b", t) and k <= len(proposes):
            return k
    for mot, k in NOMBRES.items():
        if (t == mot or re.search(rf"\b(le|la|numero|n°|choix|option)\s+{mot}\b", t)) and k <= len(proposes):
            return k
    jours = [agenda.JOURS[datetime.fromisoformat(c["debut"]).weekday()] for c in proposes]
    trouves = [k for k, j in enumerate(jours, 1) if re.search(rf"\b{j}\b", t)]
    return trouves[0] if len(trouves) == 1 else None


def reference(texte):
    """Numéro de rendez-vous (« RDV-1001 », « rendez-vous 1001 », « numéro 1001 », ou « 1001 » dit seul).
    Une année de naissance (« 1980 ») n'est pas une référence."""
    t = norm(texte)
    m = re.search(r"\b(?:rdv|reference|numero|rendez-vous)(?: de rendez-vous)?\s*[-:n°]*\s*(1\d{3})\b", t) \
        or re.fullmatch(r"\s*(?:le\s+)?(1\d{3})\s*[.!]?\s*", t)
    return f"RDV-{m.group(1)}" if m else None


def action_rdv(texte):
    t = norm(texte)
    if re.search(r"\bannul\w*|\bsupprim\w*|\bne (pourrai|viendrai) pas\b", t):
        return "annuler"
    if re.search(r"\bdeplac\w*|\breport\w*|\bdecal\w*|\bchanger\b|\bmodifier\b|\bavancer\b|\bautre (jour|date|heure)", t):
        return "deplacer"
    if re.search(r"\bconfirm\w*|\bverifier\b|\bquelle heure\b|\btoujours\b|\bbien enregistre\b|\brappeler l'heure\b", t):
        return "confirmer"
    return None


def extraire_regles(texte, proposes=None):
    nom, prenom = nom_prenom(texte)
    jour, moment, indiff = preference(texte)
    return {"nom": nom, "prenom": prenom, "date_naissance": date_naissance(texte), "telephone": telephone(texte),
            "reference": reference(texte), "preference_jour": jour, "preference_moment": moment,
            "sans_preference": indiff, "choix_creneau": choix_creneau(texte, proposes), "oui_non": oui_non(texte),
            "action_rdv": action_rdv(texte)}


# ---------------------------------------------------------------------------------------------------------------
# L'appel LLM unique du tour (sortie JSON contrainte)
# ---------------------------------------------------------------------------------------------------------------
_NUL = lambda t: {"anyOf": [t, {"type": "null"}]}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["entites", "sentiment", "examen", "demande_humain", "hors_perimetre", "reponse"],
    "properties": {
        "entites": {"type": "object", "additionalProperties": False,
                    "required": ["nom", "prenom", "date_naissance", "telephone", "reference", "preference_jour",
                                 "preference_moment", "choix_creneau", "oui_non", "action_rdv"],
                    "properties": {
                        "nom": _NUL({"type": "string"}), "prenom": _NUL({"type": "string"}),
                        "date_naissance": _NUL({"type": "string", "description": "AAAA-MM-JJ"}),
                        "telephone": _NUL({"type": "string"}), "reference": _NUL({"type": "string"}),
                        "preference_jour": _NUL({"type": "string", "enum": ["lundi", "mardi", "mercredi", "jeudi",
                                                                            "vendredi", "samedi", "demain"]}),
                        "preference_moment": _NUL({"type": "string", "enum": ["matin", "apres-midi"]}),
                        "choix_creneau": _NUL({"type": "integer", "enum": [1, 2, 3]}),
                        "oui_non": _NUL({"type": "string", "enum": ["oui", "non", "incertain"]}),
                        "action_rdv": _NUL({"type": "string", "enum": ["annuler", "deplacer", "confirmer"]})}},
        "sentiment": {"type": "string", "enum": ["neutre", "positif", "inquiet", "frustre"]},
        "examen": _NUL({"type": "string"}),
        "demande_humain": {"type": "boolean"},
        "hors_perimetre": {"type": "boolean"},
        "reponse": {"type": "string"},
    },
}
CONSIGNE = """Tu es l'assistant téléphonique d'un centre d'imagerie médicale (données fictives). À chaque tour, tu
extrais les informations de la phrase du patient (transcription automatique, possibles erreurs) et tu écris "reponse" :
UNE courte phrase d'accusé de réception chaleureuse (exemples : « Merci Madame. », « Très bien, c'est noté. »,
« Je comprends, merci de votre patience. »), SANS poser de question, SANS proposer de date ni d'heure, SANS aucune
information ou avis médical : la suite du dialogue est gérée par le système.
- "examen" : l'examen d'imagerie cité par le patient, tel qu'il le dit, sinon null.
- "hors_perimetre" : true si le patient pose une question médicale (gravité, symptômes, résultats, choix d'examen,
  contre-indication) ou hors sujet.
- "demande_humain" : true s'il demande à parler à une personne.
- "choix_creneau" : 1, 2 ou 3 si le patient choisit l'un des créneaux proposés.
- Dates au format AAAA-MM-JJ. Mets null pour toute information absente : n'invente rien."""


def appeler_llm(texte, etape, dossier, derniere_question):
    """Retourne (dict JSON, source) ; source = 'llm', 'llm_cache' ou None si indisponible / erreur."""
    contexte = {k: v for k, v in dossier.items() if k in ("flux", "nom_examen", "etape", "creneaux_proposes_texte")}
    contenu = (f"Étape actuelle : {etape}\nDernière question posée par l'assistant : « {derniere_question} »\n"
               f"Dossier : {json.dumps(contexte, ensure_ascii=False)}\n\nPhrase du patient : « {texte} »")
    cle = hashlib.sha1((LLM_MODELE + CONSIGNE + contenu).encode("utf-8")).hexdigest()
    if cle in _cache:
        compteur_llm["cache"] += 1
        return _cache[cle], "llm_cache"
    if not LLM_ACTIF:
        compteur_llm["indisponible"] += 1
        return None, None
    global _client
    import anthropic
    if _client is None:
        _client = anthropic.Anthropic()
    try:
        r = _client.beta.messages.create(
            model=LLM_MODELE, max_tokens=2000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            system=CONSIGNE, messages=[{"role": "user", "content": contenu}])
    except anthropic.RateLimitError:
        compteur_llm["erreur_debit"] += 1
        return None, None
    except anthropic.APIStatusError as e:
        compteur_llm["erreur_api"] += 1
        print("Erreur API :", e.status_code, e.message)
        return None, None
    except anthropic.APIConnectionError:
        compteur_llm["erreur_reseau"] += 1
        return None, None
    compteur_llm["appels"] += 1
    compteur_llm["jetons_entree"] += r.usage.input_tokens
    compteur_llm["jetons_sortie"] += r.usage.output_tokens
    if r.stop_reason == "refusal":
        compteur_llm["refus"] += 1
        return None, None
    data = json.loads(next(b.text for b in r.content if b.type == "text"))
    _cache[cle] = data
    LLM_CACHE.write_text(json.dumps(_cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return data, "llm"


def analyser_tour(texte, etape, dossier, derniere_question, utiliser_llm=True):
    """L'unique analyse du tour : JSON (entités, sentiment, examen, réponse) + revalidation de l'examen.

    Règles et LLM sont fusionnés : les règles (déterministes) sont prioritaires pour les champs qu'elles trouvent,
    le LLM complète les autres. Pour le oui / non de sécurité, le cas le plus prudent l'emporte.
    """
    regles = extraire_regles(texte, dossier.get("proposes"))
    data, source = appeler_llm(texte, etape, dossier, derniere_question) if utiliser_llm else (None, None)
    if data is None:
        data = {"entites": {}, "sentiment": "neutre", "examen": None, "demande_humain": False, "hors_perimetre": False,
                "reponse": ""}
        source = "regles"
    ent = dict(data["entites"])
    for k, v in regles.items():
        if v not in (None, False):
            if k == "oui_non" and ent.get("oui_non") in ("oui", "incertain") and v == "non":
                v = "incertain"                                  # désaccord règles / LLM -> prudence
            ent[k] = v
    examen_valide = None
    if data.get("examen"):                                       # revalidation par le gazetteer
        r = bot.identifier(data["examen"], utiliser_llm=False)
        if r["decision"] == "accepte":
            examen_valide = r["id_examen"]
    return {**data, "entites": ent, "examen_valide": examen_valide, "source": source}


# ---------------------------------------------------------------------------------------------------------------
# L'agent : déroulé piloté par le code
# ---------------------------------------------------------------------------------------------------------------
CONSIGNES_TXT = {"aucune": "Aucune préparation particulière n'est nécessaire.",
                 "à jeun": "Merci de venir à jeun, sans manger depuis 6 heures.",
                 "vessie pleine": "Merci de venir vessie pleine : buvez un litre d'eau une heure avant."}


class AgentVirtuel:
    def __init__(self, utiliser_llm=True):
        agenda.initialiser(catalogue=bot.catalogue)
        self.utiliser_llm = utiliser_llm
        self.dossier = {"flux": None, "etape": None}
        self.derniere_question = ""
        self.historique = []

    # -------- démarrage
    def demarrer_nouveau(self, resultat_bot):
        """Appelé par le pipeline quand le bot (WP4) a accepté un examen. resultat_bot = bot.bot_examen(texte)."""
        e = bot.par_id[resultat_bot["id_examen"]]
        self.dossier.update(flux="nouveau", id_examen=e["id_examen"], nom_examen=e["nom_examen"], modalite=e["modalite"],
                            lateralite=resultat_bot.get("lateralite", "na"), injection=resultat_bot.get("injection"),
                            duree=int(e["duree_min"]), consigne=e["consigne_logistique"],
                            securite=script_securite(e), nom=None, prenom=None, date_naissance=None, telephone=None)
        return self._suite(f"Très bien, c'est noté : {e['nom_examen']}.")

    def demarrer_existant(self, texte):
        self.dossier.update(flux="existant", action=action_rdv(texte), ref=reference(texte), rdv=None, nom=None,
                            date_naissance=None)
        return self._suite("Je m'occupe de votre rendez-vous.")

    # -------- un tour
    def tour(self, texte):
        t0 = time.perf_counter()
        a = analyser_tour(texte, self.dossier["etape"], self.dossier, self.derniere_question, self.utiliser_llm)
        sortie = self._appliquer(texte, a)
        sortie.update(json_tour=a, ms=round((time.perf_counter() - t0) * 1000, 1))
        self.historique.append({"patient": texte, **{k: sortie[k] for k in ("reponse", "etape", "action")}})
        return sortie

    def _appliquer(self, texte, a):
        d, ent, etape = self.dossier, a["entites"], self.dossier["etape"]
        accuse = (a.get("reponse") or "").strip()
        if a.get("demande_humain"):
            return self._transfert("demande_patient", "Bien sûr, je vous passe un conseiller.")
        if a.get("hors_perimetre") and etape != "securite":
            return self._transfert("hors_perimetre", "Je ne peux pas répondre à cette question ; un conseiller va vous aider.")

        if etape == "lateralite":
            lat = bot.lateralite(texte)
            if lat != "non_precisee":
                d["lateralite"] = lat
        elif etape == "injection":
            inj = bot.injection(texte)
            on = ent.get("oui_non")
            if inj != "non_precisee":
                d["injection"] = inj
            elif re.search(r"\bavec\b", norm(texte)):
                d["injection"] = "oui"
            elif on == "non" or re.search(r"\bsans\b", norm(texte)):
                d["injection"] = "non"
            elif re.search(r"sais pas|aucune idee|je ne sais|pas sur|je vais regarder", norm(texte)):
                d["injection"] = "a_verifier"                    # le secrétariat vérifiera sur l'ordonnance
                accuse = "Pas de souci, le secrétariat vérifiera sur votre ordonnance."
            if d["injection"] == "oui":                         # version injectée de l'examen + question contraste
                id_inj = bot.jumeau_injecte.get(d["id_examen"])
                if id_inj:
                    e = bot.par_id[id_inj]
                    d.update(id_examen=id_inj, nom_examen=e["nom_examen"], duree=int(e["duree_min"]),
                             consigne=e["consigne_logistique"], securite=script_securite(e))
        elif etape == "securite":
            if ent.get("oui_non") != "non":                      # script fixe : seul un « non » clair permet de continuer
                return self._transfert("securite_positive",
                                       "Merci. Pour votre sécurité, un membre de l'équipe va vérifier ce point avec vous.")
            d["securite"] = d["securite"][1:]
        elif etape in ("identite", "identite_existant"):
            for k in ("nom", "prenom", "date_naissance", "telephone"):
                if ent.get(k) and not d.get(k):
                    d[k] = ent[k]
            if etape == "identite_existant":
                if ent.get("reference"):
                    d["ref"] = ent["reference"]
                if nom_complet(texte):
                    d["nom"] = nom_complet(texte)                # « Ben Ali » : nom de famille en deux mots
        elif etape == "preference":
            d["preference"] = (ent.get("preference_jour"), ent.get("preference_moment"))
        elif etape == "choix":
            k = ent.get("choix_creneau")
            if k:
                d["creneau"] = d["proposes"][k - 1]
            elif ent.get("preference_jour") or ent.get("preference_moment"):   # « plutôt mardi » : nouvelles propositions
                d["preference"] = (ent.get("preference_jour"), ent.get("preference_moment"))
                d["proposes"] = None
            elif ent.get("oui_non") == "non" or re.search(r"aucun|autre", norm(texte)):
                d["exclus"] = d.get("exclus", []) + [c["id"] for c in d["proposes"]]
                d["proposes"] = None
        elif etape == "action":
            d["action"] = ent.get("action_rdv")
        elif etape in ("confirmation", "confirmation_annulation"):
            on = ent.get("oui_non")
            if on == "oui":
                return self._finaliser()
            if on == "non":
                if etape == "confirmation_annulation":
                    return self._fin("D'accord, votre rendez-vous est maintenu. Bonne journée.")
                d.pop("creneau", None)
                d["exclus"] = d.get("exclus", []) + [c["id"] for c in d.get("proposes") or []]
                d["proposes"] = None
                accuse = "D'accord, je vous propose d'autres créneaux."
        return self._suite(accuse)

    # -------- prochaine étape (piloté par le code)
    def _suite(self, accuse=""):
        d = self.dossier
        if d["flux"] == "nouveau":
            e = bot.par_id[d["id_examen"]]
            if e["lateralite_applicable"] == "oui" and d.get("lateralite") in (None, "non_precisee"):
                return self._question("lateralite", "S'agit-il du côté droit, du côté gauche, ou des deux ?", accuse)
            if d["id_examen"] in bot.jumeau_injecte and d.get("injection") in (None, "non_precisee"):
                return self._question("injection",
                                      "Votre ordonnance précise-t-elle un examen avec ou sans injection de produit de contraste ?",
                                      accuse)
            if d["securite"]:
                return self._question("securite", d["securite"][0], accuse)
            if not (d.get("nom") and d.get("prenom")):
                return self._question("identite", "Pouvez-vous me donner votre prénom et votre nom ?", accuse)
            if not d.get("date_naissance"):
                return self._question("identite", "Quelle est votre date de naissance ?", accuse)
            if not d.get("telephone"):
                return self._question("identite", "Quel numéro de téléphone pouvons-nous utiliser pour le rappel par SMS ?",
                                      accuse)
            return self._creneaux(accuse)
        # flux existant
        if not d.get("rdv"):
            if d.get("ref") or (d.get("nom") and d.get("date_naissance")):
                d["rdv"] = agenda.chercher(d.get("ref"), d.get("nom"), d.get("date_naissance"))
                if not d["rdv"]:
                    d["echecs_recherche"] = d.get("echecs_recherche", 0) + 1
                    if d["echecs_recherche"] >= 2:
                        return self._transfert("dossier_introuvable", "Je ne retrouve pas ce rendez-vous ; un conseiller va vous aider.")
                    d.update(ref=None, nom=None, date_naissance=None)
                    return self._question("identite_existant", "Je ne trouve pas ce rendez-vous. Pouvez-vous me redonner "
                                          "votre numéro de rendez-vous, ou votre nom et votre date de naissance ?", accuse)
            if not d.get("rdv"):
                return self._question("identite_existant", "Pouvez-vous me donner votre numéro de rendez-vous, ou votre nom "
                                      "et votre date de naissance ?", accuse)
        r = d["rdv"]
        quand = agenda.en_toutes_lettres(r["debut"])
        if not d.get("action"):
            return self._question("action", f"J'ai bien votre rendez-vous : {r['nom_examen']}, le {quand}. Souhaitez-vous "
                                  "le confirmer, le déplacer ou l'annuler ?", accuse)
        if d["action"] == "confirmer":
            return self._fin(f"Votre rendez-vous {r['nom_examen']} est bien confirmé le {quand}. Bonne journée.", accuse)
        if d["action"] == "annuler":
            return self._question("confirmation_annulation", f"Vous souhaitez annuler votre rendez-vous {r['nom_examen']} du "
                                  f"{quand}. Est-ce bien cela ?", accuse)
        d.setdefault("modalite", r["salle"])
        d.setdefault("preference", (None, None))
        return self._creneaux(accuse)

    def _creneaux(self, accuse):
        d = self.dossier
        if "preference" not in d:
            return self._question("preference", "Avez-vous une préférence de jour, ou plutôt le matin ou l'après-midi ?", accuse)
        if d.get("creneau"):
            c = d["creneau"]
            if d["flux"] == "nouveau":
                cote = {"droite": ", côté droit", "gauche": ", côté gauche", "bilaterale": ", des deux côtés"}
                recap = (f"Je récapitule : {d['nom_examen']}" + cote.get(d.get("lateralite"), "")
                         + f", le {agenda.en_toutes_lettres(c['debut'])}, au nom de {d['prenom']} {d['nom']}. "
                           "Je confirme ce rendez-vous ?")
            else:
                recap = (f"Je déplace votre rendez-vous {d['rdv']['nom_examen']} au {agenda.en_toutes_lettres(c['debut'])}. "
                         "Je confirme ?")
            return self._question("confirmation", recap, accuse)
        if not d.get("proposes"):
            jour, moment = d["preference"]
            d["proposes"] = agenda.proposer(d["modalite"], jour, moment, exclure=d.get("exclus", []))
            if not d["proposes"]:
                return self._transfert("aucun_creneau", "Je n'ai plus de créneau disponible ; un conseiller va vous rappeler.")
        liste = " ; ".join(f"{k}, {agenda.en_toutes_lettres(c['debut'])}" for k, c in enumerate(d["proposes"], 1))
        d["creneaux_proposes_texte"] = liste
        return self._question("choix", f"Je vous propose : {liste}. Lequel vous convient ?", accuse)

    def _finaliser(self):
        d = self.dossier
        if d["flux"] == "existant" and d["action"] == "annuler":
            agenda.annuler(d["rdv"]["ref"])
            return self._fin(f"Votre rendez-vous {d['rdv']['ref']} est annulé. Bonne journée.")
        if d["flux"] == "existant":
            agenda.deplacer(d["rdv"]["ref"], d["creneau"]["id"])
            return self._fin(f"C'est fait : votre rendez-vous est déplacé au {agenda.en_toutes_lettres(d['creneau']['debut'])}. "
                             "Bonne journée.")
        try:
            ref = agenda.reserver(d["creneau"]["id"], d)
        except ValueError:
            d.pop("creneau")
            d["proposes"] = None
            return self._creneaux("Ce créneau vient d'être pris.")
        d["ref"] = ref
        return self._fin(f"C'est confirmé. Votre numéro de rendez-vous est le {ref[4:]}. "
                         f"{CONSIGNES_TXT.get(d['consigne'], '')} Merci d'arriver 15 minutes en avance avec votre "
                         "ordonnance. Vous recevrez un SMS de rappel. Bonne journée.")

    # -------- sorties
    MAX_REPETITIONS = 3

    def _question(self, etape, question, accuse=""):
        """Pose la question de l'étape ; la même question posée 3 fois sans progrès -> transfert humain."""
        self.repetitions = getattr(self, "repetitions", Counter())
        self.repetitions[question] += 1
        if self.repetitions[question] > self.MAX_REPETITIONS:
            return self._transfert("incomprehension", "Je préfère vous passer un conseiller pour finaliser votre demande.")
        self.dossier["etape"] = etape
        self.derniere_question = question
        return {"reponse": (accuse + " " + question).strip(), "etape": etape, "action": "continuer"}

    def _fin(self, message, accuse=""):
        self.dossier["etape"] = "termine"
        return {"reponse": (accuse + " " + message).strip(), "etape": "termine", "action": "fin"}

    def _transfert(self, raison, message):
        self.dossier["etape"] = "transfert"
        return {"reponse": message, "etape": "transfert", "action": "transfert", "raison": raison}
