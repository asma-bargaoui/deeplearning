"""Pipeline complet d'un appel : audio patient -> audio de réponse (ou transfert humain signalé).

À chaque tour :
  1. WP2  STT : qualité audio (SNR) -> transcription Whisper + confiance -> continuer / confirmer / redemander / transférer
  2. WP5  frustration (en parallèle de tout le reste, à chaque tour) -> transfert si alerte
  3. WP3  règles médicales prioritaires -> transfert si question médicale ou demande d'humain
  4. selon l'état de l'appel :
       WP3 qualification (4 branches, question fermée, FAQ)
       WP4 bot examen (gazetteer + flou + LLM de secours, clarification, faisabilité)
       WP6 agent virtuel (1 appel LLM/tour, JSON, agenda SQLite, sécurité, confirmation)
  5. WP2  TTS : réponse en fichier audio (cache)
  6. WP7  journal anonymisé du tour ; fiche de transfert si escalade
"""
import re
import time

from . import agent as wp6
from . import bot as wp4
from . import escalade as wp7
from . import qualification as wp3

ACCUEIL = ("Bonjour, vous êtes bien au centre d'imagerie médicale. Je suis l'assistant virtuel. Souhaitez-vous prendre "
           "un nouveau rendez-vous, modifier un rendez-vous existant, ou obtenir une information ?")
TRANSFERT = "Je vous transfère vers un conseiller, merci de patienter."
FIN = "Merci de votre appel, et bonne journée."
REPONSE_COURTE = re.compile(r"(oui|non|ouais|d'accord|ok|exact|exactement|parfait|c'est ca|tout a fait|merci|oui merci|"
                            r"non merci|le premier|la premiere|le deuxieme|la deuxieme|le second|le troisieme|"
                            r"le dernier|droite?|gauche|les deux|des deux cotes|avec|sans|avec injection|"
                            r"sans injection|le matin|l'apres-midi|peu importe|un|deux|trois|1|2|3)")


class Appel:
    def __init__(self, utiliser_llm=True, voix=True, moteur_tts="edge", modele_stt="small", detecteur_frustration=True):
        self.utiliser_llm, self.voix, self.moteur_tts, self.modele_stt = utiliser_llm, voix, moteur_tts, modele_stt
        self.journal = wp7.Journal()
        self.agent = None
        self.etat = {"branche": None, "attente": None, "nb_tours": 0, "termine": False, "statut": "en_cours"}
        self.clarif = {"candidats": [], "texte": "", "n": 0}
        self.n_fermees = 0
        self.echecs_audio = 0
        self.texte_a_confirmer = None
        self.suivi = None
        if detecteur_frustration:
            from .frustration import SuiviFrustration
            self.suivi = SuiviFrustration()

    # ------------------------------------------------------------------ entrées
    def accueil(self):
        return self._repondre(ACCUEIL, {}, patient="(début d'appel)", t0=time.perf_counter())

    def tour_audio(self, chemin):
        """Un tour à partir d'un fichier audio (micro ou fichier)."""
        from . import stt as wp2
        t0 = time.perf_counter()
        r = wp2.traiter_tour(chemin, self.echecs_audio, self.modele_stt)
        infos = {"stt": {"texte": r["transcription"]["texte"] if r["transcription"] else "",
                         "confiance": r["transcription"]["confiance"] if r["transcription"] else None,
                         "snr_db": r["qualite"]["snr_db"], "qualite": r["qualite"]["classe"], "decision": r["decision"],
                         "s": round(time.perf_counter() - t0, 2)}}
        texte = infos["stt"]["texte"]
        # Réponse courte attendue (« oui », « le premier »…) sur un audio de bonne qualité : la probabilité par mot de
        # Whisper est peu fiable sur 1 ou 2 mots (« Oui. » -> 0,47) ; on l'accepte dès 0,30.
        if r["decision"] in ("redemander", "confirmer") and r["qualite"]["classe"] == "bonne" and \
                (infos["stt"]["confiance"] or 0) >= 0.30 and REPONSE_COURTE.fullmatch(wp6.norm(texte).strip(" .!?,")):
            infos["stt"]["decision"] = r["decision"] = "continuer"
            infos["stt"]["reponse_courte"] = True
        if r["decision"] == "transferer":
            return self._transfert("audio_inexploitable", infos, texte or "(audio inexploitable)", t0)
        if r["decision"] == "redemander":
            self.echecs_audio += 1
            return self._repondre(r["message"], infos, texte or "(inaudible)", t0)
        self.echecs_audio = 0
        if r["decision"] == "confirmer":
            self.texte_a_confirmer = texte
            self.etat["attente_avant_confirmation"] = self.etat["attente"]
            self.etat["attente"] = "confirmation_stt"
            return self._repondre(r["message"], infos, texte, t0)
        return self.tour_texte(texte, infos, t0)

    def tour_texte(self, texte, infos=None, t0=None):
        """Un tour à partir du texte (après STT, ou saisi au clavier pour tester)."""
        t0, infos = t0 or time.perf_counter(), dict(infos or {})
        if self.etat["termine"]:
            return self._repondre("L'appel est terminé. Lancez un nouvel appel.", infos, texte, t0, journaliser=False)
        self.etat["dernier_texte"] = texte

        # confirmation d'une transcription douteuse (WP2)
        if self.etat["attente"] == "confirmation_stt":
            self.etat["attente"] = self.etat.pop("attente_avant_confirmation", None)
            on = wp6.oui_non(texte)
            if on == "non":
                return self._repondre("Pouvez-vous répéter, s'il vous plaît ?", infos, texte, t0)
            if on == "oui":
                texte = self.texte_a_confirmer

        # WP5 : frustration, à chaque tour
        if self.suivi:
            tf = time.perf_counter()
            f = self.suivi.tour(texte)
            infos["frustration"] = {**f, "ms": round((time.perf_counter() - tf) * 1000, 1)}
            if f["alerte"]:
                return self._transfert("frustration", infos, texte, t0,
                                       "Je comprends votre agacement, je vous passe tout de suite un conseiller.")

        # WP3 : règles médicales prioritaires (sauf pendant le script de sécurité, géré par l'agent)
        en_securite = self.agent is not None and self.agent.dossier.get("etape") == "securite"
        if not en_securite:
            regle = wp3.classer_regles(texte)
            if regle["decision"] == "medical_prioritaire":
                infos["qualification"] = regle
                raison = "demande_patient" if regle["motif"] == "demande_humain" else "hors_perimetre"
                msg = ("Bien sûr, je vous passe un conseiller." if raison == "demande_patient" else
                       "Je ne peux pas répondre aux questions médicales ; je vous mets en relation avec un conseiller.")
                return self._transfert(raison, infos, texte, t0, msg)

        tl = time.perf_counter()
        sortie = self._logique(texte, infos)
        infos["logique_ms"] = round((time.perf_counter() - tl) * 1000, 1)
        if sortie.get("transfert"):
            return self._transfert(sortie["transfert"], infos, texte, t0, sortie.get("message"))
        if sortie.get("fin"):
            self.etat.update(termine=True, statut="termine")
        return self._repondre(sortie["message"], infos, texte, t0)

    # ------------------------------------------------------------------ routage selon l'état
    def _logique(self, texte, infos):
        att = self.etat["attente"]
        if self.agent is not None:                                         # WP6 déjà engagé
            r = self.agent.tour(texte)
            infos["agent"] = {"etape": r["etape"], "action": r["action"], "source": r["json_tour"]["source"],
                              "sentiment": r["json_tour"].get("sentiment"), "examen_valide": r["json_tour"]["examen_valide"],
                              "ms": r["ms"]}
            if r["action"] == "transfert":
                return {"transfert": r["raison"], "message": r["reponse"]}
            return {"message": r["reponse"], "fin": r["action"] == "fin"}
        if att == "clarification_examen":
            return self._clarification(texte, infos)
        if att == "examen":
            return self._bot(texte, infos)
        if att == "question_fermee":
            b = wp3.classer_reponse_fermee(texte)
            infos["question_fermee"] = b
            if not b:
                self.n_fermees += 1
                if self.n_fermees >= 2:
                    return {"transfert": "incomprehension"}
                return {"message": "Excusez-moi, je n'ai pas compris. " + wp3.QUESTION_FERMEE}
            return self._brancher(b, texte, infos, depuis_question_fermee=True)
        if att == "info":
            return self._info(texte, infos)
        if att == "autre_chose":
            t = wp6.norm(texte)
            if wp6.oui_non(texte) == "non" or re.search(r"au revoir|c'est tout|ce sera tout|rien d'autre|merci", t) \
                    and not re.search(r"rendez-vous|examen|irm|scanner|radio|echo", t):
                return {"message": FIN, "fin": True}
            if wp6.oui_non(texte) == "oui" and len(t.split()) <= 3:
                self.etat["attente"] = None
                return {"message": "Je vous écoute."}
            self.etat["attente"] = None
        q = wp3.qualifier_tour(texte)                                      # WP3 : 4 branches
        infos["qualification"] = {k: q.get(k) for k in ("branche", "motif", "action", "source", "id")}
        if q["action"] == "question_fermee":
            self.etat["attente"] = "question_fermee"
            return {"message": wp3.QUESTION_FERMEE}
        if q["action"] == "transfert_humain":
            raison = "faq_inconnue" if q["branche"] == "info_generale" else \
                     "frustration" if q["motif"] == "frustration_seule" else "hors_perimetre"
            return {"transfert": raison, "message": q.get("reponse")}
        return self._brancher(q["branche"], texte, infos, reponse_faq=q.get("reponse"))

    def _brancher(self, branche, texte, infos, depuis_question_fermee=False, reponse_faq=None):
        self.etat["branche"] = branche
        if branche == "autre_humain":
            return {"transfert": "demande_patient"}
        if branche == "info_generale":
            if reponse_faq and not depuis_question_fermee:
                self.etat["attente"] = "autre_chose"
                return {"message": reponse_faq + " Puis-je vous aider pour autre chose ?"}
            self.etat["attente"] = "info"
            return {"message": "Je vous écoute, quelle est votre question ?"}
        if branche == "rdv_existant":
            self.agent = wp6.AgentVirtuel(self.utiliser_llm)
            r = self.agent.demarrer_existant("" if depuis_question_fermee and wp6.action_rdv(texte) is None else texte)
            return {"message": r["reponse"]}
        # nouveau_rdv
        if depuis_question_fermee:
            self.etat["attente"] = "examen"
            return {"message": "Quel examen votre médecin vous a-t-il prescrit ?"}
        return self._bot(texte, infos)

    def _info(self, texte, infos):
        r = wp3.repondre_info(texte)
        infos["faq"] = {k: r[k] for k in ("source", "id", "score")}
        if r["source"] == "aucune":
            return {"transfert": "faq_inconnue", "message": r["reponse"]}
        self.etat["attente"] = "autre_chose"
        return {"message": r["reponse"] + " Puis-je vous aider pour autre chose ?"}

    # ------------------------------------------------------------------ WP4
    def _bot(self, texte, infos):
        b = wp4.bot_examen(texte, utiliser_llm=self.utiliser_llm)
        infos["bot"] = {"decision": b["decision"], "id_examen": b.get("id_examen"), "candidats": b.get("candidats"),
                        "confiance": b.get("confiance"), "source": b.get("source"), "ms": b.get("ms")}
        self.etat["branche"] = "nouveau_rdv"
        if b["decision"] == "accepte":
            return self._examen_retenu(b)
        if b["decision"] == "reformulation" and self.etat["attente"] != "examen":
            self.etat["attente"] = "examen"
            return {"message": b["question"]}
        if b["decision"] == "reformulation":
            self.clarif["n"] += 1
            if self.clarif["n"] >= 2:
                return {"transfert": "ambiguite"}
            return {"message": b["question"]}
        self.etat["attente"] = "clarification_examen"
        self.clarif.update(candidats=b["candidats"], texte=texte)
        return {"message": b["question"]}

    def _clarification(self, texte, infos):
        """Réponse à une question de clarification : on choisit PARMI les candidats déjà trouvés."""
        cands = self.clarif["candidats"]
        if cands and cands[0].startswith("modalite:"):                  # « une IRM » + « du genou »
            b = wp4.bot_examen(self.clarif["texte"] + " " + texte, utiliser_llm=self.utiliser_llm)
        else:
            choix = choisir_parmi(cands, texte)
            if choix:     # faisabilité sur la phrase d'origine + la réponse (côté, injection peuvent être dans l'une ou l'autre)
                b = {"decision": "accepte", "source": "clarification",
                     **wp4.faisabilite(choix, self.clarif["texte"] + " " + texte)}
            else:
                b = {"decision": "clarification_examen", "candidats": cands}
        infos["bot"] = {"decision": b["decision"], "id_examen": b.get("id_examen"), "candidats": b.get("candidats"),
                        "source": b.get("source", "gazetteer")}
        if b["decision"] == "accepte":
            return self._examen_retenu(b)
        self.clarif["n"] += 1
        if self.clarif["n"] >= 2:
            return {"transfert": "ambiguite"}
        q = b.get("question") or wp4.question_clarification(cands, "examen")
        return {"message": "Excusez-moi, je n'ai pas bien compris. " + q}

    def _examen_retenu(self, b):
        self.etat["attente"] = None
        if b.get("action") == "transfert_humain":                        # faisabilité : non réalisé sur place
            return {"transfert": "non_realisable", "message": b.get("message")}
        self.agent = wp6.AgentVirtuel(self.utiliser_llm)
        r = self.agent.demarrer_nouveau(b)
        return {"message": r["reponse"]}

    # ------------------------------------------------------------------ sorties
    def _transfert(self, raison, infos, texte, t0, message=None):
        self.etat.update(termine=True, statut="transfert", raison=raison)
        fiche = wp7.fiche_transfert(raison, {**self.etat, "dossier": self.agent.dossier if self.agent else {}})
        infos["transfert"] = fiche
        return self._repondre(message or TRANSFERT, infos, texte, t0, fiche=fiche)

    def _repondre(self, message, infos, patient, t0, journaliser=True, fiche=None):
        audio, tts_s = None, None
        if self.voix:
            from . import tts as wp2_tts
            ta = time.perf_counter()
            try:
                audio, _, _ = wp2_tts.synthetiser(message, self.moteur_tts)
            except Exception:                                            # pas de réseau : essai avec l'autre moteur
                try:
                    audio, _, _ = wp2_tts.synthetiser(message, "gtts" if self.moteur_tts == "edge" else "edge")
                except Exception:
                    audio = None
            tts_s = round(time.perf_counter() - ta, 2)
        self.etat["nb_tours"] += 1
        latences = {"stt_s": infos.get("stt", {}).get("s"), "tts_s": tts_s,
                    "total_s": round(time.perf_counter() - t0, 2)}
        dossier = self.agent.dossier if self.agent else {}
        if journaliser:
            details = {k: v for k, v in infos.items() if k != "agent"}
            details["wp6"] = infos.get("agent")                         # « agent » est réservé au texte de la réponse
            if "stt" in details:
                details["stt"] = {k: v for k, v in details["stt"].items() if k != "texte"}
            self.journal.tour(self.etat["nb_tours"], patient, message,
                              {"etat": {k: self.etat.get(k) for k in ("branche", "attente", "statut")},
                               "latences": latences, **details}, dossier)
            if self.etat["termine"]:
                self.journal.fin(self.etat["statut"], self.etat.get("raison"), fiche,
                                 {"llm_wp6": dict(wp6.compteur_llm), "llm_wp4": dict(wp4.compteur_llm)})
        return {"patient": patient, "agent": message, "audio": str(audio) if audio else None,
                "transfert": self.etat["statut"] == "transfert", "raison": self.etat.get("raison"), "fiche": fiche,
                "termine": self.etat["termine"], "etat": {k: self.etat.get(k) for k in ("branche", "attente", "statut")},
                "etape_agent": dossier.get("etape"), "latences": latences, "details": infos}


PHRASES_FIXES = [
    ACCUEIL, TRANSFERT, FIN, wp3.QUESTION_FERMEE, "Je vous écoute, quelle est votre question ?",
    "Quel examen votre médecin vous a-t-il prescrit ?", "Pouvez-vous répéter, s'il vous plaît ?",
    "Je n'ai pas bien entendu. Pouvez-vous répéter, s'il vous plaît ?", "Je vous mets en relation avec un conseiller.",
    "Bien sûr, je vous passe un conseiller.", "Je comprends votre agacement, je vous passe tout de suite un conseiller.",
    "Je ne peux pas répondre aux questions médicales ; je vous mets en relation avec un conseiller.",
    "Quelle partie du corps est concernée par l'examen ?", "Pouvez-vous me donner votre prénom et votre nom ?",
    "Quelle est votre date de naissance ?", "Quel numéro de téléphone pouvons-nous utiliser pour le rappel par SMS ?",
    "Avez-vous une préférence de jour, ou plutôt le matin ou l'après-midi ?",
    "S'agit-il du côté droit, du côté gauche, ou des deux ?",
    "Votre ordonnance précise-t-elle un examen avec ou sans injection de produit de contraste ?",
    "Merci. Pour votre sécurité, un membre de l'équipe va vérifier ce point avec vous.",
    wp6.Q_IRM, wp6.Q_GROSSESSE, wp6.Q_CONTRASTE,
]


def prechauffer(modele_stt="small", moteur_tts="edge", voix=True):
    """À lancer une fois avant la démo : charge Whisper et le détecteur de frustration, et met en cache l'audio des
    phrases fixes (accueil, questions de l'agent, transferts) -> ces tours ne coûtent plus de synthèse vocale."""
    t0 = time.perf_counter()
    from . import stt as wp2
    from .frustration import detecter_frustration
    wp2.modele(modele_stt)
    detecter_frustration("bonjour")
    n = 0
    if voix:
        from . import tts as wp2_tts
        for p in PHRASES_FIXES:
            try:
                wp2_tts.synthetiser(p, moteur_tts)
                n += 1
            except Exception:
                pass
    return {"secondes": round(time.perf_counter() - t0, 1), "phrases_en_cache": n}


def choisir_parmi(candidats, texte):
    """Choisit le candidat dont les mots distinctifs (absents des autres candidats) apparaissent dans la réponse.
    « lombaire » parmi rachis dorsal / lombaire / entier ; « une IRM » parmi radio / scanner / IRM du coude."""
    mots = wp4.canon(texte)
    mods = wp4.modalites_citees(mots)
    vocab = {c: {m for f in wp4.gazetteer[c] for m in f} | {m for m in wp4.canon(wp4.par_id[c]["nom_examen"])}
             for c in candidats if c in wp4.gazetteer}
    communs = set.intersection(*vocab.values()) if vocab else set()
    scores = {}
    for c, v in vocab.items():
        if mods and not (wp4.modalites_examen[c] & mods):
            continue
        distinctifs = v - communs
        scores[c] = sum(wp4.sim_mot(m, mots) > 0 for m in distinctifs) + (2 if mods and wp4.modalites_examen[c] & mods else 0)
    meilleurs = [c for c, s in scores.items() if s == max(scores.values(), default=0) and s > 0]
    return meilleurs[0] if len(meilleurs) == 1 else None
