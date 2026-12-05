"""WP7 — Escalade vers un humain et journaux anonymisés.

- Transfert possible **à tout moment** ; chaque transfert a une **raison** codée et produit une **fiche de transfert**
  pour le conseiller (ce qui a déjà été compris : branche, examen, étape) — le patient n'a pas à tout répéter.
- **Journaux** : un fichier JSONL par appel dans `journaux/`, un enregistrement par tour (texte du patient masqué,
  décisions de chaque module, latences, appels LLM), puis un résumé de l'appel.
- **Masquage** : noms, dates, téléphones, e-mails, numéros d'identité sont remplacés avant toute écriture.
  Les vraies valeurs ne quittent jamais la mémoire de l'appel (données de santé : loi organique n° 2004-63).
"""
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DOSSIER_JOURNAUX = HERE / "journaux"

RAISONS = {
    "demande_patient": "le patient demande à parler à un conseiller",
    "hors_perimetre": "question médicale ou hors périmètre (le système n'évalue jamais un contenu médical)",
    "securite_positive": "réponse positive ou incertaine à une question de sécurité pré-examen",
    "audio_inexploitable": "audio inexploitable après plusieurs essais",
    "frustration": "frustration détectée (WP5)",
    "ambiguite": "examen toujours ambigu après les questions de clarification",
    "incomprehension": "demande non comprise après plusieurs reformulations",
    "non_realisable": "examen non réalisé dans le centre",
    "dossier_introuvable": "rendez-vous existant introuvable",
    "aucun_creneau": "aucun créneau disponible",
    "faq_inconnue": "information absente de la FAQ",
    "erreur_technique": "erreur technique",
}


def fiche_transfert(raison, etat):
    """Résumé transmis au conseiller humain (masqué comme les journaux)."""
    d = etat.get("dossier", {})
    return {"raison": raison, "explication": RAISONS.get(raison, raison), "branche": etat.get("branche"),
            "examen": d.get("nom_examen"), "etape": d.get("etape"), "dernier_texte_patient": etat.get("dernier_texte"),
            "nb_tours": etat.get("nb_tours")}


# ---------------------------------------------------------------------------------------------------------------
# Masquage des données personnelles
# ---------------------------------------------------------------------------------------------------------------
MOTIFS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"(?:\+216[\s.,-]*)?\b(?:\d[\s.,-]{0,2}){7}\d\b"), "[TELEPHONE]"),
    (re.compile(r"\b\d{1,2}[\s/.-]\d{1,2}[\s/.-]\d{4}\b"), "[DATE]"),
    (re.compile(r"\b(?:\d{1,2}|1er)\s+(?:janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|octobre|"
                r"novembre|d[ée]cembre)\s+\d{4}\b", re.I), "[DATE]"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "[DATE]"),
    (re.compile(r"(?i)(je m'appelle|mon nom est|au nom de|c'est madame|c'est monsieur)\s+[\wÀ-ÿ' -]{2,40}?(?=[,.!?]|$| et | je | né)"),
     r"\1 [NOM]"),
]


def masquer(texte, valeurs_connues=()):
    """Remplace les données personnelles. `valeurs_connues` : nom, prénom… déjà collectés par l'agent."""
    if not texte:
        return texte
    for rx, remplacement in MOTIFS:                              # d'abord les motifs (e-mail entier, dates, téléphones)
        texte = rx.sub(remplacement, texte)
    for v in sorted((v for v in valeurs_connues if v and len(v) >= 2), key=len, reverse=True):
        texte = re.sub(re.escape(v), "[NOM]", texte, flags=re.I)
        for morceau in v.split():                                # « Ben Ali » -> aussi « Ben », « Ali » seuls
            if len(morceau) >= 3:
                texte = re.sub(rf"\b{re.escape(morceau)}\b", "[NOM]", texte, flags=re.I)
    return texte


CHAMPS_PERSONNELS = ("nom", "prenom", "date_naissance", "telephone")


def masquer_dossier(dossier):
    d = {k: ("[MASQUÉ]" if k in CHAMPS_PERSONNELS and v else v) for k, v in dossier.items()
         if k not in ("proposes", "rdv", "securite", "creneaux_proposes_texte")}
    if dossier.get("rdv"):
        d["rdv"] = {"ref": dossier["rdv"]["ref"], "nom_examen": dossier["rdv"]["nom_examen"]}
    return d


# ---------------------------------------------------------------------------------------------------------------
# Journal d'un appel
# ---------------------------------------------------------------------------------------------------------------
class Journal:
    def __init__(self):
        DOSSIER_JOURNAUX.mkdir(exist_ok=True)
        self.id = uuid.uuid4().hex[:8]
        self.debut = datetime.now()
        self.fichier = DOSSIER_JOURNAUX / f"appel_{self.debut:%Y%m%d_%H%M%S}_{self.id}.jsonl"
        self.valeurs = set()

    def connaitre(self, dossier):
        """Mémorise les valeurs personnelles collectées pour les masquer partout ensuite."""
        for k in ("nom", "prenom"):
            if dossier.get(k):
                self.valeurs.add(dossier[k])

    def _ecrire(self, enregistrement):
        with open(self.fichier, "a", encoding="utf-8") as f:
            f.write(json.dumps(enregistrement, ensure_ascii=False, default=str) + "\n")

    def tour(self, n, texte_patient, reponse, details, dossier):
        self.connaitre(dossier)
        self._ecrire({"type": "tour", "appel": self.id, "tour": n, "heure": datetime.now().isoformat(timespec="seconds"),
                      "patient": masquer(texte_patient, self.valeurs), "agent": masquer(reponse, self.valeurs),
                      "dossier": masquer_dossier(dossier), **details})

    def fin(self, statut, raison=None, fiche=None, compteurs=None):
        self._ecrire({"type": "fin", "appel": self.id, "statut": statut, "raison": raison,
                      "fiche_transfert": json.loads(masquer(json.dumps(fiche, ensure_ascii=False), self.valeurs))
                      if fiche else None,
                      "duree_s": round((datetime.now() - self.debut).total_seconds(), 1), "compteurs": compteurs})


def lire_journal(fichier):
    return [json.loads(l) for l in Path(fichier).read_text(encoding="utf-8").splitlines() if l.strip()]
