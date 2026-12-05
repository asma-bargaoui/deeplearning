"""WP6 — Agenda simulé (SQLite) : créneaux par salle d'examen, rendez-vous, recherche, annulation, déplacement.

Toutes les données sont fictives. La base `agenda.db` est créée dans le dossier du projet.
"""
import random
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BASE = HERE / "agenda.db"
SALLES = ["Radiographie", "Échographie", "Scanner", "IRM", "Mammographie", "Densitométrie", "Radiologie spécialisée"]
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre",
        "décembre"]

# rendez-vous existants fictifs, pour tester la branche « rendez-vous existant »
RDV_FICTIFS = [
    ("RDV-1001", "EX_122", "Ben Ali", "Sami", "1980-03-12", "22111333"),
    ("RDV-1002", "EX_031", "Trabelsi", "Amira", "1992-07-25", "98444555"),
    ("RDV-1003", "EX_064", "Gharbi", "Youssef", "1975-11-02", "50666777"),
]


@contextmanager
def connexion():
    """Connexion SQLite : valide (commit) puis ferme toujours le fichier (sinon Windows le garde verrouillé)."""
    c = sqlite3.connect(BASE)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def initialiser(reinitialiser=False, jours=12, graine=2026, catalogue=None):
    """Crée les tables et génère des créneaux (lun.–sam., 8 h–18 h, toutes les 30 min, ~55 % déjà pris)."""
    if reinitialiser and BASE.exists():
        BASE.unlink()
    with connexion() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS creneaux (id INTEGER PRIMARY KEY, salle TEXT, debut TEXT, libre INTEGER);
        CREATE TABLE IF NOT EXISTS rendezvous (ref TEXT PRIMARY KEY, id_examen TEXT, nom_examen TEXT,
            creneau_id INTEGER, nom TEXT, prenom TEXT, date_naissance TEXT, telephone TEXT, lateralite TEXT,
            injection TEXT, statut TEXT, cree_le TEXT);
        """)
        if c.execute("SELECT COUNT(*) FROM creneaux").fetchone()[0]:
            return
        rnd = random.Random(graine)
        debut = date.today() + timedelta(days=1)
        for k in range(jours):
            jour = debut + timedelta(days=k)
            if jour.weekday() == 6:
                continue                                         # fermé le dimanche
            fin = 13 if jour.weekday() == 5 else 18              # samedi matin seulement
            for salle in SALLES:
                for h in range(8, fin):
                    for m in (0, 30):
                        c.execute("INSERT INTO creneaux (salle, debut, libre) VALUES (?, ?, ?)",
                                  (salle, datetime(jour.year, jour.month, jour.day, h, m).isoformat(timespec="minutes"),
                                   int(rnd.random() > 0.55)))
        noms = {e["id_examen"]: (e["nom_examen"], e["modalite"]) for e in (catalogue or [])}
        for ref, id_ex, nom, prenom, dn, tel in RDV_FICTIFS:
            nom_ex, salle = noms.get(id_ex, (id_ex, "IRM"))
            cid = c.execute("SELECT id FROM creneaux WHERE salle = ? AND libre = 1 ORDER BY debut LIMIT 1 OFFSET 5",
                            (salle,)).fetchone()[0]
            c.execute("UPDATE creneaux SET libre = 0 WHERE id = ?", (cid,))
            c.execute("INSERT INTO rendezvous VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ref, id_ex, nom_ex, cid, nom, prenom, dn, tel, "na", "non", "confirme",
                       datetime.now().isoformat(timespec="seconds")))


def en_toutes_lettres(debut_iso):
    d = datetime.fromisoformat(debut_iso)
    heure = f"{d.hour} heures" + (f" {d.minute}" if d.minute else "")
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} à {heure}"


def proposer(salle, jour=None, moment=None, exclure=(), n=3):
    """Les n premiers créneaux libres de la salle, filtrés par préférence (nom du jour, matin / après-midi)."""
    with connexion() as c:
        lignes = c.execute("SELECT id, debut FROM creneaux WHERE salle = ? AND libre = 1 ORDER BY debut",
                           (salle,)).fetchall()
    choisis = []
    for l in lignes:
        d = datetime.fromisoformat(l["debut"])
        if l["id"] in exclure:
            continue
        if jour == "demain" and d.date() != date.today() + timedelta(days=1):
            continue
        if jour in JOURS and JOURS[d.weekday()] != jour:
            continue
        if moment == "matin" and d.hour >= 12 or moment == "apres-midi" and d.hour < 13:
            continue
        if not jour and any(datetime.fromisoformat(x["debut"]).date() == d.date() for x in choisis):
            continue                                             # sans jour demandé : un créneau par jour (plus varié)
        choisis.append(dict(l))
        if len(choisis) == n:
            break
    if len(choisis) < n and (jour or moment):                    # préférence impossible : on élargit
        choisis += [x for x in proposer(salle, exclure=[*exclure, *[y["id"] for y in choisis]], n=n - len(choisis))]
    return choisis


def reserver(creneau_id, dossier):
    with connexion() as c:
        if not c.execute("SELECT libre FROM creneaux WHERE id = ?", (creneau_id,)).fetchone()["libre"]:
            raise ValueError("créneau déjà pris")
        n = c.execute("SELECT COUNT(*) FROM rendezvous").fetchone()[0]
        ref = f"RDV-{1001 + n}"
        c.execute("UPDATE creneaux SET libre = 0 WHERE id = ?", (creneau_id,))
        c.execute("INSERT INTO rendezvous VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                  (ref, dossier["id_examen"], dossier["nom_examen"], creneau_id, dossier["nom"], dossier["prenom"],
                   dossier["date_naissance"], dossier["telephone"], dossier.get("lateralite", "na"),
                   dossier.get("injection", "non"), "confirme", datetime.now().isoformat(timespec="seconds")))
    return ref


def chercher(ref=None, nom=None, date_naissance=None):
    sql = ("SELECT r.*, c.debut, c.salle FROM rendezvous r JOIN creneaux c ON c.id = r.creneau_id "
           "WHERE r.statut = 'confirme' AND ")
    with connexion() as c:
        if ref:
            l = c.execute(sql + "r.ref = ?", (ref.upper(),)).fetchone()
        elif nom and date_naissance:      # « Ben Ali », « Sami Ben Ali » ou « Ben Ali Sami »
            l = c.execute(sql + "(lower(r.nom) = lower(?) OR lower(r.prenom || ' ' || r.nom) = lower(?) OR "
                          "lower(r.nom || ' ' || r.prenom) = lower(?)) AND r.date_naissance = ?",
                          (nom, nom, nom, date_naissance)).fetchone()
        else:
            l = None
    return dict(l) if l else None


def annuler(ref):
    with connexion() as c:
        r = c.execute("SELECT creneau_id FROM rendezvous WHERE ref = ?", (ref,)).fetchone()
        c.execute("UPDATE rendezvous SET statut = 'annule' WHERE ref = ?", (ref,))
        c.execute("UPDATE creneaux SET libre = 1 WHERE id = ?", (r["creneau_id"],))


def deplacer(ref, nouveau_creneau_id):
    with connexion() as c:
        r = c.execute("SELECT creneau_id FROM rendezvous WHERE ref = ?", (ref,)).fetchone()
        c.execute("UPDATE creneaux SET libre = 1 WHERE id = ?", (r["creneau_id"],))
        c.execute("UPDATE creneaux SET libre = 0 WHERE id = ?", (nouveau_creneau_id,))
        c.execute("UPDATE rendezvous SET creneau_id = ? WHERE ref = ?", (nouveau_creneau_id, ref))


def tous_les_rdv():
    with connexion() as c:
        return [dict(l) for l in c.execute(
            "SELECT r.ref, r.nom_examen, c.debut, r.statut FROM rendezvous r JOIN creneaux c ON c.id = r.creneau_id "
            "ORDER BY r.ref").fetchall()]
