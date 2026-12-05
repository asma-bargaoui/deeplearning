"""WP5 — Détecteur de frustration : lexique + embeddings multilingues + MLP (PyTorch), modèle déjà entraîné.

Généré à partir de frustration.ipynb : mêmes fonctions ; le MLP n'est PAS réentraîné ici, ses poids sont chargés
depuis frustration_modele/mlp.pt (produit par le notebook).
"""
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
DOSSIER = HERE / "frustration_modele"
CONFIG = json.loads((DOSSIER / "config.json").read_text(encoding="utf-8"))
SEUIL = CONFIG["seuil"]
SEUIL_FORT = CONFIG["seuil_fort"]
LISSAGE = CONFIG["lissage"]

def normaliser(texte):
    texte = texte.lower().replace('’', "'").replace('œ', 'oe')
    texte = unicodedata.normalize('NFD', texte)
    return ''.join((c for c in texte if unicodedata.category(c) != 'Mn'))

LEXIQUE = [(2, "\\bj'en ai (marre|assez|ras le bol)\\b|\\bmarre\\b|\\bras le bol\\b|\\bn'importe quoi\\b|\\binadmissible\\b|\\binsupportable\\b|\\bridicule\\b|\\blamentable\\b|\\bscandaleu\\w*|\\bhonteu\\w*|\\bnul(le)?\\b|\\bincompetent\\w*|\\binutile\\b|\\bser(t|vez|vent) a rien\\b|\\bperte de temps\\b|\\bperds? (mon|un) temps\\b|\\bperdu (assez de|mon) temps\\b|\\btourne\\w* en (rond|bourrique)\\b|\\bn'en peux plus\\b|\\ba bout\\b|\\bpatience\\b|\\bm'enerve\\w*|\\bagacant\\b|\\bpenible\\b|\\bsaoule\\b|\\binfernal\\b|\\bcatastroph\\w*|\\byezzi\\b|\\bune blague\\b|\\bidiot\\b|\\bsourd\\b|\\bvous m'ecoutez\\b|\\bm'ecoute(z)? (pas|ou)\\b|\\bpersonne ne m'ecoute\\b|\\bvous n'ecoutez\\b|\\becoutez-moi\\b|\\b(ne )?compren(ez|nez|d) (rien|jamais|le francais)\\b|\\bfaites expres\\b|\\bme rend fou\\b|\\bca suffit\\b|\\bca commence a bien faire\\b|\\bderniere fois que\\b|\\braccroch\\w*\\b|\\baller ailleurs\\b"), (2, "\\bdeja (dit|donne|explique|repete)\\b|\\b(l'ai|ai) deja\\b|\\bviens de vous le dire\\b|\\b(deux|trois|quatre|cinq|six|dix|\\d+)(ieme)? fois\\b|\\bcombien de fois\\b|\\bencore une fois\\b|\\bmeme (chose|question)s?\\b|\\breposez\\b"), (1, '\\brepet\\w*\\b'), (1, '\\b(attends|attente|attendre|attendu) (depuis|autant)\\b|\\bdepuis (une|un|des|\\d+|vingt|dix|trente) (demi-)?(heure|minute|jour)s?\\b|\\bca fait (\\w+ )?(minutes|heures?|jours)\\b|\\btoujours pas\\b|\\blenteur\\b'), (1, "\\b(machine|robot|repondeur|serveur vocal|standard|systeme|assistant virtuel|musique d'attente)\\b"), (1, "\\bfranchement\\b|\\bnon mais\\b|\\bbon sang\\b|\\bmais enfin\\b|\\bc'est pas possible\\b|\\bencore \\?|\\bpersonne ne\\b|\\bvraiment\\b|\\bcomplique chez vous\\b|\\bpas possible\\b"), (1, '!'), (-1, "\\bmerci\\b|\\bpardon\\b|\\bexcuse\\w*|\\bdesole\\w*|\\bpas de (souci|probleme)\\b|\\bil n'y a pas de souci\\b")]

_LEX = [(p, re.compile(m)) for p, m in LEXIQUE]

SEUIL_LEXIQUE = 2

def score_lexique(texte):
    t = normaliser(texte)
    return sum((p for p, rx in _LEX if rx.search(t)))

def _cle(t):
    return hashlib.sha1(t.encode('utf-8')).hexdigest()

class MLP(nn.Module):

    def __init__(self, d, h=64, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

def probas_phrase(modele, textes):
    """Probabilité calculée sur la phrase entière."""
    with torch.no_grad():
        return torch.sigmoid(modele(torch.tensor(embed(textes)))).numpy()

def segments(texte):
    """Phrase entière + ses propositions (découpage sur la ponctuation), d'au moins 3 mots.
    La frustration tient souvent dans une proposition courte ajoutée à une demande longue
    (« … vous pouvez m'aider ? Vous allez enfin me comprendre ? ») : l'embedding de la phrase entière la dilue."""
    morceaux = [s.strip() for s in re.split('[.!?;:,]+', texte) if len(s.split()) >= 3]
    return [texte] + [m for m in morceaux if m != texte.strip()]

def probas(modele, textes, proba_fn=None):
    """Probabilité de frustration = maximum sur la phrase et ses propositions."""
    proba_fn = proba_fn or (lambda tx: probas_phrase(modele, tx))
    segs = [segments(t) for t in textes]
    plat = [s for ss in segs for s in ss]
    p = proba_fn(plat)
    sortie, i = ([], 0)
    for ss in segs:
        sortie.append(float(np.max(p[i:i + len(ss)])))
        i += len(ss)
    return np.array(sortie)


_emb_modele = None
_cache_emb = {}


def embed(textes):
    """Embeddings MiniLM multilingue (fastembed), avec cache mémoire."""
    global _emb_modele
    manquants = [t for t in dict.fromkeys(textes) if _cle(t) not in _cache_emb]
    if manquants:
        if _emb_modele is None:
            from fastembed import TextEmbedding
            _emb_modele = TextEmbedding(CONFIG["modele_embeddings"])
        for t, v in zip(manquants, _emb_modele.embed(manquants, batch_size=32)):
            _cache_emb[_cle(t)] = np.asarray(v, dtype=np.float32)
    return np.stack([_cache_emb[_cle(t)] for t in textes])


modele = MLP(CONFIG["dimension"], h=CONFIG["couche_cachee"])
modele.load_state_dict(torch.load(DOSSIER / "mlp.pt", map_location="cpu"))
modele.eval()


def detecter_frustration(texte):
    """Un tour -> probabilité MLP (max sur la phrase et ses propositions), score lexical, décision."""
    p = float(probas(modele, [texte])[0])
    lex = score_lexique(texte)
    return {"proba": round(p, 3), "lexique": lex, "frustration": bool(p >= SEUIL or lex >= 4)}


class SuiviFrustration:
    """Mémoire sur la conversation : moyenne glissante ; transfert si un tour est très fort ou si la moyenne dépasse le seuil.

    Politique du pipeline (choisie après le WP5) : le MLP confond parfois un ton négatif neutre avec de la frustration
    (« je voudrais annuler, je suis malade » -> 0,99). Sans aucun mot du lexique pour le confirmer, son score est donc
    divisé par deux : une phrase isolée ne déclenche plus de transfert, mais une frustration qui se répète, si.
    Un lexique très fort (score >= 4) déclenche seul.
    """

    def __init__(self):
        self.moyenne = 0.0

    def tour(self, texte):
        d = detecter_frustration(texte)
        p = d["proba"] if d["lexique"] >= 1 else d["proba"] * 0.5
        score = max(p, 1.0 if d["lexique"] >= 4 else 0.0)
        d["score_tour"] = round(score, 3)
        self.moyenne = LISSAGE * score + (1 - LISSAGE) * self.moyenne
        d.update(moyenne=round(self.moyenne, 3), alerte=bool(score >= SEUIL_FORT or self.moyenne >= SEUIL))
        return d
