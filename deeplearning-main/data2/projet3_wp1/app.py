"""Démonstrateur : appel simulé audio -> audio (Gradio).

Lancer depuis le dossier du projet :
    python app.py
puis ouvrir l'adresse affichée (http://127.0.0.1:7860).

- Micro ou fichier audio : un tour = un enregistrement (bouton « Envoyer l'audio »).
- Zone de texte : pour tester sans micro (le STT est sauté).
- Le panneau « Détails du tour » montre ce que chaque module a décidé (STT, frustration, qualification, bot, agent,
  latences) ; le journal anonymisé de l'appel est écrit dans journaux/.
- Sans ANTHROPIC_API_KEY, l'agent fonctionne en mode « règles » (même format JSON).
"""
import json
import os

import gradio as gr

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from agent_irm import agent as wp6
from agent_irm.pipeline import Appel

MODELE_STT = os.environ.get("MODELE_STT", "small")


def nouvel_appel():
    appel = Appel(utiliser_llm=True, voix=True, modele_stt=MODELE_STT)
    r = appel.accueil()
    return appel, [{"role": "assistant", "content": r["agent"]}], r["audio"], resume(r, appel), None, ""


def resume(r, appel):
    d = {"etat": r["etat"], "etape_agent": r["etape_agent"], "transfert": r["transfert"], "raison": r["raison"],
         "latences": r["latences"], "llm": "Claude (" + wp6.LLM_MODELE + ")" if wp6.LLM_ACTIF else "hors ligne (règles)",
         "journal": appel.journal.fichier.name, **{k: v for k, v in r["details"].items()}}
    if r["fiche"]:
        d["fiche_transfert"] = r["fiche"]
    return json.dumps(d, ensure_ascii=False, indent=2, default=str)


def jouer(appel, historique, audio=None, texte=None):
    if appel is None:
        appel, historique, *_ = nouvel_appel()
    r = appel.tour_audio(audio) if audio else appel.tour_texte(texte)
    historique = historique + [{"role": "user", "content": r["patient"]},
                               {"role": "assistant", "content": r["agent"] + (" 🔁 [TRANSFERT HUMAIN]" if r["transfert"] else
                                                                            " ✅ [FIN D'APPEL]" if r["termine"] else "")}]
    return appel, historique, r["audio"], resume(r, appel), None, ""


with gr.Blocks(title="Agent IRM — appel simulé") as demo:
    gr.Markdown("## Centre d'imagerie — agent conversationnel (appel simulé)\n"
                "Données entièrement fictives. Parlez (ou écrivez) comme un patient qui appelle.")
    etat = gr.State(None)
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(height=420, label="Conversation")
            sortie_audio = gr.Audio(label="Réponse de l'agent", autoplay=True, type="filepath")
        with gr.Column(scale=2):
            entree_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Votre voix (un tour)")
            b_audio = gr.Button("Envoyer l'audio", variant="primary")
            entree_texte = gr.Textbox(label="… ou tapez la phrase du patient", placeholder="Je voudrais une IRM du genou")
            b_texte = gr.Button("Envoyer le texte")
            b_nouveau = gr.Button("Nouvel appel")
            details = gr.Code(label="Détails du tour (décisions de chaque module)", language="json")
    sorties = [etat, chat, sortie_audio, details, entree_audio, entree_texte]
    b_nouveau.click(nouvel_appel, outputs=sorties)
    b_audio.click(lambda a, h, x: jouer(a, h, audio=x), inputs=[etat, chat, entree_audio], outputs=sorties)
    b_texte.click(lambda a, h, t: jouer(a, h, texte=t), inputs=[etat, chat, entree_texte], outputs=sorties)
    entree_texte.submit(lambda a, h, t: jouer(a, h, texte=t), inputs=[etat, chat, entree_texte], outputs=sorties)
    demo.load(nouvel_appel, outputs=sorties)

if __name__ == "__main__":
    from agent_irm.pipeline import prechauffer
    print("Préchauffage (Whisper, détecteur de frustration, audio des phrases fixes)…")
    print(prechauffer(MODELE_STT))
    demo.launch()
