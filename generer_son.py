"""
Fabrique des bruitages (WAV 48 kHz mono) à partir de descriptions, avec MOSS-SoundEffect v2.0 (OpenMOSS, Apache-2.0).

    venv\\Scripts\\python.exe generer_son.py "<description en anglais>" <sortie.wav> [--duree 2] [--graine 1] [--variantes 1]
    venv\\Scripts\\python.exe generer_son.py --lot <travaux.json>

Le modèle se charge une fois par appel (une vingtaine de secondes, 11 Go de mémoire vidéo) : pour beaucoup de sons,
passer par --lot, un fichier JSON qui liste les travaux :
    [{"description": "...", "sortie": "C:/.../Famille.wav", "duree": 1, "graine": 5000, "variantes": 8}, ...]
Avec plusieurs variantes, la sortie devient sortie_01.wav … sortie_NN.wav (graines successives).

Chaque son est nettoyé comme ceux de l'ancien générateur (generation-3d/generer_son.py) : silence coupé aux deux bouts,
crête amenée à 85 %, fondu de 10 ms aux extrémités contre les clics. Mono : un moteur de jeu ne place dans l'espace
qu'un son mono (le décodeur du modèle est mono de toute façon).

Il faut la carte graphique libre : ni l'éditeur Unreal, ni ComfyUI, ni le générateur d'images.
"""
import argparse
import json
import os
import sys
import time

# Le modèle enveloppe son réseau dans torch.compile + Triton, absent sous Windows : on l'éteint (conseil du README).
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import soundfile
import torch

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "MOSS-TTS"))
POIDS = os.path.join(ICI, "modeles", "MOSS-SoundEffect-v2.0")

# Réglages recommandés par la fiche du modèle (100 pas, guidage 4, décalage 5).
PAS = 100
GUIDAGE = 4.0
DECALAGE = 5.0


def nettoyer(signal, cadence, seuil=0.004):
    """Coupe le silence aux deux bouts, amène la crête à 85 %, adoucit les extrémités ; rend un tableau int16."""
    signal = np.asarray(signal, dtype=np.float32)
    fort = np.nonzero(np.abs(signal) > seuil)[0]
    if fort.size:
        marge = int(0.02 * cadence)
        signal = signal[max(0, fort[0] - marge):min(signal.size, fort[-1] + marge)]
    crete = float(np.max(np.abs(signal))) if signal.size else 0.0
    if crete > 0:
        signal = signal * (0.85 / crete)
    fondu = min(int(0.01 * cadence), signal.size // 2)
    if fondu:
        rampe = np.linspace(0.0, 1.0, fondu, dtype=np.float32)
        signal[:fondu] *= rampe
        signal[-fondu:] *= rampe[::-1]
    return (np.clip(signal, -1.0, 1.0) * 32767).astype(np.int16)


def charger():
    from moss_soundeffect_v2 import MossSoundEffectPipeline
    debut = time.time()
    pipe = MossSoundEffectPipeline.from_pretrained(POIDS, torch_dtype=torch.bfloat16, device="cuda")
    print("modèle chargé en %.0f s" % (time.time() - debut), flush=True)
    return pipe


def fabriquer(pipe, description, sortie, duree, graine, variantes):
    racine, extension = os.path.splitext(sortie)
    os.makedirs(os.path.dirname(os.path.abspath(sortie)), exist_ok=True)
    faits = []
    for numero in range(variantes):
        debut = time.time()
        audio = pipe(prompt=description, seconds=float(duree), num_inference_steps=PAS, cfg_scale=GUIDAGE,
                     sigma_shift=DECALAGE, seed=int(graine) + numero, progress_bar_cmd=lambda x, **k: x)
        signal = audio[0, 0].detach().float().cpu().numpy()
        cible = sortie if variantes == 1 else "%s_%02d%s" % (racine, numero + 1, extension or ".wav")
        donnees = nettoyer(signal, pipe.sample_rate)
        soundfile.write(cible, donnees, pipe.sample_rate, subtype="PCM_16")
        print("%s : %.2f s de son, fait en %.1f s" % (cible, donnees.size / pipe.sample_rate, time.time() - debut), flush=True)
        faits.append(cible)
    return faits


def main():
    lecteur = argparse.ArgumentParser()
    lecteur.add_argument("description", nargs="?")
    lecteur.add_argument("sortie", nargs="?")
    lecteur.add_argument("--duree", type=float, default=2.0, help="durée demandée au modèle, en secondes (30 au plus)")
    lecteur.add_argument("--graine", type=int, default=1)
    lecteur.add_argument("--variantes", type=int, default=1)
    lecteur.add_argument("--lot", help="fichier JSON de travaux (voir l'en-tête)")
    options = lecteur.parse_args()
    if options.lot:
        travaux = json.load(open(options.lot, encoding="utf-8"))
    elif options.description and options.sortie:
        travaux = [{"description": options.description, "sortie": options.sortie, "duree": options.duree,
                    "graine": options.graine, "variantes": options.variantes}]
    else:
        lecteur.error("une description et une sortie, ou --lot")
    pipe = charger()
    for travail in travaux:
        fabriquer(pipe, travail["description"], travail["sortie"], travail.get("duree", 2.0),
                  travail.get("graine", 1), travail.get("variantes", 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
