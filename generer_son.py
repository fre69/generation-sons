"""
Fabrique des bruitages (WAV 48 kHz mono) à partir de descriptions, avec MOSS-SoundEffect v2.0 (OpenMOSS, Apache-2.0).

    venv\\Scripts\\python.exe generer_son.py "<description en anglais>" <sortie.wav> [--duree 2] [--graine 1] [--variantes 1]
    venv\\Scripts\\python.exe generer_son.py --lot <travaux.json>

Le modèle se charge une fois par appel (une quinzaine de secondes, 11 Go de mémoire vidéo) : pour beaucoup de sons,
passer par --lot, un fichier JSON qui liste les travaux :
    [{"description": "...", "sortie": "C:/.../Famille.wav", "duree": 1, "graine": 5000, "variantes": 8}, ...]
Avec plusieurs variantes, ou "numeroter": true, la sortie devient sortie_01.wav … sortie_NN.wav.

Deux façons de faire (essais du 12/12/2026, essais/decoupe.py) :
- Un son par génération. Le modèle calcule toujours une fenêtre entière et n'en garde que la durée demandée : la
  fenêtre est de 15 s (deux fois moins de calcul que les 30 s par défaut, même qualité mesurée) pour toute durée
  jusqu'à 15 s.
- Une prise découpée, pour un bruit qui se répète (pas, coups, gouttes) : le travail porte en plus
  "prise": {"description": "<la même chose, répétée et espacée>", "longueur_max": 0.8, "par_prise": 18}, plus pour
  une voix "montee_max" et "regroupement" (voir decouper.py).
  Le modèle génère 30 s de ce bruit répété, decouper.py les tranche à chaque attaque : une prise donne de 10 à 35
  sons pour le calcul d'un seul. Les prises se succèdent jusqu'à "variantes" morceaux ; les morceaux sont pris à tour
  de rôle dans chaque prise, pour mêler les séances. "dossier_prises" (facultatif) garde les prises entières.

Contrôle du grondement, pour un travail qui porte "grave_max" (0.10 pour un bruit aigu : pas, gouttes, cliquetis) :
un son, ou un morceau, dont le grave (40 à 200 Hz) dépasse cette part de l'énergie est un raté (grondement continu,
selon la graine) ; il est écarté, et un son unique est retiré avec une autre graine. Sans "grave_max", pas de
contrôle : un bruit grave voulu (pas d'un colosse, coup de fusil, grondement lointain) y serait refusé à tort.

Chaque son est nettoyé comme ceux de l'ancien générateur (generation-3d/generer_son.py) : silence coupé aux deux bouts,
crête amenée à 85 %, fondu de 10 ms aux extrémités contre les clics. Mono : un moteur de jeu ne place dans l'espace
qu'un son mono (le décodeur du modèle est mono de toute façon).

La mémoire de PyTorch est vidée entre deux générations : sans cela, la mémoire vidéo s'est remplie au sixième son et
le calcul a débordé dans la mémoire partagée (carte à 40 W, plus de 7 minutes pour un son au lieu de 40 s).

Il faut la carte graphique libre : ni l'éditeur Unreal, ni ComfyUI, ni le générateur d'images.
"""
import argparse
import json
import math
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

from decouper import decouper, nettoyer, part_grave  # noqa: E402

# Réglages recommandés par la fiche du modèle (100 pas, guidage 4, décalage 5).
PAS = 100
GUIDAGE = 4.0
DECALAGE = 5.0
FENETRE_COURTE = 15
FENETRE_PRISE = 30
ESSAIS_PAR_SON = 3
PRISES_MAX = 6


def charger():
    from moss_soundeffect_v2 import MossSoundEffectPipeline
    debut = time.time()
    pipe = MossSoundEffectPipeline.from_pretrained(POIDS, torch_dtype=torch.bfloat16, device="cuda")
    print("modèle chargé en %.0f s" % (time.time() - debut), flush=True)
    return pipe


def generer(pipe, description, secondes, graine, fenetre):
    """Une génération ; rend le signal brut (float32)."""
    torch.cuda.empty_cache()
    audio = pipe(prompt=description, seconds=float(secondes), num_inference_steps=PAS, cfg_scale=GUIDAGE,
                 sigma_shift=DECALAGE, seed=int(graine), max_inference_seconds=fenetre, progress_bar_cmd=lambda x, **k: x)
    return audio[0, 0].detach().float().cpu().numpy()


def nom_variante(sortie, numero, variantes, numeroter=False):
    racine, extension = os.path.splitext(sortie)
    return sortie if variantes == 1 and not numeroter else "%s_%02d%s" % (racine, numero + 1, extension or ".wav")


def fabriquer(pipe, description, sortie, duree, graine, variantes, grave_max=None, numeroter=False):
    """Un son par génération, fenêtre de 15 s (30 au-delà), raté retiré avec une autre graine."""
    os.makedirs(os.path.dirname(os.path.abspath(sortie)), exist_ok=True)
    fenetre = FENETRE_COURTE if duree <= FENETRE_COURTE else FENETRE_PRISE
    faits = []
    for numero in range(variantes):
        debut = time.time()
        for essai in range(ESSAIS_PAR_SON):
            signal = generer(pipe, description, duree, int(graine) + numero + 1000 * essai, fenetre)
            grave = part_grave(signal, pipe.sample_rate)
            if grave_max is None or grave <= grave_max:
                break
            print("  raté (grave %.0f %%), autre graine" % (grave * 100), flush=True)
        else:
            print("  %d essais ratés, son abandonné" % ESSAIS_PAR_SON, flush=True)
            continue
        cible = nom_variante(sortie, len(faits), variantes, numeroter)
        donnees = nettoyer(signal, pipe.sample_rate)
        soundfile.write(cible, donnees, pipe.sample_rate, subtype="PCM_16")
        print("%s : %.2f s de son, fait en %.1f s" % (cible, donnees.size / pipe.sample_rate, time.time() - debut), flush=True)
        faits.append(cible)
    return faits


def fabriquer_prises(pipe, sortie, graine, variantes, prise, dossier_prises=None, grave_max=None):
    """
    Prises de 30 s découpées : prise["prises_max"] prises (par défaut assez pour `variantes` morceaux, d'après
    prise["par_prise"]), plus d'autres tant qu'il y a moins de prise["minimum"] morceaux (prise ratée), PRISES_MAX en
    tout ; au plus `variantes` morceaux gardés, pris à tour de rôle dans chaque prise.
    """
    os.makedirs(os.path.dirname(os.path.abspath(sortie)), exist_ok=True)
    longueur_max = float(prise.get("longueur_max", 1.0))
    par_prise = max(1, int(prise.get("par_prise", 10)))
    prises_max = int(prise.get("prises_max", min(PRISES_MAX, math.ceil(variantes / par_prise) + 1)))
    minimum = int(prise.get("minimum", 0))
    paquets, total = [], 0
    for numero in range(PRISES_MAX):
        if total >= variantes or (numero >= prises_max and total >= minimum):
            break
        debut = time.time()
        signal = generer(pipe, prise["description"], FENETRE_PRISE, int(graine) + 100 * numero, FENETRE_PRISE)
        if dossier_prises:
            os.makedirs(dossier_prises, exist_ok=True)
            nom = os.path.splitext(os.path.basename(sortie))[0]
            soundfile.write(os.path.join(dossier_prises, "%s_prise%d.wav" % (nom, numero + 1)),
                            nettoyer(signal, pipe.sample_rate, seuil=0.0), pipe.sample_rate, subtype="PCM_16")
        morceaux = decouper(signal, pipe.sample_rate, longueur_max, float(prise.get("montee_max", 0.12)),
                            float(prise.get("regroupement", 0.0)))
        bons = [m for m in morceaux if grave_max is None or part_grave(m, pipe.sample_rate) <= grave_max]
        print("prise %d : %d morceaux, %d gardés, faite en %.1f s"
              % (numero + 1, len(morceaux), len(bons), time.time() - debut), flush=True)
        paquets.append(bons)
        total += len(bons)
    # À tour de rôle : le 1er de chaque prise, puis le 2e… pour que les premiers numéros mêlent déjà les séances.
    ordre = [paquet[rang] for rang in range(max((len(p) for p in paquets), default=0)) for paquet in paquets
             if rang < len(paquet)][:variantes]
    faits = []
    for numero, morceau in enumerate(ordre):
        cible = nom_variante(sortie, numero, variantes, True)
        soundfile.write(cible, nettoyer(morceau, pipe.sample_rate), pipe.sample_rate, subtype="PCM_16")
        faits.append(cible)
    print("%s : %d sons sur %d demandés" % (os.path.basename(sortie), len(faits), variantes), flush=True)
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
    debut = time.time()
    for travail in travaux:
        if travail.get("prise"):
            fabriquer_prises(pipe, travail["sortie"], travail.get("graine", 1), travail.get("variantes", 1),
                             travail["prise"], travail.get("dossier_prises"), travail.get("grave_max"))
        else:
            fabriquer(pipe, travail["description"], travail["sortie"], travail.get("duree", 2.0),
                      travail.get("graine", 1), travail.get("variantes", 1), travail.get("grave_max"),
                      travail.get("numeroter", False))
    print("lot fini en %.0f s" % (time.time() - debut), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
