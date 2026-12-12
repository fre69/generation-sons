"""
Découpe d'une prise (une génération de 30 s qui répète le même bruit, séparé par des silences) en sons séparés, et
mesure du grondement grave qui trahit une génération ratée.

Mis au point le 12/12/2026 sur essais/decoupe.py et essais/trancher.py : deux prises de 30 s de pas sur gravier
ont donné 68 pas, deux de pioche 19 coups, deux de gouttes 29 gouttes, pour le calcul d'un seul son chacune.

Une attaque : l'enveloppe (fenêtres de 5 ms) passe au-dessus de SEUIL_ATTAQUE de la crête de la prise après au plus
SILENCE_MIN de remontée depuis le calme. Le morceau part 15 ms avant l'attaque et s'arrête quand l'enveloppe retombe
sous FIN_LOCALE de sa propre crête (pas de celle de la prise : une goutte faible voisine d'une forte perdait sinon son
écho), plus 30 ms, ou à l'attaque suivante, ou à longueur_max.

Aussi en ligne de commande, sans carte graphique (redécouper une prise gardée, reprendre des essais) :
    venv\\Scripts\\python.exe decouper.py <prise.wav> <sortie sans _NN> [--longueur-max 0.8] [--grave-max 0.1] [--seul]
--seul : le fichier est un son déjà isolé, seulement contrôlé (grave) et nettoyé. Écrit <sortie>_01.wav… et affiche
le nombre de sons écrits.
"""
import argparse
import os

import numpy as np
import soundfile

FEN = 0.005
SEUIL_ATTAQUE = 0.18
SEUIL_CALME = 0.06
FIN_LOCALE = 0.012
SILENCE_MIN = 0.12
LONGUEUR_MIN = 0.03
CRETE_MIN = 0.25

# Part d'énergie entre 40 et 200 Hz au-delà de laquelle un bruit aigu (pas, goutte, cliquetis) est un raté (grondement
# continu). Mesuré sur les essais : pas justes de 0 à 6 %, ratés de 30 à 87 % ; le raté dépend de la graine, pas de la
# fenêtre. À ne pas appliquer à un bruit grave voulu.
GRAVE_MAX = 0.10


def part_grave(signal, cadence):
    """Part de l'énergie du signal entre 40 et 200 Hz (0 à 1)."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.size < 16:
        return 0.0
    spectre = np.abs(np.fft.rfft(signal)) ** 2
    frequences = np.fft.rfftfreq(signal.size, 1.0 / cadence)
    return float(spectre[(frequences >= 40) & (frequences < 200)].sum() / max(spectre.sum(), 1e-12))


def decouper(signal, cadence, longueur_max=1.0, montee_max=SILENCE_MIN, regroupement=0.0):
    """
    Rend la liste des morceaux (tableaux float32) d'une prise, dans l'ordre.

    Réglages par défaut : bruits secs (pas, coups, gouttes), qui montent du silence en moins de 120 ms.
    montee_max : temps que peut mettre un bruit à monter du calme jusqu'à son attaque (un grognement qui enfle : 0,6 s).
    regroupement : une attaque moins de tant de secondes après la précédente en fait partie (reniflement en plusieurs
    coups, inspiration puis expiration) ; le morceau va alors jusqu'au dernier son avant l'attaque suivante.
    """
    signal = np.asarray(signal, dtype=np.float32)
    pas = int(cadence * FEN)
    n = signal.size // pas
    if n < 2:
        return []
    env = np.abs(signal[:n * pas]).reshape(n, pas).max(1)
    crete = float(env.max())
    if crete <= 0:
        return []
    haut, calme_seuil = SEUIL_ATTAQUE * crete, SEUIL_CALME * crete
    calme = int(SILENCE_MIN / FEN)
    montee = int(montee_max / FEN)
    espacement = max(calme, int(regroupement / FEN))
    attaques, dernier_calme = [], -montee
    for i, valeur in enumerate(env):
        if valeur < calme_seuil:
            dernier_calme = i
        if valeur >= haut and i - dernier_calme <= montee and (not attaques or i - attaques[-1] > espacement):
            j = i
            while j > 0 and env[j - 1] < env[j] and env[j - 1] > calme_seuil / 2:
                j -= 1
            attaques.append(j)
    morceaux = []
    for k, a in enumerate(attaques):
        fin_max = min(n, a + int(longueur_max / FEN))
        if k + 1 < len(attaques):
            fin_max = min(fin_max, attaques[k + 1])
        if regroupement > 0 or montee_max > SILENCE_MIN:
            # Bruit long ou en plusieurs coups : jusqu'au dernier son au-dessus du seuil avant la limite.
            seuil = FIN_LOCALE * env[a:fin_max].max()
            fin = fin_max - 1
            while fin > a + 1 and env[fin] < seuil:
                fin -= 1
        else:
            pic = env[a:min(fin_max, a + int(0.08 / FEN)) + 1].max()
            seuil = FIN_LOCALE * pic
            fin = a + 1
            while fin < fin_max and not (env[fin] < seuil and env[fin:fin + 10].max() < seuil * 1.5):
                fin += 1
        fin = min(fin_max, fin + int(0.03 / FEN))
        bout = signal[max(0, a * pas - int(0.015 * cadence)):fin * pas]
        if bout.size / cadence < LONGUEUR_MIN or np.abs(bout).max() < CRETE_MIN * crete:
            continue
        morceaux.append(bout)
    return morceaux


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


def main():
    lecteur = argparse.ArgumentParser()
    lecteur.add_argument("prise")
    lecteur.add_argument("sortie")
    lecteur.add_argument("--longueur-max", type=float, default=1.0)
    lecteur.add_argument("--grave-max", type=float)
    lecteur.add_argument("--montee-max", type=float, default=SILENCE_MIN)
    lecteur.add_argument("--regroupement", type=float, default=0.0)
    lecteur.add_argument("--seul", action="store_true")
    lecteur.add_argument("--premier", type=int, default=1, help="numéro du premier fichier écrit")
    options = lecteur.parse_args()
    signal, cadence = soundfile.read(options.prise, dtype="float32", always_2d=True)
    signal = signal.mean(axis=1)
    morceaux = [signal] if options.seul else decouper(signal, cadence, options.longueur_max, options.montee_max,
                                                       options.regroupement)
    bons = [m for m in morceaux if options.grave_max is None or part_grave(m, cadence) <= options.grave_max]
    os.makedirs(os.path.dirname(os.path.abspath(options.sortie)), exist_ok=True)
    for numero, morceau in enumerate(bons):
        soundfile.write("%s_%02d.wav" % (options.sortie, options.premier + numero), nettoyer(morceau, cadence), cadence,
                        subtype="PCM_16")
    print(len(bons))


if __name__ == "__main__":
    main()
