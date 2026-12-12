# CLAUDE.md – generation-sons

Bruitages générés en local, pour Grisou (`C:\PROJETS\Grisou`, tables `SOUND_FAMILIES`, `SOUND_EXTRAS` et `SOUND_TAKES` de `Tools/library.py`). Réponds en
français.

## Contenu

- **Modèle : MOSS-SoundEffect v2.0** (OpenMOSS, mai 2026), texte vers bruitage, 48 kHz mono, jusqu'à 30 s ; DiT par
  « flow matching », encodeur de texte Qwen3, décodeur DAC. **Licence Apache-2.0** (code et poids) : ce qu'il produit
  est utilisable sans restriction, vente comprise. Choisi par le développeur le 12/12/2026 à la place de Stable Audio 3
  Small SFX (ComfyUI de `generation-3d`), dont les sons manquaient d'aigus (« pas HD »).
- `modeles/MOSS-SoundEffect-v2.0/` : poids (11,2 Go, Hugging Face `OpenMOSS-Team/MOSS-SoundEffect-v2.0`), hors Git.
  Se retéléchargent par `uvx --from "huggingface_hub[hf_xet]" hf download OpenMOSS-Team/MOSS-SoundEffect-v2.0 --local-dir modeles/MOSS-SoundEffect-v2.0`.
- `MOSS-TTS/` : copie du dépôt GitHub `OpenMOSS/MOSS-TTS` (code d'inférence dans `moss_soundeffect_v2/`), hors Git ;
  `git -C MOSS-TTS pull` pour le mettre à jour.
- `venv/` : environnement Python 3.12 **64 bits** propre au modèle (numpy 1.26, transformers 4.57, torch 2.9 cu128),
  hors Git. Le recréer :
  ```
  uv venv --python cpython-3.12-windows-x86_64 venv
  cd MOSS-TTS/moss_soundeffect_v2
  uv pip install --python ../../venv/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -e ".[torch-cu128]"
  ```
  Piège : sans préciser `cpython-3.12-windows-x86_64`, uv a pris un Python 3.12 en 32 bits, pour lequel torch n'existe pas.
- `generer_son.py` : une description et une sortie, ou `--lot travaux.json` pour charger le modèle une seule fois et
  faire beaucoup de sons (c'est ainsi que l'appelle `library.py` de Grisou). Mode d'emploi en tête du fichier.
- `decouper.py` : découpe d'une bande de 30 s en sons séparés, mesure du grave et nettoyage ; aussi en ligne de
  commande, sans carte graphique (redécouper une bande gardée).
- `essais/` (hors Git) : essais de vitesse et de découpe du 12/12/2026 (`decoupe.py`, `trancher.py`, pages d'écoute).

## Règles

- **Carte graphique libre** : le modèle tient environ 11 Go de mémoire vidéo. Éditeur Unreal fermé, ComfyUI et le
  générateur d'images arrêtés (`Grisou\Tools\generators.ps1 stop`, `status`).
- `torch.compile` est éteint (`TORCHDYNAMO_DISABLE=1`, posé par `generer_son.py`) : il attend Triton, absent sous Windows.
- Réglages : ceux de la fiche du modèle (100 pas, guidage 4, décalage 5), en tête de `generer_son.py`.
- **Le modèle calcule toujours une fenêtre entière** (30 s par défaut) et n'en garde que la durée demandée, à laquelle
  il ajoute « duration: Xs » à la description : un son d'une seconde coûte autant que trente. D'où deux façons de faire
  (mesurées le 12/12/2026) :
  - **une bande découpée** pour un bruit qui se répète (pas, coups, voix, tirs) : 30 s du bruit répété et espacé
    (« …, repeated again and again, one every N seconds with silence between… »), tranchée à chaque attaque. Deux
    bandes de pas ont donné 68 pas ; une bande de grognements, 8 grognements de la même voix, sans la même vocalise.
    Une seule bande par famille suffit en général (le coût est la bande, pas le nombre de morceaux). Réglages de
    découpe selon le bruit (`decouper.py`) : **sec** par défaut (pas, gouttes, coups : attaque en moins de 120 ms) ;
    **voix** (`montee_max` 0,6 s, `regroupement` d'un demi-écart : un grognement qui enfle, un reniflement en plusieurs
    coups, une inspiration puis une expiration restent d'un morceau) ; **groupé** (`regroupement` seul : écho d'un tir,
    clac-clac d'une culasse, coups de marteau). Avec le réglage sec, 4 grognements donnaient 13 morceaux, 5 tirs 7.
    Écart à demander : 1 s pour des pas, 2 s pour des coups, 4 à 6 s pour une voix ou un tir. Garder la bande entière
    (`dossier_prises`) : elle se redécoupe sans carte graphique (`decouper.py` en ligne de commande) ;
  - **un son seul sur une fenêtre de 15 s** : même qualité qu'à 30 s sur six graines, deux fois moins de calcul. En
    dessous de 10 s, le son tourne au grondement grave.
- **Le grondement grave** (40 à 200 Hz, plus de 10 % de l'énergie) est un raté de la graine, pas de la fenêtre (même
  graine ratée à 15 et à 30 s), une fois sur six environ : `grave_max` l'écarte, seulement pour un **son généré seul**
  et un bruit aigu. Jamais sur un bruit grave voulu (une planche creuse, un coup de fusil sonnent grave par nature :
  pas sur bois, 15 morceaux sur 17 rejetés à tort), ni sur les **morceaux d'une bande** : une attaque de pas ou de coup
  porte du grave sans que le son soit raté (pas traînés, 18 sur 21 rejetés à tort). Une bande ratée s'entend à l'écoute.
- **Vider la mémoire de PyTorch entre deux générations** (`torch.cuda.empty_cache`, fait par `generer_son.py`) : sans
  cela la mémoire vidéo s'est remplie au sixième son et le calcul a débordé dans la mémoire partagée (carte à 40 W au
  lieu de 150, 7 minutes pour un son de 40 s). Une carte « à 100 % » qui consomme peu attend la mémoire.
- Décrire le bruit, sa matière et sa proximité, en anglais.
- Chaque son sort nettoyé : silence coupé, crête à 85 %, fondus de 10 ms.
