# CLAUDE.md – generation-sons

Bruitages générés en local, pour Grisou (`C:\PROJETS\Grisou`, table `SOUND_EXTRAS` de `Tools/library.py`). Réponds en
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
- `generer_son.py` : seul script maison. Une description et une sortie, ou `--lot travaux.json` pour charger le modèle
  une seule fois et faire beaucoup de sons (c'est ainsi que l'appelle `library.py` de Grisou). Mode d'emploi en tête du
  fichier.

## Règles

- **Carte graphique libre** : le modèle tient environ 11 Go de mémoire vidéo. Éditeur Unreal fermé, ComfyUI et le
  générateur d'images arrêtés (`Grisou\Tools\generators.ps1 stop`, `status`).
- `torch.compile` est éteint (`TORCHDYNAMO_DISABLE=1`, posé par `generer_son.py`) : il attend Triton, absent sous Windows.
- Réglages : ceux de la fiche du modèle (100 pas, guidage 4, décalage 5), en tête de `generer_son.py`.
- Décrire **un seul événement**, sa matière et sa proximité, en anglais ; le modèle reçoit en plus la durée demandée.
- Chaque son sort nettoyé : silence coupé, crête à 85 %, fondus de 10 ms.
