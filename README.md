# wgan-ddpm-flow-afhq

**Binôme** :
* Benoît Cheramy
* Joris Moczygeba 


Projet de TP **Deep Avancé** (ENSICAEN — 3A CyIA) comparant trois modèles génératifs non conditionnels sur **AFHQ** en $64 \times 64$ à budget de paramètres équivalent (~2,4M) :
- **WGAN-GP** (génération en 1 pas, NFE = 1) - *Benoît Cheramy*
- **DDPM / DDIM** (`LightUNet` partagé, diffusion stochastique / EDO) - *Joris Moczygeba*
- **Conditional Flow Matching** (même `LightUNet`, trajectoires droites, solveur Euler)

L'étude porte sur deux axes :
1. **Qualité vs vitesse d'inférence** (FID vs NFE et temps réel par image).
2. **Mémorisation vs créativité** selon la taille du jeu d'entraînement ($N \in \{500, 2000, \text{full}\}$) via les distances au plus proche voisin **NN-LPIPS** (`train` vs `val`).

## Installation

Créer un environnement virtuel et installer les dépendances :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt



## Données (AFHQ)

Le dataset **AFHQ** (*Animal Faces-HQ*) n'est pas inclus dans le dépôt Git. Il doit être téléchargé localement et placé dans `data/afhq/`.

### Option A — Téléchargement automatique (recommandé)

```bash
python3 -c "
import kagglehub, shutil
from pathlib import Path

path = Path(kagglehub.dataset_download('andrewmvd/animal-faces'))
dest = Path('data/afhq')
dest.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(path / 'afhq' if (path / 'afhq').exists() else path, dest, dirs_exist_ok=True)
print('AFHQ prêt dans :', dest.resolve())
"
```

### Option B — Téléchargement manuel

1. Télécharger l'archive depuis Kaggle : `https://www.kaggle.com/datasets/andrewmvd/animal-faces`
2. Extraire les dossiers `train/` et `val/` dans `data/afhq/`.

### Arborescence attendue

```text
data/afhq/
├── train/
│   ├── cat/
│   ├── dog/
│   └── wild/
└── val/
    ├── cat/
    ├── dog/
    └── wild/
```