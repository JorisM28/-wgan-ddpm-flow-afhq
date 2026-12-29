import random
from pathlib import Path
import numpy as np
import torch


# ============================================================
# Chemins du projet
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "afhq"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# Reproductibilité & matériel
# ============================================================
SEED = 42


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Données (AFHQ 64x64)
# ============================================================
IMAGE_SIZE = 64
IN_CHANNELS = 3
BATCH_SIZE = 128
NUM_WORKERS = 2  # 0 recommandé sur macOS / Jupyter ; modifiable sur Colab
SUBSET_SIZES = [500, 2000, None]  # None = dataset complet


# ============================================================
# Modèle partagé (LightUNet ~2.4M paramètres)
# ============================================================
BASE_CH = 64
TIME_DIM = 128


# ============================================================
# DDPM / DDIM
# ============================================================
DDPM_T = 1000
DDPM_BETA_START = 1e-4
DDPM_BETA_END = 0.02
DDPM_LR = 2e-4
DDPM_EPOCHS = 100
EMA_DECAY = 0.999
SAMPLE_EVERY = 10
N_SAMPLES = 16



# ============================================================
# Conditional Flow Matching
# ============================================================
FLOW_LR = 2e-4
FLOW_EPOCHS = 50


# ============================================================
# WGAN-GP
# ============================================================
LATENT_DIM = 100
WGAN_N_CRITIC = 5
WGAN_LAMBDA_GP = 10.0
WGAN_LR = 1e-4
WGAN_BETAS = (0.0, 0.9)
WGAN_EPOCHS = 100


# ============================================================
# Évaluation
# ============================================================
NFE_STEPS = [5, 10, 20, 50, 100]  # Pas testés pour DDIM et Flow Matching (Euler)
DEFAULT_SAMPLE_STEPS = 50
N_FID_SAMPLES = 1500              # Taille proche du val set officiel d'AFHQ
N_LPIPS_SAMPLES = 200             # Images générées pour la détection de mémorisation