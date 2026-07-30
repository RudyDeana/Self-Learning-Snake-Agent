"""V3 — Smart extensions: Hamiltonian cycle prior, CNN image obs,
body-density reward, multi-model parallel training."""
from .hamiltonian import hamiltonian_path, HamiltonianPolicy, cycle_index
from .image_env import SnakeImageEnv
from .cnn_extractor import SnakeCNN, SnakeMLP
from .body_density import BodyDensityWrapper
