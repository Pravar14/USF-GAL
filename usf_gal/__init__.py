"""USF-GAL: Graph-Augmented Foundation-Model Active Learning.

This package implements the core components described in the thesis
proposal, including:

- USF-MAE feature extraction
- Domain harmonization
- Graph construction and GNN classifier
- Graph-augmented active learning loop
- Integrated logging and Weights & Biases support
"""

from .config import (
    ExperimentConfig,
    DataConfig,
    ModelConfig,
    ActiveLearningConfig,
    TrainingConfig,
    build_default_experiment,
    experiment_to_flat_config,
    flat_config_to_experiment,
)
from .trainer import run_active_learning
