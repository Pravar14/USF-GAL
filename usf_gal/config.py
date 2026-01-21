from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class ModelConfig:
    """Configuration for USF-MAE backbone and GNN head."""
    # Image / backbone
    img_size: int = 224
    backbone_name: str = "vit_base_patch16_224"  # USF-MAE-compatible ViT
    backbone_pretrained: bool = False            # set True if you load public weights
    embedding_dim: int = 768                     # overwritten at runtime from backbone.num_features

    # GNN
    gnn_hidden_dim: int = 256
    gnn_num_layers: int = 2
    domain_emb_dim: int = 16
    dropout: float = 0.2

    # Graph construction
    knn_k: int = 10


@dataclass
class ActiveLearningConfig:
    """Configuration for graph-augmented active learning."""
    initial_labeled_fraction: float = 0.05
    acquisition_batch_size: int = 32
    num_rounds: int = 10
    mc_dropout_passes: int = 10

    lambda_uncertainty: float = 1.0
    lambda_coverage: float = 1.0
    lambda_domain: float = 1.0


@dataclass
class TrainingConfig:
    """Configuration for optimization and training schedule."""
    num_epochs_per_round: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size_embeddings: int = 32
    random_seed: int = 42


@dataclass
class DataConfig:
    """Configuration for dataset paths and splits."""
    csv_path: str = "data/metadata.csv"   # CSV with columns: image_path,label,domain,split
    root_dir: str = "data/images"         # root directory for image files
    train_split_name: str = "train"
    val_split_name: str = "val"
    test_split_name: str = "test"


@dataclass
class ExperimentConfig:
    """Top-level container for all configuration groups."""
    data: DataConfig
    model: ModelConfig
    al: ActiveLearningConfig
    training: TrainingConfig


def build_default_experiment(csv_path: str, root_dir: str) -> ExperimentConfig:
    """Construct an ExperimentConfig with sensible defaults.

    Paths are set from arguments so they are sweep- and CLI-friendly.
    """
    data_cfg = DataConfig(
        csv_path=csv_path,
        root_dir=root_dir,
        train_split_name="train",
        val_split_name="val",
        test_split_name="test",
    )

    model_cfg = ModelConfig(
        img_size=224,
        backbone_name="vit_base_patch16_224",  # replace with USF-MAE encoder name if available
        backbone_pretrained=False,             # set True if loading pretrained weights
        embedding_dim=768,                     # overwritten at runtime
        gnn_hidden_dim=256,
        gnn_num_layers=2,
        domain_emb_dim=16,
        dropout=0.2,
        knn_k=10,
    )

    al_cfg = ActiveLearningConfig(
        initial_labeled_fraction=0.05,
        acquisition_batch_size=32,
        num_rounds=10,
        mc_dropout_passes=10,
        lambda_uncertainty=1.0,
        lambda_coverage=1.0,
        lambda_domain=1.0,
    )

    training_cfg = TrainingConfig(
        num_epochs_per_round=30,
        learning_rate=1e-3,
        weight_decay=1e-4,
        batch_size_embeddings=32,
        random_seed=42,
    )

    return ExperimentConfig(
        data=data_cfg,
        model=model_cfg,
        al=al_cfg,
        training=training_cfg,
    )


def experiment_to_flat_config(exp_cfg: ExperimentConfig) -> Dict[str, Any]:
    """Flatten nested ExperimentConfig into a flat dict for wandb.config.

    Keys are chosen to be explicit and sweep-friendly.
    """
    flat: Dict[str, Any] = {
        # Data
        "csv_path": exp_cfg.data.csv_path,
        "root_dir": exp_cfg.data.root_dir,
        "train_split_name": exp_cfg.data.train_split_name,
        "val_split_name": exp_cfg.data.val_split_name,
        "test_split_name": exp_cfg.data.test_split_name,
        # Model
        "img_size": exp_cfg.model.img_size,
        "backbone_name": exp_cfg.model.backbone_name,
        "backbone_pretrained": exp_cfg.model.backbone_pretrained,
        "embedding_dim": exp_cfg.model.embedding_dim,
        "gnn_hidden_dim": exp_cfg.model.gnn_hidden_dim,
        "gnn_num_layers": exp_cfg.model.gnn_num_layers,
        "domain_emb_dim": exp_cfg.model.domain_emb_dim,
        "dropout": exp_cfg.model.dropout,
        "knn_k": exp_cfg.model.knn_k,
        # Active learning
        "initial_labeled_fraction": exp_cfg.al.initial_labeled_fraction,
        "acquisition_batch_size": exp_cfg.al.acquisition_batch_size,
        "num_rounds": exp_cfg.al.num_rounds,
        "mc_dropout_passes": exp_cfg.al.mc_dropout_passes,
        "lambda_uncertainty": exp_cfg.al.lambda_uncertainty,
        "lambda_coverage": exp_cfg.al.lambda_coverage,
        "lambda_domain": exp_cfg.al.lambda_domain,
        # Training
        "num_epochs_per_round": exp_cfg.training.num_epochs_per_round,
        "learning_rate": exp_cfg.training.learning_rate,
        "weight_decay": exp_cfg.training.weight_decay,
        "batch_size_embeddings": exp_cfg.training.batch_size_embeddings,
        "random_seed": exp_cfg.training.random_seed,
    }
    return flat


def flat_config_to_experiment(flat_cfg: Dict[str, Any]) -> ExperimentConfig:
    """Reconstruct ExperimentConfig from a flat dictionary (e.g., wandb.config).

    This function assumes all required keys are present (as created by
    experiment_to_flat_config). It is intentionally strict so that sweeps
    stay fully reproducible.
    """
    data_cfg = DataConfig(
        csv_path=flat_cfg["csv_path"],
        root_dir=flat_cfg["root_dir"],
        train_split_name=flat_cfg["train_split_name"],
        val_split_name=flat_cfg["val_split_name"],
        test_split_name=flat_cfg["test_split_name"],
    )

    model_cfg = ModelConfig(
        img_size=flat_cfg["img_size"],
        backbone_name=flat_cfg["backbone_name"],
        backbone_pretrained=flat_cfg["backbone_pretrained"],
        embedding_dim=flat_cfg["embedding_dim"],
        gnn_hidden_dim=flat_cfg["gnn_hidden_dim"],
        gnn_num_layers=flat_cfg["gnn_num_layers"],
        domain_emb_dim=flat_cfg["domain_emb_dim"],
        dropout=flat_cfg["dropout"],
        knn_k=flat_cfg["knn_k"],
    )

    al_cfg = ActiveLearningConfig(
        initial_labeled_fraction=flat_cfg["initial_labeled_fraction"],
        acquisition_batch_size=flat_cfg["acquisition_batch_size"],
        num_rounds=flat_cfg["num_rounds"],
        mc_dropout_passes=flat_cfg["mc_dropout_passes"],
        lambda_uncertainty=flat_cfg["lambda_uncertainty"],
        lambda_coverage=flat_cfg["lambda_coverage"],
        lambda_domain=flat_cfg["lambda_domain"],
    )

    training_cfg = TrainingConfig(
        num_epochs_per_round=flat_cfg["num_epochs_per_round"],
        learning_rate=flat_cfg["learning_rate"],
        weight_decay=flat_cfg["weight_decay"],
        batch_size_embeddings=flat_cfg["batch_size_embeddings"],
        random_seed=flat_cfg["random_seed"],
    )

    return ExperimentConfig(
        data=data_cfg,
        model=model_cfg,
        al=al_cfg,
        training=training_cfg,
    )
