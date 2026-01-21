import argparse
from typing import Dict, Any, Optional

import wandb

from .config import (
    ExperimentConfig,
    build_default_experiment,
    experiment_to_flat_config,
    flat_config_to_experiment,
)
from .trainer import run_active_learning
from .logging_utils import create_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="USF-GAL Active Learning Experiment")

    # Required paths
    p.add_argument("--csv", type=str, required=True,
                   help="Path to metadata CSV (columns: image_path,label,domain,split).")
    p.add_argument("--root", type=str, required=True,
                   help="Root directory containing images (root/image_path must exist).")

    # Outputs + cache
    p.add_argument("--out_dir", type=str, default=None,
                   help="Where to save runs/checkpoints. If omitted, defaults to <csv_dir>/runs/<timestamp>.")
    p.add_argument("--cache_dir", type=str, default=None,
                   help="Where to save cached harmonizer/embeddings/graph bundle. If omitted, defaults to <csv_dir>/cache.")
    p.add_argument("--run_name", type=str, default=None,
                   help="Optional run subfolder name. If omitted, uses timestamp (or out_dir directly if empty).")

    # W&B
    p.add_argument("--project", type=str, default="usf_gal", help="W&B project name.")
    p.add_argument("--entity", type=str, default=None, help="W&B entity (team/username).")
    p.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name.")
    p.add_argument("--wandb-mode", type=str, default="online",
                   choices=["online", "offline", "disabled"],
                   help="W&B mode: online/offline/disabled.")

    # ----------------------------
    # Overrides (all optional)
    # ----------------------------

    # Active Learning
    p.add_argument("--initial_labeled_fraction", type=float, default=None)
    p.add_argument("--acquisition_batch_size", type=int, default=None)
    p.add_argument("--num_rounds", type=int, default=None)
    p.add_argument("--mc_dropout_passes", type=int, default=None)

    p.add_argument("--lambda_uncertainty", type=float, default=None)
    p.add_argument("--lambda_coverage", type=float, default=None)
    p.add_argument("--lambda_domain", type=float, default=None)

    # Training
    p.add_argument("--num_epochs_per_round", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--batch_size_embeddings", type=int, default=None)
    p.add_argument("--random_seed", type=int, default=None)

    # Model / Graph
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--backbone_name", type=str, default=None)
    p.add_argument("--backbone_pretrained", action="store_true",
                   help="Force pretrained backbone=True.")
    p.add_argument("--no_backbone_pretrained", action="store_true",
                   help="Force pretrained backbone=False.")
    p.add_argument("--gnn_hidden_dim", type=int, default=None)
    p.add_argument("--gnn_num_layers", type=int, default=None)
    p.add_argument("--domain_emb_dim", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--knn_k", type=int, default=None)

    return p.parse_args()


def _apply_overrides_to_flat(flat_cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Apply CLI overrides into a flat config dict (used for both disabled mode and wandb defaults)."""
    # Always set these from CLI
    flat_cfg["csv_path"] = args.csv
    flat_cfg["root_dir"] = args.root

    # Optional: store these in wandb config too (harmless extra keys)
    if args.out_dir is not None:
        flat_cfg["out_dir"] = args.out_dir
    if args.cache_dir is not None:
        flat_cfg["cache_dir"] = args.cache_dir
    if args.run_name is not None:
        flat_cfg["run_name"] = args.run_name

    # Numeric overrides
    maybe_map = {
        # AL
        "initial_labeled_fraction": args.initial_labeled_fraction,
        "acquisition_batch_size": args.acquisition_batch_size,
        "num_rounds": args.num_rounds,
        "mc_dropout_passes": args.mc_dropout_passes,
        "lambda_uncertainty": args.lambda_uncertainty,
        "lambda_coverage": args.lambda_coverage,
        "lambda_domain": args.lambda_domain,
        # Training
        "num_epochs_per_round": args.num_epochs_per_round,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size_embeddings": args.batch_size_embeddings,
        "random_seed": args.random_seed,
        # Model/Graph
        "img_size": args.img_size,
        "backbone_name": args.backbone_name,
        "gnn_hidden_dim": args.gnn_hidden_dim,
        "gnn_num_layers": args.gnn_num_layers,
        "domain_emb_dim": args.domain_emb_dim,
        "dropout": args.dropout,
        "knn_k": args.knn_k,
    }
    for k, v in maybe_map.items():
        if v is not None:
            flat_cfg[k] = v

    # Boolean override for pretrained
    if args.backbone_pretrained and args.no_backbone_pretrained:
        raise ValueError("Choose only one: --backbone_pretrained OR --no_backbone_pretrained")
    if args.backbone_pretrained:
        flat_cfg["backbone_pretrained"] = True
    if args.no_backbone_pretrained:
        flat_cfg["backbone_pretrained"] = False

    return flat_cfg


def main() -> None:
    args = parse_args()
    logger = create_logger()

    # Build base config then apply overrides (in flat form)
    base_exp_cfg: ExperimentConfig = build_default_experiment(csv_path=args.csv, root_dir=args.root)
    flat_cfg = experiment_to_flat_config(base_exp_cfg)
    flat_cfg = _apply_overrides_to_flat(flat_cfg, args)

    # Disabled: no wandb, just run once with CLI overrides
    if args.wandb_mode == "disabled":
        logger.info("Running WITHOUT Weights & Biases logging.")
        exp_cfg = flat_config_to_experiment(flat_cfg)

        run_active_learning(
            exp_cfg,
            logger=logger,
            wb_run=None,
            out_dir=args.out_dir,
            cache_dir=args.cache_dir,
            run_name=args.run_name,
        )
        return

    # W&B: use flat_cfg as defaults (sweeps can override these keys)
    logger.info("Initializing Weights & Biases...")
    wb_run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=args.wandb_run_name,
        config=flat_cfg,
        mode=args.wandb_mode,
    )

    cfg_dict = dict(wandb.config)
    exp_cfg = flat_config_to_experiment(cfg_dict)

    # Allow sweeps to set out/cache/run_name too
    out_dir = cfg_dict.get("out_dir", args.out_dir)
    cache_dir = cfg_dict.get("cache_dir", args.cache_dir)
    run_name = cfg_dict.get("run_name", args.run_name)

    logger.info("Starting USF-GAL active learning run.")
    try:
        run_active_learning(
            exp_cfg,
            logger=logger,
            wb_run=wb_run,
            out_dir=out_dir,
            cache_dir=cache_dir,
            run_name=run_name,
        )
    finally:
        logger.info("Finishing Weights & Biases run.")
        wb_run.finish()


if __name__ == "__main__":
    main()
