
import os
import torch

from config import ExperimentConfig
from train_utils import (
    set_random_seed_from_time,
    create_dataloaders,
    create_model,
    train_with_schedule,
    make_experiment_root,
    make_run_dir_for_regime,
    plot_history,
    write_log,
    plot_comparison,
)


def main():
    cfg = ExperimentConfig()

    if not os.path.isdir(cfg.data_root):
        raise FileNotFoundError(
            f"data_root does not exist: {cfg.data_root}\n"
            "Edit config.py and set data_root to the folder containing BasicShapes/ and GeomShapes/."
        )

    #random seed from time not 42
    seed = set_random_seed_from_time()
    print(f"Using random seed: {seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data (shared for all regimes)
    (basic_train_loader,
     geom_train_loader,
     geom_val_loader,
     geom_test_loader,
     num_classes,
     class_names) = create_dataloaders(cfg)

    print("Classes:", class_names)
    in_dim = cfg.img_size * cfg.img_size

    # Experiment root folder
    exp_root = make_experiment_root(cfg, seed)
    print("Experiment root:", exp_root)

    histories_by_regime = {}

    if cfg.run_all_regimes:
        regimes = cfg.regimes_to_run
    else:
        regimes = (cfg.regime,)  # single-element tuple

    for regime in regimes:
        print("\n==============================")
        print(f"Running regime: {regime}")
        print("==============================")

        # New model per regime (same config & seed, same data)
        model = create_model(cfg, in_dim=in_dim, num_classes=num_classes)

        history, final_val_acc, final_test_acc = train_with_schedule(
            cfg,
            model,
            basic_train_loader,
            geom_train_loader,
            geom_val_loader,
            geom_test_loader,
            device,
            regime=regime,
        )

        histories_by_regime[regime] = history

        # Per-regime folder and outputs
        run_dir = make_run_dir_for_regime(exp_root, regime)
        print("Run directory for regime", regime, ":", run_dir)

        plot_history(history, run_dir)
        write_log(cfg, seed, run_dir, regime, history, final_val_acc, final_test_acc)

    # If more than one regime, create comparison plots at experiment root
    if len(histories_by_regime) > 1:
        print("\nCreating comparison plots across regimes...")
        plot_comparison(histories_by_regime, exp_root)

    print("\nDone.")


if __name__ == "__main__":
    main()
