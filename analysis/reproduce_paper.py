"""
Reproduce all figures and tables from the paper.

Usage:
    python -m analysis.reproduce_paper                # Run all stages
    python -m analysis.reproduce_paper --stage phi     # Reconstruct pheromone fields only
    python -m analysis.reproduce_paper --stage models  # Fit hazard models only
    python -m analysis.reproduce_paper --stage figures  # Generate paper figures only
    python -m analysis.reproduce_paper --stage controls # Generate negative control figures only

Run from the project root directory.
"""

import argparse
import logging
from pathlib import Path

from analysis.config import DATA_DIR, EXPERIMENTS
from analysis.figures.phi_reconstruction import generate_arrestant_phi
from analysis.models.feature_comparison import run_comprehensive_comparison, create_latex_table
from analysis.figures.paper_figures import (
    plot_all_colonies_activity,
    plot_all_colonies_clustering,
    plot_all_colonies_empirical_hazards,
    plot_model_comparison_combined,
    plot_phi_field_snapshot,
)
from analysis.figures.negative_controls import main as generate_negative_controls

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("reproduce_paper")



def run_phi(experiments=EXPERIMENTS):
    for exp in experiments:
        logger.info("Reconstructing phi field for %s", exp)
        generate_arrestant_phi(experiment=exp, tau=3600.0, ell=1.0)


def run_models(experiments=EXPERIMENTS):
    for exp in experiments:
        logger.info("Running feature comparison for %s", exp)
        results = run_comprehensive_comparison(experiment=exp)

        csv_path = DATA_DIR / f"{exp}_comprehensive_feature_comparison.csv"
        results.to_csv(csv_path, index=False)

        latex = create_latex_table(results, exp)
        tex_path = DATA_DIR / f"{exp}_feature_comparison_table.tex"
        with open(tex_path, "w") as f:
            f.write(latex)
        logger.info("Saved results to %s and %s", csv_path, tex_path)


PHI_SNAPSHOT_FRAMES = {
    "KA050": [1000, 24000, 30000, 109000],
    "KC048": [1000, 27000, 68000, 84000],
}


def run_figures(experiments=EXPERIMENTS):
    logger.info("Generating combined all-colony figures")
    plot_all_colonies_activity()
    plot_all_colonies_clustering()
    plot_all_colonies_empirical_hazards()
    plot_model_comparison_combined()

    for exp, frames in PHI_SNAPSHOT_FRAMES.items():
        logger.info("Generating phi snapshots for %s at frames %s", exp, frames)
        plot_phi_field_snapshot(exp, target_frames=frames)


def run_controls():
    logger.info("Generating negative control figures")
    generate_negative_controls()


STAGES = {
    "phi": run_phi,
    "models": run_models,
    "figures": run_figures,
    "controls": run_controls,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=list(STAGES.keys()), help="Run a single stage (default: all)")
    args = parser.parse_args()

    if args.stage:
        logger.info("Running stage: %s", args.stage)
        STAGES[args.stage]()
    else:
        logger.info("Running full pipeline: phi -> models -> figures -> controls")
        run_phi()
        run_models()
        run_figures()
        run_controls()

    logger.info("Done. Figures saved to %s", DATA_DIR / "paper_figures")


if __name__ == "__main__":
    main()
