"""
Augment OGBench datasets with language labels.

This script loads OGBench datasets and augments them with language descriptions
using either template-based or VLM-based labelers.
"""
import argparse
import numpy as np
import ogbench
from pathlib import Path
from typing import Optional

from goalconditionedrl.language.templates.cube import CubeTemplateLabeler
from goalconditionedrl.language.templates.scene import SceneTemplateLabeler


def augment_dataset(
    task_name: str,
    labeler_type: str = "template",
    output_dir: Optional[str] = None,
    num_samples: Optional[int] = None,
    device: str = "cuda",
    verbose: bool = True,
):
    """
    Augment a dataset with language labels.

    Args:
        task_name: OGBench task name
        labeler_type: 'template' or 'vlm'
        output_dir: Where to save augmented dataset
        num_samples: Max number of trajectories to label (None = all)
        device: 'cuda' or 'cpu' (for VLM)
        verbose: Print progress
    """
    # Create output directory
    if output_dir is None:
        output_dir = Path.cwd() / "augmented_datasets" / task_name
    else:
        output_dir = Path(output_dir) / task_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Augmenting {task_name} with {labeler_type} labeler...")
        print(f"Output: {output_dir}")

    # Load environment and datasets
    try:
        env, train_dataset, val_dataset = ogbench.make_env_and_datasets(task_name)
    except Exception as e:
        print(f"Error loading task {task_name}: {e}")
        return

    # Create labeler
    if labeler_type == "template":
        # Infer template type from task name
        if "cube" in task_name.lower():
            labeler = CubeTemplateLabeler()
        else:
            labeler = SceneTemplateLabeler()
        if verbose:
            print(f"Using template labeler")
    elif labeler_type == "vlm":
        try:
            from goalconditionedrl.language.vlm.llava_labeler import LLaVALabeler

            labeler = LLaVALabeler(device=device)
            if verbose:
                print(f"Using VLM labeler on {device}")
        except ImportError:
            print("VLM labeler requires: uv sync --extra vlm")
            return
    else:
        raise ValueError(f"Unknown labeler type: {labeler_type}")

    # Process training dataset
    _augment_split(
        train_dataset,
        labeler,
        output_dir / "train",
        num_samples,
        verbose,
        split_name="training",
    )

    # Process validation dataset
    _augment_split(
        val_dataset,
        labeler,
        output_dir / "val",
        num_samples,
        verbose,
        split_name="validation",
    )

    if verbose:
        print(f"\n✓ Augmentation complete!")
        print(f"  Train: {output_dir / 'train' / 'augmented.npz'}")
        print(f"  Val: {output_dir / 'val' / 'augmented.npz'}")


def _augment_split(dataset, labeler, output_dir, max_samples, verbose, split_name):
    """Augment a single dataset split."""
    output_dir.mkdir(parents=True, exist_ok=True)

    language_labels = []
    num_processed = 0
    max_idx = min(len(dataset), max_samples) if max_samples else len(dataset)

    for i in range(max_idx):
        try:
            sample = dataset[i]

            # Extract obs and goal
            if isinstance(sample, dict):
                obs = sample.get("obs")
                goal = sample.get("goal")
            else:
                obs, goal = sample[:2]

            if obs is None or goal is None:
                label = "Reach the goal state."
            else:
                # Generate label
                label = labeler.label(obs, goal)

            language_labels.append(label)
            num_processed += 1

            if verbose and (i + 1) % max(1, max_idx // 10) == 0:
                print(
                    f"  {split_name}: {i + 1}/{max_idx} labeled "
                    f"({100 * (i + 1) / max_idx:.0f}%)"
                )

        except Exception as e:
            language_labels.append(f"[Error: {type(e).__name__}]")
            num_processed += 1

    # Save augmented dataset
    output_file = output_dir / "augmented.npz"
    np.savez(
        output_file,
        language_labels=np.array(language_labels, dtype=object),
    )

    if verbose:
        print(f"  ✓ Saved {num_processed} labels to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Augment OGBench datasets with language labels"
    )
    parser.add_argument("--task", required=True, help="OGBench task name")
    parser.add_argument(
        "--labeler",
        choices=["template", "vlm"],
        default="template",
        help="Labeler type",
    )
    parser.add_argument("--output", help="Output directory")
    parser.add_argument(
        "--num-samples", type=int, help="Max number of samples to label"
    )
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda", help="Device for VLM"
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress output")

    args = parser.parse_args()

    augment_dataset(
        task_name=args.task,
        labeler_type=args.labeler,
        output_dir=args.output,
        num_samples=args.num_samples,
        device=args.device,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
