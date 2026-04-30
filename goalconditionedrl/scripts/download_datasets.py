"""
Download OGBench datasets for development and evaluation.

This script downloads a subset of OGBench datasets that support language augmentation.
"""
import ogbench
import argparse
from pathlib import Path


AVAILABLE_DATASETS = {
    "pointmaze": [
        "pointmaze-medium-navigate-v0",
        "pointmaze-large-navigate-v0",
        "pointmaze-giant-navigate-v0",
        "pointmaze-teleport-navigate-v0",
        "pointmaze-medium-stitch-v0",
        "pointmaze-large-stitch-v0",
        "pointmaze-giant-stitch-v0",
        "pointmaze-teleport-stitch-v0",
    ],
    "antmaze": [
        "antmaze-medium-navigate-v0",
        "antmaze-large-navigate-v0",
        "antmaze-giant-navigate-v0",
        "antmaze-teleport-navigate-v0",
        "antmaze-medium-stitch-v0",
        "antmaze-large-stitch-v0",
        "antmaze-giant-stitch-v0",
        "antmaze-teleport-stitch-v0",
        "antmaze-medium-explore-v0",
        "antmaze-large-explore-v0",
        "antmaze-teleport-explore-v0",
    ],
    "humanoidmaze": [
        "humanoidmaze-medium-navigate-v0",
        "humanoidmaze-large-navigate-v0",
        "humanoidmaze-giant-navigate-v0",
        "humanoidmaze-medium-stitch-v0",
        "humanoidmaze-large-stitch-v0",
        "humanoidmaze-giant-stitch-v0",
    ],
    "antsoccer": [
        "antsoccer-arena-navigate-v0",
        "antsoccer-medium-navigate-v0",
        "antsoccer-arena-stitch-v0",
        "antsoccer-medium-stitch-v0",
    ],
    "visual-antmaze": [
        "visual-antmaze-medium-navigate-v0",
        "visual-antmaze-large-navigate-v0",
        "visual-antmaze-giant-navigate-v0",
        "visual-antmaze-teleport-navigate-v0",
        "visual-antmaze-medium-stitch-v0",
        "visual-antmaze-large-stitch-v0",
        "visual-antmaze-giant-stitch-v0",
        "visual-antmaze-teleport-stitch-v0",
        "visual-antmaze-medium-explore-v0",
        "visual-antmaze-large-explore-v0",
        "visual-antmaze-teleport-explore-v0",
    ],
    "visual-humanoidmaze": [
        "visual-humanoidmaze-medium-navigate-v0",
        "visual-humanoidmaze-large-navigate-v0",
        "visual-humanoidmaze-giant-navigate-v0",
        "visual-humanoidmaze-medium-stitch-v0",
        "visual-humanoidmaze-large-stitch-v0",
        "visual-humanoidmaze-giant-stitch-v0",
    ],
    "cube": [
        "cube-single-play-v0",
        "cube-double-play-v0",
        "cube-triple-play-v0",
        "cube-quadruple-play-v0",
    ],
    "scene": [
        "scene-play-v0",
    ],
    "puzzle": [
        "puzzle-3x3-play-v0",
        "puzzle-4x4-play-v0",
        "puzzle-4x5-play-v0",
        "puzzle-4x6-play-v0",
    ],
    "visual-cube": [
        "visual-cube-single-play-v0",
        "visual-cube-double-play-v0",
        "visual-cube-triple-play-v0",
        "visual-cube-quadruple-play-v0",
    ],
    "visual-scene": [
        "visual-scene-play-v0",
    ],
    "visual-puzzle": [
        "visual-puzzle-3x3-play-v0",
        "visual-puzzle-4x4-play-v0",
        "visual-puzzle-4x5-play-v0",
        "visual-puzzle-4x6-play-v0",
    ],
    "powderworld": [
        "powderworld-easy-play-v0",
        "powderworld-medium-play-v0",
        "powderworld-hard-play-v0",
    ],
}


def download_datasets(
    dataset_names: list,
    dataset_dir: str = "~/.ogbench/data",
):
    """
    Download specified OGBench datasets.

    Args:
        dataset_names: List of dataset names to download
        dataset_dir: Directory to save datasets
    """
    print(f"Downloading {len(dataset_names)} datasets to {dataset_dir}...")
    try:
        ogbench.download_datasets(
            dataset_names,
            dataset_dir=dataset_dir,
        )
        print(f"✓ Successfully downloaded {len(dataset_names)} datasets")
    except Exception as e:
        print(f"✗ Error downloading datasets: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Download OGBench datasets")
    parser.add_argument(
        "--category",
        choices=list(AVAILABLE_DATASETS.keys()) + ["all"],
        default="cube",
        help="Dataset category to download",
    )
    parser.add_argument(
        "--dataset-dir",
        default="~/.ogbench/data",
        help="Directory to save datasets",
    )
    args = parser.parse_args()

    # if args.category == "all":
    #     datasets = []
    #     for category_datasets in AVAILABLE_DATASETS.values():
    #         datasets.extend(category_datasets)
    # else:
    #     datasets = AVAILABLE_DATASETS[args.category]

    datasets = [
        'pointmaze-medium-navigate-v0',
        'pointmaze-medium-stitch-v0',
        'antmaze-medium-navigate-v0',
        'antmaze-medium-stitch-v0',
        'humanoidmaze-medium-navigate-v0',
        'humanoidmaze-medium-stitch-v0',
        'antsoccer-arena-navigate-v0',
        'antsoccer-arena-stitch-v0',
        'visual-antmaze-medium-navigate-v0',
        'visual-antmaze-medium-stitch-v0',
        'visual-humanoidmaze-medium-navigate-v0',
        'visual-humanoidmaze-medium-stitch-v0',
        'cube-single-play-v0',
        'scene-play-v0',
        'puzzle-3x3-play-v0',
        'visual-cube-single-play-v0',
        'visual-scene-play-v0',
        'visual-puzzle-3x3-play-v0',
        'powderworld-easy-play-v0',
    ]


    print(f"Downloading {args.category} datasets:")
    for ds in datasets:
        print(f"  - {ds}")
    print()

    download_datasets(datasets, args.dataset_dir)


if __name__ == "__main__":
    main()
