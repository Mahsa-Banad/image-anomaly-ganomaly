"""

Usage:
    python scripts/organize_mvtec.py --mvtec-dir .mvtec_kaggle --category bottle
"""
import argparse
import shutil
from pathlib import Path


def organize_category(category_dir: Path, good_dir: Path, anomaly_dir: Path) -> None:
    good_dir.mkdir(parents=True, exist_ok=True)
    anomaly_dir.mkdir(parents=True, exist_ok=True)

    train_good = category_dir / "train" / "good"
    n_good = 0
    if train_good.exists():
        for img in sorted(train_good.glob("*.png")):
            shutil.copy2(img, good_dir / f"train_{img.name}")
            n_good += 1
    else:
        print(f"  WARNING: {train_good} not found.")

    test_dir = category_dir / "test"
    n_anomaly = 0
    if test_dir.exists():
        for defect_folder in sorted(test_dir.iterdir()):
            if not defect_folder.is_dir() or defect_folder.name == "good":
                continue
            for img in sorted(defect_folder.glob("*.png")):
                shutil.copy2(img, anomaly_dir / f"{defect_folder.name}_{img.name}")
                n_anomaly += 1
    else:
        print(f"  WARNING: {test_dir} not found.")

    print(f"Organized: {n_good} good images -> {good_dir}")
    print(f"Organized: {n_anomaly} anomaly images -> {anomaly_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Organize an already-downloaded MVTec AD category")
    parser.add_argument(
        "--mvtec-dir",
        type=str,
        required=True,
        help="Path to the folder containing category subfolders (e.g. .mvtec_kaggle)",
    )
    parser.add_argument("--category", type=str, required=True, help="Category name, e.g. bottle")
    parser.add_argument("--output-dir", type=str, default=".", help="Project root (default: current directory)")
    args = parser.parse_args()

    category_dir = Path(args.mvtec_dir) / args.category
    if not category_dir.exists():
        raise FileNotFoundError(f"Category folder not found: {category_dir}")

    good_dir = Path(args.output_dir) / "data" / "good"
    anomaly_dir = Path(args.output_dir) / "data" / "anomaly"
    organize_category(category_dir, good_dir, anomaly_dir)

    print("\nNext steps:")
    print("  python -m src.train --data-dir data/good --epochs 100")
    print("  python -m src.evaluate --good-dir data/good --anomaly-dir data/anomaly")


if __name__ == "__main__":
    main()
