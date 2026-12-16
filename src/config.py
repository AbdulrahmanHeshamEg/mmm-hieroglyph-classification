"""Central configuration for the MMM Hieroglyph ML project."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    # Default dataset source (can be a .zip file or an extracted MMM directory)
    default_data_path: Path = Path(r"d:\AB.H\Downloads\MMM (1).zip")
    output_dir: Path = Path("outputs")

    # Reproducibility
    random_state: int = 42
    test_size: float = 0.20

    # Filtering & 3-bucket thresholds (based on full dataset class counts)
    min_class_count: int = 5
    tail_max_count: int = 19      # Tail:   5 - 19 images  (338 classes)
    medium_max_count: int = 49    # Medium: 20 - 49 images (65 classes)
    # Head: >= 50 images (53 classes)

    # Image preprocessing
    image_size: tuple[int, int] = (64, 64)
    use_autocontrast: bool = True

    # HOG parameters
    hog_orientations: int = 9
    hog_pixels_per_cell: tuple[int, int] = (8, 8)
    hog_cells_per_block: tuple[int, int] = (2, 2)

    # Balancing targets (applied strictly to X_train only)
    head_undersample_cap: int = 120
    tail_oversample_target: int = 25

    # Writing style groups from the MMM paper
    style_categories: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "printed": ("UNC", "DEN", "MED"),
            "handwritten": ("ABD", "SPL", "STH", "BIO"),
            "physical": ("GLH", "STN", "BAH"),
        }
    )


DEFAULT_CONFIG = ProjectConfig()
