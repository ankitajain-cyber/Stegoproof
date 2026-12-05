"""StegoProof forensic steganalysis and calibrated likelihood-ratio package."""

__version__ = "0.2.0"

from stegoproof.calibrator import (
    ForensicLRCalibrator,
    compute_cllr,
    compute_cllr_min_pav,
    compute_ece,
    compute_eer,
    load_scores_csv,
    render_tippett_plot_bytes,
)
from stegoproof.dataset_splits import (
    build_alaska2_splits,
    discover_alaska2_ids,
)
from stegoproof.detector import (
    SRMFilterBank,
    StegoDetector,
    StegoNet,
    preprocess_image_bytes,
)
from stegoproof.hashing import (
    hash_report_for_bytes,
    hash_report_for_file,
    ist_now,
    sha256_bytes,
    sha256_file,
)
from stegoproof.heatmap import (
    generate_block_heatmap_from_bytes,
    generate_block_heatmap_from_file,
)
from stegoproof.jpeg_structure import (
    analyze_jpeg_bytes,
    analyze_jpeg_file,
)
from stegoproof.metadata import (
    extract_metadata,
    extract_metadata_from_bytes,
)
from stegoproof.pdf_report import (
    build_support_pdf_bytes,
    save_support_pdf,
)
from stegoproof.robustness import (
    RECOMPRESSION_TIERS,
    evaluate_robustness_tiers,
    simulate_recompression_bytes,
)

__all__ = [
    "__version__",
    "sha256_file",
    "sha256_bytes",
    "ist_now",
    "hash_report_for_file",
    "hash_report_for_bytes",
    "extract_metadata",
    "extract_metadata_from_bytes",
    "analyze_jpeg_bytes",
    "analyze_jpeg_file",
    "generate_block_heatmap_from_bytes",
    "generate_block_heatmap_from_file",
    "build_support_pdf_bytes",
    "save_support_pdf",
    "discover_alaska2_ids",
    "build_alaska2_splits",
    "SRMFilterBank",
    "StegoNet",
    "StegoDetector",
    "preprocess_image_bytes",
    "ForensicLRCalibrator",
    "compute_cllr",
    "compute_cllr_min_pav",
    "compute_ece",
    "compute_eer",
    "load_scores_csv",
    "render_tippett_plot_bytes",
    "RECOMPRESSION_TIERS",
    "simulate_recompression_bytes",
    "evaluate_robustness_tiers",
]
