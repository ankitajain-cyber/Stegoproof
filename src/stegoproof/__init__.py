"""StegoProof forensic steganalysis and calibrated likelihood-ratio package."""

__version__ = "0.1.0"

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
]
