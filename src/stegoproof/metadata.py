"""Image metadata extraction for StegoProof.

Reads basic image properties and EXIF data with Pillow and returns a plain,
JSON-friendly dictionary that the report and the app can use.
"""

import io
from pathlib import Path

from PIL import ExifTags, Image, UnidentifiedImageError

MAX_VALUE_LENGTH = 200  # keep very long EXIF values from flooding the report

# EXIF entries that are only pointers to other blocks, not real metadata
POINTER_TAGS = {0x8769, 0x8825, 0xA005}


def _clean_value(value):
    """Turn any EXIF value into a short, printable string."""
    if isinstance(value, bytes):
        shown = value[:32].hex()
        suffix = "..." if len(value) > 32 else ""
        return "<%d bytes: %s%s>" % (len(value), shown, suffix)
    text = str(value)
    if len(text) > MAX_VALUE_LENGTH:
        text = text[:MAX_VALUE_LENGTH] + "..."
    return text


def _named_tags(ifd, tag_table):
    """Map numeric EXIF tag ids to readable names."""
    result = {}
    for tag_id, value in ifd.items():
        if tag_id in POINTER_TAGS:
            continue
        name = tag_table(tag_id).name if _is_known(tag_table, tag_id) else str(tag_id)
        result[name] = _clean_value(value)
    return result


def _is_known(tag_table, tag_id):
    try:
        tag_table(tag_id)
        return True
    except ValueError:
        return False


def _extract(img):
    exif = img.getexif()

    main_tags = _named_tags(exif, ExifTags.Base)
    exif_ifd = _named_tags(exif.get_ifd(ExifTags.IFD.Exif), ExifTags.Base)
    gps_ifd = _named_tags(exif.get_ifd(ExifTags.IFD.GPSInfo), ExifTags.GPS)

    all_tags = {}
    all_tags.update(main_tags)
    all_tags.update(exif_ifd)

    comment = img.info.get("comment")
    if isinstance(comment, bytes):
        comment = comment.decode("utf-8", errors="replace")

    return {
        "readable": True,
        "error": None,
        "format": img.format,
        "mode": img.mode,
        "width": img.width,
        "height": img.height,
        "has_exif": len(all_tags) > 0 or len(gps_ifd) > 0,
        "exif": all_tags,
        "gps_present": len(gps_ifd) > 0,
        "gps": gps_ifd,
        "has_icc_profile": "icc_profile" in img.info,
        "jpeg_comment": _clean_value(comment) if comment else None,
        "info_keys": sorted(str(k) for k in img.info.keys()),
    }


def _unreadable(message):
    return {"readable": False, "error": message}


def extract_metadata(path):
    """Extract metadata from an image file on disk."""
    try:
        with Image.open(Path(path)) as img:
            return _extract(img)
    except FileNotFoundError:
        return _unreadable("File not found: %s" % path)
    except UnidentifiedImageError:
        return _unreadable("Not a recognised image file")
    except Exception as exc:
        return _unreadable("Could not read image: %s" % exc)


def extract_metadata_from_bytes(data):
    """Extract metadata from uploaded bytes."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            return _extract(img)
    except UnidentifiedImageError:
        return _unreadable("Not a recognised image file")
    except Exception as exc:
        return _unreadable("Could not read image: %s" % exc)
