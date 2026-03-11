# -*- coding: utf-8 -*-
"""
Tile-me-maybe 0.11

Mål:
- läsa original WSI-DICOM en gång
- ingen frames/-dump till disk
- hantera metadata och frame-ordning på CPU
- använda GPU om tillgänglig för 2x-downsampling / pyramidbygge
- bygga level_0 som metadata-korrigerad derived-klon med original encoded PixelData bevarad
- bygga lägre nivåer i RAM och skriva ut mindre nivåer som derived DICOM-instancer
- stöd för enskild fil eller katalog (rekursivt)

Viktiga guardrails:
- Om källan redan är lossy (t.ex. JPEG Baseline) kan verktyget inte återställa information som redan är borta.
  Den kan däremot undvika ytterligare lossy-rekomprimering i level_0 och skriva mindre lägre nivåer okomprimerat.
- För riktigt stora lägre nivåer (t.ex. level_1-level_3) blir okomprimerad DICOM ofta för stor.
  Dessa nivåer kan därför markeras som "built in RAM" men "not written" om de passerar storleksgränsen.
- GPU används här som accelerator för pixeloperationer; DICOM-parsing och provenance ligger kvar på CPU.

Praktisk strategi:
1) memory-map / sekventiell läsning av originalfilen
2) level_0 klonas direkt från källans PixelData (snabbast, ingen ny förlust)
3) level_1 byggs direkt från source frames -> RGB -> 2x2 -> avg_pool/downsample -> full nivå-raster i RAM
4) level_2..N byggs från föregående raster i RAM, helst med GPU
5) mindre nivåer skrivs som metadata-korrekta derived DICOM-instancer i samma serie
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import logging
import mmap
import sys
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.encaps import generate_frames
from pydicom.filebase import DicomFileLike
from pydicom.sequence import Sequence as DicomSequence
from pydicom.uid import ExplicitVRLittleEndian, UID, generate_uid
from PIL import Image, UnidentifiedImageError

torch = None
F = None
TORCH_IMPORT_ERROR: Optional[str] = None
_TORCH_IMPORT_ATTEMPTED = False

LOGGER = logging.getLogger("tile_me_maybe")

SUPPORTED_TRANSFER_SYNTAXES = {
    "1.2.840.10008.1.2.4.50",  # JPEG Baseline
    "1.2.840.10008.1.2.4.51",  # JPEG Extended
    "1.2.840.10008.1.2.4.90",  # JPEG 2000 Lossless
    "1.2.840.10008.1.2.4.91",  # JPEG 2000 Lossy
}
WSI_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.77.1.6"
DERIVATION_CODE_SPATIAL_RESAMPLING = ("113085", "DCM", "Spatial resampling")
SOURCE_PURPOSE_IMAGE_PROCESSING = ("121322", "DCM", "Source image for image processing operation")
DEFAULT_LEVEL_LOG_INTERVAL = 32
GPU_MEMORY_HEADROOM_FRACTION = 0.25
MIN_GPU_BATCH_TILES = 1


def ensure_torch() -> Tuple[Any, Any]:
    """Lazy-import torch only when the GPU path is actually needed."""
    global torch, F, TORCH_IMPORT_ERROR, _TORCH_IMPORT_ATTEMPTED
    if _TORCH_IMPORT_ATTEMPTED:
        return torch, F
    _TORCH_IMPORT_ATTEMPTED = True
    try:
        import torch as _torch  # type: ignore
        import torch.nn.functional as _F  # type: ignore
        torch = _torch
        F = _F
        TORCH_IMPORT_ERROR = None
    except ImportError as exc:  # pragma: no cover - optional dependency
        torch = None
        F = None
        TORCH_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    return torch, F


class PipelineError(RuntimeError):
    pass


@dataclass
class Geometry:
    rows: int
    cols: int
    total_rows: int
    total_cols: int
    frames: int
    tiles_x: int
    tiles_y: int


@dataclass
class LevelRaster:
    index: int
    width: int
    height: int
    raster: np.ndarray


@dataclass
class SourceStepInfo:
    origin_x: float = 0.0
    origin_y: float = 0.0
    origin_z: float = 0.0
    tile_step_x: Optional[float] = None
    tile_step_y: Optional[float] = None
    pixel_spacing_row: Optional[float] = None
    pixel_spacing_col: Optional[float] = None


# -----------------------------------------------------------------------------
# Logging / helpers
# -----------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@contextmanager
def stage(name: str, **ctx: Any):
    ctx_txt = format_ctx(**ctx)
    LOGGER.info(f"[{name}] start{ctx_txt}")
    try:
        yield
        LOGGER.info(f"[{name}] ok{ctx_txt}")
    except Exception as exc:
        LOGGER.exception(f"[{name}] FAIL{ctx_txt}: {exc}")
        raise


def format_ctx(**ctx: Any) -> str:
    parts = [f"{k}={v}" for k, v in ctx.items() if v is not None]
    return (" | " + ", ".join(parts)) if parts else ""


def die(message: str, **ctx: Any) -> None:
    raise PipelineError(f"{message}{format_ctx(**ctx)}")


def setup_logging(outroot: Path, verbose: bool) -> Path:
    ensure_dir(outroot)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logfile = outroot / f"tile_me_maybe_run_{ts}.log"

    LOGGER.setLevel(logging.DEBUG)
    LOGGER.handlers.clear()

    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))

    LOGGER.addHandler(fh)
    LOGGER.addHandler(ch)
    return logfile


def make_code_item(code_value: str, coding_scheme: str, meaning: str) -> Dataset:
    item = Dataset()
    item.CodeValue = code_value
    item.CodingSchemeDesignator = coding_scheme
    item.CodeMeaning = meaning
    return item


def should_pause_on_exit(argv: Sequence[str]) -> bool:
    return ("--interactive" in argv) and sys.stdin.isatty()


def gpu_self_test(preferred: str) -> Dict[str, Any]:
    torch_mod, _ = ensure_torch()
    info: Dict[str, Any] = {
        "preferred": preferred,
        "torch_imported": torch_mod is not None,
        "torch_import_error": TORCH_IMPORT_ERROR,
        "cuda_available": False,
        "selected_backend": "cpu",
        "gpu_name": None,
        "gpu_total_memory_gb": None,
    }
    if torch_mod is not None:
        try:
            info["cuda_available"] = bool(torch_mod.cuda.is_available())
            if info["cuda_available"]:
                info["gpu_name"] = torch_mod.cuda.get_device_name(0)
                props = torch_mod.cuda.get_device_properties(0)
                info["gpu_total_memory_gb"] = round(props.total_memory / (1024 ** 3), 3)
        except (RuntimeError, AssertionError) as exc:
            info["cuda_available"] = False
            info["torch_import_error"] = f"CUDA probe failed: {type(exc).__name__}: {exc}"
    info["selected_backend"] = detect_backend(preferred)
    return info


def log_gpu_self_test(preferred: str) -> Dict[str, Any]:
    info = gpu_self_test(preferred)
    LOGGER.info("[gpu] " + format_ctx(**info))
    return info


# -----------------------------------------------------------------------------
# Input discovery
# -----------------------------------------------------------------------------

def discover_inputs(path: Path, recurse: bool) -> List[Path]:
    if path.is_file():
        return [path]
    if not path.exists():
        die("Input path saknas", path=path)
    pattern = "**/*.dcm" if recurse else "*.dcm"
    files = sorted(path.glob(pattern))
    if not files:
        die("Hittade inga .dcm-filer", path=path, recurse=recurse)
    return files


# -----------------------------------------------------------------------------
# Source opening / metadata
# -----------------------------------------------------------------------------

def open_source_mmap(path: Path) -> Tuple[FileDataset, Optional[mmap.mmap], Optional[Any]]:
    """Best effort memory-mappad läsning. Faller tillbaka till vanlig dcmread vid mmap-relaterade fel."""
    fp: Optional[Any] = None
    mm: Optional[mmap.mmap] = None
    try:
        fp = open(path, "rb")
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        dfl = DicomFileLike(mm)
        ds = pydicom.dcmread(dfl, stop_before_pixels=False)
        return ds, mm, fp
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.warning(f"[source] mmap-läsning föll tillbaka till vanlig dcmread: {exc}")
        if mm is not None:
            mm.close()
        if fp is not None:
            fp.close()
        ds = pydicom.dcmread(str(path), stop_before_pixels=False)
        return ds, None, None


def close_source_handles(mm: Optional[mmap.mmap], fp: Optional[Any]) -> None:
    try:
        if mm is not None:
            mm.close()
    finally:
        try:
            if fp is not None:
                fp.close()
        except Exception:
            pass


def parse_geometry(ds: FileDataset) -> Geometry:
    rows = int(ds.Rows)
    cols = int(ds.Columns)
    total_rows = int(ds.TotalPixelMatrixRows)
    total_cols = int(ds.TotalPixelMatrixColumns)
    frames = int(ds.NumberOfFrames)
    tiles_x = ceil_div(total_cols, cols)
    tiles_y = ceil_div(total_rows, rows)
    expected = tiles_x * tiles_y
    if expected != frames:
        LOGGER.warning(
            "[geometry] NumberOfFrames matchar inte exakt grid" +
            format_ctx(frames=frames, expected=expected, tiles_x=tiles_x, tiles_y=tiles_y)
        )
    return Geometry(rows, cols, total_rows, total_cols, frames, tiles_x, tiles_y)


def validate_source_dataset(ds: FileDataset) -> None:
    required = [
        "SOPClassUID", "Rows", "Columns", "TotalPixelMatrixRows", "TotalPixelMatrixColumns",
        "NumberOfFrames", "SamplesPerPixel", "BitsAllocated", "PhotometricInterpretation",
    ]
    missing = [kw for kw in required if not hasattr(ds, kw)]
    if missing:
        die("Source saknar obligatoriska WSI-attribut", missing=missing)

    sop_class = str(get_attr(ds, "SOPClassUID", ""))
    if sop_class != WSI_SOP_CLASS_UID:
        die("Endast VL Whole Slide Microscopy Image Storage stöds i Tile-me-maybe 0.11", sop_class_uid=sop_class)

    ts = str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", ""))
    if ts not in SUPPORTED_TRANSFER_SYNTAXES:
        die("Transfer Syntax stöds inte i denna pipeline", transfer_syntax_uid=ts)

    if int(get_attr(ds, "SamplesPerPixel", 0) or 0) != 3:
        die("Endast 3-kanals färg-WSI stöds i denna pipeline", samples_per_pixel=get_attr(ds, "SamplesPerPixel", None))
    if int(get_attr(ds, "BitsAllocated", 0) or 0) != 8:
        die("Endast 8-bit WSI stöds i denna pipeline", bits_allocated=get_attr(ds, "BitsAllocated", None))

    image_type = list(get_attr(ds, "ImageType", []) or [])
    if len(image_type) >= 3 and str(image_type[2]) not in {"VOLUME", "THUMBNAIL"}:
        die("Endast VOLUME/THUMBNAIL source stöds i denna pipeline", image_type=image_type)


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def get_attr(ds: Dataset, keyword: str, default: Any = None) -> Any:
    return getattr(ds, keyword, default)


def delete_if_present(ds: Dataset, keyword: str) -> None:
    if keyword in ds:
        del ds[keyword]


def clone_sequence_item(item: Dataset) -> Dataset:
    return copy.deepcopy(item)


def is_lossy_transfer_syntax(ts: str) -> bool:
    lossy = {
        "1.2.840.10008.1.2.4.50",  # JPEG Baseline
        "1.2.840.10008.1.2.4.51",  # JPEG Extended
        "1.2.840.10008.1.2.4.57",  # JPEG Lossless, Non-hierarchical, first-order prediction? historical edge, keep conservative? no additional recompression still matters
        "1.2.840.10008.1.2.4.91",  # J2K lossy
    }
    return ts in lossy


SAFE_COPY_KEYWORDS = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex",
    "StudyInstanceUID", "StudyID", "StudyDate", "StudyTime",
    "AccessionNumber", "ReferringPhysicianName",
    "FrameOfReferenceUID", "ContainerIdentifier", "IssuerOfTheContainerIdentifierSequence",
    "SpecimenDescriptionSequence", "ContainerTypeCodeSequence", "AcquisitionContextSequence",
    "ImageOrientationSlide", "TotalPixelMatrixOriginSequence", "OpticalPathSequence",
    "ImagedVolumeWidth", "ImagedVolumeHeight", "ImagedVolumeDepth",
    "FocusMethod", "ExtendedDepthOfField", "NumberOfFocalPlanes", "DistanceBetweenFocalPlanes",
    "ImageComments", "StudyDescription", "SeriesDescription",
    "Manufacturer", "ManufacturerModelName", "DeviceSerialNumber", "SoftwareVersions",
    "BurnedInAnnotation", "RecognizableVisualFeatures",
    "DimensionOrganizationType", "DimensionOrganizationSequence", "DimensionIndexSequence",
    "SamplesPerPixel", "PhotometricInterpretation", "PlanarConfiguration",
    "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation",
]


def copy_safe_tags(src: Dataset, dst: Dataset) -> None:
    for keyword in SAFE_COPY_KEYWORDS:
        if keyword in src:
            dst[keyword] = copy.deepcopy(src[keyword])


def export_source_metadata_sidecar(ds: FileDataset, outroot: Path) -> Path:
    out = outroot / "source_metadata.json"
    payload = {
        "source_file_meta": {
            "TransferSyntaxUID": str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", "")),
            "MediaStorageSOPClassUID": str(getattr(getattr(ds, "file_meta", None), "MediaStorageSOPClassUID", "")),
            "MediaStorageSOPInstanceUID": str(getattr(getattr(ds, "file_meta", None), "MediaStorageSOPInstanceUID", "")),
        },
        "source_identity": {
            "SOPClassUID": str(get_attr(ds, "SOPClassUID", "")),
            "SOPInstanceUID": str(get_attr(ds, "SOPInstanceUID", "")),
            "StudyInstanceUID": str(get_attr(ds, "StudyInstanceUID", "")),
            "SeriesInstanceUID": str(get_attr(ds, "SeriesInstanceUID", "")),
            "FrameOfReferenceUID": str(get_attr(ds, "FrameOfReferenceUID", "")),
            "PatientID": str(get_attr(ds, "PatientID", "")),
            "AccessionNumber": str(get_attr(ds, "AccessionNumber", "")),
            "StudyID": str(get_attr(ds, "StudyID", "")),
        },
        "source_geometry": {
            "Rows": int(get_attr(ds, "Rows", 0) or 0),
            "Columns": int(get_attr(ds, "Columns", 0) or 0),
            "TotalPixelMatrixRows": int(get_attr(ds, "TotalPixelMatrixRows", 0) or 0),
            "TotalPixelMatrixColumns": int(get_attr(ds, "TotalPixelMatrixColumns", 0) or 0),
            "NumberOfFrames": int(get_attr(ds, "NumberOfFrames", 0) or 0),
            "SamplesPerPixel": int(get_attr(ds, "SamplesPerPixel", 0) or 0),
            "BitsAllocated": int(get_attr(ds, "BitsAllocated", 0) or 0),
            "BitsStored": int(get_attr(ds, "BitsStored", 0) or 0),
            "HighBit": int(get_attr(ds, "HighBit", 0) or 0),
            "PhotometricInterpretation": str(get_attr(ds, "PhotometricInterpretation", "")),
            "PlanarConfiguration": int(get_attr(ds, "PlanarConfiguration", 0) or 0) if hasattr(ds, "PlanarConfiguration") else None,
        },
        "roundtrip_note": {
            "warning": "Source is the truth for metadata/provenance. New derived DICOM must use new UID:s.",
            "do_not_reuse_original_sop_instance_uid": True,
        },
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out


# -----------------------------------------------------------------------------
# GPU / resize helpers
# -----------------------------------------------------------------------------

def detect_backend(preferred: str) -> str:
    if preferred == "cpu":
        return "cpu"
    if preferred in {"auto", "cuda"}:
        torch_mod, _ = ensure_torch()
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    return "torch-cuda"
            except RuntimeError as exc:
                LOGGER.warning(f"[gpu] CUDA probe failed, fallback to CPU: {exc}")
        if preferred == "cuda":
            LOGGER.warning("[gpu] CUDA önskades men torch.cuda finns inte. Faller tillbaka till CPU.")
    return "cpu"


def pad_even(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h == 0 and pad_w == 0:
        return arr
    pad_spec = ((0, pad_h), (0, pad_w), (0, 0))
    return np.pad(arr, pad_spec, mode="edge")


def downsample_2x_cpu(arr: np.ndarray) -> np.ndarray:
    arr2 = pad_even(arr)
    a = arr2[0::2, 0::2].astype(np.uint16)
    b = arr2[1::2, 0::2].astype(np.uint16)
    c = arr2[0::2, 1::2].astype(np.uint16)
    d = arr2[1::2, 1::2].astype(np.uint16)
    out = ((a + b + c + d + 2) // 4).astype(np.uint8)
    return out


def choose_effective_gpu_batch_tiles(requested: int, rows: int, cols: int, backend: str) -> int:
    if backend != "torch-cuda":
        return max(1, requested)
    torch_mod, _ = ensure_torch()
    if torch_mod is None:
        return max(1, requested)
    try:
        free_bytes, _ = torch_mod.cuda.mem_get_info()
        per_mosaic_bytes = rows * 2 * cols * 2 * 3 * 4
        if per_mosaic_bytes <= 0:
            return max(1, requested)
        budget = max(1, int(free_bytes * GPU_MEMORY_HEADROOM_FRACTION))
        adaptive = max(MIN_GPU_BATCH_TILES, budget // per_mosaic_bytes)
        return max(MIN_GPU_BATCH_TILES, min(requested, adaptive))
    except Exception as exc:
        LOGGER.warning(f"[gpu] kunde inte anpassa gpu_batch_tiles, använder request={requested}: {exc}")
        return max(1, requested)


def downsample_2x_gpu(arr: np.ndarray) -> np.ndarray:
    torch_mod, F_mod = ensure_torch()
    if torch_mod is None or F_mod is None or not torch_mod.cuda.is_available():
        return downsample_2x_cpu(arr)
    arr2 = pad_even(arr)
    with torch_mod.no_grad():
        t = torch_mod.from_numpy(arr2).to(device="cuda", dtype=torch_mod.float32, non_blocking=True)
        t = t.permute(2, 0, 1).unsqueeze(0)
        out = F_mod.avg_pool2d(t, kernel_size=2, stride=2)
        out = out.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(dtype=torch_mod.uint8).cpu().numpy()
    torch_mod.cuda.empty_cache()
    return out


def downsample_2x(arr: np.ndarray, backend: str) -> np.ndarray:
    return downsample_2x_gpu(arr) if backend == "torch-cuda" else downsample_2x_cpu(arr)


def downsample_batch_2x(arr: np.ndarray, backend: str) -> np.ndarray:
    if arr.ndim != 4:
        die("downsample_batch_2x kräver 4D-array", shape=arr.shape)
    if backend != "torch-cuda":
        return np.stack([downsample_2x_cpu(x) for x in arr], axis=0)
    torch_mod, F_mod = ensure_torch()
    if torch_mod is None or F_mod is None or not torch_mod.cuda.is_available():
        return np.stack([downsample_2x_cpu(x) for x in arr], axis=0)
    arr2 = arr
    if arr.shape[1] % 2 != 0 or arr.shape[2] % 2 != 0:
        pad_h = arr.shape[1] % 2
        pad_w = arr.shape[2] % 2
        arr2 = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    with torch_mod.no_grad():
        t = torch_mod.from_numpy(arr2).to(device="cuda", dtype=torch_mod.float32, non_blocking=True)
        t = t.permute(0, 3, 1, 2)
        out = F_mod.avg_pool2d(t, kernel_size=2, stride=2)
        out = out.permute(0, 2, 3, 1).clamp(0, 255).to(dtype=torch_mod.uint8).cpu().numpy()
    torch_mod.cuda.empty_cache()
    return out


# -----------------------------------------------------------------------------
# Derived dataset builders
# -----------------------------------------------------------------------------

def make_new_file_meta(sop_class_uid: UID, sop_instance_uid: UID, ts_uid: UID) -> FileMetaDataset:
    fm = FileMetaDataset()
    fm.FileMetaInformationVersion = b"\x00\x01"
    fm.MediaStorageSOPClassUID = sop_class_uid
    fm.MediaStorageSOPInstanceUID = sop_instance_uid
    fm.TransferSyntaxUID = ts_uid
    fm.ImplementationClassUID = generate_uid(prefix="1.2.826.0.1.3680043.10.543.")
    return fm


def base_derived_dataset(src: FileDataset, series_uid: str, sop_uid: str, pyramid_uid: str, instance_number: int) -> FileDataset:
    ds = FileDataset(
        filename_or_obj=None,
        dataset={},
        file_meta=make_new_file_meta(UID(str(src.SOPClassUID)), UID(sop_uid), ExplicitVRLittleEndian),
        preamble=b"\x00" * 128,
    )
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    copy_safe_tags(src, ds)

    ds.SOPClassUID = src.SOPClassUID
    ds.SOPInstanceUID = sop_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = get_attr(src, "Modality", "SM")
    ds.InstanceNumber = instance_number
    ds.SeriesNumber = int(get_attr(src, "SeriesNumber", 9000))
    ds.ImageType = ["DERIVED", "PRIMARY", "VOLUME", "RESAMPLED"]
    ds.DerivationDescription = (
        "Derived WSI pyramid instance rebuilt for validation and interoperability testing. "
        "No additional lossy recompression intended in this pipeline."
    )
    ds.SeriesDescription = f"Derived WSI pyramid - level instance {instance_number}"
    ds.ContentDate = datetime.now().strftime("%Y%m%d")
    ds.ContentTime = datetime.now().strftime("%H%M%S")
    ds.AcquisitionDate = get_attr(src, "AcquisitionDate", ds.ContentDate)
    ds.AcquisitionTime = get_attr(src, "AcquisitionTime", ds.ContentTime)

    src_ref = Dataset()
    src_ref.ReferencedSOPClassUID = src.SOPClassUID
    src_ref.ReferencedSOPInstanceUID = src.SOPInstanceUID
    ds.SourceImageSequence = DicomSequence([src_ref])
    apply_pyramid_and_derivation_metadata(
        ds,
        src,
        pyramid_uid=pyramid_uid,
        derivation_description=ds.DerivationDescription,
        spatial_locations_preserved="NO",
    )

    src_ts = str(getattr(getattr(src, "file_meta", None), "TransferSyntaxUID", ""))
    if is_lossy_transfer_syntax(src_ts) or str(get_attr(src, "LossyImageCompression", "00")) == "01":
        ds.LossyImageCompression = "01"
        if "LossyImageCompressionMethod" in src:
            ds.LossyImageCompressionMethod = copy.deepcopy(src.LossyImageCompressionMethod)
        if "LossyImageCompressionRatio" in src:
            ds.LossyImageCompressionRatio = copy.deepcopy(src.LossyImageCompressionRatio)
    else:
        ds.LossyImageCompression = "00"
    return ds


def clone_level0_from_source(src: FileDataset, series_uid: str, sop_uid: str, pyramid_uid: str, out_path: Path) -> Dict[str, Any]:
    with stage("clone_level0", out_path=out_path):
        ds = copy.deepcopy(src)
        ds.SOPInstanceUID = sop_uid
        ds.SeriesInstanceUID = series_uid
        ds.InstanceNumber = 1
        ds.ImageType = ["DERIVED", "PRIMARY", "VOLUME", "NONE"]
        ds.SeriesDescription = "Derived WSI pyramid - level_0 clone"
        ds.DerivationDescription = (
            "Metadata-corrected clone of source WSI level_0 with original encoded PixelData preserved. "
            "Purpose: validation and viewer compatibility testing."
        )
        src_ref = Dataset()
        src_ref.ReferencedSOPClassUID = src.SOPClassUID
        src_ref.ReferencedSOPInstanceUID = src.SOPInstanceUID
        ds.SourceImageSequence = DicomSequence([src_ref])
        ds.file_meta = copy.deepcopy(src.file_meta)
        ds.file_meta.MediaStorageSOPInstanceUID = sop_uid
        ds.file_meta.MediaStorageSOPClassUID = src.SOPClassUID
        apply_pyramid_and_derivation_metadata(
            ds,
            src,
            pyramid_uid=pyramid_uid,
            derivation_description=ds.DerivationDescription,
            spatial_locations_preserved="YES",
        )
        ds.save_as(str(out_path), write_like_original=False)
        return {
            "kind": "level_0_clone",
            "path": str(out_path),
            "pyramid_uid": str(ds.PyramidUID),
            "transfer_syntax": str(ds.file_meta.TransferSyntaxUID),
            "rows": int(ds.Rows),
            "cols": int(ds.Columns),
            "frames": int(ds.NumberOfFrames),
            "total_rows": int(ds.TotalPixelMatrixRows),
            "total_cols": int(ds.TotalPixelMatrixColumns),
        }


def infer_source_step_info(src: FileDataset, src_rows: int, src_cols: int) -> SourceStepInfo:
    info = SourceStepInfo()
    try:
        shared = getattr(src, "SharedFunctionalGroupsSequence", None)
        if shared and len(shared) > 0:
            s0 = shared[0]
            pm = getattr(s0, "PixelMeasuresSequence", None)
            if pm and len(pm) > 0:
                ps = getattr(pm[0], "PixelSpacing", None)
                if ps and len(ps) >= 2:
                    info.pixel_spacing_row = safe_float(ps[0])
                    info.pixel_spacing_col = safe_float(ps[1])
    except Exception:
        pass

    try:
        pffgs = getattr(src, "PerFrameFunctionalGroupsSequence", None)
        if not pffgs or len(pffgs) == 0:
            if info.tile_step_x is None and info.pixel_spacing_col is not None:
                info.tile_step_x = info.pixel_spacing_col * src_cols
            if info.tile_step_y is None and info.pixel_spacing_row is not None:
                info.tile_step_y = info.pixel_spacing_row * src_rows
            return info

        def get_slide_pos(item: Dataset) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[int], Optional[int]]:
            seq = getattr(item, "PlanePositionSlideSequence", None)
            if not seq or len(seq) == 0:
                return None, None, None, None, None
            pos = seq[0]
            x = safe_float(getattr(pos, "XOffsetInSlideCoordinateSystem", None))
            y = safe_float(getattr(pos, "YOffsetInSlideCoordinateSystem", None))
            z = safe_float(getattr(pos, "ZOffsetInSlideCoordinateSystem", None))
            c = getattr(pos, "ColumnPositionInTotalImagePixelMatrix", None)
            r = getattr(pos, "RowPositionInTotalImagePixelMatrix", None)
            return x, y, z, int(c) if c is not None else None, int(r) if r is not None else None

        x0, y0, z0, _, _ = get_slide_pos(pffgs[0])
        if x0 is not None:
            info.origin_x = x0
        if y0 is not None:
            info.origin_y = y0
        if z0 is not None:
            info.origin_z = z0

        if len(pffgs) > 1:
            x1, y1, _, c1, r1 = get_slide_pos(pffgs[1])
            if x1 is not None and y1 is not None and r1 == 1 and c1 == (1 + src_cols):
                info.tile_step_x = x1 - info.origin_x
        if len(pffgs) > src_cols:
            x2, y2, _, c2, r2 = get_slide_pos(pffgs[src_cols])
            if x2 is not None and y2 is not None and c2 == 1 and r2 == (1 + src_rows):
                info.tile_step_y = y2 - info.origin_y
    except Exception:
        pass

    if info.tile_step_x is None and info.pixel_spacing_col is not None:
        info.tile_step_x = info.pixel_spacing_col * src_cols
    if info.tile_step_y is None and info.pixel_spacing_row is not None:
        info.tile_step_y = info.pixel_spacing_row * src_rows
    return info


def adjust_shared_functional_groups(ds: FileDataset, src: FileDataset, x_scale: float, y_scale: float) -> None:
    if "SharedFunctionalGroupsSequence" not in src:
        return
    ds.SharedFunctionalGroupsSequence = copy.deepcopy(src.SharedFunctionalGroupsSequence)
    try:
        item = ds.SharedFunctionalGroupsSequence[0]
        if "PixelMeasuresSequence" in item and len(item.PixelMeasuresSequence) > 0:
            pm = item.PixelMeasuresSequence[0]
            if "PixelSpacing" in pm and len(pm.PixelSpacing) >= 2:
                row_spacing = safe_float(pm.PixelSpacing[0])
                col_spacing = safe_float(pm.PixelSpacing[1])
                if row_spacing is not None and col_spacing is not None:
                    pm.PixelSpacing = [row_spacing * y_scale, col_spacing * x_scale]
    except Exception:
        LOGGER.warning("[fg] kunde inte justera SharedFunctionalGroupsSequence / PixelSpacing")


def ensure_shared_functional_groups(ds: FileDataset) -> Dataset:
    if "SharedFunctionalGroupsSequence" not in ds or len(ds.SharedFunctionalGroupsSequence) == 0:
        ds.SharedFunctionalGroupsSequence = DicomSequence([Dataset()])
    return ds.SharedFunctionalGroupsSequence[0]


def apply_pyramid_and_derivation_metadata(
    ds: FileDataset,
    src: FileDataset,
    pyramid_uid: str,
    derivation_description: str,
    spatial_locations_preserved: str,
) -> None:
    ds.PyramidUID = pyramid_uid
    ds.PyramidLabel = "Tile-me-maybe pyramid"
    ds.PyramidDescription = "Derived WSI pyramid rebuilt for validation and viewer compatibility testing"

    shared = ensure_shared_functional_groups(ds)
    deriv_item = Dataset()
    deriv_item.DerivationDescription = derivation_description
    deriv_item.DerivationCodeSequence = DicomSequence([
        make_code_item(*DERIVATION_CODE_SPATIAL_RESAMPLING)
    ])
    src_item = Dataset()
    src_item.ReferencedSOPClassUID = src.SOPClassUID
    src_item.ReferencedSOPInstanceUID = src.SOPInstanceUID
    src_item.PurposeOfReferenceCodeSequence = DicomSequence([
        make_code_item(*SOURCE_PURPOSE_IMAGE_PROCESSING)
    ])
    src_item.SpatialLocationsPreserved = spatial_locations_preserved
    deriv_item.SourceImageSequence = DicomSequence([src_item])
    shared.DerivationImageSequence = DicomSequence([deriv_item])


def make_plane_position_item(
    row_idx: int,
    col_idx: int,
    tile_rows: int,
    tile_cols: int,
    step: SourceStepInfo,
    x_scale: float,
    y_scale: float,
) -> Dataset:
    row_pos = row_idx * tile_rows + 1
    col_pos = col_idx * tile_cols + 1
    item = Dataset()
    item.RowPositionInTotalImagePixelMatrix = row_pos
    item.ColumnPositionInTotalImagePixelMatrix = col_pos
    if step.tile_step_x is not None:
        item.XOffsetInSlideCoordinateSystem = step.origin_x + (step.tile_step_x * col_idx * x_scale)
    if step.tile_step_y is not None:
        item.YOffsetInSlideCoordinateSystem = step.origin_y + (step.tile_step_y * row_idx * y_scale)
    item.ZOffsetInSlideCoordinateSystem = step.origin_z
    return item


def build_per_frame_functional_groups(
    src: FileDataset,
    tiles_x: int,
    tiles_y: int,
    tile_rows: int,
    tile_cols: int,
    x_scale: float,
    y_scale: float,
) -> DicomSequence:
    seq = DicomSequence()
    step = infer_source_step_info(src, int(src.Rows), int(src.Columns))

    template_pf = None
    if "PerFrameFunctionalGroupsSequence" in src and len(src.PerFrameFunctionalGroupsSequence) > 0:
        template_pf = src.PerFrameFunctionalGroupsSequence[0]

    dim_count = 0
    if template_pf and "FrameContentSequence" in template_pf and len(template_pf.FrameContentSequence) > 0:
        vals = getattr(template_pf.FrameContentSequence[0], "DimensionIndexValues", None)
        if vals is not None:
            try:
                dim_count = len(vals)
            except Exception:
                dim_count = 0

    frame_number = 1
    for row_idx in range(tiles_y):
        for col_idx in range(tiles_x):
            item = clone_sequence_item(template_pf) if template_pf is not None else Dataset()
            item.PlanePositionSlideSequence = DicomSequence([
                make_plane_position_item(row_idx, col_idx, tile_rows, tile_cols, step, x_scale, y_scale)
            ])
            if not hasattr(item, "FrameContentSequence") or len(item.FrameContentSequence) == 0:
                item.FrameContentSequence = DicomSequence([Dataset()])
            fc = item.FrameContentSequence[0]
            if dim_count >= 2:
                vals = [col_idx + 1, row_idx + 1]
                if dim_count > 2:
                    vals.extend([1] * (dim_count - 2))
                fc.DimensionIndexValues = vals
            fc.FrameAcquisitionNumber = frame_number
            frame_number += 1
            seq.append(item)
    return seq


# -----------------------------------------------------------------------------
# Streaming source decode -> RAM pyramid
# -----------------------------------------------------------------------------

def compatible_frame_iter(pixel_data: bytes):
    try:
        return generate_frames(pixel_data)
    except TypeError:
        return generate_frames(pixel_data, None)


def decode_frame_to_rgb(frame_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(frame_bytes)) as im:
            rgb = im.convert("RGB")
            rgb.load()
            arr = np.asarray(rgb, dtype=np.uint8)
            return arr
    except UnidentifiedImageError as exc:
        die("Kunde inte identifiera encapsulated frame", error=str(exc))
    except Exception as exc:
        die("Kunde inte dekoda encapsulated frame", error=str(exc))


def read_source_tile_row(frame_iter, tiles_x: int) -> List[np.ndarray]:
    row: List[np.ndarray] = []
    for _ in range(tiles_x):
        try:
            frame = next(frame_iter)
        except StopIteration:
            break
        row.append(decode_frame_to_rgb(frame))
    return row


def build_level1_raster_from_source(
    ds: FileDataset,
    g: Geometry,
    backend: str,
    gpu_batch_tiles: int,
    max_raster_gb: float,
) -> LevelRaster:
    out_w = ceil_div(g.total_cols, 2)
    out_h = ceil_div(g.total_rows, 2)
    est_gb = (out_w * out_h * 3) / (1024 ** 3)
    if est_gb > max_raster_gb:
        die("Level_1 raster överskrider max_raster_gb", estimated_gb=round(est_gb, 3), max_raster_gb=max_raster_gb)

    effective_batch_tiles = choose_effective_gpu_batch_tiles(gpu_batch_tiles, g.rows, g.cols, backend)

    with stage(
        "build_level1_raster",
        out_w=out_w,
        out_h=out_h,
        backend=backend,
        requested_gpu_batch_tiles=gpu_batch_tiles,
        effective_gpu_batch_tiles=effective_batch_tiles,
        est_gb=round(est_gb, 3),
    ):
        raster = np.empty((out_h, out_w, 3), dtype=np.uint8)
        frame_iter = compatible_frame_iter(ds.PixelData)
        out_tile_rows = ceil_div(g.tiles_y, 2)
        out_tile_cols = ceil_div(g.tiles_x, 2)
        out_tile_h = g.rows
        out_tile_w = g.cols
        mosaics = np.zeros((effective_batch_tiles, g.rows * 2, g.cols * 2, 3), dtype=np.uint8)

        for out_ty in range(out_tile_rows):
            top_row = read_source_tile_row(frame_iter, g.tiles_x)
            bottom_row = read_source_tile_row(frame_iter, g.tiles_x) if ((out_ty * 2) + 1) < g.tiles_y else []
            y0 = out_ty * out_tile_h
            valid_h = max(0, min(out_tile_h, out_h - y0))
            if valid_h <= 0:
                continue

            for chunk_start in range(0, out_tile_cols, effective_batch_tiles):
                chunk_end = min(out_tile_cols, chunk_start + effective_batch_tiles)
                batch_n = chunk_end - chunk_start
                mosaics[:batch_n].fill(0)

                for i, out_tx in enumerate(range(chunk_start, chunk_end)):
                    src_x0 = out_tx * 2
                    src_x1 = src_x0 + 1
                    if src_x0 < len(top_row):
                        mosaics[i, 0:g.rows, 0:g.cols, :] = top_row[src_x0]
                    if src_x1 < len(top_row):
                        mosaics[i, 0:g.rows, g.cols:g.cols * 2, :] = top_row[src_x1]
                    if src_x0 < len(bottom_row):
                        mosaics[i, g.rows:g.rows * 2, 0:g.cols, :] = bottom_row[src_x0]
                    if src_x1 < len(bottom_row):
                        mosaics[i, g.rows:g.rows * 2, g.cols:g.cols * 2, :] = bottom_row[src_x1]

                downs = downsample_batch_2x(mosaics[:batch_n], backend)
                for i, out_tx in enumerate(range(chunk_start, chunk_end)):
                    x0 = out_tx * out_tile_w
                    valid_w = max(0, min(out_tile_w, out_w - x0))
                    if valid_w <= 0:
                        continue
                    raster[y0:y0 + valid_h, x0:x0 + valid_w, :] = downs[i, 0:valid_h, 0:valid_w, :]

            if out_ty == 0 or ((out_ty + 1) % 8 == 0) or (out_ty + 1 == out_tile_rows):
                LOGGER.info(f"[level1] output tile-rad {out_ty + 1}/{out_tile_rows}")

        return LevelRaster(index=1, width=out_w, height=out_h, raster=raster)


def build_next_raster(prev: LevelRaster, backend: str, band_rows: int, max_raster_gb: float) -> LevelRaster:
    next_w = ceil_div(prev.width, 2)
    next_h = ceil_div(prev.height, 2)
    est_gb = (next_w * next_h * 3) / (1024 ** 3)
    if est_gb > max_raster_gb:
        die("Nästa raster överskrider max_raster_gb", level=prev.index + 1, estimated_gb=round(est_gb, 3), max_raster_gb=max_raster_gb)

    with stage("build_next_raster", prev_level=prev.index, next_level=prev.index + 1, next_w=next_w, next_h=next_h, est_gb=round(est_gb, 3)):
        nxt = np.empty((next_h, next_w, 3), dtype=np.uint8)
        in_band_h = max(2, band_rows * 2)
        for in_y0 in range(0, prev.height, in_band_h):
            in_y1 = min(prev.height, in_y0 + in_band_h)
            band = prev.raster[in_y0:in_y1, :, :]
            out_band = downsample_2x(band, backend)
            out_y0 = in_y0 // 2
            out_y1 = out_y0 + out_band.shape[0]
            nxt[out_y0:out_y1, :out_band.shape[1], :] = out_band
            if in_y0 == 0 or in_y1 == prev.height or ((out_y1) % max(1, band_rows * 2) == 0):
                LOGGER.info(f"[pyramid] nivå level_{prev.index + 1}, band {out_y1}/{next_h}")
        return LevelRaster(index=prev.index + 1, width=next_w, height=next_h, raster=nxt)


# -----------------------------------------------------------------------------
# DICOM writing from RAM raster
# -----------------------------------------------------------------------------

def estimate_instance_size_bytes(tiles_x: int, tiles_y: int, tile_rows: int, tile_cols: int, spp: int = 3, bits: int = 8) -> int:
    return tiles_x * tiles_y * tile_rows * tile_cols * spp * (bits // 8)


def finalize_uncompressed_rgb_pixeldata(ds: FileDataset, pixel_bytes: bytes) -> None:
    """Gör writer-steget entydigt för 8-bit RGB multiframe utan encapsulation."""
    ds.SamplesPerPixel = 3
    ds.PhotometricInterpretation = "RGB"
    ds.PlanarConfiguration = 0
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.PixelData = pixel_bytes
    # Pydicom kan annars klaga på tvetydig VR (OB/OW) för PixelData vid write.
    ds["PixelData"].VR = "OB"


def write_uncompressed_level_instance(
    src: FileDataset,
    level: LevelRaster,
    series_uid: str,
    sop_uid: str,
    pyramid_uid: str,
    out_path: Path,
    instance_number: int,
    max_instance_gb: float,
) -> Dict[str, Any]:
    with stage("write_uncompressed_level", level=level.index, out_path=out_path):
        tile_rows = int(src.Rows)
        tile_cols = int(src.Columns)
        tiles_x = ceil_div(level.width, tile_cols)
        tiles_y = ceil_div(level.height, tile_rows)
        est_bytes = estimate_instance_size_bytes(tiles_x, tiles_y, tile_rows, tile_cols)
        est_gb = est_bytes / (1024 ** 3)
        if est_gb > max_instance_gb:
            return {
                "kind": "planned_level",
                "level": level.index,
                "status": "skipped_size_guard",
                "estimated_uncompressed_gb": round(est_gb, 3),
                "path": str(out_path),
            }

        ds = base_derived_dataset(src, series_uid=series_uid, sop_uid=sop_uid, pyramid_uid=pyramid_uid, instance_number=instance_number)
        ds.Rows = tile_rows
        ds.Columns = tile_cols
        ds.TotalPixelMatrixRows = int(level.height)
        ds.TotalPixelMatrixColumns = int(level.width)
        ds.NumberOfFrames = int(tiles_x * tiles_y)
        ds.SeriesDescription = f"Derived WSI pyramid - level_{level.index}"
        ds.InstanceNumber = instance_number

        x_scale = float(src.TotalPixelMatrixColumns) / float(level.width)
        y_scale = float(src.TotalPixelMatrixRows) / float(level.height)
        adjust_shared_functional_groups(ds, src, x_scale=x_scale, y_scale=y_scale)
        ds.PerFrameFunctionalGroupsSequence = build_per_frame_functional_groups(
            src,
            tiles_x=tiles_x,
            tiles_y=tiles_y,
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            x_scale=x_scale,
            y_scale=y_scale,
        )

        pixel_buffer = bytearray()
        for row_idx in range(tiles_y):
            y0 = row_idx * tile_rows
            y1 = min(y0 + tile_rows, level.height)
            for col_idx in range(tiles_x):
                x0 = col_idx * tile_cols
                x1 = min(x0 + tile_cols, level.width)
                tile = level.raster[y0:y1, x0:x1, :]
                if tile.shape[0] != tile_rows or tile.shape[1] != tile_cols:
                    padded = np.zeros((tile_rows, tile_cols, 3), dtype=np.uint8)
                    padded[:tile.shape[0], :tile.shape[1], :] = tile
                    tile = padded
                pixel_buffer.extend(memoryview(tile).tobytes())
            if row_idx == 0 or ((row_idx + 1) % DEFAULT_LEVEL_LOG_INTERVAL == 0) or (row_idx + 1 == tiles_y):
                LOGGER.info(f"[write_level] level_{level.index} tile-rad {row_idx + 1}/{tiles_y}")

        pixel_bytes = bytes(pixel_buffer)
        finalize_uncompressed_rgb_pixeldata(ds, pixel_bytes)
        ds.save_as(str(out_path), write_like_original=False)
        return {
            "kind": "derived_level",
            "level": level.index,
            "pyramid_uid": str(ds.PyramidUID),
            "path": str(out_path),
            "transfer_syntax": str(ds.file_meta.TransferSyntaxUID),
            "rows": int(ds.Rows),
            "cols": int(ds.Columns),
            "frames": int(ds.NumberOfFrames),
            "total_rows": int(ds.TotalPixelMatrixRows),
            "total_cols": int(ds.TotalPixelMatrixColumns),
            "estimated_uncompressed_gb": round(est_gb, 3),
        }


# -----------------------------------------------------------------------------
# Orchestration per study
# -----------------------------------------------------------------------------

def build_pyramid_rasters(
    ds: FileDataset,
    g: Geometry,
    backend: str,
    gpu_batch_tiles: int,
    band_rows: int,
    min_level_size: int,
    max_raster_gb: float,
) -> List[LevelRaster]:
    levels: List[LevelRaster] = []
    level1 = build_level1_raster_from_source(ds, g, backend, gpu_batch_tiles, max_raster_gb)
    levels.append(level1)
    prev = level1
    while min(prev.width, prev.height) > min_level_size:
        nxt = build_next_raster(prev, backend, band_rows, max_raster_gb)
        levels.append(nxt)
        # free previous large raster ASAP but keep level objects list only from current and smaller?
        # We keep all levels because lower-level DICOM writing may want them; caller may drop early.
        prev = nxt
    return levels


def write_report(out_path: Path, payload: Dict[str, Any]) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def process_one_file(args, input_path: Path) -> Dict[str, Any]:
    case_name = input_path.stem
    case_root = Path(args.output_root) / case_name
    ensure_dir(case_root)
    dicom_out = case_root / "dicom_out"
    ensure_dir(dicom_out)

    with stage("open_source", path=input_path):
        src, mm, fp = open_source_mmap(input_path)
    try:
        validate_source_dataset(src)
        g = parse_geometry(src)
        metadata_sidecar = export_source_metadata_sidecar(src, case_root)

        gpu_info = log_gpu_self_test(args.backend)
        backend = str(gpu_info["selected_backend"])
        LOGGER.info(
            "[source] " + format_ctx(
                sop_class_uid=str(src.SOPClassUID),
                transfer_syntax=str(getattr(getattr(src, "file_meta", None), "TransferSyntaxUID", "")),
                frames=g.frames,
                rows=g.rows,
                cols=g.cols,
                total=f"{g.total_cols}x{g.total_rows}",
                backend=backend,
            )
        )

        derived_series_uid = generate_uid()
        pyramid_uid = generate_uid()
        report: Dict[str, Any] = {
            "goal": "Derived WSI for validation and viewer compatibility testing",
            "tool": "Tile-me-maybe 0.11",
            "source": {
                "path": str(input_path),
                "sop_class_uid": str(src.SOPClassUID),
                "sop_instance_uid": str(src.SOPInstanceUID),
                "study_instance_uid": str(get_attr(src, "StudyInstanceUID", "")),
                "series_instance_uid": str(get_attr(src, "SeriesInstanceUID", "")),
                "transfer_syntax_uid": str(getattr(getattr(src, "file_meta", None), "TransferSyntaxUID", "")),
                "source_is_lossy": is_lossy_transfer_syntax(str(getattr(getattr(src, "file_meta", None), "TransferSyntaxUID", "")))
                    or str(get_attr(src, "LossyImageCompression", "00")) == "01",
            },
            "derived_series": {
                "series_instance_uid": derived_series_uid,
                "pyramid_uid": pyramid_uid,
                "output_dir": str(dicom_out),
            },
            "backend": backend,
            "gpu_self_test": gpu_info,
            "metadata_sidecar": str(metadata_sidecar),
            "levels": [],
            "notes": [
                "level_0 klonas från source med original encoded PixelData bevarad",
                "lägre nivåer byggs i RAM utan frames/-dump till disk",
                "GPU används för 2x-downsampling om torch.cuda finns",
                "stora lägre nivåer kan markeras som byggda men ej skrivna som DICOM pga storleksgräns",
                "derived nivåer delar Pyramid UID och Series Instance UID för bättre DICOM pyramid-compliance",
                "Derivation Image Functional Group fylls för derived nivåer",
            ],
        }

        level0_out = dicom_out / f"{case_name}_level_0_clone.dcm"
        report["levels"].append(clone_level0_from_source(src, derived_series_uid, generate_uid(), pyramid_uid, level0_out))

        with stage("build_ram_pyramid", min_level_size=args.min_level_size):
            rasters = build_pyramid_rasters(
                src,
                g,
                backend=backend,
                gpu_batch_tiles=args.gpu_batch_tiles,
                band_rows=args.band_rows,
                min_level_size=args.min_level_size,
                max_raster_gb=args.max_raster_gb,
            )

        # skriv mindre nivåer som DICOM-instancer
        for level in rasters:
            est_gb = (level.width * level.height * 3) / (1024 ** 3)
            report["levels"].append({
                "kind": "ram_level",
                "level": level.index,
                "width": level.width,
                "height": level.height,
                "estimated_raster_gb": round(est_gb, 3),
            })
            if level.index < args.write_lower_levels_from:
                continue
            out_path = dicom_out / f"{case_name}_level_{level.index}.dcm"
            try:
                result = write_uncompressed_level_instance(
                    src,
                    level=level,
                    series_uid=derived_series_uid,
                    sop_uid=generate_uid(),
                    pyramid_uid=pyramid_uid,
                    out_path=out_path,
                    instance_number=level.index + 1,
                    max_instance_gb=args.max_instance_gb,
                )
            except Exception as exc:
                LOGGER.exception(f"[write_level] level_{level.index} failed: {exc}")
                result = {
                    "kind": "derived_level",
                    "level": level.index,
                    "status": "write_failed",
                    "path": str(out_path),
                    "error": str(exc),
                }
            report["levels"].append(result)

            if args.drop_raster_after_write:
                level.raster = np.empty((0, 0, 3), dtype=np.uint8)

        report_path = case_root / "derived_report.json"
        write_report(report_path, report)
        LOGGER.info(f"[done] case klar | report={report_path}")
        return report
    finally:
        close_source_handles(mm, fp)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tile-me-maybe 0.11")
    p.add_argument("input_path", help="DICOM-fil eller katalog")
    p.add_argument("output_root", help="Output-katalog")
    p.add_argument("--recurse", action="store_true", help="Gå rekursivt genom undermappar")
    p.add_argument("--limit-files", type=int, default=None)
    p.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--gpu-batch-tiles", type=int, default=16, help="Antal 2x2-tilemosaiker per batch")
    p.add_argument("--band-rows", type=int, default=8, help="Bandhöjd för raster->raster-downsample")
    p.add_argument("--min-level-size", type=int, default=1024)
    p.add_argument("--write-lower-levels-from", type=int, default=4,
                   help="Skriv derived DICOM först från och med denna pyramidnivå. level_0 klonas alltid från source; level_1 är första nedskalade nivån.")
    p.add_argument("--max-instance-gb", type=float, default=0.75,
                   help="Skippar DICOM-skrivning för nivåer som blir större än detta okomprimerat")
    p.add_argument("--max-raster-gb", type=float, default=14.0,
                   help="Skydd för hur stor en enskild RAM-nivå får bli")
    p.add_argument("--drop-raster-after-write", action="store_true",
                   help="Frisätt raster efter DICOM-skrivning när det går")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--interactive", action="store_true", help="Pausa på slutet endast i interaktiv terminal")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    logfile = setup_logging(output_root, args.verbose)

    try:
        inputs = discover_inputs(Path(args.input_path), args.recurse)
        if args.limit_files is not None:
            inputs = inputs[:args.limit_files]

        reports = []
        for idx, input_path in enumerate(inputs, start=1):
            LOGGER.info(f"[case] {idx}/{len(inputs)} -> {input_path}")
            reports.append(process_one_file(args, input_path))

        summary = {
            "processed": len(reports),
            "output_root": str(output_root),
            "logfile": str(logfile),
            "cases": [r.get("source", {}).get("path") for r in reports],
        }
        write_report(output_root / "tile_me_maybe_summary.json", summary)
        LOGGER.info(f"[done] Tile-me-maybe 0.11 klar | log={logfile}")
        return 0
    except Exception as exc:
        LOGGER.error(f"[fatal] {exc}")
        LOGGER.error(traceback.format_exc())
        LOGGER.error(f"[fatal] se loggfil: {logfile}")
        return 1


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
        print(f"Exit code: {rc}")
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else 1
        print(f"Exit code: {rc}")
    except Exception as exc:
        print("\nFATAL ERROR\n===========")
        print(f"{type(exc).__name__}: {exc}\n")
        print(traceback.format_exc())
    finally:
        if should_pause_on_exit(sys.argv):
            try:
                input("Tryck Enter för att avsluta...")
            except EOFError:
                pass
    raise SystemExit(rc)
