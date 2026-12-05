"""Remove watermarks, promotional pages, and repeated baked-in stamps from PDFs."""

import argparse
from collections.abc import Iterable, Set as AbstractSet
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import logging
import math
import os
import re
import sys
import tempfile
from typing import Any
import warnings

import cv2
import numpy as np
import pikepdf
import pymupdf
import pytesseract
import yaml

logger = logging.getLogger(__name__)

Config = dict[str, Any]
ObjGen = tuple[int, int]
Rect = tuple[float, float, float, float]
Matrix = tuple[float, float, float, float, float, float]

DEFAULT_CONFIG_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "watermark_config.yaml",
)
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
MAX_FORM_DEPTH: int = 3
MAX_WATERMARK_INSIDE_SCAN: float = 0.2
INK_LEVEL: int = 200
MIN_INK_FRACTION: float = 0.005
MASK_MARGIN_PX: int = 2
MAX_LOGGED_REJECTIONS: int = 3

_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "fill-path",
        "stroke-path",
        "fill-text",
        "stroke-text",
        "ignore-text",
        "fill-image",
        "fill-imgmask",
        "fill-shade",
    }
)
_TOLERANCE: float = 0.5  # points

__all__ = [
    "Config",
    "DEFAULT_CONFIG_PATH",
    "Draw",
    "FileResult",
    "IDENTITY",
    "INK_LEVEL",
    "MASK_MARGIN_PX",
    "MAX_FORM_DEPTH",
    "MAX_LOGGED_REJECTIONS",
    "MAX_WATERMARK_INSIDE_SCAN",
    "MIN_INK_FRACTION",
    "Matrix",
    "ObjGen",
    "PromoScan",
    "Rect",
    "StampScan",
    "TextStamp",
    "Watermark",
    "WatermarkScan",
    "batch_process",
    "find_generic_watermarks",
    "find_hathitrust_watermarks",
    "find_promo_pages",
    "find_text_stamps",
    "find_watermarks",
    "identify_service",
    "image_usage",
    "inpaint_stamp",
    "inpaint_stamps",
    "is_google_pdf",
    "load_config",
    "main",
    "margin_crop",
    "neutralize_xobject",
    "normalize_text",
    "process_pdf",
    "search_page_indices",
    "validate_output",
    "xobject_draws",
    "xobject_placements",
]


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate the YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        yaml.YAMLError: If the YAML is malformed or missing a required section.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise yaml.YAMLError("Configuration root must be a dictionary")
    if "google" not in (config.get("services") or {}):
        raise yaml.YAMLError("Configuration must contain 'services.google'")
    if "safety" not in config:
        raise yaml.YAMLError("Configuration must contain a 'safety' section")
    return config


def normalize_text(text: str) -> str:
    """Lower-case text and collapse whitespace runs to a single space.

    Args:
        text: Raw input string.

    Returns:
        Normalized lower-case string with single spaces and no edge whitespace.
    """
    return re.sub(r"\s+", " ", text).strip().lower()


def search_page_indices(
    page_count: int,
    config: Config,
    service: str = "google",
) -> list[int]:
    """Return candidate page indices where a service's wrapper page may appear.

    Args:
        page_count: Total number of pages in the document.
        config: Loaded configuration dictionary.
        service: Digitization service key under ``config["services"]``.

    Returns:
        Sorted unique 0-based page indices from the start and end windows.
    """
    span = config["services"][service]["promotional_pages"]["search_pages"]
    first = range(min(span["first"], page_count))
    last = range(max(page_count - span["last"], 0), page_count)
    return sorted(set(first) | set(last))


def _page_uris(page: pymupdf.Page) -> list[str]:
    """Extract all non-empty external link URIs from a page."""
    return [link.get("uri", "") for link in page.get_links() if link.get("uri")]


def _matches_identify(doc: pymupdf.Document, config: Config, service: str) -> bool:
    """Check whether a document matches a service's ``identify`` rules."""
    identify = config["services"][service]["identify"]
    producer = (doc.metadata or {}).get("producer") or ""
    if any(producer.startswith(prefix) for prefix in identify["producer_prefixes"]):
        return True
    for idx in search_page_indices(len(doc), config, service):
        for uri in _page_uris(doc[idx]):
            if any(domain in uri for domain in identify["link_domains"]):
                return True
    return False


def is_google_pdf(doc: pymupdf.Document, config: Config) -> bool:
    """Check whether a document was produced by Google Books.

    Args:
        doc: Open PyMuPDF document.
        config: Loaded configuration dictionary.

    Returns:
        ``True`` if the Producer or a wrapper-page link matches Google Books.
    """
    return _matches_identify(doc, config, "google")


def _multiply(m: Matrix, n: Matrix) -> Matrix:
    """Compute the PDF affine matrix product ``m x n`` (apply ``m`` then ``n``)."""
    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = n
    return (
        a * a2 + b * c2,
        a * b2 + b * d2,
        c * a2 + d * c2,
        c * b2 + d * d2,
        e * a2 + f * c2 + e2,
        e * b2 + f * d2 + f2,
    )


def _transform_rect(rect: Rect, m: Matrix) -> Rect:
    """Transform an axis-aligned rectangle by affine matrix ``m``."""
    a, b, c, d, e, f = m
    x0, y0, x1, y1 = rect
    xs, ys = [], []
    for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        xs.append(a * x + c * y + e)
        ys.append(b * x + d * y + f)
    return (min(xs), min(ys), max(xs), max(ys))


def _nested_xobjects(page: pikepdf.Page, path: str) -> pikepdf.Object | None:
    """Follow a slash-delimited resource path from a page's ``/XObject`` dict."""
    parts = [p for p in path.split("/") if p]
    obj = page.resources.get("/XObject")
    for part in parts:
        if not isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
            return None
        obj = obj.get("/" + part)
    return obj


def _hathitrust_pages(pdf: pikepdf.Pdf, config: Config) -> list[int]:
    """Return page indices whose nested HathiTrust XObject dict has a watermark."""
    wm = config["services"]["hathitrust"]["watermarks"]
    pages = []
    for i, page in enumerate(pdf.pages):
        nested = _nested_xobjects(page, wm["nested_xobject_path"])
        if nested is not None and any(k in nested for k in wm["watermark_keys"]):
            pages.append(i)
    return pages


def _ia_signature_on_page(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    promo: dict[str, Any],
) -> bool:
    """Check whether a page draws the configured Internet Archive signature image."""
    name = promo["xobject_signature"].lstrip("/")
    target_len = str(promo["signature_length"])
    for img in page.get_images(full=True):
        if img[7] == name and doc.xref_get_key(img[0], "Length")[1] == target_len:
            return True
    return False


def identify_service(
    doc: pymupdf.Document,
    pdf: pikepdf.Pdf,
    config: Config,
) -> str | None:
    """Identify which digitization service produced the PDF.

    Args:
        doc: Open PyMuPDF document.
        pdf: Open pikepdf document for the same file.
        config: Loaded configuration dictionary.

    Returns:
        Service name (``"google"``, ``"hathitrust"``, or ``"internet_archive"``),
        or ``None`` if unrecognized.
    """
    if is_google_pdf(doc, config):
        return "google"
    if _matches_identify(doc, config, "hathitrust") or _hathitrust_pages(pdf, config):
        return "hathitrust"
    promo = config["services"]["internet_archive"]["promotional_pages"]
    patterns = [normalize_text(t) for t in promo["text_signatures"]]
    for idx in search_page_indices(len(doc), config, "internet_archive"):
        page = doc[idx]
        text = normalize_text(page.get_text())
        if any(p in text for p in patterns) or _ia_signature_on_page(doc, page, promo):
            return "internet_archive"
    return None


@dataclass
class Draw:
    """One XObject invocation discovered while walking a page's content stream.

    Attributes:
        name: Resource name with leading slash (for example ``"/Wm"``).
        objgen: PDF indirect object ``(objnum, gen)`` tuple.
        rect: Bounding box in PDF user space.
        subtype: XObject subtype (``"/Image"`` or ``"/Form"``).
        depth: Nesting depth (``0`` when invoked directly by the page).
        parent: Name of the enclosing Form XObject, or ``None`` at depth 0.
        ancestors: Indirect ``objgen`` tuples of enclosing forms, outermost first.
    """

    name: str
    objgen: ObjGen
    rect: Rect
    subtype: str
    depth: int
    parent: str | None
    ancestors: tuple[ObjGen, ...] = ()


def _walk(
    content: pikepdf.Object,
    resources: pikepdf.Object,
    ctm: Matrix,
    depth: int,
    parent: str | None,
    out: list[Draw],
    ancestors: tuple[ObjGen, ...] = (),
) -> None:
    """Walk a PDF content stream and collect XObject draws into ``out``."""
    xobjects = resources.get("/XObject") if resources is not None else None
    if not xobjects:
        return
    stack: list[Matrix] = []
    for operands, operator in pikepdf.parse_content_stream(content):
        op = str(operator)
        if op == "q":
            stack.append(ctm)
        elif op == "Q":
            ctm = stack.pop() if stack else IDENTITY
        elif op == "cm" and len(operands) == 6:
            ctm = _multiply(tuple(float(v) for v in operands), ctm)
        elif op == "Do" and operands:
            name = str(operands[0])
            if name not in xobjects:
                continue
            xobj = xobjects[name]
            subtype = xobj.get("/Subtype")
            if subtype == "/Form":
                if "/BBox" not in xobj:
                    continue
                matrix = tuple(float(v) for v in xobj.get("/Matrix", IDENTITY))
                form_ctm = _multiply(matrix, ctm)
                bbox = tuple(float(v) for v in xobj.BBox)
                out.append(
                    Draw(
                        name,
                        xobj.objgen,
                        _transform_rect(bbox, form_ctm),
                        "/Form",
                        depth,
                        parent,
                        ancestors,
                    )
                )
                if depth < MAX_FORM_DEPTH:
                    _walk(
                        xobj,
                        xobj.get("/Resources", resources),
                        form_ctm,
                        depth + 1,
                        name,
                        out,
                        ancestors + (xobj.objgen,),
                    )
            elif subtype == "/Image":
                rect = _transform_rect((0.0, 0.0, 1.0, 1.0), ctm)
                out.append(
                    Draw(name, xobj.objgen, rect, "/Image", depth, parent, ancestors)
                )


def xobject_draws(page: pikepdf.Page) -> list[Draw]:
    """Return every XObject drawn by a page, following nested forms.

    Images occupy the unit square; forms occupy their ``/BBox`` mapped through
    ``/Matrix``. The page's content streams are parsed as a single stream per
    ISO 32000, descending at most ``MAX_FORM_DEPTH`` levels into nested forms.

    Args:
        page: Page to inspect.

    Returns:
        List of ``Draw`` records in content-stream order.
    """
    out: list[Draw] = []
    _walk(page, page.resources, IDENTITY, 0, None, out)
    return out


def xobject_placements(page: pikepdf.Page) -> dict[str, list[Rect]]:
    """Return page-level XObject bounding boxes keyed by resource name.

    Args:
        page: Page to inspect.

    Returns:
        Mapping from resource name to list of PDF user-space rects drawn at
        depth 0.
    """
    placements: dict[str, list[Rect]] = {}
    for draw in xobject_draws(page):
        if draw.depth == 0:
            placements.setdefault(draw.name, []).append(draw.rect)
    return placements


def _xobject_names(page: pymupdf.Page) -> set[str]:
    """Return resource names (with leading slash) of images and forms on a page."""
    names = {img[7] for img in page.get_images()} | {
        xo[1] for xo in page.get_xobjects()
    }
    return {"/" + n.lstrip("/") for n in names if n}


@dataclass
class PromoScan:
    """Promotional-page detection findings for one document.

    Attributes:
        pages: 0-based page indices meeting the deletion threshold.
        suspects: 0-based page indices with partial matches kept for review.
        signals: Matched signal names keyed by inspected page index.
    """

    pages: list[int] = field(default_factory=list)
    suspects: list[int] = field(default_factory=list)
    signals: dict[int, set[str]] = field(default_factory=dict)


def _notice_signals(
    page: pymupdf.Page,
    sig: dict[str, Any],
    wm_names: set[str],
    file_has_watermark: bool,
) -> set[str]:
    """Collect wrapper-page signals for services using a ``signals`` block."""
    found: set[str] = set()
    names = _xobject_names(page)
    if any(d in uri for uri in _page_uris(page) for d in sig.get("link_domains", [])):
        found.add("link")
    if names & set(sig.get("image_names", [])):
        found.add("image")
    text = normalize_text(page.get_text())
    if any(normalize_text(p) in text for p in sig.get("text_patterns", [])):
        found.add("text")
    if sig.get("no_watermark") and file_has_watermark and not names & wm_names:
        found.add("no_watermark")
    return found


def _ia_signals(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    config: Config,
) -> set[str]:
    """Collect Internet Archive promotional-page signals for a page."""
    promo = config["services"]["internet_archive"]["promotional_pages"]
    found: set[str] = set()
    text = normalize_text(page.get_text())
    if any(normalize_text(p) in text for p in promo["text_signatures"]):
        found.add("text")
    if _ia_signature_on_page(doc, page, promo):
        found.add("image")
    return found


def find_promo_pages(
    doc: pymupdf.Document,
    config: Config,
    service: str = "google",
) -> PromoScan:
    """Score candidate edge pages against a service's wrapper-page signals.

    A page is scheduled for deletion only when at least ``min_signals`` agree.
    Pages with fewer signals (other than a lone missing watermark) are returned
    as suspects so changed notices surface as warnings.

    Args:
        doc: Open PyMuPDF document.
        config: Loaded configuration dictionary.
        service: Digitization service name under ``config["services"]``.

    Returns:
        ``PromoScan`` containing pages to delete, suspects, and signal details.
    """
    promo = config["services"][service]["promotional_pages"]
    wm_names: set[str] = set()
    if service == "google":
        wm_names = {
            x["name"] for x in config["services"]["google"]["watermarks"]["xobjects"]
        }
    file_has_watermark = bool(wm_names) and any(
        _xobject_names(page) & wm_names for page in doc
    )

    result = PromoScan()
    for idx in search_page_indices(len(doc), config, service):
        page = doc[idx]
        if service == "internet_archive":
            found = _ia_signals(doc, page, config)
        else:
            found = _notice_signals(
                page,
                promo["signals"],
                wm_names,
                file_has_watermark,
            )
        result.signals[idx] = found
        if len(found) >= promo["min_signals"]:
            result.pages.append(idx)
        elif found - {"no_watermark"}:
            result.suspects.append(idx)
    return result


def _area(rect: Rect) -> float:
    """Return the area of an axis-aligned rectangle."""
    return (rect[2] - rect[0]) * (rect[3] - rect[1])


@dataclass
class Watermark:
    """Shared XObject confirmed as a removable watermark.

    Attributes:
        name: Resource name with leading slash.
        objgen: PDF indirect object ``(objnum, gen)`` tuple.
        pages: 0-based page indices whose resources reference the object.
        rects: Drawn PDF user-space bounding boxes keyed by page index.
    """

    name: str
    objgen: ObjGen
    pages: list[int]
    rects: dict[int, list[Rect]]


@dataclass
class WatermarkScan:
    """Result of scanning a PDF for removable watermark XObjects.

    Attributes:
        found: Watermarks that passed all detection and safety checks.
        rejected: ``(name, reason)`` pairs for candidates blocked by checks.
    """

    found: list[Watermark] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)


def _fingerprint_problem(xobj: pikepdf.Object, spec: dict[str, Any]) -> str | None:
    """Return why ``xobj`` fails structural checks in ``spec``, or ``None``."""
    if "subtype" in spec and xobj.get("/Subtype") != spec["subtype"]:
        return f"Subtype {xobj.get('/Subtype')} is not {spec['subtype']}"
    if (
        "bits_per_component" in spec
        and int(xobj.get("/BitsPerComponent", 0)) != spec["bits_per_component"]
    ):
        bpc = xobj.get("/BitsPerComponent")
        return f"BitsPerComponent {bpc} is not {spec['bits_per_component']}"
    if "height" in spec and int(xobj.get("/Height", 0)) != spec["height"]:
        return f"Height {xobj.get('/Height')} is not {spec['height']}"
    if spec.get("requires_stencil_mask"):
        mask = xobj.get("/Mask")
        if not (isinstance(mask, pikepdf.Stream) and mask.get("/ImageMask") is True):
            return "no stencil /Mask"
    return None


class _DrawCache:
    """Cache ``xobject_draws`` results per page index for one PDF."""

    def __init__(self, pdf: pikepdf.Pdf) -> None:
        """Initialize the cache for ``pdf``."""
        self.pdf = pdf
        self._draws: dict[int, list[Draw]] = {}

    def __call__(self, i: int) -> list[Draw]:
        """Return cached XObject draws for 0-based page ``i``."""
        if i not in self._draws:
            self._draws[i] = xobject_draws(self.pdf.pages[i])
        return self._draws[i]


def _object_safety_problem(
    pdf: pikepdf.Pdf,
    objgen: ObjGen,
    config: Config,
    draws: _DrawCache,
    excluded: AbstractSet[int] = frozenset(),
    max_area_ratio: float | None = None,
) -> tuple[str | None, dict[int, list[Rect]]]:
    """Validate every non-excluded draw of ``objgen`` against safety limits."""
    if objgen == (0, 0):
        return "not a shared indirect object", {}
    safety = config["safety"]
    rects: dict[int, list[Rect]] = {}
    for i in range(len(pdf.pages)):
        if i in excluded:
            continue
        page_draws = draws(i)
        mine = [d.rect for d in page_draws if d.objgen == objgen]
        if not mine:
            continue
        rects[i] = mine
        page_area = _area(tuple(float(v) for v in pdf.pages[i].mediabox))
        if page_area <= 0:
            return f"page {i} has empty MediaBox", rects
        largest = max(_area(r) for r in mine)
        if largest / page_area > safety["max_image_page_area_ratio"]:
            return f"covers {largest / page_area:.0%} of page {i} (safety limit)", rects
        if max_area_ratio is not None and largest / page_area > max_area_ratio:
            return (
                f"covers {largest / page_area:.1%} of page {i}, above area limit",
                rects,
            )
        if safety.get("protect_largest_image"):
            others = [
                _area(d.rect)
                for d in page_draws
                if d.objgen != objgen and d.subtype == "/Image"
            ]
            if not others or largest >= max(others):
                return f"would remove the largest image on page {i}", rects
    return None, rects


def find_watermarks(
    pdf: pikepdf.Pdf,
    config: Config,
    exclude_pages: Iterable[int] = (),
) -> WatermarkScan:
    """Find Google Books watermark XObjects matching fingerprints and safety rules.

    Args:
        pdf: Open pikepdf document.
        config: Loaded configuration dictionary.
        exclude_pages: Page indices being deleted (excluded from page ratios
            and safety checks).

    Returns:
        ``WatermarkScan`` with accepted watermarks and rejected candidates.
    """
    excluded = set(exclude_pages)
    eligible = [i for i in range(len(pdf.pages)) if i not in excluded]
    draws = _DrawCache(pdf)
    claimed: set[ObjGen] = set()
    result = WatermarkScan()

    for spec in config["services"]["google"]["watermarks"]["xobjects"]:
        name = spec["name"]
        by_object: dict[ObjGen, list[int]] = {}
        for i in eligible:
            xobjects = pdf.pages[i].resources.get("/XObject")
            if xobjects and name in xobjects:
                by_object.setdefault(xobjects[name].objgen, []).append(i)
        if not by_object:
            continue

        objgen, pages = max(by_object.items(), key=lambda kv: len(kv[1]))
        ratio = len(pages) / len(eligible)
        problem: str | None = None
        if objgen == (0, 0):
            problem = "not a shared indirect object"
        elif ratio < spec.get("min_page_ratio", 1.0):
            problem = f"same object on only {ratio:.0%} of pages"
        elif objgen in claimed:
            problem = "object already matched under another name"
        else:
            problem = _fingerprint_problem(pdf.get_object(objgen), spec)

        rects: dict[int, list[Rect]] = {}
        if problem is None:
            problem, rects = _object_safety_problem(
                pdf,
                objgen,
                config,
                draws,
                excluded,
                max_area_ratio=spec.get("max_page_area_ratio"),
            )

        if problem:
            result.rejected.append((name, problem))
            continue
        claimed.add(objgen)
        result.found.append(Watermark(name, objgen, pages, rects))
    return result


def find_hathitrust_watermarks(
    pdf: pikepdf.Pdf,
    config: Config,
    exclude_pages: Iterable[int] = (),
) -> WatermarkScan:
    """Find configured watermark keys inside nested HathiTrust XObjects.

    Args:
        pdf: Open pikepdf document.
        config: Loaded configuration dictionary.
        exclude_pages: Page indices being deleted (excluded from scanning and
            safety checks).

    Returns:
        ``WatermarkScan`` with accepted watermarks and rejected candidates.
    """
    wm = config["services"]["hathitrust"]["watermarks"]
    excluded = set(exclude_pages)
    candidates: dict[ObjGen, tuple[str, set[int]]] = {}
    for i, page in enumerate(pdf.pages):
        if i in excluded:
            continue
        nested = _nested_xobjects(page, wm["nested_xobject_path"])
        if nested is None:
            continue
        for key in wm["watermark_keys"]:
            if key in nested:
                candidates.setdefault(nested[key].objgen, (key, set()))[1].add(i)

    result = WatermarkScan()
    draws = _DrawCache(pdf)
    for objgen, (name, pages) in candidates.items():
        problem, rects = _object_safety_problem(pdf, objgen, config, draws, excluded)
        if problem:
            result.rejected.append((name, problem))
        else:
            result.found.append(Watermark(name, objgen, sorted(pages), rects))
    return result


def _generic_rule(
    name: str,
    xobj: pikepdf.Object,
    rules: dict[str, Any],
    frequent: set[int],
) -> str | None:
    """Return the generic rule name matching a page-level XObject, or ``None``."""
    if name in rules.get("xobject_names", []):
        return "name"
    if xobj.get("/Subtype") == "/Image" and "/Width" in xobj:
        width = int(xobj.Width)
        if width in rules.get("fixed_widths", []):
            return "fixed width"
        if width in frequent:
            return "frequent width"
    if rules.get("transparency_groups") and xobj.get("/Subtype") == "/Form":
        group = xobj.get("/Group")
        if group is not None and group.get("/S") == "/Transparency":
            return "transparency group"
    return None


def _on_layer(xobj: pikepdf.Object, layer_names: set[str]) -> bool:
    """Check whether an XObject's ``/OC`` entry references any named OCG layer."""
    oc = xobj.get("/OC")
    if oc is None:
        return False
    groups = oc.get("/OCGs") if oc.get("/Type") == "/OCMD" else oc
    if groups is None:
        return False
    if not isinstance(groups, pikepdf.Array):
        groups = [groups]
    return any(str(g.get("/Name", "")) in layer_names for g in groups)


def find_generic_watermarks(
    pdf: pikepdf.Pdf,
    config: Config,
    exclude_pages: Iterable[int] = (),
) -> WatermarkScan:
    """Find watermark candidates using generic fallback rules and safety limits.

    An image width counts as frequent when drawn on at least
    ``frequent_width_ratio`` of non-excluded pages (counted once per page).

    Args:
        pdf: Open pikepdf document.
        config: Loaded configuration dictionary.
        exclude_pages: Page indices being deleted.

    Returns:
        ``WatermarkScan`` with accepted watermarks and rejected candidates.
    """
    rules = config["general"]["generic_rules"]
    excluded = set(exclude_pages)
    eligible = [i for i in range(len(pdf.pages)) if i not in excluded]
    page_xobjects = {i: pdf.pages[i].resources.get("/XObject") or {} for i in eligible}

    width_pages: dict[int, set[int]] = {}
    for i, xobjects in page_xobjects.items():
        for xobj in xobjects.values():
            if xobj.get("/Subtype") == "/Image" and "/Width" in xobj:
                width_pages.setdefault(int(xobj.Width), set()).add(i)
    frequent = {
        w
        for w, pages in width_pages.items()
        if len(pages) / len(eligible) >= rules["frequent_width_ratio"]
    }

    candidates: dict[ObjGen, tuple[str, set[int]]] = {}
    for i, xobjects in page_xobjects.items():
        for name, xobj in xobjects.items():
            if _generic_rule(name, xobj, rules, frequent):
                candidates.setdefault(xobj.objgen, (name, set()))[1].add(i)

    draws = _DrawCache(pdf)
    layer_names = set(rules.get("ocg_names", []))
    layer_forms: dict[ObjGen, bool] = {}
    for i in eligible:
        for draw in draws(i):
            if draw.subtype != "/Image" or not draw.ancestors:
                continue
            for objgen in draw.ancestors:
                if objgen not in layer_forms:
                    obj = pdf.get_object(objgen)
                    layer_forms[objgen] = obj is not None and _on_layer(
                        obj, layer_names
                    )
            if any(layer_forms[a] for a in draw.ancestors):
                candidates.setdefault(draw.objgen, (draw.name, set()))[1].add(i)

    result = WatermarkScan()
    for objgen, (name, pages) in candidates.items():
        problem, rects = _object_safety_problem(pdf, objgen, config, draws, excluded)
        if problem:
            result.rejected.append((name, problem))
        else:
            result.found.append(Watermark(name, objgen, sorted(pages), rects))
    return result


@dataclass
class TextStamp:
    """Stamp phrase match on one page, with its box in PDF user space.

    Attributes:
        phrase: Normalized stamp phrase that matched.
        page: 0-based page index where the phrase appeared.
        rect: Bounding box in PDF user space.
    """

    phrase: str
    page: int
    rect: Rect


@dataclass
class StampScan:
    """Result of scanning a document for repeated baked-in text stamps.

    Attributes:
        found: Repeated stamps eligible for inpainting.
        reported: Unrepeated or oversized matches kept for manual review.
    """

    found: list[TextStamp] = field(default_factory=list)
    reported: list[TextStamp] = field(default_factory=list)


def _from_pdf_rect(rect: Rect, page: pymupdf.Page) -> pymupdf.Rect:
    """Convert a PDF user-space rect to cropped, rotated PyMuPDF page space."""
    mb, cb = page.mediabox, page.cropbox
    x0, y0, x1, y1 = rect
    unrotated = pymupdf.Rect(
        x0 - cb.x0,
        mb.y1 - y1 - cb.y0,
        x1 - cb.x0,
        mb.y1 - y0 - cb.y0,
    )
    return unrotated * page.rotation_matrix


def _to_pdf_rect(r: pymupdf.Rect, page: pymupdf.Page) -> Rect:
    """Convert a cropped, rotated PyMuPDF page-space rect to PDF user space."""
    mb, cb = page.mediabox, page.cropbox
    u = r * page.derotation_matrix
    return (
        u.x0 + cb.x0,
        mb.y1 - u.y1 - cb.y0,
        u.x1 + cb.x0,
        mb.y1 - u.y0 - cb.y0,
    )


def _word_token(word: str) -> str:
    """Strip surrounding punctuation and lower-case a single word token."""
    return re.sub(r"^\W+|\W+$", "", word).lower()


def _match_phrase_lines(
    lines: Iterable[list[tuple[str, float, float, float, float]]],
    phrases: list[str],
    page: pymupdf.Page,
) -> list[tuple[str, Rect]]:
    """Find whole-word phrase matches across grouped lines in page space."""
    targets = [(p, [t for w in p.split() if (t := _word_token(w))]) for p in phrases]
    hits: list[tuple[str, Rect]] = []
    for words in lines:
        tokens = [w[0] for w in words]
        for phrase, target in targets:
            if not target:
                continue
            for start in range(len(tokens) - len(target) + 1):
                if tokens[start : start + len(target)] != target:
                    continue
                span = words[start : start + len(target)]
                rect = pymupdf.Rect(
                    min(w[1] for w in span),
                    min(w[2] for w in span),
                    max(w[3] for w in span),
                    max(w[4] for w in span),
                )
                hits.append((phrase, _to_pdf_rect(rect, page)))
    return hits


def _ocr_phrase_rects(
    page: pymupdf.Page,
    phrases: list[str],
    config: Config,
) -> list[tuple[str, Rect]]:
    """Run Tesseract OCR on a rendered page and return matched phrase boxes."""
    proc = config["processing"]
    dpi = proc["ocr_dpi"]
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[
        :, : pix.width
    ]
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)

    scale = dpi / 72
    lines: dict[tuple[int, int, int], list[tuple[str, float, float, float, float]]] = {}
    for k, word in enumerate(data["text"]):
        token = _word_token(word)
        if not token or float(data["conf"][k]) < proc["ocr_min_confidence"]:
            continue
        key = (data["block_num"][k], data["par_num"][k], data["line_num"][k])
        left = data["left"][k] / scale
        top = data["top"][k] / scale
        right = (data["left"][k] + data["width"][k]) / scale
        bottom = (data["top"][k] + data["height"][k]) / scale
        lines.setdefault(key, []).append((token, left, top, right, bottom))

    return _match_phrase_lines(lines.values(), phrases, page)


def _page_phrase_rects(
    page: pymupdf.Page,
    phrases: list[str],
    config: Config,
) -> list[tuple[str, Rect]]:
    """Return phrase boxes from the page's text layer, or via OCR if absent."""
    words = page.get_text("words")
    if not words:
        return _ocr_phrase_rects(page, phrases, config)
    lines: dict[tuple[int, int], list[tuple[str, float, float, float, float]]] = {}
    for x0, y0, x1, y1, word, block_no, line_no, _ in words:
        token = _word_token(word)
        if token:
            lines.setdefault((block_no, line_no), []).append((token, x0, y0, x1, y1))
    return _match_phrase_lines(lines.values(), phrases, page)


def find_text_stamps(
    doc: pymupdf.Document,
    config: Config,
    service: str | None,
    exclude_pages: Iterable[int] = (),
) -> StampScan:
    """Find configured stamp phrases repeated across enough pages to remove.

    Phrases come from ``general.text_signatures``, plus Internet Archive
    ``text_patterns`` when ``service == "internet_archive"``. A phrase must
    appear on at least ``stamp_min_page_ratio`` of non-excluded pages in a box
    at most ``max_stamp_page_area_ratio`` of the page; other matches are only
    reported.

    Args:
        doc: Open PyMuPDF document.
        config: Loaded configuration dictionary.
        service: Identified digitization service, or ``None``.
        exclude_pages: Page indices being deleted.

    Returns:
        ``StampScan`` separating removable repeated stamps from reported ones.
    """
    proc = config["processing"]
    result = StampScan()
    if not proc.get("enable_ocr_fallback"):
        return result
    phrases = list(config["general"]["text_signatures"])
    if service == "internet_archive":
        phrases += config["services"]["internet_archive"]["watermarks"]["text_patterns"]
    phrases = [normalize_text(p) for p in phrases]

    excluded = set(exclude_pages)
    eligible = [i for i in range(len(doc)) if i not in excluded]
    candidates: list[TextStamp] = []
    for i in eligible:
        page = doc[i]
        page_area = page.rect.width * page.rect.height
        for phrase, rect in _page_phrase_rects(page, phrases, config):
            stamp = TextStamp(phrase, i, rect)
            if _area(rect) / page_area > proc["max_stamp_page_area_ratio"]:
                result.reported.append(stamp)
            else:
                candidates.append(stamp)

    pages_with: dict[str, set[int]] = {}
    for stamp in candidates:
        pages_with.setdefault(stamp.phrase, set()).add(stamp.page)
    for stamp in candidates:
        ratio = len(pages_with[stamp.phrase]) / len(eligible)
        if ratio >= proc["stamp_min_page_ratio"]:
            result.found.append(stamp)
        else:
            result.reported.append(stamp)
    return result


def image_usage(doc: pymupdf.Document) -> dict[int, int]:
    """Count how many pages reference each image xref in a document.

    Args:
        doc: Open PyMuPDF document.

    Returns:
        Mapping from image xref to number of pages referencing it.
    """
    usage: dict[int, int] = {}
    for page in doc:
        for xref in {img[0] for img in page.get_images(full=True)}:
            usage[xref] = usage.get(xref, 0) + 1
    return usage


def _stamp_image_jobs(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    target: pymupdf.Rect,
    usage: dict[int, int],
) -> tuple[list[tuple[int, pymupdf.Rect]], str | None]:
    """Find safe image placements under ``target``, or return an error reason."""
    jobs: list[tuple[int, pymupdf.Rect]] = []
    for img in page.get_images(full=True):
        xref, smask = img[0], img[1]
        img_rects = page.get_image_rects(xref, transform=True)
        for bbox, m in img_rects:
            if not bbox.intersects(target):
                continue
            if abs(m.b) > 1e-6 or abs(m.c) > 1e-6 or m.a <= 0 or m.d <= 0:
                return [], "image under the stamp is rotated or flipped"
            if usage.get(xref, 0) > 1:
                return [], "image under the stamp is shared by several pages"
            if len(img_rects) > 1:
                return [], "image under the stamp is drawn more than once on the page"
            if smask:
                return [], "image under the stamp has a soft mask"
            if doc.xref_get_key(xref, "Mask")[0] != "null":
                return [], "image under the stamp has a mask"
            jobs.append((xref, bbox))
    if not jobs:
        return [], "no image under the stamp"
    return jobs, None


def inpaint_stamps(
    doc: pymupdf.Document,
    page_index: int,
    rects: list[Rect],
    config: Config,
    usage: dict[int, int],
) -> list[str | None]:
    """Inpaint baked-in stamps on one page, touching each underlying image once.

    Only pixels under accepted rects change; they are filled from their
    surroundings with ``cv2.inpaint`` and stored losslessly. The text layer and
    other page content remain untouched. Rotated, shared, or masked images are
    refused.

    Args:
        doc: Open PyMuPDF document (mutated in place).
        page_index: 0-based page index to edit.
        rects: Stamp bounding boxes in PDF user space.
        config: Loaded configuration dictionary.
        usage: Per-xref page count map from ``image_usage``.

    Returns:
        List parallel to ``rects`` containing ``None`` on success or a refusal
        reason string.
    """
    page = doc[page_index]
    results: list[str | None] = []
    by_xref: dict[int, list[tuple[pymupdf.Rect, pymupdf.Rect]]] = {}
    for rect in rects:
        target = _from_pdf_rect(rect, page)
        jobs, problem = _stamp_image_jobs(doc, page, target, usage)
        results.append(problem)
        for xref, bbox in jobs:
            by_xref.setdefault(xref, []).append((bbox, target))

    radius = config["processing"]["inpaint_radius"]
    for xref, clips in by_xref.items():
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n not in (1, 3):
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        w, h, n = pix.width, pix.height, pix.n
        arr = (
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(h, pix.stride)[:, : w * n]
            .reshape(h, w, n)
        )
        mask = np.zeros((h, w), dtype=np.uint8)
        for bbox, target in clips:
            clip = target & bbox
            x0 = max(math.floor((clip.x0 - bbox.x0) / bbox.width * w), 0)
            x1 = min(math.ceil((clip.x1 - bbox.x0) / bbox.width * w), w)
            y0 = max(math.floor((clip.y0 - bbox.y0) / bbox.height * h), 0)
            y1 = min(math.ceil((clip.y1 - bbox.y0) / bbox.height * h), h)
            mask[y0:y1, x0:x1] = 255
        source = arr[:, :, 0] if n == 1 else arr
        filled = cv2.inpaint(
            np.ascontiguousarray(source),
            mask,
            radius,
            cv2.INPAINT_TELEA,
        )
        colorspace = pymupdf.csGRAY if n == 1 else pymupdf.csRGB
        replacement = pymupdf.Pixmap(colorspace, w, h, filled.tobytes(), False)
        page.replace_image(xref, pixmap=replacement)
    return results


def inpaint_stamp(
    doc: pymupdf.Document,
    page_index: int,
    rect: Rect,
    config: Config,
    usage: dict[int, int],
) -> str | None:
    """Inpaint a single baked-in stamp out of the page's scan image(s).

    Args:
        doc: Open PyMuPDF document (mutated in place).
        page_index: 0-based page index to edit.
        rect: Stamp bounding box in PDF user space.
        config: Loaded configuration dictionary.
        usage: Per-xref page count map from ``image_usage``.

    Returns:
        ``None`` on success, or a refusal reason string.
    """
    return inpaint_stamps(doc, page_index, [rect], config, usage)[0]


def margin_crop(
    page: pymupdf.Page,
    removed: list[Rect],
    config: Config,
) -> tuple[Rect | None, str | None]:
    """Compute a PDF crop box trimming margins vacated by removed watermarks.

    Call on the staged page after watermarks have been neutralized. Trimming is
    refused unless the page draws exactly one image, every removed watermark
    sat mostly outside that image, no other visible content or words fall
    outside it, and no trimmed margin exceeds ``max_trim_margin_ratio``.

    Args:
        page: Staged PyMuPDF page with watermarks neutralized.
        removed: Removed watermark rects on this page in PDF user space.
        config: Loaded configuration dictionary.

    Returns:
        ``(crop_rect, None)`` to crop, ``(None, None)`` if no trim is needed,
        or ``(None, reason)`` when a safety guard refuses.
    """
    if page.rotation or page.cropbox != page.mediabox:
        return None, "page already has a crop box or rotation"
    log = [
        (kind, pymupdf.Rect(r))
        for kind, r in page.get_bboxlog()
        if kind in _CONTENT_TYPES
    ]
    images = [r for kind, r in log if kind in ("fill-image", "fill-imgmask")]
    if len(images) != 1:
        return None, "page does not draw exactly one image"
    scan = images[0]
    mb = page.mediabox
    height = mb.height
    scan_pdf = (scan.x0, height - scan.y1, scan.x1, height - scan.y0)

    def inside_fraction(r: Rect) -> float:
        """Return the fraction of ``r`` overlapping ``scan_pdf``."""
        w = min(r[2], scan_pdf[2]) - max(r[0], scan_pdf[0])
        h = min(r[3], scan_pdf[3]) - max(r[1], scan_pdf[1])
        return max(w, 0) * max(h, 0) / _area(r) if _area(r) else 0.0

    if any(inside_fraction(r) > MAX_WATERMARK_INSIDE_SCAN for r in removed):
        return None, "a removed watermark overlapped the scan"
    grown = pymupdf.Rect(
        scan.x0 - _TOLERANCE,
        scan.y0 - _TOLERANCE,
        scan.x1 + _TOLERANCE,
        scan.y1 + _TOLERANCE,
    )
    # Judge text by words (what extraction can lose); runs include leading spaces.
    # Clip to mediabox because content past the page edge is never shown.
    drawn = [r & mb for kind, r in log if r is not scan and "text" not in kind]
    drawn += [pymupdf.Rect(w[:4]) & mb for w in page.get_text("words")]
    if any(not r.is_empty and not grown.contains(r) for r in drawn):
        return None, "content outside the scan"
    margins = (scan.x0 - mb.x0, mb.x1 - scan.x1, scan.y0 - mb.y0, mb.y1 - scan.y1)
    if max(margins) <= _TOLERANCE:
        return None, None
    limit = config["processing"]["max_trim_margin_ratio"]
    if max(margins[:2]) > limit * mb.width or max(margins[2:]) > limit * height:
        return None, "margin too large to be a watermark strip"
    return scan_pdf, None


def neutralize_xobject(pdf: pikepdf.Pdf, objgen: ObjGen) -> None:
    """Replace an indirect XObject in place with an empty Form XObject.

    Every page referencing ``objgen`` then draws nothing while page content
    streams remain byte-identical.

    Args:
        pdf: Open pikepdf document (mutated in place).
        objgen: Indirect object ``(objnum, gen)`` tuple to neutralize.
    """
    obj = pdf.get_object(objgen)
    for key in list(obj.keys()):
        if key not in ("/Type", "/Length"):
            del obj[key]
    obj.write(b"")
    obj.Type = pikepdf.Name.XObject
    obj.Subtype = pikepdf.Name.Form
    obj.BBox = pikepdf.Array([0, 0, 0, 0])


def _render_gray(page: pymupdf.Page, dpi: int) -> np.ndarray:
    """Render a PyMuPDF page to an 8-bit grayscale NumPy array."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[
        :, : pix.width
    ]


def _ink_fraction(img: np.ndarray) -> float:
    """Return the fraction of pixels darker than ``INK_LEVEL``."""
    return float((img < INK_LEVEL).mean())


def _excuse_mask(
    shape: tuple[int, int],
    rects: list[Rect],
    page: pymupdf.Page,
    dpi: int,
) -> np.ndarray:
    """Build a boolean mask that is ``False`` inside the given PDF rects."""
    keep = np.ones(shape, dtype=bool)
    scale = dpi / 72
    for rect in rects:
        r = _from_pdf_rect(rect, page)
        left = max(int(r.x0 * scale) - MASK_MARGIN_PX, 0)
        right = int(r.x1 * scale) + MASK_MARGIN_PX + 1
        top = max(int(r.y0 * scale) - MASK_MARGIN_PX, 0)
        bottom = int(r.y1 * scale) + MASK_MARGIN_PX + 1
        keep[top:bottom, left:right] = False
    return keep


def _crop_hides_content(
    img: np.ndarray,
    page: pymupdf.Page,
    crop: pymupdf.Rect,
    rects: list[Rect],
    dpi: int,
) -> bool:
    """Check whether ``img`` has non-watermark ink outside ``crop``."""
    hidden = _excuse_mask(img.shape, rects, page, dpi)
    scale = dpi / 72
    top = max(int(crop.y0 * scale) - MASK_MARGIN_PX, 0)
    left = max(int(crop.x0 * scale) - MASK_MARGIN_PX, 0)
    bottom = int(crop.y1 * scale) + MASK_MARGIN_PX + 1
    right = int(crop.x1 * scale) + MASK_MARGIN_PX + 1
    hidden[top:bottom, left:right] = False
    return bool(((img < INK_LEVEL) & hidden).any())


def _crop_hides_text(page: pymupdf.Page, crop: pymupdf.Rect) -> bool:
    """Check whether any visible word on ``page`` extends outside ``crop``."""
    grown = pymupdf.Rect(
        crop.x0 - _TOLERANCE,
        crop.y0 - _TOLERANCE,
        crop.x1 + _TOLERANCE,
        crop.y1 + _TOLERANCE,
    )
    visible = [pymupdf.Rect(w[:4]) & page.mediabox for w in page.get_text("words")]
    return any(not r.is_empty and not grown.contains(r) for r in visible)


def _syntax_problems(path: str) -> list[str]:
    """Run pikepdf structural syntax checks on ``path`` and return warnings."""
    with pikepdf.open(path) as pdf, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="pikepdf is missing some specialized decoders",
        )
        return [str(p) for p in pdf.check_pdf_syntax()]


def validate_output(
    original: str,
    output: str,
    promo_pages: list[int],
    watermark_rects: dict[int, list[Rect]],
    config: Config,
) -> list[str]:
    """Compare a cleaned PDF against the original and report any discrepancies.

    Every kept page must preserve its extracted text and render identically
    outside ``watermark_rects``. Cropped pages are checked to ensure the crop
    hides no non-watermark ink or words, then compared uncropped on the same
    pixel grid. Page numbers in messages are 1-based original numbering.

    Args:
        original: Path to the original input PDF.
        output: Path to the candidate cleaned PDF.
        promo_pages: 0-based original indices of deleted promotional pages.
        watermark_rects: Excused PDF-space rects keyed by original page index.
        config: Loaded configuration dictionary.

    Returns:
        List of problem descriptions; empty means validation passed.
    """
    safety = config["safety"]
    dpi = safety["render_dpi"]
    try:
        syntax = _syntax_problems(output)
        out_doc = pymupdf.open(output)
    except Exception as e:
        return [f"output unreadable: {e}"]
    problems = [f"structure: {p}" for p in syntax]

    with out_doc, pymupdf.open(original) as orig_doc:
        kept = [i for i in range(len(orig_doc)) if i not in set(promo_pages)]
        if len(out_doc) != len(kept):
            return problems + [f"expected {len(kept)} pages, found {len(out_doc)}"]

        for j, i in enumerate(kept):
            before, after = orig_doc[i], out_doc[j]
            label = f"page {i + 1}"
            img_before = _render_gray(before, dpi)
            crop = after.cropbox
            if crop != before.cropbox:
                if _crop_hides_content(
                    img_before,
                    before,
                    crop,
                    watermark_rects.get(i, []),
                    dpi,
                ):
                    problems.append(f"{label} crop hides content")
                if _crop_hides_text(before, crop):
                    problems.append(f"{label} crop hides text")
                after.set_cropbox(before.cropbox)  # compare full page in memory
            if before.get_text() != after.get_text():
                problems.append(f"text differs on {label}")
            img_after = _render_gray(after, dpi)
            if img_before.shape != img_after.shape:
                problems.append(f"{label} page size changed")
                continue
            went_blank = (
                safety.get("fail_on_blank_page")
                and _ink_fraction(img_before) >= MIN_INK_FRACTION
                and _ink_fraction(img_after) < MIN_INK_FRACTION / 5
            )
            if went_blank:
                problems.append(f"{label} went blank")
                continue
            keep = _excuse_mask(
                img_before.shape,
                watermark_rects.get(i, []),
                before,
                dpi,
            )
            diff = np.abs(img_before.astype(np.int16) - img_after.astype(np.int16))[
                keep
            ]
            if diff.size and diff.mean() > safety["max_render_diff"]:
                problems.append(
                    f"{label} rendering changed (mean diff {diff.mean():.1f})"
                )
    return problems


@dataclass
class FileResult:
    """Outcome of processing a single PDF file.

    Attributes:
        status: One of ``"cleaned"``, ``"skipped"``, ``"failed"``, or
            ``"dry-run"``.
        reasons: Failure or skip explanations.
        promo_pages: 0-based original indices of deleted promotional pages.
        suspects: 0-based indices of partial promotional matches kept for review.
        removed: Deduplicated names of neutralized watermark XObjects.
        rejected: ``(name, reason)`` pairs for rejected watermark candidates.
        service: Detected digitization service name, or ``None``.
        stamps_removed: Labels (``"page N: phrase"``) of inpainted text stamps.
        stamps_reported: Labels of kept unrepeated/oversized text stamps.
        notes: Non-fatal per-item warnings (for example skipped stamp inpaints).
        cropped_pages: 0-based original page indices trimmed to their scan.
    """

    status: str
    reasons: list[str] = field(default_factory=list)
    promo_pages: list[int] = field(default_factory=list)
    suspects: list[int] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)
    service: str | None = None
    stamps_removed: list[str] = field(default_factory=list)
    stamps_reported: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    cropped_pages: list[int] = field(default_factory=list)


def _safe_delete(path: str | None) -> None:
    """Delete ``path`` if it is set and exists on disk."""
    if path and os.path.exists(path):
        os.remove(path)


def _temp_path(output_path: str, suffix: str) -> str:
    """Create a unique staging file next to ``output_path`` for atomic replace."""
    parent = os.path.dirname(os.path.abspath(output_path))
    with tempfile.NamedTemporaryFile(
        dir=parent,
        prefix=".pwr-",
        suffix=suffix,
        delete=False,
    ) as f:
        return f.name


def _find_xobject_watermarks(
    pdf: pikepdf.Pdf,
    config: Config,
    service: str | None,
    promo_pages: list[int],
) -> WatermarkScan:
    """Dispatch XObject watermark detection based on identified service."""
    if service == "google":
        return find_watermarks(pdf, config, exclude_pages=promo_pages)
    scan = (
        find_hathitrust_watermarks(pdf, config, promo_pages)
        if service == "hathitrust"
        else WatermarkScan()
    )
    claimed = {w.objgen for w in scan.found}
    generic = find_generic_watermarks(pdf, config, exclude_pages=promo_pages)
    scan.found += [w for w in generic.found if w.objgen not in claimed]
    scan.rejected += generic.rejected
    return scan


def _label(stamp: TextStamp) -> str:
    """Format a 1-based human-readable label for a text stamp."""
    return f"page {stamp.page + 1}: {stamp.phrase}"


def process_pdf(
    input_path: str,
    output_path: str,
    config: Config,
    dry_run: bool = False,
) -> FileResult:
    """Clean wrapper pages, watermark XObjects, and repeated stamps from a PDF.

    Work runs in temporary staging files next to ``output_path``. The final
    output is written via atomic replace only after ``validate_output`` passes;
    otherwise nothing is written.

    Args:
        input_path: Path to the source PDF.
        output_path: Destination path for the cleaned PDF.
        config: Loaded configuration dictionary.
        dry_run: If ``True``, report planned removals without writing files.

    Returns:
        ``FileResult`` summarizing what was found, removed, or failed.

    Raises:
        ValueError: If ``output_path`` resolves to ``input_path``.
    """
    if (
        os.path.exists(input_path)
        and os.path.exists(output_path)
        and os.path.samefile(input_path, output_path)
    ):
        raise ValueError(f"Output path is the input file: {output_path}")
    stage1: str | None = None
    stage2: str | None = None
    try:
        with pymupdf.open(input_path) as doc, pikepdf.open(input_path) as pdf:
            service = identify_service(doc, pdf, config)
            promo = find_promo_pages(doc, config, service) if service else PromoScan()
            result = FileResult(
                "dry-run" if dry_run else "cleaned",
                promo_pages=promo.pages,
                suspects=promo.suspects,
                service=service,
            )
            max_promo = config["safety"]["max_promo_pages"]
            if len(promo.pages) > max_promo:
                result.status = "failed"
                result.reasons.append(
                    f"{len(promo.pages)} promotional pages found, more than the "
                    f"safety limit of {max_promo}"
                )
                return result
            min_pages = config.get("validation", {}).get("min_pages", 1)
            remaining = len(doc) - len(promo.pages)
            if remaining < min_pages:
                result.status = "failed"
                result.reasons.append(
                    f"only {remaining} page(s) would remain, below minimum of "
                    f"{min_pages}"
                )
                return result

            stamps = find_text_stamps(doc, config, service, exclude_pages=promo.pages)
            result.stamps_reported = [_label(s) for s in stamps.reported]
            scan = _find_xobject_watermarks(pdf, config, service, promo.pages)
            result.removed = list(dict.fromkeys(w.name for w in scan.found))
            result.rejected = scan.rejected
            if not promo.pages and not scan.found and not stamps.found:
                result.status = "skipped"
                result.reasons.append("nothing to remove")
                return result
            if dry_run:
                result.stamps_removed = [_label(s) for s in stamps.found]
                return result
            for wm in scan.found:
                neutralize_xobject(pdf, wm.objgen)
            stage1 = _temp_path(output_path, ".stage1.tmp")
            pdf.save(stage1)

        rects: dict[int, list[Rect]] = {}
        for wm in scan.found:
            for page, page_rects in wm.rects.items():
                rects.setdefault(page, []).extend(page_rects)
        watermark_rects = {
            page: list(page_rects) for page, page_rects in rects.items()
        }

        with pymupdf.open(stage1) as staged:
            usage = image_usage(staged)
            stamps_by_page: dict[int, list[TextStamp]] = {}
            for stamp in stamps.found:
                stamps_by_page.setdefault(stamp.page, []).append(stamp)
            for page_index, page_stamps in stamps_by_page.items():
                stamp_problems = inpaint_stamps(
                    staged,
                    page_index,
                    [s.rect for s in page_stamps],
                    config,
                    usage,
                )
                for stamp, problem in zip(page_stamps, stamp_problems):
                    if problem:
                        result.notes.append(f"{_label(stamp)} not removed: {problem}")
                    else:
                        result.stamps_removed.append(_label(stamp))
                        rects.setdefault(stamp.page, []).append(stamp.rect)
            if not promo.pages and not scan.found and not result.stamps_removed:
                result.status = "skipped"
                result.reasons.append("nothing to remove")
                return result
            if config["processing"].get("trim_vacated_margins"):
                for page_index in sorted(set(watermark_rects) - set(promo.pages)):
                    page = staged[page_index]
                    crop, _ = margin_crop(page, watermark_rects[page_index], config)
                    if crop:
                        height = page.mediabox.height
                        crop_rect = (
                            pymupdf.Rect(
                                crop[0],
                                height - crop[3],
                                crop[2],
                                height - crop[1],
                            )
                            & page.mediabox
                        )
                        page.set_cropbox(crop_rect)
                        result.cropped_pages.append(page_index)
            if promo.pages:
                staged.delete_pages(promo.pages)
            stage2 = _temp_path(output_path, ".stage2.tmp")
            staged.save(stage2, garbage=1)

        problems = validate_output(input_path, stage2, promo.pages, rects, config)
        if problems:
            result.status = "failed"
            result.reasons.extend(problems)
            return result
        os.replace(stage2, output_path)
        return result
    except Exception as e:
        return FileResult("failed", [f"error: {e}"])
    finally:
        _safe_delete(stage1)
        _safe_delete(stage2)


def _log_result(name: str, result: FileResult, verbose: bool = False) -> None:
    """Emit structured log lines summarizing one file's ``FileResult``."""
    if result.suspects:
        pages = ", ".join(str(i + 1) for i in result.suspects)
        logger.warning(f"{name}: possible promotional page(s) kept for review: {pages}")
    shown = result.rejected if verbose else result.rejected[:MAX_LOGGED_REJECTIONS]
    for wm_name, reason in shown:
        logger.info(f"{name}: {wm_name} not removed: {reason}")
    if len(result.rejected) > len(shown):
        extra = len(result.rejected) - len(shown)
        logger.info(
            f"{name}: ... and {extra} more candidates not removed "
            f"(use --verbose to list them)"
        )
    if result.stamps_removed:
        logger.info(f"{name}: stamps removed: {', '.join(result.stamps_removed)}")
    if result.stamps_reported:
        logger.warning(
            f"{name}: stamp text kept for review (not repeated or too large): "
            f"{', '.join(result.stamps_reported)}"
        )
    for note in result.notes:
        logger.warning(f"{name}: {note}")
    if result.cropped_pages:
        count = len(result.cropped_pages)
        logger.info(f"{name}: trimmed blank watermark margins on {count} page(s)")
    service = f" [{result.service or 'unknown service'}]"
    promo_list = [i + 1 for i in result.promo_pages]
    detail = f" (promo pages {promo_list}, watermarks {result.removed})"
    level = logging.ERROR if result.status == "failed" else logging.INFO
    suffix = detail if result.status != "skipped" else ""
    logger.log(level, f"{result.status.upper()}: {name}{service}{suffix}")
    for reason in result.reasons:
        logger.log(level, f"    {reason}")


def batch_process(
    input_dir: str,
    output_dir: str,
    config: Config,
    dry_run: bool = False,
    verbose: bool = False,
) -> dict[str, FileResult]:
    """Process every PDF directly inside ``input_dir`` in filename order.

    Args:
        input_dir: Directory containing source PDFs.
        output_dir: Directory where cleaned PDFs (and optional report) are saved.
        config: Loaded configuration dictionary.
        dry_run: If ``True``, report findings without creating directories or
            writing files.
        verbose: If ``True``, log every rejected watermark candidate.

    Returns:
        Mapping from filename to ``FileResult`` in sorted filename order.

    Raises:
        FileNotFoundError: If ``input_dir`` does not exist.
        ValueError: If ``output_dir`` resolves to ``input_dir``.
    """
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if os.path.realpath(input_dir) == os.path.realpath(output_dir):
        raise ValueError(f"Output directory is the input directory: {output_dir}")
    if not dry_run:
        os.makedirs(output_dir, exist_ok=True)

    names = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(".pdf"))
    workers = max(int(config.get("processing", {}).get("batch_parallel_workers", 1)), 1)
    results: dict[str, FileResult] = {}
    if workers > 1 and len(names) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                (
                    name,
                    pool.submit(
                        process_pdf,
                        os.path.join(input_dir, name),
                        os.path.join(output_dir, name),
                        config,
                        dry_run,
                    ),
                )
                for name in names
            ]
            for name, future in futures:
                result = future.result()
                _log_result(name, result, verbose)
                results[name] = result
    else:
        for name in names:
            result = process_pdf(
                os.path.join(input_dir, name),
                os.path.join(output_dir, name),
                config,
                dry_run=dry_run,
            )
            _log_result(name, result, verbose)
            results[name] = result

    counts = {
        s: sum(r.status == s for r in results.values())
        for s in ("cleaned", "dry-run", "skipped", "failed")
    }
    if not dry_run and config.get("processing", {}).get("include_removal_report"):
        report = {
            "summary": counts,
            "files": {name: asdict(res) for name, res in results.items()},
        }
        report_path = os.path.join(output_dir, "removal_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    summary = ", ".join(f"{n} {s}" for s, n in counts.items() if n or s == "failed")
    logger.info("Done: " + summary)
    return results


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code: ``0`` on success, ``1`` if any file failed, or ``2`` on
        usage errors.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Remove watermarks, promotional pages, and repeated stamps from PDFs."
        )
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default="./Books",
        help="Directory containing PDFs to process (default: ./Books)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        help="Directory for cleaned PDFs (default: <input_dir>/Clean)",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="YAML configuration (default: watermark_config.yaml next to this script)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be removed from each file without writing anything",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="List every rejected watermark candidate instead of a summary",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )

    output_dir = args.output_dir or os.path.join(args.input_dir, "Clean")
    try:
        results = batch_process(
            args.input_dir,
            output_dir,
            load_config(args.config),
            args.dry_run,
            args.verbose,
        )
    except (FileNotFoundError, ValueError) as e:
        logger.error(str(e))
        return 2
    return 1 if any(r.status == "failed" for r in results.values()) else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
