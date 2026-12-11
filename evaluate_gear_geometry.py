"""Independent Level II and Level III geometric evaluation for spur-gear G-Code.

Evaluates generated or slicer-reference single-layer spur-gear G-Code against
requested design triplets (module m, tooth count z, bore diameter d):

  - Level II (Structural completeness): verifies the presence and ordering of
    the required object boundary markers.
  - Level III (Geometric parameter recovery): parses extruded wall toolpaths
    (G1/G2/G3) and independently recovers tooth count via discrete Fourier
    analysis of the outer radial signature, module from median local tooth
    height (MCAD radial clearance 0.20 mm plus +0.041 mm reference-calibrated
    compensation), and bore diameter via iteratively reweighted least-squares
    circle fitting with nozzle line-width and first-layer compensation.

Default acceptance thresholds match the Journal of Intelligent Manufacturing
manuscript (baseline geometric acceptance criteria):
  - Tooth count:   |dz| <= 1 tooth
  - Module:        |dm| <  0.15 mm
  - Bore diameter: |dd| <  1.00 mm

Usage examples:
  1) Evaluate a single G-Code file or directory:
       python evaluate_gear_geometry.py dataset/gcode_files
       python evaluate_gear_geometry.py sample.gcode --expected 1.20 19 6.29

  2) Reproduce paper Table 2 and Table 3 across the three adapted models:
       python evaluate_gear_geometry.py --benchmark \\
           --qwen1 Qwen1-G-Coder_generate_gcode_files \\
           --qwen2 Qwen2-G-Coder_generate_gcode_files \\
           --deepseek DeepSeek-G-Coder_generate_gcode_files \\
           --report evaluation_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


DEFAULT_DIRECTORY = Path(__file__).resolve().parent / "dataset" / "gcode_files"
DEFAULT_MODEL_DIRS = {
    "Qwen1-G-Coder": Path(__file__).resolve().parent / "Qwen1-G-Coder_generate_gcode_files",
    "Qwen2-G-Coder": Path(__file__).resolve().parent / "Qwen2-G-Coder_generate_gcode_files",
    "DeepSeek-G-Coder": Path(__file__).resolve().parent / "DeepSeek-G-Coder_generate_gcode_files",
}

START_MARKER = "; start printing object, unique label id: 15"
END_MARKER = "; stop printing object, unique label id: 15"

# Baseline geometric acceptance criteria and physical calibration constants
TEETH_TOLERANCE = 1
MODULE_TOLERANCE = 0.15
BORE_TOLERANCE = 1.00
MCAD_CLEARANCE = 0.20
MODULE_BIAS_MM = 0.041
DEFAULT_FOOT_COMPENSATION_MM = 0.075
DEFAULT_LINE_WIDTH = 0.42

# Path discretization and geometric thresholds
SAMPLE_SPACING = 0.08
MAX_CLOSURE_GAP = 0.45
ANGLE_SAMPLES = 2048

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
PARAMETER = re.compile(rf"([A-Z])\s*({NUMBER})", re.IGNORECASE)
COMMAND = re.compile(r"^([GM]\d+(?:\.\d+)?)(?![\d.])", re.IGNORECASE)
TAG = re.compile(rf"module-({NUMBER})_teeth_count-(\d+)_bore_diameter-({NUMBER})", re.IGNORECASE)
LINE_WIDTH = re.compile(rf";\s*LINE_WIDTH:\s*({NUMBER})", re.IGNORECASE)
FOOT = re.compile(rf"^;\s*elefant_foot_compensation\s*=\s*({NUMBER})\s*$", re.MULTILINE)
FOOT_LAYERS = re.compile(r"^;\s*elefant_foot_compensation_layers\s*=\s*(\d+)\s*$", re.MULTILINE)
RAFT_LAYERS = re.compile(r"^;\s*raft_layers\s*=\s*(\d+)\s*$", re.MULTILINE)
HOLE = re.compile(rf"^;\s*xy_hole_compensation\s*=\s*({NUMBER})\s*$", re.MULTILINE)
LABEL = re.compile(r";\s*start printing object,\s*unique label id:", re.IGNORECASE)
WALLS = {"outer wall", "inner wall", "overhang wall"}

BORE_DIAGNOSTIC_FLAGS = (
    "bore candidate fails outer containment",
    "bore is not circular",
    "bore is off-center",
)


@dataclass(frozen=True)
class Dimensions:
    module: float | None
    teeth: int | None
    bore: float | None


@dataclass
class Toolpath:
    points: np.ndarray
    widths: np.ndarray

    def area(self) -> float:
        points = self.points - self.points[0]
        next_points = np.roll(points, -1, axis=0)
        return abs(float(np.sum(points[:, 0] * next_points[:, 1] - points[:, 1] * next_points[:, 0]))) / 2.0

    def is_closed(self) -> bool:
        return float(np.linalg.norm(self.points[-1] - self.points[0])) <= MAX_CLOSURE_GAP


@dataclass
class MeasurementDiagnostics:
    refit_arcs: int = 0
    chord_arcs: int = 0
    width_fallbacks: int = 0


def check_completeness(content: str) -> bool:
    """Return True if both object boundary markers exist in valid order."""
    start_idx = content.find(START_MARKER)
    end_idx = content.find(END_MARKER)
    return start_idx != -1 and end_idx != -1 and end_idx > start_idx


def object_lines(content: str) -> tuple[list[str], list[str]]:
    lines = content.splitlines()
    for index, line in enumerate(lines):
        if LABEL.match(line.strip()):
            return lines[:index], lines[index + 1:]
    return [], lines


def sample_motion(start, end, command, parameters, extrusion, diagnostics: MeasurementDiagnostics):
    if command == "G1":
        length = math.dist(start, end)
        count = max(1, math.ceil(length / SAMPLE_SPACING))
        if count == 1:
            return end[None, :]
        return np.linspace(start, end, count + 1)[1:]

    if not ({"I", "J"} & parameters.keys()):
        diagnostics.chord_arcs += 1
        return sample_motion(start, end, "G1", parameters, extrusion, diagnostics)

    center = start + (parameters.get("I", 0.0), parameters.get("J", 0.0))
    radius = math.dist(start, center)
    chord = end - start
    chord_length = math.dist(start, end)
    refit = radius <= 0 or abs(math.dist(end, center) - radius) > 0.06
    if refit:
        if chord_length == 0:
            diagnostics.chord_arcs += 1
            return end[None, :]
        direction = chord / chord_length
        midpoint = start + chord / 2.0
        center = center - np.dot(center - midpoint, direction) * direction
        radius = math.dist(start, center)

    angle_start = math.atan2(*(start - center)[::-1])
    angle_end = math.atan2(*(end - center)[::-1])
    sweep = (angle_end - angle_start) % math.tau
    if command == "G2":
        sweep = -((angle_start - angle_end) % math.tau)
    if chord_length == 0:
        sweep = math.tau if command == "G3" else -math.tau

    arc_length = radius * abs(sweep)
    max_supported_length = 2.0 * max(chord_length, extrusion / 0.02)
    if arc_length > 1000.0 or arc_length > max_supported_length:
        diagnostics.chord_arcs += 1
        return sample_motion(start, end, "G1", parameters, extrusion, diagnostics)

    if refit:
        diagnostics.refit_arcs += 1
    count = max(1, math.ceil(arc_length / SAMPLE_SPACING))
    angles = np.linspace(angle_start, angle_start + sweep, count + 1)[1:]
    points = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    points[-1] = end
    return points


def extract_paths(content: str, diagnostics: MeasurementDiagnostics) -> list[Toolpath]:
    prefix, lines = object_lines(content)
    absolute_xy, relative_e = True, True
    for line in prefix:
        mode = line.split(";", 1)[0].strip().upper()
        if mode in {"G90", "G91"}:
            absolute_xy = mode == "G90"
        if mode in {"M82", "M83"}:
            relative_e = mode == "M83"

    feature = None
    has_features = any(line.lstrip().lower().startswith("; feature:") for line in lines)
    width = DEFAULT_LINE_WIDTH
    position = np.zeros(2)
    position_known = False
    previous_e = 0.0
    paths: list[Toolpath] = []
    points: list[np.ndarray] = []
    widths: list[float] = []

    def finish_path() -> None:
        if len(points) >= 12:
            paths.append(Toolpath(np.asarray(points), np.asarray(widths)))
        points.clear()
        widths.clear()

    for raw in lines:
        line = raw.strip()
        if line.lower().startswith("; stop printing object"):
            break
        if line.lower().startswith("; feature:"):
            finish_path()
            feature = line.split(":", 1)[1].strip().lower()
            continue
        width_match = LINE_WIDTH.match(line)
        if width_match:
            candidate_width = float(width_match[1])
            if 0.10 <= candidate_width <= 1.00:
                width = candidate_width
            else:
                diagnostics.width_fallbacks += 1
            continue
        code = line.split(";", 1)[0]
        match = COMMAND.match(code)
        if not match:
            continue
        command = match[1].upper()
        if command in {"G90", "G91"}:
            absolute_xy = command == "G90"
            continue
        if command in {"M82", "M83"}:
            relative_e = command == "M83"
            continue
        if command not in {"G0", "G1", "G2", "G3", "G92"}:
            continue
        parameters = {letter.upper(): float(value) for letter, value in PARAMETER.findall(code[match.end():])}
        if command == "G92":
            if "X" in parameters or "Y" in parameters:
                finish_path()
                position = np.array([parameters.get(axis, position[i]) for i, axis in enumerate("XY")])
                position_known = position_known or {"X", "Y"} <= parameters.keys()
            previous_e = parameters.get("E", previous_e)
            continue
        extrusion = 0.0
        if "E" in parameters:
            extrusion = parameters["E"] if relative_e else parameters["E"] - previous_e
            if not relative_e:
                previous_e = parameters["E"]
        has_xy = bool({"X", "Y"} & parameters.keys())
        has_arc = command in {"G2", "G3"} and bool({"I", "J"} & parameters.keys())
        if not has_xy and not has_arc:
            if extrusion < 0:
                finish_path()
            continue
        if absolute_xy:
            end = np.array([parameters.get(axis, position[i]) for i, axis in enumerate("XY")])
        else:
            end = position + np.array([parameters.get(axis, 0.0) for axis in "XY"])
        if position_known and command != "G0" and extrusion > 0 and (feature in WALLS or not has_features):
            samples = sample_motion(position, end, command, parameters, extrusion, diagnostics)
            if not points:
                points.append(position)
                widths.append(width)
            points.extend(samples)
            widths.extend([width] * len(samples))
        else:
            finish_path()
        position = end
        position_known = position_known or {"X", "Y"} <= parameters.keys()
    finish_path()
    return paths


def radial_profile(path: Toolpath):
    origin = path.points[0]
    points = path.points - origin
    adjacent = np.roll(points, -1, axis=0)
    cross = points[:, 0] * adjacent[:, 1] - points[:, 1] * adjacent[:, 0]
    bounds = np.quantile(points, (0.05, 0.95), axis=0)
    center = bounds.mean(axis=0)
    if path.is_closed() and abs(cross.sum()) >= 1e-8:
        polygon_center = ((points + adjacent) * cross[:, None]).sum(axis=0) / (3.0 * cross.sum())
        if np.all((polygon_center >= bounds[0]) & (polygon_center <= bounds[1])):
            center = polygon_center
    delta = points - center
    radii = np.linalg.norm(delta, axis=1)
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    ordered = np.sort(angles)
    gap = float(np.max(np.diff(np.r_[ordered, ordered[0] + math.tau])))
    grid = np.linspace(-math.pi, math.pi, ANGLE_SAMPLES, endpoint=False)
    uniform = np.interp(grid, angles, radii, period=math.tau)
    return uniform, radii, origin + center, gap


def infer_teeth(radial: np.ndarray) -> tuple[int | None, str]:
    centered = radial - radial.mean()
    transform = np.fft.rfft(centered)
    spectrum = np.abs(transform) * (2.0 / len(centered))
    count = int(np.argmax(spectrum[2:81]) + 2)
    if count < 5 or spectrum[count] < 0.06:
        return None, "no measurable tooth pattern"
    frequencies = np.arange(2, 81)
    competitor = spectrum[frequencies[frequencies % count != 0]]
    phase = np.angle(transform[count])
    sectors = np.floor((np.arange(len(centered)) * count / len(centered) + phase / math.tau + 0.5)).astype(int)
    periods = [centered[sectors % count == index] for index in range(count)]
    heights = np.array([np.ptp(period) for period in periods])
    visible = int(np.count_nonzero(heights >= 0.55 * np.median(heights)))
    if spectrum[count] < 1.5 * np.max(competitor) or visible != count:
        return visible, "irregular tooth spacing or height"
    return count, ""


def recover_module(path: Toolpath, radii: np.ndarray, gap: float) -> float | None:
    """Recover module from median local tooth height independently of tooth count."""
    if gap > math.pi / 3.0:
        return None
    _, _, center, _ = radial_profile(path)
    delta = path.points - center
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    grid = np.linspace(-math.pi, math.pi, ANGLE_SAMPLES, endpoint=False)
    profile = np.interp(grid, angles, radii + path.widths / 2.0, period=math.tau)
    smooth = sum(np.roll(profile, shift) for shift in range(-2, 3)) / 5.0
    data = np.tile(smooth, 3)
    span = float(np.ptp(np.quantile(smooth, (0.02, 0.98))))
    peaks, _ = find_peaks(
        data,
        prominence=max(0.06, 0.20 * span),
        distance=max(1, ANGLE_SAMPLES // 80),
    )
    heights = []
    for index in range(1, len(peaks) - 1):
        peak = peaks[index]
        if not ANGLE_SAMPLES <= peak < 2 * ANGLE_SAMPLES:
            continue
        left_root = np.min(data[peaks[index - 1]:peak + 1])
        right_root = np.min(data[peak:peaks[index + 1] + 1])
        heights.append(data[peak] - (left_root + right_root) / 2.0)
    if len(heights) < 5:
        return None
    module = float((np.median(heights) - MCAD_CLEARANCE) / 2.0 + MODULE_BIAS_MM)
    return module if module > 0 else None


def round_bore(path: Toolpath):
    origin = path.points.mean(axis=0)
    points = path.points - origin
    keep = np.ones(len(points), dtype=bool)
    for _ in range(3):
        subset = points[keep]
        matrix = np.column_stack((2.0 * subset, np.ones(len(subset))))
        fit, _, rank, _ = np.linalg.lstsq(matrix, np.sum(subset * subset, axis=1), rcond=None)
        if rank < 3:
            return None
        distances = np.linalg.norm(points - fit[:2], axis=1)
        residual = np.abs(distances - np.median(distances[keep]))
        cutoff = max(0.020, float(np.quantile(residual, 0.80)))
        keep = residual <= cutoff
    radius = float(np.median(distances[keep]))
    if radius < 0.5:
        return None
    direction = points[keep] - fit[:2]
    angles = np.sort(np.arctan2(direction[:, 1], direction[:, 0]))
    gaps = np.diff(np.r_[angles, angles[0] + math.tau])
    if gaps.max() > math.pi / 3.0:
        return None
    return (
        2.0 * radius - float(np.median(path.widths[keep])),
        fit[:2] + origin,
        float(np.quantile(residual, 0.90)),
    )


def enclosed(candidate: np.ndarray, outer: Toolpath) -> bool:
    x, y = candidate
    vertices = outer.points
    adjacent = np.roll(vertices, -1, axis=0)
    edges = (vertices[:, 1] > y) != (adjacent[:, 1] > y)
    start, end = vertices[edges], adjacent[edges]
    cut_x = start[:, 0] + (y - start[:, 1]) * (end[:, 0] - start[:, 0]) / (end[:, 1] - start[:, 1])
    return int(np.count_nonzero(cut_x > x)) % 2 == 1


def compensation(pattern: re.Pattern, content: str) -> float | None:
    match = pattern.search(content)
    return float(match[1]) if match else None


def measure(
    content: str,
    diagnostics: MeasurementDiagnostics | None = None,
    default_foot_compensation: float = DEFAULT_FOOT_COMPENSATION_MM,
) -> tuple[Dimensions, str]:
    if diagnostics is None:
        diagnostics = MeasurementDiagnostics()
    paths = sorted(extract_paths(content, diagnostics), key=Toolpath.area, reverse=True)
    notes = ["invalid line width; reused prior usable width"] if diagnostics.width_fallbacks else []
    if not paths:
        return Dimensions(None, None, None), "; ".join([*notes, "no measurable extruded wall"])

    modulated_paths = []
    for path in paths:
        profile, _, _, _ = radial_profile(path)
        spectrum = 2.0 * np.abs(np.fft.rfft(profile - profile.mean())) / len(profile)
        if np.max(spectrum[5:81]) >= 0.06:
            modulated_paths.append(path)
    outer = modulated_paths[0] if modulated_paths else paths[0]

    radial, radii, center, gap = radial_profile(outer)
    teeth, tooth_note = (
        infer_teeth(radial)
        if gap <= math.pi / 3.0
        else (None, "insufficient angular coverage of outer wall")
    )

    prefix, _ = object_lines(content)
    settings = "\n".join(prefix)
    foot_match = compensation(FOOT, settings)
    hole_comp = compensation(HOLE, settings) or 0.0
    if foot_match is not None:
        foot_layers = FOOT_LAYERS.search(settings)
        raft_layers = compensation(RAFT_LAYERS, settings) or 0.0
        use_foot = (foot_layers is None or int(foot_layers[1]) > 0) and not raft_layers
        foot = foot_match if use_foot else 0.0
    else:
        # Raw LLM outputs omit the slicer header; apply the dataset's default
        # first-layer elephant-foot compensation unless overridden via CLI.
        foot = default_foot_compensation
    bore_adjustment = -2.0 * (foot + hole_comp)

    module = recover_module(outer, radii, gap)
    candidates = []
    bore_paths = [path for path in paths if path is not outer] if len(paths) > 1 else paths
    for path in bore_paths:
        fit = round_bore(path)
        if fit is None:
            continue
        if len(paths) == 1 and fit[2] > max(0.07, 0.0125 * fit[0]):
            continue
        sample = path.points[::max(1, len(path.points) // 24)]
        contained = enclosed(fit[1], outer) and sum(
            bool(enclosed(point, outer)) for point in sample
        ) >= 0.75 * len(sample)
        candidates.append((fit, contained))

    if tooth_note:
        notes.append(tooth_note)
    if not outer.is_closed():
        notes.append("outer wall seam is open")

    bore = None
    selected = candidates if len(candidates) <= 1 else [item for item in candidates if item[1]]
    if len(selected) == 1:
        (diameter, bore_center, residual), contained = selected[0]
        if diameter + bore_adjustment > 0:
            bore = diameter + bore_adjustment
            if not contained:
                notes.append("bore candidate fails outer containment; diameter assessed separately")
            if residual > max(0.07, 0.0125 * diameter):
                notes.append("bore is not circular; reported fitted diameter")
            if math.dist(center, bore_center) > 0.20:
                notes.append("bore is off-center; diameter assessed separately")
    if bore is None:
        notes.append("no uniquely identifiable bore")
    return Dimensions(module, teeth, bore), "; ".join(notes)


def expected_dimensions(filename: str) -> Dimensions:
    match = TAG.search(filename)
    if not match:
        raise ValueError("filename has no design triplet")
    module, teeth, bore = match.groups()
    return Dimensions(float(module), int(teeth), float(bore))


def strict_below(error: float | None, tolerance: float) -> bool:
    return error is not None and error < tolerance and not math.isclose(error, tolerance, rel_tol=0.0, abs_tol=1e-12)


def compare(
    measured: Dimensions,
    expected: Dimensions,
    teeth_tolerance: int,
    module_tolerance: float,
    bore_tolerance: float,
):
    teeth_error = None if measured.teeth is None else abs(measured.teeth - expected.teeth)
    module_error = None if measured.module is None else abs(measured.module - expected.module)
    bore_error = None if measured.bore is None else abs(measured.bore - expected.bore)
    checks = {
        "teeth": teeth_error is not None and teeth_error <= teeth_tolerance,
        "module": strict_below(module_error, module_tolerance),
        "bore": strict_below(bore_error, bore_tolerance),
    }
    return checks, {"teeth": teeth_error, "module": module_error, "bore": bore_error}


def evaluate_file(
    file: Path,
    expected: Dimensions,
    teeth_tolerance: int = TEETH_TOLERANCE,
    module_tolerance: float = MODULE_TOLERANCE,
    bore_tolerance: float = BORE_TOLERANCE,
    default_foot_compensation: float = DEFAULT_FOOT_COMPENSATION_MM,
) -> dict:
    content = file.read_text(encoding="utf-8", errors="replace")
    complete = check_completeness(content)
    if not complete:
        return {
            "file": file.name,
            "complete": False,
            "expected": asdict(expected),
            "measured": asdict(Dimensions(None, None, None)),
            "absolute_errors": {"teeth": None, "module": None, "bore": None},
            "checks": {"teeth": False, "module": False, "bore": False},
            "passed": False,
            "note": "incomplete object markers",
            "arc_diagnostics": {"refit_arcs": 0, "chord_arcs": 0},
            "width_fallbacks": 0,
        }

    diagnostics = MeasurementDiagnostics()
    try:
        measured, note = measure(content, diagnostics, default_foot_compensation=default_foot_compensation)
    except (ValueError, OSError, np.linalg.LinAlgError) as error:
        measured, note = Dimensions(None, None, None), str(error)
    checks, errors = compare(measured, expected, teeth_tolerance, module_tolerance, bore_tolerance)
    return {
        "file": file.name,
        "complete": True,
        "expected": asdict(expected),
        "measured": asdict(measured),
        "absolute_errors": errors,
        "checks": checks,
        "passed": all(checks.values()),
        "note": note,
        "arc_diagnostics": {"refit_arcs": diagnostics.refit_arcs, "chord_arcs": diagnostics.chord_arcs},
        "width_fallbacks": diagnostics.width_fallbacks,
    }


def summarize_rows(rows: list[dict], bore_tolerance: float = BORE_TOLERANCE) -> dict:
    total = len(rows)
    complete_rows = [r for r in rows if r["complete"]]
    n_comp = len(complete_rows)

    def ratio(count: int, denom: int) -> float:
        return (count / denom) if denom > 0 else 0.0

    pz_count = sum(1 for r in complete_rows if r["checks"]["teeth"])
    pm_count = sum(1 for r in complete_rows if r["checks"]["module"])
    pd_count = sum(1 for r in complete_rows if r["checks"]["bore"])
    pf_rows = [r for r in complete_rows if r["passed"]]
    pf_count = len(pf_rows)

    dz_vals = [r["absolute_errors"]["teeth"] for r in complete_rows if r["absolute_errors"]["teeth"] is not None]
    dm_vals = [r["absolute_errors"]["module"] for r in complete_rows if r["absolute_errors"]["module"] is not None]
    dd_vals = [r["absolute_errors"]["bore"] for r in complete_rows if r["absolute_errors"]["bore"] is not None]

    exact_teeth_all = sum(1 for r in complete_rows if r["absolute_errors"]["teeth"] == 0)
    exact_teeth_pf = sum(1 for r in pf_rows if r["absolute_errors"]["teeth"] == 0)
    bore_050_pf = sum(1 for r in pf_rows if strict_below(r["absolute_errors"]["bore"], 0.50))
    bore_010_pf = sum(1 for r in pf_rows if strict_below(r["absolute_errors"]["bore"], 0.10))
    concentric_pf = sum(
        1 for r in pf_rows if not any(flag in r["note"] for flag in BORE_DIAGNOSTIC_FLAGS)
    )
    all_clean_pf = sum(1 for r in pf_rows if not r["note"])
    refit_in_pf = sum(1 for r in pf_rows if r["arc_diagnostics"]["refit_arcs"] > 0)

    def quantiles(vals: list[float]) -> dict | None:
        if not vals:
            return None
        return {
            "median": float(np.median(vals)),
            "p75": float(np.quantile(vals, 0.75)),
            "p99": float(np.quantile(vals, 0.99)),
            "max": float(max(vals)),
            "measurable": len(vals),
        }

    return {
        "total_requests": total,
        "complete_count": n_comp,
        "C": ratio(n_comp, total),
        "Pz": ratio(pz_count, n_comp),
        "Pm": ratio(pm_count, n_comp),
        "Pd": ratio(pd_count, n_comp),
        "Pf": ratio(pf_count, n_comp),
        "counts": {
            "complete": n_comp,
            "teeth": pz_count,
            "module": pm_count,
            "bore": pd_count,
            "joint": pf_count,
        },
        "error_quantiles": {
            "teeth": quantiles(dz_vals),
            "module_mm": quantiles(dm_vals),
            "bore_mm": quantiles(dd_vals),
        },
        "exact_tooth_match_pct": 100.0 * ratio(exact_teeth_all, n_comp),
        "sensitivity_Pf": {
            f"baseline_bore_lt_{bore_tolerance:.2f}mm": ratio(pf_count, n_comp),
            "exact_tooth_count": ratio(exact_teeth_pf, n_comp),
            "bore_lt_0.50mm": ratio(bore_050_pf, n_comp),
            "bore_lt_0.10mm": ratio(bore_010_pf, n_comp),
            "concentric_and_regular_bore": ratio(concentric_pf, n_comp),
            "all_geometric_checks_passed": ratio(all_clean_pf, n_comp),
        },
        "arc_refit_rate_in_qualified_pct": 100.0 * ratio(refit_in_pf, pf_count),
    }


def evaluate_directory(
    path: Path,
    teeth_tolerance: int,
    module_tolerance: float,
    bore_tolerance: float,
    default_foot_compensation: float,
    expected_override: Dimensions | None = None,
) -> tuple[list[dict], dict]:
    files = sorted(path.glob("*.gcode")) if path.is_dir() else [path]
    if not files or any(not file.is_file() for file in files):
        raise FileNotFoundError(f"no G-Code files found at {path}")
    rows = []
    for file in files:
        expected = expected_override if expected_override is not None else expected_dimensions(file.name)
        if not all(math.isfinite(value) and value > 0 for value in asdict(expected).values()):
            raise ValueError(f"{file.name}: design parameters must be positive and finite")
        rows.append(
            evaluate_file(
                file,
                expected,
                teeth_tolerance=teeth_tolerance,
                module_tolerance=module_tolerance,
                bore_tolerance=bore_tolerance,
                default_foot_compensation=default_foot_compensation,
            )
        )
    return rows, summarize_rows(rows, bore_tolerance=bore_tolerance)


def print_benchmark_tables(summaries: dict[str, dict], bore_tolerance: float) -> None:
    models = list(summaries.keys())

    print("\n=== Table 2: Structural Completeness and Design-Parameter Qualification ===")
    print(f"{'Model':<18} {'N':>5} {'C':>6} {'Pz':>6} {'Pm':>6} {'Pd':>6} {'Pf':>6}")
    print("-" * 59)
    for name in models:
        s = summaries[name]
        print(
            f"{name:<18} {s['total_requests']:>5d} "
            f"{s['C']:>6.2f} {s['Pz']:>6.2f} {s['Pm']:>6.2f} {s['Pd']:>6.2f} {s['Pf']:>6.2f}"
        )

    print("\n=== Table 3: Parameter Error Distributions and Sensitivity (Complete Outputs) ===")
    header = f"{'Metric':<34}" + "".join(f"{name:>18}" for name in models)
    print(header)
    print("-" * len(header))

    def fmt_q(s: dict, key: str, decimals: int) -> str:
        q = s["error_quantiles"][key]
        if q is None:
            return "N/A"
        return f"{q['median']:.{decimals}f} [{q['p75']:.{decimals}f}]"

    print(f"{'Tooth count error (Med [P75])':<34}" + "".join(f"{fmt_q(summaries[m], 'teeth', 0):>18}" for m in models))
    print(
        f"{'Exact tooth match (%)':<34}"
        + "".join(f"{summaries[m]['exact_tooth_match_pct']:>17.1f}%" for m in models)
    )
    print(
        f"{'Module error mm (Med [P75])':<34}"
        + "".join(f"{fmt_q(summaries[m], 'module_mm', 3):>18}" for m in models)
    )
    print(
        f"{'Bore error mm (Med [P75])':<34}"
        + "".join(f"{fmt_q(summaries[m], 'bore_mm', 3):>18}" for m in models)
    )
    print("-" * len(header))

    sens_labels = [
        (f"baseline_bore_lt_{bore_tolerance:.2f}mm", f"Pf baseline (bore < {bore_tolerance:.2f} mm)"),
        ("exact_tooth_count", "Pf exact tooth count (dz = 0)"),
        ("bore_lt_0.50mm", "Pf bore < 0.50 mm"),
        ("bore_lt_0.10mm", "Pf bore < 0.10 mm"),
        ("concentric_and_regular_bore", "Pf concentric & regular bore"),
        ("all_geometric_checks_passed", "Pf all geometric checks passed"),
    ]
    for key, label in sens_labels:
        print(f"{label:<34}" + "".join(f"{summaries[m]['sensitivity_Pf'][key]:>18.2f}" for m in models))
    print(
        f"{'Arc refit in qualified (%)':<34}"
        + "".join(f"{summaries[m]['arc_refit_rate_in_qualified_pct']:>17.1f}%" for m in models)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Level II/III spur-gear G-Code geometric evaluator.")
    parser.add_argument("path", type=Path, default=DEFAULT_DIRECTORY, nargs="?",
                        help="single G-Code file or directory (used when --benchmark is not set)")
    parser.add_argument("--benchmark", action="store_true",
                        help="evaluate all three models and print paper Table 2 and Table 3")
    parser.add_argument("--qwen1", type=Path, default=DEFAULT_MODEL_DIRS["Qwen1-G-Coder"],
                        help="directory of Qwen1-G-Coder generated G-Code files")
    parser.add_argument("--qwen2", type=Path, default=DEFAULT_MODEL_DIRS["Qwen2-G-Coder"],
                        help="directory of Qwen2-G-Coder generated G-Code files")
    parser.add_argument("--deepseek", type=Path, default=DEFAULT_MODEL_DIRS["DeepSeek-G-Coder"],
                        help="directory of DeepSeek-G-Coder generated G-Code files")
    parser.add_argument("--teeth-tolerance", type=int, default=TEETH_TOLERANCE, metavar="N",
                        help=f"inclusive tooth-count tolerance (default: {TEETH_TOLERANCE})")
    parser.add_argument("--module-tolerance", type=float, default=MODULE_TOLERANCE, metavar="MM",
                        help=f"strict module tolerance in mm (default: {MODULE_TOLERANCE})")
    parser.add_argument("--bore-tolerance", type=float, default=BORE_TOLERANCE, metavar="MM",
                        help=f"strict bore-diameter tolerance in mm (default: {BORE_TOLERANCE})")
    parser.add_argument("--default-foot-compensation", type=float, default=DEFAULT_FOOT_COMPENSATION_MM, metavar="MM",
                        help=f"fallback elephant-foot compensation when slicer header is absent (default: {DEFAULT_FOOT_COMPENSATION_MM})")
    parser.add_argument("--expected", nargs=3, metavar=("MODULE", "TEETH", "BORE"),
                        help="override filename targets for a single G-Code file")
    parser.add_argument("--report", type=Path, help="write detailed JSON evaluation report to this path")
    args = parser.parse_args()

    if args.teeth_tolerance < 0 or not all(
        math.isfinite(v) and v > 0 for v in (args.module_tolerance, args.bore_tolerance)
    ):
        parser.error("tolerances must be positive and finite (teeth tolerance >= 0)")

    if args.benchmark:
        model_dirs = {
            "Qwen1-G-Coder": args.qwen1,
            "Qwen2-G-Coder": args.qwen2,
            "DeepSeek-G-Coder": args.deepseek,
        }
        all_rows = {}
        summaries = {}
        for name, directory in model_dirs.items():
            try:
                rows, summary = evaluate_directory(
                    directory,
                    teeth_tolerance=args.teeth_tolerance,
                    module_tolerance=args.module_tolerance,
                    bore_tolerance=args.bore_tolerance,
                    default_foot_compensation=args.default_foot_compensation,
                )
            except (FileNotFoundError, ValueError) as error:
                parser.error(f"{name}: {error}")
            all_rows[name] = rows
            summaries[name] = summary

        print_benchmark_tables(summaries, bore_tolerance=args.bore_tolerance)
        if any(s["total_requests"] < 294 for s in summaries.values()):
            print(
                "\nNote: One or more model directories contain fewer than 294 files "
                "(e.g., the 5 representative samples bundled in this repository). "
                "To reproduce the full 294-sample test-set results in Tables 2 and 3, "
                "run model_inference_*.py on dataset/test/ and pass the output directories."
            )
        if args.report:
            payload = {
                "config": {
                    "teeth_tolerance": args.teeth_tolerance,
                    "module_tolerance_mm": args.module_tolerance,
                    "bore_tolerance_mm": args.bore_tolerance,
                    "mcad_clearance_mm": MCAD_CLEARANCE,
                    "module_bias_mm": MODULE_BIAS_MM,
                    "default_foot_compensation_mm": args.default_foot_compensation,
                },
                "summaries": summaries,
                "results": all_rows,
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
            print(f"\nSaved JSON report to: {args.report}")
        return 0

    if args.expected and not args.path.is_file():
        parser.error("--expected requires a single G-Code file")
    expected_override = None
    if args.expected:
        module, teeth, bore = args.expected
        expected_override = Dimensions(float(module), int(teeth), float(bore))

    try:
        rows, summary = evaluate_directory(
            args.path,
            teeth_tolerance=args.teeth_tolerance,
            module_tolerance=args.module_tolerance,
            bore_tolerance=args.bore_tolerance,
            default_foot_compensation=args.default_foot_compensation,
            expected_override=expected_override,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    n_total = summary["total_requests"]
    n_comp = summary["complete_count"]
    print(f"Files evaluated : {n_total}")
    print(f"Completeness (C): {n_comp}/{n_total} ({summary['C']:.2f})")
    print(f"Teeth (Pz)      : {summary['counts']['teeth']}/{n_comp} ({summary['Pz']:.2f})")
    print(f"Module (Pm)     : {summary['counts']['module']}/{n_comp} ({summary['Pm']:.2f})")
    print(f"Bore (Pd)       : {summary['counts']['bore']}/{n_comp} ({summary['Pd']:.2f})")
    print(f"Joint (Pf)      : {summary['counts']['joint']}/{n_comp} ({summary['Pf']:.2f})")
    for label, key in (("Module error", "module_mm"), ("Bore error", "bore_mm")):
        q = summary["error_quantiles"][key]
        if q:
            print(f"{label:<16}: median {q['median']:.3f} mm | P75 {q['p75']:.3f} mm | P99 {q['p99']:.3f} mm | max {q['max']:.3f} mm")

    failures = [r for r in rows if not r["passed"]]
    for row in failures[:10]:
        print(f"FAIL {row['file']}: measured={row['measured']} note={row['note']}".rstrip())

    if args.report:
        payload = {
            "config": {
                "teeth_tolerance": args.teeth_tolerance,
                "module_tolerance_mm": args.module_tolerance,
                "bore_tolerance_mm": args.bore_tolerance,
                "mcad_clearance_mm": MCAD_CLEARANCE,
                "module_bias_mm": MODULE_BIAS_MM,
                "default_foot_compensation_mm": args.default_foot_compensation,
            },
            "summary": summary,
            "results": rows,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved JSON report to: {args.report}")
    return int(summary["counts"]["joint"] != n_total)


if __name__ == "__main__":
    raise SystemExit(main())
