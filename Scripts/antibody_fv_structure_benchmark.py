#!/usr/bin/env python3
"""Antibody Fv/CDR/framework structural benchmark.

Calculates backbone RMSD (after framework-based superposition) and TM-score
for CDRs, framework regions, and the Fv structure of antibody prediction
methods against native reference complexes.
"""
import argparse
import importlib.metadata
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE_DIR_NAME = "influA_ab_str"
DEFAULT_MODEL_DIRS = ["influA_ab_igfold", "influA_ab_ABB2", "influA_ab_AF3"]

CDR_REGIONS = ("CDR1", "CDR2", "CDR3", "CDR_ALL")
REGIONS = ("HCDR1", "HCDR2", "HCDR3", "LCDR1", "LCDR2", "LCDR3")
BACKBONE = ("N", "CA", "C", "O")

AF3_MODEL_RE = re.compile(r"seed[-_](\d+)[_-]sample[-_](\d+)", re.I)

TM_COLUMNS = (
    "TM_auto_ref_norm",
    "TM_auto_model_norm",
    "TM_auto_RMSD",
    "TM_imgt_ref_norm",
    "TM_imgt_model_norm",
    "TM_imgt_RMSD",
)


def check_dependencies():
    """Fail at startup instead of dropping every result on an old tmtools."""
    from Bio.PDB import PDBParser, MMCIFParser  # noqa: F401
    from abnumber import Chain  # noqa: F401
    from tmtools import tm_align  # noqa: F401

    versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "biopython", "abnumber", "tmtools")
    }
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", versions["tmtools"])
    if not match or tuple(map(int, match.groups())) < (0, 3, 0):
        raise RuntimeError("Fixed IMGT alignment requires tmtools >= 0.3.0.")
    return versions


def imgt_region(number):
    for start, end, region in (
        (1, 26, "FR1"),
        (27, 38, "CDR1"),
        (39, 55, "FR2"),
        (56, 65, "CDR2"),
        (66, 104, "FR3"),
        (105, 117, "CDR3"),
        (118, 128, "FR4"),
    ):
        if start <= number <= end:
            return region
    return None


def imgt_sort_key(key):
    """IMGT positions 33, 61 and 112 have reverse insertion ordering.
    Example: 111, 111A, 111B, 112B, 112A, 112, 113.
    Integer encoding also handles multi-letter insertions like AbNumber.
    """
    chain, residue = key.split(":", 1) if ":" in key else ("H", key)
    match = re.fullmatch(r"(\d+)([A-Z]*)", residue)
    if not match:
        raise ValueError(f"Invalid IMGT key: {key}")
    number, insertion = int(match[1]), match[2]
    insertion_order = 0
    for letter in insertion:
        insertion_order = 256 * insertion_order + ord(letter)
    if number in (33, 61, 112):
        insertion_order = -insertion_order
    return {"H": 0, "L": 1}.get(chain, 9), number, insertion_order


def load_structure_model(structure_file, structure_id="structure"):
    """Read PDB or mmCIF/CIF and return the first model."""
    from Bio.PDB import PDBParser, MMCIFParser

    structure_file = Path(structure_file)
    suffix = structure_file.suffix.lower()
    if suffix == ".pdb":
        parser = PDBParser(QUIET=True)
    elif suffix in {".cif", ".mmcif"}:
        parser = MMCIFParser(QUIET=True)
    else:
        raise ValueError(
            f"Unsupported structure format: {structure_file}. "
            "Use .pdb, .cif or .mmcif."
        )
    structure = parser.get_structure(structure_id, str(structure_file))
    return next(structure.get_models())


def read_structure_chain(structure_file, chain_id):
    """Keep recognized residues without CA in the sequence used for numbering."""
    from Bio.PDB.Polypeptide import is_aa
    from Bio.Data.PDBData import protein_letters_3to1_extended

    structure_file = Path(structure_file)
    model = load_structure_model(structure_file, structure_file.stem)
    if chain_id not in model:
        raise ValueError(
            f"{structure_file.name}: chain {chain_id!r} absent; "
            f"available={list(model.child_dict)}"
        )
    conversion = dict(protein_letters_3to1_extended)
    conversion.update({"MSE": "M", "SEC": "C", "PYL": "K", "UNK": "X"})
    residues = []
    for residue in model[chain_id]:
        name = residue.resname.strip().upper()
        if not is_aa(residue, standard=False) and name not in conversion:
            continue
        aa = conversion.get(name, "X")
        if aa == "X":
            warnings.warn(f"{structure_file.name}:{chain_id}:{residue.id}: unknown amino acid")
        _, number, insertion = residue.id
        coordinate = None
        if "CA" in residue:
            coordinate = np.asarray(residue["CA"].coord, dtype=float)
            if not np.isfinite(coordinate).all():
                raise ValueError(f"Non-finite CA coordinate: {residue.id}")
        atoms = {}
        for atom in residue:
            if str(atom.element).strip().upper() in ("H", "D"):
                continue
            xyz = np.asarray(atom.coord, dtype=float)
            if not np.isfinite(xyz).all():
                raise ValueError(f"Non-finite atom coordinate: {residue.id}:{atom.name}")
            atoms[atom.name.strip()] = xyz
        residues.append({
            "aa": aa,
            "pdb_residue": f"{number}{insertion.strip()}",
            "coord": coordinate,
            "atoms": atoms,
            "resname": name,
            "pdb_id": residue.id,
        })
    if not residues:
        raise ValueError(f"No amino-acid residues in {structure_file.name}:{chain_id}")
    return residues


# Backward-compatible name used for native PDB references elsewhere in the script.
def read_pdb_chain(pdb_file, chain_id):
    return read_structure_chain(pdb_file, chain_id)


def number_chain_imgt(pdb_residues, expected_chain=None, use_anarcii=False):
    from abnumber import Chain as AbChain

    sequence = "".join(item["aa"] for item in pdb_residues)
    kwargs = {"scheme": "imgt", "cdr_definition": "imgt"}
    if use_anarcii:
        kwargs["use_anarcii"] = True
    antibody = AbChain(sequence, **kwargs)
    actual_chain = "H" if antibody.chain_type == "H" else "L"
    if expected_chain is not None and actual_chain != expected_chain:
        raise ValueError(
            f"Expected {expected_chain} chain but AbNumber identified {antibody.chain_type}"
        )
    numbered = list(antibody)
    variable_sequence = "".join(aa for _, aa in numbered)
    if not variable_sequence:
        raise ValueError("AbNumber returned an empty variable domain")
    # Numbering was obtained from this exact sequence. Do not introduce an
    # unrelated local alignment, mismatches, or silently unmapped end residues.
    start = sequence.find(variable_sequence)
    if start < 0 or sequence.find(variable_sequence, start + 1) >= 0:
        raise ValueError("Numbered variable domain is not a unique exact substring of the PDB sequence")
    result = {}
    for index, (position, aa) in enumerate(numbered):
        number = int(position.number)
        insertion = str(position.letter).strip()
        region = imgt_region(number)
        if region is None:
            raise ValueError(f"Unexpected antibody IMGT position outside 1-128: {position}")
        key = f"{number}{insertion}"
        if key in result:
            raise ValueError(f"Duplicate IMGT position: {position}")
        original = pdb_residues[start + index]
        if original["aa"] != aa:
            raise ValueError(f"Amino-acid mismatch while mapping {position}")
        result[key] = {
            **original,
            "imgt_key": key,
            "imgt_position": str(position),
            "imgt_number": number,
            "imgt_insertion": insertion,
            "region": region,
        }
    ordered = sorted(result, key=imgt_sort_key)
    if list(result) != ordered:
        raise ValueError("IMGT ordering disagrees with AbNumber; inspect numbering version")
    return result


def region_matches(region, requested):
    if requested == "VARIABLE":
        return True
    if requested == "FRAMEWORK":
        return region.startswith("FR")
    if requested == "CDR_ALL":
        return region.startswith("CDR")
    return region == requested


def get_region_entries(chain_map, region, chain_prefix=None, require_ca=True):
    entries = []
    for key, info in chain_map.items():
        if not region_matches(info["region"], region):
            continue
        if require_ca and info["coord"] is None:
            continue
        entries.append({**info, "comparison_key": f"{chain_prefix}:{key}" if chain_prefix else key})
    return sorted(entries, key=lambda item: imgt_sort_key(item["comparison_key"]))


def combine_fv_entries(heavy_map, light_map, region):
    return get_region_entries(heavy_map, region, "H") + get_region_entries(light_map, region, "L")


def entries_to_tm_input(entries):
    coords = np.asarray([item["coord"] for item in entries], dtype=float).reshape((-1, 3))
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite coordinates in TM-align input")
    return np.ascontiguousarray(coords), "".join(item["aa"] for item in entries)


def entry_dictionary(entries):
    result = {item["comparison_key"]: item for item in entries}
    if len(result) != len(entries):
        raise ValueError("Duplicate comparison positions")
    return result


def build_imgt_alignment(reference_entries, model_entries):
    reference, model = entry_dictionary(reference_entries), entry_dictionary(model_entries)
    keys = sorted(reference.keys() | model.keys(), key=imgt_sort_key)
    alignment = [
        "".join(reference[key]["aa"] if key in reference else "-" for key in keys),
        "".join(model[key]["aa"] if key in model else "-" for key in keys),
    ]
    for aligned, entries in zip(alignment, (reference_entries, model_entries)):
        if aligned.replace("-", "") != "".join(item["aa"] for item in entries):
            raise ValueError("IMGT alignment order does not match coordinate order")
    return alignment


def correspondence_statistics(reference_entries, model_entries):
    reference, model = entry_dictionary(reference_entries), entry_dictionary(model_entries)
    common = reference.keys() & model.keys()
    n_ref, n_model, n_common = len(reference), len(model), len(common)
    identity = float(np.mean([reference[key]["aa"] == model[key]["aa"] for key in common])) if common else np.nan
    flags = []
    if not common:
        flags.append("no_common_CA")
    if n_common < n_ref:
        flags.append("reference_CA_unmatched")
    if n_common < n_model:
        flags.append("model_CA_unmatched")
    if common and identity < 1:
        flags.append("sequence_mismatch")
    return {
        "N_reference": n_ref,
        "N_model": n_model,
        "N_common_IMGT": n_common,
        "Reference_coverage": n_common / n_ref if n_ref else np.nan,
        "Model_coverage": n_common / n_model if n_model else np.nan,
        "Sequence_identity_common": identity,
        "Correspondence_QC": ";".join(flags) or "ok",
    }


def calculate_tmalign(reference_entries, model_entries, tm_function=None):
    """Preserve automatic results even if a fixed alignment cannot be scored."""
    metrics = {column: np.nan for column in TM_COLUMNS}
    metrics.update(correspondence_statistics(reference_entries, model_entries))
    if min(len(reference_entries), len(model_entries)) < 3:
        metrics.update(TM_auto_status="too_few_CA", TM_imgt_status="too_few_CA")
        return metrics
    if tm_function is None:
        from tmtools import tm_align
        tm_function = tm_align
    ref_coords, ref_seq = entries_to_tm_input(reference_entries)
    model_coords, model_seq = entries_to_tm_input(model_entries)
    for mode in ("auto", "imgt"):
        if mode == "imgt" and metrics["N_common_IMGT"] < 3:
            metrics[f"TM_{mode}_status"] = "too_few_common_IMGT"
            continue
        try:
            kwargs = {"alignment": build_imgt_alignment(reference_entries, model_entries)} if mode == "imgt" else {}
            result = tm_function(ref_coords, model_coords, ref_seq, model_seq, **kwargs)
            values = (float(result.tm_norm_chain1), float(result.tm_norm_chain2), float(result.rmsd))
            if not all(np.isfinite(value) for value in values):
                raise ValueError("Non-finite TM-align result")
            metrics[f"TM_{mode}_ref_norm"], metrics[f"TM_{mode}_model_norm"], metrics[f"TM_{mode}_RMSD"] = values
            metrics[f"TM_{mode}_status"] = "ok"
        except Exception as exc:
            metrics[f"TM_{mode}_status"] = f"error: {type(exc).__name__}: {exc}"
    return metrics


def kabsch_transform(mobile, reference):
    """Row-vector convention: mobile @ rotation + translation."""
    mobile, reference = np.asarray(mobile, dtype=float), np.asarray(reference, dtype=float)
    if mobile.shape != reference.shape or mobile.ndim != 2 or mobile.shape[1] != 3 or len(mobile) < 3:
        raise ValueError("At least three matched 3D points are required")
    if not np.isfinite(mobile).all() or not np.isfinite(reference).all():
        raise ValueError("Non-finite coordinates in framework fit")
    p, q = mobile - mobile.mean(axis=0), reference - reference.mean(axis=0)
    covariance = p.T @ q
    if np.linalg.matrix_rank(covariance) < 2:
        raise ValueError("Degenerate framework fit: points are collinear or coincident")
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = -1.0 if np.linalg.det(u @ vt) < 0 else 1.0
    rotation = u @ correction @ vt
    translation = reference.mean(axis=0) - mobile.mean(axis=0) @ rotation
    return rotation, translation


def parse_reference_filename(pdb_file):
    match = re.fullmatch(r"(.+)_([A-Za-z0-9])([A-Za-z0-9])", pdb_file.stem)
    if not match or match[2] == match[3]:
        raise ValueError(f"Expected ID_HL.pdb with two different chain IDs: {pdb_file.name}")
    return match.groups()


def pdb_files(directory):
    """Native references remain PDB-only because their filenames encode chain IDs."""
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdb"
    )


def canonical_prediction_case_id(case):
    """Map a PDB-style name such as 8txp_HL to reference case 8txp."""
    text = str(case).strip()
    match = re.fullmatch(r"([0-9][A-Za-z0-9]{3})[_-]HL", text, flags=re.I)
    return match[1] if match else text


def curated_model_stems(case_folder):
    """Accepted structure stems inside one curated case directory."""
    case = str(case_folder).strip()
    canonical = canonical_prediction_case_id(case)
    names = {case, canonical}
    if re.fullmatch(r"[0-9][A-Za-z0-9]{3}", canonical):
        names.add(canonical + "_HL")
    return {name.casefold() for name in names | {name + "_model" for name in names}}


def structure_files(directory):
    """Return ONLY supported benchmark model files. Two layouts are accepted:
    1) Flat prediction directory: METHOD/<case>.<pdb/cif/mmcif> (also <case>_HL.*)
    2) Curated nested layout: METHOD/<case>/<case>_model.<ext>
    Seed/sample subdirectories are deliberately NOT searched.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    supported = {".pdb", ".cif", ".mmcif"}
    files = []
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in supported:
            files.append(path)
    for case_dir in sorted(path for path in directory.iterdir() if path.is_dir()):
        case = case_dir.name.strip()
        if not case:
            continue
        accepted_stems = curated_model_stems(case)
        existing = sorted(
            path for path in case_dir.iterdir()
            if path.is_file() and path.suffix.lower() in supported
            and path.stem.casefold() in accepted_stems
        )
        if len(existing) > 1:
            raise ValueError(
                f"Multiple curated model files found for case {case!r}: "
                + ", ".join(str(path) for path in existing)
            )
        if existing:
            files.append(existing[0])
    return sorted(files)


def infer_model_case_id(path, model_root):
    """Infer case ID from one of the supported benchmark layouts."""
    path = Path(path)
    model_root = Path(model_root)
    try:
        relative = path.relative_to(model_root)
    except ValueError:
        relative = path
    if len(relative.parts) == 2:
        parent_case = path.parent.name.strip()
        if path.stem.casefold() not in curated_model_stems(parent_case):
            raise ValueError(
                f"Nested prediction must be named "
                f"{parent_case}_model.<pdb/cif/mmcif> or a matching case/_HL variant: {path}"
            )
        return canonical_prediction_case_id(parent_case)
    if len(relative.parts) == 1:
        stem = path.stem.strip()
        if not stem:
            raise ValueError(f"Cannot infer case ID from {path}")
        stem = re.sub(r"(?i)(?:[_-]model)$", "", stem).strip()
        if not stem:
            raise ValueError(f"Cannot infer case ID from {path}")
        return canonical_prediction_case_id(stem)
    raise ValueError(
        f"Unsupported prediction path depth: {path}. "
        "Expected METHOD/<case>.<ext> or METHOD/<case>/<case>_model.<ext>."
    )


def build_model_lookup(directory):
    """Build one benchmark model per case."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    lookup = {}
    for path in structure_files(directory):
        case = infer_model_case_id(path, directory)
        key = case.casefold()
        if key in lookup:
            raise ValueError(
                f"Ambiguous benchmark prediction for case {case!r}: "
                f"{lookup[key]} and {path}. Keep one curated benchmark model per case."
            )
        lookup[key] = path
    if not lookup:
        raise ValueError(
            f"No benchmark model structures found in {directory}. "
            "Expected flat <case> or <case>_HL PDB/CIF/mmCIF files, or "
            "matching files inside a <case> or <case>_HL directory."
        )
    return lookup


def find_af3_model_file(summary_path):
    """Find the structure file belonging to the same AF3 seed/sample result."""
    summary_path = Path(summary_path)
    parent = summary_path.parent
    text = str(summary_path)
    token_match = AF3_MODEL_RE.search(text)
    token = token_match.group(0) if token_match else None
    direct = [
        parent / "model.cif",
        parent / "model.mmcif",
        parent / "model.pdb",
    ]
    if token:
        direct += [
            parent / f"{token}_model.cif",
            parent / f"{token}_model.mmcif",
            parent / f"{token}_model.pdb",
        ]
    stem = summary_path.name
    replacements = [
        ("_summary_confidences.json", "_model.cif"),
        ("_summary_confidences.json", "_model.mmcif"),
        ("_summary_confidences.json", "_model.pdb"),
        ("summary_confidences.json", "model.cif"),
        ("summary_confidences.json", "model.mmcif"),
        ("summary_confidences.json", "model.pdb"),
    ]
    for old, new in replacements:
        if stem.endswith(old):
            direct.append(parent / (stem[:-len(old)] + new))
    for candidate in direct:
        if candidate.is_file():
            return candidate
    structures = sorted(
        p for p in parent.iterdir()
        if p.is_file() and p.suffix.lower() in {".cif", ".mmcif", ".pdb"}
    )
    if token:
        token_hits = [p for p in structures if token.casefold() in p.name.casefold()]
        if len(token_hits) == 1:
            return token_hits[0]
    return structures[0] if len(structures) == 1 else None


def is_multiseed_af3_directory(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return False
    for path in directory.rglob("*summary_confidences.json"):
        if AF3_MODEL_RE.search(str(path)):
            return True
    return False


def infer_af3_case_from_path(summary_path, af3_root):
    """Infer PDB/case ID: <root>/<PDB>.json_output/<PDB>/seed-*_sample-*/..."""
    summary_path = Path(summary_path)
    af3_root = Path(af3_root)
    for parent in summary_path.parents:
        if parent.name.lower().endswith((".json_output", "_json_output")):
            return re.sub(r"(?i)(?:\.json_output|_json_output)$", "", parent.name).strip()
        if parent == af3_root:
            break
    rel = summary_path.relative_to(af3_root)
    if len(rel.parts) > 1:
        return re.sub(r"(?i)(?:\.json_output|_json_output)$", "", rel.parts[0]).strip()
    raise ValueError(f"Cannot infer AF3 case/PDB ID from {summary_path}")


def build_multiseed_af3_lookup(directory, required_seed_count=5, expected_cases=None):
    """Build AF3 benchmark lookup from multi-seed raw outputs.

    Per PDB ID, one final structure is selected by MAXIMUM native ranking_score
    across all seed/sample candidates. Only the structure file is used here;
    no AF3 confidence metrics are part of this benchmark.
    """
    directory = Path(directory).expanduser().resolve()
    rows = []
    for summary_path in sorted(directory.rglob("*summary_confidences.json")):
        match = AF3_MODEL_RE.search(str(summary_path))
        if not match:
            continue
        seed, sample = map(int, match.groups())
        case = infer_af3_case_from_path(summary_path, directory)
        if expected_cases is not None:
            expected_keys = {str(value).casefold() for value in expected_cases}
            if case.casefold() not in expected_keys:
                continue
        js = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        model_file = find_af3_model_file(summary_path)
        rows.append({
            "Case": case,
            "Seed": seed,
            "Sample": sample,
            "ranking_score": pd.to_numeric(js.get("ranking_score"), errors="coerce"),
            "Model_file": str(model_file) if model_file else "",
            "Summary_confidence_file": str(summary_path),
        })
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        raise ValueError(f"No multi-seed AF3 summary_confidences.json files found in {directory}")
    selected_rows = []
    lookup = {}
    for case, group in candidates.groupby("Case", sort=True):
        n_seeds = int(group.Seed.nunique())
        if n_seeds != required_seed_count:
            raise ValueError(
                f"AF3 case {case!r} has {n_seeds} unique seeds; "
                f"expected exactly {required_seed_count}."
            )
        usable = group[np.isfinite(pd.to_numeric(group.ranking_score, errors="coerce"))].copy()
        if usable.empty:
            raise ValueError(f"AF3 case {case!r} has no finite ranking_score.")
        winner = usable.sort_values(
            ["ranking_score", "Seed", "Sample"], ascending=[False, True, True], kind="stable"
        ).iloc[0]
        if not str(winner.Model_file):
            raise FileNotFoundError(
                f"Selected AF3 model has no structure file: {case}, "
                f"seed={int(winner.Seed)}, sample={int(winner.Sample)}"
            )
        model_path = Path(winner.Model_file)
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        lookup[case.casefold()] = model_path
        selected_rows.append({
            "Case": case,
            "N_seeds": n_seeds,
            "N_candidates": int(len(group)),
            "Selected_seed": int(winner.Seed),
            "Selected_sample": int(winner.Sample),
            "ranking_score": float(winner.ranking_score),
            "Model_file": winner.Model_file,
            "Summary_confidence_file": winner.Summary_confidence_file,
        })
    selected = pd.DataFrame(selected_rows)
    return lookup, selected, candidates


def resolve_model_directories(root, model_arguments):
    """Resolve relative/absolute method directories while keeping concise method IDs."""
    root = Path(root)
    arguments = model_arguments or [
        name for name in DEFAULT_MODEL_DIRS if (root / name).is_dir()
    ]
    resolved = []
    seen = set()
    for item in arguments:
        raw = Path(item).expanduser()
        path = raw if raw.is_absolute() else root / raw
        path = path.resolve()
        label = path.name
        if label in seen:
            raise ValueError(f"Duplicate method label {label!r}; model directory basenames must be unique.")
        seen.add(label)
        resolved.append((label, path))
    if not resolved:
        raise ValueError("Provide at least one prediction directory with --models")
    return resolved


def detect_antibody_chains(model_file, preferred_heavy="H", preferred_light="L", use_anarcii=False):
    """Return actual model chain IDs for semantic H and L."""
    model = load_structure_model(model_file, "model_chain_scan")
    available = list(model.child_dict)
    if (
        preferred_heavy in model
        and preferred_light in model
        and preferred_heavy != preferred_light
    ):
        return {"H": preferred_heavy, "L": preferred_light}, "preferred_chain_ids"
    classified = {"H": [], "L": []}
    errors = []
    for chain_id in available:
        try:
            raw = read_structure_chain(model_file, chain_id)
            numbered = number_chain_imgt(raw, expected_chain=None, use_anarcii=use_anarcii)
            if not numbered:
                continue
            from abnumber import Chain as AbChain
            sequence = "".join(item["aa"] for item in raw)
            kwargs = {"scheme": "imgt", "cdr_definition": "imgt"}
            if use_anarcii:
                kwargs["use_anarcii"] = True
            ab = AbChain(sequence, **kwargs)
            semantic = "H" if ab.chain_type == "H" else "L"
            classified[semantic].append(chain_id)
        except Exception as exc:
            errors.append(f"{chain_id}:{type(exc).__name__}")
    if len(classified["H"]) != 1 or len(classified["L"]) != 1:
        raise ValueError(
            f"Could not uniquely identify antibody H/L chains in {Path(model_file).name}; "
            f"available={available}, heavy_candidates={classified['H']}, "
            f"light_candidates={classified['L']}, screening_errors={errors}"
        )
    return {"H": classified["H"][0], "L": classified["L"][0]}, "auto_abnumber"


def build_definition_rows(case_id, pdb_file, semantic_chain, actual_chain, chain_map):
    rows = []
    for region in ("FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"):
        entries = get_region_entries(chain_map, region, require_ca=False)
        if not entries:
            continue
        rows.append({
            "Case": case_id,
            "Reference_file": pdb_file.name,
            "Semantic_chain": semantic_chain,
            "Actual_PDB_chain": actual_chain,
            "Region": region,
            "N_residues": len(entries),
            "N_CA": sum(item["coord"] is not None for item in entries),
            "IMGT_start": entries[0]["imgt_position"],
            "IMGT_end": entries[-1]["imgt_position"],
            "PDB_start": entries[0]["pdb_residue"],
            "PDB_end": entries[-1]["pdb_residue"],
            "Sequence": "".join(item["aa"] for item in entries),
            "IMGT_positions": ";".join(item["imgt_position"] for item in entries),
            "PDB_positions": ";".join(item["pdb_residue"] for item in entries),
        })
    return rows


def save_summary(frame, groups, scores, path):
    if frame.empty:
        pd.DataFrame(columns=[*groups, "Metric", "N", "Mean", "SD", "Median"]).to_csv(path, index=False)
        return
    long = frame.melt(id_vars=groups, value_vars=scores, var_name="Metric", value_name="Value")
    summary = (
        long.groupby([*groups, "Metric"], dropna=False)["Value"]
        .agg(N="count", Mean="mean", SD="std", Median="median")
        .reset_index()
    )
    summary.to_csv(path, index=False)


def prefixed_maps(maps):
    return {f"{chain}:{key}": value for chain, mapping in maps.items() for key, value in mapping.items()}


def select_keys(mapping, region):
    return {key for key, value in mapping.items() if region_matches(value["region"], region)}


def complete_backbone(value):
    return all(atom in value.get("atoms", {}) for atom in BACKBONE)


def paired_backbone(reference, model, ref_keys, model_keys=None):
    model_keys = set(model) if model_keys is None else set(model_keys)
    common = sorted(set(ref_keys) & model_keys & reference.keys() & model.keys(), key=imgt_sort_key)
    keys = [key for key in common if complete_backbone(reference[key]) and complete_backbone(model[key])]
    ref = np.asarray(
        [reference[key]["atoms"][atom] for key in keys for atom in BACKBONE], dtype=float
    ).reshape((-1, 3))
    mod = np.asarray(
        [model[key]["atoms"][atom] for key in keys for atom in BACKBONE], dtype=float
    ).reshape((-1, 3))
    identity = np.mean([reference[key]["aa"] == model[key]["aa"] for key in keys]) if keys else np.nan
    return ref, mod, keys, float(identity)


def backbone_fit(reference, model, region="FRAMEWORK"):
    ref_keys, model_keys = select_keys(reference, region), select_keys(model, region)
    ref, mod, keys, identity = paired_backbone(reference, model, ref_keys, model_keys)
    result = {
        "transform": None,
        "status": "too_few_framework_residues",
        "N_reference": len(ref_keys),
        "N_model": len(model_keys),
        "N_matched": len(keys),
        "reference_coverage": len(keys) / len(ref_keys) if ref_keys else np.nan,
        "model_coverage": len(keys) / len(model_keys) if model_keys else np.nan,
        "identity": identity,
        "RMSD_A": np.nan,
    }
    if len(keys) >= 3:
        try:
            r, t = kabsch_transform(mod, ref)
            result.update(
                transform=(r, t),
                status="ok",
                RMSD_A=float(np.sqrt(np.mean(np.sum((mod @ r + t - ref) ** 2, axis=1)))),
            )
        except ValueError as exc:
            result["status"] = str(exc)
    return result


def acceptable_fit(fit, min_coverage):
    return (
        fit["status"] == "ok"
        and fit["reference_coverage"] >= min_coverage
        and fit["model_coverage"] >= min_coverage
        and fit["identity"] == 1.0
    )


def score_backbone(reference, model, ref_keys, model_keys, fit, min_coverage, fit_min_coverage):
    ref, mod, keys, identity = paired_backbone(reference, model, ref_keys, model_keys)
    coverage = len(keys) / len(ref_keys) if ref_keys else np.nan
    model_coverage = len(keys) / len(model_keys) if model_keys else np.nan
    result = {
        "RMSD_A": np.nan,
        "N_reference_residues": len(ref_keys),
        "N_model_residues": len(model_keys),
        "N_matched_residues": len(keys),
        "N_atoms": len(ref),
        "Reference_coverage": coverage,
        "Model_coverage": model_coverage,
        "Sequence_identity": identity,
        "Eligible": False,
        "Status": "no_common_complete_backbone",
    }
    per_residue = []
    if not keys:
        return result, per_residue
    if fit["transform"] is None:
        result["Status"] = "framework_fit_failed"
        return result, per_residue
    r, t = fit["transform"]
    sq = np.sum((mod @ r + t - ref) ** 2, axis=1)
    result["RMSD_A"] = float(np.sqrt(np.mean(sq)))
    for i, key in enumerate(keys):
        per_residue.append({
            "Position": key,
            "AA_reference": reference[key]["aa"],
            "AA_model": model[key]["aa"],
            "BB_RMSD_A": float(np.sqrt(np.mean(sq[4 * i:4 * i + 4]))),
        })
    flags = []
    if min(coverage, model_coverage) < min_coverage:
        flags.append("low_region_coverage")
    if identity != 1.0:
        flags.append("sequence_mismatch")
    if not acceptable_fit(fit, fit_min_coverage):
        flags.append("framework_QC_failed")
    result.update(Eligible=not flags, Status=";".join(flags) or "ok")
    return result, per_residue


def export_aligned_model(model_file, output_file, transform):
    from Bio.PDB import PDBIO

    model = load_structure_model(model_file, "model")
    r, t = transform
    for chain in model:
        for residue in chain.get_unpacked_list():
            for atom in residue.get_unpacked_list():
                atom.set_coord(np.asarray(atom.coord, dtype=float) @ r + t)
    writer = PDBIO()
    writer.set_structure(model)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    writer.save(str(output_file))


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def read_cases(root, manifest_path=None):
    if manifest_path:
        frame = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        required = {"Case", "Reference_file", "Heavy_chain", "Light_chain"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Case manifest requires {sorted(required)}")
        cases = frame.to_dict("records")
    else:
        cases = []
        for path in pdb_files(root / REFERENCE_DIR_NAME):
            case, heavy, light = parse_reference_filename(path)
            cases.append({"Case": case, "Reference_file": str(path), "Heavy_chain": heavy, "Light_chain": light})
    seen = set()
    for case in cases:
        key = case["Case"].strip()
        if not key or key.lower() in seen:
            raise ValueError(f"Empty or duplicate Case: {key!r}; use a manifest with unique IDs")
        seen.add(key.lower())
        case["Case"] = key
        path = Path(case["Reference_file"])
        case["Reference_file"] = path if path.is_absolute() else root / path
        if not case["Reference_file"].is_file():
            raise FileNotFoundError(case["Reference_file"])
        for name in ("Heavy_chain", "Light_chain"):
            if len(case[name]) != 1:
                raise ValueError(f"{name} must be one PDB chain character")
        if case["Heavy_chain"] == case["Light_chain"]:
            raise ValueError("Heavy/light chain IDs must differ")
    return cases


def analyze_review(args):
    versions = check_dependencies()
    root = Path(args.root).resolve()
    out = Path(args.output).resolve() if args.output else root / "fv_structure_benchmark_results"
    out.mkdir(parents=True, exist_ok=True)

    cases = read_cases(root, args.case_manifest)
    if not cases:
        raise ValueError("No reference cases found")

    method_directories = resolve_model_directories(root, args.models)
    methods = [label for label, _ in method_directories]

    lookup = {}
    af3_selection_tables = []
    af3_candidate_tables = []
    for label, path in method_directories:
        if is_multiseed_af3_directory(path):
            selected_lookup, selected_table, candidate_table = build_multiseed_af3_lookup(
                path,
                required_seed_count=args.af3_required_seeds,
                expected_cases=[item["Case"] for item in cases],
            )
            lookup[label] = selected_lookup
            selected_table = selected_table.copy()
            selected_table.insert(0, "Method", label)
            af3_selection_tables.append(selected_table)
            candidate_table = candidate_table.copy()
            candidate_table.insert(0, "Method", label)
            af3_candidate_tables.append(candidate_table)
        else:
            lookup[label] = build_model_lookup(path)
    model_directory_map = {label: str(path) for label, path in method_directories}

    summary, backbone_rows, residue_rows, tm_rows, qc_rows, errors, definition_rows = [], [], [], [], [], [], []

    def error(case, method, stage, exc):
        errors.append({"Case": case, "Method": method, "Stage": stage, "Error": str(exc)})
        print(f"[{case} / {method} / {stage}] {exc}")

    for case_info in cases:
        case, reference_file = case_info["Case"], case_info["Reference_file"]
        ref_maps, ref_raw_counts = {}, {}
        for chain, column in (("H", "Heavy_chain"), ("L", "Light_chain")):
            try:
                raw_reference = read_pdb_chain(reference_file, case_info[column])
                ref_raw_counts[chain] = len(raw_reference)
                ref_maps[chain] = number_chain_imgt(raw_reference, chain, args.use_anarcii)
                definition_rows.extend(
                    build_definition_rows(case, reference_file, chain, case_info[column], ref_maps[chain])
                )
            except Exception as exc:
                error(case, "REFERENCE", f"number_{chain}", exc)

        for method in methods:
            model_file = lookup[method].get(case.lower())
            base = {
                "Case": case,
                "Method": method,
                "Reference_file": str(reference_file),
                "Model_file": str(model_file) if model_file else "",
            }
            if model_file is None:
                error(case, method, "input", "prediction_missing")
                summary.append({**base, "Input_status": "prediction_missing"})
                continue

            mod_maps, fits = {}, {}
            try:
                actual_chains, chain_detection = detect_antibody_chains(
                    model_file, args.model_heavy_chain, args.model_light_chain, args.use_anarcii,
                )
                base["Model_heavy_chain"] = actual_chains["H"]
                base["Model_light_chain"] = actual_chains["L"]
                base["Model_chain_detection"] = chain_detection
            except Exception as exc:
                error(case, method, "model_chain_detection", exc)
                summary.append({**base, "Input_status": "antibody_chain_detection_failed"})
                continue

            for chain in ("H", "L"):
                actual = actual_chains[chain]
                if chain not in ref_maps:
                    continue
                try:
                    raw = read_structure_chain(model_file, actual)
                    mod_maps[chain] = number_chain_imgt(raw, chain, args.use_anarcii)
                    fits[chain] = backbone_fit(ref_maps[chain], mod_maps[chain])
                    ref_entries = get_region_entries(ref_maps[chain], "VARIABLE", chain, require_ca=False)
                    mod_entries = get_region_entries(mod_maps[chain], "VARIABLE", chain, require_ca=False)
                    qc = correspondence_statistics(ref_entries, mod_entries)
                    qc_rows.append({
                        **base, "Chain": chain, **qc,
                        "N_model_coordinate_residues": len(raw),
                        "N_reference_coordinate_residues": ref_raw_counts[chain],
                        "Coordinate_chain_lengths_match": ref_raw_counts[chain] == len(raw),
                        "N_model_numbered_variable": len(mod_maps[chain]),
                        **{"Framework_" + key: value for key, value in fits[chain].items() if key != "transform"},
                    })
                    base[chain + "_Framework_BB_RMSD_A"] = fits[chain]["RMSD_A"]
                    for region in CDR_REGIONS:
                        values, per = score_backbone(
                            ref_maps[chain], mod_maps[chain],
                            select_keys(ref_maps[chain], region),
                            select_keys(mod_maps[chain], region),
                            fits[chain], args.min_coverage, args.min_framework_coverage,
                        )
                        name = chain + region + "_BB_RMSD_A"
                        base[name], base[name + "_eligible"] = values["RMSD_A"], values["Eligible"]
                        backbone_rows.append({
                            "Case": case, "Method": method,
                            "Region": chain + region,
                            "Fit_basis": chain + "_framework",
                            **values,
                        })
                        if region != "CDR_ALL":
                            residue_rows.extend(
                                {"Case": case, "Method": method, "Region": chain + region, **p}
                                for p in per
                            )
                except Exception as exc:
                    error(case, method, f"chain_{chain}", exc)

            base["Input_status"] = "ok" if len(mod_maps) == 2 else "one_or_both_chains_unavailable"

            if len(mod_maps) == 2:
                reference, model = prefixed_maps(ref_maps), prefixed_maps(mod_maps)
                fit_fv = backbone_fit(reference, model)
                base["Fv_Framework_BB_RMSD_A"] = fit_fv["RMSD_A"]
                values, _ = score_backbone(
                    reference, model,
                    select_keys(reference, "CDR_ALL"), select_keys(model, "CDR_ALL"),
                    fit_fv, args.min_coverage, args.min_framework_coverage,
                )
                base["Fv_AllCDR_BB_RMSD_A"], base["Fv_AllCDR_BB_RMSD_A_eligible"] = values["RMSD_A"], values["Eligible"]
                backbone_rows.append({"Case": case, "Method": method, "Region": "Fv_AllCDR", "Fit_basis": "Fv_framework", **values})

                if args.export_aligned and fit_fv["transform"] is not None:
                    try:
                        export_aligned_model(
                            model_file,
                            out / "aligned_models" / safe_name(method) / (safe_name(case) + ".pdb"),
                            fit_fv["transform"],
                        )
                    except Exception as exc:
                        error(case, method, "aligned_export", exc)

            # TM-align targets, including each CDR.
            targets = []
            for chain in mod_maps:
                for region in ("VARIABLE", "FRAMEWORK", *CDR_REGIONS):
                    targets.append((
                        "V" + chain, region,
                        get_region_entries(ref_maps[chain], region, chain),
                        get_region_entries(mod_maps[chain], region, chain),
                    ))
            if len(mod_maps) == 2:
                for region in ("VARIABLE", "FRAMEWORK", "CDR_ALL"):
                    targets.append((
                        "Fv", region,
                        combine_fv_entries(ref_maps["H"], ref_maps["L"], region),
                        combine_fv_entries(mod_maps["H"], mod_maps["L"], region),
                    ))
            for unit, region, ref_entries, mod_entries in targets:
                try:
                    values = calculate_tmalign(ref_entries, mod_entries)
                    values["TM_eligible"] = (
                        values["TM_imgt_status"] == "ok"
                        and values["Reference_coverage"] >= args.min_coverage
                        and values["Model_coverage"] >= args.min_coverage
                        and values["Sequence_identity_common"] == 1
                    )
                    tm_rows.append({"Case": case, "Method": method, "Structural_unit": unit, "Region": region, **values})
                    if unit == "Fv" and region == "VARIABLE":
                        base["Global_TM_imgt_ref_norm"] = values["TM_imgt_ref_norm"]
                        base["Global_TM_imgt_ref_norm_eligible"] = values["TM_eligible"]
                    # Dedicated local TM-score endpoints: HCDR3 = VH CDR3; All-CDR = all six CDRs combined.
                    if unit == "VH" and region == "CDR3":
                        base["HCDR3_TM_imgt_ref_norm"] = values["TM_imgt_ref_norm"]
                        base["HCDR3_TM_imgt_ref_norm_eligible"] = values["TM_eligible"]
                    if unit == "Fv" and region == "CDR_ALL":
                        base["Fv_AllCDR_TM_imgt_ref_norm"] = values["TM_imgt_ref_norm"]
                        base["Fv_AllCDR_TM_imgt_ref_norm_eligible"] = values["TM_eligible"]
                    for mode in ("auto", "imgt"):
                        if values[f"TM_{mode}_status"] != "ok":
                            error(case, method, f"TM_{unit}_{region}_{mode}", values[f"TM_{mode}_status"])
                except Exception as exc:
                    error(case, method, f"TM_{unit}_{region}", exc)
            summary.append(base)

    frame = pd.DataFrame(summary)
    primary = [
        "HCDR3_BB_RMSD_A",
        "Fv_AllCDR_BB_RMSD_A",
        "Fv_Framework_BB_RMSD_A",
        "H_Framework_BB_RMSD_A",
        "L_Framework_BB_RMSD_A",
        "Global_TM_imgt_ref_norm",
    ]
    for metric in primary + [r + "_BB_RMSD_A" for r in REGIONS]:
        if metric not in frame:
            frame[metric] = np.nan
            frame[metric + "_eligible"] = False

    tables = {
        "case_metrics.csv": frame,
        "backbone_metrics.csv": pd.DataFrame(backbone_rows, columns=[
            "Case", "Method", "Region", "Fit_basis", "RMSD_A",
            "N_reference_residues", "N_model_residues", "N_matched_residues", "N_atoms",
            "Reference_coverage", "Model_coverage", "Sequence_identity", "Eligible", "Status",
        ]),
        "per_residue_backbone.csv": pd.DataFrame(residue_rows, columns=[
            "Case", "Method", "Region", "Position", "AA_reference", "AA_model", "BB_RMSD_A",
        ]),
        "TM_align_results.csv": pd.DataFrame(tm_rows) if tm_rows else pd.DataFrame(
            columns=["Case", "Method", "Structural_unit", "Region", *TM_COLUMNS, "TM_eligible"]
        ),
        "chain_QC.csv": pd.DataFrame(qc_rows),
        "IMGT_CDR_FR_definition.csv": pd.DataFrame(definition_rows),
        "errors.csv": pd.DataFrame(errors, columns=["Case", "Method", "Stage", "Error"]),
        "AF3_best_model_selection.csv": (
            pd.concat(af3_selection_tables, ignore_index=True) if af3_selection_tables else pd.DataFrame()
        ),
        "AF3_all_multiseed_candidates.csv": (
            pd.concat(af3_candidate_tables, ignore_index=True) if af3_candidate_tables else pd.DataFrame()
        ),
    }
    for filename, table in tables.items():
        table.to_csv(out / filename, index=False)

    save_summary(frame, ["Method"], primary + [r + "_BB_RMSD_A" for r in REGIONS], out / "summary_statistics.csv")

    (out / "run_metadata.json").write_text(json.dumps({
        "versions": versions,
        "arguments": vars(args),
        "backbone_atoms": BACKBONE,
        "model_directories": model_directory_map,
        "numbering_limit": "observed coordinate sequence only; no reconstruction of completely absent residues",
        "AF3_model_selection": (
            "for any detected multi-seed AF3 model directory, require exactly "
            f"{args.af3_required_seeds} unique seeds per PDB ID and select the "
            "single structure with the highest native ranking_score across all "
            "seed/sample candidates"
        ),
        "schema_version": 1,
    }, indent=2, default=str), encoding="utf-8")

    print(f"Saved analysis: {out}")
    if not backbone_rows:
        raise RuntimeError("No backbone comparisons could be calculated; see errors.csv")
    return out


def parse_review_args():
    parser = argparse.ArgumentParser(
        description="Antibody Fv/CDR/framework structural benchmark: backbone RMSD and TM-score"
    )
    parser.add_argument("root", help="Root containing reference and prediction directories")
    parser.add_argument(
        "--models", nargs="+",
        help="Prediction directories. Defaults to existing influA_ab_igfold, influA_ab_ABB2 and "
             "influA_ab_AF3 folders under ROOT. Flat Case.pdb/.cif/.mmcif, Case_HL.* and matching "
             "curated case subdirectories are supported; raw AF3 multi-seed directories select one "
             "global ranking-score winner per PDB ID.",
    )
    parser.add_argument("--case-manifest", help="CSV: Case,Reference_file,Heavy_chain,Light_chain")
    parser.add_argument("--model-heavy-chain", default="H")
    parser.add_argument("--model-light-chain", default="L")
    parser.add_argument("--af3-required-seeds", type=int, default=5, help="Required unique seeds per AF3 PDB ID (default: 5).")
    parser.add_argument("--min-coverage", type=float, default=.90, help="Region coverage needed for eligible metrics; raw metrics always retained")
    parser.add_argument("--min-framework-coverage", type=float, default=.90)
    parser.add_argument("--output", help="Output directory; defaults to ROOT/fv_structure_benchmark_results")
    parser.add_argument("--use-anarcii", action="store_true")
    parser.add_argument("--export-aligned", action="store_true", help="Also export model PDBs at the Fv framework pose for case inspection")
    args = parser.parse_args()
    if args.af3_required_seeds < 1:
        parser.error("--af3-required-seeds must be positive")
    if len(args.model_heavy_chain) != 1 or len(args.model_light_chain) != 1 or args.model_heavy_chain == args.model_light_chain:
        parser.error("Prediction H/L chain IDs must be distinct single characters")
    if not (0 < args.min_coverage <= 1 and 0 < args.min_framework_coverage <= 1):
        parser.error("Coverage thresholds must be in (0, 1]")
    return args


if __name__ == "__main__":
    args = parse_review_args()
    analyze_review(args)
