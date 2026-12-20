"""CIF input validation and structure loading."""
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser

MAX_CIF_BYTES = 2_000_000
MAX_SITES = 2_000


def load_structure(file) -> Structure:
    """Parse exactly one periodic structure; retain the supplied conventional cell."""
    raw = file if isinstance(file, (bytes, str)) else file.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if not raw or len(raw) > MAX_CIF_BYTES:
        raise ValueError("CIF must be non-empty and at most 2 MB.")
    parser = CifParser.from_str(raw.decode("utf-8-sig"))
    structures = parser.parse_structures(primitive=False, on_error="raise")
    if len(structures) != 1:
        raise ValueError("Provide a CIF containing exactly one structure.")
    structure = structures[0]
    if not 0 < len(structure) <= MAX_SITES:
        raise ValueError(f"Structure must contain 1–{MAX_SITES} sites.")
    if structure.volume <= 0:
        raise ValueError("Invalid unit-cell volume.")
    return structure
