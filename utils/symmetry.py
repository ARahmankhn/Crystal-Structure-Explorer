"""Symmetry inferred from the parsed geometry, not merely the CIF header."""
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def get_space_group(structure, symprec=0.01):
    analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
    return {
        "symbol": analyzer.get_space_group_symbol(),
        "number": analyzer.get_space_group_number(),
        "crystal_system": analyzer.get_crystal_system(),
        "point_group": analyzer.get_point_group_symbol(),
        "symprec_A": symprec,
    }
