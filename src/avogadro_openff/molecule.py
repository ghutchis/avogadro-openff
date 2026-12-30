#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-openff/

"""From Avogadro's molecule to OpenFF, and what both kinds of model share.

Charge scripts have little time, so this must not import openff.interchange
or use OpenMM (the toolkit itself only loads openmm.unit).
"""

import re
import sys
import traceback

import numpy as np
from openff.toolkit import Molecule, Topology
from rdkit import Chem

# The only place the force field files are named. Rosemary is a release
# candidate: change it to the final 3.0.0 file when that is released (and the
# descriptions in pyproject.toml and README.md).
FORCE_FIELDS = {
    "Sage": "openff_unconstrained-2.3.0.offxml",
    "Rosemary": "openff_unconstrained-3.0.0-rc1.offxml",
}

# Sage and Rosemary give the same charges, except for water, which gets the
# TIP3P charges of Sage.
CHARGE_FORCE_FIELD = FORCE_FIELDS["Sage"]

_BOND_TYPES = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
}

# Longest error message sent to Avogadro.
_MAX_MESSAGE = 300


def log(message):
    print(f"avogadro-openff: {message}", file=sys.stderr, flush=True)


def short_message(error):
    """An exception as one line, short enough to show to a user.

    Toolkit messages can run to many lines; the full text goes to stderr.
    """
    name = type(error).__name__
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    text = " ".join(lines)
    if len(lines) <= 1 and len(text) <= _MAX_MESSAGE:
        return text or name
    log("".join(traceback.format_exception(error)))

    # OpenFF lists every term without parameters, by its own atom numbers.
    # Name the elements of the first one instead.
    unassigned = re.fullmatch(r"Unassigned(\w+)Error", name)
    term = next((line for line in lines if "names and elements" in line), "")
    elements = re.findall(r"([A-Z][a-z]?)\)", term)
    if unassigned and elements:
        kind = {"ProperTorsion": "torsion", "ImproperTorsion": "torsion"}
        word = kind.get(unassigned[1], unassigned[1].lower())
        return f"it has no {word} parameters for {'-'.join(elements)}"

    if len(text) > _MAX_MESSAGE:
        text = text[:_MAX_MESSAGE].rstrip() + "..."
    return f"{name}: {text}"


# =========================================================================
# From Avogadro's molecule to an OpenFF topology
# =========================================================================


def _implied_charge(number, degree, order_sum):
    """Formal charge of a closed-shell ion implied by the drawn bonds, or 0."""
    if number == 7 and order_sum == 4:
        return 1
    if number in (8, 16) and order_sum == 1:
        return -1
    if degree == 0 and number in (9, 17, 35, 53):
        return -1
    if degree == 0 and number in (3, 11, 19, 37, 55):
        return 1
    return 0


def _rdkit_molecule(mol_cjson, charge):
    """Sanitized RDKit molecule, with atoms in Avogadro's order.

    Raises ValueError if the bonds and charges are not a closed-shell Lewis
    structure with the requested total charge. With charge=None, the formal
    charges are accepted whatever they add up to.
    """
    atoms = mol_cjson["atoms"]
    numbers = [int(z) for z in atoms["elements"]["number"]]
    bond_data = mol_cjson.get("bonds", {})
    index = bond_data.get("connections", {}).get("index", [])
    bonds = list(zip(index[0::2], index[1::2]))
    orders = bond_data.get("order", [1] * len(bonds))

    mol = Chem.RWMol()
    for number in numbers:
        atom = Chem.Atom(number)
        # Every hydrogen is explicit, so an open valence is a radical.
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)

    degrees = [0] * len(numbers)
    order_sums = [0] * len(numbers)
    for (begin, end), order in zip(bonds, orders):
        if order not in _BOND_TYPES:
            raise ValueError(
                f"unsupported bond order {order}: use single, double or "
                "triple bonds"
            )
        mol.AddBond(int(begin), int(end), _BOND_TYPES[order])
        for i in (int(begin), int(end)):
            degrees[i] += 1
            order_sums[i] += int(order)

    formal = atoms.get("formalCharges") or [0] * len(numbers)
    total = 0
    for i, atom in enumerate(mol.GetAtoms()):
        # A charge that is already set is never changed.
        value = int(formal[i]) or _implied_charge(
            numbers[i], degrees[i], order_sums[i]
        )
        atom.SetFormalCharge(value)
        total += value
    if charge is not None and total != charge:
        raise ValueError(
            f"the formal charges add up to {total}, but the total charge is "
            f"{charge}; check the bond orders and formal charges"
        )

    try:
        Chem.SanitizeMol(mol)
    except ValueError as error:
        raise ValueError(
            f"{error}; check the bond orders and formal charges"
        ) from error

    for atom in mol.GetAtoms():
        if atom.GetNumRadicalElectrons():
            raise ValueError(
                f"{atom.GetSymbol()} atom {atom.GetIdx() + 1} has unpaired "
                "electrons; bond orders or hydrogens are probably missing"
            )
    return mol.GetMol()


def make_molecules(mol_cjson, charge=0):
    """OpenFF Topology of a bootstrap CJSON, and its atom order.

    The topology lists one fragment after another, but their atoms may be
    interleaved in Avogadro. order[i] is the Avogadro index of topology atom i.
    """
    mapping = []
    fragments = Chem.GetMolFrags(
        _rdkit_molecule(mol_cjson, charge),
        asMols=True,
        sanitizeFrags=False,
        fragsMolAtomMapping=mapping,
    )
    molecules = [
        Molecule.from_rdkit(
            fragment,
            allow_undefined_stereo=True,
            hydrogens_are_explicit=True,
        )
        for fragment in fragments
    ]
    order = np.array([i for fragment in mapping for i in fragment], dtype=int)
    return Topology.from_molecules(molecules), order
