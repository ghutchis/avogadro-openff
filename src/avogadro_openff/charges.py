#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-openff/

"""OpenFF partial charges, as one JSON document in and one out.

Avogadro stops a charge script after 10 seconds, so this assigns the charges as
ForceField.get_partial_charges does, without building an Interchange.
"""

import json
import sys

import numpy as np
from openff.toolkit import ForceField
from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper

from .molecule import CHARGE_FORCE_FIELD, make_molecules, short_message


def _molecule_charges(force_field, molecule):
    """Charges in e of one molecule, in its own atom order."""
    # Water and monatomic ions have fixed charges in the force field.
    charges = np.full(molecule.n_atoms, np.nan)
    for parameter in force_field["LibraryCharges"].parameters:
        for match in molecule.chemical_environment_matches(parameter.smirks):
            for atom, charge in zip(match, parameter.charge):
                charges[atom] = charge.m_as("elementary_charge")
    if not np.any(np.isnan(charges)):
        return charges

    molecule.assign_partial_charges(
        force_field["NAGLCharges"].model_file,
        toolkit_registry=NAGLToolkitWrapper(),
    )
    return np.asarray(
        molecule.partial_charges.m_as("elementary_charge"), dtype=float
    )


def partial_charges(mol_cjson):
    """Charges in e, one for each atom in Avogadro's order."""
    total = mol_cjson.get("properties", {}).get("totalCharge")
    topology, order = make_molecules(
        mol_cjson, None if total is None else int(total)
    )

    force_field = ForceField(CHARGE_FORCE_FIELD)
    molecules = list(topology.molecules)
    # The topology index of the first atom of each molecule.
    starts = np.cumsum([0] + [molecule.n_atoms for molecule in molecules])

    charges = np.zeros(len(order))
    # Identical molecules, such as solvent, are only computed once. The atom
    # map goes from the atoms of the first one to those of each copy.
    for first, copies in topology.identical_molecule_groups.items():
        found = _molecule_charges(force_field, molecules[first])
        for index, atom_map in copies:
            for source, target in atom_map.items():
                charges[order[starts[index] + target]] = found[source]

    if not np.all(np.isfinite(charges)):
        raise ValueError("the charge model gave no finite charges")
    return charges.tolist()


def run(reply_out):
    """Answer the request on stdin."""
    try:
        request = json.load(sys.stdin.buffer)
        charges = partial_charges(request["cjson"])
    except Exception as error:  # noqa: BLE001
        # Avogadro takes the exit code as the failure, and shows this only with
        # plugin debugging turned on.
        sys.exit(
            "avogadro-openff: no charges for this molecule: "
            f"{short_message(error)}"
        )
    reply_out.write(json.dumps({"charges": charges}).encode("utf-8"))
    reply_out.flush()
