#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-openff/

"""OpenFF energy models, evaluated with OpenMM, over the binary-v1 protocol.

OpenMM works in nm and returns forces in kJ/mol/nm. Avogadro works in
Angstrom and wants the *gradient* dE/dx in kJ/mol/Angstrom.
"""

import json
import math
import sys

import numpy as np
import openmm
from openff.interchange import Interchange
from openff.toolkit import ForceField
from openmm import unit

from avogadro.energy import EnergyServer

from .molecule import FORCE_FIELDS, log, make_molecules, short_message

_ANGSTROM_PER_NM = 10.0

# "Reference" is double precision and fast enough for small systems; "CPU"
# (single-precision nonbonded) is much faster for large ones.
_MAX_REFERENCE_ATOMS = 1000

# =========================================================================
# The model
# =========================================================================


def make_flexible(system):
    """Replace every constraint of an OpenMM System by harmonic terms.

    Water is constrained even in the "unconstrained" force fields, and
    Avogadro's optimizers can't apply rigid constraints. The force constants of
    the generic bond and angle terms are kept, but their equilibrium values are
    moved to the constrained geometry, so that the minimum is still the water
    model's own.
    """
    constraints = {}
    for index in range(system.getNumConstraints()):
        i, j, distance = system.getConstraintParameters(index)
        constraints[frozenset((i, j))] = distance.value_in_unit(unit.nanometer)
    if not constraints:
        return

    unmatched = set(constraints)
    for force in system.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            for index in range(force.getNumBonds()):
                i, j, _, k = force.getBondParameters(index)
                pair = frozenset((i, j))
                if pair in constraints:
                    force.setBondParameters(index, i, j, constraints[pair], k)
                    unmatched.discard(pair)
        elif isinstance(force, openmm.HarmonicAngleForce):
            for index in range(force.getNumAngles()):
                i, j, k, _, stiffness = force.getAngleParameters(index)
                ends = frozenset((i, k))
                sides = frozenset((i, j)), frozenset((j, k))
                if ends not in constraints:
                    continue
                if not all(side in constraints for side in sides):
                    continue
                a, b = (constraints[side] for side in sides)
                c = constraints[ends]
                theta = math.acos((a * a + b * b - c * c) / (2 * a * b))
                force.setAngleParameters(index, i, j, k, theta, stiffness)
                unmatched.discard(ends)
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} constraints have no matching bond or angle term"
        )

    for index in reversed(range(system.getNumConstraints())):
        system.removeConstraint(index)


class Model:
    """An OpenFF force field, set up for one molecule.

    The charges and parameters are assigned here once, from the bonds, and do
    not depend on the geometry.
    """

    def __init__(self, mol_cjson, force_field_name, charge=0):
        topology, self.order = make_molecules(mol_cjson, charge)
        force_field = ForceField(FORCE_FIELDS[force_field_name])
        interchange = Interchange.from_smirnoff(force_field, topology)
        self.system = interchange.to_openmm_system(
            combine_nonbonded_forces=True, add_constrained_forces=True
        )
        make_flexible(self.system)

        large = len(self.order) > _MAX_REFERENCE_ATOMS
        platform = openmm.Platform.getPlatformByName(
            "CPU" if large else "Reference"
        )
        # A Context needs an integrator, but it is never stepped.
        self.context = openmm.Context(
            self.system, openmm.VerletIntegrator(0.001), platform
        )

    def _state(self, coords, **wanted):
        coords = np.asarray(coords, dtype=float).reshape(-1, 3)
        self.context.setPositions(coords[self.order] / _ANGSTROM_PER_NM)
        return self.context.getState(**wanted)

    def energy(self, coords):
        """Energy in kJ/mol; coords are (atoms, 3) in Angstrom."""
        state = self._state(coords, getEnergy=True)
        energy = state.getPotentialEnergy()
        return float(self._finite(energy.value_in_unit(_ENERGY_UNIT)))

    def energy_and_gradient(self, coords):
        """Energy as above, and dE/dx in kJ/mol/Angstrom."""
        state = self._state(coords, getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy().value_in_unit(_ENERGY_UNIT)
        forces = state.getForces(asNumpy=True).value_in_unit(_FORCE_UNIT)
        gradient = np.empty_like(forces)
        gradient[self.order] = -forces / _ANGSTROM_PER_NM
        return float(self._finite(energy)), self._finite(gradient)

    @staticmethod
    def _finite(values):
        if not np.all(np.isfinite(values)):
            raise ValueError(
                "no finite energy or gradient at this geometry; atoms may be "
                "on top of each other"
            )
        return values


_ENERGY_UNIT = unit.kilojoule_per_mole
_FORCE_UNIT = unit.kilojoule_per_mole / unit.nanometer


# =========================================================================
# The protocol loop
# =========================================================================


def _respond(model, request):
    """Answer one request with exactly one response frame."""
    if request.wants_energy_and_gradient:
        energy, gradient = model.energy_and_gradient(request.coords)
        request.send_energy_and_gradient(energy, gradient)
    elif request.wants_gradient:
        request.send_gradient(model.energy_and_gradient(request.coords)[1])
    else:
        request.send_energy(model.energy(request.coords))


def run(force_field_name, protocol_out):
    """Serve requests, writing response frames to `protocol_out`."""
    # Avogadro sends one compact JSON line, then switches the same pipe to
    # binary frames. Read it from sys.stdin.buffer rather than sys.stdin: the
    # text wrapper reads ahead, and would swallow the first binary frame.
    bootstrap = json.loads(sys.stdin.buffer.readline())
    mol_cjson = bootstrap["cjson"]
    num_atoms = len(mol_cjson["atoms"]["elements"]["number"])

    model, problem = None, ""
    try:
        model = Model(
            mol_cjson,
            force_field_name,
            charge=int(bootstrap.get("charge", 0)),
        )
    except Exception as error:  # noqa: BLE001
        # Say why in the reply to each request. If the process exited instead,
        # Avogadro could only report a model that does not answer.
        problem = (
            f"{force_field_name} cannot set up this molecule: "
            f"{short_message(error)}"
        )
        log(problem)

    # The loop ends when Avogadro closes stdin, which is how the model gets
    # unloaded.
    with EnergyServer(sys.stdin.buffer, protocol_out, num_atoms) as server:
        for request in server.requests():
            if model is None:
                request.send_error(problem)
                continue
            try:
                _respond(model, request)
            except Exception as error:  # noqa: BLE001
                # Report the failure and keep serving.
                request.send_error(short_message(error))
