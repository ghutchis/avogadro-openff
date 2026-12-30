"""Tests of the partial charges, with the same request Avogadro sends."""

import json
import subprocess
import sys

import numpy as np
import openmm
import pytest
from openff.toolkit import Molecule
from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper
from openmm import unit
from rdkit import Chem

from avogadro_openff.charges import partial_charges
from avogadro_openff.energy import Model

from conftest import NOISY_LAUNCH
from test_openff import bootstrap, embed, from_rdkit, from_smiles

LAUNCH = [sys.executable, "-c", "from avogadro_openff import main; main()"]


def ask(molecule, launch=LAUNCH):
    """Run the charge model on a bootstrap JSON of the energy model."""
    molecule["cjson"]["properties"] = {
        "totalCharge": molecule["charge"],
        "totalSpinMultiplicity": 1,
    }
    return subprocess.run(
        [*launch, "openff_charges", "--charges", "--lang", "en_US"],
        input=json.dumps({"cjson": molecule["cjson"]}).encode(),
        capture_output=True,
        timeout=300,
    )


def charges(molecule, launch=LAUNCH):
    process = ask(molecule, launch)
    assert process.returncode == 0, process.stderr.decode()
    return np.array(json.loads(process.stdout)["charges"])


def nagl(mol):
    """NAGL charges straight from the toolkit, for an RDKit molecule."""
    molecule = Molecule.from_rdkit(mol, hydrogens_are_explicit=True)
    molecule.assign_partial_charges(
        "openff-gnn-am1bcc-1.0.0.pt", toolkit_registry=NAGLToolkitWrapper()
    )
    return molecule.partial_charges.m_as("elementary_charge")


@pytest.mark.parametrize("smiles", ["CC(=O)NC", "CC(=O)[O-]"])
def test_matches_nagl_through_the_entry_point(smiles):
    molecule = Molecule.from_smiles(smiles)
    molecule.assign_partial_charges(
        "openff-gnn-am1bcc-1.0.0.pt", toolkit_registry=NAGLToolkitWrapper()
    )
    expected = molecule.partial_charges.m_as("elementary_charge")
    rdkit = molecule.to_rdkit()
    coords = np.zeros((molecule.n_atoms, 3))
    request = from_rdkit(rdkit, coords)

    found = charges(request)
    assert found == pytest.approx(expected, abs=1e-8)
    assert found.sum() == pytest.approx(request["charge"], abs=1e-6)


def test_water_has_the_tip3p_charges():
    water = from_smiles("O")
    found = partial_charges(water["cjson"])
    assert found == pytest.approx([-0.834, 0.417, 0.417])


def test_interleaved_and_repeated_fragments():
    """Copies of a molecule may list their atoms in different orders."""
    methanol, amide = embed("CO"), embed("CC(=O)NC")
    reversed_methanol = Chem.RenumberAtoms(
        methanol, list(range(methanol.GetNumAtoms()))[::-1]
    )
    mol = methanol
    for other in (amide, reversed_methanol, amide):
        mol = Chem.CombineMols(mol, other)
    expected = np.concatenate(
        [nagl(m) for m in (methanol, amide, reversed_methanol, amide)]
    )
    Chem.SanitizeMol(mol)

    order = np.random.default_rng(1).permutation(mol.GetNumAtoms())
    shuffled = Chem.RenumberAtoms(mol, [int(i) for i in order])
    coords = np.zeros((len(order), 3))
    found = partial_charges(from_rdkit(shuffled, coords)["cjson"])

    assert found == pytest.approx(expected[order], abs=1e-6)


def test_bare_ions():
    salt = bootstrap([17, 11], np.zeros((2, 3)), [], [])
    assert partial_charges(salt["cjson"]) == pytest.approx([-1, 1])


def test_without_a_total_charge():
    acetate = from_smiles("CC(=O)[O-]")
    del acetate["cjson"]["atoms"]["formalCharges"]
    assert sum(partial_charges(acetate["cjson"])) == pytest.approx(-1)


@pytest.mark.parametrize("smiles", ["CC(=O)NC", "C[NH3+].CC(=O)[O-]", "O"])
def test_same_charges_as_the_sage_energy_model(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    coords = np.zeros((mol.GetNumAtoms(), 3))
    request = from_rdkit(mol, coords)
    model = Model(request["cjson"], "Sage", request["charge"])
    (nonbonded,) = [
        f for f in model.system.getForces()
        if isinstance(f, openmm.NonbondedForce)
    ]
    expected = np.empty(len(model.order))
    for index, atom in enumerate(model.order):
        charge = nonbonded.getParticleParameters(index)[0]
        expected[atom] = charge.value_in_unit(unit.elementary_charge)

    found = partial_charges(request["cjson"])
    assert found == pytest.approx(expected, abs=1e-8)


def test_other_output_does_not_reach_the_reply(water):
    water["charge"] = 0
    assert len(charges(water, NOISY_LAUNCH)) == 3


def test_failure_has_an_exit_code_and_no_reply():
    molecule = from_smiles("CCO")
    molecule["charge"] = 2
    process = ask(molecule)
    assert process.returncode != 0
    assert not process.stdout
    assert b"no charges for this molecule" in process.stderr
    assert b"total charge is 2" in process.stderr


def test_charges_do_not_load_interchange():
    """Charge scripts have little time, so they load only what they use."""
    code = (
        "import sys\n"
        "from avogadro_openff.charges import partial_charges\n"
        "methanol = {'atoms': {'elements': {'number': [6, 8, 1, 1, 1, 1]}},\n"
        "    'bonds': {'connections': {'index':\n"
        "        [0, 1, 0, 2, 0, 3, 0, 4, 1, 5]}, 'order': [1] * 5}}\n"
        "partial_charges(methanol)\n"
        "print([m for m in ('openff.interchange', 'openmm.app')\n"
        "       if m in sys.modules])\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, timeout=300
    )
    assert process.returncode == 0, process.stderr.decode()
    assert process.stdout.decode().strip().splitlines()[-1] == "[]"
