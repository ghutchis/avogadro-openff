"""Tests of what is specific to OpenFF: units, topologies and error replies."""

import io

import numpy as np
import openmm
import pytest
from openff.interchange import Interchange
from openff.toolkit import ForceField, Molecule
from openmm import unit
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize

from avogadro.energy import FLAG_REQUEST_ENERGY_AND_GRADIENT, read_frame
from avogadro_openff.energy import FORCE_FIELDS, Model

from conftest import coordinates, exchange, run_plugin

NAMES = list(FORCE_FIELDS)

# Ethanol, a zwitterion, a carboxylate, a nitro compound, an amide, and
# aromatic rings (Avogadro sends alternating single and double bonds).
REFERENCE_SMILES = [
    "CCO",
    "[NH3+]CC(=O)[O-]",
    "CC(=O)[O-]",
    "C[N+](=O)[O-]",
    "CC(=O)NC",
    "c1ccc2[nH]ccc2c1",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "Cc1ccc(S(=O)(=O)Nc2ncccn2)cc1",
]


def bootstrap(numbers, coords, bonds, orders, formal=None, charge=0):
    """What Avogadro sends for a molecule."""
    atoms = {
        "elements": {"number": [int(z) for z in numbers]},
        "coords": {"3d": np.ravel(coords).tolist()},
    }
    if formal is not None:
        atoms["formalCharges"] = [int(q) for q in formal]
    return {
        "cjson": {
            "chemicalJson": 1,
            "atoms": atoms,
            "bonds": {
                "connections": {"index": [int(i) for b in bonds for i in b]},
                "order": list(orders),
            },
        },
        "charge": charge,
        "spin": 1,
        "options": {},
        "selectedAtoms": [],
    }


def embed(smiles):
    """An RDKit molecule with explicit hydrogens and a conformer."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
    return mol


def from_rdkit(mol, coords=None):
    """The bootstrap JSON of an RDKit molecule."""
    kekule = Chem.Mol(mol)
    Chem.Kekulize(kekule, clearAromaticFlags=True)
    if coords is None:
        coords = mol.GetConformer().GetPositions()
    return bootstrap(
        [a.GetAtomicNum() for a in mol.GetAtoms()],
        coords,
        [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()],
        [int(b.GetBondTypeAsDouble()) for b in kekule.GetBonds()],
        [a.GetFormalCharge() for a in mol.GetAtoms()],
        Chem.GetFormalCharge(mol),
    )


def from_smiles(smiles):
    return from_rdkit(embed(smiles))


def distort(coords, size=0.05):
    return coords + size * np.sin(np.arange(coords.size)).reshape(-1, 3)


def model_of(molecule, name):
    return Model(molecule["cjson"], name, molecule["charge"])


def reference(mol, coords, name):
    """Energy and gradient straight from the toolkit and OpenMM."""
    molecule = Molecule.from_rdkit(
        mol, allow_undefined_stereo=True, hydrogens_are_explicit=True
    )
    system = Interchange.from_smirnoff(
        ForceField(FORCE_FIELDS[name]), molecule.to_topology()
    ).to_openmm_system(combine_nonbonded_forces=True)
    assert system.getNumConstraints() == 0
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(coords * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.angstrom
    )
    return energy, -forces


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("smiles", REFERENCE_SMILES)
def test_matches_openmm(smiles, name):
    mol = embed(smiles)
    coords = distort(mol.GetConformer().GetPositions())
    energy, gradient = reference(mol, coords, name)

    model = model_of(from_rdkit(mol), name)
    found, found_gradient = model.energy_and_gradient(coords)

    assert found == pytest.approx(energy, abs=1e-6)
    assert found_gradient == pytest.approx(gradient, abs=1e-6)
    assert model.energy(coords) == pytest.approx(energy, abs=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_protocol_matches_openmm(name):
    mol = embed("CC(=O)NC")
    coords = distort(mol.GetConformer().GetPositions())
    energy, gradient = reference(mol, coords, name)

    ((found, found_gradient),) = exchange(
        from_rdkit(mol),
        [(coords, FLAG_REQUEST_ENERGY_AND_GRADIENT)],
        identifier=name,
    )

    assert found == pytest.approx(energy, abs=1e-6)
    assert found_gradient == pytest.approx(gradient, abs=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_gradient_matches_finite_differences(name):
    molecule = from_smiles("CC(=O)NC")
    coords = distort(coordinates(molecule))
    model = model_of(molecule, name)
    gradient = model.energy_and_gradient(coords)[1]

    step = 1.0e-5
    numerical = np.empty_like(gradient)
    for index in range(coords.size):
        moved = coords.copy()
        moved.flat[index] += step
        plus = model.energy(moved)
        moved.flat[index] -= 2 * step
        numerical.flat[index] = (plus - model.energy(moved)) / (2 * step)

    assert gradient == pytest.approx(numerical, rel=1e-5, abs=1e-4)


# O-H and H-H distances of the rigid water model in each force field file.
@pytest.mark.parametrize(
    "name, oh, hh",
    [("Sage", 0.9572, 1.5139), ("Rosemary", 0.978882, 1.598507)],
)
def test_water_is_flexible_around_the_model_geometry(name, oh, hh):
    water = bootstrap(
        [8, 1, 1],
        [[0, 0, 0], [1.1, 0.2, 0], [-0.4, 0.8, 0.1]],
        [(0, 1), (0, 2)],
        [1, 1],
    )
    model = model_of(water, name)
    assert model.system.getNumConstraints() == 0

    def evaluate(flat):
        energy, gradient = model.energy_and_gradient(flat.reshape(-1, 3))
        return energy, gradient.ravel()

    result = minimize(
        evaluate,
        coordinates(water).ravel(),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-6},
    )
    o, h1, h2 = result.x.reshape(-1, 3)
    assert np.linalg.norm(h1 - o) == pytest.approx(oh, abs=1e-5)
    assert np.linalg.norm(h2 - o) == pytest.approx(oh, abs=1e-5)
    assert np.linalg.norm(h2 - h1) == pytest.approx(hh, abs=1e-4)


@pytest.mark.parametrize("name", NAMES)
def test_interleaved_fragments(name):
    water, methanol = embed("O"), embed("CO")
    mol = Chem.CombineMols(water, methanol)
    coords = np.vstack(
        [
            water.GetConformer().GetPositions() + [3.5, 0.5, 0.2],
            methanol.GetConformer().GetPositions(),
        ]
    )
    Chem.SanitizeMol(mol)
    ordered = model_of(from_rdkit(mol, coords), name)
    energy, gradient = ordered.energy_and_gradient(coords)

    # Atom i of the shuffled molecule is atom order[i] of the ordered one.
    order = [3, 0, 5, 1, 4, 6, 2, 7, 8]
    assert len(order) == mol.GetNumAtoms()
    shuffled = from_rdkit(Chem.RenumberAtoms(mol, order), coords[order])
    model = model_of(shuffled, name)
    found, found_gradient = model.energy_and_gradient(coords[order])

    # The fragments really are interleaved.
    assert list(model.order) != list(range(len(order)))
    assert found == pytest.approx(energy, abs=1e-6)
    assert found_gradient == pytest.approx(gradient[order], abs=1e-6)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("smiles", ["CC(=O)[O-]", "C[NH3+]"])
def test_missing_formal_charges_are_filled_in(smiles, name):
    molecule = from_smiles(smiles)
    coords = coordinates(molecule)
    expected = model_of(molecule, name).energy(coords)
    del molecule["cjson"]["atoms"]["formalCharges"]
    assert model_of(molecule, name).energy(coords) == pytest.approx(expected)


@pytest.mark.parametrize("name", NAMES)
def test_bare_ions(name):
    coords = np.array([[0.0, 0, 0], [2.8, 0, 0]])
    salt = bootstrap([11, 17], coords, [], [])
    energy, gradient = model_of(salt, name).energy_and_gradient(coords)
    assert energy < 0
    assert gradient[0] == pytest.approx(-gradient[1])


@pytest.mark.parametrize("charges", [None, [0, 0, 0, 0, 0]])
def test_pentavalent_nitro_is_not_charged_twice(charges):
    """N(=O)=O and the charge-separated form are the same molecule."""
    molecule = from_smiles("C[N+](=O)[O-]")
    atoms = molecule["cjson"]["atoms"]
    coords = coordinates(molecule)
    expected = model_of(molecule, "Sage").energy(coords)

    bonds = molecule["cjson"]["bonds"]
    bonds["order"][:3] = [1, 2, 2]
    atoms.pop("formalCharges")
    if charges:
        atoms["formalCharges"] = charges + [0, 0]
    assert model_of(molecule, "Sage").energy(coords) == pytest.approx(expected)


def test_wrong_total_charge():
    molecule = from_smiles("CC(=O)[O-]")
    molecule["charge"] = 0
    with pytest.raises(ValueError, match="add up to -1.*total charge is 0"):
        model_of(molecule, "Sage")


def test_missing_hydrogen():
    methyl = bootstrap(
        [6, 1, 1, 1],
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [(0, 1), (0, 2), (0, 3)],
        [1, 1, 1],
    )
    with pytest.raises(ValueError, match="C atom 1 .*hydrogens"):
        model_of(methyl, "Sage")


def test_unsupported_bond_order():
    molecule = from_smiles("CCO")
    molecule["cjson"]["bonds"]["order"][0] = 4
    with pytest.raises(ValueError, match="unsupported bond order 4"):
        model_of(molecule, "Sage")


def test_too_many_bonds():
    molecule = from_smiles("CCO")
    molecule["cjson"]["bonds"]["order"][0] = 3
    with pytest.raises(ValueError, match="check the bond orders"):
        model_of(molecule, "Sage")


def test_overlapping_atoms_are_an_error_and_not_nan():
    molecule = from_smiles("CCO")
    coords = coordinates(molecule)
    model = model_of(molecule, "Sage")
    with pytest.raises(ValueError, match="no finite energy"):
        model.energy_and_gradient(np.zeros_like(coords))
    # The model still works afterward.
    assert np.isfinite(model.energy(coords))


def error_replies(molecule, count, identifier):
    """The error messages in the replies to `count` requests, and stderr."""
    requests = [(coordinates(molecule), 0)] * count
    process = run_plugin(molecule, requests, identifier)
    stream = io.BytesIO(process.stdout)
    frames = [read_frame(stream) for _ in requests]
    assert not stream.read()
    assert all(frame.flags & 0x8000 for frame in frames)
    return (
        [frame.payload.decode("utf-8") for frame in frames],
        process.stderr.decode("utf-8", "replace"),
    )


def test_a_failed_setup_is_reported_for_every_request():
    molecule = from_smiles("CCO")
    molecule["charge"] = 1
    messages, _ = error_replies(molecule, 3, "Sage")
    assert len(set(messages)) == 1
    assert messages[0].startswith("Sage cannot set up this molecule")
    assert "total charge is 1" in messages[0]


def test_long_toolkit_errors_are_shortened():
    """There are no parameters for O=O, which the toolkit says at length."""
    oxygen = bootstrap([8, 8], [[0, 0, 0], [1.2, 0, 0]], [(0, 1)], [2])
    (message,), stderr = error_replies(oxygen, 1, "Rosemary")
    assert message == (
        "Rosemary cannot set up this molecule: it has no bond parameters "
        "for O-O"
    )
    assert "Topology indices" in stderr


def test_capped_peptide_with_rosemary():
    mol = embed("CC(=O)N[C@@H](C)C(=O)NC")
    coords = distort(mol.GetConformer().GetPositions())
    energy, gradient = reference(mol, coords, "Rosemary")
    found = model_of(from_rdkit(mol), "Rosemary").energy_and_gradient(coords)
    assert found[0] == pytest.approx(energy, abs=1e-6)
    assert found[1] == pytest.approx(gradient, abs=1e-6)


def test_zwitterionic_peptide_with_rosemary():
    molecule = from_smiles(
        "[NH3+][C@@H](CC(=O)[O-])C(=O)N[C@@H](CCCC[NH3+])C(=O)"
        "N[C@@H](Cc1ccc(O)cc1)C(=O)[O-]"
    )
    coords = coordinates(molecule)
    expected = model_of(molecule, "Rosemary").energy(coords)
    # Avogadro may have no formal charges for the termini and side chains.
    del molecule["cjson"]["atoms"]["formalCharges"]
    model = model_of(molecule, "Rosemary")
    assert model.energy(coords) == pytest.approx(expected)
    assert np.all(np.isfinite(model.energy_and_gradient(coords)[1]))


@pytest.mark.parametrize("name", NAMES)
def test_large_systems_use_the_cpu_platform(name, monkeypatch):
    molecule = from_smiles("CC(=O)NC")
    coords = distort(coordinates(molecule))
    exact = model_of(molecule, name)
    monkeypatch.setattr("avogadro_openff.energy._MAX_REFERENCE_ATOMS", 5)
    fast = model_of(molecule, name)

    assert exact.context.getPlatform().getName() == "Reference"
    assert fast.context.getPlatform().getName() == "CPU"
    energy, gradient = exact.energy_and_gradient(coords)
    found, found_gradient = fast.energy_and_gradient(coords)
    # The CPU platform is single precision for nonbonded terms.
    assert found == pytest.approx(energy, rel=1e-4, abs=1e-2)
    assert found_gradient == pytest.approx(gradient, rel=1e-4, abs=1e-1)
