# avogadro-openff

[Open Force Field](https://openforcefield.org/) (OpenFF) energy models and
partial charges for Avogadro 2, evaluated with [OpenMM](https://openmm.org/).

| Name in Avogadro | Kind | What it is |
| --- | --- | --- |
| Sage | Energy | OpenFF Sage 2.3.0, for drug-like organic molecules |
| Rosemary | Energy | OpenFF Rosemary 3.0.0-rc1, for proteins and organic molecules |
| OpenFF (`openff_charges`) | Partial charges | AM1-BCC charges predicted by the OpenFF NAGL graph neural network |

**Rosemary is a release candidate.** Its energies may change with the final
3.0.0 release.

The energy models appear in Avogadro's force field list, and the charges
wherever Avogadro lets you choose partial charges. All are offered for molecules
and ions made of H, Li, C, N, O, F, Na, P, S, Cl, K, Br, Rb, I, Xe and Cs.

## What to know

- **Draw the whole molecule.** All hydrogens, the bond orders (single, double or
  triple) and the formal charges must be right. The formal charges must add up
  to the total charge.
- **Some ionic charges are filled in** for an atom that has no formal charge:
  +1 for a nitrogen with four bonds (counting a double bond as two), -1 for an
  oxygen or sulfur with one single bond, -1 for a lone F, Cl, Br or I, and +1
  for a lone Li, Na, K, Rb or Cs. Nothing else is guessed.
- **Charges do not change with the geometry.** They come from NAGL (and from
  fixed values for water and single-atom ions), using only the bonds. An energy
  model assigns them once, when Avogadro starts it.
- **After changing bonds or charges, select the force field again** so that the
  molecule is set up anew.
- **Water is flexible here**, although the published water models are rigid,
  because Avogadro's optimizers cannot apply constraints. Its minimum is the
  geometry of the water model: TIP3P in Sage, OPC3 in Rosemary.
- **Water charges** from `openff_charges` are the TIP3P values of Sage
  (O -0.834, H 0.417). For all other molecules, Sage and Rosemary use the same
  charges.
- **Not for metal complexes, radicals or periodic systems.** Li, Na, K, Rb and
  Cs are supported only as separate ions.
- **Some small molecules have no parameters**, for example H2, O2 and the
  diatomic halogens. You will get an error instead of an energy.
- **Energies can only be compared** between geometries of the same molecule with
  the same force field.
- **Starting takes a few seconds**, and longer for large molecules (about 8
  seconds more for 2000 atoms). Avogadro 2.1 may give up before a large model
  is ready.

## Citing

See the [OpenFF force fields page](https://openforcefield.org/force-fields/force-fields/)
for what to cite for each force field.

## Installing

In Avogadro: **Extensions → Plugin Manager → Install from directory**, and
choose this folder. The setup step tries each model once. The force fields and
the charge model come with the conda packages.

## Development

```bash
pixi install
pixi run setup
pixi run test
```

- `src/avogadro_openff/molecule.py` names the force field files and turns
  Avogadro's molecule into an OpenFF topology.
- `src/avogadro_openff/energy.py` answers energy requests, in kJ/mol and
  kJ/mol/Å.
- `src/avogadro_openff/charges.py` computes the partial charges. Avogadro stops
  a charge script after 10 seconds, so it does not build an Interchange.
- `src/avogadro_openff/_stdio.py` keeps other output away from stdout, which
  carries only the replies to Avogadro.

The tests compare energies and gradients with OpenFF and OpenMM used directly,
and the gradient with finite differences. The charges are compared with NAGL
and with those of the Sage energy model.

With the plugin installed, this checks the energy models in the real
application:

```bash
python scripts/check_in_avogadro.py --app /path/to/Avogadro2.app
```

## Updating the force fields

The force field files are named only in `FORCE_FIELDS`, in
`src/avogadro_openff/molecule.py`. When the final Rosemary 3.0.0 is released:

1. Change its file name there, and raise the `openff-forcefields` floor in
   `pyproject.toml` if a newer package is needed.
2. Update the descriptions in `pyproject.toml` and this README.
3. Check `support.elements` against the new file, and the water geometry in
   `tests/test_openff.py`.

## Suggestions

Please file suggestions and bugs at
<https://github.com/ghutchis/avogadro-openff/issues>.
