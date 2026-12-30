"""Protocol tests for the energy models in avogadro-openff."""

import numpy as np
import pytest

from avogadro.energy import (
    FLAG_REQUEST_ENERGY_AND_GRADIENT,
    FLAG_REQUEST_GRADIENT,
)

from conftest import NOISY_LAUNCH, coordinates, exchange

BOTH = pytest.mark.parametrize("identifier", ["Sage", "Rosemary"])


@BOTH
def test_energy_request_returns_a_finite_number(water, identifier):
    coords = coordinates(water)
    (energy,) = exchange(water, [(coords, 0)], identifier)

    assert isinstance(energy, float)
    assert np.isfinite(energy)


@BOTH
def test_stray_stdout_output_does_not_corrupt_the_protocol(
    water, identifier
):
    # exchange() decodes frames strictly, so this fails if any of the noise
    # reaches the protocol stream, before, between or after the frames.
    coords = coordinates(water)
    (energy,) = exchange(
        water, [(coords, 0)], identifier, launch=NOISY_LAUNCH
    )

    assert np.isfinite(energy)
    # The noise was diverted to stderr rather than dropped.
    assert "Downloading model weights" in exchange.stderr


def test_gradient_has_one_vector_per_atom(water):
    coords = coordinates(water)
    (gradient,) = exchange(water, [(coords, FLAG_REQUEST_GRADIENT)])

    assert gradient.shape == coords.shape
    assert np.all(np.isfinite(gradient))


@BOTH
def test_fused_request_agrees_with_the_separate_ones(water, identifier):
    coords = coordinates(water)
    energy, gradient, fused = exchange(
        water,
        [
            (coords, 0),
            (coords, FLAG_REQUEST_GRADIENT),
            (coords, FLAG_REQUEST_ENERGY_AND_GRADIENT),
        ],
        identifier,
    )

    assert fused[0] == pytest.approx(energy)
    assert fused[1] == pytest.approx(gradient)


def test_the_model_stays_up_across_requests(water):
    """Avogadro reuses one process for a whole optimization."""
    coords = coordinates(water)
    # Stretch one bond. A rigid translation would not do: the energy is
    # invariant under it, which is what the next test checks.
    stretched = coords.copy()
    stretched[1] *= 1.1

    first, second, again = exchange(
        water, [(coords, 0), (stretched, 0), (coords, 0)]
    )

    assert first != pytest.approx(second)
    # No state leaks between requests: the same geometry gives the same energy.
    assert first == pytest.approx(again)


def test_energy_is_translation_invariant(water):
    """A non-periodic energy cannot depend on where the molecule sits.

    Failing this usually means the model kept the bootstrap coordinates
    somewhere instead of using the ones each request carries.
    """
    coords = coordinates(water)
    here, there = exchange(water, [(coords, 0), (coords + 3.0, 0)])

    assert here == pytest.approx(there)


def test_gradient_matches_finite_differences(water):
    """The gradient is dE/dx, not the force. A sign error shows up here.

    Central differences of the energy are accurate to O(h^2), so a correct
    analytic gradient agrees to several digits; a sign error disagrees by a
    factor of exactly -1.
    """
    coords = coordinates(water)
    step = 1.0e-4

    requests = [(coords, FLAG_REQUEST_GRADIENT)]
    for atom in range(coords.shape[0]):
        for axis in range(3):
            for sign in (+1, -1):
                displaced = coords.copy()
                displaced[atom, axis] += sign * step
                requests.append((displaced, 0))

    results = exchange(water, requests)
    analytic = results[0]
    energies = results[1:]

    numerical = np.empty_like(analytic)
    for index in range(analytic.size):
        plus, minus = energies[2 * index], energies[2 * index + 1]
        numerical.flat[index] = (plus - minus) / (2.0 * step)

    assert analytic == pytest.approx(numerical, rel=1e-4, abs=1e-4)
