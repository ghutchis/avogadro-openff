#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-openff/

"""Entry point for the avogadro-openff plugin.

Avogadro calls this as:
    avogadro-openff <identifier> --protocol binary-v1 [--lang <locale>]
        [--debug]

with the molecule bootstrap JSON on stdin as one compact line, followed by
binary coordinate frames for as long as the model stays loaded. For the partial
charges, it is:
    avogadro-openff openff_charges --charges [--lang <locale>] [--debug]

with one JSON document on stdin, and one as the reply.
"""

import argparse

from . import _stdio


def setup():
    """Try every model once, so the first real use is not slow.

    Avogadro runs this once after installing the plugin, with the output shown
    to the user. Anything printed here is progress reporting, not protocol
    traffic. Nothing is downloaded: the force fields and the charge model come
    with the conda packages.
    """
    print("Loading the OpenFF toolkit...", flush=True)
    from .charges import partial_charges
    from .energy import FORCE_FIELDS, Model

    coords = [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]
    water = {
        "atoms": {"elements": {"number": [8, 1, 1]}},
        "bonds": {"connections": {"index": [0, 1, 0, 2]}, "order": [1, 1]},
    }
    for name, filename in FORCE_FIELDS.items():
        print(f"Checking {name} ({filename})...", flush=True)
        Model(water, name).energy(coords)
    # Water has fixed charges, so use methanol to load the charge model.
    print("Checking the partial charges...", flush=True)
    methanol = {
        "atoms": {"elements": {"number": [6, 8, 1, 1, 1, 1]}},
        "bonds": {
            "connections": {"index": [0, 1, 0, 2, 0, 3, 0, 4, 1, 5]},
            "order": [1, 1, 1, 1, 1],
        },
    }
    partial_charges(methanol)
    print("OpenFF setup complete.")


def main():
    parser = argparse.ArgumentParser("avogadro-openff")
    # Avogadro always passes the feature identifier as the first argument.
    parser.add_argument("feature")
    # Every plugin must accept these without crashing, even if it ignores them.
    parser.add_argument("--lang", nargs="?", default="en")
    parser.add_argument("--debug", action="store_true")
    # Sent for any energy model declaring protocol = "binary-v1".
    parser.add_argument("--protocol", nargs="?", default="binary-v1")
    # Sent when asking an electrostatic model for partial charges.
    parser.add_argument("--charges", action="store_true")
    args = parser.parse_args()

    # Handlers are imported inside each branch so that a slow dependency is
    # only loaded by the feature that actually needs it.
    match args.feature:
        case "Sage" | "Rosemary":
            # Claim the protocol stream before importing the model, whose
            # dependencies may print as they load.
            protocol_out = _stdio.claim_stdout()
            from .energy import run

            run(args.feature, protocol_out)
        case "openff_charges":
            # The reply is JSON, but other output would spoil it just the same.
            reply_out = _stdio.claim_stdout()
            from .charges import run

            run(reply_out)
