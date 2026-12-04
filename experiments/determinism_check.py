"""Check that restoring a save state is byte-identical: same state, same presses, same game.

    python -m experiments.determinism_check [--rom roms/firered.gba] [--presses 300] [--seed 0]
                                            [--state saves/start.state ...]

For each state, a seeded sequence of random presses is played three times: in one
environment, again in the same environment after reloading the state (with a stray press
in between), and in a fresh environment. After every press the emulator state (RAM, I/O
registers, CPU; the sound synthesiser's bytes are reported separately, see AUDIO_RANGES) and
the screen must be byte-identical across the three.
GRPO compares a group of rollouts that start from one state, so this has to hold before any
training starts. Exits 1 on the first difference.
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.protocol import ObservationMode, Press


# Byte ranges of mGBA's GBA state (include/mgba/internal/gba/serialize.h) that hold only the sound
# synthesiser: channel 1-4 state, the FIFOs and mixer flags, and the FIFO and rendered samples. A core
# that has already run keeps a different synthesiser history after a load, while RAM, I/O registers,
# CPU and screen match; the game never reads these, so they are compared separately and reported.
AUDIO_RANGES = ((0x120, 0x1F0), (0x370, 0x3D0))


def split_state(raw: bytes) -> tuple[bytes, bytes]:
    """(state with the audio ranges zeroed, the audio ranges alone)."""
    game, audio = bytearray(raw), bytearray()
    for start, end in AUDIO_RANGES:
        audio += raw[start:end]
        game[start:end] = bytes(end - start)
    return bytes(game), bytes(audio)


def play(env: FireRedEnv, state: Path, keys: list[str]) -> list[tuple[str, str, str]]:
    """Load `state`, press `keys`, and return hashes of (state without audio, screen, audio) after each press."""
    env.load(state)
    env._emulator.set_keys(0)
    digests = []
    for key in keys:
        env.step(Press(key))
        emulator = env._emulator
        game, audio = split_state(emulator.save_state())
        digests.append((
            hashlib.sha256(game).hexdigest(),
            hashlib.sha256(emulator.screen().rgba).hexdigest(),
            hashlib.sha256(audio).hexdigest(),
        ))
    return digests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=Path, default=Path("roms/firered.gba"))
    parser.add_argument("--state", type=Path, action="append", default=[])
    parser.add_argument("--presses", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    states = args.state or [Path("saves/start.state"), Path("saves/starter.state"), Path("saves/forest.state")]

    def make() -> FireRedEnv:
        return FireRedEnv(FireRedConfig(args.rom, states[0], ObservationMode.STRUCTURED))

    env = make()
    keys_all = [action.key for action in env.legal_actions()]
    for index, state in enumerate(states):
        keys = random.Random(args.seed + index).choices(keys_all, k=args.presses)
        first = play(env, state, keys)
        env.step(Press("A"))  # disturb the core before reloading
        again = play(env, state, keys)
        fresh = play(make(), state, keys)
        audio_differs = 0
        for step, (a, b, c) in enumerate(zip(first, again, fresh)):
            if not a[:2] == b[:2] == c[:2]:
                raise SystemExit(f"{state}: press {step} ({keys[step]}) differs: same-core {a[:2] == b[:2]}, fresh-core {a[:2] == c[:2]}")
            audio_differs += not a[2] == b[2] == c[2]
        print(f"{state}: {args.presses} presses, state (RAM, I/O, CPU) and screen identical on reload and in a fresh core; "
              f"audio-only bytes differed after {audio_differs} presses")
    print(f"determinism: {len(states)} states x {args.presses} presses identical")


if __name__ == "__main__":
    main()
