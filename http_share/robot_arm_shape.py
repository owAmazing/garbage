#!/usr/bin/env python3
"""HiFive -> Windows TCP bridge -> CT1 -> PCA9685. Python 3 stdlib only."""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

HOST = "192.168.1.1"
PORT = 6000
FIRMWARE_MIN, FIRMWARE_MAX = 500, 2500
CLASSES = ("paper", "metal", "plastic")
CHANNELS = {0: "base", 1: "shoulder", 2: "elbow", 3: "gripper"}
DEFAULT_CONFIG = Path(__file__).with_name("arm_config.json")

# Blank values are deliberate: they are not safe calibrated positions.
TEMPLATE = {
    "limits": {str(ch): {"min": None, "max": None} for ch in CHANNELS},
    "sequences": {name: [] for name in ("home", "pick", *CLASSES)},
}


class ArmError(Exception):
    pass


class RobotArm:
    def __init__(self, host=HOST, port=PORT):
        self.host, self.port = host, port

    def send(self, command, expected):
        # The existing bridge accepts one newline-terminated command per TCP connection.
        with socket.create_connection((self.host, self.port), timeout=5) as client:
            client.settimeout(10)
            client.sendall((command + "\n").encode("ascii"))
            with client.makefile("rb") as stream:
                raw = stream.readline(128)
        if not raw.endswith(b"\n"):
            raise ArmError(f"{command}: missing or incomplete reply; motion state unknown")
        reply = raw.decode("ascii", errors="replace").strip()
        print(f"{command} -> {reply}", flush=True)
        if reply != expected:
            raise ArmError(f"Expected {expected}, got {reply!r}")
        return reply

    def ping(self):
        return self.send("P", "PONG")

    def move(self, channel, us):
        check_pulse(channel, us)
        return self.send(f"S{channel}:{us:04d}", "DONE")

    def run(self, steps, execute=False):
        for ch, us, wait in steps:
            print(f"{'MOVE' if execute else 'DRY RUN'}: CH{ch} ({CHANNELS[ch]}) -> {us} us; wait {wait:g}s", flush=True)
            if execute:
                self.move(ch, us)
                time.sleep(wait)


def check_pulse(ch, us):
    if type(ch) is not int or ch not in CHANNELS:
        raise ArmError("Channel must be 0-3")
    if type(us) is not int or not FIRMWARE_MIN <= us <= FIRMWARE_MAX:
        raise ArmError(f"Pulse must be {FIRMWARE_MIN}-{FIRMWARE_MAX} us (current CT1 firmware)")


def load_config(path):
    with path.open(encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ArmError("Config must be a JSON object")
    return config


def get_limit(config, ch, required=True):
    entry = config.get("limits", {}).get(str(ch), {})
    lo, hi = entry.get("min"), entry.get("max")
    if lo is None and hi is None and not required:
        return None
    check_pulse(ch, lo)
    check_pulse(ch, hi)
    if lo > hi:
        raise ArmError(f"CH{ch}: min > max")
    return lo, hi


def validate_sequence(config, names):
    result = []
    for name in names:
        sequence = config.get("sequences", {}).get(name)
        if not isinstance(sequence, list) or not sequence:
            raise ArmError(f"Sequence {name!r} is not calibrated. Fill arm_config.json first.")
        for i, step in enumerate(sequence, 1):
            if not isinstance(step, dict):
                raise ArmError(f"{name} step {i}: expected a JSON object")
            ch, us, wait = step.get("channel"), step.get("us"), step.get("wait")
            check_pulse(ch, us)
            lo, hi = get_limit(config, ch)
            if not lo <= us <= hi:
                raise ArmError(f"{name} step {i}: CH{ch} outside calibrated limits")
            if type(wait) not in (int, float) or not 0.2 <= wait <= 10:
                raise ArmError(f"{name} step {i}: wait must be 0.2-10 seconds")
            result.append((ch, us, wait))
    return result


def pick_sequence_for(config, category):
    """Choose an approach using the configured category-to-pick mapping.

    Older configs without a mapping continue using the original "pick".
    This is a mapping for prepared objects, not independent shape detection.
    """
    if category not in CLASSES:
        raise ArmError(f"Unknown category: {category!r}")
    if "pick_by_category" not in config:
        return "pick"
    mapping = config["pick_by_category"]
    allowed = ("pick", "pick_forward_first", "pick_down_first")
    if not isinstance(mapping, dict) or set(mapping) != set(CLASSES):
        raise ArmError("pick_by_category must define paper, plastic and metal")
    for label, sequence in mapping.items():
        if sequence not in allowed:
            raise ArmError(f"Invalid pick strategy for {label}: {sequence!r}")
    return mapping[category]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=HOST)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("init-config", help="Create blank calibration JSON (never overwrite)")
    sub.add_parser("ping", help="Send P, expect PONG (no motion)")
    jog = sub.add_parser("jog", help="Single unloaded servo test; dry run by default")
    jog.add_argument("channel", type=int)
    jog.add_argument("us", type=int)
    jog.add_argument("--execute", action="store_true")
    for name in ("home", "pick", "place", "sort"):
        command = sub.add_parser(name, help="Run calibrated sequence; dry run by default")
        if name in ("place", "sort"):
            command.add_argument("category", choices=CLASSES)
        command.add_argument("--execute", action="store_true")
    a = p.parse_args()
    arm = RobotArm(a.host, a.port)
    try:
        if a.action == "init-config":
            with a.config.open("x", encoding="utf-8") as f:
                json.dump(TEMPLATE, f, indent=2)
                f.write("\n")
            print(f"Created {a.config} (blank, not calibrated)")
            return 0
        if a.action == "ping":
            arm.ping()
            return 0
        if a.action == "jog":
            check_pulse(a.channel, a.us)
            if a.config.exists():
                limits = get_limit(load_config(a.config), a.channel, required=False)
                if limits and not limits[0] <= a.us <= limits[1]:
                    raise ArmError("Outside calibrated joint limits")
            steps = [(a.channel, a.us, 1.0)]
        else:
            config = load_config(a.config)
            if a.action == "sort":
                pick_name = pick_sequence_for(config, a.category)
                print(f"Pick strategy for {a.category}: {pick_name}", flush=True)
                names = [pick_name, a.category]
            elif a.action == "place":
                names = [a.category]
            else:
                names = [a.action]
            # Validate the entire sequence before any movement.
            steps = validate_sequence(config, names)
        if a.execute:
            print("WARNING: verify power, clear workspace and known starting pose. Support loaded joints. Keep motor power cutoff accessible.", flush=True)
            arm.ping()
        arm.run(steps, execute=a.execute)
        if a.execute:
            print("Command sequence completed; DONE is not position feedback.")
        else:
            print("Dry run only. Add --execute to send motion commands.")
        return 0
    except (ArmError, OSError, ValueError, TypeError, AttributeError) as e:
        print(f"STOP: {e}. No further commands sent; existing PWM may remain active.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("STOP: interrupted; existing PWM may remain active.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
