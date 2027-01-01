"""Expand a portable JSON study into the launcher's ordinary command-line options."""
import argparse
import json
from pathlib import Path
import sys


DEFAULT = "steelix-bench.config.json"


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _options(settings, path, parser, argv):
    if not isinstance(settings, dict):
        raise ValueError("expected a JSON object of benchmark options")

    # Resolve aliases through the same actions used for command-line validation.
    actions = parser._option_string_actions
    overrides = {actions[name].dest for arg in argv
                 if (name := arg.split("=", 1)[0]) in actions}
    if overrides & {"plan", "list", "list_models", "check"}:
        # Inspect a study without redirecting the preview into its saved results.
        overrides.update(("resume", "output"))
    for group in parser._mutually_exclusive_groups:
        names = {action.dest for action in group._group_actions}
        if overrides & names:
            overrides.update(names)

    seen = set()
    for key, value in settings.items():
        option = "--" + key.replace("_", "-")
        action = actions.get(option)
        if action is None or action.dest in ("help", "config", "asan"):
            raise ValueError(f"unknown or command-line-only option {key!r}")
        if action.dest in seen:
            raise ValueError(f"duplicate option {key!r}")
        seen.add(action.dest)
        if action.dest in overrides:
            continue
        if action.nargs == 0:
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            if value:
                yield option
            continue
        if isinstance(value, list) and (not value or action.nargs != "+"):
            raise ValueError(f"invalid list for {key}")
        yield option
        for item in value if isinstance(value, list) else [value]:
            if type(item) not in (str, int) or not str(item).strip():
                raise ValueError(f"{key} needs a nonempty string or integer")
            text = str(item)
            if action.type is Path or (action.dest == "base_url" and "://" not in text):
                if action.dest != "output" or text != "-":
                    text = str(path.parent / text)
            if text.startswith("-") and text != "-":
                raise ValueError(f"{key} cannot contain a command-line option")
            yield text


def expand(argv, parser):
    """Load an explicit study, or discover a sidecar only on a no-argument launch."""
    automatic = not argv
    if automatic:
        path = Path.cwd() / DEFAULT
        if not path.is_file() and getattr(sys, "frozen", False):
            path = Path(sys.executable).parent / DEFAULT
        if not path.is_file():
            return argv
    else:
        lookup = argparse.ArgumentParser(prog=parser.prog, add_help=False, allow_abbrev=False)
        lookup.add_argument("--config", type=Path, action="append")
        options, argv = lookup.parse_known_args(argv)
        if not options.config:
            return argv
        if len(options.config) != 1:
            parser.error("specify --config only once")
        path = options.config[0].absolute()
    try:
        settings = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        expanded = ["--config", str(path), *_options(settings, path, parser, argv), *argv]
        args = parser.parse_args(expanded)
        if args.output and str(args.output) != "-":
            protected = [path, *(getattr(args, "onnx", None) or [])]
            if getattr(args, "input", None):
                protected.append(args.input)
            if args.output.resolve() in {Path(p).resolve() for p in protected}:
                raise ValueError("choose a separate output file for the report")
        if (automatic and "resume" not in settings and not (args.check or args.list or args.list_models or args.plan)
                and str(args.output) != "-"):
            expanded.append("--resume")
        return expanded
    except (OSError, ValueError) as exc:
        parser.error(f"{path}: {exc}")
