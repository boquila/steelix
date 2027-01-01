"""Expand a portable JSON study into the launcher's ordinary command-line options."""
import argparse
import json
from pathlib import Path
import sys


DEFAULT = "steelix-bench.config.json"
PREVIEWS = {"plan", "list", "list_models", "check"}


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _overrides(parser, argv):
    """Recognize --name=value, -oFILE and aliases before merging the two sources."""
    overrides = set()
    stdout = False
    for i, arg in enumerate(argv):
        if arg == "--":
            break
        name = "-o" if arg.startswith("-o") else arg.split("=", 1)[0]
        action = parser._option_string_actions.get(name)
        if action is None:
            continue
        if action.dest in overrides and not isinstance(action, argparse._ExtendAction):
            parser.error(f"specify {action.option_strings[0]} only once")
        overrides.add(action.dest)
        if action.dest == "output":
            stdout = arg in ("-o-", "-o=-", "--output=-") or (
                arg == name and i + 1 < len(argv) and argv[i + 1] == "-")
    if stdout:
        overrides.add("resume")
    if overrides & PREVIEWS:
        # Inspect a study without redirecting the preview into its saved results.
        overrides.update(("resume", "output"))
    if overrides & {"check", "list", "list_models"}:
        # These modes do not open the configured graphs, even for a local study.
        overrides.update(("models", "batches", "onnx", "shape", "input", "base_url"))
        if "list_models" not in overrides:
            overrides.add("study")
    for group in parser._mutually_exclusive_groups:
        names = {action.dest for action in group._group_actions}
        if overrides & names:
            overrides.update(names)
    return overrides


def _options(settings, path, parser, overrides, automatic):
    if not isinstance(settings, dict):
        raise ValueError("expected a JSON object of benchmark options")

    seen = set()
    for key, value in settings.items():
        option = "--" + key.replace("_", "-")
        action = parser._option_string_actions.get(option)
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
            if automatic and value and action.dest in PREVIEWS:
                raise ValueError(f"{option} needs an explicit command-line launch")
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


def validate_paths(args):
    paths = {}
    for key in ("config", "onnx", "input", "asan", "cache", "output"):
        value = getattr(args, key, None)
        if not value or (key == "output" and str(value) == "-"):
            continue
        for item in value if isinstance(value, list) else [value]:
            resolved = Path(item).resolve()
            if resolved in paths:
                raise ValueError(f"duplicate path for --{paths[resolved]} and --{key}: {item}")
            paths[resolved] = key


def expand(argv, parser):
    """Load an explicit study, or discover a sidecar on a bare launch or bare --resume."""
    automatic = not argv or argv == ["--resume"]
    overrides = _overrides(parser, argv)
    if automatic:
        # A service or scheduled task can inherit an unrelated working directory.
        folder = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
        path = folder / DEFAULT
    else:
        if "config" not in overrides:
            return argv
        lookup = argparse.ArgumentParser(prog=parser.prog, add_help=False, allow_abbrev=False)
        lookup.add_argument("--config", type=Path)
        options, argv = lookup.parse_known_args(argv)
        path = options.config.absolute()
    try:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            if automatic:
                return argv
            raise
        settings = json.loads(data, object_pairs_hook=_unique)
        expanded = ["--config", str(path), *_options(settings, path, parser, overrides, automatic), *argv]
        args = parser.parse_args(expanded)
        if automatic and not argv and "resume" not in settings and str(args.output) != "-":
            expanded.append("--resume")
        return expanded
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(f"{path}: {exc}")
