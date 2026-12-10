"""Export selected VLM and action expert layers from an 18-layer ForceVLA Forge teacher."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import tempfile

from download_teacher import REQUIRED_FILES


TEACHER_DEPTH = 18
# Module registration paths in the patched PaliGemmaForConditionalGeneration
# and GemmaForCausalLM. SigLIP and the force-fusion modules also have layers.
STACKS = (
    "paligemma_with_expert.paligemma.model.language_model.layers.",
    "paligemma_with_expert.gemma_expert.model.layers.",
)


def validate_layers(keep: list[int]) -> None:
    if not keep or any(type(i) is not int or not 0 <= i < TEACHER_DEPTH for i in keep):
        raise ValueError(f"Layer selection requires one or more integer indices in 0..{TEACHER_DEPTH - 1}")
    if keep != sorted(set(keep)):
        raise ValueError("Layer indices must be strictly increasing with no duplicates")


def nearest_kv_map(vlm_keep: list[int], expert_keep: list[int]) -> list[int]:
    """Route each expert to the nearest original VLM layer, taking the shallower layer on ties."""
    return [min(range(len(vlm_keep)), key=lambda i: abs(vlm_keep[i] - layer)) for layer in expert_keep]


def select_weights(keys, metadata, keep: list[int] | None = None, expert_keep: list[int] | None = None,
                   *, vlm_keep: list[int] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """Map student names to stored teacher tensors. A single positional list selects both stacks."""
    if vlm_keep is None:
        vlm_keep = keep
        if expert_keep is None:
            expert_keep = keep
    elif keep is not None:
        raise ValueError("Specify either keep or vlm_keep")
    renumber = {}
    for stack, indices in zip(STACKS, (vlm_keep, expert_keep), strict=True):
        validate_layers(indices)
        renumber[stack] = {old: new for new, old in enumerate(indices)}
    keys = set(keys)
    aliases = defaultdict(list)
    output_metadata = {}
    for name, value in (metadata or {}).items():
        # safetensors.torch.save_model records omitted names as aliases of a stored key.
        if "." in name and name not in keys and value in keys:
            aliases[value].append(name)
        else:
            output_metadata[name] = value

    layers = {stack: defaultdict(set) for stack in STACKS}

    def student_name(name):
        for stack in STACKS:
            if name.startswith(stack):
                number, _, suffix = name[len(stack):].partition(".")
                if not suffix or not number.isdecimal() or str(int(number)) != number:
                    raise ValueError(f"Invalid teacher layer name: {name}")
                old = int(number)
                layers[stack][old].add(suffix)
                if old in renumber[stack]:
                    return f"{stack}{renumber[stack][old]}.{suffix}"
                return None
        return name

    selected = {}
    for stored in sorted(keys):
        # If pruning removes the canonical name, promote the first surviving alias.
        kept_names = []
        for name in [stored, *sorted(aliases[stored])]:
            mapped = student_name(name)
            if mapped is not None:
                kept_names.append(mapped)
        if kept_names:
            canonical = kept_names[0]
            selected[canonical] = stored
            for alias in kept_names[1:]:
                output_metadata[alias] = canonical

    for stack, members in layers.items():
        if set(members) != set(range(TEACHER_DEPTH)):
            raise ValueError(f"Expected teacher layers 0..{TEACHER_DEPTH - 1} in {stack}, found {sorted(members)}")
        if any(suffixes != members[0] for suffixes in members.values()):
            raise ValueError(f"Teacher layers have inconsistent parameter names in {stack}")
    return selected, output_metadata


def export_checkpoint(teacher: Path, output: Path, keep: list[int] | None = None, strategy_name: str = "", *,
                      vlm_keep: list[int] | None = None, expert_keep: list[int] | None = None) -> dict:
    if keep is not None:
        if vlm_keep is not None or expert_keep is not None:
            raise ValueError("Specify either keep or independent VLM and expert layers")
        vlm_keep = expert_keep = keep
    validate_layers(vlm_keep)
    validate_layers(expert_keep)
    if not strategy_name.strip():
        raise ValueError("--strategy-name must be nonempty")
    teacher = teacher.expanduser().resolve()
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    for relative in REQUIRED_FILES:
        if not (teacher / relative).is_file():
            raise FileNotFoundError(f"Missing teacher checkpoint file: {teacher / relative}")

    from safetensors import safe_open
    from safetensors.torch import save_file
    from opd_data import file_sha256

    source = teacher / "model.safetensors"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as tmp:
        staging = Path(tmp) / "checkpoint"
        staging.mkdir()
        with safe_open(source, framework="pt", device="cpu") as weights:
            selected, metadata = select_weights(weights.keys(), weights.metadata(), vlm_keep, expert_keep)
            destination = staging / source.name
            if vlm_keep == expert_keep == list(range(TEACHER_DEPTH)):
                shutil.copyfile(source, destination)
            else:
                tensors = {name: weights.get_tensor(original) for name, original in selected.items()}
                save_file(tensors, destination, metadata=metadata)

        for relative in REQUIRED_FILES:
            if relative != source.name:
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(teacher / relative, target)

        manifest = {"format_version": 1, "paired_stacks": keep is not None}
        if keep is not None:
            manifest.update(transformer_depth=len(keep), keep_layer_indices=keep,
                            teacher_to_student={str(old): new for new, old in enumerate(keep)})
        else:
            manifest.update(vlm_depth=len(vlm_keep), expert_depth=len(expert_keep),
                            vlm_layer_indices=vlm_keep, expert_layer_indices=expert_keep,
                            expert_to_vlm_kv_map=nearest_kv_map(vlm_keep, expert_keep),
                            vlm_teacher_to_student={str(old): new for new, old in enumerate(vlm_keep)},
                            expert_teacher_to_student={str(old): new for new, old in enumerate(expert_keep)})
        manifest.update(teacher_checkpoint=str(teacher), teacher_weights_sha256=file_sha256(source),
                        strategy_name=strategy_name)
        (staging / "pruning_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path, help="Full Forge teacher checkpoint directory")
    parser.add_argument("--output", required=True, type=Path, help="New student checkpoint directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--keep-layers", type=int, nargs="+", help="Increasing teacher indices for both stacks")
    group.add_argument("--keep-vlm-layers", type=int, nargs="+", help="Increasing VLM teacher indices")
    parser.add_argument("--keep-expert-layers", type=int, nargs="+", help="Increasing action expert teacher indices")
    parser.add_argument("--strategy-name", required=True, help="User-supplied name for this layer selection")
    args = parser.parse_args()
    if (args.keep_vlm_layers is None) != (args.keep_expert_layers is None):
        parser.error("--keep-vlm-layers and --keep-expert-layers must be specified together")
    try:
        export_checkpoint(args.teacher, args.output, args.keep_layers, args.strategy_name,
                          vlm_keep=args.keep_vlm_layers, expert_keep=args.keep_expert_layers)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if args.keep_layers is not None:
        print(f"Exported {len(args.keep_layers)} paired layers to {args.output}")
    else:
        print(f"Exported {len(args.keep_vlm_layers)} VLM and {len(args.keep_expert_layers)} expert layers to {args.output}")


if __name__ == "__main__":
    main()
