"""Concatenate labeled Forge captures in input order, retaining each rollout's provenance."""

import argparse
import json
from pathlib import Path
import tempfile
import uuid

import numpy as np

from opd_data import (PREPROCESS_KEYS, LabelWriter, create_aux_features, finish_aux_features,
                      iter_capture_records, load_aux_features, load_captures, load_labels, read_velocity)


def common_fields(records):
    return {key: value for key, value in records[0].items()
            if all(key in record and record[key] == value for record in records[1:])}


def merge_captures(inputs, output_samples, output_labels, *, merge_aux_features=False):
    if not inputs:
        raise ValueError("At least one samples:labels pair is required")
    for output in (output_samples, output_labels):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
    samples_path, labels_path = output_samples.resolve(), output_labels.resolve()
    if samples_path.is_relative_to(labels_path) or labels_path.is_relative_to(samples_path):
        raise ValueError("Output directories must be distinct and cannot contain one another")

    captures, teachers, caches = [], [], []
    for samples, labels in inputs:
        capture = load_captures(samples)
        teacher = load_labels(labels, capture)["teacher"]
        meta = capture["metadata"]
        for key in (*PREPROCESS_KEYS, "weights_sha256"):
            expected = meta["pruning_manifest"]["teacher_weights_sha256"] if key == "weights_sha256" else meta[key]
            if not expected or teacher[key] != expected or (teachers and teacher[key] != teachers[0][key]):
                raise ValueError(f"Incompatible capture or label {key} in {samples}")
        captures.append(capture)
        teachers.append(teacher)
        if merge_aux_features:
            caches.append(load_aux_features(labels / "aux_features", capture, teacher))
    if caches and len({cache["expert_layers"].shape[1] for cache in caches}) != 1:
        raise ValueError("Cannot merge caches with different expert depths")

    # Rows retain their source-local episode, query and environment coordinates. Sample IDs are global.
    sources = [c["metadata"] for c in captures]
    run_ids = [c["run_id"] for c in captures]
    metadata = {key: sources[0][key] for key in PREPROCESS_KEYS}
    metadata.update(source_run_ids=run_ids,
                    sources=[dict(run_id=c["run_id"], count=c["count"], queries=c["queries"],
                                  denoise_steps=c["denoise_steps"], metadata=c["metadata"]) for c in captures],
                    student_weights_sha256=common_fields(sources).get("student_weights_sha256"),
                    pruning_manifest=common_fields([m["pruning_manifest"] for m in sources]))
    steps = max(c["denoise_steps"] for c in captures)
    histogram = [0] * steps
    for capture in captures:
        for index, n in enumerate(capture["time_counts"]):
            histogram[index] += n
    merged = dict(format_version=1, kind="opd_captures", run_id=uuid.uuid4().hex,
                  count=sum(histogram), queries=sum(c["queries"] for c in captures),
                  denoise_steps=steps, time_counts=histogram, metadata=metadata)
    teacher = common_fields(teachers)

    for path in (samples_path, labels_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=samples_path.parent) as tmp_s, tempfile.TemporaryDirectory(dir=labels_path.parent) as tmp_l:
        samples_dir, labels_dir = Path(tmp_s) / "samples", Path(tmp_l) / "labels"
        samples_dir.mkdir()
        sample_id = 0
        for samples, _ in inputs:
            for _, obs, x_t, t, coords in iter_capture_records(samples):
                np.savez(samples_dir / f"{sample_id:08d}.npz", **obs, **coords, x_t=x_t,
                         t=np.float32(t), sample_id=sample_id)
                sample_id += 1
        (samples_dir / "manifest.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        writer = LabelWriter(labels_dir, samples=samples_dir, teacher=teacher)
        for (_, labels), capture in zip(inputs, captures):
            for index in range(capture["count"]):
                writer.append(writer.count, read_velocity(labels, index))
        writer.finish()

        if caches:
            directory = labels_dir / "aux_features"
            arrays = create_aux_features(directory, merged["count"], caches[0]["expert_layers"].shape[1])
            offset = 0
            for capture, cache in zip(captures, caches):
                end = offset + capture["count"]
                for key, array in arrays.items():
                    array[offset:end] = cache[key]
                offset = end
            finish_aux_features(directory, arrays, merged, teacher)

        samples_dir.rename(samples_path)
        try:
            labels_dir.rename(labels_path)
        except OSError:
            samples_path.rename(samples_dir)
            raise
    return merged


def input_pair(value):
    samples, sep, labels = value.partition(":")
    if not sep or not samples or not labels:
        raise argparse.ArgumentTypeError("expected samples_dir:labels_dir")
    return Path(samples), Path(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, nargs="+", type=input_pair, metavar="SAMPLES:LABELS")
    parser.add_argument("--output-samples", required=True, type=Path)
    parser.add_argument("--output-labels", required=True, type=Path)
    parser.add_argument("--merge-aux-features", action="store_true", help="Require and concatenate every input cache")
    args = parser.parse_args()
    try:
        merged = merge_captures(args.inputs, args.output_samples, args.output_labels,
                                merge_aux_features=args.merge_aux_features)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Merged {merged['count']} samples into capture {merged['run_id']}")


if __name__ == "__main__":
    main()
