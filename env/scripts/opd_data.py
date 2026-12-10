"""Store and replay Forge OPD samples without importing Isaac Sim or a policy."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np


FLOW_SHAPE = (50, 32)
RGB_SHAPE = (224, 224, 3)
AUX_SHAPE = (FLOW_SHAPE[0], 1024)
PREPROCESS_KEYS = ("config_name", "norm_stats_sha256", "tokenizer_sha256")


def capture_pruning_manifest(checkpoint, policy, weights_sha256):
    path = checkpoint / "pruning_manifest.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    depth = len(policy._model.paligemma_with_expert.paligemma.language_model.layers)
    return dict(keep_layer_indices=list(range(depth)), transformer_depth=depth,
                teacher_weights_sha256=weights_sha256, is_teacher=True)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tokenizer_path():
    from openpi.shared.download import get_cache_dir

    return get_cache_dir() / "big_vision" / "paligemma_tokenizer.model"


def _array(name, value, shape, dtype):
    value = np.asarray(value)
    if value.shape != shape or value.dtype != dtype:
        raise ValueError(f"{name}: expected {shape} {dtype}, got {value.shape} {value.dtype}")
    if value.dtype.kind == "f" and not np.isfinite(value).all():
        raise ValueError(f"{name} contains a non-finite value")
    return value


def _observation(obs):
    if not isinstance(obs["prompt"], str):
        raise ValueError("prompt must be a string")
    return {
        "image": _array("image", obs["image"], RGB_SHAPE, np.uint8),
        "wrist_image": _array("wrist_image", obs["wrist_image"], RGB_SHAPE, np.uint8),
        "state": _array("state", obs["state"], (14,), np.float32),
        "prompt": obs["prompt"],
    }


def _write_manifest(directory, manifest):
    temporary = directory / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(directory / "manifest.json")


def _load_manifest(directory, kind):
    path = Path(directory) / "manifest.json"
    if not path.is_file():
        raise ValueError(f"Missing completion manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("format_version") != 1 or manifest.get("kind") != kind
            or type(manifest.get("count")) is not int or manifest["count"] < 1):
        raise ValueError(f"Invalid {kind} manifest: {path}")
    return manifest


def _euler_times(denoise_steps):
    # Match the sampler's successive float32 additions, including their rounding.
    increments = np.full(denoise_steps, -1 / denoise_steps, dtype=np.float32)
    increments[0] = 1
    return np.cumsum(increments, dtype=np.float32)


def _check_time(query_id, t, times):
    k = query_id % len(times)
    if not 0 < t <= 1 or not np.isclose(t, times[k], rtol=0, atol=2e-7):
        raise ValueError(f"Time {t} does not match query {query_id} at denoising step {k}")
    return k


class CaptureWriter:
    """An exclusive run directory becomes readable only after finish()."""

    def __init__(self, path, *, denoise_steps, metadata):
        if type(denoise_steps) is not int or denoise_steps < 1:
            raise ValueError("denoise_steps must be a positive integer")
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.denoise_steps = denoise_steps
        self.times = _euler_times(denoise_steps)
        self.metadata = metadata
        self.histogram = [0] * denoise_steps
        self.count = 0
        self.last_query = -1
        self.last_env = -1
        self.finished = False

    def append(self, obs, x_t, t, *, query_id, episode_id, env_id, step):
        if self.finished:
            raise ValueError("Capture is already complete")
        if any(type(n) is not int or n < 0 for n in (query_id, episode_id, env_id, step)):
            raise ValueError("Sample coordinates must be nonnegative integers")
        if query_id != self.last_query + 1 and not (query_id == self.last_query and env_id > self.last_env):
            raise ValueError("Expected consecutive query IDs and unique, ordered environments per query")
        k = _check_time(query_id, t, self.times)
        observation = _observation(obs)
        x_t = _array("x_t", x_t, FLOW_SHAPE, np.float32)
        with (self.path / f"{self.count:08d}.npz").open("xb") as stream:
            np.savez(stream, **observation, x_t=x_t,
                     t=np.float32(t), sample_id=self.count, query_id=query_id, env_id=env_id,
                     episode_id=episode_id, step=step, denoise_index=k)
        self.histogram[k] += 1
        self.count += 1
        self.last_query, self.last_env = query_id, env_id

    def finish(self):
        if self.count == 0 or self.finished:
            raise ValueError("Expected an open, nonempty capture")
        manifest = dict(format_version=1, kind="opd_captures", run_id=uuid.uuid4().hex,
                        count=self.count, queries=self.last_query + 1, denoise_steps=self.denoise_steps,
                        time_counts=self.histogram, metadata=self.metadata)
        _write_manifest(self.path, manifest)
        self.finished = True
        return manifest


def load_captures(samples):
    manifest = _load_manifest(samples, "opd_captures")
    counts = manifest["time_counts"]
    if (len(counts) != manifest["denoise_steps"] or not counts or min(counts) < 0
            or sum(counts) != manifest["count"]):
        raise ValueError("Invalid denoising histogram")
    return manifest


def iter_capture_records(samples, *, order=None, include_coordinates=True):
    manifest = load_captures(samples)
    counts = [0] * manifest["denoise_steps"]
    schedules = {len(counts): _euler_times(len(counts))}
    merged = "source_run_ids" in manifest["metadata"]
    if order is None:
        order = range(manifest["count"])
    else:
        order = np.asarray(order)
        if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(manifest["count"])):
            raise ValueError("order must be a permutation of the captured sample IDs")
    for sample_id in order:
        with np.load(Path(samples) / f"{sample_id:08d}.npz", allow_pickle=False) as row:
            t = float(row["t"])
            # A merged row keeps its original run's query coordinates and Euler schedule.
            steps = int(row["denoise_steps"]) if merged and "denoise_steps" in row else len(counts)
            if not 1 <= steps <= len(counts):
                raise ValueError(f"Invalid denoising schedule for sample {sample_id}")
            if steps not in schedules:
                schedules[steps] = _euler_times(steps)
            query_id = int(row["query_id"])
            k = _check_time(query_id, t, schedules[steps])
            if int(row["sample_id"]) != sample_id or int(row["denoise_index"]) != k:
                raise ValueError(f"Inconsistent coordinates for sample {sample_id}")
            counts[k] += 1
            obs = _observation(dict(image=row["image"], wrist_image=row["wrist_image"],
                                    state=row["state"], prompt=row["prompt"].item()))
            x_t = _array("x_t", row["x_t"], FLOW_SHAPE, np.float32)
            coords = None
            if include_coordinates:
                coords = dict(query_id=query_id, episode_id=int(row["episode_id"]), env_id=int(row["env_id"]),
                              step=int(row["step"]), denoise_index=k, denoise_steps=steps)
        yield sample_id, obs, x_t, t, coords
    if counts != manifest["time_counts"]:
        raise ValueError("Stored denoising histogram differs from the samples")


def iter_captures(samples, *, order=None):
    for sample_id, obs, x_t, t, _ in iter_capture_records(samples, order=order, include_coordinates=False):
        yield sample_id, obs, x_t, t


class LabelWriter:
    def __init__(self, output, *, samples, teacher):
        self.source = load_captures(samples)
        self.path = Path(output)
        self.path.mkdir(parents=True, exist_ok=False)
        self.teacher = teacher
        self.count = 0
        self.finished = False

    def append(self, sample_id, velocity):
        if self.finished or sample_id != self.count or self.count >= self.source["count"]:
            raise ValueError(f"Unexpected label ID {sample_id}")
        velocity = _array("v_target", velocity, FLOW_SHAPE, np.float32)
        with (self.path / f"{sample_id:08d}.npz").open("xb") as stream:
            np.savez(stream, sample_id=sample_id, v_target=velocity)
        self.count += 1

    def finish(self):
        if self.count != self.source["count"] or self.finished:
            raise ValueError("Expected one teacher label per sample")
        manifest = dict(format_version=1, kind="opd_labels", capture_run_id=self.source["run_id"],
                        count=self.count, teacher=self.teacher)
        _write_manifest(self.path, manifest)
        self.finished = True
        return manifest


def load_labels(labels, source):
    targets = _load_manifest(labels, "opd_labels")
    if targets["capture_run_id"] != source["run_id"] or targets["count"] != source["count"]:
        raise ValueError("Labels belong to a different capture run")
    return targets


def read_velocity(labels, sample_id):
    with np.load(Path(labels) / f"{sample_id:08d}.npz", allow_pickle=False) as row:
        if int(row["sample_id"]) != sample_id:
            raise ValueError(f"Mismatched label for sample {sample_id}")
        return _array("v_target", row["v_target"], FLOW_SHAPE, np.float32)


def iter_labeled_batches(samples, labels, batch_size, *, order=None):
    """Yield paired observations and model-space tensors, optionally in a shuffled sample order."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    source = load_captures(samples)
    load_labels(labels, source)
    ids, observations, states, times, velocities = [], [], [], [], []
    for index, (sample_id, obs, x_t, t) in enumerate(iter_captures(samples, order=order)):
        velocities.append(read_velocity(labels, sample_id))
        ids.append(sample_id)
        observations.append(obs)
        states.append(x_t)
        times.append(t)
        if len(ids) == batch_size or index + 1 == source["count"]:
            yield dict(sample_id=np.asarray(ids), observations=observations, x_t=np.stack(states),
                       t=np.asarray(times, dtype=np.float32), v_target=np.stack(velocities))
            ids, observations, states, times, velocities = [], [], [], [], []


def aux_shapes(count, depth):
    if type(depth) is not int or depth < 1:
        raise ValueError("Expected a positive number of cached expert layers")
    return {"limoe": (count, *AUX_SHAPE), "expert_layers": (count, depth, *AUX_SHAPE)}


def create_aux_features(directory, count, depth):
    directory.mkdir()
    return {key: np.lib.format.open_memmap(directory / f"{key}.npy", mode="w+",
                                           dtype=np.float16, shape=shape)
            for key, shape in aux_shapes(count, depth).items()}


def finish_aux_features(directory, arrays, capture, teacher):
    for array in arrays.values():
        array.flush()
    _write_manifest(directory, dict(
        format_version=1, kind="opd_aux_features", capture_run_id=capture["run_id"],
        count=capture["count"], teacher=teacher, num_expert_layers=arrays["expert_layers"].shape[1],
        limoe_shape=arrays["limoe"].shape, expert_layers_shape=arrays["expert_layers"].shape,
        sha256={key: file_sha256(directory / f"{key}.npy") for key in arrays},
    ))


def load_aux_features(directory, capture, teacher):
    manifest = _load_manifest(directory, "opd_aux_features")
    if (manifest["capture_run_id"] != capture["run_id"] or manifest["count"] != capture["count"]
            or manifest["teacher"] != teacher):
        raise ValueError(f"Auxiliary features belong to a different capture or teacher: {directory}")
    depth = manifest["num_expert_layers"]
    if depth != teacher.get("transformer_depth", depth):
        raise ValueError("Cached expert depth differs from the teacher")
    arrays = {}
    for key, shape in aux_shapes(capture["count"], depth).items():
        path = directory / f"{key}.npy"
        if file_sha256(path) != manifest["sha256"][key]:
            raise ValueError(f"Auxiliary feature checksum mismatch: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != shape or manifest[f"{key}_shape"] != list(shape) or array.dtype != np.float16:
            raise ValueError(f"Incorrect auxiliary feature shape or dtype: {path}")
        arrays[key] = array
    return arrays


def main():
    parser = argparse.ArgumentParser(description="Validate every captured state and teacher label on CPU.")
    parser.add_argument("--samples", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    manifest = load_captures(args.samples)
    rows = 0
    for batch in iter_labeled_batches(args.samples, args.labels, args.batch_size):
        rows += len(batch["sample_id"])
    print(json.dumps(dict(samples=rows, time_counts=manifest["time_counts"], flow_shape=FLOW_SHAPE)))


if __name__ == "__main__":
    main()
