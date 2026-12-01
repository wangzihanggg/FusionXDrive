import argparse
import hashlib
import json
import os
import sys

import numpy as np

from ..geometry import PoseTrack, ned_yaw_to_heading, quat_to_yaw
from ..vocab import VOCAB, load_vocab
from ..waypoints import build_partial_waypoints, build_waypoints
from .actions import ActionModel, kinematic_action
from .config import AnnotationConfig, load_config
from .fusion import fuse_caption
from .grounding import GroundingDinoSamDetector, StubDetector, boxes_from_detections, phrases, sign_from_detections
from .labels import boxes_from_annotations, geometry_evidence
from .lidar import cluster_boxes, voxel_clusters
from .sources import load_calib, load_points, load_sequence_source, resolve
from .teacher import HTTPTeacherVLM, PROMPT_VERSION, StubTeacher, prompt_hash


def _heading(pose):
    if "heading" in pose:
        return float(pose["heading"])
    if "qw" in pose:
        return quat_to_yaw(pose["qw"], pose["qx"], pose["qy"], pose["qz"])
    if "yaw_ned" in pose:
        return ned_yaw_to_heading(float(pose["yaw_ned"]))
    raise ValueError("pose needs heading, quaternion or yaw_ned")


def _track(frames):
    return PoseTrack(
        [float(frame["timestamp"]) for frame in frames],
        [float(frame["pose"]["x"]) for frame in frames],
        [float(frame["pose"]["y"]) for frame in frames],
        [_heading(frame["pose"]) for frame in frames],
    )


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def annotate_sequence(sequence, config=None, teacher=None, detector=None, action_model=None, vocab=None):
    config = config or AnnotationConfig()
    vocab = vocab or VOCAB
    base_dir = sequence.get("_dir", ".")
    frames = sorted(sequence["frames"], key=lambda frame: (float(frame["timestamp"]), int(frame["frame_idx"])))
    if len(frames) < 2:
        raise ValueError("%s: need at least two frames" % sequence.get("sequence"))
    track = _track(frames)
    output_frames = []
    dropped = 0
    without_horizon = 0
    errors = []
    for frame in frames:
        timestamp = float(frame["timestamp"])
        waypoints = build_waypoints(track, timestamp)
        horizon_ok = waypoints is not None
        if waypoints is None:
            without_horizon += 1
            waypoints = build_partial_waypoints(track, timestamp)
            if waypoints is None:
                dropped += 1
                without_horizon -= 1
                continue
        files = frame.get("files", {})
        annotations = frame.get("annotations") or {}
        points = np.zeros((0, 3), dtype=np.float32)
        if files.get("lidar"):
            points = load_points(resolve(base_dir, files["lidar"]))
        calib = load_calib(resolve(base_dir, files["calib"])) if files.get("calib") else frame.get("calib")

        boxes = boxes_from_annotations(annotations.get("boxes3d"))
        boxes_source = "dataset_annotation" if boxes else None
        detections = []
        if detector is not None and files.get("image") and calib is not None:
            try:
                detections = detector.detect(resolve(base_dir, files["image"]), phrases(vocab))
            except Exception as error:
                errors.append({"frame_idx": frame.get("frame_idx"), "stage": "grounding", "error": str(error)})
                detections = []
            if not boxes and detections:
                boxes = boxes_from_detections(detections, points, calib, config, vocab)
                boxes_source = "open_vocab_grounding" if boxes else None
        if not boxes and len(points):
            clusters = voxel_clusters(points, config.cluster_voxel, config.cluster_min_points)
            boxes = cluster_boxes(points, clusters)
            boxes_source = "lidar_clustering" if boxes else None

        geometry = geometry_evidence(points, boxes, annotations.get("lanes"), config)
        geometry["boxes_source"] = boxes_source or "none"

        teacher_labels = None
        if teacher is not None and files.get("image"):
            # Paper Section 4.1: the teacher VLM is applied to aligned multimodal
            # observations, i.e. the camera image plus BEV views of the LiDAR and 4D
            # radar returns of the same timestamp.
            teacher_lidar = points if files.get("lidar") and len(points) else None
            teacher_radar = None
            if files.get("radar"):
                try:
                    teacher_radar = load_points(resolve(base_dir, files["radar"]))
                except Exception as error:
                    errors.append({"frame_idx": frame.get("frame_idx"), "stage": "radar_bev",
                                   "error": str(error)})
            try:
                teacher_labels = teacher.label(resolve(base_dir, files["image"]), vocab,
                                               lidar_points=teacher_lidar, radar_points=teacher_radar)
            except Exception as error:
                errors.append({"frame_idx": frame.get("frame_idx"), "stage": "teacher", "error": str(error)})

        action = action_model.action(waypoints) if action_model is not None else kinematic_action(waypoints)
        grounding_labels = {"traffic_sign": sign_from_detections(detections, vocab)} if detections else None
        try:
            caption, provenance, disagreements = fuse_caption(
                geometry, teacher=teacher_labels, dataset=annotations.get("caption"),
                grounding=grounding_labels, action=action, vocab=vocab, config=config,
            )
        except ValueError as error:
            errors.append({"frame_idx": frame.get("frame_idx"), "stage": "fusion", "error": str(error)})
            continue
        output_frames.append({
            "frame_idx": int(frame["frame_idx"]),
            "timestamp": round(timestamp, 6),
            "pose": {"x": float(frame["pose"]["x"]), "y": float(frame["pose"]["y"]),
                     "heading": round(_heading(frame["pose"]), 9)},
            "sensors": {
                "camera": files.get("image"),
                "lidar": files.get("lidar"),
                "radar": files.get("radar"),
            },
            "caption": caption,
            "flags": {
                "dynamic_participants": bool(geometry.get("participants", {}).get("present")),
                "horizon_ok": horizon_ok,
            },
            "annotation": {
                "boxes_source": geometry["boxes_source"],
                "num_boxes": len(boxes),
                "clearance": round(float(geometry["free_space"]["clearance"]), 3),
                "provenance": provenance,
                "disagreements": disagreements,
            },
        })
    if not output_frames:
        raise ValueError("%s: no frame could be annotated" % sequence.get("sequence"))
    return {
        "subset": sequence["subset"],
        "sequence": sequence["sequence"],
        "route": sequence.get("route"),
        "session": sequence.get("session"),
        "frames": output_frames,
        "meta": {
            "num_frames": len(output_frames),
            "dropped_no_future": dropped,
            "frames_without_horizon": without_horizon,
            "errors": errors,
        },
    }


def annotate_root(source_root, out_root, config=None, teacher=None, detector=None,
                  action_model=None, vocab_path=None, version="1.0.0", teacher_name=None,
                  detector_name=None):
    config = config or AnnotationConfig()
    vocab = load_vocab(vocab_path)
    sequences = load_sequence_source(source_root)
    os.makedirs(out_root, exist_ok=True)
    field_sources = {}
    errors = []
    total_frames = 0
    frames_without_horizon = 0
    dropped_no_future = 0
    written = []
    for sequence in sequences:
        annotated = annotate_sequence(sequence, config=config, teacher=teacher, detector=detector,
                                      action_model=action_model, vocab=vocab)
        subset_dir = os.path.join(out_root, annotated["subset"])
        os.makedirs(subset_dir, exist_ok=True)
        path = os.path.join(subset_dir, "%s.json" % annotated["sequence"])
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(annotated, handle, indent=2, sort_keys=True)
            handle.write("\n")
        total_frames += annotated["meta"]["num_frames"]
        frames_without_horizon += annotated["meta"]["frames_without_horizon"]
        dropped_no_future += annotated["meta"]["dropped_no_future"]
        errors.extend(annotated["meta"]["errors"])
        for frame in annotated["frames"]:
            for field, source in frame["annotation"]["provenance"].items():
                field_sources.setdefault(field, {})
                field_sources[field][source] = field_sources[field].get(source, 0) + 1
        written.append({
            "file": os.path.relpath(path, out_root),
            "sha256": _sha256(path),
            "bytes": os.path.getsize(path),
            "frames": annotated["meta"]["num_frames"],
        })
    manifest = {
        "name": "UniSCP annotation",
        "version": version,
        "source_root": os.path.abspath(source_root),
        "num_sequences": len(sequences),
        "num_frames": total_frames,
        "frames_without_horizon": frames_without_horizon,
        "dropped_no_future": dropped_no_future,
        "teacher": teacher_name or ("none" if teacher is None else type(teacher).__name__),
        "detector": detector_name or ("none" if detector is None else type(detector).__name__),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_hash(vocab),
        "config": config.to_dict(),
        "field_sources": {field: dict(sorted(counter.items())) for field, counter in sorted(field_sources.items())},
        "errors": errors,
        "files": sorted(written, key=lambda item: item["file"]),
    }
    with open(os.path.join(out_root, "annotation_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def build_teacher(name, args, vocab=None):
    if name in (None, "none"):
        return None
    if name == "stub":
        return StubTeacher()
    if name == "http":
        if not args.teacher_endpoint:
            raise ValueError(
                "the http teacher needs --teacher-endpoint (an OpenAI-compatible "
                "/v1/chat/completions server hosting %s, as in Section 4.1). "
                "Pass --teacher stub only for tests." % (args.teacher_model or "the teacher model"))
        return HTTPTeacherVLM(args.teacher_model, args.teacher_endpoint, api_key=args.teacher_api_key,
                              temperature=0.0, seed=args.seed)
    raise ValueError("unknown teacher: %s" % name)


def build_detector(name, args):
    if name in (None, "none"):
        return None
    if name == "stub":
        return StubDetector()
    if name == "groundingdino":
        if not (args.detector_config and args.detector_checkpoint):
            raise ValueError(
                "the grounding detector needs --detector-config and --detector-checkpoint "
                "(Grounding DINO), plus --sam-checkpoint for the segmentation step; this is "
                "the fallback described in Section 4.1 for frames without calibrated boxes. "
                "Pass --detector none to skip it explicitly.")
        return GroundingDinoSamDetector(args.detector_config, args.detector_checkpoint,
                                       sam_checkpoint=args.sam_checkpoint, device=args.device)
    raise ValueError("unknown detector: %s" % name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Annotate raw multimodal sequences into UniSCP caption-to-plan format")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--vocab", default=None)
    parser.add_argument("--actions", default=None,
                        help="action model fitted on the training split (required for the released "
                             "driving-advice labels, see uniscp.annotate.actions)")
    parser.add_argument("--teacher", default="http", choices=["none", "stub", "http"],
                        help="teacher VLM; defaults to the paper configuration (Qwen2.5-VL-72B)")
    parser.add_argument("--teacher-model", default="Qwen/Qwen2.5-VL-72B-Instruct")
    parser.add_argument("--teacher-endpoint", default=None)
    parser.add_argument("--teacher-api-key", default=None)
    parser.add_argument("--detector", default="groundingdino", choices=["none", "stub", "groundingdino"],
                        help="open-vocabulary detector used when calibrated boxes are missing")
    parser.add_argument("--detector-config", default=None)
    parser.add_argument("--detector-checkpoint", default=None)
    parser.add_argument("--sam-checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    teacher = build_teacher(args.teacher, args)
    detector = build_detector(args.detector, args)
    action_model = ActionModel.from_file(args.actions) if args.actions else None
    if action_model is None:
        print("warning: no --actions given, driving advice falls back to the geometric bootstrap "
              "(no 'slow down'). Fit an action model on the training split "
              "(python -m uniscp.annotate.actions) and re-run to obtain the released labels.",
              file=sys.stderr)
    manifest = annotate_root(args.source, args.out, config=config, teacher=teacher, detector=detector,
                             action_model=action_model, vocab_path=args.vocab, version=args.version,
                             teacher_name=args.teacher, detector_name=args.detector)
    print(json.dumps({key: manifest[key] for key in ("num_sequences", "num_frames", "teacher", "detector")},
                     indent=2, sort_keys=True))
    return manifest


if __name__ == "__main__":
    main()
