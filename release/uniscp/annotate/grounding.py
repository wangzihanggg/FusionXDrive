import numpy as np

from ..vocab import VOCAB, exact_or_alias
from .geometry3d import box3d_from_points, iou_2d, points_in_bbox, project_points


def phrases(vocab=None):
    vocab = vocab or VOCAB
    pool = set(vocab["participant"]) | set(vocab["hazard"]) | set(vocab["traffic_sign"])
    pool.discard("none")
    return sorted(pool)


class StubDetector:
    def __init__(self, detections=None, by_image=None):
        self.detections = detections or []
        self.by_image = by_image or {}
        self.calls = []

    def detect(self, image_path, phrase_list):
        self.calls.append((image_path, tuple(phrase_list)))
        return list(self.by_image.get(image_path.split("/")[-1], self.detections))


class GroundingDinoSamDetector:
    def __init__(self, config_path, checkpoint, sam_checkpoint=None, device="cuda",
                 box_threshold=0.3, text_threshold=0.25, sam_model_type="vit_h"):
        if not config_path or not checkpoint:
            raise ValueError("GroundingDINO requires config_path and checkpoint")
        self.config_path = config_path
        self.checkpoint = checkpoint
        self.sam_checkpoint = sam_checkpoint
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.sam_model_type = sam_model_type
        self._model = None
        self._sam = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from groundingdino.util.inference import load_model
        except ImportError as error:
            raise ImportError("install GroundingDINO to use open-vocabulary grounding: %s" % error)
        self._model = load_model(self.config_path, self.checkpoint, device=self.device)
        return self._model

    def _load_sam(self):
        if self._sam is not None or not self.sam_checkpoint:
            return self._sam
        try:
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as error:
            raise ImportError("install segment-anything to refine boxes with SAM: %s" % error)
        sam = sam_model_registry[self.sam_model_type](checkpoint=self.sam_checkpoint)
        sam.to(device=self.device)
        self._sam = SamPredictor(sam)
        return self._sam

    def detect(self, image_path, phrase_list):
        import cv2
        import torch
        from groundingdino.util import box_ops
        from groundingdino.util.inference import load_image, predict

        model = self._load()
        image_source, image = load_image(image_path)
        caption = " . ".join(phrase_list)
        boxes, logits, labels = predict(
            model=model, image=image, caption=caption,
            box_threshold=self.box_threshold, text_threshold=self.text_threshold, device=self.device,
        )
        height, width = image_source.shape[:2]
        boxes = box_ops.box_cxcywh_to_xyxy(boxes) * torch.Tensor([width, height, width, height])
        boxes = boxes.cpu().numpy()
        logits = logits.cpu().numpy()
        detector = self._load_sam()
        if detector is not None:
            image_bgr = cv2.imread(image_path)
            detector.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        detections = []
        for box, score, label in zip(boxes, logits, labels):
            bbox = box.tolist()
            if detector is not None:
                masks, scores, _ = detector.predict(box=np.array(bbox), multimask_output=False)
                ys, xs = np.where(masks[0])
                if len(xs) == 0:
                    continue
                bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                score = float(scores[0])
            detections.append({"label": str(label).strip(), "box": bbox, "score": float(score)})
        return detections


def _target_vocab(label, vocab):
    for key, pool in (("participant", vocab["participant"]), ("hazard", vocab["hazard"]),
                      ("traffic_sign", vocab["traffic_sign"])):
        candidate = exact_or_alias(label, pool)
        if candidate is not None:
            return key, candidate
    return None, None


def boxes_from_detections(detections, points, calib, config, vocab=None):
    vocab = vocab or VOCAB
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) == 0 or calib is None:
        return []
    uv, depth, valid = project_points(points, calib)
    kept = []
    for detection in sorted(detections, key=lambda item: -float(item.get("score", 0.0))):
        bbox = detection.get("box")
        if bbox is None:
            continue
        bbox = np.asarray(bbox, dtype=float).reshape(4)
        if bbox[2] - bbox[0] < 4.0 or bbox[3] - bbox[1] < 4.0:
            continue
        mask = points_in_bbox(uv, depth, bbox, valid, config.box_min_depth, config.box_max_depth)
        selected = points[mask]
        if len(selected) < config.min_points_in_box:
            continue
        key, label = _target_vocab(str(detection.get("label", "")), vocab)
        if key is None:
            continue
        box = box3d_from_points(selected, label)
        if box is None:
            continue
        box["score"] = float(detection.get("score", 1.0))
        box["bbox_2d"] = [float(value) for value in bbox]
        box["num_points"] = int(len(selected))
        kept.append(box)
    deduplicated = []
    for box in kept:
        if any(iou_2d(box["bbox_2d"], other["bbox_2d"]) > config.participant_merge_iou for other in deduplicated):
            continue
        deduplicated.append(box)
    return deduplicated


def sign_from_detections(detections, vocab=None):
    vocab = vocab or VOCAB
    best = None
    for detection in detections:
        label = str(detection.get("label", ""))
        candidate = exact_or_alias(label, vocab["traffic_sign"])
        if candidate is None or candidate == "none":
            continue
        score = float(detection.get("score", 0.0))
        if best is None or score > best[0]:
            best = (score, candidate)
    return best[1] if best else None
