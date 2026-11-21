from .actions import ActionModel, fit_action_model, kinematic_action
from .adapters import adapt_root, adapt_sequence, canonical_caption_from_legacy
from .config import AnnotationConfig, load_config
from .fusion import fuse_caption
from .grounding import GroundingDinoSamDetector, StubDetector, boxes_from_detections
from .labels import (
    drivability_label,
    hazard_label,
    lane_keeping_label,
    participant_label,
)
from .review import agreement_report, flatten, select_review_set
from .teacher import HTTPTeacherVLM, StubTeacher, build_prompt, parse_teacher_response

__all__ = [
    "adapt_root",
    "adapt_sequence",
    "canonical_caption_from_legacy",
    "ActionModel",
    "AnnotationConfig",
    "GroundingDinoSamDetector",
    "HTTPTeacherVLM",
    "StubDetector",
    "StubTeacher",
    "agreement_report",
    "annotate_root",
    "annotate_sequence",
    "boxes_from_detections",
    "build_prompt",
    "drivability_label",
    "fit_action_model",
    "flatten",
    "fuse_caption",
    "hazard_label",
    "kinematic_action",
    "lane_keeping_label",
    "load_config",
    "parse_teacher_response",
    "participant_label",
    "select_review_set",
]

def __getattr__(name):
    if name in ("annotate_root", "annotate_sequence"):
        from . import pipeline as _pipeline
        return getattr(_pipeline, name)
    raise AttributeError(name)
