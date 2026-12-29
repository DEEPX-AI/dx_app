"""
Abstract interfaces for pre-processor and post-processor

These interfaces define the contract for all preprocessing and postprocessing operations.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Tuple, Any, Optional
import numpy as np


@dataclass
class PreprocessContext:
    """
    Preprocessing context containing metadata needed for postprocessing.
    
    This structure holds information about the preprocessing transformations
    that need to be reversed during postprocessing (e.g., letterbox padding).
    """
    pad_x: int = 0
    pad_y: int = 0
    # A letterbox with the image at the top-left (pad_location="edge"): both pads
    # are 0, which the postprocessors otherwise read as "stretched, no letterbox".
    pad_edge: bool = False
    # Uniform scale (used for letterbox-preserving preprocessors). For
    # non-uniform resizing (stretch), prefer `scale_x`/`scale_y` below.
    scale: float = 1.0
    # Per-axis scale factors: model_input_width / original_width,
    # and model_input_height / original_height respectively. These are
    # populated by preprocessors that perform independent axis scaling.
    scale_x: float = 0.0
    scale_y: float = 0.0
    original_width: int = 0
    original_height: int = 0
    input_width: int = 0
    input_height: int = 0
    original_image: Optional[np.ndarray] = None  # BGR original for color restoration
    normalized_input: Optional[np.ndarray] = None  # [C,H,W] float32 [0,1] for enhancement models
    # Token-input models (CLIP text): index of the end-of-text token in the input
    # sequence, the row the postprocessor projects. -1 = not a text input.
    eot_position: int = -1
    # The part of the original image the model input covers, (x, y, w, h) in
    # original pixels, when the preprocessor cut margins away (resize + centre
    # crop). None: the whole image. A dense output (an anomaly map) belongs on
    # this rectangle, not on the full frame.
    view: Optional[Tuple[float, float, float, float]] = None

    def view_rect(self) -> Optional[Tuple[int, int, int, int]]:
        """``view`` as pixel bounds ``(x0, y0, x1, y1)`` inside the image, or
        None for the whole image. floor(v + 0.5), not round(): the C++ peer
        (PreprocessContext::viewRect) has to land on the same pixel."""
        if self.view is None or self.original_width <= 0 or self.original_height <= 0:
            return None
        width, height = int(self.original_width), int(self.original_height)
        x, y, w, h = self.view
        x0 = min(max(int(np.floor(x + 0.5)), 0), width - 1)
        y0 = min(max(int(np.floor(y + 0.5)), 0), height - 1)
        x1 = min(max(int(np.floor(x + w + 0.5)), x0 + 1), width)
        y1 = min(max(int(np.floor(y + h + 0.5)), y0 + 1), height)
        return x0, y0, x1, y1


@dataclass
class DetectionResult:
    """Base detection result structure."""
    box: List[float] = field(default_factory=list)  # x1, y1, x2, y2
    confidence: float = 0.0
    class_id: int = 0
    class_name: str = ""
    keypoints: Optional[List] = None  # Optional keypoints for face/pose models
    
    def area(self) -> float:
        """Calculate bounding box area."""
        if len(self.box) < 4:
            return 0.0
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])
    
    def iou(self, other: 'DetectionResult') -> float:
        """Calculate intersection over union with another detection."""
        if len(self.box) < 4 or len(other.box) < 4:
            return 0.0
        
        x_left = max(self.box[0], other.box[0])
        y_top = max(self.box[1], other.box[1])
        x_right = min(self.box[2], other.box[2])
        y_bottom = min(self.box[3], other.box[3])
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = self.area() + other.area() - intersection
        
        return intersection / union if union > 0 else 0.0


@dataclass
class Keypoint:
    """Single keypoint with position and confidence."""
    x: float = 0.0
    y: float = 0.0
    confidence: float = 0.0


@dataclass
class PoseResult:
    """
    Pose estimation result structure.
    
    Contains detection box + keypoints for pose estimation models
    like YOLOv5-pose, YOLOv8-pose.
    """
    box: List[float] = field(default_factory=list)  # x1, y1, x2, y2
    confidence: float = 0.0
    class_id: int = 0
    class_name: str = "person"
    keypoints: List[Keypoint] = field(default_factory=list)  # 17 keypoints for COCO
    
    def get_keypoint(self, idx: int) -> Optional[Keypoint]:
        """Get keypoint by index."""
        if 0 <= idx < len(self.keypoints):
            return self.keypoints[idx]
        return None


@dataclass
class InstanceSegResult:
    """
    Instance segmentation result structure.
    
    Contains detection box + per-instance mask for models
    like YOLOv8-seg, Mask R-CNN.
    """
    box: List[float] = field(default_factory=list)  # x1, y1, x2, y2
    confidence: float = 0.0
    class_id: int = 0
    class_name: str = ""
    mask: np.ndarray = field(default_factory=lambda: np.array([]))  # H*W binary mask
    track_id: int = -1  # stable multi-frame id assigned by a tracker (-1 = untracked)


@dataclass
class SegmentationResult:
    """Semantic segmentation result structure."""
    mask: np.ndarray = field(default_factory=lambda: np.array([]))  # H*W mask with class IDs
    width: int = 0
    height: int = 0
    class_ids: List[int] = field(default_factory=list)
    class_names: List[str] = field(default_factory=list)
    # Soft alpha matte in [0,1], for models whose output is a continuous
    # foreground opacity rather than a class map (PP-Matting). `mask` still
    # carries the thresholded 0/1 class map so SemanticSegmentationVisualizer --
    # which reads `mask` as class IDs -- renders it unchanged, while a consumer
    # that wants the real matte (compositing, trimap refinement) has it here
    # instead of having to recover it from a binary image.
    alpha: Optional[np.ndarray] = None


@dataclass
class AnomalyResult:
    """Anomaly-detection response.

    Three producers, and the difference between them matters:

    * :class:`EfficientADPostprocessor` runs the teacher, student and autoencoder
      together and returns EfficientAD's own combination of their disagreements.
      `score` is the raw combination's 99th percentile -- comparable across frames
      for that model set, and NOT to a published MVTec figure, because the reference
      implementation divides by q_st/q_ae quantiles fitted on the training set and a
      .dxnn carries no such constants.
    * :class:`AnomalyFeaturePostprocessor` sees ONE network and no reference, so it
      can only report the magnitude of a feature response.
    * :class:`PatchCorePostprocessor` scores each patch by its squared distance to the
      nearest patch of a memory bank of known-good images. `score` is the largest patch
      score -- comparable across frames for one bank -- and `threshold` the score above
      which the frame is farther from the good set than any good image was.

    For the first two `heatmap` is normalised against its own frame, so that a hot
    region is visible whatever the absolute magnitudes; it is not comparable between
    frames, and `threshold` is 0. PatchCore's `heatmap` is on a fixed scale with
    `threshold` at 0.5.
    """
    heatmap: np.ndarray = field(default_factory=lambda: np.array([]))  # H*W float [0,1]
    score: float = 0.0
    channels: int = 0
    threshold: float = 0.0  # 0: this producer has none


@dataclass
class ClassificationResult:
    """Classification result structure."""
    class_id: int = 0
    class_name: str = ""
    confidence: float = 0.0
    top_k: List[Tuple[int, float]] = field(default_factory=list)


@dataclass
class OBBResult:
    """
    Oriented Bounding Box (OBB) detection result structure.
    
    Uses center-based representation: [cx, cy, w, h, angle]
    where angle is the rotation angle in radians.
    """
    cx: float = 0.0           # Center x coordinate
    cy: float = 0.0           # Center y coordinate
    width: float = 0.0        # Box width (before rotation)
    height: float = 0.0       # Box height (before rotation)
    angle: float = 0.0        # Rotation angle in radians
    confidence: float = 0.0
    class_id: int = 0
    class_name: str = ""


class IPreprocessor(ABC):
    """
    Abstract interface for preprocessors.
    
    Preprocessors transform input images into the format expected by the model.
    """
    
    @abstractmethod
    def process(self, input_image: np.ndarray) -> Tuple[np.ndarray, PreprocessContext]:
        """
        Preprocess an input image for model inference.
        
        Args:
            input_image: Original input image (BGR format)
            
        Returns:
            Tuple of (preprocessed_image, preprocessing_context)
        """
        pass
    
    @abstractmethod
    def get_input_width(self) -> int:
        """Get the expected input width for the model."""
        pass
    
    @abstractmethod
    def get_input_height(self) -> int:
        """Get the expected input height for the model."""
        pass


@dataclass
class EmbeddingResult:
    """Result from embedding models (CLIP, ArcFace, etc.)."""
    embedding: np.ndarray = field(default_factory=lambda: np.array([]))  # L2-normalized feature vector
    model_type: str = ""  # "image_encoder", "text_encoder", "face_embedding"


@dataclass
class GalleryMatch:
    """One ranked hit from a retrieval gallery."""
    rank: int = 0
    score: float = 0.0          # cosine similarity in [-1, 1], higher is nearer
    path: str = ""              # gallery image, repo-relative, for the visualizer
    label: str = ""             # gallery folder name, "" when the set is unlabelled


@dataclass
class RetrievalResult:
    """A query descriptor plus its ranking against a prebuilt gallery.

    This is :class:`EmbeddingResult` with the comparison already done. An embedding
    model alone cannot answer "which place/product/person is this?" -- that needs a
    gallery to rank against -- so image retrieval, visual place recognition and person
    ReID all produce this: the same descriptor, plus the top-k it matched.

    ``embedding`` is kept so that everything which already consumes a descriptor
    (verification, the embedding comparison visualizer) keeps working unchanged.

    ``matches`` is ordered best-first and may be empty: with no gallery loaded the
    postprocessor still returns the descriptor rather than failing, and the visualizer
    then says so instead of drawing an empty strip.
    """
    embedding: np.ndarray = field(default_factory=lambda: np.array([]))
    model_type: str = ""
    matches: List[GalleryMatch] = field(default_factory=list)
    gallery_size: int = 0
    gallery_name: str = ""


@dataclass
class SuperResolutionResult:
    """Result from super-resolution models (ESPCN, etc.)."""
    output_image: np.ndarray = field(default_factory=lambda: np.array([]))  # upscaled HWC uint8
    scale_factor: int = 2


@dataclass
class EnhancedImageResult:
    """Result from image enhancement models (Zero-DCE, etc.)."""
    output_image: np.ndarray = field(default_factory=lambda: np.array([]))  # enhanced HWC uint8


@dataclass
class FaceAlignmentResult:
    """Result from 3D face alignment models (3DDFA, etc.)."""
    params: np.ndarray = field(default_factory=lambda: np.array([]))  # raw 3DMM parameters
    landmarks_2d: np.ndarray = field(default_factory=lambda: np.array([]))  # [68, 2] projected 2D landmarks
    landmarks_3d: np.ndarray = field(default_factory=lambda: np.array([]))  # [68, 3] 3D face landmarks
    pose: List[float] = field(default_factory=list)  # [yaw, pitch, roll] in degrees


@dataclass
class HandLandmarkResult:
    """Result from hand landmark detection models (MediaPipe HandLandmark, etc.)."""
    landmarks: np.ndarray = field(default_factory=lambda: np.array([]))  # [21, 3] hand keypoints (x, y, z)
    confidence: float = 0.0  # hand detection confidence
    handedness: str = "Unknown"  # "Left" or "Right"


class IPostprocessor(ABC):
    """
    Abstract interface for postprocessors.
    
    Postprocessors transform model outputs into usable detection/segmentation results.
    """
    
    @abstractmethod
    def process(self, outputs: List[np.ndarray], ctx: PreprocessContext) -> List[Any]:
        """
        Process model outputs into results.
        
        Args:
            outputs: Model output tensors
            ctx: Preprocessing context for coordinate transformation
            
        Returns:
            List of processed results
        """
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """Get the model name this postprocessor is designed for."""
        pass
