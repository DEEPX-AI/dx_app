"""Carry resolved Python YOLO decoding settings into the C++ binding."""


def configure_yolo_binding(post, factory, input_width, input_height):
    # The resolved processor includes config overrides and custom factories,
    # not just the top-level thresholds in factory.config.
    reference = factory.create_postprocessor(input_width, input_height)
    anchors = getattr(reference, "ANCHORS", None)
    if anchors is not None:
        post.set_anchors({int(s): [(int(w), int(h)) for w, h in rows]
                          for s, rows in anchors.items()})
    coding = getattr(reference, "box_coding", "yolov5")
    if hasattr(post, "set_box_coding"):
        post.set_box_coding(coding)
    elif coding != "yolov5":
        raise ValueError("binding does not support box coding: " + coding)


def convert_original_instance_masks(result_tuple, ctx=None):
    """Keep native original-size masks and leave input-space boxes for the runner.

    Unlike probability-mask adapters, this does not resize, crop or refine masks.
    It also preserves detections whose masks are empty after refinement.
    """
    import numpy as np
    from ..base import InstanceSegResult

    detections, masks = result_tuple
    if len(detections) != len(masks):
        raise ValueError("original-mask result must contain one mask per detection")
    results = []
    for det, mask in zip(detections, masks):
        binary = np.asarray(mask)
        if ctx is not None and binary.shape != (ctx.original_height, ctx.original_width):
            raise ValueError("original-mask result does not match this frame's image size")
        results.append(InstanceSegResult(
            box=[float(value) for value in det[:4]],
            confidence=float(det[4]), class_id=int(det[5]), class_name="segment",
            mask=(binary > 0).astype(np.uint8),
        ))
    return results
