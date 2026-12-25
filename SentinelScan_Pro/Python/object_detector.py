"""CPU ONNX Runtime wrapper for the Apache-2.0 OpenCV Zoo YOLOX-S model."""
import time

import cv2
import numpy as np

from config import DETECTOR_CONFIDENCE, DETECTOR_NMS_THRESHOLD


COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


class YoloXOnnxDetector:
    """YOLOX-S 640x640 detector; preprocessing follows the OpenCV Zoo reference demo."""

    INPUT_SIZE = (640, 640)
    STRIDES = (8, 16, 32)

    def __init__(self, model_path, confidence=DETECTOR_CONFIDENCE,
                 nms_threshold=DETECTOR_NMS_THRESHOLD,
                 intra_op_threads=2):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(intra_op_threads))
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].shape != [1, 3, 640, 640]
                or inputs[0].type != "tensor(float)"):
            raise ValueError("YOLOX-S expects one float32 input with shape [1, 3, 640, 640]")
        if (len(outputs) != 1 or outputs[0].shape != [1, 8400, 85]
                or outputs[0].type != "tensor(float)"):
            raise ValueError("YOLOX-S expects one float32 output with shape [1, 8400, 85]")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self.confidence = float(confidence)
        self.nms_threshold = float(nms_threshold)
        if not 0.0 <= self.confidence <= 1.0 or not 0.0 <= self.nms_threshold <= 1.0:
            raise ValueError("Confidence and NMS thresholds must be between 0 and 1")
        grids = []
        expanded_strides = []
        for stride in self.STRIDES:
            size = self.INPUT_SIZE[0] // stride
            xv, yv = np.meshgrid(np.arange(size), np.arange(size))
            grids.append(np.stack((xv, yv), axis=2).reshape(1, -1, 2))
            expanded_strides.append(np.full((1, size * size, 1), stride))
        self.grids = np.concatenate(grids, axis=1)
        self.expanded_strides = np.concatenate(expanded_strides, axis=1)

    def set_confidence(self, value):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1")
        self.confidence = value

    def set_nms_threshold(self, value):
        value = float(value)
        if not 0.1 <= value <= 0.9:
            raise ValueError("NMS threshold must be between 0.1 and 0.9")
        self.nms_threshold = value

    @staticmethod
    def _letterbox(rgb_image):
        height, width = rgb_image.shape[:2]
        scale = min(640 / height, 640 / width)
        resized = cv2.resize(
            rgb_image, (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        canvas = np.full((640, 640, 3), 114.0, dtype=np.float32)
        canvas[:resized.shape[0], :resized.shape[1]] = resized
        return canvas, scale

    @staticmethod
    def _unletterbox_box(box, scale, source_shape):
        """Map an unclipped model-space xywh box to clipped source coordinates."""
        raw_x, raw_y, box_width, box_height = map(float, box)
        source_h, source_w = source_shape
        left = max(0.0, min(float(source_w), raw_x / scale))
        top = max(0.0, min(float(source_h), raw_y / scale))
        right = max(left, min(float(source_w), (raw_x + box_width) / scale))
        bottom = max(top, min(float(source_h), (raw_y + box_height) / scale))
        return left, top, right - left, bottom - top

    def infer(self, bgr_image):
        """Return class, confidence, and source-frame xywh boxes with timing."""
        import time

        if bgr_image is None or getattr(bgr_image, "size", 0) == 0:
            raise ValueError("Detector input image is empty")
        if len(bgr_image.shape) != 3 or bgr_image.shape[2] != 3:
            raise ValueError("Detector input must be a three-channel BGR image")
        started = time.perf_counter()
        preprocess_started = time.perf_counter()
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        input_image, scale = self._letterbox(rgb)
        tensor = np.transpose(input_image, (2, 0, 1))[None, ...].astype(np.float32)
        preprocessing_ms = (time.perf_counter() - preprocess_started) * 1000.0
        inference_started = time.perf_counter()
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        onnx_ms = (time.perf_counter() - inference_started) * 1000.0
        postprocess_started = time.perf_counter()
        self._last_nms_ms = 0.0
        detections = self._postprocess(output)
        postprocessing_ms = (time.perf_counter() - postprocess_started) * 1000.0
        converted = []
        for x, y, width, height, score, class_id in detections:
            class_id = int(class_id)
            if 0 <= class_id < len(COCO_CLASSES) and np.isfinite(score):
                x, y, width, height = self._unletterbox_box(
                    (x, y, width, height), scale, bgr_image.shape[:2]
                )
                converted.append({
                    "class": COCO_CLASSES[class_id],
                    "confidence": float(score),
                    "box_xywh": [x, y, width, height],
                })
        return {
            "detections": converted,
            "inference_ms": (time.perf_counter() - started) * 1000.0,
            "preprocessing_ms": preprocessing_ms,
            "onnx_ms": onnx_ms,
            "postprocessing_ms": postprocessing_ms,
            "nms_ms": self._last_nms_ms,
            "runtime": "ONNX Runtime CPUExecutionProvider",
        }

    def _postprocess(self, model_output):
        self._last_nms_ms = 0.0
        predictions = np.asarray(model_output)
        if predictions.ndim == 3:
            predictions = predictions[0]
        expected = self.grids.shape[1]
        if predictions.ndim != 2 or predictions.shape[0] != expected or predictions.shape[1] < 85:
            raise ValueError(f"Unexpected YOLOX output shape: {predictions.shape}")
        decoded = predictions.astype(np.float32, copy=True)
        decoded[:, :2] = (decoded[:, :2] + self.grids[0]) * self.expanded_strides[0]
        with np.errstate(over="ignore", invalid="ignore"):
            decoded[:, 2:4] = np.exp(decoded[:, 2:4]) * self.expanded_strides[0]
        scores_by_class = decoded[:, 4:5] * decoded[:, 5:]
        scores = np.max(scores_by_class, axis=1)
        class_ids = np.argmax(scores_by_class, axis=1)
        valid = np.isfinite(scores) & np.all(np.isfinite(decoded[:, :4]), axis=1)
        candidate_indices = np.flatnonzero((scores >= self.confidence) & valid)
        if candidate_indices.size == 0:
            return []
        boxes = decoded[candidate_indices, :4]
        xywh = np.empty_like(boxes)
        xywh[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
        xywh[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
        xywh[:, 2:4] = boxes[:, 2:4]
        scores = scores[candidate_indices]
        class_ids = class_ids[candidate_indices]
        keep = []
        nms_ms = 0.0
        for class_id in np.unique(class_ids):
            same_class = np.flatnonzero(class_ids == class_id)
            nms_started = time.perf_counter()
            selected = cv2.dnn.NMSBoxes(
                xywh[same_class].tolist(), scores[same_class].tolist(),
                self.confidence, self.nms_threshold,
            )
            nms_ms += (time.perf_counter() - nms_started) * 1000.0
            # OpenCV indices address the per-class subset, not the full candidate
            # list. Map them back before indexing boxes/scores/class_ids.
            keep.extend(int(same_class[int(index)])
                        for index in np.asarray(selected).reshape(-1))
        self._last_nms_ms = nms_ms
        if not keep:
            return []
        return [(*xywh[i], scores[i], class_ids[i]) for i in keep]


class NanoDetOnnxDetector:
    """OpenCV Zoo NanoDet-Plus ONNX adapter using the existing ONNX Runtime CPU."""

    INPUT_SIZE = (416, 416)
    STRIDES = (8, 16, 32)
    REG_MAX = 7
    MEAN_BGR = np.array([103.53, 116.28, 123.675], dtype=np.float32)
    STD_BGR = np.array([57.375, 57.12, 58.395], dtype=np.float32)

    def __init__(self, model_path, confidence=DETECTOR_CONFIDENCE,
                 nms_threshold=DETECTOR_NMS_THRESHOLD, intra_op_threads=1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(intra_op_threads))
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"NanoDet expects one input tensor; model has {len(inputs)}")
        input_meta = inputs[0]
        if input_meta.shape != [1, 3, 416, 416] or input_meta.type != "tensor(float)":
            raise ValueError(
                f"Incompatible NanoDet input: shape={input_meta.shape}, type={input_meta.type}; "
                "expected float32 [1, 3, 416, 416]"
            )
        self.input_name = input_meta.name
        output_meta = self.session.get_outputs()
        expected_sizes = {2704, 676, 169}
        if len(output_meta) != 6:
            raise ValueError(f"NanoDet expects six output tensors; model has {len(output_meta)}")
        output_shapes = []
        for output in output_meta:
            shape = output.shape
            if (output.type != "tensor(float)" or len(shape) != 3 or shape[0] != 1
                    or shape[1] not in expected_sizes or shape[2] not in
                    (len(COCO_CLASSES), 4 * (self.REG_MAX + 1))):
                raise ValueError(
                    f"Incompatible NanoDet output {output.name}: shape={shape}, type={output.type}"
                )
            output_shapes.append((shape[1], shape[2]))
        for size in expected_sizes:
            if output_shapes.count((size, len(COCO_CLASSES))) != 1 or output_shapes.count(
                    (size, 4 * (self.REG_MAX + 1))) != 1:
                raise ValueError(f"NanoDet outputs do not match expected stride level {size}")
        self.output_names = [item.name for item in output_meta]
        self.confidence = float(confidence)
        self.nms_threshold = float(nms_threshold)
        if not 0.0 <= self.confidence <= 1.0 or not 0.0 <= self.nms_threshold <= 1.0:
            raise ValueError("Confidence and NMS thresholds must be between 0 and 1")
        self.anchors = {}
        for stride in self.STRIDES:
            side = self.INPUT_SIZE[0] // stride
            shift = np.arange(side, dtype=np.float32) * stride
            xv, yv = np.meshgrid(shift, shift)
            self.anchors[side * side] = np.column_stack((
                xv.reshape(-1) + 0.5 * (stride - 1),
                yv.reshape(-1) + 0.5 * (stride - 1),
            ))
        self.project = np.arange(self.REG_MAX + 1, dtype=np.float32)

    @staticmethod
    def _letterbox(image):
        height, width = image.shape[:2]
        scale = min(416.0 / height, 416.0 / width)
        resized_w = max(1, int(width * scale))
        resized_h = max(1, int(height * scale))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((416, 416, 3), 114.0, dtype=np.float32)
        canvas[:resized_h, :resized_w] = resized.astype(np.float32)
        return canvas, scale

    def set_confidence(self, value):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1")
        self.confidence = value

    def set_nms_threshold(self, value):
        value = float(value)
        if not 0.1 <= value <= 0.9:
            raise ValueError("NMS threshold must be between 0.1 and 0.9")
        self.nms_threshold = value

    def infer(self, bgr_image):
        import time

        if bgr_image is None or getattr(bgr_image, "size", 0) == 0:
            raise ValueError("Detector input image is empty")
        if len(bgr_image.shape) != 3 or bgr_image.shape[2] != 3:
            raise ValueError("Detector input must be a three-channel BGR image")
        started = time.perf_counter()
        preprocess_started = time.perf_counter()
        padded, scale = self._letterbox(bgr_image)
        normalized = (padded - self.MEAN_BGR) / self.STD_BGR
        tensor = np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32)
        preprocessing_ms = (time.perf_counter() - preprocess_started) * 1000.0
        inference_started = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        onnx_ms = (time.perf_counter() - inference_started) * 1000.0
        postprocess_started = time.perf_counter()
        self._last_nms_ms = 0.0
        detections = self._postprocess(outputs, scale, bgr_image.shape[:2])
        postprocessing_ms = (time.perf_counter() - postprocess_started) * 1000.0
        return {
            "detections": detections,
            "inference_ms": (time.perf_counter() - started) * 1000.0,
            "preprocessing_ms": preprocessing_ms,
            "onnx_ms": onnx_ms,
            "postprocessing_ms": postprocessing_ms,
            "nms_ms": self._last_nms_ms,
            "runtime": "ONNX Runtime CPUExecutionProvider",
            "model": "NanoDet-Plus 416",
        }

    def _postprocess(self, outputs, scale, source_shape):
        self._last_nms_ms = 0.0
        class_outputs = []
        box_outputs = []
        for output in outputs:
            values = np.asarray(output, dtype=np.float32)
            if values.ndim == 3 and values.shape[0] == 1:
                values = values[0]
            if values.ndim != 2 or not np.all(np.isfinite(values)):
                raise ValueError(f"Unexpected NanoDet output shape/data: {values.shape}")
            if values.shape[1] == len(COCO_CLASSES):
                class_outputs.append(values)
            elif values.shape[1] == 4 * (self.REG_MAX + 1):
                box_outputs.append(values)
            else:
                raise ValueError(f"Unexpected NanoDet output shape: {values.shape}")

        if len(class_outputs) != len(self.STRIDES) or len(box_outputs) != len(self.STRIDES):
            raise ValueError("NanoDet output tensors do not contain three score/box levels")
        levels = []
        for class_scores in class_outputs:
            matching = [boxes for boxes in box_outputs if boxes.shape[0] == class_scores.shape[0]]
            if len(matching) != 1 or class_scores.shape[0] not in self.anchors:
                raise ValueError("NanoDet score and box levels do not match expected strides")
            levels.append((self.anchors[class_scores.shape[0]], class_scores, matching[0]))

        all_boxes, all_scores, all_classes = [], [], []
        for anchors, class_scores, distributions in levels:
            # Softmax over the eight DFL bins, then project each side distance.
            distributions = distributions.reshape(-1, 4, self.REG_MAX + 1)
            distributions = distributions - distributions.max(axis=2, keepdims=True)
            probabilities = np.exp(distributions)
            probabilities /= np.maximum(probabilities.sum(axis=2, keepdims=True), 1e-12)
            distances = np.sum(probabilities * self.project, axis=2)
            stride = self.INPUT_SIZE[0] / round(np.sqrt(len(anchors)))
            distances *= stride
            x1 = anchors[:, 0] - distances[:, 0]
            y1 = anchors[:, 1] - distances[:, 1]
            x2 = anchors[:, 0] + distances[:, 2]
            y2 = anchors[:, 1] + distances[:, 3]
            boxes = np.column_stack((x1, y1, x2 - x1, y2 - y1))
            best_classes = np.argmax(class_scores, axis=1)
            best_scores = np.max(class_scores, axis=1)
            valid = np.isfinite(best_scores) & (best_scores >= self.confidence)
            if np.any(valid):
                all_boxes.extend(boxes[valid])
                all_scores.extend(best_scores[valid])
                all_classes.extend(best_classes[valid])
        if not all_boxes:
            return []

        boxes = np.asarray(all_boxes, dtype=np.float32)
        scores = np.asarray(all_scores, dtype=np.float32)
        class_ids = np.asarray(all_classes, dtype=np.int32)
        keep = []
        nms_ms = 0.0
        for class_id in np.unique(class_ids):
            indices = np.flatnonzero(class_ids == class_id)
            nms_started = time.perf_counter()
            selected = cv2.dnn.NMSBoxes(
                boxes[indices].tolist(), scores[indices].tolist(),
                self.confidence, self.nms_threshold,
            )
            nms_ms += (time.perf_counter() - nms_started) * 1000.0
            keep.extend(int(indices[int(index)]) for index in np.asarray(selected).reshape(-1))
        self._last_nms_ms = nms_ms

        source_h, source_w = source_shape
        result = []
        for index in keep:
            x, y, width, height = (float(value / scale) for value in boxes[index])
            x1 = max(0.0, min(float(source_w), x))
            y1 = max(0.0, min(float(source_h), y))
            x2 = max(x1, min(float(source_w), x + width))
            y2 = max(y1, min(float(source_h), y + height))
            class_id = int(class_ids[index])
            if x2 > x1 and y2 > y1:
                result.append({
                    "class": COCO_CLASSES[class_id],
                    "confidence": float(scores[index]),
                    "box_xywh": [x1, y1, x2 - x1, y2 - y1],
                })
        return result
