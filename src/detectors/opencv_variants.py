import cv2
import numpy as np

REFINE = {
    "none": cv2.aruco.CORNER_REFINE_NONE,
    "subpix": cv2.aruco.CORNER_REFINE_SUBPIX,
    "contour": cv2.aruco.CORNER_REFINE_CONTOUR,
    "apriltag": cv2.aruco.CORNER_REFINE_APRILTAG,
}

# the opencv rows of the results table; "default" is the frozen baseline
VARIANTS = {
    "opencv": {},
    # the frame rule from opencv 4.12 on drops whole groups of squares, see docs/01-problem-review.md
    "opencv_border0": {"minDistanceToBorder": 0},
    "opencv_apriltag": {"refine": "apriltag"},
    "opencv_aruco3": {"useAruco3Detection": True},
}


class OpenCVVariant:
    def __init__(self, refine="subpix", keep_rejected=False, **params):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        settings = cv2.aruco.DetectorParameters()
        settings.cornerRefinementMethod = REFINE[refine]
        for name, value in params.items():
            if not hasattr(settings, name):
                # a typo here would silently test the default detector
                raise AttributeError(f"opencv has no detector parameter {name!r}")
            setattr(settings, name, value)
        self.detector = cv2.aruco.ArucoDetector(dictionary, settings)
        self.keep_rejected = keep_rejected
        # opencv 5 can say how clean each read was; older versions can't
        self.has_confidence = hasattr(self.detector, "detectMarkersWithConfidence")

    def detect(self, image):
        if self.has_confidence:
            corners, ids, confidence, rejected = self.detector.detectMarkersWithConfidence(image)
        else:
            corners, ids, rejected = self.detector.detectMarkers(image)
            confidence = None
        markers = []
        if ids is not None:
            scores = np.ones(len(ids)) if confidence is None else np.asarray(confidence).flatten()
            for quad, marker_id, score in zip(corners, ids.flatten(), scores):
                points = quad.reshape(4, 2).astype(np.float64)
                markers.append({"corners": points, "id": int(marker_id), "score": float(score)})
        if self.keep_rejected:
            for quad in rejected:
                points = quad.reshape(4, 2).astype(np.float64)
                markers.append({"corners": points, "id": -1, "score": 0.0})
        return markers


def make(name, keep_rejected=False):
    return OpenCVVariant(keep_rejected=keep_rejected, **VARIANTS[name])
