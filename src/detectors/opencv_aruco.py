import cv2
import numpy as np


class OpenCVDetector:
    def __init__(self, dictionary_id=cv2.aruco.DICT_4X4_50, subpix=True, keep_rejected=False):
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        params = cv2.aruco.DetectorParameters()
        if subpix:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.keep_rejected = keep_rejected

    def detect(self, image):
        corners, ids, rejected = self.detector.detectMarkers(image)
        markers = []
        if ids is not None:
            for quad, marker_id in zip(corners, ids.flatten()):
                # (1, 4, 2) float32 -> (4, 2) float64 like our labels
                points = quad.reshape(4, 2).astype(np.float64)
                # opencv has no confidence, so every detection gets 1.0
                markers.append({"corners": points, "id": int(marker_id), "score": 1.0})
        if self.keep_rejected:
            for quad in rejected:
                # squares that failed decoding; score 0 so real detections match first
                points = quad.reshape(4, 2).astype(np.float64)
                markers.append({"corners": points, "id": -1, "score": 0.0})
        return markers


if __name__ == "__main__":
    image = cv2.imread("data/synthetic_v1/images/00000.png", cv2.IMREAD_GRAYSCALE)
    for marker in OpenCVDetector().detect(image):
        print(marker["id"], marker["corners"].round(1).tolist())