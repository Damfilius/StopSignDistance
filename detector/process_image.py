# import necessary libraries
import cv2
from pathlib import Path
from ultralytics import YOLO
from ultralytics.engine.results import Results
import numpy as np


class StopSignDetector:
    def __init__(self):
        self.detector = YOLO("./model/traffic_sign_detector.pt", task="detect")

    @staticmethod
    def get_stop_signs(detections):
        stop_signs = []
        for detection in detections:
            detection = detection.cpu().numpy()
            class_ids = detection.boxes.cls
            class_names = np.array([detection.name[id] for id in class_ids])
            stop_inds = np.argwhere(class_names == "stop").flatten()
            stop_boxes = detection.boxes.xyxy[stop_inds]
            stop_signs.append(stop_boxes)
            # stop_probs = detection.probs.numpy()[stop_inds]
            # stop_signs.append([stop_boxes, stop_probs])

        return stop_signs

    def __call__(self, img) -> list:
        """
        Returns stop-signs bounding boxes in xyxy format
        """
        detections = self.detector.predict(img)
        return self.get_stop_signs(detections); 

    def plot(self, img_path: Path):
        image = cv2.imread(img_path)
        detections = self.detector.predict(image)
        for detection in detections:
            detection.plot()
        return

    def visualize_out(self, img_path: Path):
        image = cv2.imread(img_path)
        detections = self.detector.predict(image)
        for detection in detections:
            # Get class indices and class names
            class_ids = detection.boxes.cls  # cls stores the class IDs

            # Iterate over bounding boxes
            for i, bbox in enumerate(detection.boxes):
                # Get the bounding box coordinates
                x1, y1, x2, y2 = bbox.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # Draw the bounding box
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)

                # Get class name using the class ID
                class_id = int(class_ids[i])
                class_name = detection.names[
                    class_id
                ]  # detection.names holds the class names

                # Display the class name on the image
                #   cv2.putText(
                #       image,
                #       class_name,
                #       (x1, y1 - 10),
                #       cv2.FONT_HERSHEY_SIMPLEX,
                #       0.9,
                #       (0, 255, 0),
                #       2,
                #   )

                # Show the image with detection
                cv2.imshow("Detected", image)

                # Break on 'q' key
                if cv2.waitKey(10000) & 0xFF == ord("q"):
                    break
