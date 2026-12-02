import cv2
import logging

logger = logging.getLogger(__name__)

class FaceProcessor:
    """Face detection and blurring for privacy"""
    
    def __init__(self):
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            logger.warning(f"Failed to load Haar cascade from {cascade_path}")
        
    def process_faces(self, image, blur_faces=True, source=None):
        """Process faces in image - blur for privacy.
        
        FIX #5 — the blue rectangle is no longer drawn when blur_faces=True (it
        de-anonymises the person by marking their face location). The bounding box
        is only drawn when blur_faces=False so operators can see detection quality.
        """
        if self.face_cascade.empty() or image is None or image.size == 0:
            return (cv2.GaussianBlur(image, (99, 99), 30) if blur_faces and image is not None and image.size else image), []

        try:
            h_img, w_img = image.shape[:2]
            gray = cv2.cvtColor(image if source is None else source, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))
            
            face_info = []
            processed_image = image.copy()
            
            for (x, y, w, h) in faces:
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(w_img, int(x + w)), min(h_img, int(y + h))
                if x2 <= x1 or y2 <= y1:
                    continue

                if blur_faces:
                    face_roi = processed_image[y1:y2, x1:x2]
                    if face_roi.size > 0:
                        blurred_face = cv2.GaussianBlur(face_roi, (99, 99), 30)
                        processed_image[y1:y2, x1:x2] = blurred_face
                else:
                    cv2.rectangle(processed_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                face_info.append({'bbox': [x1, y1, x2 - x1, y2 - y1]})
            
            return processed_image, face_info
        except Exception as e:
            logger.error(f"Error processing faces: {e}")
            return (cv2.GaussianBlur(image, (99, 99), 30) if blur_faces and image is not None and image.size else image), []

