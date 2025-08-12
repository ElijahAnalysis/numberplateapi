from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from paddleocr import PaddleOCR
import cv2
import numpy as np
import re

# Mapping for Kazakhstan region codes
KZ_REGION_CODES = {
    "01": "город Астана (Нур-Султан)",
    "02": "город Алматы",
    "03": "Акмолинская область",
    "04": "Актюбинская область",
    "05": "Алматинская область",
    "06": "Атырауская область",
    "07": "Западно-Казахстанская область",
    "08": "Жамбылская область",
    "09": "Карагандинская область",
    "10": "Костанайская область",
    "11": "Кызылординская область",
    "12": "Мангистауская область",
    "13": "Южно-Казахстанская область",
    "14": "Павлодарская область",
    "15": "Северо-Казахстанская область",
    "16": "Восточно-Казахстанская область",
    "17": "город Шымкент",
    "18": "Абайская область",
    "19": "Жетысуская область",
    "20": "Улытауская область"
}


class NumberPlateDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def predict(self, image):
        predictions = self.model.predict(image)
        bounding_boxes = []

        for result in predictions:
            boxes = result.boxes.xyxy.cpu().numpy()
            for box in boxes:
                bounding_boxes.append(box)
        return bounding_boxes


class OCR:
    def __init__(self):
        self.model = PaddleOCR()

    def get_text(self, image):
        prediction = self.model.predict(input=image)
        detections = []
        for text_result in prediction:
            detections.append(text_result['rec_texts'])
        return detections


# Initialize models
yolov8_number_plate = NumberPlateDetector(
    model_path=r"C:\Users\User\Downloads\yolov8-license-plate-detector-pytorch-default-v1\best.pt"
)
ocr = OCR()

app = FastAPI()

@app.post('/analyze_image')
async def analyze_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    np_img = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    boxes = yolov8_number_plate.predict(img)
    results = []

    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        plate_crop = img[y1:y2, x1:x2]

        text_predictions = ocr.get_text(plate_crop)

        # Last 2 digits for region
        region_code = None
        region_name = None

        for raw_text in text_predictions:
            # If the OCR line is a list like ["986AAQ07", "KZ"] → take the first element
            if isinstance(raw_text, list) and len(raw_text) > 0:
                plate_candidate = raw_text[0]
            else:
                plate_candidate = str(raw_text)

            # Extract last 2 digits only from plate-like text
            match = re.search(r"(\d{2})$", plate_candidate)
            if match:
                region_code = match.group(1)
                region_name = KZ_REGION_CODES.get(region_code, "Неизвестный регион")
                break

        results.append({
            "bbox": [x1, y1, x2, y2],
            "text": text_predictions,
            "region_code": region_code,
            "region_name": region_name
        })

    return {"detections": results}














