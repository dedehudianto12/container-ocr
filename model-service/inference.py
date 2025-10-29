import cv2
import numpy as np
import logging
from preprocess import crop_image

logger = logging.getLogger(__name__)

def extract_container_numbers(image_path: str, model, ocr):
    """
    Extract container numbers using pre-loaded models.
    
    Args:
        image_path: Path to the image file
        model: Pre-loaded YOLO model (passed from main.py)
        ocr: Pre-loaded OCR model (passed from main.py)
    
    Returns:
        str: Extracted container numbers separated by spaces
    """
    try:
        # Validate inputs
        if model is None or ocr is None:
            raise ValueError("Models are not loaded")
        
        # Run YOLO detection with verbose=False to reduce logs
        results = model.predict(
            source=image_path,
            conf=0.25,
            verbose=False,
            device='cuda' if model.device.type == 'cuda' else 'cpu'
        )
        
        final_extracted_text = ""

        for result in results:
            # Read image
            img = cv2.imread(result.path)
            if img is None:
                logger.error(f"Failed to read image: {result.path}")
                continue
            
            container_boxes = []

            # Extract container number boxes
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls_id]

                if label == "container_number":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Validate box coordinates
                    if x1 < x2 and y1 < y2:
                        container_boxes.append({
                            "coords": (x1, y1, x2, y2),
                            "conf": conf,
                            "x1": x1
                        })
                        logger.debug(f"Detected container box: ({x1},{y1},{x2},{y2}) conf={conf:.2f}")

            # Sort boxes left to right
            container_boxes.sort(key=lambda b: b["x1"])
            
            logger.info(f"Found {len(container_boxes)} container number(s)")

            # Process each detected container number
            for idx, box_info in enumerate(container_boxes):
                try:
                    x1, y1, x2, y2 = box_info["coords"]
                    
                    # Crop the region
                    cropped = crop_image(img, (x1, y1, x2, y2))
                    
                    if cropped is None or cropped.size == 0:
                        logger.warning(f"Invalid crop for box {idx}")
                        continue
                    
                    # Run OCR on cropped region
                    ocr_result = ocr.predict(cropped)

                    extracted_text = ""
                    if ocr_result and len(ocr_result) > 0:
                        # Handle different OCR result formats
                        if isinstance(ocr_result[0], dict):
                            rec_texts = ocr_result[0].get('rec_texts', [])
                            for text_part in rec_texts:
                                if text_part:
                                    extracted_text += text_part.strip() + " "
                        elif isinstance(ocr_result[0], list):
                            for line in ocr_result[0]:
                                if len(line) >= 2 and line[1] and len(line[1]) >= 1:
                                    extracted_text += line[1][0].strip() + " "
                    
                    if extracted_text.strip():
                        logger.info(f"Box {idx}: '{extracted_text.strip()}'")
                        final_extracted_text += extracted_text.strip() + " "
                    else:
                        logger.warning(f"Box {idx}: No text extracted")
                
                except Exception as box_error:
                    logger.error(f"Error processing box {idx}: {str(box_error)}")
                    continue

        result = final_extracted_text.strip()
        if not result:
            logger.warning("No container numbers extracted from image")
            return ""
        
        logger.info(f"Final result: '{result}'")
        return result
    
    except Exception as e:
        logger.error(f"Error in extract_container_numbers: {str(e)}")
        raise  # Re-raise to be handled by FastAPI