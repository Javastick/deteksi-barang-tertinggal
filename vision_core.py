import cv2
from ultralytics import YOLO
import math
import datetime
import os

def process_video(video_path):
    """
    Menganalisis file video untuk mendeteksi barang tertinggal.

    Args:
        video_path (str): Path menuju file video yang akan diproses.

    Returns:
        dict: Sebuah dictionary berisi data barang tertinggal yang terdeteksi.
    """
    # Konfigurasi & Ambang Batas
    MODEL_PATH = 'yolov8n.pt'
    OUTPUT_IMAGE_DIR = 'left_items_images'
    PERSON_CLASS_ID = 0
    ITEM_CLASS_IDS = [24, 26, 28]  # Ransel, tas tangan, koper
    DISTANCE_THRESHOLD = 200
    LEFT_ITEM_THRESHOLD = 100

    # Inisialisasi
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(video_path)
    os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)

    item_associations = {}
    item_timers = {}
    left_items = {}
    frame_counter = 0

    if not cap.isOpened():
        print(f"Error: Tidak bisa membuka video di path: {video_path}")
        return {}

    while True:
        success, frame = cap.read()
        if not success:
            break
        
        frame_counter += 1

        # Pratinjau & Pelacakan
        (h, w) = frame.shape[:2]
        target_width = 640
        ratio = target_width / float(w)
        target_height = int(h * ratio)
        resized_frame = cv2.resize(frame, (target_width, target_height))
        
        results = model.track(
            resized_frame, 
            persist=True, 
            classes=[PERSON_CLASS_ID] + ITEM_CLASS_IDS
        )
        
        if results[0].boxes is None or results[0].boxes.id is None:
            continue

        # Ekstraksi data dari hasil pelacakan
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        ids = results[0].boxes.id.cpu().numpy().astype(int).tolist()
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        
        current_person_ids = set()
        current_item_ids = set()
        associated_items_in_frame = set()

        people = []
        items = []
        for box, id, cls in zip(boxes, ids, classes):
            if cls == PERSON_CLASS_ID:
                people.append({'id': id, 'box': box})
                current_person_ids.add(id)
            else:
                items.append({'id': id, 'box': box})
                current_item_ids.add(id)

        # Logika Asosiasi Orang-Barang
        for item in items:
            min_dist = float('inf')
            assoc_person_id = None
            item_center_x = (item['box'][0] + item['box'][2]) / 2
            item_center_y = (item['box'][1] + item['box'][3]) / 2

            for person in people:
                person_center_x = (person['box'][0] + person['box'][2]) / 2
                person_center_y = (person['box'][1] + person['box'][3]) / 2
                dist = math.hypot(item_center_x - person_center_x, item_center_y - person_center_y)
                
                if dist < min_dist:
                    min_dist = dist
                    assoc_person_id = person['id']
            
            if min_dist < DISTANCE_THRESHOLD:
                if assoc_person_id not in item_associations:
                    item_associations[assoc_person_id] = []
                if item['id'] not in item_associations[assoc_person_id]:
                    item_associations[assoc_person_id].append(item['id'])
                associated_items_in_frame.add(item['id'])
        
        # Logika Timer Barang Tertinggal
        lonely_items = current_item_ids - associated_items_in_frame
        for item_id in lonely_items:
            if item_id not in item_timers:
                item_timers[item_id] = frame_counter

        for item_id in associated_items_in_frame:
            if item_id in item_timers:
                del item_timers[item_id]

        for item_id, start_frame in list(item_timers.items()):
            if frame_counter - start_frame > LEFT_ITEM_THRESHOLD:
                if item_id not in left_items:
                    item_box = next((item['box'] for item in items if item['id'] == item_id), None)
                    if item_box is not None:
                        x1, y1, x2, y2 = [int(coord / ratio) for coord in item_box]
                        cropped_image = frame[y1:y2, x1:x2]
                        
                        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        image_filename = f"item_{item_id}_{timestamp_str}.jpg"
                        image_path = os.path.join(OUTPUT_IMAGE_DIR, image_filename)
                        cv2.imwrite(image_path, cropped_image)
                        
                        left_items[item_id] = {
                            "timestamp": datetime.datetime.now().isoformat(),
                            "image_path": image_path
                        }
                    del item_timers[item_id]

    cap.release()
    return left_items