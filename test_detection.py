# Import library yang diperlukan
import cv2
from ultralytics import YOLO
import math
import json # BARU: Untuk menyimpan hasil ke file JSON
import datetime # BARU: Untuk mendapatkan timestamp
import os # BARU: Untuk membuat direktori

# --- KONFIGURASI ---
MODEL_PATH = 'yolov8n.pt'
VIDEO_PATH = 'videos/test4.mp4'
OUTPUT_IMAGE_DIR = 'left_items_images' # Folder untuk menyimpan gambar barang tertinggal

# Definisikan ID kelas yang relevan
PERSON_CLASS_ID = 0
ITEM_CLASS_IDS = [24, 26, 28] # backpack, handbag, suitcase

# Ambang batas
DISTANCE_THRESHOLD = 200  # Jarak maksimum untuk asosiasi (dalam piksel)
LEFT_ITEM_THRESHOLD = 100 # Jumlah frame sebelum barang dianggap tertinggal

# --- Inisialisasi ---
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

# Buat direktori output jika belum ada
os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)

# Struktur data untuk logika
item_associations = {}    # {person_id: [item_id_1, ...]}
item_timers = {}          # {item_id: start_frame_count}
left_items = {}           # {item_id: {data}}
frame_counter = 0

if not cap.isOpened():
    print("Error: Tidak bisa membuka video.")
    exit()

while True:
    success, frame = cap.read()
    if not success:
        break
    
    frame_counter += 1

    # Optimisasi & Tracking
    (h, w) = frame.shape[:2]
    target_width = 640
    ratio = target_width / float(w)
    target_height = int(h * ratio)
    resized_frame = cv2.resize(frame, (target_width, target_height))
    
    results = model.track(resized_frame, persist=True, classes=[PERSON_CLASS_ID] + ITEM_CLASS_IDS)

    # --- LOGIKA INTI MINGGU 5 ---
    
    current_person_ids = set()
    current_item_ids = set()
    associated_items_in_frame = set()

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        ids = results[0].boxes.id.cpu().numpy().astype(int).tolist()
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        
        # 1. Update Asosiasi & Kumpulkan ID yang terlihat
        people = []
        items = []
        for box, id, cls in zip(boxes, ids, classes):
            if cls == PERSON_CLASS_ID:
                people.append({'id': id, 'box': box})
                current_person_ids.add(id)
            else:
                items.append({'id': id, 'box': box})
                current_item_ids.add(id)

        for item in items:
            # ... (Logika asosiasi dari minggu 4, sedikit dimodifikasi) ...
            # (kode ini sengaja disingkat untuk fokus pada logika baru)
            min_dist = float('inf')
            assoc_person_id = None
            for person in people:
                # ... (perhitungan jarak)
                dist = math.sqrt(((item['box'][0]+item['box'][2])/2 - (person['box'][0]+person['box'][2])/2)**2 + ((item['box'][1]+item['box'][3])/2 - (person['box'][1]+person['box'][3])/2)**2)
                if dist < min_dist:
                    min_dist = dist
                    assoc_person_id = person['id']
            
            if min_dist < DISTANCE_THRESHOLD:
                if assoc_person_id not in item_associations:
                    item_associations[assoc_person_id] = []
                if item['id'] not in item_associations[assoc_person_id]:
                    item_associations[assoc_person_id].append(item['id'])
                associated_items_in_frame.add(item['id'])

        # 2. Kelola Timer untuk barang yang "sendirian"
        lonely_items = current_item_ids - associated_items_in_frame
        
        for item_id in lonely_items:
            if item_id not in item_timers:
                item_timers[item_id] = frame_counter # Mulai timer

        for item_id in associated_items_in_frame:
            if item_id in item_timers:
                del item_timers[item_id] # Hentikan timer jika kembali berasosiasi

        # 3. Periksa Timer dan Trigger Peringatan
        for item_id, start_frame in list(item_timers.items()):
            if frame_counter - start_frame > LEFT_ITEM_THRESHOLD:
                if item_id not in left_items:
                    print(f"!!! BARANG TERTINGGAL TERDETEKSI: ID {item_id} !!!")
                    
                    # Cari bounding box terakhir dari item ini
                    item_box = None
                    for item in items:
                        if item['id'] == item_id:
                            item_box = item['box']
                            break

                    if item_box is not None:
                        # Potong gambar (crop) dari frame asli (resolusi penuh)
                        x1, y1, x2, y2 = [int(coord / ratio) for coord in item_box] # Scale back
                        cropped_image = frame[y1:y2, x1:x2]
                        
                        # Simpan gambar
                        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        image_filename = f"item_{item_id}_{timestamp_str}.jpg"
                        image_path = os.path.join(OUTPUT_IMAGE_DIR, image_filename)
                        cv2.imwrite(image_path, cropped_image)
                        
                        # Simpan informasi
                        left_items[item_id] = {
                            "timestamp": datetime.datetime.now().isoformat(),
                            "image_path": image_path,
                            "box_coords": [x1, y1, x2, y2]
                        }

                    # Hapus timer setelah diproses
                    del item_timers[item_id]

    # Visualisasi
    annotated_frame = results[0].plot()
    cv2.imshow("Sistem Deteksi Barang Tertinggal", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --- Setelah Loop Selesai ---
cap.release()
cv2.destroyAllWindows()

# 4. Tulis hasil akhir ke file JSON
if left_items:
    with open('hasil.json', 'w') as f:
        json.dump(left_items, f, indent=4)
    print("\nProses selesai. Hasil deteksi barang tertinggal disimpan di 'hasil.json'")
else:
    print("\nProses selesai. Tidak ada barang tertinggal yang terdeteksi.")