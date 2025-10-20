# Import library yang diperlukan
import cv2
from ultralytics import YOLO

# Muat model YOLOv8n.
model = YOLO('yolov8n.pt')

# Definisikan daftar ID kelas yang ingin kita deteksi
# 0: person, 24: backpack, 26: handbag, 28: suitcase
target_classes = [0, 24, 26, 28]

# Tentukan path ke video uji Anda
video_path = 'videos/test1.mp4'

# Buka file video menggunakan OpenCV
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Tidak bisa membuka video.")
    exit()

while True:
    success, frame = cap.read()

    if success:
        # Optimisasi: ubah ukuran frame
        (h, w) = frame.shape[:2]
        target_width = 640
        ratio = target_width / float(w)
        target_height = int(h * ratio)
        resized_frame = cv2.resize(frame, (target_width, target_height))

        # --- PERUBAHAN UTAMA DI MINGGU 3 ---
        # Ganti `model()` dengan `model.track()`
        # `persist=True` sangat penting! Ini memberitahu tracker untuk mengingat
        # objek dari frame sebelumnya.
        results = model.track(resized_frame, persist=True, classes=target_classes)

        # Metode .plot() secara otomatis akan menampilkan ID tracker
        # pada bounding box. Tidak perlu ada perubahan di sini.
        annotated_frame = results[0].plot()

        # Tampilkan frame yang sudah diberi anotasi
        cv2.imshow("Object Tracking YOLOv8", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()
print("Pemrosesan video selesai.")