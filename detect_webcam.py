import cv2
from ultralytics import YOLO

# Load model hasil training
model = YOLO("runs/detect/train2/weights/best.pt")  # Ganti path jika berbeda

# Buka webcam (0 = default webcam)
cap = cv2.VideoCapture(0)

# Cek apakah webcam berhasil dibuka
if not cap.isOpened():
    print("❌ Tidak bisa membuka webcam.")
    exit()

print("📸 Webcam berhasil dibuka. Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Gagal membaca frame dari webcam.")
        break

    # Jalankan deteksi
    results = model.predict(source=frame, conf=0.5, verbose=False)

    # Ambil hasil prediksi dan tampilkan bounding box di frame
    annotated_frame = results[0].plot()  # Sudah include bbox, label, dan confidence

    # Tampilkan frame
    cv2.imshow("Deteksi Rokok - Webcam", annotated_frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Bersihkan
cap.release()
cv2.destroyAllWindows()
