import cv2
import numpy as np

# 1. Görüntüyü yükle
img_path = "Woman.jpg" # Dosya ismini buradan değiştirebilirsiniz
img = cv2.imread(img_path)

if img is None:
    print(f"Hata: '{img_path}' bulunamadı veya yüklenemedi!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# 2. Kernel Tanımları (0, 90, 45, 135 derece)
kernel_0   = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
kernel_90  = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
kernel_45  = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32)
kernel_135 = np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32)

# 3. Filtreleme ve Maksimum Tepkiyi Bulma
r0   = np.abs(cv2.filter2D(gray, -1, kernel_0))
r45  = np.abs(cv2.filter2D(gray, -1, kernel_45))
r90  = np.abs(cv2.filter2D(gray, -1, kernel_90))
r135 = np.abs(cv2.filter2D(gray, -1, kernel_135))

# Tüm yanıtları bir araya getirip en güçlü olanı ve değerini buluyoruz
responses = np.stack([r0, r45, r90, r135], axis=-1)
max_response = np.max(responses, axis=-1)      # Kenar şiddeti
max_index = np.argmax(responses, axis=-1)      # Kenar yönü

# 4. HSV Kanallarını Oluşturma
h, w = gray.shape
hsv = np.zeros((h, w, 3), dtype=np.uint8)

# Hue (H): Açıyı temsil eder (0, 45, 90, 135 değerleri)
angles = np.array([0, 45, 90, 135], dtype=np.uint8)
hsv[..., 0] = angles[max_index]

# Saturation (S): Tam doygunluk
hsv[..., 1] = 255

# Value (V): Kenar şiddetine göre parlaklık
# float32'den uint8'e normalize ediyoruz
hsv[..., 2] = cv2.normalize(max_response, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# 5. BGR'ye çevir
result_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

# Maskeleme: Gürültüyü temizle (Şiddeti 40'tan az olanları siyah yap)
mask = max_response > 40
result_bgr[mask == False] = 0

output_filename = "kenar_yon_haritasi.jpg"
cv2.imwrite(output_filename, result_bgr)
print(f"İşlem tamamlandı. Sonuç '{output_filename}' olarak kaydedildi.")

# Ekranda Göster
cv2.imshow("HSV Yon Haritasi", result_bgr)
cv2.waitKey(0)
cv2.destroyAllWindows()