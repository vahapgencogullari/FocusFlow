# model_testi.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
import random

# --- AYARLAR ---
IMG_SIZE = 64 
TEST_LIMITI = 10 # Kaç tane rastgele resim gösterileceği

# EĞİTİM KLASÖRLERİ (Senin talebine göre)
OPEN_DIR = 'open'
CLOSED_DIR = 'closed'

# --- 1. MODELİ YÜKLEME ---
print("Model yükleniyor (goz_cnn_modeli.h5)...")
try:
    model = load_model("goz_cnn_modeli.h5")
    print("✅ Model başarıyla yüklendi.")
except Exception as e:
    print(f"HATA: Model yüklenemedi! Hata: {e}")
    exit()

# ... (prep_image_for_model fonksiyonu aynı kalacak) ...
def prep_image_for_model(image_path):
    """Resmi okur, griye çevirir ve modele hazırlar."""
    try:
        img_array = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img_array is None: return None
        eye_frame = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
        eye_frame = eye_frame / 255.0 
        eye_frame = eye_frame.reshape(-1, IMG_SIZE, IMG_SIZE, 1) 
        return eye_frame
    except Exception as e:
        return None
# ... (Fonksiyon bitti) ...


# --- 2. GÖRSEL TESTİ BAŞLAT ---
print("\n" + "="*40)
print("--- MODELİN EĞİTİM VERİSİ ÜZERİNDE GÖRSEL KANIT TESTİ ---")
print("="*40)

try:
    open_files = os.listdir(OPEN_DIR)
    closed_files = os.listdir(CLOSED_DIR)
except FileNotFoundError:
    print(f"HATA: '{OPEN_DIR}' veya '{CLOSED_DIR}' klasörleri bulunamadı. Lütfen kontrol et.")
    exit()

test_images = []
sayi = TEST_LIMITI // 2 
test_images.extend([('ACIK', os.path.join(OPEN_DIR, f)) for f in random.sample(open_files, min(sayi, len(open_files)))])
test_images.extend([('KAPALI', os.path.join(CLOSED_DIR, f)) for f in random.sample(closed_files, min(sayi, len(closed_files)))])
random.shuffle(test_images)

print(f"{len(test_images)} adet rastgele resim gösterilecek.")
print("SONRAKİ RESİM İÇİN Ekrana Tıklayıp bir tuşa BAS. KAPATMAK İÇİN 'q' TUŞUNA BAS.")


# --- Resimleri tek tek göster ---
for (gercek_durum, img_path) in test_images:
    model_input = prep_image_for_model(img_path)
    if model_input is None: continue

    # MODEL KARAR VERSİN
    tahmin_raw = model.predict(model_input, verbose=0)[0][0]

    if tahmin_raw > 0.5:
        tahmin_yazi = "KAPALI"
        renk = (0, 0, 255) # Kırmızı
    else:
        tahmin_yazi = "ACIK"
        renk = (0, 255, 0) # Yeşil
    
    # Tahmin DOĞRU mu Yanlış mı?
    if (tahmin_yazi == 'ACIK' and gercek_durum == 'ACIK') or \
       (tahmin_yazi == 'KAPALI' and gercek_durum == 'KAPALI'):
        sonuc_renk = (0, 255, 255) # SARI (DOĞRU)
        sonuc_yazi = "DOGRU TAHMIN"
    else:
        sonuc_renk = (0, 0, 255) # KIRMIZI (YANLIŞ)
        sonuc_yazi = "YANLIS TAHMIN"


    gorsel = cv2.imread(img_path)
    gorsel = cv2.resize(gorsel, (400, 400))
    
    cv2.putText(gorsel, f"GERCEK: {gercek_durum}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(gorsel, f"MODEL: {tahmin_yazi} ({tahmin_raw:.2f})", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, renk, 2)
    cv2.putText(gorsel, sonuc_yazi, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, sonuc_renk, 2)

    cv2.imshow("MODELIN BEYIN TESTI (Sonraki icin bir tusa bas)", gorsel)
    
    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break

cv2.destroyAllWindows()
print("\nTest bitti.")