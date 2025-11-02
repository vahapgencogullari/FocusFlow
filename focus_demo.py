# FOCUS_FLOWM_FINAL.py (Canlı Laptop Testi - Model + MediaPipe Kırpma)
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import winsound
import os

# --- AYARLAR ---
IMG_SIZE = 64
KAPALI_GOZ_SAYACI = 0
UYARI_ESIGI = 15 # 15 frame (kare) kapalı kalırsa alarm çalar
TAHMIN_ESIGI = 0.5 # Model tahmininin 0.5'ten büyük olması Kapalı anlamına gelir

# --- MODELLER ---
model_path = 'goz_cnn_modeli.h5' 
mp_face_mesh = mp.solutions.face_mesh

# --- MODEL VE MEDIAPIPE YÜKLEME ---
print("Modeller yükleniyor...")
try:
    # 1. CNN Modelini Yükleme (Artık Hata Vermeyecek!)
    model = load_model(model_path)
    print("✅ CNN Modeli başarıyla yüklendi.")
    
    # 2. MediaPipe Başlatma
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5)
    
except Exception as e:
    print(f"HATA: Modeller yüklenemedi! Lütfen 'goz_cnn_modeli.h5' dosyasının klasörde olduğundan emin ol. Hata: {e}")
    exit()

# --- GÖZ LANDMARK (nokta) İNDEKSLERİ (MediaPipe) ---
# MediaPipe'ta yüzey alanını kapsayan tüm göz noktaları
SOL_GOZ_IDXLER = [362, 385, 387, 263, 373, 380] 
SAG_GOZ_IDXLER = [33, 160, 158, 133, 153, 144] 
GOZ_TUM_IDXLER = SOL_GOZ_IDXLER + SAG_GOZ_IDXLER

# --- KAMERA BAŞLATILIYOR ---
print("Kamera başlatılıyor... Çıkmak için 'q' tuşuna basın.")
cap = cv2.VideoCapture(0)
ALARM_DURUMU = False

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1) # Yatay çevirme (Aynalama için)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    
    goz_kapali_bu_karede = False

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, c = frame.shape
            
            # Koordinatları piksel değerine çevir
            piksel_coords = []
            for idx in range(468):
                lm = face_landmarks.landmark[idx]
                piksel_coords.append((int(lm.x * w), int(lm.y * h)))

            # Göz kırpma için birleşik bounding box (sınırlayıcı kutu) bulma
            tum_goz_coords = np.array([piksel_coords[i] for i in GOZ_TUM_IDXLER])
            
            # Bounding Box'ı hesapla
            min_x = np.min(tum_goz_coords[:, 0])
            max_x = np.max(tum_goz_coords[:, 0])
            min_y = np.min(tum_goz_coords[:, 1])
            max_y = np.max(tum_goz_coords[:, 1])

            # Güvenli bir kırpma alanı için biraz boşluk ekle (XML'de olmayan hassasiyet)
            padding = 20 
            min_x = max(0, min_x - padding)
            max_x = min(w, max_x + padding)
            min_y = max(0, min_y - padding)
            max_y = min(h, max_y + padding)

            # Göz bölgesini kırp (MediaPipe sayesinde Hatalı Kırpma Yok!)
            eye_crop_color = frame[min_y:max_y, min_x:max_x]

            if eye_crop_color.size != 0:
                # Modeli çalıştırmak için gri tonlama ve boyutlandırma
                eye_crop_gray = cv2.cvtColor(eye_crop_color, cv2.COLOR_BGR2GRAY)
                eye_frame = cv2.resize(eye_crop_gray, (IMG_SIZE, IMG_SIZE))
                eye_frame = eye_frame / 255.0
                eye_frame = eye_frame.reshape(-1, IMG_SIZE, IMG_SIZE, 1) # (1, 64, 64, 1)

                # --- MODEL TAHMİNİ ---
                prediction = model.predict(eye_frame, verbose=0)
                tahmin = prediction[0][0] 
                
                # Tahmin: 1'e yakınsa kapalı, 0'a yakınsa açık
                if tahmin > TAHMIN_ESIGI:
                    durum = f"Kapali ({tahmin:.2f})"
                    renk = (0, 0, 255) # KIRMIZI
                    goz_kapali_bu_karede = True
                else:
                    durum = f"Acik ({tahmin:.2f})"
                    renk = (0, 255, 0) # YEŞİL
                
                # Kırpılan bölgenin çevresine tahmin sonucunu yaz ve kutu çiz
                cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), renk, 2)
                cv2.putText(frame, durum, (min_x, min_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, renk, 2)

    # --- ALARM MANTIĞI ---
    if goz_kapali_bu_karede:
        KAPALI_GOZ_SAYACI += 1
    else:
        KAPALI_GOZ_SAYACI = max(0, KAPALI_GOZ_SAYACI - 1) 

    if KAPALI_GOZ_SAYACI > UYARI_ESIGI:
        if not ALARM_DURUMU: 
             winsound.Beep(1000, 500) 
        ALARM_DURUMU = True
    else:
        ALARM_DURUMU = False
        
    if ALARM_DURUMU: 
        cv2.putText(frame, "!!! UYKU TESPIT EDILDI !!!",
                    (50, 440), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 255), 3) 
    
    cv2.putText(frame, f"Sayaç: {KAPALI_GOZ_SAYACI}",
                (450, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
        
    cv2.imshow("FocusFloWM (PROJE BITTI)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("Kapatılıyor..."); 
if 'face_mesh' in locals(): face_mesh.close()
cap.release(); 
cv2.destroyAllWindows()