# KOD 1: veri_hazirla.py (10.000 LİMİTLİ HALİ)
import os
from datasets import load_dataset

# --- AYAR: SINIR BURADA ---
# Her klasör (open/closed) için maksimum resim sayısı
MAX_IMAGES_PER_CLASS = 10000
# --- AYAR BİTTİ ---

print(f"Huggingface'den dataset yükleniyor... (Her sınıftan {MAX_IMAGES_PER_CLASS} adet alınacak)")

# trust_remote_code=True parametresini kaldırıyoruz
dataset = load_dataset("MichalMlodawski/closed-open-eyes", split='train')

output_dir = "." # Mevcut FocusFloWM klasörü
open_dir = os.path.join(output_dir, "open")
closed_dir = os.path.join(output_dir, "closed")

os.makedirs(open_dir, exist_ok=True)
os.makedirs(closed_dir, exist_ok=True)

print(f"'open' ve 'closed' klasörleri oluşturuluyor...")

# Sayaçları başlatalım
open_count = 0
closed_count = 0

# Şimdi resimleri .jpg olarak kaydedelim
for i, example in enumerate(dataset):
    
    # Her iki klasör de dolduysa döngüden çık
    if open_count >= MAX_IMAGES_PER_CLASS and closed_count >= MAX_IMAGES_PER_CLASS:
        print(f"Limit doldu ({MAX_IMAGES_PER_CLASS} open, {MAX_IMAGES_PER_CLASS} closed). İşlem durduruluyor.")
        break
        
    image = example['Image_data']['file'] # Resim verisi (PIL formatında)
    label_name = example['Label']         # Etiket ('closed_eyes' veya 'open_eyes')
    
    # Etikete göre doğru klasöre kaydet
    if label_name == 'open_eyes':
        if open_count < MAX_IMAGES_PER_CLASS:
            save_path = os.path.join(open_dir, f"open_{i}.jpg")
            image.convert("RGB").save(save_path)
            open_count += 1
            
    elif label_name == 'closed_eyes':
        if closed_count < MAX_IMAGES_PER_CLASS:
            save_path = os.path.join(closed_dir, f"closed_{i}.jpg")
            image.convert("RGB").save(save_path)
            closed_count += 1
        
    if (i + 1) % 100 == 0:
        print(f"{i + 1} resim tarandı... (Open: {open_count}, Closed: {closed_count})")

print("--------------------------------------------------")
print(f"RESİMLER HAZIR! (Open: {open_count}, Closed: {closed_count})")
print("Şimdi 'egitim_cnn.py' çalıştırılabilir.")
print("--------------------------------------------------")