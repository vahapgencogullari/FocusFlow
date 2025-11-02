# KOD 2: egitim_cnn.py (Bu kod aynı, dokunmana gerek yoktu ama baştan atıyorum)
import cv2, os, numpy as np, tensorflow as tf, matplotlib.pyplot as plt, seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

DATA_DIR, CATEGORIES, IMG_SIZE = ".", ["open", "closed"], 64
print("B PLANI: CNN Modeli Eğitimi Başlıyor...")
training_data = []

def create_training_data():
    for category in CATEGORIES:
        path = os.path.join(DATA_DIR, category) # Burası './open' ve './closed' olacak
        class_num = CATEGORIES.index(category) # open=0, closed=1
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) 
                if img_array is None: continue
                new_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                training_data.append([new_array, class_num])
            except Exception as e: pass 

print("Veri seti yükleniyor...")
create_training_data()
print(f"Toplam {len(training_data)} adet görüntü yüklendi. (Limitli set)")

import random
random.shuffle(training_data)

X, y = [], []
for features, label in training_data: X.append(features); y.append(label)

X = np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
print(f"Eğitim: {len(X_train)} | Test: {len(X_test)}")

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=X.shape[1:]), MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation='relu'), MaxPooling2D(pool_size=(2, 2)),
    Flatten(), Dense(128, activation='relu'), Dropout(0.5), Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

print("Model eğitimi başlıyor...")
history = model.fit(X_train, y_train, batch_size=32, epochs=15, validation_data=(X_test, y_test))

print("Model eğitimi tamamlandı!"); model.save("goz_cnn_modeli.h5")
print("Rapor grafikleri oluşturuluyor...")

plt.figure(figsize=(10, 5)); plt.plot(history.history['accuracy'], label='Eğitim Başarısı'); plt.plot(history.history['val_accuracy'], label='Doğrulama Başarısı'); plt.title('Model Başarı Grafiği'); plt.savefig('grafik_basari.png'); print("'grafik_basari.png' kaydedildi.")
plt.figure(figsize=(10, 5)); plt.plot(history.history['loss'], label='Eğitim Kaybı'); plt.plot(history.history['val_loss'], label='Doğrulama Kaybı'); plt.title('Model Kayıp Grafiği'); plt.savefig('grafik_kayip.png'); print("'grafik_kayip.png' kaydedildi.")
y_pred = (model.predict(X_test) > 0.5).astype(int); cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CATEGORIES, yticklabels=CATEGORIES); plt.title('Karışıklık Matrisi'); plt.savefig('grafik_karisiklik_matrisi.png'); print("'grafik_karisiklik_matrisi.png' kaydedildi.")

print("\n--- Sınıflandırma Raporu ---"); print(classification_report(y_test, y_pred, target_names=CATEGORIES))
print("\n--- GRAFİKLER VE MODEL HAZIR. 'test_dlib.py' çalıştırılabilir. ---")