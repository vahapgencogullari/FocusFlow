from datasets import load_dataset

print("Datasetin yapısı inceleniyor...")
try:
    # trust_remote_code=True'yi kaldırıyoruz, hatada istendiği gibi
    dataset = load_dataset("MichalMlodawski/closed-open-eyes", split='train')

    # Datasetin özelliklerini (kolon adlarını) yazdır
    print("\n--- DATASETİN YAPISI (FEATURES) ---")
    print(dataset.features)

    # İlk örneğe de bakalım, neye benziyor
    print("\n--- İLK ÖRNEK (EXAMPLE) ---")
    print(dataset[0])

except Exception as e:
    print(f"Hata oluştu: {e}")