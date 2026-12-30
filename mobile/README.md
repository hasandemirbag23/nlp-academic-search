# Mobil (Expo Go)

**Önemli:** Desktop/iCloud Metro'yu bozar. Çalıştırma yeri App Support.

## Başlat (QR + Expo Go)

**iPhone zorunlu (SDK 57):** Aynı ücretsiz Expo hesabı hem CLI’de hem Expo Go’da.

```bash
cd ~/Desktop/nlp_academic_search
export PATH="$HOME/.nvm/versions/node/v20.20.2/bin:$PATH"
npx expo login          # bir kez; tarayıcıdan giriş
./start-mobile.sh
```

Expo Go → sağ üst avatar → **aynı hesapla** giriş → QR tara.

4. Ayarlar → API: `http://192.168.1.112:8001`

QR/LAN sorununda: `npm run start:tunnel`  
Android/emülatörde login şart değil.
