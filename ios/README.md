# Ledsagare Native (iOS) — Fas 1

Det här är den inbyggda Swift-grunden för **Ledsagare** på iPhone (iOS 16+, testad mot iPhone 13 mini).

## Vad Fas 1 innehåller
- **Kamera (30 FPS)** via `AVCaptureSession` med `alwaysDiscardsLateVideoFrames = true` (kastar gamla bildrutor i stället för att bygga kö).
- **Rörelsesensor (50 Hz)** via `CoreMotion` (lutning/pitch för kommande steg- och gånganalys).
- **Full-duplex ljud + hårdvaru-ekosläckning** via `AVAudioEngine` och Apple `VoiceProcessingIO`.
- **Lokal säkerhet (100 % offline)**: `AVSpeechSynthesizer` (`sv-SE`) + Taptic Engine dubbel-stöt vid lokalt stopp.
- **Prioritetsstyrd tillståndsmaskin (Lager 3)**: `acuteStop > caution > describing > listening > idle`.

## Bygga och installera på iPhone (utan Mac)
1. Synka projektet till ditt GitHub-repo.
2. Öppna fliken **Actions** i ditt GitHub-repo och klicka på körningen **Build iOS IPA (Unsigned)** (du kan även klicka på **Run workflow** manuellt).
3. När bygget är grönt, ladda ner artefakten **`Ledsagare-unsigned-ipa`** (innehåller `Ledsagare-unsigned.ipa`).
4. Signera och installera `.ipa`-filen lokalt på din iPhone med ditt sideload-verktyg (t.ex. SideStore, Sideloadly eller ESign).

## Fas 1-test på iPhone 13 mini
1. Öppna **Ledsagare** och tryck på **Starta Ledsagare**. Godkänn kamera och mikrofon.
2. Kontrollera i rutan **Hårdvarukontroll**:
   - Kamera ligger stabilt runt **30 bilder/sekund**.
   - **Ekosläckning (VoiceProcessingIO)** visar **Aktiv**.
   - **Mikrofonnivå (RMS)** rör sig när du pratar.
   - **Rörelsesensor** visar **Aktiv** och ändrar lutning när du vinklar telefonen.
3. Tryck på **Testa lokalt stopp och vibration** — du ska omedelbart höra *"Stanna!"* och känna en tydlig dubbel stöt i telefonen.

> **Säkerhetsnotis:** Appen är ett hjälpmedel som kompletterar vit käpp och ledarhund — den ersätter dem inte.
