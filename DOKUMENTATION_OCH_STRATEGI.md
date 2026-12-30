# Ellen — Din visuella ledsagare
## Arkitektur, Fälttester, Säkerhetsprotokoll och Strategisk Färdplan

**Varumärke:** **Ellen** *(från grekiskans Helene — "facklan / det vägledande ljuset")*  
**Underrubrik:** *Din visuella ledsagare* (Svenska) · *Your Visual Guide* (Engelska / Internationellt)  
**Utvecklare:** **Ellen Systems**  
**Målenhet (minimikrav):** iPhone 13 mini (A15 Bionic, utan LiDAR) med VoiceOver

---

## 1. De tre lagren (Orubbliga arkitekturregler)

Ellen är ett komplement till vit käpp och ledarhund där säkerheten aldrig får bero på mobilnätet:

1. **Lager 1 — Molnlagret (Ellen):**
   - Den seende, varma och kunniga rösten som beskriver rum, miljöer, skyltar, husnummer, förpackningar och människor samt svarar på alla vardagsfrågor, väder, nyheter och gatuadress i realtid.
   - **Låst röstidentitet (svenska & engelska):** Svarar alltid *"Jag är Ellen, din visuella ledsagare"* (*"I'm Ellen, your visual guide"*) på vem hon är, och *"Jag är byggd av utvecklarna på Ellen Systems"* (*"I was built by the developers at Ellen Systems"*) på vem som skapat henne.
   - Har aldrig ansvar för akuta bromskommandon ("Stanna!") men förvarnar lugnt i gångordning.
   - Sömlöst samtalsminne som både återupptar pågående session och tyst återställer de senaste replikerna om en nätverksanslutning skulle bytas ut under en lång promenad.

2. **Lager 2 — Lokala säkerhetsvakten på enheten (CoreML på Apple Neural Engine):**
   - Kör `YOLO11s` tillsammans med `DepthAnythingV2SmallF16` och en 16-strålars virtuell 3D-käpp helt offline i ~28–30 bilder per sekund (~10 ms inferenstid på A15 Neural Engine).
   - Alla bakgrundspollningar av Apple Vision (fingerräkning och kontinuerlig bakgrunds-OCR) är borttagna så att Neural Engine hålls 100 % dedikerad, sval och strömsnål för hinderdetekteringen. Finstilt OCR- och streckkodsläsning körs endast på begäran (t.ex. vid utgångsdatum på mjölkpaket eller offline-läsning).

3. **Lager 3 — Lokala kontrolllagret:**
   - Beräknar tid till kollision (TTC) utifrån stegbaserad gånghastighet, rutans tillväxthastighet och 3D-djup med hysteres mot fladder.
   - **Stillastående frizon:** Inga falska *"Stanna!"* när användaren står stilla och vickar på kameran eller undersöker föremål.
   - **360° 3D-gravitationsgyro (`pitch` + `roll`) och kompass:** Mäter telefonens verkliga lutning hela vägen upp mot taket (+90°) och ner mot golvet (-90°) utan att vika tillbaka, plus sidolutning åt höger/vänster och väderstreck via direktverktyget `get_phone_orientation`.
   - **Talprioritet:** Ett lokalt *"Stanna!"* tystar alltid molnrösten på under 1 millisekund.

---

## 2. Ljud-, Värme- och Batterioptimeringar från Fälttester

Utifrån 18-minuterspromenaden i mörk betongkällare och upplysta rum är följande förbättringar införda:

- **Dov Apple Pay-startklang & dubbel haptisk puls:** Mjuk, varm akustisk kvintklang (D4 → A4) vid start och omvänd nedåtklang vid avslut — helt utan den gamla lokala robotfrasen *"Ledsagare aktiv"*, så att enbart Ellens röst möter användaren efter klangen.
- **Diskret 36 ms träknäpp vid uppslagning:** Bekräftar direkt att Ellen hörde frågan när hon hämtar exakt GPS-adress, väder, nyheter eller finstilt förpackningstext.
- **Förstärkt källar-ekospärr vid 85–100 % högtalarvolym:** Rensar betongeko ur 0,6-sekunders förbufferten i 1,15 sekunder efter avslutat tal, kräver 2 sammanhängande röstblock på inbyggd högtalare (utan att klippa första stavelsen, och med omedelbar 1-blocks full-duplex på hörlurar/glasögon) samt filtrerar fördröjda ekon på serversidan upp till 22 sekunder.
- **Hårdvaru-ISO mörkerlampa:** Läser kamerasensorns verkliga ISO och slutartid (tänder mjukt kameralampan efter 2 sekunder i beckmörker och släcker den i upplysta rum).
- **20-sekunders OLED-ficklås ("Ficklås") + Sval-vila:** Sänker skärmens strömförbrukning med ~90 % på OLED under promenad och spärrar oavsiktliga enkeltryck i handen eller fickan (vaknar med haptiskt klick vid dubbeltryck, medan tvåfingers-dubbeltryck för röststyrning alltid fungerar direkt).
- **Sömlös kameraväckning & ärligt fickläge vid låst iPhone-skärm:** Om iOS fysiskt pausar kameran när skärmen låses informeras Ellen i realtid så att hon fungerar som ärlig röstassistent i fickan (adress, väder, nyheter, frågor) utan att gissa på gamla bilder, och väcker kamera + ljudmotor automatiskt samma ögonblick skärmen låses upp.
- **Noll GPU-kö för lokal säkerhetsvakt (28–30 FPS) & förvärmd varningsröst:** CPU-SIMD (`Accelerate`/`vImage`) skalar och roterar kamerabilden på ~0,3 ms utan att köa bakom 3D-djupmodellen på GPU:n, och den lokala svenska varningsrösten förvärms tyst vid appstart så att första varningen alltid uttalas direkt utan kallstartsfördröjning.
- **Smart lågbatteri- & värmevakt + röstnotis vid 10 % och 5 % batteri (0.6.4):** Garanterar kylpaus mellan tunga 3D-djupkörningar när iOS går in i lågbatteri-/värmestrypning så kameravakten aldrig tappar fart vid 1–10 % batteri, ger en lugn röstvarning vid 10 % och 5 % batteri, förnyar molnlänken endast i lugna pauser utan klippta ord och rensar fördröjda rums-ekosvansar direkt.

---

## 3. Säkert Testprotokoll på iPhone 13 mini

Testa alltid nya byggen på en säker, känd plats tillsammans med vit käpp eller seende medhjälpare:

1. **Start & Ljudupplevelse:** Öppna **Ellen** på skrivbordet (kontrollera nya smaragd- och obsidian-ikonen), tryck på *Starta ledsagare* (eller tvåfingers-dubbeltryck i VoiceOver) och verifiera den dova Apple Pay-tonen + dubbelvibrationen följt av Ellens direkta rumsbeskrivning.
2. **Hinder & Trappa (orörd guldlogik):** Gå lugnt mot en stängd dörr och en trappa på känd plats och verifiera omedelbart lokalt *"Stanna!"* följt av Ellens lugna förklaring.
3. **360° 3D-gyro & Kompass:** Rikta telefonen snett upp mot taket och luta den lätt åt höger; fråga *"Hur lutar telefonen just nu och åt vilket väderstreck tittar jag?"* och verifiera ärligt svar i grader och väderstreck.
4. **Källareko & Mörkerlampa:** Ha 85 % högtalarvolym i ett rum med hårda väggar — verifiera att Ellen förblir helt tyst efter sina svar utan att svara sig själv, och att kameralampan tänds automatiskt i mörkt rum.
5. **Värme & OLED-vila:** Låt telefonen gå 10–15 minuter och verifiera att skärmen tonar ner efter 20 sekunder, vaknar direkt vid beröring och att chassit förblir svalt med ~28–30 FPS på Neural Engine.

---

## 4. Strategisk Färdplan — Nästa Stora Steg (Utomhusorientering)

För att aldrig riskera den färdigkalibrerade inomhus- och närfältsledsagningen hålls den kommande **utomhusorienteringen** helt separerad till nästa stora funktionssteg:

- **"Vad finns runt mig?" (Kompass + GPS-omgivningsradar):** Kombinerar vårt nya 360° 3D-gyro/kompass med OpenStreetMap/kartdata så att användaren kan fråga vad som ligger framför, till höger eller till vänster i kvarteret (t.ex. *"Framför dig på 300 meter ligger en lekplats, 200 meter snett till höger ligger skolan och 360 meter till vänster ligger mataffären"*).
- **Korsnings- och trottoarförvarning:** Lugn förvarning inför kommande gatukorsningar utan att någonsin blanda sig i det lokala säkerhetslagrets akuta kollisionsskydd.
