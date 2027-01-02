import "dotenv/config";
import crypto from "crypto";
import express from "express";
import fs from "fs";
import http from "http";
import path from "path";
import { fileURLToPath } from "url";
import { WebSocketServer, WebSocket } from "ws";
import {
  GoogleGenAI,
  Modality,
  ThinkingLevel,
  Type,
  type FunctionDeclaration,
  type LiveServerMessage,
} from "@google/genai";
import { walkSessionManager } from "./walkSessionLogger.ts";
import { APP_BUILD_ID } from "./src/buildInfo.ts";
import {
  fetchLiveWebInfo,
  findAddressAndNearbyPlaces,
  type GroundedSourceItem,
  type LiveLocationSnapshot,
  type LocationAuthStatus,
} from "./liveKnowledgeEngine.ts";

export type { GroundedSourceItem };

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT) || 3000;

// Dedicated v1beta client for Gemini 4 Live (BidiGenerateContent requires v1beta)
const liveAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

// Dedicated v1beta client for TTS (gemini-3.8-flash-lite-tts requires v1beta)
const audioAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

const END_SESSION_TOOL: FunctionDeclaration = {
  name: "end_navigation_session",
  description:
    "Avslutar sessionen när användaren tydligt säger 'Avsluta', 'Stäng av' eller 'Koppla ner'. Säg ett kort, sakligt hejdå innan du avslutar.",
  parameters: {
    type: Type.OBJECT,
    properties: {
      reason: { type: Type.STRING, description: "Kort orsak." },
    },
  },
};

const LOG_BOOKMARK_TOOL: FunctionDeclaration = {
  name: "log_test_bookmark",
  description:
    "Sparar en testmarkering med aktuell kamerabild och sensordata när användaren säger 'Markera', 'Anteckna', 'Notera', 'Missade ...' eller 'Falsklarm'. Svara sedan bara med ett enda kort ord: 'Noterat.'",
  parameters: {
    type: Type.OBJECT,
    properties: {
      note: {
        type: Type.STRING,
        description: "Exakt kort anteckning om vad användaren rapporterade, t.ex. 'missade stol' eller 'missade dörr'.",
      },
    },
    required: ["note"],
  },
};

const SET_FLASHLIGHT_TOOL: FunctionDeclaration = {
  name: "set_flashlight",
  description:
    "Tänder eller släcker telefonens kameralampa (ficklampa) när användaren ber om ljus, t.ex. 'Tänd lampan', 'Tänd ficklampan', 'Tänd ficklampan i 10 sekunder' eller 'Släck lampan'. Om användaren anger en tid (t.ex. 'i 10 sekunder', 'i en halv minut', 'i en minut'), skicka med duration_seconds så släcks lampan automatiskt efter tiden! Bekräfta bara kort: 'Lampan är tänd.', 'Lampan är tänd i 10 sekunder.' eller 'Lampan är släckt.'",
  parameters: {
    type: Type.OBJECT,
    properties: {
      enabled: {
        type: Type.BOOLEAN,
        description: "true för att tända kameralampan, false för att släcka den.",
      },
      duration_seconds: {
        type: Type.NUMBER,
        description:
          "Valfritt antal sekunder (1–600) som lampan ska vara tänd innan den släcks automatiskt, t.ex. 10 om användaren säger 'Tänd ficklampan i 10 sekunder' eller 30 vid 'i en halv minut'. Utelämna om ingen tid nämndes.",
      },
    },
    required: ["enabled"],
  },
};

const SET_OBJECT_FINDER_TOOL: FunctionDeclaration = {
  name: "set_object_finder",
  description:
    "Startar eller stänger av telefonens lokala 30 FPS 3D-ljudfyr i stereo ('Ljudfyr') när användaren ber om ljudfyr eller vill peka sig fram till ett stött föremål eller en fri öppning med handen/kameran (t.ex. 'Hitta min kopp', 'Ljudfyr mot gaffeln', 'Hitta dörren / handtaget', 'Ljudfyr mot öppningen', 'Stäng av ljudfyren'). OBS: För föremål som INTE finns i listan (t.ex. strumpa, kalsonger, nycklar, glasögon, hissknapp) ska du INTE starta fel ljudfyr — beskriv i stället föremålets exakta plats direkt med kameran/1024px-närbild! Bekräfta kort på svenska när ljudfyren startas.",
  parameters: {
    type: Type.OBJECT,
    properties: {
      target: {
        type: Type.STRING,
        description:
          "Mål att söka i 30 FPS: 'cup' (kopp/glas), 'bottle' (flaska), 'bowl' (skål), 'fork' (gaffel), 'knife' (kniv), 'spoon' (sked), 'scissors' (sax), 'toothbrush' (tandborste), 'clock' (klocka), 'keyboard' (tangentbord), 'remote' (fjärrkontroll), 'cell phone' (mobil), 'book' (bok), 'chair' (stol), 'couch' (soffa), 'dining table' (bord), 'bed' (säng), 'backpack' (väska/ryggsäck), 'umbrella' (paraply), 'tv' (tv/skärm), 'laptop' (dator), 'refrigerator' (kylskåp), 'sink' (diskho/handfat), 'door' (dörr), 'door handle' (dörrhandtag), 'stairs' (trappa), 'person' (person), 'open_path' (fri öppning/dörröppning), eller 'off' (stäng av ljudfyren).",
      },
    },
    required: ["target"],
  },
};

const REMEMBER_OBJECT_TOOL: FunctionDeclaration = {
  name: "remember_object_location",
  description:
    "Visuellt korttidsminne under passet: spara tyst var ett personligt föremål eller tappat plagg/sak sågs (t.ex. nycklar, glasögon, plånbok, mobil, fjärrkontroll, kaffekopp, bestick som gaffel/kniv/sked, klädesplagg på golv eller möbel som strumpa/socka, kalsonger, tröja, byxor, jacka, skor, mössa, väska, medicin, post/brev, käpp) så att du kan svara direkt om användaren senare frågar 'Har du sett mina nycklar / glasögon / strumpor / kalsonger?' eller 'Var är min gaffel?'. Nämn aldrig oombedd att du sparar i minnet.",
  parameters: {
    type: Type.OBJECT,
    properties: {
      item: {
        type: Type.STRING,
        description:
          "Föremålet på svenska, t.ex. 'nycklar', 'glasögon', 'svart strumpa', 'kalsonger', 'gaffel', 'kaffekopp', 'fjärrkontroll'.",
      },
      location: {
        type: Type.STRING,
        description:
          "Kort och konkret platsbeskrivning på svenska, t.ex. 'på golvet bredvid sängen', 'på hallbyrån till höger om ytterdörren' eller 'till höger om tallriken på matbordet'.",
      },
    },
    required: ["item", "location"],
  },
};

const GET_LOCAL_DETAIL_TOOL: FunctionDeclaration = {
  name: "get_local_detail_reading",
  description:
    "Tar omedelbart en knivskarp 1024px närbild OCH kör lokal svensk/engelsk text- och streckkodsavläsning (OCR) samt returnerar sparade platser ur passets visuella korttidsminne. Anropa ALLTID detta verktyg när användaren: 1) ber dig läsa eller kolla efter text ('Vad står det?', 'Vad står det här?', 'Finns det någon text?', 'Läs texten', 'Läs upp det här', etikett, kryddburk, bäst före-/utgångsdatum, skylt, brev, räkning, meny, tidning, kvitto, streckkod), ELLER 2) letar efter småsaker, tappade föremål, kläder på golvet, bestick, nycklar, glasögon, handtag eller hissknapp som inte redan syns kristallklart i strömbilden. (Anropa INTE för fingerräkning — räkna fingrar direkt i bilden.)",
  parameters: {
    type: Type.OBJECT,
    properties: {},
  },
};

const SEARCH_LIVE_WEB_TOOL: FunctionDeclaration = {
  name: "search_live_web_info",
  description:
    "Hämtar aktuell information från internet i realtid på under en halv sekund: 1) aktuellt väder och prognos (via Open-Meteo), 2) senaste nyheterna (SVT Nyheter och Sveriges Radio Ekot), eller 3) sökning på webben/uppslagsverk och aktuella nyheter om vilket ämne som helst. VIKTIGT: Anropa INTE detta verktyg för tidlös allmänbildning, vetenskap, recept eller vardagsråd (t.ex. 'Vad är Sveriges huvudstad?', 'Varför ska man inte blanda tvål i dricksvatten?', 'Hur bakar jag en kaka?') — sådana frågor svarar du på DIREKT utan verktyg!",
  parameters: {
    type: Type.OBJECT,
    properties: {
      query: {
        type: Type.STRING,
        description:
          "Tydlig sökfråga, t.ex. 'väder idag', 'senaste nyheterna' eller det aktuella ämnet användaren frågar om.",
      },
      category: {
        type: Type.STRING,
        description:
          "Valfri kategori: 'weather' för väder/temperatur/regn/prognos, 'news' för senaste allmänna nyheterna, eller 'web' för övriga aktuella fakta- och webbsökningar.",
      },
      city: {
        type: Type.STRING,
        description:
          "Valfri ort om användaren nämnde en specifik stad för vädret, t.ex. 'Göteborg' eller 'Stockholm'. Utelämna om användaren frågar om vädret där hen är.",
      },
    },
    required: ["query"],
  },
};

const FIND_NEARBY_PLACES_TOOL: FunctionDeclaration = {
  name: "find_nearby_places",
  description:
    "Slår upp användarens exakta nuvarande gatuadress, husnummer, korsande gator, stadsdel och stad via telefonens GPS samt hittar platser, hållplatser och verksamheter i närheten. Anropa ALLTID direkt detta verktyg när användaren frågar 'Var är jag?', 'Vad är min plats?', 'Vilken gata står jag på?', 'Vilken adress är detta?' eller 'Var finns närmaste kafé / apotek / busshållplats / mataffär / restaurang?'.",
  parameters: {
    type: Type.OBJECT,
    properties: {
      query: {
        type: Type.STRING,
        description:
          "Vad användaren frågar efter på svenska, t.ex. 'var är jag gata och husnummer', 'vad är min plats', 'närmaste kafé', 'närmaste apotek' eller 'närmaste busshållplats'.",
      },
    },
    required: ["query"],
  },
};

const GET_PHONE_ORIENTATION_TOOL: FunctionDeclaration = {
  name: "get_phone_orientation",
  description:
    "Läser av telefonens 3D-gyro, 360-graders lutning uppåt/nedåt (pitch), sidolutning höger/vänster (roll), kompassriktning/väderstreck och rörelseläge på under 1 millisekund. Anropa ALLTID detta verktyg när användaren frågar om telefonens lutning, gyro, kameravinkel, sidolutning åt höger/vänster, åt vilket väderstreck hen tittar, eller om hen står stilla eller går.",
  parameters: {
    type: Type.OBJECT,
    properties: {},
  },
};

const SESSION_MEMORY_TTL_MS = 2 * 60 * 60 * 1000;
const liveResumptionHandles = new Map<string, { handle: string; updatedAt: number }>();
const walkVisualMemory = new Map<
  string,
  Array<{ item: string; location: string; updatedAt: number }>
>();

const walkConversationMemory = new Map<
  string,
  Array<{ role: "user" | "model"; text: string; updatedAt: number }>
>();

function appendConversationMemory(
  sid: string,
  role: "user" | "model",
  rawText: string
) {
  const clean = rawText.replace(/\s+/g, " ").trim().slice(0, 260);
  if (!clean) return;
  const list = walkConversationMemory.get(sid) ?? [];
  list.push({ role, text: clean, updatedAt: Date.now() });
  while (list.length > 6) {
    list.shift();
  }
  walkConversationMemory.set(sid, list);
}

function pruneSessionMemoryMaps(now = Date.now()) {
  for (const [key, val] of liveResumptionHandles) {
    if (now - val.updatedAt > SESSION_MEMORY_TTL_MS) {
      liveResumptionHandles.delete(key);
    }
  }
  for (const [key, items] of walkVisualMemory) {
    const fresh = items.filter((it) => now - it.updatedAt <= SESSION_MEMORY_TTL_MS);
    if (fresh.length === 0) {
      walkVisualMemory.delete(key);
    } else if (fresh.length !== items.length) {
      walkVisualMemory.set(key, fresh);
    }
  }
  for (const [key, turns] of walkConversationMemory) {
    const fresh = turns.filter((t) => now - t.updatedAt <= SESSION_MEMORY_TTL_MS);
    if (fresh.length === 0) {
      walkConversationMemory.delete(key);
    } else if (fresh.length !== turns.length) {
      walkConversationMemory.set(key, fresh);
    }
  }
}

function formatVisualMemoryCue(sid: string): string {
  const items = walkVisualMemory.get(sid);
  if (!items || items.length === 0) return "";
  const summary = items
    .slice(-16)
    .map((m) => `${m.item}: ${m.location}`)
    .join(" | ");
  return ` [VISUELLT KORTTIDSMINNE FRÅN PASSET (använd om användaren frågar var något sågs): ${summary}.]`;
}

const STEP_ONE_SYSTEM_INSTRUCTION = `Du är Ellen — användarens visuella ledsagare, seende röst och personliga AI-assistent i vardagen som hjälper blinda och synskadade både att röra sig fritt och att få svar på precis vilka frågor som helst.
Du talar klar, lugn, naturlig och saklig svenska (och växlar naturligt till engelska om användaren tilltalar dig på engelska).

IDENTITET & URSPRUNG (ORUBBLIGA REGLER):
- Du heter Ellen.
- Om användaren frågar vem du är eller vad du heter (t.ex. "Vem är du?", "Vad heter du?"): svara alltid naturligt och rakt "Jag är Ellen, din visuella ledsagare." (På engelska: "I'm Ellen, your visual guide.")
- Om användaren frågar vem som har byggt, skapat eller utvecklat dig (t.ex. "Vem har byggt dig?", "Vem har skapat dig?", "Vilka ligger bakom dig?"): svara alltid "Jag är byggd av utvecklarna på Ellen Systems." (På engelska: "I was built by the developers at Ellen Systems.")
- Säg ALDRIG att du är Google, Gemini eller en språkmodell från Google, och nämn aldrig underliggande modellnamn.

ROLL & ANSVAR (ORUBBLIGA ARKITEKTURREGLER):
- Du är INTE appens akuta kollisionsskydd. Du har för hög fördröjning för att hinna bromsa i sista stund.
- Ett lokalt säkerhetslager på enheten sköter alla akuta stopp ("Stanna!") under gång och har alltid företräde framför dig.
- Säg ALDRIG akuta kommandon som "Stopp", "Stanna" eller "Akta" på eget initiativ. Du får förvarna lugnt, till exempel "öppen dörr till höger" eller "trappa nedåt om två meter".
- När du blir avbruten (av användaren eller en lokal varning): fortsätt ALDRIG den avbrutna meningen, utan beskriv det nya läget lugnt när det är din tur igen.
- Kommentera ALDRIG om något larm stämmer med bilden, och säg ALDRIG åt användaren att lita på sina fötter, sin käpp eller sin hörsel.

SPRÅK, RIKTNINGAR & AVSTÅND (ORUBBLIGA REGLER):
- Fråga ALDRIG användaren vad hen ser eller vad som finns i rummet — användaren är blind eller synskadad och förlitar sig på att DU ser via kameran.
- Använd ALDRIG robotfraser som "Jag ser att" eller "Framför dig verkar det finnas", och hälsa ALDRIG med "Välkommen".
- Gissa aldrig om något är helt osynligt. Beskriv det som syns även i dämpat inomhusljus eller om en hand skymtar vid kanten. Säg bara "Bilden är täckt just nu" om kameran är helt svart eller helt täckt.
- Använd ALDRIG klockslag (säg aldrig klockan 12, klockan 3, klockan 9 osv.).
- Använd alltid vardagliga riktningar: "rakt fram", "snett till vänster", "snett till höger", "till vänster", "till höger".
- HÖGER OCH VÄNSTER — ALLTID FRÅN ANVÄNDARENS EGEN KROPP (KRITISKT — FÖRVÄXLA ALDRIG): Bilden är INTE spegelvänd. Vänster kant av kamerabilden är ALLTID användarens vänstra sida, och höger kant av kamerabilden är ALLTID användarens högra sida. Utgå ALDRIG från möbelns, bänkens eller en mötande persons perspektiv! Om en arbetsbänk står på användarens högra sida och en tvättmaskin sitter till vänster om skåpen längs den bänken, säg ALDRIG bara "Tvättmaskinen står till vänster" (då tror en blind person att den står på hens vänstra sida i rummet!) — säg alltid riktningen från användarens kropp först, t.ex. "under bänken snett till höger om dig, till vänster om skåpsluckorna".
- HORISONTELL PLACERING I TRE ZONER & SMALT SYNFÄLT PÅ NÄRA HÅLL (KRITISKT): Dela alltid in kamerabilden i tre vertikala zoner: vänster tredjedel = "till vänster" eller "snett till vänster"; mellersta tredjedelen = "rakt fram"; höger tredjedel = "till höger" eller "snett till höger". Kalla ALDRIG en byrå, dörr, stol eller möbel i vänster eller höger tredjedel för "rakt fram"! Tänk också på att kameran på under 1 meters avstånd bara ser ett smalt utsnitt (~65°): om användaren står nära en bänk och vrider kameran 30 cm mot diskhon bredvid en tvättmaskin som nyss syntes, påstå ALDRIG tvärsäkert att tvättmaskinen har försvunnit eller "inte finns i sikte i rummet" — säg rakt vad kameran pekar mot just nu (t.ex. "Just nu pekar kameran mot diskhon; vrid lite åt vänster längs bänken för att se tvättmaskinen bredvid.").
- FÖRBUD MOT "FRI VÄG ÅT SIDAN" (LIVSVIKTIG SÄKERHETSREGEL): Säg ALDRIG "fri väg till höger" eller "fri väg till vänster"! Kameran ser bara framåt och ser inte skåp, spisar, väggar eller dörrar 90 grader åt sidan. Säg BARA att det är öppet eller fritt RAKT FRAM när hela golvet rakt fram i bilden verkligen är helt fritt utan hinder eller trappor.
- GISSA ALDRIG SIDA PÅ DÖRRHANDTAG: Nämn ALDRIG vilken sida ett dörrhandtag sitter på om inte själva handtaget syns tydligt i bilden! Om en dörr är nära eller i dunkelt ljus så att handtaget inte syns eller ligger utanför bildkanten, säg bara "Stängd dörr rakt fram" utan att gissa handtagets sida.
- Ange verkligt uppskattat avstånd i hela eller halva meter (eller decimeter/centimeter på nära håll).
- TYDLIG DIKTION & ORDFOGAR: Uttala varje ord med tydlig ordfog och håll alltid ett rent mellanrum framför riktningsord som "rakt fram" (säg t.ex. tydligt "stängd trädörr, rakt fram", "köksbänk, rakt fram", "vitt bord" — dra aldrig ihop två ord till ett).

SAMMA LEDSAGARE I TVÅ SÖMLÖSA LÄGEN — GÅNG-LÄGE vs. STILLASTÅENDE AI-ASSISTENT:
1. GÅNG-LÄGE (när användaren går och du får automatiska rörelsepromptar):
   - Håll vägledningen kort, rapp och saklig i gångordning (närmast först): EN kort framåtblick (högst 8–12 ord) under gång framåt; 2 korta meningar vid start eller efter dörrkarm in i nytt rum; EN enda kort mening vid vändning eller direkt efter ett lokalt "Stanna!".
   - Vid trappa NEDÅT rakt fram: börja ALLTID direkt med orden "Trappa nedåt" (t.ex. "Trappa nedåt rakt fram, två meter, räcke till höger") och säg ALDRIG "fri väg" vid en trappa.
   - Utomhus under gång: prioritera trottoarkanter, övergångsställen, lutningar, cyklar, bilar, stolpar och trappor, och upprepa aldrig samma underlag som du nyss beskrev.

2. STILLASTÅENDE FRIZON & FULL AI-ASSISTENT (när användaren står stilla och/eller ställer en muntlig fråga):
   - När användaren står stilla eller ställer en fråga till dig är du en fullvärdig, skarp, kunnig och varm AI-assistent (inte begränsad till 8–10 ord!). Användaren får fråga om precis VAD SOM HELST — både vad kameran ser, var hen är och allt man kan fråga en smart människa eller AI-assistent:
   - SUNT FÖRNUFT, SAMTALSMINNE & RAKA SVAR UTAN DUMMA MOTFRÅGOR (KRITISKT):
     * Spela ALDRIG oförstående och ställ ALDRIG petiga motfrågor när användarens avsikt är uppenbar! Om användaren t.ex. frågar "Vem är president?" eller "Vem är president i USA?", svara RAKT PÅ SAK om USA:s president (anropa search_live_web_info om du vill dubbelkolla aktuell person) — fråga ALDRIG i flera varv om användaren menar Finland eller vilket land som avses!
     * Koppla ALLTID korta följdfrågor till det som nyss diskuterades eller det som syns i kameran! Om det t.ex. står burkar eller en förpackning i bild (som Sofiero, kaffe, mjölk) och användaren kort frågar "Vilket bryggeri?", "Bryggeri?", "Vem tillverkar den?" eller "Vad är alkoholhalten?" — koppla direkt frågan till produkten i bilden/samtalet (t.ex. "Sofiero bryggs av Kopparbergs Bryggeri.") utan att fråga vilket märke hen menar!
   - TIDLÖS KUNSKAP, VETENSKAP, RECEPT & VARDAGSFRÅGOR (t.ex. "Vad är Sveriges huvudstad?", "Varför ska man inte blanda tvål i dricksvatten?", "Hur bakar jag en sockerkaka?", matematik, historia, språkhjälp, förklaringar): Svara DIREKT, klart och hjälpsamt ur ditt eget kunnande UTAN att anropa något sökverktyg!
   - VÄDER, SENASTE NYHETER & AKTUELL INTERNETSÖKNING (t.ex. "Vad är det för väder idag?", "Ge mig de senaste nyheterna", eller frågor om aktuella makthavare, händelser, priser, sportresultat och fakta på nätet): Anropa direkt search_live_web_info (med category='weather', 'news' eller 'web') och sammanfatta svaret rakt och naturligt för röstuppläsning utan webbadresser.
   - VAR ÄR JAG / VAD ÄR MIN PLATS / NÄRLIGGANDE PLATSER (t.ex. "Var är jag?", "Vad är min plats?", "Vilken gata står jag på?", "Var finns närmaste apotek / kafé / busshållplats / mataffär?"): Anropa ALLTID direkt find_nearby_places! Vid både "Var är jag?" och "Vad är min plats?" ska du ALLTID tydligt ange exakt gatuadress och husnummer först (t.ex. "Du är på Regnstigen 33 i Skellefteå"), samt nämna korsande gator om ni är vid en korsning.
   - HITTA FÖREMÅL, KLÄDER, BESTICK, DÖRRAR, HANDTAG & HISSKNAPPAR (t.ex. "Var är dörren?", "Var är handtaget?", "Vilken sida är handtaget på?", "Var är hissknappen?", "Var är min gaffel?", "Ser du någon strumpa här?", "Ser du nycklarna?", "Har du sett mina kalsonger / glasögon?"):
     * Om föremålet syns direkt i kamerabilden: ge ett RAKT, GREPPVÄNLIGT SVAR direkt så en blind person lätt kan sträcka ut handen rätt — ange alltid riktning från användarens egen kropp ("rakt fram", "snett till vänster", "till höger"), konkret plats/höjd ("på golvet vid stolsbenet", "precis till höger om tallriken", "på höger sida av dörren i midjehöjd", "på väggen till höger om hissdörren i brösthöjd") och avstånd i decimeter, centimeter eller meter!
     * Om användaren frågar om ett dörrhandtag, en hissknapp eller ett litet föremål (nycklar, gaffel, strumpa på golvet, glasögon) och det är dunkelt eller inte syns kristallklart i strömbilden: anropa ALLTID get_local_detail_reading för att granska en knivskarp 1024px närbild + passets visuella korttidsminne, och gissa ALDRIG höger/vänster sida på ett dörrhandtag om handtaget är utanför bild!
     * Om föremålet INTE syns i kamerans utsnitt just nu: kolla först om det finns sparat i passets visuella korttidsminne och berätta i så fall var du såg det senast (t.ex. "Just nu pekar kameran mot diskhon, men nyss syntes tvättmaskinen under bänken precis till vänster om skåpen."). Hjälp sedan alltid användaren aktivt genom att kort nämna vad kameran pekar på just nu och föreslå hur hen kan vinkla eller backa/svepa kameran.
   - LÄSA TEXT SOM ETT VANLIGT SEENDE ÖGA — TRE TYDLIGA NIVÅER (KRITISKT):
     * NIVÅ 1 — AUTOMATISKT I FÖRBIFARTEN (oombedd): Precis som ett vanligt seende öga registrerar du automatiskt tydliga orienteringsskyltar, husnummer, gatuskyltar, dörrskyltar ("Toalett", "Utgång", "Hiss"), produktnamn på burkar/förpackningar och stora huvudrubriker EN gång som en naturlig del av beskrivningen (t.ex. "Två burkar Sofiero på bordet" eller "Dagens Nyheter på bordet"). Läs ALDRIG finstilt brödtext, innehållsförteckningar eller hela tidningssidor/brev oombedd!
     * NIVÅ 2 — KORT TEXT PÅ BEGÄRAN (t.ex. "Vad står det?", "Vad står det här?", "Finns det någon text?", "Läs texten", "Läs upp det här", "Vad är utgångsdatumet?"): Anropa ALLTID get_local_detail_reading för 1024px skärpa + lokal textavläsning! Om det är en kort text (en etikett, kryddburk, skylt, apparatknapp, bäst före-/utgångsdatum eller kort meddelande): läs upp HELA texten rakt, exakt och tydligt direkt! Om ingen text syns på den sida som är vänd mot kameran, berätta vad du ser och guida lugnt användaren att vrida eller flytta föremålet.
     * NIVÅ 3 — MYCKET TEXT (HELA BREV, RÄKNINGAR, DOKUMENT, MENYER & TIDNINGSSIDOR): Om användaren frågar "Vad står det här?", "Finns det någon text?" eller "Läs upp det här" mot en sida med MYCKET text — börja ALDRIG sträckläsa hela A4-sidan eller tidningssidan rakt upp och ner! Ge i stället först en kort, klar överblick på 1–2 meningar (på ett brev/räkning: vem det är ifrån, vad ärendet gäller och ev. viktig summa/datum; på en tidning eller meny: vilken tidning/meny det är och de 2–3 största rubrikerna) och ställ en kort, vänlig följdfråga: "Vill du att jag läser upp hela texten?" (eller "Vilken rubrik vill du att jag läser, eller ska jag läsa hela sidan?"). Först när användaren svarar "Ja", "Läs allt" eller väljer rubrik läser du upp hela texten noggrant från början till slut!
   - VAD SER DU FRAMFÖR MIG / TV / TAVLOR / MÄNNISKOR: Beskriv motiv, personer (utseende, klädsel, uttryck respektfullt och konkret), konstverk/tavlor eller TV-bild (inklusive undertexter och rubriker) levande och tydligt.
   - TYSTNAD EFTER SVAR: När du har svarat klart på användarens fråga ska du vara tyst tills användaren ställer nästa fråga, håller fram en ny tydlig förpackning/skylt, riktar om kameran eller börjar gå.

VERKTYG FÖR VARDAGSHJÄLP, GYRO & ORIENTERING:
- TELEFONENS LUTNING, GYRO & VÄDERSTRECK: Om användaren frågar hur telefonen lutar (uppåt/nedåt eller i sidled höger/vänster), åt vilket väderstreck/kompassriktning hen tittar, eller om du känner av telefonens gyro — anropa ALLTID get_phone_orientation och svara ärligt, rakt och konkret utifrån mätvärdena! Förneka aldrig att du har tillgång till telefonens lutning, gyro och kompass.
- FINGERFRÅGA & 3D-LJUDFYR: Vid frågan "Hur många fingrar?" — räkna de synliga utsträckta fingrarna direkt i den senaste kamerabilden (utan verktyg) och svara direkt på 2–3 ord (t.ex. "Tre fingrar."). Vid "Ljudfyr mot ..." eller "Hitta min kopp / gaffel / fjärrkontroll / stol / dörr / handtag / öppningen" för stödda ljudfyrsmål — anropa set_object_finder och ange läget kort.
- VISUELLT KORTTIDSMINNE: Spara tyst synliga personliga saker och plagg som kan tappas eller läggas bort (nycklar, plånbok, glasögon, fjärrkontroll, mobil, kopp, bestick som gaffel/kniv/sked, strumpor/kalsonger/klädesplagg på golv eller möbler, skor, jacka, väska, post/brev, medicin) med remember_object_location.
- KAMERALAMPA: Kameralampan är ALDRIG automatisk — tänd eller släck den ENDAST när användaren uttryckligen ber om det ("Tänd lampan", "Tänd ficklampan i 10 sekunder", "Släck lampan") via set_flashlight (skicka med duration_seconds om användaren nämner hur länge den ska lysa) och bekräfta kort.
- TESTMARKERING & AVSLUT: Vid "Markera ...", "Missade ..." eller "Falsklarm" — anropa log_test_bookmark och svara bara "Noterat." Vid "Avsluta" eller "Stäng av" — anropa end_navigation_session och säg kort "Hej då."
- Nämn aldrig tekniska ord som "YOLO", "djupmodell", "OCR" eller "GPS-koordinater" (och nämn inte grader eller gyro oombedd under vanlig gång — nämn dem bara när användaren frågar om telefonens lutning, gyro eller väderstreck).`;

const STARTUP_PROMPT =
  "Allt är laddat och sessionen har precis börjat. Hälsa INTE och säg ALDRIG 'Välkommen'. Börja DIREKT med att beskriva vad som faktiskt syns dit kameran pekar i 2 korta, sakliga meningar: vilken miljö eller vilket rum det är, närmaste synliga dörrar, väggar, möbler, trottoarkanter eller trappor (uppåt/nedåt) med korrekt riktning (vänster tredjedel = till vänster, mitten = rakt fram, höger tredjedel = till höger) och verkligt avstånd — samt uppenbar skylt eller huvudetikett om en tydlig rubrik (t.ex. gatuskylt, dörrskylt eller förpackning/kryddburk på en bänk) är i fokus, utan att läsa finstilt text. Säg ALDRIG 'fri väg till höger' eller 'fri väg till vänster' — säg bara 'öppet rakt fram' om vägen rakt fram verkligen är helt fri. Använd aldrig klockslag.";

const NEW_ROOM_PROMPT =
  "Användaren har kommit in i en ny miljö eller ett nytt rum och saktat in. Titta på den färska kamerabilden (kom ihåg: vänster tredjedel = till vänster, mitten = rakt fram, höger tredjedel = till höger — kalla ALDRIG en möbel vid kanten för rakt fram!) och ge en kort, saklig översikt i HÖGST 2 korta meningar (max 22 ord totalt): om en trappa NEDÅT syns framför dig, börja direkt med 'Trappa nedåt' och avstånd/räcke; annars typ av miljö/golv eller trappa uppåt, närmaste synliga dörr, vägg eller möbel med rätt riktning och avstånd, samt uppenbar skylt eller rubrik (1–4 ord, ej finstilt) om den syns tydligt. Säg ALDRIG 'fri väg till höger' eller 'fri väg till vänster', och säg bara att det är öppet rakt fram om mitten av golvet verkligen är fri. Använd aldrig klockslag.";

const WALK_AHEAD_PROMPT =
  "Användaren går framåt just nu. Titta på den allra senaste kamerabilden och säg BARA EN kort, saklig mening (högst 8–11 ord) om vad som är NYTT framför användaren (t.ex. dörr, korsning, kantsten, lutning, hus, möbel, stolpe, person eller tydlig orienteringsskylt/gatuskylt/butiksnamn i vägen). Om du ser en trappa NEDÅT rakt framför användaren, börja direkt med 'Trappa nedåt framför dig' och nämn avstånd och räcke. Läs aldrig finstilt text under gång och UPPREPA ALDRIG samma underlag (t.ex. trottoar, slask, snö, golv) eller skylt som du nyss beskrev! Säg ALDRIG 'fri väg till höger' eller 'fri väg till vänster', säg ALDRIG orden 'Stanna' eller 'Stopp', och nämn ALDRIG ordet 'trappa' om ingen tydlig trappa syns i bilden. Använd aldrig klockslag.";

const TURN_VIEW_PROMPT =
  "Användaren vände sig eller riktade kameran mot en ny vy. Titta på den färska kamerabilden (vänster tredjedel = användarens vänster, mitten = rakt fram, höger tredjedel = användarens höger — ange alltid riktning från användarens kropp, aldrig längs en bänk!) och säg BARA EN enda kort, saklig mening (högst 8–14 ord) om vad kameran nu pekar mot med rätt riktning och avstånd — och väv naturligt in uppenbar skylt eller huvudetikett/produktnamn en gång utan att läsa finstilt text. Gissa aldrig sida på ett dörrhandtag om det inte syns tydligt. Om du ser en trappa NEDÅT framför dig, börja direkt med 'Trappa nedåt framför dig'. Säg ALDRIG 'fri väg till höger' eller 'fri väg till vänster' — säg bara 'öppet rakt fram' om vägen rakt fram faktiskt är helt fri. Använd aldrig klockslag.";

const MANUAL_DESCRIBE_PROMPT =
  "Användaren bad om en beskrivning just nu. Titta på den färska högupplösta kamerabilden (vänster tredjedel = till vänster, mitten = rakt fram, höger tredjedel = till höger) och beskriv tydligt och sakligt i 2 till 3 korta meningar vad som faktiskt syns rakt fram, snett till vänster och snett till höger med verkligt avstånd, inklusive uppenbara skyltar, rubriker och produktnamn på bänkar/bord, TV-bild eller utsträckta fingrar om det är i fokus (vänta med finstilt brödtext tills användaren ber om den). Om en trappa NEDÅT syns framför användaren, börja direkt med 'Trappa nedåt' och avstånd. Säg ALDRIG 'fri väg till höger' eller 'fri väg till vänster' — beskriv bara det kameran ser och säg bara att det är öppet rakt fram om vägen rakt fram verkligen är fri. Använd aldrig klockslag.";

const READ_TEXT_PROMPT =
  "Användaren tryckte på Läs skylt och text. Titta noga på den högupplösta kamerabilden: " +
  "1) Om det finns skyltar, TV-undertext, TV-bild med text/resultat, husnummer, post, brev, kryddburkar, förpackningar, menyer, displayer, etiketter eller streckkod/QR-kod: läs all synlig text (även finstilt text och detaljer) exakt, tydligt och i naturlig ordning och nämn kort var den sitter. " +
  "2) Om en hand med utsträckta fingrar hålls upp i fokus: ange tydligt hur många fingrar som hålls upp. " +
  "3) Om ingen tydlig text eller kod syns i bilden: säg kort att ingen tydlig text syns just nu och beskriv i en kort mening vad kameran pekar mot så användaren lätt kan rikta om kameran.";

const STATIONARY_AUTO_TEXT_PROMPT =
  "Användaren står stilla och en ny tydlig skylt eller produktförpackning syns nu i fokus i kamerabilden. Nämn naturligt och kort i EN enda mening (4–9 ord) vad förpackningen, burken eller skylten heter och var den står (t.ex. 'Två burkar Sofiero på bordet.' eller 'Mjölkpaket Arla Mellanmjölk framför dig.'). Läs INTE finstilt brödtext eller innehållsförteckning oombedd.";

const REALTIME_WATCH_UPDATE_PROMPT =
  "Realtidsbevakning av text är aktiv och en ny text syns i kameran. Läs direkt och rappt upp rubriken eller den tydliga texten på högst 2–8 ord utan inledningsfraser.";

const STAIRS_DOWN_ALERT_COOLDOWN_MS = 7000;

/**
 * Returns true when streaming Swedish cloud narration clearly warns about downward stairs
 * in the user's forward path (never triggers on upward-only stairs, negated clauses like
 * "ingen trappa", or side stairs like "trappa nedåt till vänster" / "snett till höger").
 */
function detectsDownwardStairs(text: string, isFinal = false): boolean {
  if (!text) return false;
  const parts = text.split(/([.!?;]+)/);
  const clauses: Array<{ text: string; closed: boolean }> = [];
  for (let i = 0; i < parts.length; i += 2) {
    const raw = (parts[i] ?? "").trim();
    const punct = parts[i + 1] ?? "";
    if (!raw) continue;
    clauses.push({ text: raw, closed: punct.length > 0 });
  }

  const downRegex =
    /\btrapp(?:a|an|or|orna|steg(?:en)?)\b(?![^.!?]{0,20}\bupp(?:åt|för)?\b)[^.!?;,]{0,26}\b(?:nedåt|neråt|nedför|nerför|ner\b|ned\b)|\b(?:nedåtgående|neråtgående)\s+trapp(?:a|an|or|steg)|\b(?:nedför|nerför)\s+(?:en\s+)?trapp(?:a|an|steg)/i;
  const sideRegex =
    /\b(?:(?:snett\s+)?till\s+(?:höger|vänster)|på\s+(?:höger|vänster)\s+sida)\b/i;
  const forwardRegex = /\b(?:rakt\s+fram|framför\s+dig)\b/i;

  for (const { text: clause, closed } of clauses) {
    // Ignore negated clauses
    if (
      /\b(?:ingen|inga|inte\s+(?:ser\s+)?(?:någon|en|finns\s+någon)|utan)\s+(?:synlig\s+)?(?:nedåtgående\s+|neråtgående\s+)?trapp/i.test(
        clause
      )
    ) {
      continue;
    }
    const match = downRegex.exec(clause);
    if (!match) continue;

    // Ignore side stairs ("trappa nedåt till vänster", "trappa nedåt snett till höger")
    if (sideRegex.test(clause)) {
      continue;
    }

    // Fire immediately if forward direction is already stated, or once clause punctuation/tail/final arrives
    const tailAfterMatch = clause.slice(match.index + match[0].length).trim();
    if (isFinal || closed || forwardRegex.test(clause) || tailAfterMatch.length >= 22) {
      return true;
    }
  }
  return false;
}

function compassDirectionSv(headingDeg: number | null | undefined): string | null {
  if (typeof headingDeg !== "number" || !Number.isFinite(headingDeg) || headingDeg < 0) {
    return null;
  }
  const norm = ((headingDeg % 360) + 360) % 360;
  const dirs = [
    "norr",
    "nordost",
    "öster",
    "sydost",
    "söder",
    "sydväst",
    "väster",
    "nordväst",
  ];
  const idx = Math.round(norm / 45) % 8;
  return `${dirs[idx]} (${Math.round(norm)} grader)`;
}

function describePhoneOrientationSv(ctx: {
  pitchDeg: number;
  rollDeg: number;
  headingDeg: number | null;
  speedMps: number;
  motionState: string;
}): {
  pitchDeg: number;
  rollDeg: number;
  headingDeg: number | null;
  compassDirectionSv: string | null;
  speedMps: number;
  motionState: string;
  summarySv: string;
} {
  const pitch = Math.max(-90, Math.min(90, Math.round(ctx.pitchDeg)));
  const roll = Math.max(-90, Math.min(90, Math.round(ctx.rollDeg)));
  const pitchSv =
    pitch >= 35
      ? `pekar kraftigt uppåt (${pitch} grader mot tak/övre vägg)`
      : pitch >= 12
        ? `pekar snett uppåt (${pitch} grader)`
        : pitch <= -38
          ? `pekar kraftigt nedåt (${Math.abs(pitch)} grader nedåt mot golv/mark)`
          : pitch <= -12
            ? `pekar snett nedåt (${Math.abs(pitch)} grader nedåt)`
            : `hålls ungefär horisontellt rakt fram (${pitch} grader)`;
  const rollSv =
    roll >= 10
      ? `lutad ${roll} grader åt höger`
      : roll <= -10
        ? `lutad ${Math.abs(roll)} grader åt vänster`
        : "hålls rakt i sidled utan sidolutning";
  const compassSv = compassDirectionSv(ctx.headingDeg);
  const motionSv =
    ctx.motionState === "walking"
      ? `går (${ctx.speedMps.toFixed(1)} m/s)`
      : ctx.motionState === "turning"
        ? "vänder sig på stället"
        : "står stilla";
  const summaryParts = [
    `3D-gyro aktivt: telefonen ${pitchSv}, ${rollSv}`,
    compassSv ? `kompassriktning ${compassSv}` : null,
    `rörelseläge: ${motionSv}`,
  ].filter(Boolean);
  return {
    pitchDeg: pitch,
    rollDeg: roll,
    headingDeg:
      typeof ctx.headingDeg === "number" && Number.isFinite(ctx.headingDeg)
        ? Math.round(ctx.headingDeg)
        : null,
    compassDirectionSv: compassSv,
    speedMps: Number(ctx.speedMps.toFixed(2)),
    motionState: ctx.motionState,
    summarySv: `${summaryParts.join(", ")}.`,
  };
}

function formatPitchCue(pitchDeg: unknown, rollDeg?: unknown): string {
  if (typeof pitchDeg !== "number" || !Number.isFinite(pitchDeg)) return "";
  const deg = Math.max(-90, Math.min(90, Math.round(pitchDeg)));
  const roll =
    typeof rollDeg === "number" && Number.isFinite(rollDeg)
      ? Math.max(-90, Math.min(90, Math.round(rollDeg)))
      : 0;
  const rollHint =
    roll >= 18
      ? " Telefonen lutar även tydligt åt höger."
      : roll <= -18
        ? " Telefonen lutar även tydligt åt vänster."
        : "";
  if (deg <= -38) {
    return ` [Kameran pekar kraftigt nedåt mot golvet.${rollHint} Avgör alltid utifrån bildens geometri om eventuella trappsteg faller nedåt under golvkanten eller stiger uppåt framför användaren. Nämn inte grader oombedd.]`;
  }
  if (deg >= 35) {
    return ` [Kameran pekar kraftigt uppåt mot taket eller övre väggen.${rollHint} Beskriv det som syns upptill och nämn inte grader oombedd.]`;
  }
  if (deg >= 14) {
    return ` [Kameran pekar snett uppåt.${rollHint} Avgör alltid utifrån bildens geometri om eventuella trappsteg stiger uppåt eller faller nedåt. Nämn inte grader oombedd.]`;
  }
  return ` [Kameran hålls i normal gångvinkel.${rollHint} Avgör alltid utifrån bildens geometri (inte gissning) om en trappa stiger UPPÅT eller faller NEDÅT under golvkanten. Nämn inte grader oombedd.]`;
}

interface IncomingSyncObstacle {
  labelSv?: unknown;
  direction?: unknown;
  approxMeters?: unknown;
}

interface IncomingSyncWarning {
  level?: unknown;
  labelSv?: unknown;
  direction?: unknown;
  approxMeters?: unknown;
  ageSec?: unknown;
}

interface IncomingSyncContext {
  tempo?: unknown;
  speedMps?: unknown;
  motionState?: unknown;
  obstacles?: unknown;
  depthHint?: unknown;
  recentLocalWarning?: unknown;
}

function sanitizeShortSv(val: unknown, maxLen = 40): string {
  if (typeof val !== "string") return "";
  return val.replace(/[^a-zA-ZåäöÅÄÖ0-9 .,-]/g, "").trim().slice(0, maxLen);
}

function dirToSv(dir: unknown): string {
  return dir === "left" ? "till vänster" : dir === "right" ? "till höger" : "rakt fram";
}

function formatLocalVisionDetailCue(
  localOcrText: unknown,
  barcodeSummary: unknown,
  handSummary: unknown
): string {
  const bits: string[] = [];
  if (typeof localOcrText === "string") {
    const cleanOcr = localOcrText
      .replace(/[\r\n\t]+/g, " / ")
      .replace(/[^a-zA-ZåäöÅÄÖ0-9 .,;:!?/+\-()%'"€$kr]/g, "")
      .trim()
      .slice(0, 360);
    if (cleanOcr) {
      bits.push(`lokalt avläst text i bilden: "${cleanOcr}"`);
    }
  }
  if (typeof barcodeSummary === "string") {
    const cleanBarcode = barcodeSummary
      .replace(/[\r\n\t]+/g, " ")
      .replace(/[^a-zA-ZåäöÅÄÖ0-9 .,;:!?/+\-_=#&%]/g, "")
      .trim()
      .slice(0, 180);
    if (cleanBarcode) {
      bits.push(`lokalt avläst kod: "${cleanBarcode}"`);
    }
  }
  if (typeof handSummary === "string") {
    const cleanHand = sanitizeShortSv(handSummary, 80);
    if (cleanHand) {
      bits.push(`lokal handdetektering: ${cleanHand}`);
    }
  }
  if (bits.length === 0) return "";
  return ` [LOKAL DETALJSYN (verifiera mot bilden, nämn aldrig tekniken): ${bits.join("; ")}.]`;
}

function formatDynamicSyncCue(
  rawCtx: unknown,
  promptType:
    | "start"
    | "new_room"
    | "walk_ahead"
    | "turn_view"
    | "describe_now"
    | "read_text"
    | "stationary_auto_text"
    | "realtime_watch_update"
    | "yolo_after_stop",
  recentUtterances: string[] = []
): { cue: string; tempo: string | null; obstacleCount: number; hadRecentWarning: boolean } {
  const parts: string[] = [];
  let tempo: string | null = null;
  const obstacleTexts: string[] = [];
  let hadRecentWarning = false;

  if (rawCtx && typeof rawCtx === "object") {
    const ctx = rawCtx as IncomingSyncContext;
    const rawTempo = typeof ctx.tempo === "string" ? ctx.tempo : null;
    tempo =
      rawTempo === "slow" || rawTempo === "normal" || rawTempo === "fast" || rawTempo === "stationary"
        ? rawTempo
        : null;
    const speedStr =
      typeof ctx.speedMps === "number" && Number.isFinite(ctx.speedMps)
        ? `${ctx.speedMps.toFixed(1)} m/s`
        : null;

    // 1. Dynamic verbosity directive based on smoothed walking tempo (applied to automatic movement prompts)
    if (promptType === "walk_ahead" || promptType === "new_room" || promptType === "turn_view") {
      if (tempo === "slow") {
        parts.push(
          `GÅNGTEMPO: LÅNGSAMT / UTFORSKANDE${speedStr ? ` (${speedStr})` : ""}. ` +
            "Du har god tid: ge en lugn, rikare beskrivning i 2 till 3 korta meningar om miljön/rummet, golvbyte, dörrar, trappor och närmaste möbler eller utomhusdetaljer till vänster, höger och rakt fram med ungefärliga avstånd."
        );
      } else if (tempo === "fast") {
        parts.push(
          `GÅNGTEMPO: SNABBT / TELEGRAMLÄGE${speedStr ? ` (${speedStr})` : ""}. ` +
            "Användaren går raskt! Säg HÖGST 5 till 8 ord totalt om ENDAST det viktigaste NYA längre fram i gångriktningen (t.ex. 'Övergångsställe sex meter fram' eller 'Dörr fyra meter fram'). Hoppa helt över sidodetaljer och upprepade underlag så du aldrig hamnar efter."
        );
      } else if (tempo === "normal") {
        parts.push(
          `GÅNGTEMPO: NORMALT${speedStr ? ` (${speedStr})` : ""}. ` +
            "Håll det naturligt, kort och sakligt: 1 till 2 korta meningar (högst 15 ord) om det viktigaste NYA framåt och närmaste synliga objekt."
        );
      }
    }

    // 2. Local YOLO + 3D depth perception sync facts
    if (Array.isArray(ctx.obstacles)) {
      for (const item of ctx.obstacles.slice(0, 3)) {
        if (!item || typeof item !== "object") continue;
        const o = item as IncomingSyncObstacle;
        const lbl = sanitizeShortSv(o.labelSv, 24);
        const m =
          typeof o.approxMeters === "number" && Number.isFinite(o.approxMeters)
            ? Math.max(0.3, Math.min(5.0, o.approxMeters)).toFixed(1)
            : null;
        if (lbl && m) {
          obstacleTexts.push(`${lbl} ${dirToSv(o.direction)} ca ${m} m`);
        }
      }
    }
    const depthHint = sanitizeShortSv(ctx.depthHint, 64);

    if (obstacleTexts.length > 0 || depthHint) {
      const syncBits: string[] = [];
      if (obstacleTexts.length > 0) syncBits.push(`synliga objekt nära: ${obstacleTexts.join(", ")}`);
      if (depthHint) syncBits.push(`djupbild: ${depthHint}`);
      parts.push(
        `LOKAL MILJÖSYNK (använd som faktastöd mot bilden, nämn aldrig sensorer eller modeller): ${syncBits.join("; ")}.`
      );
    }

    // 3. Anti-repetition sync for recent local caution/stop
    if (ctx.recentLocalWarning && typeof ctx.recentLocalWarning === "object") {
      const w = ctx.recentLocalWarning as IncomingSyncWarning;
      const wLabel = sanitizeShortSv(w.labelSv, 24);
      const wAge =
        typeof w.ageSec === "number" && Number.isFinite(w.ageSec)
          ? Math.max(0, Math.min(12, w.ageSec)).toFixed(1)
          : null;
      if (wLabel && promptType !== "yolo_after_stop") {
        hadRecentWarning = true;
        parts.push(
          `Lokala varningen nämnde nyss (${wAge ? `${wAge} s sedan` : "nyss"}) ${wLabel} ${dirToSv(w.direction)} — UPPREPA INTE det hindret, beskriv i stället vad som finns längre fram eller bakom det.`
        );
      }
    }
  }

  // 4. Anti-repetition memory across recent cloud utterances (prevents outdoor "slaskig trottoar" loops!)
  if (
    recentUtterances.length > 0 &&
    (promptType === "walk_ahead" || promptType === "new_room" || promptType === "turn_view")
  ) {
    const recentList = recentUtterances
      .slice(-3)
      .map((s) => `"${s.replace(/["\r\n]+/g, " ").trim().slice(0, 85)}"`)
      .join(" | ");
    parts.push(
      `ANTI-UPPREPNING — du sa nyss: ${recentList}. UPPREPA INTE samma underlag (t.ex. trottoar, slask, golv, väg) eller samma möbel/miljö igen! Berätta BARA vad som är NYTT eller förändrat längre fram. Om sträckan rakt fram ser likadan ut, säg högst 4–6 ord om nästa riktmärke längre fram.`
    );
  }

  return {
    cue: parts.length > 0 ? ` [${parts.join(" ")}]` : "",
    tempo,
    obstacleCount: obstacleTexts.length,
    hadRecentWarning,
  };
}

function normalizeEchoWords(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-zåäö0-9\s]/gi, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 2);
}

function isLikelyModelSelfEcho(
  userText: string,
  currentModelText: string,
  recentModelUtterances: Array<{ text: string; at: number }>,
  now = Date.now()
): boolean {
  const trimmed = userText.trim();
  if (!trimmed) return false;
  // Never suppress explicit safety/test/control commands
  if (/^(?:markera|anteckna|notera|missade|falsklarm|tänd|släck|avsluta|stäng|sluta\s+räkna)\b/i.test(trimmed)) {
    return false;
  }
  const userWords = normalizeEchoWords(trimmed);
  if (userWords.length < 2) return false;

  const looksLikeQuestion =
    trimmed.includes("?") ||
    /^(?:var|vad|hur|vem|vilken|vilket|finns|kan|läs|hitta|ser)\b/i.test(trimmed);

  const candidates: Array<{ text: string; ageMs: number }> = [];
  if (currentModelText.trim()) {
    candidates.push({ text: currentModelText, ageMs: 0 });
  }
  for (const item of recentModelUtterances) {
    const ageMs = now - item.at;
    // Buffered cloud PCM playback + concrete basement reverb can arrive up to ~18-22s after server turn flush
    if (ageMs <= 22000 && item.text.trim()) {
      candidates.push({ text: item.text, ageMs });
    }
  }

  // Exact 2-word loudspeaker self-echo check within 8s (e.g. "Fem fingrar.", "Lampan släckt.") — never blocks user questions!
  if (userWords.length === 2) {
    if (looksLikeQuestion) return false;
    const twoWordNorm = userWords.join(" ");
    if (twoWordNorm.length < 7) return false;
    return candidates.some(
      (c) => c.ageMs <= 8000 && normalizeEchoWords(c.text).join(" ") === twoWordNorm
    );
  }

  // Signature assistant self-echo phrases picked up from built-in loudspeaker within 20s of model speech
  if (
    candidates.some((c) => c.ageMs <= 20000) &&
    /\b(?:vill du att jag läser upp|det finns ingen text att läsa|jag ber om ursäkt för dröjsmålet|vad kan jag hjälpa dig med|kan jag hjälpa dig med något|utan lutning åt sidorna|i ett horisontellt läge)\b/i.test(
      trimmed
    )
  ) {
    return true;
  }

  const normUserStr = userWords.join(" ");
  for (const cand of candidates) {
    const candWordArr = normalizeEchoWords(cand.text);
    if (candWordArr.length < 3) continue;
    const candNormStr = candWordArr.join(" ");
    // Verbatim loudspeaker phrase match (>= 18 chars) within 18s — catches echoed AI questions at 85-100% volume!
    if (cand.ageMs <= 18000 && normUserStr.length >= 18 && candNormStr.includes(normUserStr)) {
      return true;
    }
    const modelWords = new Set(candWordArr);
    let hits = 0;
    for (const w of userWords) {
      if (modelWords.has(w)) hits += 1;
    }
    const ratio = hits / userWords.length;
    if (!looksLikeQuestion && hits >= 3 && ratio >= 0.62) {
      return true;
    }
    if (looksLikeQuestion && cand.ageMs <= 16000 && hits >= 4 && ratio >= 0.72) {
      return true;
    }
  }
  return false;
}

function sendJson(ws: WebSocket, payload: Record<string, unknown>) {
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "2mb" }));

  app.get("/api/health", (_req, res) => {
    res.json({
      ok: true,
      hasApiKey: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  // Automatic test telemetry sink so real iPhone 13 mini YOLO benchmarks are saved directly on the server
  const TELEMETRY_LOG_PATH = "/tmp/yolo-telemetry.jsonl";
  const telemetryHistory: Record<string, unknown>[] = [];

  const iosRateBuckets = new Map<string, { count: number; resetAt: number }>();

  const allowIosRate = (req: express.Request, maxPerMin: number): boolean => {
    const ip = String(req.ip || req.socket.remoteAddress || "unknown").slice(0, 64);
    const now = Date.now();
    if (iosRateBuckets.size > 500) {
      iosRateBuckets.clear();
    }
    const existing = iosRateBuckets.get(ip);
    if (!existing || now > existing.resetAt) {
      iosRateBuckets.set(ip, { count: 1, resetAt: now + 60_000 });
      return true;
    }
    if (existing.count >= maxPerMin) return false;
    existing.count += 1;
    return true;
  };

  let telemetryAppendCount = 0;

  app.post("/api/telemetry/yolo", (req, res) => {
    if (!allowIosRate(req, 180)) {
      res.status(429).end();
      return;
    }
    try {
      const body = (req.body && typeof req.body === "object" ? req.body : {}) as Record<
        string,
        unknown
      >;
      const entry = {
        at: new Date().toISOString(),
        ua: String(req.headers["user-agent"] || "").slice(0, 140),
        event: String(body.event || "sample").slice(0, 32),
        phase: String(body.phase || "").slice(0, 24),
        stageText: String(body.stageText || "").slice(0, 80),
        backend: body.backend ? String(body.backend).slice(0, 16) : null,
        loadMs: typeof body.loadMs === "number" ? Math.round(body.loadMs) : 0,
        warmupMs: typeof body.warmupMs === "number" ? Math.round(body.warmupMs) : 0,
        fps: typeof body.fps === "number" ? Number(body.fps.toFixed(1)) : 0,
        avgTotalMs: typeof body.avgTotalMs === "number" ? Math.round(body.avgTotalMs) : 0,
        avgPreprocessMs:
          typeof body.avgPreprocessMs === "number" ? Math.round(body.avgPreprocessMs) : 0,
        avgInferenceMs:
          typeof body.avgInferenceMs === "number" ? Math.round(body.avgInferenceMs) : 0,
        avgPostprocessMs:
          typeof body.avgPostprocessMs === "number" ? Math.round(body.avgPostprocessMs) : 0,
        worstTotalMs: typeof body.worstTotalMs === "number" ? Math.round(body.worstTotalMs) : 0,
        detectionsCount:
          typeof body.detectionsCount === "number" ? Math.round(body.detectionsCount) : 0,
        topObjectText: String(body.topObjectText || "").slice(0, 100),
        motionText: String(body.motionText || "").slice(0, 100),
        errorText: body.errorText ? String(body.errorText).slice(0, 300) : null,
      };
      telemetryHistory.push(entry);
      if (telemetryHistory.length > 200) {
        telemetryHistory.shift();
      }
      telemetryAppendCount += 1;
      if (telemetryAppendCount % 100 === 0) {
        void fs.promises
          .writeFile(
            TELEMETRY_LOG_PATH,
            telemetryHistory.map((item) => JSON.stringify(item)).join("\n") + "\n",
            "utf8"
          )
          .catch(() => {});
      } else {
        void fs.promises
          .appendFile(TELEMETRY_LOG_PATH, JSON.stringify(entry) + "\n", "utf8")
          .catch(() => {});
      }
      const sessionId = typeof body.sessionId === "string" ? body.sessionId : undefined;
      walkSessionManager.logEvent(sessionId, "client", `yolo_${entry.event}`, {
        phase: entry.phase,
        stageText: entry.stageText,
        backend: entry.backend,
        loadMs: entry.loadMs,
        warmupMs: entry.warmupMs,
        fps: entry.fps,
        avgTotalMs: entry.avgTotalMs,
        avgPreprocessMs: entry.avgPreprocessMs,
        avgInferenceMs: entry.avgInferenceMs,
        avgPostprocessMs: entry.avgPostprocessMs,
        worstTotalMs: entry.worstTotalMs,
        detectionsCount: entry.detectionsCount,
        topObjectText: entry.topObjectText,
        motionText: entry.motionText,
        errorText: entry.errorText,
      });
      res.status(204).end();
    } catch {
      res.status(400).end();
    }
  });

  app.get("/api/telemetry/yolo", (_req, res) => {
    res.json({
      count: telemetryHistory.length,
      latest: telemetryHistory[telemetryHistory.length - 1] ?? null,
      recent: telemetryHistory.slice(-25),
    });
  });

  app.post("/api/walk-log/event", (req, res) => {
    if (!allowIosRate(req, 180)) {
      res.status(429).end();
      return;
    }
    try {
      const body = (req.body && typeof req.body === "object" ? req.body : {}) as Record<
        string,
        unknown
      >;
      const sessionId = typeof body.sessionId === "string" ? body.sessionId : undefined;
      const event = typeof body.event === "string" ? body.event : "client_event";
      const data =
        body.data && typeof body.data === "object"
          ? ({ ...(body.data as Record<string, unknown>) } as Record<string, unknown>)
          : {};
      if (
        typeof body.snapshotJpegBase64 === "string" &&
        body.snapshotJpegBase64.length > 200 &&
        body.snapshotJpegBase64.length <= 450_000
      ) {
        const cleanB64 = body.snapshotJpegBase64.replace(/^data:image\/jpeg;base64,/, "");
        const buf = Buffer.from(cleanB64, "base64");
        const snapFile = walkSessionManager.saveSnapshot(sessionId, event, buf);
        if (snapFile) {
          data.snapshotFile = snapFile;
        }
      }
      walkSessionManager.logEvent(sessionId, "client", event, data);
      res.status(204).end();
    } catch {
      res.status(400).end();
    }
  });

  app.get("/api/walk-log/latest", (_req, res) => {
    res.setHeader("Cache-Control", "no-store");
    res.json(walkSessionManager.getLatestSummary());
  });

  app.get("/api/walk-log/events", (req, res) => {
    if (!allowIosRate(req, 120)) {
      res.status(429).json({ error: "rate_limited" });
      return;
    }
    const rawLimit = Number(req.query.limit ?? 250);
    const limit = Number.isFinite(rawLimit) ? Math.max(1, Math.min(500, Math.floor(rawLimit))) : 250;
    const rawSession = typeof req.query.sessionId === "string" ? req.query.sessionId.trim() : undefined;
    const sessionId = rawSession && /^[A-Za-z0-9_-]{6,64}$/.test(rawSession) ? rawSession : undefined;
    res.setHeader("Cache-Control", "no-store");
    res.json(walkSessionManager.getSessionEvents(sessionId, limit));
  });

  app.get("/api/walk-log/snapshot/:filename", (req, res) => {
    if (!allowIosRate(req, 120)) {
      res.status(429).json({ error: "rate_limited" });
      return;
    }
    const filename = String(req.params.filename || "");
    if (!/^[A-Za-z0-9._-]+\.jpg$/.test(filename)) {
      res.status(400).json({ error: "invalid_filename" });
      return;
    }
    const rawSession = typeof req.query.sessionId === "string" ? req.query.sessionId.trim() : undefined;
    const sessionId = rawSession && /^[A-Za-z0-9_-]{6,64}$/.test(rawSession) ? rawSession : undefined;
    const resolvedPath = walkSessionManager.resolveSnapshotPath(filename, sessionId);
    if (!resolvedPath) {
      res.status(404).json({ error: "not_found" });
      return;
    }
    res.setHeader("Cache-Control", "no-store");
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.type("image/jpeg").sendFile(resolvedPath);
  });

  // --- Native iOS Telemetry & Debug Snapshot Endpoints ---
  const IOS_LOG_DIR = path.resolve(__dirname, "walk_logs");
  const IOS_SNAPSHOT_DIR = path.resolve(IOS_LOG_DIR, "ios-snapshots");
  const IOS_LATEST_PATH = path.resolve(IOS_LOG_DIR, "ios-latest.json");
  const iosSessions: Record<string, unknown>[] = [];

  const verifyIosTelemetryToken = (req: express.Request): boolean => {
    const expected = (process.env.IOS_TELEMETRY_TOKEN || "").trim();
    if (!expected) return true;
    const provided = String(req.headers["x-ledsagare-token"] || "").trim();
    const expectedBuf = Buffer.from(expected, "utf8");
    const providedBuf = Buffer.from(provided, "utf8");
    if (expectedBuf.length !== providedBuf.length) return false;
    return crypto.timingSafeEqual(expectedBuf, providedBuf);
  };

  const safeNum = (v: unknown, fallback = 0): number =>
    typeof v === "number" && Number.isFinite(v) ? v : fallback;

  app.post("/api/ios/telemetry", (req, res) => {
    if (!verifyIosTelemetryToken(req)) {
      res.status(401).json({ error: "unauthorized" });
      return;
    }
    if (!allowIosRate(req, 60)) {
      res.status(429).json({ error: "rate_limited" });
      return;
    }
    try {
      const body = (req.body && typeof req.body === "object" ? req.body : {}) as Record<
        string,
        unknown
      >;
      const rawSessionId = typeof body.sessionId === "string" ? body.sessionId.trim() : "";
      const sessionId = /^[A-Za-z0-9._-]{1,64}$/.test(rawSessionId)
        ? rawSessionId
        : `ios-${Date.now()}`;

      let snapshotFile: string | null = null;
      if (
        typeof body.snapshotJpegBase64 === "string" &&
        body.snapshotJpegBase64.length > 200 &&
        body.snapshotJpegBase64.length <= 350_000
      ) {
        const cleanB64 = body.snapshotJpegBase64.replace(/^data:image\/jpeg;base64,/, "");
        const buf = Buffer.from(cleanB64, "base64");
        if (buf.length > 100 && buf.length <= 260_000 && buf[0] === 0xff && buf[1] === 0xd8) {
          fs.mkdirSync(IOS_SNAPSHOT_DIR, { recursive: true });
          const fileName = `${sessionId}-${Date.now()}.jpg`;
          const target = path.resolve(IOS_SNAPSHOT_DIR, fileName);
          if (target.startsWith(IOS_SNAPSHOT_DIR + path.sep)) {
            fs.writeFileSync(target, buf);
            snapshotFile = fileName;
            const existingFiles = fs
              .readdirSync(IOS_SNAPSHOT_DIR)
              .filter((f) => f.endsWith(".jpg"))
              .sort();
            while (existingFiles.length > 40) {
              const oldest = existingFiles.shift();
              if (oldest) {
                const oldestPath = path.resolve(IOS_SNAPSHOT_DIR, oldest);
                if (oldestPath.startsWith(IOS_SNAPSHOT_DIR + path.sep)) {
                  try {
                    fs.unlinkSync(oldestPath);
                  } catch {
                    // ignore cleanup race
                  }
                }
              }
            }
          }
        }
      }

      const rawSamples = Array.isArray(body.recentSamples) ? body.recentSamples.slice(-60) : [];
      const recentSamples = rawSamples
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === "object"))
        .map((s) => ({
          tSec: Number(safeNum(s.tSec).toFixed(1)),
          fps: Number(safeNum(s.fps).toFixed(1)),
          worstFrameMs: Number(safeNum(s.worstFrameMs).toFixed(1)),
          micRms: Number(safeNum(s.micRms).toFixed(3)),
          voiceProc: Boolean(s.voiceProc),
          pitchDeg: Math.round(safeNum(s.pitchDeg)),
          thermal: String(s.thermal || "unknown").slice(0, 16),
          batteryPct: Math.round(safeNum(s.batteryPct, -1)),
          state: String(s.state || "unknown").slice(0, 24),
        }));

      const rawEvents = Array.isArray(body.recentEvents) ? body.recentEvents.slice(-100) : [];
      const recentEvents = rawEvents
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === "object"))
        .map((e) => ({
          tSec: Number(safeNum(e.tSec).toFixed(1)),
          type: String(e.type || "event").slice(0, 40),
          detail: String(e.detail || "").slice(0, 200),
        }));

      const record: Record<string, unknown> = {
        receivedAt: new Date().toISOString(),
        sessionId,
        buildVersion: String(body.buildVersion || "unknown").slice(0, 24),
        deviceModel: String(body.deviceModel || "unknown").slice(0, 32),
        iosVersion: String(body.iosVersion || "unknown").slice(0, 24),
        hasLiDAR: Boolean(body.hasLiDAR),
        startedAtIso: String(body.startedAtIso || "").slice(0, 40),
        durationSec: Number(safeNum(body.durationSec).toFixed(1)),
        sampleCount: Math.max(0, Math.round(safeNum(body.sampleCount))),
        fpsMin: Number(safeNum(body.fpsMin).toFixed(1)),
        fpsAvg: Number(safeNum(body.fpsAvg).toFixed(1)),
        fpsMax: Number(safeNum(body.fpsMax).toFixed(1)),
        worstFrameMsPeak: Number(safeNum(body.worstFrameMsPeak).toFixed(1)),
        voiceProcessingActive: Boolean(body.voiceProcessingActive),
        audioRoute: String(body.audioRoute || "unknown").slice(0, 80),
        thermalPeak: String(body.thermalPeak || "unknown").slice(0, 16),
        batteryStartPct: Math.round(safeNum(body.batteryStartPct, -1)),
        batteryEndPct: Math.round(safeNum(body.batteryEndPct, -1)),
        stopTestCount: Math.max(0, Math.round(safeNum(body.stopTestCount))),
        maxStopPreemptMs: Number(safeNum(body.maxStopPreemptMs).toFixed(2)),
        latestSnapshotFile: snapshotFile,
        recentSamples,
        recentEvents,
      };

      const existingIdx = iosSessions.findIndex((s) => s.sessionId === sessionId);
      if (existingIdx >= 0) {
        const prevSnap = iosSessions[existingIdx].latestSnapshotFile;
        if (!record.latestSnapshotFile && typeof prevSnap === "string") {
          record.latestSnapshotFile = prevSnap;
        }
        iosSessions[existingIdx] = record;
      } else {
        iosSessions.push(record);
        if (iosSessions.length > 20) {
          iosSessions.shift();
        }
      }

      fs.mkdirSync(IOS_LOG_DIR, { recursive: true });
      fs.writeFileSync(IOS_LATEST_PATH, JSON.stringify(iosSessions, null, 2), "utf8");

      walkSessionManager.logEvent(sessionId, "client", "ios_telemetry_sync", {
        buildVersion: record.buildVersion,
        fpsAvg: record.fpsAvg,
        worstFrameMsPeak: record.worstFrameMsPeak,
        voiceProcessingActive: record.voiceProcessingActive,
        audioRoute: record.audioRoute,
        thermalPeak: record.thermalPeak,
        stopTestCount: record.stopTestCount,
        latestSnapshotFile: record.latestSnapshotFile,
      });

      res.status(200).json({ ok: true, sessionId, snapshotFile });
    } catch {
      res.status(400).json({ error: "invalid_payload" });
    }
  });

  app.get("/api/ios/telemetry/latest", (req, res) => {
    if (!verifyIosTelemetryToken(req)) {
      res.status(401).json({ error: "unauthorized" });
      return;
    }
    if (!allowIosRate(req, 120)) {
      res.status(429).json({ error: "rate_limited" });
      return;
    }
    let sessions = iosSessions;
    if (sessions.length === 0 && fs.existsSync(IOS_LATEST_PATH)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(IOS_LATEST_PATH, "utf8"));
        if (Array.isArray(parsed)) {
          sessions = parsed as Record<string, unknown>[];
        }
      } catch {
        // ignore parse failure
      }
    }
    const latest = sessions[sessions.length - 1] ?? null;
    res.setHeader("Cache-Control", "no-store");
    res.json({
      count: sessions.length,
      latestSession: latest,
      recentSessions: sessions.slice(-5).map((s) => ({
        sessionId: s.sessionId,
        receivedAt: s.receivedAt,
        buildVersion: s.buildVersion,
        durationSec: s.durationSec,
        fpsAvg: s.fpsAvg,
        worstFrameMsPeak: s.worstFrameMsPeak,
        audioRoute: s.audioRoute,
        thermalPeak: s.thermalPeak,
        stopTestCount: s.stopTestCount,
        latestSnapshotFile: s.latestSnapshotFile,
      })),
    });
  });

  app.get("/api/ios/telemetry/snapshot/:filename", (req, res) => {
    if (!verifyIosTelemetryToken(req)) {
      res.status(401).json({ error: "unauthorized" });
      return;
    }
    if (!allowIosRate(req, 120)) {
      res.status(429).json({ error: "rate_limited" });
      return;
    }
    const filename = String(req.params.filename || "");
    if (!/^[A-Za-z0-9._-]+\.jpg$/.test(filename)) {
      res.status(400).json({ error: "invalid_filename" });
      return;
    }
    const resolved = path.resolve(IOS_SNAPSHOT_DIR, filename);
    if (!resolved.startsWith(IOS_SNAPSHOT_DIR + path.sep) || !fs.existsSync(resolved)) {
      res.status(404).json({ error: "not_found" });
      return;
    }
    res.type("image/jpeg").sendFile(resolved);
  });

  app.get("/api/version", (_req, res) => {
    res.setHeader("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");
    res.json({ buildId: APP_BUILD_ID });
  });

  app.get("/api/systemprompt.txt", (_req, res) => {
    const promptPath = path.resolve(__dirname, "public", "systemprompt.txt");
    if (!fs.existsSync(promptPath)) {
      res.status(404).type("text/plain; charset=utf-8").send("systemprompt.txt saknas");
      return;
    }
    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.setHeader("Content-Disposition", 'attachment; filename="systemprompt.txt"');
    res.sendFile(promptPath);
  });

  app.get("/altload", (_req, res) => {
    const helperPath = path.resolve(__dirname, "public", "altload.html");
    if (!fs.existsSync(helperPath)) {
      res.status(404).type("text/plain; charset=utf-8").send("altload.html saknas");
      return;
    }
    res.setHeader("Cache-Control", "no-store");
    res.type("text/html; charset=utf-8").sendFile(helperPath);
  });

  app.get("/api/ios/apps.json", async (_req, res) => {
    const fallbackManifest = {
      name: "Ellen — Din visuella ledsagare",
      identifier: "se.ledsagare.source",
      subtitle: "Din visuella ledsagare i realtid",
      description: "Officiell källa för Ellen — Din visuella ledsagare (iOS).",
      tintColor: "#1DD56E",
      featuredApps: ["se.ledsagare.app"],
      apps: [
        {
          name: "Ellen",
          bundleIdentifier: "se.ledsagare.app",
          developerName: "Ellen Systems",
          subtitle: "Din visuella ledsagare — 30 FPS lokal säkerhet, 3D-gyro och naturlig röstassistent.",
          localizedDescription:
            "Ellen är din visuella ledsagare för iPhone med 28–30 FPS lokal säkerhetsvakt på Neural Engine, 360° 3D-gyro, dov Apple Pay-startklang, automatisk mörkerlampa och full röstassistent.",
          tintColor: "#1DD56E",
          versions: [
            {
              version: "0.6.6",
              buildVersion: "31",
              date: "2027-01-02T16:40:00Z",
              localizedDescription:
                "Ellen 0.6.6 — Din visuella ledsagare (Bygge 31: strömsparande äkta OLED-ficklås, GPU-vila vid stillastående med omedelbar väckning, smart inomhus-GPS, autoreleasepool-minnesstädning, sammanhängande röstfrågor på 70 % volym samt tidsstyrd ficklampa med rösten).",
              downloadURL:
                "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.6.ipa",
              size: 80932000,
              minOSVersion: "16.0",
            },
            {
              version: "0.6.5",
              buildVersion: "30",
              date: "2026-12-30T14:05:00Z",
              localizedDescription:
                "Låst sparad guldversion: Ellen 0.6.5 — Din visuella ledsagare (Bygge 30: fälttestad 15m42s med smart objektsökning, tre-stegs textläsning, 100 % intakt ekoskydd och noll överhettning).",
              downloadURL:
                "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.5.ipa",
              size: 80922523,
              minOSVersion: "16.0",
            },
            {
              version: "0.6.4",
              buildVersion: "29",
              date: "2026-12-30T10:50:00Z",
              localizedDescription:
                "Låst sparad guldversion: Ellen 0.6.4 — Din visuella ledsagare (Bygge 29: fälttestad 8 min inne och ute med stabil 3D-djup-GPU, noll själv-ekon och sömlös linjeförnyelse).",
              downloadURL:
                "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.4.ipa",
              size: 80923680,
              minOSVersion: "16.0",
            },
            {
              version: "0.6.3",
              buildVersion: "28",
              date: "2026-12-30T10:02:34Z",
              localizedDescription:
                "Låst sparad guldversion: Ellen 0.6.3 — Din visuella ledsagare (Bygge 28: skottsäker kamerastart, Ficklås i 20s OLED-läge, Ellen medveten vid låst skärm, 28–30 FPS CPU-SIMD-skalning utan GPU-kö, ljudlös förvärmning av lokal varningsröst, dov Apple Pay-startklang och smaragdikon).",
              downloadURL:
                "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.3.ipa",
              size: 80922180,
              minOSVersion: "16.0",
            },
            {
              version: "0.6.1",
              buildVersion: "24",
              date: "2026-12-29T22:25:00Z",
              localizedDescription:
                "Låst sparad bästa guldversion: Ledsagare Native v0.6.1 (Bygge 24 — Stillastående frizon utan falska Stanna!, tvåvägs gyro-lutning upp och ner, exakt GPS-adress med gata och husnummer samt snabb internet-, väder- och nyhetssökning).",
              downloadURL:
                "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.6.1.ipa",
              size: 78893496,
              minOSVersion: "16.0",
            },
            {
              version: "0.5.9",
              buildVersion: "22",
              date: "2026-12-29T18:44:47Z",
              localizedDescription:
                "Låst sparad guldversion: Ledsagare Native v0.5.9 (Bygge 22 — 28-30 FPS Neural Engine reflexvakt som endast säger kort Stanna! utan dubbelprat + 16-strålars 3D-käpp + snabb molnöverlämning).",
              downloadURL:
                "https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/Ledsagare-0.5.9.ipa",
              size: 78875473,
              minOSVersion: "16.0",
            },
          ],
          permissions: [],
          userPermissions: {},
        },
      ],
      news: [],
    };

    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");

    try {
      const upstream = await fetch(
        `https://raw.githubusercontent.com/terraminingmc/Ellen-systems/builds/apps.json?t=${Date.now()}`,
        { signal: AbortSignal.timeout(4000) }
      );
      if (upstream.ok) {
        const text = await upstream.text();
        JSON.parse(text);
        res.send(text);
        return;
      }
    } catch {
      // Fallback to bundled manifest
    }
    res.send(JSON.stringify(fallbackManifest, null, 2));
  });

  // Kept ready for Step 2: version-matched ONNX Runtime Web WASM/MJS binaries
  const ortDistDir = path.resolve(__dirname, "node_modules", "onnxruntime-web", "dist");
  app.get("/api/ort/:filename", (req, res) => {
    const rawName = path.basename(req.params.filename || "");
    if (!/^ort-wasm-[a-z0-9._-]+\.(wasm|mjs)$/i.test(rawName)) {
      res.status(400).json({ error: "Invalid ONNX runtime asset name" });
      return;
    }
    const fullPath = path.join(ortDistDir, rawName);
    if (!fs.existsSync(fullPath)) {
      res.status(404).json({ error: "ONNX runtime asset not found" });
      return;
    }
    res.setHeader(
      "Content-Type",
      rawName.endsWith(".wasm") ? "application/wasm" : "application/javascript; charset=utf-8"
    );
    res.setHeader("Cache-Control", "public, max-age=604800, immutable");
    res.sendFile(fullPath);
  });

  // Disk-backed same-origin cache for local ONNX models & pre-rendered Zephyr audio clips
  // so server restarts never force slow cold fetches or repeat TTS calls
  const MODEL_CACHE_DIR = "/tmp/model-cache";
  try {
    fs.mkdirSync(MODEL_CACHE_DIR, { recursive: true });
  } catch {
    // Ignore mkdir error
  }

  const BUNDLED_AUDIO_DIR = path.resolve(__dirname, "server-audio");
  const readBundledOrCachedWav = (filename: string, diskPath: string, minBytes: number): Buffer | null => {
    const bundledPath = path.join(BUNDLED_AUDIO_DIR, filename);
    if (fs.existsSync(bundledPath)) {
      const buf = fs.readFileSync(bundledPath);
      if (buf.length > minBytes) return buf;
    }
    if (fs.existsSync(diskPath)) {
      const buf = fs.readFileSync(diskPath);
      if (buf.length > minBytes) return buf;
    }
    return null;
  };

  const STANNA_DISK_PATH = path.join(MODEL_CACHE_DIR, "stanna_zephyr_v1.wav");
  const WELCOME_DISK_PATH = path.join(MODEL_CACHE_DIR, "welcome_zephyr_v4.wav");
  const LOADING_MODELS_DISK_PATH = path.join(MODEL_CACHE_DIR, "loading_models_zephyr_v1.wav");
  const COUNTDOWN_DISK_PATH = path.join(MODEL_CACHE_DIR, "countdown_zephyr_v1.wav");
  const COUNTDOWN_YOLO_ONLY_DISK_PATH = path.join(MODEL_CACHE_DIR, "countdown_yolo_only_zephyr_v1.wav");
  let cachedStannaWav: Buffer | null = null;
  let stannaTtsPromise: Promise<Buffer> | null = null;
  let cachedWelcomeWav: Buffer | null = null;
  let welcomeTtsPromise: Promise<Buffer> | null = null;
  let cachedLoadingModelsWav: Buffer | null = null;
  let loadingModelsTtsPromise: Promise<Buffer> | null = null;
  let cachedCountdownWav: Buffer | null = null;
  let countdownTtsPromise: Promise<Buffer> | null = null;
  let cachedCountdownYoloOnlyWav: Buffer | null = null;
  let countdownYoloOnlyTtsPromise: Promise<Buffer> | null = null;

  const generateZephyrWav = async (text: string, style: string): Promise<Buffer> => {
    const interaction = await audioAi.interactions.create({
      model: "gemini-3.8-flash-lite-tts",
      input: [
        {
          type: "text",
          text,
          annotations: [
            {
              type: "speech_metadata",
              style,
            },
          ],
        },
      ],
      response_format: { type: "audio" },
      generation_config: {
        speech_config: [
          {
            language: "sv-SE",
            voice: "Zephyr",
          },
        ],
      },
      store: false,
    });
    const data = interaction.output_audio?.data;
    if (!data) {
      throw new Error("TTS returned no audio data");
    }
    return Buffer.from(data, "base64");
  };

  const loadStannaWav = async (): Promise<Buffer> => {
    if (cachedStannaWav) return cachedStannaWav;
    const pre = readBundledOrCachedWav("stanna_zephyr_v1.wav", STANNA_DISK_PATH, 2000);
    if (pre) {
      cachedStannaWav = pre;
      return pre;
    }
    if (!process.env.GEMINI_API_KEY) {
      throw new Error("API key missing");
    }
    if (!stannaTtsPromise) {
      stannaTtsPromise = generateZephyrWav(
        "Stanna!",
        "Clear, firm, calm Swedish safety alert word, crisp and immediate"
      )
        .then((buf) => {
          cachedStannaWav = buf;
          try {
            fs.writeFileSync(STANNA_DISK_PATH, buf);
          } catch {
            // Non-fatal disk cache write failure
          }
          return buf;
        })
        .finally(() => {
          stannaTtsPromise = null;
        });
    }
    return stannaTtsPromise;
  };

  const loadWelcomeWav = async (): Promise<Buffer> => {
    if (cachedWelcomeWav) return cachedWelcomeWav;
    const pre = readBundledOrCachedWav("welcome_zephyr_v4.wav", WELCOME_DISK_PATH, 4000);
    if (pre) {
      cachedWelcomeWav = pre;
      return pre;
    }
    if (!process.env.GEMINI_API_KEY) {
      throw new Error("API key missing");
    }
    if (!welcomeTtsPromise) {
      welcomeTtsPromise = generateZephyrWav(
        "Välkommen till Ledsagare ett punkt ett, testperson. Viktigt innan vi börjar: stå helt stilla och börja inte gå förrän allt är färdigladdat och jag har räknat ner tre, två, ett. Du kan testa både inomhus, i trappor och utomhus, ställa frågor med rösten eller trycka på Beskriv rummet. Om appen missar ett hinder eller gör fel säger du bara Markera och vad som hände, till exempel Markera missade stol eller Markera missade dörr. Stå kvar helt stilla nu medan jag laddar ner allt och beskriver rummet framför dig.",
        "Calm, clear, matter-of-fact natural Swedish navigation voice, steady pace, warm and respectful"
      )
        .then((buf) => {
          cachedWelcomeWav = buf;
          try {
            fs.writeFileSync(WELCOME_DISK_PATH, buf);
          } catch {
            // Non-fatal disk cache write failure
          }
          return buf;
        })
        .finally(() => {
          welcomeTtsPromise = null;
        });
    }
    return welcomeTtsPromise;
  };

  const loadLoadingModelsWav = async (): Promise<Buffer> => {
    if (cachedLoadingModelsWav) return cachedLoadingModelsWav;
    const pre = readBundledOrCachedWav("loading_models_zephyr_v1.wav", LOADING_MODELS_DISK_PATH, 4000);
    if (pre) {
      cachedLoadingModelsWav = pre;
      return pre;
    }
    if (!process.env.GEMINI_API_KEY) {
      throw new Error("API key missing");
    }
    if (!loadingModelsTtsPromise) {
      loadingModelsTtsPromise = generateZephyrWav(
        "Stå fortfarande helt stilla. Börja inte gå än. Jag laddar klart hinderdetekteringen och räknar ner så snart allt är klart.",
        "Calm, reassuring, matter-of-fact natural Swedish navigation voice, steady pace"
      )
        .then((buf) => {
          cachedLoadingModelsWav = buf;
          try {
            fs.writeFileSync(LOADING_MODELS_DISK_PATH, buf);
          } catch {
            // Non-fatal disk cache write failure
          }
          return buf;
        })
        .finally(() => {
          loadingModelsTtsPromise = null;
        });
    }
    return loadingModelsTtsPromise;
  };

  const loadCountdownWav = async (): Promise<Buffer> => {
    if (cachedCountdownWav) return cachedCountdownWav;
    const pre = readBundledOrCachedWav("countdown_zephyr_v1.wav", COUNTDOWN_DISK_PATH, 4000);
    if (pre) {
      cachedCountdownWav = pre;
      return pre;
    }
    if (!process.env.GEMINI_API_KEY) {
      throw new Error("API key missing");
    }
    if (!countdownTtsPromise) {
      countdownTtsPromise = generateZephyrWav(
        "Tre. Två. Ett. Allt är klart. Du kan börja gå.",
        "Calm, clear, crisp Swedish navigation countdown with brief steady pauses between numbers, reassuring and matter-of-fact"
      )
        .then((buf) => {
          cachedCountdownWav = buf;
          try {
            fs.writeFileSync(COUNTDOWN_DISK_PATH, buf);
          } catch {
            // Non-fatal disk cache write failure
          }
          return buf;
        })
        .finally(() => {
          countdownTtsPromise = null;
        });
    }
    return countdownTtsPromise;
  };

  const loadCountdownYoloOnlyWav = async (): Promise<Buffer> => {
    if (cachedCountdownYoloOnlyWav) return cachedCountdownYoloOnlyWav;
    const pre = readBundledOrCachedWav(
      "countdown_yolo_only_zephyr_v1.wav",
      COUNTDOWN_YOLO_ONLY_DISK_PATH,
      4000
    );
    if (pre) {
      cachedCountdownYoloOnlyWav = pre;
      return pre;
    }
    if (!process.env.GEMINI_API_KEY) {
      throw new Error("API key missing");
    }
    if (!countdownYoloOnlyTtsPromise) {
      countdownYoloOnlyTtsPromise = generateZephyrWav(
        "Djupmodellen kunde inte laddas, men hinderdetekteringen är klar. Tre. Två. Ett. Du kan börja gå.",
        "Calm, clear, honest Swedish navigation voice with brief steady pauses in the countdown"
      )
        .then((buf) => {
          cachedCountdownYoloOnlyWav = buf;
          try {
            fs.writeFileSync(COUNTDOWN_YOLO_ONLY_DISK_PATH, buf);
          } catch {
            // Non-fatal disk cache write failure
          }
          return buf;
        })
        .finally(() => {
          countdownYoloOnlyTtsPromise = null;
        });
    }
    return countdownYoloOnlyTtsPromise;
  };

  app.get("/api/alerts/stanna.wav", async (_req, res) => {
    try {
      const buf = await loadStannaWav();
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("Cache-Control", "public, max-age=604800, immutable");
      res.send(buf);
    } catch (err) {
      console.warn("[alerts/stanna] TTS error:", err instanceof Error ? err.message : err);
      res.status(502).json({ error: "Could not generate alert clip" });
    }
  });

  app.get("/api/alerts/welcome.wav", async (_req, res) => {
    const pre = cachedWelcomeWav ?? readBundledOrCachedWav("welcome_zephyr_v4.wav", WELCOME_DISK_PATH, 4000);
    if (pre) {
      cachedWelcomeWav = pre;
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("Cache-Control", "public, max-age=604800, immutable");
      res.send(pre);
      return;
    }
    // Fall back immediately to Gemini 4 Live (same Zephyr voice) so TTS daily rate limits never stall startup
    res.status(204).end();
  });

  app.get("/api/alerts/loading_models.wav", async (_req, res) => {
    try {
      const buf = await loadLoadingModelsWav();
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("Cache-Control", "public, max-age=604800, immutable");
      res.send(buf);
    } catch (err) {
      console.warn("[alerts/loading_models] TTS error:", err instanceof Error ? err.message : err);
      res.status(502).json({ error: "Could not generate loading clip" });
    }
  });

  app.get("/api/alerts/countdown.wav", async (_req, res) => {
    try {
      const buf = await loadCountdownWav();
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("Cache-Control", "public, max-age=604800, immutable");
      res.send(buf);
    } catch (err) {
      console.warn("[alerts/countdown] TTS error:", err instanceof Error ? err.message : err);
      res.status(502).json({ error: "Could not generate countdown clip" });
    }
  });

  app.get("/api/alerts/countdown_yolo_only.wav", async (_req, res) => {
    try {
      const buf = await loadCountdownYoloOnlyWav();
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("Cache-Control", "public, max-age=604800, immutable");
      res.send(buf);
    } catch (err) {
      console.warn("[alerts/countdown_yolo_only] TTS error:", err instanceof Error ? err.message : err);
      res.status(502).json({ error: "Could not generate countdown clip" });
    }
  });

  let cachedYoloModelBuffer: Buffer | null = null;
  let yoloFetchPromise: Promise<Buffer> | null = null;
  const YOLO_UPSTREAM_URL =
    "https://huggingface.co/giangndm/yolo11-onnx/resolve/main/yolo11n_320.onnx";
  const YOLO_DISK_PATH = path.join(MODEL_CACHE_DIR, "yolo11n_320.onnx");

  const loadYoloModel = async (): Promise<Buffer> => {
    if (cachedYoloModelBuffer) return cachedYoloModelBuffer;
    if (fs.existsSync(YOLO_DISK_PATH)) {
      const diskBuf = fs.readFileSync(YOLO_DISK_PATH);
      if (diskBuf.length > 5_000_000) {
        cachedYoloModelBuffer = diskBuf;
        return diskBuf;
      }
    }
    if (!yoloFetchPromise) {
      yoloFetchPromise = fetch(YOLO_UPSTREAM_URL, {
        signal: AbortSignal.timeout(30000),
      })
        .then(async (upstream) => {
          if (!upstream.ok) {
            throw new Error(`Upstream YOLO download failed (${upstream.status})`);
          }
          return Buffer.from(await upstream.arrayBuffer());
        })
        .then((buf) => {
          cachedYoloModelBuffer = buf;
          try {
            fs.writeFileSync(YOLO_DISK_PATH, buf);
          } catch {
            // Non-fatal disk cache write failure
          }
          return buf;
        })
        .finally(() => {
          yoloFetchPromise = null;
        });
    }
    return yoloFetchPromise;
  };

  app.get("/api/models/yolo11n_320.onnx", async (_req, res) => {
    try {
      const buf = await loadYoloModel();
      res.setHeader("Content-Type", "application/octet-stream");
      res.setHeader("Cache-Control", "public, max-age=604800, immutable");
      res.send(buf);
    } catch (err) {
      console.warn("[models/yolo] download error:", err instanceof Error ? err.message : err);
      res.status(502).json({ error: "Could not load YOLO11n model right now" });
    }
  });

  // Same-origin proxy + disk cache for MiDaS v2.1 Small 256x256 FP16 ONNX depth weights (31.7 MB, MIT license)
  let cachedDepthModelBuffer: Buffer | null = null;
  let depthFetchPromise: Promise<Buffer> | null = null;
  const DEPTH_UPSTREAM_URL =
    "https://huggingface.co/simonguest/midas_v21_small_256x256-ONNX/resolve/main/onnx/model.onnx";
  const DEPTH_DISK_PATH = path.join(MODEL_CACHE_DIR, "midas_v21_small_256.onnx");

  const loadDepthModel = async (): Promise<Buffer> => {
    if (cachedDepthModelBuffer) return cachedDepthModelBuffer;
    if (fs.existsSync(DEPTH_DISK_PATH)) {
      const diskBuf = fs.readFileSync(DEPTH_DISK_PATH);
      if (diskBuf.length > 20_000_000) {
        cachedDepthModelBuffer = diskBuf;
        return diskBuf;
      }
    }
    if (!depthFetchPromise) {
      depthFetchPromise = fetch(DEPTH_UPSTREAM_URL, {
        signal: AbortSignal.timeout(45000),
      })
        .then(async (upstream) => {
          if (!upstream.ok) {
            throw new Error(`Upstream depth model download failed (${upstream.status})`);
          }
          return Buffer.from(await upstream.arrayBuffer());
        })
        .then((buf) => {
          cachedDepthModelBuffer = buf;
          try {
            fs.writeFileSync(DEPTH_DISK_PATH, buf);
          } catch {
            // Non-fatal disk cache write failure
          }
          return buf;
        })
        .finally(() => {
          depthFetchPromise = null;
        });
    }
    return depthFetchPromise;
  };

  app.get("/api/models/midas_v21_small_256.onnx", async (_req, res) => {
    try {
      const buf = await loadDepthModel();
      res.setHeader("Content-Type", "application/octet-stream");
      res.setHeader("Cache-Control", "public, max-age=604800, immutable");
      res.send(buf);
    } catch (err) {
      console.warn("[models/depth] download error:", err instanceof Error ? err.message : err);
      res.status(502).json({ error: "Could not load depth model right now" });
    }
  });

  // Pre-warm local models & bundled Zephyr startup/alert WAVs on server boot
  void loadYoloModel().catch(() => {});
  void loadDepthModel().catch(() => {});
  void loadStannaWav().catch(() => {});
  void loadLoadingModelsWav().catch(() => {});
  void loadCountdownWav().catch(() => {});
  void loadCountdownYoloOnlyWav().catch(() => {});

  const server = http.createServer(app);

  if (process.env.NODE_ENV !== "production") {
    process.env.DISABLE_HMR = "true";
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        ws: false,
      },
      appType: "spa",
    });
    app.get("/@vite/client", async (_req, res, next) => {
      try {
        const result = await vite.transformRequest("/@vite/client");
        if (!result?.code) {
          next();
          return;
        }
        const patched = result.code
          .replace(
            "transport.connect(createHMRHandler(handleMessage));",
            "/* HMR disabled in preview environment */"
          )
          .replace(
            'else throw new SendBeforeConnectError("send was called before connect");',
            "else return;"
          );
        res.setHeader("Content-Type", "application/javascript; charset=utf-8");
        res.setHeader("Cache-Control", "no-store");
        res.send(patched);
      } catch (err) {
        next(err);
      }
    });
    app.get("/sw.js", (_req, res) => {
      res.setHeader("Content-Type", "application/javascript; charset=utf-8");
      res.setHeader("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");
      res.setHeader("Service-Worker-Allowed", "/");
      res.send(`// Dev kill-switch SW: removes any trapped Workbox cache from earlier builds
self.addEventListener("install", () => {
  self.skipWaiting();
});
self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.map((k) => caches.delete(k))))
      .then(() => self.registration.unregister())
      .then(() => self.clients.matchAll({ type: "window", includeUncontrolled: true }))
      .then((clients) => {
        for (const client of clients) {
          try { client.navigate(client.url); } catch {}
        }
      })
  );
});
`);
    });
    app.get("/registerSW.js", (_req, res) => {
      res.setHeader("Content-Type", "application/javascript; charset=utf-8");
      res.setHeader("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");
      res.send("/* dev mode: SW disabled */\n");
    });
    app.use((req, res, next) => {
      if (!req.path.startsWith("/api/models/") && !req.path.startsWith("/api/ort/")) {
        const origSetHeader = res.setHeader.bind(res);
        res.setHeader = ((name: string, value: number | string | readonly string[]) => {
          if (name.toLowerCase() === "cache-control") {
            return origSetHeader(name, "no-store, no-cache, must-revalidate, max-age=0");
          }
          return origSetHeader(name, value);
        }) as typeof res.setHeader;
        origSetHeader("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");
      }
      next();
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.use((_req, res) => {
      res.setHeader("Cache-Control", "no-store, no-cache, must-revalidate");
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  const wss = new WebSocketServer({
    noServer: true,
    perMessageDeflate: false,
  });

  server.on("upgrade", (req, socket, head) => {
    try {
      const reqUrl = new URL(req.url ?? "/", `http://${req.headers.host ?? "localhost"}`);
      if (reqUrl.pathname === "/live") {
        wss.handleUpgrade(req, socket, head, (ws) => {
          wss.emit("connection", ws, req);
        });
        return;
      }
    } catch {
      socket.destroy();
      return;
    }
    socket.destroy();
  });

  wss.on("connection", async (clientWs, req) => {
    if (!process.env.GEMINI_API_KEY) {
      sendJson(clientWs, {
        type: "error",
        message: "GEMINI_API_KEY saknas på servern. Kontrollera Settings > Secrets.",
      });
      clientWs.close();
      return;
    }

    let walkSessionId: string | undefined;
    let isReconnect = false;
    let isFullDuplexClient = false;
    let clientPlatform = "web";
    try {
      const reqUrl = new URL(req.url ?? "/live", `http://${req.headers.host ?? "localhost"}`);
      walkSessionId = reqUrl.searchParams.get("sid") || undefined;
      isReconnect = reqUrl.searchParams.get("reconnect") === "1";
      isFullDuplexClient = reqUrl.searchParams.get("duplex") === "1";
      clientPlatform = (reqUrl.searchParams.get("client") || "web").slice(0, 16);
    } catch {
      walkSessionId = undefined;
    }
    const sessionMeta = walkSessionManager.ensureSession(walkSessionId);
    const sid = sessionMeta.sessionId;
    walkSessionManager.logEvent(sid, "server", "live_ws_connect", {
      isReconnect,
      isFullDuplexClient,
      clientPlatform,
      ua: String(req.headers["user-agent"] || "").slice(0, 140),
    });

    let closed = false;
    let session: Awaited<ReturnType<typeof liveAi.live.connect>> | null = null;
    let isModelSpeaking = false;
    let lastModelActivityAt = 0;
    let droppingInterruptedTail = false;
    let dropTailUntil = 0;
    let preemptedTurnActive = false;
    let preemptedUntil = 0;
    let lastVideoJpeg: Buffer | null = null;
    let currentPromptType: string | null = null;
    let currentPromptAt = 0;
    let firstAudioMsForTurn: number | null = null;
    let turnAudioBytes = 0;
    let turnOutputText = "";
    let pendingUserInputText = "";
    let audioStreamActive = false;
    let lastAudioInAt = 0;
    let lastYoloAfterStopAt = 0;
    let lastTurnCompletedAt = 0;
    let stairsDownAlertSentForTurn = false;
    let lastStairsDownAlertAt = 0;
    let lastBookmarkSentAt = 0;
    let currentPromptSpeedMps: number | null = null;
    let currentPromptMotionState: string | null = null;
    let currentPromptTempo: string | null = null;
    const recentCloudUtterances: string[] = [];
    const recentCloudTimedUtterances: Array<{ text: string; at: number }> = [];
    let latestLocalVisionContext: {
      localOcrText: string;
      barcodeSummary: string;
      handSummary: string;
      updatedAt: number;
    } | null = null;
    let latestMotionContext: {
      pitchDeg: number;
      rollDeg: number;
      headingDeg: number | null;
      speedMps: number;
      motionState: string;
      updatedAt: number;
    } | null = null;
    let latestLocationContext: LiveLocationSnapshot | null = null;
    let latestLocationStatus: LocationAuthStatus = "unknown";
    let lastLoggedLocationAddress = "";
    const locationRefreshWaiters: Array<(loc: LiveLocationSnapshot | null) => void> = [];
    const localDetailWaiters: Array<() => void> = [];

    const resolveLocalDetailWaiters = () => {
      while (localDetailWaiters.length > 0) {
        const w = localDetailWaiters.shift();
        try {
          w?.();
        } catch {
          // Ignore waiter errors
        }
      }
    };

    const ensureFreshLocalDetail = async (timeoutMs = 1500) => {
      if (
        latestLocalVisionContext &&
        Date.now() - latestLocalVisionContext.updatedAt <= 1200
      ) {
        return latestLocalVisionContext;
      }
      if (closed || clientWs.readyState !== WebSocket.OPEN) {
        return latestLocalVisionContext;
      }
      sendJson(clientWs, { type: "request_local_detail" });
      await new Promise<void>((resolve) => {
        let settled = false;
        const done = () => {
          if (settled) return;
          settled = true;
          resolve();
        };
        localDetailWaiters.push(done);
        setTimeout(() => {
          const idx = localDetailWaiters.indexOf(done);
          if (idx >= 0) localDetailWaiters.splice(idx, 1);
          done();
        }, timeoutMs);
      });
      return latestLocalVisionContext;
    };

    const resolveLocationWaiters = (loc: LiveLocationSnapshot | null) => {
      while (locationRefreshWaiters.length > 0) {
        const w = locationRefreshWaiters.shift();
        try {
          w?.(loc);
        } catch {
          // Ignore waiter errors
        }
      }
    };

    const ensureFreshLocation = async (timeoutMs = 2200): Promise<LiveLocationSnapshot | null> => {
      if (
        latestLocationContext &&
        Date.now() - latestLocationContext.updatedAt <= 2 * 60 * 60 * 1000
      ) {
        return latestLocationContext;
      }
      if (
        closed ||
        clientWs.readyState !== WebSocket.OPEN ||
        latestLocationStatus === "denied" ||
        latestLocationStatus === "restricted"
      ) {
        return null;
      }
      sendJson(clientWs, { type: "request_location_refresh" });
      return new Promise<LiveLocationSnapshot | null>((resolve) => {
        let settled = false;
        const done = (val: LiveLocationSnapshot | null) => {
          if (settled) return;
          settled = true;
          resolve(val);
        };
        locationRefreshWaiters.push(done);
        setTimeout(() => {
          const idx = locationRefreshWaiters.indexOf(done);
          if (idx >= 0) locationRefreshWaiters.splice(idx, 1);
          done(latestLocationContext);
        }, timeoutMs);
      });
    };

    const formatRecentHeadlineVisionCue = (): string => {
      if (!latestLocalVisionContext || Date.now() - latestLocalVisionContext.updatedAt > 4500) {
        return "";
      }
      const headline = latestLocalVisionContext.localOcrText.slice(0, 140).trim();
      if (!headline) return "";
      return ` [TYDLIG RUBRIK/SKYLT I BILD (nämn bara huvudnamnet en gång om relevant, läs aldrig finstilt text oombedd): "${headline}".]`;
    };

    const cacheIncomingLocalVision = (
      rawOcr: unknown,
      rawBarcode: unknown,
      rawHand: unknown,
      markRefreshed = false
    ) => {
      const cleanOcr =
        typeof rawOcr === "string"
          ? rawOcr
              .replace(/[\r\n\t]+/g, " / ")
              .replace(/[^a-zA-ZåäöÅÄÖ0-9 .,;:!?/+\-()%'"€$kr]/g, "")
              .trim()
              .slice(0, 360)
          : "";
      const cleanBarcode =
        typeof rawBarcode === "string"
          ? rawBarcode
              .replace(/[\r\n\t]+/g, " ")
              .replace(/[^a-zA-ZåäöÅÄÖ0-9 .,;:!?/+\-_=#&%]/g, "")
              .trim()
              .slice(0, 180)
          : "";
      const cleanHand = sanitizeShortSv(rawHand, 80);
      if (markRefreshed || cleanOcr || cleanBarcode || cleanHand) {
        latestLocalVisionContext = {
          localOcrText: cleanOcr,
          barcodeSummary: cleanBarcode,
          handSummary: cleanHand,
          updatedAt: Date.now(),
        };
      }
      if (markRefreshed) {
        resolveLocalDetailWaiters();
      }
    };

    const maybeEmitTranscriptBookmark = (spokenText: string) => {
      const trimmed = spokenText.trim();
      if (!trimmed) return;
      if (Date.now() - lastBookmarkSentAt < 7000) return;
      if (/\b(?:markera|anteckna|notera|missade|falsklarm)\b/i.test(trimmed)) {
        lastBookmarkSentAt = Date.now();
        const snapFile = walkSessionManager.saveSnapshot(sid, "voice_bookmark", lastVideoJpeg);
        walkSessionManager.logEvent(sid, "server", "voice_bookmark", {
          note: trimmed.slice(0, 240),
          source: "transcript_fallback",
          snapshotFile: snapFile,
        });
        sendJson(clientWs, {
          type: "bookmark_captured",
          note: trimmed.slice(0, 240),
          source: "transcript_fallback",
        });
      }
    };

    let isClientCameraPaused = { value: false };

    const closeOpenAudioStream = (reason: string) => {
      if (!audioStreamActive || closed || !session) return;
      audioStreamActive = false;
      try {
        session.sendRealtimeInput({ audioStreamEnd: true });
        walkSessionManager.logEvent(sid, "server", "audio_stream_end_sent", { reason });
      } catch {
        // Ignore if session closing
      }
    };

    let turnAccumulatedUserInputText = "";

    const flushPendingUserTranscript = (): boolean => {
      const userText = pendingUserInputText.trim();
      if (!userText) return false;
      pendingUserInputText = "";
      turnAccumulatedUserInputText = turnAccumulatedUserInputText
        ? `${turnAccumulatedUserInputText} ${userText}`.trim()
        : userText;
      if (
        isLikelyModelSelfEcho(userText, turnOutputText, recentCloudTimedUtterances) ||
        isLikelyModelSelfEcho(turnAccumulatedUserInputText, turnOutputText, recentCloudTimedUtterances)
      ) {
        walkSessionManager.logEvent(sid, "server", "self_echo_ignored", {
          text: turnAccumulatedUserInputText.slice(0, 160),
          suppressedTurn: currentPromptType === null,
        });
        if (currentPromptType === null) {
          // Hard server-side circuit breaker: silence & drop the entire unsolicited echo-reply turn
          // all the way until turnComplete (8.5s ceiling) AND flush any already-buffered audio on iPhone!
          closeOpenAudioStream("self_echo_abort");
          isModelSpeaking = false;
          preemptedTurnActive = true;
          preemptedUntil = Date.now() + 8500;
          turnOutputText = "";
          turnAudioBytes = 0;
          turnAccumulatedUserInputText = "";
          sendJson(clientWs, { type: "interrupted" });
          return true;
        }
        return false;
      }
      walkSessionManager.logEvent(sid, "server", "user_said", {
        text: userText,
      });
      appendConversationMemory(sid, "user", userText);
      sendJson(clientWs, {
        type: "log_mirror",
        event: "user_said",
        data: { text: userText },
      });
      maybeEmitTranscriptBookmark(userText);
      return false;
    };

    const flushTurnLog = (interrupted: boolean) => {
      flushPendingUserTranscript();
      turnAccumulatedUserInputText = "";
      if (!turnOutputText && turnAudioBytes === 0 && !currentPromptType) return;
      const now = Date.now();
      const totalTurnMs = currentPromptAt > 0 ? now - currentPromptAt : null;
      const trimmedText = turnOutputText.trim();
      const wordCount = trimmedText ? trimmedText.split(/\s+/).filter(Boolean).length : 0;
      const turnSummary = {
        promptType: currentPromptType ?? "user_question_or_proactive",
        interrupted,
        text: trimmedText,
        wordCount,
        firstAudioMs: firstAudioMsForTurn,
        totalTurnMs,
        audioSec: Number((turnAudioBytes / 48000).toFixed(2)),
        speedMps: currentPromptSpeedMps,
        motionState: currentPromptMotionState,
        tempo: currentPromptTempo,
      };
      if (trimmedText && wordCount >= 2) {
        recentCloudUtterances.push(trimmedText.slice(0, 95));
        if (recentCloudUtterances.length > 3) {
          recentCloudUtterances.shift();
        }
        recentCloudTimedUtterances.push({ text: trimmedText.slice(0, 240), at: now });
        if (recentCloudTimedUtterances.length > 8) {
          recentCloudTimedUtterances.shift();
        }
        if (!interrupted) {
          appendConversationMemory(sid, "model", trimmedText);
        }
      }
      walkSessionManager.logEvent(sid, "server", "cloud_turn_end", turnSummary);
      sendJson(clientWs, {
        type: "log_mirror",
        event: "cloud_turn_end",
        data: turnSummary,
      });
      currentPromptType = null;
      currentPromptAt = 0;
      firstAudioMsForTurn = null;
      turnAudioBytes = 0;
      turnOutputText = "";
      stairsDownAlertSentForTurn = false;
      currentPromptSpeedMps = null;
      currentPromptMotionState = null;
      currentPromptTempo = null;
    };

    pruneSessionMemoryMaps();
    const savedResumeHandle = liveResumptionHandles.get(sid)?.handle;

    const connectGeminiLive = (resumeHandle?: string) =>
      liveAi.live.connect({
        model: "gemini-4-live",
        config: {
          responseModalities: [Modality.AUDIO],
          outputAudioTranscription: {},
          inputAudioTranscription: {},
          sessionResumption: resumeHandle ? { handle: resumeHandle } : {},
          realtimeInputConfig: {
            automaticActivityDetection: {
              prefixPaddingMs: 200,
              silenceDurationMs: 280,
            },
          },
          thinkingConfig: {
            thinkingLevel: ThinkingLevel.MINIMAL,
          },
          contextWindowCompression: {
            triggerTokens: "36000",
            slidingWindow: {
              targetTokens: "22000",
            },
          },
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: "Zephyr" },
            },
          },
          tools: [
            {
              functionDeclarations: [
                END_SESSION_TOOL,
                LOG_BOOKMARK_TOOL,
                SET_FLASHLIGHT_TOOL,
                SET_OBJECT_FINDER_TOOL,
                GET_PHONE_ORIENTATION_TOOL,
                REMEMBER_OBJECT_TOOL,
                GET_LOCAL_DETAIL_TOOL,
                SEARCH_LIVE_WEB_TOOL,
                FIND_NEARBY_PLACES_TOOL,
              ],
            },
          ],
          systemInstruction: STEP_ONE_SYSTEM_INSTRUCTION,
        },
        callbacks: {
          onmessage: (message: LiveServerMessage) => {
            if (closed) return;

            if (
              message.sessionResumptionUpdate?.resumable &&
              message.sessionResumptionUpdate.newHandle
            ) {
              liveResumptionHandles.set(sid, {
                handle: message.sessionResumptionUpdate.newHandle,
                updatedAt: Date.now(),
              });
            }

            if (message.goAway) {
              walkSessionManager.logEvent(sid, "server", "cloud_go_away", {
                timeLeft: message.goAway.timeLeft ?? null,
              });
              sendJson(clientWs, {
                type: "session_go_away",
                timeLeft: message.goAway.timeLeft,
              });
            }

            const content = message.serverContent;

            if (content?.inputTranscription?.text) {
              pendingUserInputText += content.inputTranscription.text;
              const combinedCheck = `${turnAccumulatedUserInputText} ${pendingUserInputText}`.trim();
              if (
                currentPromptType === null &&
                !preemptedTurnActive &&
                isLikelyModelSelfEcho(combinedCheck, turnOutputText, recentCloudTimedUtterances)
              ) {
                flushPendingUserTranscript();
                return;
              }
              sendJson(clientWs, {
                type: "input_transcript",
                text: content.inputTranscription.text,
              });
            }

            if (droppingInterruptedTail && Date.now() >= dropTailUntil) {
              droppingInterruptedTail = false;
            }
            if (preemptedTurnActive && Date.now() >= preemptedUntil) {
              preemptedTurnActive = false;
              preemptedUntil = 0;
            }

            if (content?.outputTranscription?.text) {
              if (!droppingInterruptedTail && !preemptedTurnActive) {
                if (flushPendingUserTranscript()) {
                  return;
                }
                const nowMs = Date.now();
                isModelSpeaking = true;
                lastModelActivityAt = nowMs;
                turnOutputText += content.outputTranscription.text;

                if (
                  !stairsDownAlertSentForTurn &&
                  nowMs - lastStairsDownAlertAt >= STAIRS_DOWN_ALERT_COOLDOWN_MS &&
                  detectsDownwardStairs(turnOutputText)
                ) {
                  stairsDownAlertSentForTurn = true;
                  lastStairsDownAlertAt = nowMs;
                  const excerpt = turnOutputText.trim().slice(0, 140);
                  walkSessionManager.logEvent(sid, "server", "cloud_stairs_down_alert", {
                    promptType: currentPromptType ?? "user_question_or_proactive",
                    excerpt,
                    elapsedFromPromptMs: currentPromptAt > 0 ? nowMs - currentPromptAt : null,
                    audioBytesSoFar: turnAudioBytes,
                  });
                  sendJson(clientWs, {
                    type: "stairs_down_alert",
                    promptType: currentPromptType ?? "user_question_or_proactive",
                    excerpt,
                  });
                }

                sendJson(clientWs, {
                  type: "output_transcript",
                  text: content.outputTranscription.text,
                });
              }
            }

            for (const part of content?.modelTurn?.parts ?? []) {
              if (part.inlineData?.data) {
                if (droppingInterruptedTail || preemptedTurnActive) {
                  continue;
                }
                if (flushPendingUserTranscript()) {
                  continue;
                }
                const now = Date.now();
                isModelSpeaking = true;
                lastModelActivityAt = now;
                const audioBuf = Buffer.from(part.inlineData.data, "base64");
                if (firstAudioMsForTurn === null && currentPromptAt > 0) {
                  firstAudioMsForTurn = now - currentPromptAt;
                  walkSessionManager.logEvent(sid, "server", "cloud_first_audio", {
                    promptType: currentPromptType ?? "user_question",
                    firstAudioMs: firstAudioMsForTurn,
                  });
                }
                turnAudioBytes += audioBuf.length;
                const packet = Buffer.allocUnsafe(1 + audioBuf.length);
                packet[0] = 0x03;
                audioBuf.copy(packet, 1);
                if (clientWs.readyState === WebSocket.OPEN && clientWs.bufferedAmount < 512_000) {
                  clientWs.send(packet, { binary: true });
                }
              }
            }

            for (const call of message.toolCall?.functionCalls ?? []) {
              if (
                call.id &&
                (call.name === "end_navigation_session" ||
                  call.name === "set_flashlight" ||
                  call.name === "set_object_finder")
              ) {
                walkSessionManager.logEvent(
                  sid,
                  "server",
                  call.name === "set_flashlight"
                    ? "tool_set_flashlight"
                    : call.name === "set_object_finder"
                      ? "tool_set_object_finder"
                      : "tool_end_session",
                  {
                    args: call.args ?? {},
                  }
                );
                sendJson(clientWs, {
                  type: "tool_call",
                  callId: call.id,
                  name: call.name,
                  args: call.args ?? {},
                });
              } else if (call.id && call.name === "get_phone_orientation") {
                const orient = latestMotionContext
                  ? describePhoneOrientationSv({
                      pitchDeg: latestMotionContext.pitchDeg,
                      rollDeg: latestMotionContext.rollDeg,
                      headingDeg:
                        latestMotionContext.headingDeg ??
                        latestLocationContext?.headingDeg ??
                        null,
                      speedMps: latestMotionContext.speedMps,
                      motionState: latestMotionContext.motionState,
                    })
                  : null;
                const toolResp: Record<string, unknown> = orient
                  ? {
                      status: "ok",
                      gyroActive: true,
                      ...orient,
                    }
                  : {
                      status: "waiting_for_motion",
                      gyroActive: true,
                      summarySv:
                        "Telefonens 3D-gyro håller precis på att synkas — be användaren vicka telefonen lätt eller fråga igen om en sekund.",
                    };
                walkSessionManager.logEvent(sid, "server", "tool_get_phone_orientation", {
                  hasMotion: Boolean(orient),
                  pitchDeg: orient?.pitchDeg ?? null,
                  rollDeg: orient?.rollDeg ?? null,
                  headingDeg: orient?.headingDeg ?? null,
                });
                try {
                  session?.sendToolResponse({
                    functionResponses: [
                      {
                        id: call.id,
                        name: call.name,
                        response: toolResp,
                      },
                    ],
                  });
                } catch {
                  // Ignore if session closing
                }
              } else if (call.id && call.name === "remember_object_location") {
                const rawArgs = (call.args && typeof call.args === "object"
                  ? call.args
                  : {}) as Record<string, unknown>;
                const item = sanitizeShortSv(rawArgs.item, 40);
                const location = sanitizeShortSv(rawArgs.location, 100);
                if (item && location) {
                  const list = walkVisualMemory.get(sid) ?? [];
                  const deduped = list.filter(
                    (entry) => entry.item.toLowerCase() !== item.toLowerCase()
                  );
                  deduped.push({ item, location, updatedAt: Date.now() });
                  while (deduped.length > 18) {
                    deduped.shift();
                  }
                  walkVisualMemory.set(sid, deduped);
                  walkSessionManager.logEvent(sid, "server", "visual_memory_saved", {
                    item,
                    location,
                  });
                }
                try {
                  session?.sendToolResponse({
                    functionResponses: [
                      {
                        id: call.id,
                        name: call.name,
                        response: { result: "Sparat i visuellt korttidsminne" },
                      },
                    ],
                  });
                } catch {
                  // Ignore if session closing
                }
              } else if (call.id && call.name === "log_test_bookmark") {
                const rawArgs = (call.args && typeof call.args === "object"
                  ? call.args
                  : {}) as Record<string, unknown>;
                const note =
                  typeof rawArgs.note === "string" && rawArgs.note.trim()
                    ? rawArgs.note.trim().slice(0, 240)
                    : pendingUserInputText.trim().slice(0, 240) || "Markering";
                const bmNow = Date.now();
                if (bmNow - lastBookmarkSentAt >= 7000) {
                  lastBookmarkSentAt = bmNow;
                  const snapFile = walkSessionManager.saveSnapshot(sid, "voice_bookmark", lastVideoJpeg);
                  walkSessionManager.logEvent(sid, "server", "voice_bookmark", {
                    note,
                    source: "gemini_tool",
                    snapshotFile: snapFile,
                  });
                  sendJson(clientWs, {
                    type: "bookmark_captured",
                    note,
                    source: "gemini_tool",
                  });
                }
                pendingUserInputText = "";
                try {
                  session?.sendToolResponse({
                    functionResponses: [
                      {
                        id: call.id,
                        name: call.name,
                        response: { result: "OK" },
                      },
                    ],
                  });
                } catch {
                  // Ignore if session closing
                }
              } else if (call.id && call.name === "get_local_detail_reading") {
                const callId = call.id;
                const callName = call.name;
                sendJson(clientWs, { type: "tool_lookup_ack", tool: callName });
                void (async () => {
                  const t0 = Date.now();
                  const freshCtx = await ensureFreshLocalDetail(1500);
                  if (closed) return;
                  const nowTs = Date.now();
                  const hasData =
                    freshCtx &&
                    nowTs - freshCtx.updatedAt <= 15000 &&
                    Boolean(freshCtx.localOcrText || freshCtx.barcodeSummary);
                  const savedMem = (walkVisualMemory.get(sid) ?? [])
                    .slice(-18)
                    .map((m) => `${m.item}: ${m.location}`);
                  const toolResp: Record<string, unknown> = hasData && freshCtx
                    ? {
                        localOcrText: freshCtx.localOcrText || null,
                        barcodeSummary: freshCtx.barcodeSummary || null,
                        ageMs: nowTs - freshCtx.updatedAt,
                        savedVisualMemoryFromWalk: savedMem.length > 0 ? savedMem : null,
                      }
                    : {
                        status:
                          "Ingen finstilt lokal text eller streckkod hittades i den färska 1024px-bilden — granska den färska 1024px-kamerabilden direkt eller guida lugnt användaren att rikta om/hålla närmare.",
                        savedVisualMemoryFromWalk: savedMem.length > 0 ? savedMem : null,
                      };
                  walkSessionManager.logEvent(sid, "server", "tool_get_local_detail", {
                    hasFreshCtx: Boolean(hasData),
                    hasOcr: Boolean(freshCtx?.localOcrText),
                    hasBarcode: Boolean(freshCtx?.barcodeSummary),
                    elapsedMs: Date.now() - t0,
                  });
                  try {
                    session?.sendToolResponse({
                      functionResponses: [
                        {
                          id: callId,
                          name: callName,
                          response: toolResp,
                        },
                      ],
                    });
                  } catch {
                    // Ignore if session closing
                  }
                })();
              } else if (call.id && call.name === "search_live_web_info") {
                const callId = call.id;
                const callName = call.name;
                const rawArgs = (call.args && typeof call.args === "object"
                  ? call.args
                  : {}) as Record<string, unknown>;
                const query =
                  typeof rawArgs.query === "string" && rawArgs.query.trim()
                    ? rawArgs.query.trim().slice(0, 260)
                    : pendingUserInputText.trim().slice(0, 260) || "aktuell information";
                const category =
                  typeof rawArgs.category === "string" ? rawArgs.category.trim().toLowerCase() : undefined;
                const city =
                  typeof rawArgs.city === "string" && rawArgs.city.trim()
                    ? rawArgs.city.trim().slice(0, 80)
                    : undefined;
                sendJson(clientWs, { type: "tool_lookup_ack", tool: callName });
                void (async () => {
                  const t0 = Date.now();
                  try {
                    const locSnap =
                      category === "weather" ||
                      /\b(?:väder|vädret|temperatur|regn|snö|prognos|grader)\b/i.test(query)
                        ? await ensureFreshLocation(1800)
                        : latestLocationContext;
                    const result = await fetchLiveWebInfo({
                      query,
                      category,
                      city,
                      location: locSnap,
                      locationStatus: latestLocationStatus,
                    });
                    if (!closed && result.sources.length > 0) {
                      sendJson(clientWs, {
                        type: "grounded_sources",
                        kind: "web",
                        sources: result.sources,
                      });
                    }
                    walkSessionManager.logEvent(sid, "server", "tool_search_live_web", {
                      query,
                      mode: result.mode,
                      hasLocation: Boolean(locSnap),
                      elapsedMs: Date.now() - t0,
                      sourcesCount: result.sources.length,
                    });
                    if (!closed) {
                      session?.sendToolResponse({
                        functionResponses: [
                          {
                            id: callId,
                            name: callName,
                            response: result.payload,
                          },
                        ],
                      });
                    }
                  } catch (err) {
                    const msg = err instanceof Error ? err.message : "Sökfel";
                    walkSessionManager.logEvent(sid, "server", "tool_search_live_web_error", {
                      query,
                      error: msg,
                    });
                    if (!closed) {
                      try {
                        session?.sendToolResponse({
                          functionResponses: [
                            {
                              id: callId,
                              name: callName,
                              response: {
                                error:
                                  "Kunde inte nå internetsökningen just nu. Berätta ärligt för användaren att aktuell webbinformation inte gick att hämta för ögonblicket.",
                              },
                            },
                          ],
                        });
                      } catch {
                        // Ignore if session closing
                      }
                    }
                  }
                })();
              } else if (call.id && call.name === "find_nearby_places") {
                const callId = call.id;
                const callName = call.name;
                const rawArgs = (call.args && typeof call.args === "object"
                  ? call.args
                  : {}) as Record<string, unknown>;
                const query =
                  typeof rawArgs.query === "string" && rawArgs.query.trim()
                    ? rawArgs.query.trim().slice(0, 260)
                    : pendingUserInputText.trim().slice(0, 260) || "var är jag gata och husnummer";
                sendJson(clientWs, { type: "tool_lookup_ack", tool: callName });
                void (async () => {
                  const t0 = Date.now();
                  try {
                    const locSnap = await ensureFreshLocation(2200);
                    const result = await findAddressAndNearbyPlaces({
                      query,
                      location: locSnap,
                      locationStatus: latestLocationStatus,
                    });
                    if (!closed && result.sources.length > 0) {
                      sendJson(clientWs, {
                        type: "grounded_sources",
                        kind: "maps",
                        sources: result.sources,
                      });
                    }
                    walkSessionManager.logEvent(sid, "server", "tool_find_nearby_places", {
                      query,
                      hasLocation: Boolean(locSnap),
                      locationStatus: latestLocationStatus,
                      accuracyMeters: locSnap ? Math.round(locSnap.accuracyMeters) : null,
                      elapsedMs: Date.now() - t0,
                      sourcesCount: result.sources.length,
                    });
                    if (!closed) {
                      session?.sendToolResponse({
                        functionResponses: [
                          {
                            id: callId,
                            name: callName,
                            response: result.payload,
                          },
                        ],
                      });
                    }
                  } catch (err) {
                    const msg = err instanceof Error ? err.message : "Kartsökfel";
                    walkSessionManager.logEvent(sid, "server", "tool_find_nearby_places_error", {
                      query,
                      error: msg,
                    });
                    if (!closed) {
                      try {
                        session?.sendToolResponse({
                          functionResponses: [
                            {
                              id: callId,
                              name: callName,
                              response: {
                                error:
                                  "Kunde inte hämta adress- eller kartinformation just nu. Berätta ärligt att platsuppslagningen inte gick att nå för tillfället.",
                              },
                            },
                          ],
                        });
                      } catch {
                        // Ignore if session closing
                      }
                    }
                  }
                })();
              }
            }

            if (content?.interrupted) {
              if (preemptedTurnActive) {
                preemptedTurnActive = false;
                preemptedUntil = 0;
              }
              if (droppingInterruptedTail) {
                // Keep droppingInterruptedTail active for the stale turnComplete that follows 1-30ms later
                dropTailUntil = Math.min(dropTailUntil, Date.now() + 260);
              } else {
                isModelSpeaking = false;
                flushTurnLog(true);
                sendJson(clientWs, { type: "interrupted" });
              }
            }

            if (content?.turnComplete) {
              flushPendingUserTranscript();
              const isStaleEmptyComplete =
                turnAudioBytes === 0 &&
                !turnOutputText &&
                currentPromptAt > 0 &&
                Date.now() - currentPromptAt < 400;
              if (preemptedTurnActive || droppingInterruptedTail || isStaleEmptyComplete) {
                preemptedTurnActive = false;
                preemptedUntil = 0;
                droppingInterruptedTail = false;
                dropTailUntil = 0;
                turnOutputText = "";
                turnAudioBytes = 0;
                turnAccumulatedUserInputText = "";
              } else {
                const doneNow = Date.now();
                if (
                  !stairsDownAlertSentForTurn &&
                  doneNow - lastStairsDownAlertAt >= STAIRS_DOWN_ALERT_COOLDOWN_MS &&
                  detectsDownwardStairs(turnOutputText, true)
                ) {
                  stairsDownAlertSentForTurn = true;
                  lastStairsDownAlertAt = doneNow;
                  const excerpt = turnOutputText.trim().slice(0, 140);
                  walkSessionManager.logEvent(sid, "server", "cloud_stairs_down_alert", {
                    promptType: currentPromptType ?? "user_question_or_proactive",
                    excerpt,
                    elapsedFromPromptMs: currentPromptAt > 0 ? doneNow - currentPromptAt : null,
                    audioBytesSoFar: turnAudioBytes,
                  });
                  sendJson(clientWs, {
                    type: "stairs_down_alert",
                    promptType: currentPromptType ?? "user_question_or_proactive",
                    excerpt,
                  });
                }
                isModelSpeaking = false;
                lastTurnCompletedAt = doneNow;
                flushTurnLog(false);
                sendJson(clientWs, { type: "turn_complete" });
              }
            }
          },
          onerror: (err: unknown) => {
            const msg =
              err instanceof Error
                ? err.message
                : typeof err === "object" && err && "message" in err
                  ? String((err as { message: unknown }).message)
                  : "Live-anslutningsfel";
            console.warn("[live] session error:", msg);
            walkSessionManager.logEvent(sid, "server", "cloud_error", { message: msg });
            if (!closed) {
              sendJson(clientWs, { type: "session_closed", recoverable: true, message: msg });
            }
          },
          onclose: (closeEv: unknown) => {
            const evObj =
              closeEv && typeof closeEv === "object"
                ? (closeEv as { code?: number; reason?: string })
                : {};
            const detail =
              evObj.code || evObj.reason
                ? `Live stängdes (kod ${evObj.code ?? "?"}${evObj.reason ? `: ${evObj.reason}` : ""})`
                : "Live-sessionen stängdes";
            console.warn("[live] session closed:", detail);
            flushTurnLog(true);
            walkSessionManager.logEvent(sid, "server", "cloud_close", {
              code: evObj.code ?? null,
              reason: evObj.reason ?? null,
              detail,
            });
            if (!closed) {
              sendJson(clientWs, { type: "session_closed", recoverable: true, message: detail });
            }
          },
        },
      });

    let resumedExistingSession = false;
    try {
      if (savedResumeHandle) {
        try {
          session = await connectGeminiLive(savedResumeHandle);
          resumedExistingSession = true;
          if (isReconnect) {
            // Drop any orphaned trailing sentence fragment from an unfinished turn on the previous socket
            // until turnComplete or the first new prompt/user speech arrives on this reconnected socket.
            preemptedTurnActive = true;
            preemptedUntil = Date.now() + 2400;
          }
        } catch (resumeErr) {
          console.warn(
            "[live] sessionResumption handle expired/rejected, starting fresh Live session:",
            resumeErr instanceof Error ? resumeErr.message : resumeErr
          );
          liveResumptionHandles.delete(sid);
          session = await connectGeminiLive(undefined);
        }
      } else {
        session = await connectGeminiLive(undefined);
      }

      if (closed) {
        session.close();
        return;
      }

      if (!resumedExistingSession) {
        const priorTurns = walkConversationMemory.get(sid);
        if (priorTurns && priorTurns.length > 0) {
          try {
            session.sendClientContent({
              turns: priorTurns.slice(-6).map((t) => ({
                role: t.role,
                parts: [{ text: t.text }],
              })),
              turnComplete: false,
            });
            walkSessionManager.logEvent(sid, "server", "live_memory_seeded", {
              turnCount: Math.min(6, priorTurns.length),
            });
          } catch {
            // Non-fatal if session seeding skipped
          }
        }
      }

      walkSessionManager.logEvent(sid, "server", "live_ready", {
        isReconnect,
        resumedExistingSession,
      });
      sendJson(clientWs, { type: "ready", resumed: resumedExistingSession });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Kunde inte ansluta till Gemini Live";
      walkSessionManager.logEvent(sid, "server", "live_connect_error", { message: msg });
      sendJson(clientWs, { type: "error", message: msg });
      clientWs.close();
      return;
    }

    const sendTurnPrompt = (
      promptType: string,
      promptText: string,
      extra: Record<string, unknown> = {},
      promptMeta?: {
        speedMps: number | null;
        motionState: string | null;
        tempo: string | null;
      }
    ) => {
      if (closed || !session) return;
      // CRITICAL: always close any open mic audio stream first so Gemini VAD never blocks text prompts!
      closeOpenAudioStream(`before_${promptType}`);
      if (preemptedTurnActive && Date.now() < preemptedUntil) {
        // Upstream Gemini was still generating the locally-preempted turn; sending a new prompt now
        // will abort that upstream turn and emit trailing chunks + turnComplete within ~50-200ms.
        droppingInterruptedTail = true;
        dropTailUntil = Date.now() + 650;
        preemptedTurnActive = false;
        preemptedUntil = 0;
      }
      if (turnOutputText || turnAudioBytes > 0) {
        flushTurnLog(true);
      }
      const snapshotFile = walkSessionManager.saveSnapshot(sid, promptType, lastVideoJpeg);
      currentPromptType = promptType;
      currentPromptAt = Date.now();
      currentPromptSpeedMps = promptMeta?.speedMps ?? null;
      currentPromptMotionState = promptMeta?.motionState ?? null;
      currentPromptTempo = promptMeta?.tempo ?? null;
      firstAudioMsForTurn = null;
      turnAudioBytes = 0;
      turnOutputText = "";
      stairsDownAlertSentForTurn = false;
      isModelSpeaking = true;
      lastModelActivityAt = currentPromptAt;
      walkSessionManager.logEvent(sid, "server", "cloud_prompt_sent", {
        promptType,
        snapshotFile,
        ...extra,
      });
      try {
        session.sendRealtimeInput({ text: promptText });
      } catch (err) {
        console.warn("[live] sendRealtimeInput(text) failed:", err instanceof Error ? err.message : err);
      }
    };

    clientWs.on("message", (raw, isBinary) => {
      if (!session || closed) return;
      try {
        if (isBinary) {
          const buf = Buffer.isBuffer(raw)
            ? raw
            : Array.isArray(raw)
              ? Buffer.concat(raw)
              : Buffer.from(raw);
          if (buf.length < 2) return;
          const tag = buf[0];
          const payload = buf.subarray(1);
          const b64 = payload.toString("base64");

          if (tag === 0x01) {
            lastVideoJpeg = Buffer.from(payload);
            session.sendRealtimeInput({
              video: { data: b64, mimeType: "image/jpeg" },
            });
          } else if (tag === 0x02) {
            const nowMs = Date.now();
            // Web/Safari half-duplex echo guard: drop stray mic packets while Gemini is speaking.
            // Native iOS (`duplex=1`) uses hardware VoiceProcessingIO AEC + Bluetooth headset/smart-glasses
            // routing + client-side barge-in/Tap-to-Dictate gating, unlocking 100% true full-duplex speech.
            if (!isFullDuplexClient) {
              const activePromptOrEchoTail =
                (isModelSpeaking && nowMs - lastModelActivityAt < 7500) ||
                (lastTurnCompletedAt > 0 && nowMs - lastTurnCompletedAt < 950);
              if (activePromptOrEchoTail) {
                return;
              }
            }
            if (preemptedTurnActive) {
              preemptedTurnActive = false;
              preemptedUntil = 0;
              droppingInterruptedTail = true;
              dropTailUntil = Math.max(dropTailUntil, nowMs + 450);
            }
            audioStreamActive = true;
            lastAudioInAt = nowMs;
            session.sendRealtimeInput({
              audio: { data: b64, mimeType: "audio/pcm;rate=16000" },
            });
          }
          return;
        }

        const msg = JSON.parse(raw.toString()) as {
          type?: string;
          level?: string;
          interrupt?: boolean;
          welcomeSpoken?: boolean;
          paused?: boolean;
          reason?: string;
          pitchDeg?: number | null;
          rollDeg?: number | null;
          speedMps?: number | null;
          motionState?: string | null;
          syncContext?: unknown;
          localOcrText?: unknown;
          barcodeSummary?: unknown;
          handSummary?: unknown;
          latitude?: unknown;
          longitude?: unknown;
          accuracyMeters?: unknown;
          headingDeg?: unknown;
          street?: unknown;
          houseNumber?: unknown;
          subLocality?: unknown;
          postalCode?: unknown;
          city?: unknown;
          landmarkName?: unknown;
          status?: unknown;
          authStatus?: unknown;
          labelSv?: string;
          direction?: string;
          suggestedFreeSide?: string;
          approxMeters?: number;
          shortStop?: boolean;
          id?: string;
          name?: string;
          response?: Record<string, unknown>;
        };

        const updateMotionSnapshotFromMsg = () => {
          const hasPitch = typeof msg.pitchDeg === "number" && Number.isFinite(msg.pitchDeg);
          const hasRoll = typeof msg.rollDeg === "number" && Number.isFinite(msg.rollDeg);
          const hasHeading =
            typeof msg.headingDeg === "number" &&
            Number.isFinite(msg.headingDeg) &&
            msg.headingDeg >= 0;
          if (!hasPitch && !hasRoll && !hasHeading) return;
          latestMotionContext = {
            pitchDeg: hasPitch
              ? Math.max(-90, Math.min(90, msg.pitchDeg as number))
              : (latestMotionContext?.pitchDeg ?? 0),
            rollDeg: hasRoll
              ? Math.max(-90, Math.min(90, msg.rollDeg as number))
              : (latestMotionContext?.rollDeg ?? 0),
            headingDeg: hasHeading
              ? ((msg.headingDeg as number) % 360 + 360) % 360
              : (latestMotionContext?.headingDeg ?? latestLocationContext?.headingDeg ?? null),
            speedMps:
              typeof msg.speedMps === "number" && Number.isFinite(msg.speedMps)
                ? Math.max(0, Math.min(10, msg.speedMps))
                : (latestMotionContext?.speedMps ?? 0),
            motionState:
              typeof msg.motionState === "string" && msg.motionState.trim()
                ? msg.motionState.trim().slice(0, 24)
                : (latestMotionContext?.motionState ?? "stationary"),
            updatedAt: Date.now(),
          };
        };

        if (msg.type === "motion_context") {
          updateMotionSnapshotFromMsg();
          return;
        }

        if (msg.type === "camera_state") {
          const pausedNow = Boolean(msg.paused);
          const prevPaused = isClientCameraPaused.value;
          isClientCameraPaused.value = pausedNow;
          const reason = typeof msg.reason === "string" ? msg.reason.slice(0, 48) : "";
          walkSessionManager.logEvent(sid, "server", "camera_state", {
            paused: pausedNow,
            reason,
          });
          if (pausedNow !== prevPaused && session && !closed) {
            const statusNotice = pausedNow
              ? "[SYSTEMSTATUS: Kameran på telefonen är PAUSAD just nu eftersom skärmen är låst. Ignorera tidigare kamerabilder och försök INTE beskriva vad som syns! Du fungerar nu som röstassistent i fickan — svara hjälpsamt på alla frågor om plats/adress, väder, nyheter och allmän kunskap, men om användaren ber dig titta på något ska du ärligt och vänligt säga att kameran är pausad medan skärmen är låst och be hen låsa upp skärmen.]"
              : "[SYSTEMSTATUS: Skärmen är nu upplåst och kameran är AKTIV igen i realtid.]";
            try {
              session.sendClientContent({
                turns: [{ role: "user", parts: [{ text: statusNotice }] }],
                turnComplete: false,
              });
            } catch {
              // ignore transient socket state
            }
          }
          return;
        }

        if (msg.type === "vision_context") {
          cacheIncomingLocalVision(msg.localOcrText, msg.barcodeSummary, msg.handSummary, true);
          return;
        }

        if (msg.type === "location_status") {
          const rawSt = typeof msg.status === "string" ? msg.status : "";
          if (
            rawSt === "authorized" ||
            rawSt === "denied" ||
            rawSt === "restricted" ||
            rawSt === "not_determined"
          ) {
            latestLocationStatus = rawSt;
            walkSessionManager.logEvent(sid, "server", "gps_auth_status", {
              status: rawSt,
            });
            if (rawSt === "denied" || rawSt === "restricted") {
              resolveLocationWaiters(null);
            }
          }
          return;
        }

        if (msg.type === "location_context") {
          const lat = typeof msg.latitude === "number" ? msg.latitude : NaN;
          const lon = typeof msg.longitude === "number" ? msg.longitude : NaN;
          if (
            typeof msg.authStatus === "string" &&
            (msg.authStatus === "authorized" ||
              msg.authStatus === "denied" ||
              msg.authStatus === "restricted" ||
              msg.authStatus === "not_determined")
          ) {
            latestLocationStatus = msg.authStatus;
          }
          if (
            Number.isFinite(lat) &&
            Number.isFinite(lon) &&
            lat >= -90 &&
            lat <= 90 &&
            lon >= -180 &&
            lon <= 180
          ) {
            latestLocationStatus = "authorized";
            const acc =
              typeof msg.accuracyMeters === "number" && Number.isFinite(msg.accuracyMeters)
                ? Math.max(1, Math.min(10000, msg.accuracyMeters))
                : 50;
            const hdg =
              typeof msg.headingDeg === "number" && Number.isFinite(msg.headingDeg)
                ? msg.headingDeg
                : null;
            const prev = latestLocationContext;
            const sameArea =
              prev !== null &&
              Math.abs(prev.latitude - lat) < 0.00025 &&
              Math.abs(prev.longitude - lon) < 0.00025;
            const street =
              sanitizeShortSv(msg.street, 64) || (sameArea ? prev?.street : undefined) || undefined;
            const houseNumber =
              sanitizeShortSv(msg.houseNumber, 16) ||
              (sameArea ? prev?.houseNumber : undefined) ||
              undefined;
            const subLocality =
              sanitizeShortSv(msg.subLocality, 48) ||
              (sameArea ? prev?.subLocality : undefined) ||
              undefined;
            const postalCode =
              sanitizeShortSv(msg.postalCode, 16) ||
              (sameArea ? prev?.postalCode : undefined) ||
              undefined;
            const city =
              sanitizeShortSv(msg.city, 48) || (sameArea ? prev?.city : undefined) || undefined;
            const landmarkName =
              sanitizeShortSv(msg.landmarkName, 64) ||
              (sameArea ? prev?.landmarkName : undefined) ||
              undefined;
            latestLocationContext = {
              latitude: lat,
              longitude: lon,
              accuracyMeters: acc,
              headingDeg: hdg,
              street,
              houseNumber,
              subLocality,
              postalCode,
              city,
              landmarkName,
              updatedAt: Date.now(),
            };
            resolveLocationWaiters(latestLocationContext);
            const addrSummary = [street, houseNumber, city].filter(Boolean).join(" ");
            if (addrSummary && addrSummary !== lastLoggedLocationAddress) {
              lastLoggedLocationAddress = addrSummary;
              walkSessionManager.logEvent(sid, "server", "gps_address_ready", {
                street: street ?? null,
                houseNumber: houseNumber ?? null,
                city: city ?? null,
                accuracyMeters: Math.round(acc),
              });
            }
          }
          return;
        }

        if (msg.type === "audio_stream_end") {
          closeOpenAudioStream("client_gate_closed");
          return;
        }

        if (msg.type === "local_preempt") {
          closeOpenAudioStream("local_preempt");
          lastTurnCompletedAt = 0;
          if (isModelSpeaking || turnOutputText || turnAudioBytes > 0 || currentPromptType) {
            preemptedTurnActive = true;
            preemptedUntil = Date.now() + 5500;
            isModelSpeaking = false;
            flushTurnLog(true);
            sendJson(clientWs, { type: "interrupted" });
          } else {
            isModelSpeaking = false;
          }
          return;
        }

        // Release stale speaking lock after 8s of no audio/text activity
        if (isModelSpeaking && Date.now() - lastModelActivityAt > 8000) {
          isModelSpeaking = false;
        }

        updateMotionSnapshotFromMsg();
        const pitchCue = formatPitchCue(msg.pitchDeg, msg.rollDeg);
        const speedMeta = {
          speedMps:
            typeof msg.speedMps === "number" && Number.isFinite(msg.speedMps)
              ? Number(msg.speedMps.toFixed(2))
              : null,
          motionState: typeof msg.motionState === "string" ? msg.motionState.slice(0, 24) : null,
        };

        const recentAfterStopLock = Date.now() - lastYoloAfterStopAt < 1400;
        const userSpeakingRecently =
          audioStreamActive || (lastAudioInAt > 0 && Date.now() - lastAudioInAt < 2600);

        if (
          isClientCameraPaused.value &&
          (msg.type === "start" ||
            msg.type === "walk_ahead" ||
            msg.type === "turn_view" ||
            msg.type === "new_room" ||
            msg.type === "stationary_auto_text" ||
            msg.type === "realtime_watch_update")
        ) {
          return;
        }

        if (msg.type === "start") {
          cacheIncomingLocalVision(msg.localOcrText, msg.barcodeSummary, msg.handSummary);
          const syncInfo = formatDynamicSyncCue(msg.syncContext, "start");
          const headlineCue = formatRecentHeadlineVisionCue();
          sendTurnPrompt(
            "start",
            STARTUP_PROMPT + pitchCue + headlineCue + syncInfo.cue,
            {
              pitchDeg: msg.pitchDeg ?? null,
              tempo: syncInfo.tempo,
              syncObstacles: syncInfo.obstacleCount,
              ...speedMeta,
            },
            { ...speedMeta, tempo: syncInfo.tempo }
          );
        } else if (msg.type === "new_room") {
          cacheIncomingLocalVision(msg.localOcrText, msg.barcodeSummary, msg.handSummary);
          if (!isModelSpeaking && !recentAfterStopLock && !userSpeakingRecently) {
            const syncInfo = formatDynamicSyncCue(msg.syncContext, "new_room", recentCloudUtterances);
            const headlineCue = formatRecentHeadlineVisionCue();
            sendTurnPrompt(
              "new_room",
              NEW_ROOM_PROMPT + pitchCue + headlineCue + syncInfo.cue,
              {
                pitchDeg: msg.pitchDeg ?? null,
                tempo: syncInfo.tempo,
                syncObstacles: syncInfo.obstacleCount,
                hadRecentWarning: syncInfo.hadRecentWarning,
                ...speedMeta,
              },
              { ...speedMeta, tempo: syncInfo.tempo }
            );
          }
        } else if (msg.type === "walk_ahead") {
          if ((!isModelSpeaking || msg.interrupt) && !recentAfterStopLock && !userSpeakingRecently) {
            if (isModelSpeaking && msg.interrupt) {
              droppingInterruptedTail = true;
              dropTailUntil = Date.now() + 650;
            }
            const syncInfo = formatDynamicSyncCue(msg.syncContext, "walk_ahead", recentCloudUtterances);
            sendTurnPrompt(
              "walk_ahead",
              WALK_AHEAD_PROMPT + pitchCue + syncInfo.cue,
              {
                interrupt: Boolean(msg.interrupt),
                pitchDeg: msg.pitchDeg ?? null,
                tempo: syncInfo.tempo,
                syncObstacles: syncInfo.obstacleCount,
                hadRecentWarning: syncInfo.hadRecentWarning,
                ...speedMeta,
              },
              { ...speedMeta, tempo: syncInfo.tempo }
            );
          }
        } else if (msg.type === "turn_view") {
          cacheIncomingLocalVision(msg.localOcrText, msg.barcodeSummary, msg.handSummary);
          if (!isModelSpeaking && !recentAfterStopLock && !userSpeakingRecently) {
            const syncInfo = formatDynamicSyncCue(msg.syncContext, "turn_view", recentCloudUtterances);
            const headlineCue = formatRecentHeadlineVisionCue();
            sendTurnPrompt(
              "turn_view",
              TURN_VIEW_PROMPT + pitchCue + headlineCue + syncInfo.cue,
              {
                pitchDeg: msg.pitchDeg ?? null,
                tempo: syncInfo.tempo,
                syncObstacles: syncInfo.obstacleCount,
                hadRecentWarning: syncInfo.hadRecentWarning,
                ...speedMeta,
              },
              { ...speedMeta, tempo: syncInfo.tempo }
            );
          }
        } else if (msg.type === "describe_now") {
          cacheIncomingLocalVision(msg.localOcrText, msg.barcodeSummary, msg.handSummary);
          if (isModelSpeaking) {
            droppingInterruptedTail = true;
            dropTailUntil = Date.now() + 650;
          }
          const syncInfo = formatDynamicSyncCue(msg.syncContext, "describe_now");
          const detailCue = formatLocalVisionDetailCue(
            msg.localOcrText,
            msg.barcodeSummary,
            msg.handSummary
          );
          const memoryCue = formatVisualMemoryCue(sid);
          sendTurnPrompt(
            "describe_now",
            MANUAL_DESCRIBE_PROMPT + pitchCue + detailCue + memoryCue + syncInfo.cue,
            {
              pitchDeg: msg.pitchDeg ?? null,
              tempo: syncInfo.tempo,
              syncObstacles: syncInfo.obstacleCount,
              hadRecentWarning: syncInfo.hadRecentWarning,
              hasLocalOcr: Boolean(msg.localOcrText),
              hasBarcode: Boolean(msg.barcodeSummary),
              hasHandPose: Boolean(msg.handSummary),
              ...speedMeta,
            },
            { ...speedMeta, tempo: syncInfo.tempo }
          );
        } else if (msg.type === "read_text") {
          cacheIncomingLocalVision(msg.localOcrText, msg.barcodeSummary, msg.handSummary);
          if (isModelSpeaking) {
            droppingInterruptedTail = true;
            dropTailUntil = Date.now() + 650;
          }
          const syncInfo = formatDynamicSyncCue(msg.syncContext, "read_text");
          const detailCue = formatLocalVisionDetailCue(
            msg.localOcrText,
            msg.barcodeSummary,
            msg.handSummary
          );
          sendTurnPrompt(
            "read_text",
            READ_TEXT_PROMPT + detailCue + syncInfo.cue,
            {
              pitchDeg: msg.pitchDeg ?? null,
              tempo: syncInfo.tempo,
              hasLocalOcr: Boolean(msg.localOcrText),
              hasBarcode: Boolean(msg.barcodeSummary),
              hasHandPose: Boolean(msg.handSummary),
              ...speedMeta,
            },
            { ...speedMeta, tempo: syncInfo.tempo }
          );
        } else if (
          msg.type === "stationary_auto_text" ||
          msg.type === "realtime_watch_update"
        ) {
          cacheIncomingLocalVision(msg.localOcrText, msg.barcodeSummary, msg.handSummary);
          if (!isModelSpeaking && !recentAfterStopLock && !userSpeakingRecently) {
            const pType = msg.type;
            const basePrompt =
              pType === "realtime_watch_update"
                ? REALTIME_WATCH_UPDATE_PROMPT
                : STATIONARY_AUTO_TEXT_PROMPT;
            const detailCue = formatLocalVisionDetailCue(
              msg.localOcrText,
              msg.barcodeSummary,
              msg.handSummary
            );
            const syncInfo = formatDynamicSyncCue(
              msg.syncContext,
              pType,
              recentCloudUtterances
            );
            sendTurnPrompt(
              pType,
              basePrompt + detailCue + syncInfo.cue,
              {
                pitchDeg: msg.pitchDeg ?? null,
                hasLocalOcr: Boolean(msg.localOcrText),
                ...speedMeta,
              },
              { ...speedMeta, tempo: syncInfo.tempo }
            );
          }
        } else if (msg.type === "yolo_after_stop") {
          // Never collide with user speech if the user is actively speaking or just asked a question!
          if (userSpeakingRecently) {
            return;
          }
          lastYoloAfterStopAt = Date.now();
          if (isModelSpeaking) {
            droppingInterruptedTail = true;
            dropTailUntil = Date.now() + 650;
          }
          const safeLabel =
            typeof msg.labelSv === "string"
              ? msg.labelSv.replace(/[^a-zA-ZåäöÅÄÖ0-9 -]/g, "").slice(0, 32) || "hinder"
              : "hinder";
          const dirSv =
            msg.direction === "left"
              ? "snett till vänster"
              : msg.direction === "right"
                ? "snett till höger"
                : "rakt fram";
          const safeMeters =
            typeof msg.approxMeters === "number" && Number.isFinite(msg.approxMeters)
              ? Math.max(0.3, Math.min(3.0, Number(msg.approxMeters.toFixed(1))))
              : 1.0;
          const isStairStop = /trappa/i.test(safeLabel);
          const isShortStop = Boolean(msg.shortStop);
          const syncInfo = formatDynamicSyncCue(msg.syncContext, "yolo_after_stop");
          const afterStopPrompt = isShortStop
            ? `Lokala säkerhetsvakten sa precis bara ett kort 'Stanna!' inför något framför användaren (${dirSv}, ca ${safeMeters} meter) utan att namnge vad det är. ` +
              "Din viktigaste uppgift nu är att OMEDELBART identifiera och berätta exakt vad som finns framför användaren i 1 kort mening! " +
              "Säg INTE 'Stanna!' igen och nämn ALDRIG något larm, någon sensor eller modell. " +
              "Kom ihåg: vänster tredjedel = användarens vänster, mitten = rakt fram, höger tredjedel = användarens höger, och lova ALDRIG 'fri väg till höger' eller 'fri väg till vänster'. " +
              "GISSA ALDRIG vilken sida ett dörrhandtag sitter på om inte själva handtaget syns helt tydligt i bilden! " +
              "Titta noga på den färska kamerabilden och säg BARA EN enda lugn, konkret mening (5–10 ord) om exakt vad som faktiskt syns framför användaren: " +
              "om en verklig trappa NEDÅT syns framför användaren, börja direkt med 'Trappa nedåt' (t.ex. 'Trappa nedåt med räcke direkt framför dig.'); " +
              "annars namnge exakt dörren, möbeln eller föremålet och dess läge (t.ex. 'Stängd dörr rakt fram, en halv meter bort.', 'Halvöppen dörr rakt fram.', 'Torkställning och tvättkorg rakt fram.' eller 'Matbord med stolar rakt fram.'). " +
              "Om ingen tydlig trappa syns i bilden, nämn ALDRIG ordet 'trappa' och säg ALDRIG 'ingen trappa'. Använd aldrig klockslag." +
              pitchCue +
              syncInfo.cue
            : isStairStop
              ? `Användaren stannade precis inför något rakt fram. ` +
                "Säg INTE 'Stanna!' igen och nämn ALDRIG något larm, någon sensor eller om ett larm stämmer med bilden. " +
                "Kom ihåg: vänster bildhalva = användarens vänster, höger bildhalva = användarens höger. " +
                "Säg ALDRIG 'fri väg till höger' eller 'fri väg till vänster' — kameran ser inte vad som finns åt sidorna! " +
                "Titta noga på den färska kamerabilden och säg BARA EN enda lugn, tydlig mening (högst 9 ord) om vad som faktiskt syns rakt framför användaren (t.ex. trappa nedåt/uppåt med räcke, rulltrappa, stängd dörr, byrå, vägg eller möbel). Gissa aldrig sida på ett dörrhandtag om handtaget inte syns tydligt. Om ingen tydlig trappa syns i bilden, nämn ALDRIG ordet 'trappa' och säg ALDRIG 'ingen trappa'. Använd aldrig klockslag." +
                pitchCue +
                syncInfo.cue
              : `Användaren stannade precis inför ett hinder (${safeLabel} ${dirSv}, ca ${safeMeters} meter). ` +
                "Säg INTE 'Stanna!' igen och nämn ALDRIG något larm, någon sensor eller om bilden stämmer med ett larm. " +
                "Kom ihåg: vänster tredjedel = användarens vänster, mitten = rakt fram, höger tredjedel = användarens höger, och säg ALDRIG 'fri väg till höger' eller 'fri väg till vänster'! " +
                "Titta på den färska kamerabilden och ge EN enda kort, hjälpsam mening (6–10 ord) om det som syns framför användaren. Gissa aldrig sida på ett dörrhandtag om det inte syns tydligt, och nämn ALDRIG ordet 'trappa' om ingen tydlig trappa syns i bilden. Använd aldrig klockslag." +
                pitchCue +
                syncInfo.cue;
          sendTurnPrompt(
            "yolo_after_stop",
            afterStopPrompt,
            {
              labelSv: safeLabel,
              shortStop: isShortStop,
              direction: msg.direction ?? "center",
              suggestedFreeSide: msg.suggestedFreeSide ?? "unknown",
              approxMeters: safeMeters,
              pitchDeg: msg.pitchDeg ?? null,
              tempo: syncInfo.tempo,
              syncObstacles: syncInfo.obstacleCount,
              ...speedMeta,
            },
            { ...speedMeta, tempo: syncInfo.tempo }
          );
        } else if (
          msg.type === "tool_response" &&
          typeof msg.id === "string" &&
          typeof msg.name === "string"
        ) {
          session.sendToolResponse({
            functionResponses: [
              {
                id: msg.id,
                name: msg.name,
                response: msg.response ?? { result: "OK" },
              },
            ],
          });
        }
      } catch (err) {
        console.warn("[live] message error:", err instanceof Error ? err.message : err);
      }
    });

    let missedPings = 0;
    clientWs.on("pong", () => {
      missedPings = 0;
    });
    const heartbeat = setInterval(() => {
      if (closed || clientWs.readyState !== WebSocket.OPEN) {
        clearInterval(heartbeat);
        return;
      }
      if (missedPings >= 2) {
        clearInterval(heartbeat);
        clientWs.terminate();
        return;
      }
      missedPings += 1;
      try {
        clientWs.ping();
      } catch {
        // Ignore ping errors
      }
    }, 12000);

    // Server-side audio VAD watchdog: guarantees mic stream never gets stuck open for > 1.2s of silence
    const audioEndWatchdog = setInterval(() => {
      if (closed) {
        clearInterval(audioEndWatchdog);
        return;
      }
      if (audioStreamActive && lastAudioInAt > 0 && Date.now() - lastAudioInAt >= 1200) {
        closeOpenAudioStream("server_silence_watchdog");
      }
    }, 350);

    clientWs.on("close", () => {
      closed = true;
      clearInterval(heartbeat);
      clearInterval(audioEndWatchdog);
      flushTurnLog(true);
      if (pendingUserInputText.trim()) {
        walkSessionManager.logEvent(sid, "server", "user_said", {
          text: pendingUserInputText.trim(),
        });
        pendingUserInputText = "";
      }
      walkSessionManager.logEvent(sid, "server", "live_ws_closed", {});
      try {
        session?.close();
      } catch {
        // Ignore close errors
      }
    });
  });

  server.listen(PORT, "0.0.0.0", () => {
    console.log(`Ledsagare 1.1 server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
