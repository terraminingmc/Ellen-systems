export interface GroundedSourceItem {
  title: string;
  url: string;
  snippet?: string;
}

export type LocationAuthStatus =
  | "authorized"
  | "denied"
  | "restricted"
  | "not_determined"
  | "unknown";

export interface LiveLocationSnapshot {
  latitude: number;
  longitude: number;
  accuracyMeters: number;
  headingDeg: number | null;
  street?: string;
  houseNumber?: string;
  subLocality?: string;
  postalCode?: string;
  city?: string;
  landmarkName?: string;
  updatedAt: number;
}

const HTTP_HEADERS_SV = {
  "User-Agent": "LedsagareAccessibilityAssistant/0.6.2 (+https://remix-ledsagare-1-1-2361.ai.studio)",
  "Accept-Language": "sv-SE,sv;q=0.95,en;q=0.7",
};

function decodeXmlEntities(input: string): string {
  if (!input) return "";
  const withoutCdata = input.replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1");
  return withoutCdata
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/&apos;|&#39;|&#x27;/gi, "'")
    .replace(/&nbsp;/gi, " ")
    .replace(/&ndash;|&#8211;/gi, "-")
    .replace(/&mdash;|&#8212;/gi, " - ")
    .replace(/&#(\d+);/g, (_m, dec) => {
      const code = Number(dec);
      return Number.isFinite(code) && code > 0 ? String.fromCodePoint(code) : "";
    })
    .replace(/&#x([0-9a-f]+);/gi, (_m, hex) => {
      const code = parseInt(hex, 16);
      return Number.isFinite(code) && code > 0 ? String.fromCodePoint(code) : "";
    });
}

function stripHtmlTags(input: string): string {
  return decodeXmlEntities(input)
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function extractXmlTag(block: string, tag: string): string {
  const re = new RegExp(`<${tag}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${tag}>`, "i");
  const m = re.exec(block);
  return m ? stripHtmlTags(m[1]) : "";
}

function parseRssItems(
  xml: string,
  maxItems: number,
  defaultSource?: string
): Array<{ title: string; summary: string; link: string; source: string; pubDate: string }> {
  const items: Array<{
    title: string;
    summary: string;
    link: string;
    source: string;
    pubDate: string;
  }> = [];
  const itemRegex = /<item\b[^>]*>([\s\S]*?)<\/item>/gi;
  let match: RegExpExecArray | null;
  while ((match = itemRegex.exec(xml)) !== null && items.length < maxItems) {
    const block = match[1];
    const title = extractXmlTag(block, "title");
    const summary = extractXmlTag(block, "description").slice(0, 260);
    const link = extractXmlTag(block, "link");
    const source = extractXmlTag(block, "source") || defaultSource || "Nyheter";
    const pubDate = extractXmlTag(block, "pubDate");
    if (title) {
      items.push({ title, summary, link, source, pubDate });
    }
  }
  return items;
}

function wmoWeatherCodeToSv(code: unknown): string {
  const n = typeof code === "number" ? code : Number(code);
  switch (n) {
    case 0:
      return "klart och soligt";
    case 1:
      return "mest klart";
    case 2:
      return "halvklart";
    case 3:
      return "mulet";
    case 45:
    case 48:
      return "dimma";
    case 51:
      return "lätt duggregn";
    case 53:
      return "måttligt duggregn";
    case 55:
      return "kraftigt duggregn";
    case 56:
    case 57:
      return "underkylt duggregn";
    case 61:
      return "lätt regn";
    case 63:
      return "måttligt regn";
    case 65:
      return "kraftigt regn";
    case 66:
    case 67:
      return "underkylt regn";
    case 71:
      return "lätt snöfall";
    case 73:
      return "måttligt snöfall";
    case 75:
      return "kraftigt snöfall";
    case 77:
      return "snökorn";
    case 80:
      return "lätta regnskurar";
    case 81:
      return "måttliga regnskurar";
    case 82:
      return "kraftiga regnskurar";
    case 85:
      return "lätta snöbyar";
    case 86:
      return "kraftiga snöbyar";
    case 95:
      return "åska";
    case 96:
    case 99:
      return "åska med hagel";
    default:
      return "växlande molnighet";
  }
}

const WEATHER_STOPWORDS = new Set([
  "idag",
  "imorgon",
  "ikväll",
  "ikvall",
  "nu",
  "just",
  "ute",
  "här",
  "har",
  "där",
  "dar",
  "helgen",
  "veckan",
  "eftermiddag",
  "morgon",
  "kväll",
  "natt",
  "sverige",
]);

function extractCityFromWeatherQuery(query: string, explicitCity?: string): string | null {
  if (explicitCity && explicitCity.trim().length >= 2) {
    const clean = explicitCity.trim().slice(0, 60);
    if (!WEATHER_STOPWORDS.has(clean.toLowerCase())) {
      return clean;
    }
  }
  const m = /\b(?:väder|vädret|temperatur|temperaturen|regn|prognos|grader|blåser|snö)\b[^?.!,]{0,24}?\b(?:i|på)\s+([A-ZÅÄÖa-zåäö][A-ZÅÄÖa-zåäö\- ]{1,36})/i.exec(
    query
  );
  if (!m) return null;
  const rawTokens = m[1]
    .trim()
    .split(/\s+/)
    .filter((tok) => !WEATHER_STOPWORDS.has(tok.toLowerCase()));
  if (rawTokens.length === 0) return null;
  const candidate = rawTokens.slice(0, 2).join(" ").trim();
  return candidate.length >= 2 ? candidate : null;
}

export function isWeatherQuery(query: string, category?: string): boolean {
  if (category === "weather") return true;
  return /\b(?:väder|vädret|temperatur|temperaturen|regnar|regn\b|snöar|snö\b|prognos|grader\s+ute|hur\s+kallt|hur\s+varmt|blåser\s+det|vindstyrka)\b/i.test(
    query
  );
}

export function isGeneralNewsQuery(query: string, category?: string): boolean {
  if (category === "news") {
    // Only use general headlines feed when the user asks for general news rather than a specific non-news topic
    const stripped = query
      .toLowerCase()
      .replace(
        /\b(?:ge|mig|oss|de|dem|senaste|nyheterna|nyheter|nytt|aktuella|huvudnyheter|rubriker|rubrikerna|idag|just|nu|från|sverige|världen|vad|har|hänt)\b/g,
        " "
      )
      .replace(/[^a-zåäö0-9]/g, "")
      .trim();
    return stripped.length <= 4;
  }
  return /\b(?:senaste\s+nyhet(?:er|erna)|dagens\s+nyheter|huvudnyheter|vad\s+har\s+hänt\s+i\s+(?:nyheterna|världen|sverige)|ge\s+mig\s+nyhet(?:er|erna)|nyhetsuppdatering)\b/i.test(
    query
  );
}

interface NominatimReverseResult {
  street: string;
  houseNumber: string;
  subLocality: string;
  postalCode: string;
  city: string;
  displayName: string;
}

async function reverseGeocodeNominatim(
  lat: number,
  lon: number,
  timeoutMs = 2400
): Promise<NominatimReverseResult | null> {
  try {
    const url = `https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat=${lat.toFixed(
      6
    )}&lon=${lon.toFixed(6)}&zoom=18&addressdetails=1`;
    const resp = await fetch(url, {
      headers: HTTP_HEADERS_SV,
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!resp.ok) return null;
    const json = (await resp.json()) as {
      display_name?: string;
      name?: string;
      address?: Record<string, string | undefined>;
    };
    const addr = json.address ?? {};
    const street =
      addr.road ||
      addr.pedestrian ||
      addr.footway ||
      addr.square ||
      addr.cycleway ||
      addr.path ||
      addr.residential ||
      json.name ||
      "";
    const houseNumber = addr.house_number || "";
    const subLocality =
      addr.suburb ||
      addr.city_district ||
      addr.quarter ||
      addr.neighbourhood ||
      addr.borough ||
      "";
    const postalCode = addr.postcode || "";
    const city =
      addr.city ||
      addr.town ||
      addr.municipality ||
      addr.village ||
      addr.hamlet ||
      addr.county ||
      "";
    return {
      street: street.trim(),
      houseNumber: houseNumber.trim(),
      subLocality: subLocality.trim(),
      postalCode: postalCode.trim(),
      city: city.trim(),
      displayName: (json.display_name || "").trim(),
    };
  } catch {
    return null;
  }
}

export async function fetchLiveWebInfo(params: {
  query: string;
  category?: string;
  city?: string;
  location: LiveLocationSnapshot | null;
  locationStatus: LocationAuthStatus;
}): Promise<{
  mode: "weather" | "news" | "web";
  payload: Record<string, unknown>;
  sources: GroundedSourceItem[];
}> {
  const { query, category, city, location, locationStatus } = params;

  // 1. LIVE WEATHER (Open-Meteo, ~120ms, zero API quota limits)
  if (isWeatherQuery(query, category)) {
    const requestedCity = extractCityFromWeatherQuery(query, city);
    let targetLat: number | null = null;
    let targetLon: number | null = null;
    let placeName = "";

    if (requestedCity) {
      try {
        const geoUrl = `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(
          requestedCity
        )}&count=1&language=sv&format=json`;
        const geoResp = await fetch(geoUrl, {
          headers: HTTP_HEADERS_SV,
          signal: AbortSignal.timeout(2200),
        });
        if (geoResp.ok) {
          const geoJson = (await geoResp.json()) as {
            results?: Array<{
              name?: string;
              admin1?: string;
              country?: string;
              latitude?: number;
              longitude?: number;
            }>;
          };
          const hit = geoJson.results?.[0];
          if (
            hit &&
            typeof hit.latitude === "number" &&
            typeof hit.longitude === "number"
          ) {
            targetLat = hit.latitude;
            targetLon = hit.longitude;
            placeName = [hit.name, hit.country && hit.country !== "Sverige" ? hit.country : null]
              .filter(Boolean)
              .join(", ");
          }
        }
      } catch {
        // Fall through to GPS if geocoding failed
      }
    }

    if ((targetLat === null || targetLon === null) && location) {
      targetLat = location.latitude;
      targetLon = location.longitude;
      placeName = location.city || location.subLocality || location.street || "";
    }

    if (targetLat === null || targetLon === null) {
      const deniedMsg =
        locationStatus === "denied" || locationStatus === "restricted"
          ? "Platstjänster är avstängt för Ledsagare i iPhone-inställningarna, så lokal position saknas. Berätta det kort och fråga vilken ort användaren vill veta vädret för."
          : "Telefonens GPS-position har inte hunnit låsa än och ingen ort nämndes i frågan. Fråga kort vilken stad eller ort användaren vill ha vädret för.";
      return {
        mode: "weather",
        sources: [],
        payload: {
          status: "needs_city_or_gps",
          message: deniedMsg,
        },
      };
    }

    const forecastUrl =
      `https://api.open-meteo.com/v1/forecast?latitude=${targetLat.toFixed(4)}&longitude=${targetLon.toFixed(4)}` +
      "&current=temperature_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m" +
      "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max" +
      "&wind_speed_unit=ms&timezone=auto&forecast_days=3";

    const [forecastResp, nominatimPlace] = await Promise.all([
      fetch(forecastUrl, {
        headers: HTTP_HEADERS_SV,
        signal: AbortSignal.timeout(3000),
      }),
      placeName ? Promise.resolve(null) : reverseGeocodeNominatim(targetLat, targetLon, 1800),
    ]);

    if (!placeName && nominatimPlace) {
      placeName =
        nominatimPlace.city ||
        nominatimPlace.subLocality ||
        nominatimPlace.street ||
        "din nuvarande plats";
    }
    if (!placeName) {
      placeName = "din nuvarande plats";
    }

    if (!forecastResp.ok) {
      throw new Error(`Open-Meteo HTTP ${forecastResp.status}`);
    }

    const data = (await forecastResp.json()) as {
      current?: {
        temperature_2m?: number;
        apparent_temperature?: number;
        precipitation?: number;
        weather_code?: number;
        wind_speed_10m?: number;
      };
      daily?: {
        time?: string[];
        weather_code?: number[];
        temperature_2m_max?: number[];
        temperature_2m_min?: number[];
        precipitation_sum?: number[];
        precipitation_probability_max?: number[];
      };
    };

    const cur = data.current ?? {};
    const daily = data.daily ?? {};
    const curCondition = wmoWeatherCodeToSv(cur.weather_code);
    const tempNow = typeof cur.temperature_2m === "number" ? Math.round(cur.temperature_2m) : null;
    const feelsLike =
      typeof cur.apparent_temperature === "number" ? Math.round(cur.apparent_temperature) : null;
    const windMps =
      typeof cur.wind_speed_10m === "number" ? Number(cur.wind_speed_10m.toFixed(1)) : null;
    const precipMm =
      typeof cur.precipitation === "number" ? Number(cur.precipitation.toFixed(1)) : 0;

    const forecastDays = (daily.time ?? []).slice(0, 3).map((dateStr, idx) => ({
      day: idx === 0 ? "idag" : idx === 1 ? "imorgon" : dateStr,
      date: dateStr,
      conditionSv: wmoWeatherCodeToSv(daily.weather_code?.[idx]),
      maxTempC:
        typeof daily.temperature_2m_max?.[idx] === "number"
          ? Math.round(daily.temperature_2m_max[idx]!)
          : null,
      minTempC:
        typeof daily.temperature_2m_min?.[idx] === "number"
          ? Math.round(daily.temperature_2m_min[idx]!)
          : null,
      precipitationMm:
        typeof daily.precipitation_sum?.[idx] === "number"
          ? Number(daily.precipitation_sum[idx]!.toFixed(1))
          : 0,
      rainProbabilityPct:
        typeof daily.precipitation_probability_max?.[idx] === "number"
          ? Math.round(daily.precipitation_probability_max[idx]!)
          : null,
    }));

    const sources: GroundedSourceItem[] = [
      {
        title: `Väderprognos för ${placeName} (Open-Meteo)`,
        url: "https://open-meteo.com/",
      },
    ];

    return {
      mode: "weather",
      sources,
      payload: {
        locationName: placeName,
        current: {
          conditionSv: curCondition,
          temperatureC: tempNow,
          feelsLikeC: feelsLike,
          windSpeedMps: windMps,
          precipitationNowMm: precipMm,
        },
        forecast: forecastDays,
        instructionSv:
          "Läs upp vädret naturligt och tydligt på svenska (ort, temperatur, väderlek, vind och dagens/morgondagens prognos).",
      },
    };
  }

  // 2. LATEST GENERAL NEWS (SVT Nyheter + Sveriges Radio Ekot in parallel, ~260ms)
  if (isGeneralNewsQuery(query, category)) {
    const [svtResult, srResult] = await Promise.allSettled([
      fetch("https://www.svt.se/nyheter/rss.xml", {
        headers: HTTP_HEADERS_SV,
        signal: AbortSignal.timeout(3200),
      }).then((r) => (r.ok ? r.text() : "")),
      fetch("https://api.sr.se/api/v2/news/episodes?format=json&size=5", {
        headers: HTTP_HEADERS_SV,
        signal: AbortSignal.timeout(3200),
      }).then((r) => (r.ok ? r.json() : null)),
    ]);

    const articles: Array<{
      title: string;
      summary: string;
      source: string;
      url: string;
      published?: string;
    }> = [];

    if (svtResult.status === "fulfilled" && svtResult.value) {
      for (const item of parseRssItems(svtResult.value, 5, "SVT Nyheter")) {
        articles.push({
          title: item.title,
          summary: item.summary,
          source: "SVT Nyheter",
          url: item.link || "https://www.svt.se/nyheter/",
          published: item.pubDate,
        });
      }
    }

    if (srResult.status === "fulfilled" && srResult.value && typeof srResult.value === "object") {
      const episodes = (
        srResult.value as {
          episodes?: Array<{ title?: string; description?: string; url?: string }>;
        }
      ).episodes;
      if (Array.isArray(episodes)) {
        for (const ep of episodes.slice(0, 3)) {
          const title = (ep.title || "").trim();
          if (title && !articles.some((a) => a.title.toLowerCase() === title.toLowerCase())) {
            articles.push({
              title,
              summary: stripHtmlTags(ep.description || "").slice(0, 240),
              source: "Sveriges Radio Ekot",
              url: ep.url || "https://sverigesradio.se/ekot",
            });
          }
        }
      }
    }

    const topArticles = articles.slice(0, 6);
    const sources: GroundedSourceItem[] = topArticles
      .filter((a) => /^https?:\/\//i.test(a.url))
      .map((a) => ({
        title: `${a.title} (${a.source})`,
        url: a.url,
        ...(a.summary ? { snippet: a.summary.slice(0, 140) } : {}),
      }));

    return {
      mode: "news",
      sources,
      payload: {
        topic: "Senaste svenska huvudnyheterna just nu",
        articles: topArticles.map((a) => ({
          headline: a.title,
          summary: a.summary,
          source: a.source,
        })),
        instructionSv:
          "Sammanfatta de 3 till 5 viktigaste nyheterna klart, sakligt och behagligt på svenska utan webbadresser.",
      },
    };
  }

  // 3. UNIVERSAL LIVE WEB & ENCYCLOPEDIA SEARCH (Google News Sweden RSS + Swedish & English Wikipedia in parallel, ~350ms)
  const cleanQ = query.trim().slice(0, 220);
  const fetchWiki = async (lang: "sv" | "en") => {
    const wikiUrl =
      `https://${lang}.wikipedia.org/w/api.php?action=query&generator=search` +
      `&gsrsearch=${encodeURIComponent(cleanQ)}&gsrlimit=${lang === "sv" ? 3 : 2}` +
      "&prop=extracts|info&inprop=url&exintro=1&explaintext=1&exchars=750&format=json";
    const resp = await fetch(wikiUrl, {
      headers: HTTP_HEADERS_SV,
      signal: AbortSignal.timeout(3200),
    });
    if (!resp.ok) return [];
    const json = (await resp.json()) as {
      query?: {
        pages?: Record<
          string,
          {
            index?: number;
            title?: string;
            extract?: string;
            fullurl?: string;
          }
        >;
      };
    };
    const pages = Object.values(json.query?.pages ?? {}).sort(
      (a, b) => (a.index ?? 99) - (b.index ?? 99)
    );
    return pages
      .filter((p) => Boolean(p.title && p.extract))
      .map((p) => ({
        title: p.title!.trim(),
        summary: p.extract!.replace(/\s+/g, " ").trim().slice(0, 720),
        url:
          p.fullurl ||
          `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(
            p.title!.replace(/\s+/g, "_")
          )}`,
        source: lang === "sv" ? "Wikipedia (svenska)" : "Wikipedia (engelska)",
      }));
  };

  const googleNewsUrl = `https://news.google.com/rss/search?q=${encodeURIComponent(
    cleanQ
  )}&hl=sv&gl=SE&ceid=SE:sv`;

  const [gNewsRes, svWikiRes, enWikiRes] = await Promise.allSettled([
    fetch(googleNewsUrl, {
      headers: HTTP_HEADERS_SV,
      signal: AbortSignal.timeout(3400),
    }).then((r) => (r.ok ? r.text() : "")),
    fetchWiki("sv"),
    fetchWiki("en"),
  ]);

  const newsHits =
    gNewsRes.status === "fulfilled" && gNewsRes.value
      ? parseRssItems(gNewsRes.value, 5, "Google Nyheter").map((n) => ({
          headline: n.title,
          source: n.source,
          published: n.pubDate,
          url: n.link,
        }))
      : [];

  const wikiHits = [
    ...(svWikiRes.status === "fulfilled" ? svWikiRes.value : []),
    ...(enWikiRes.status === "fulfilled" ? enWikiRes.value : []),
  ].slice(0, 4);

  const sources: GroundedSourceItem[] = [];
  for (const w of wikiHits) {
    if (/^https?:\/\//i.test(w.url) && sources.length < 6) {
      sources.push({
        title: `${w.title} — ${w.source}`,
        url: w.url,
        snippet: w.summary.slice(0, 140),
      });
    }
  }
  for (const n of newsHits) {
    if (/^https?:\/\//i.test(n.url) && sources.length < 6) {
      sources.push({
        title: n.headline,
        url: n.url,
        snippet: n.source,
      });
    }
  }

  return {
    mode: "web",
    sources,
    payload: {
      query: cleanQ,
      factsAndEncyclopedia: wikiHits.map((w) => ({
        title: w.title,
        extract: w.summary,
        source: w.source,
      })),
      recentNewsArticles: newsHits.map((n) => ({
        headline: n.headline,
        publisher: n.source,
        published: n.published,
      })),
      instructionSv:
        "Besvara användarens fråga direkt, naturligt och hjälpsamt på svenska utifrån sökresultaten och din kunskap. Läs aldrig upp råa webbadresser.",
    },
  };
}

function haversineMeters(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = (d: number) => (d * Math.PI) / 180;
  const R = 6371000;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function buildOverpassPoiSelector(query: string): {
  isPureWhereAmI: boolean;
  radiusMeters: number;
  selectorBody: (lat: number, lon: number, r: number) => string;
} {
  const q = query.toLowerCase();
  const isPureWhereAmI =
    /\b(?:var\s+är\s+jag|vad\s+är\s+min\s+plats|min\s+position|vilken\s+gata|vilken\s+adress|vad\s+heter\s+gatan|husnummer)\b/i.test(
      q
    ) &&
    !/\b(?:närmaste|apotek|kafé|cafe|fika|kaffe|restaurang|mat|affär|mataffär|ica|coop|willys|bankomat|sjukhus|vårdcentral|bibliotek|toalett|hotell)\b/i.test(
      q
    );

  const around = (lat: number, lon: number, r: number) =>
    `(around:${r},${lat.toFixed(6)},${lon.toFixed(6)})`;

  if (isPureWhereAmI) {
    return {
      isPureWhereAmI: true,
      radiusMeters: 260,
      selectorBody: (lat, lon, r) => `
        nwr["addr:housenumber"]["addr:street"]${around(lat, lon, 70)};
        way["highway"~"^(primary|secondary|tertiary|residential|living_street|pedestrian|unclassified)$"]["name"]${around(lat, lon, 38)};
        nwr["highway"="bus_stop"]${around(lat, lon, r)};
        nwr["public_transport"="platform"]${around(lat, lon, r)};
        nwr["railway"~"^(tram_stop|station|subway_entrance)$"]${around(lat, lon, r)};
        nwr["amenity"~"^(pharmacy|cafe|restaurant|library|hospital|clinic|post_office)$"]${around(lat, lon, 180)};
        nwr["shop"~"^(supermarket|convenience|bakery)$"]${around(lat, lon, 180)};
      `,
    };
  }

  if (/\b(?:apotek|medicin)\b/i.test(q)) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 1500,
      selectorBody: (lat, lon, r) => `nwr["amenity"="pharmacy"]${around(lat, lon, r)};`,
    };
  }
  if (/\b(?:kafé|cafe|café|fika|kaffe|bageri|konditori)\b/i.test(q)) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 900,
      selectorBody: (lat, lon, r) => `
        nwr["amenity"="cafe"]${around(lat, lon, r)};
        nwr["shop"~"^(bakery|coffee)$"]${around(lat, lon, r)};
      `,
    };
  }
  if (/\b(?:mataffär|livsmedel|matbutik|affär|butik|ica|coop|willys|hemköp|lidl)\b/i.test(q)) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 1200,
      selectorBody: (lat, lon, r) => `
        nwr["shop"~"^(supermarket|convenience|grocery)$"]${around(lat, lon, r)};
      `,
    };
  }
  if (/\b(?:restaurang|äta|lunch|middag|pizzeria|snabbmat)\b/i.test(q)) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 900,
      selectorBody: (lat, lon, r) => `
        nwr["amenity"~"^(restaurant|fast_food)$"]${around(lat, lon, r)};
      `,
    };
  }
  if (
    /\b(?:buss|busshållplats|hållplats|spårvagn|tunnelbana|t-bana|tåg|station|pendeltåg|kollektivtrafik)\b/i.test(
      q
    )
  ) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 900,
      selectorBody: (lat, lon, r) => `
        nwr["highway"="bus_stop"]${around(lat, lon, r)};
        nwr["public_transport"~"^(platform|stop_position|station)$"]${around(lat, lon, r)};
        nwr["railway"~"^(tram_stop|station|halt|subway_entrance)$"]${around(lat, lon, r)};
      `,
    };
  }
  if (/\b(?:bankomat|atm|uttagsautomat)\b/i.test(q)) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 1500,
      selectorBody: (lat, lon, r) => `nwr["amenity"~"^(atm|bank)$"]${around(lat, lon, r)};`,
    };
  }
  if (/\b(?:vårdcentral|sjukhus|akut|läkare|klinik)\b/i.test(q)) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 2500,
      selectorBody: (lat, lon, r) =>
        `nwr["amenity"~"^(hospital|clinic|doctors)$"]${around(lat, lon, r)};`,
    };
  }
  if (/\b(?:bibliotek)\b/i.test(q)) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 2000,
      selectorBody: (lat, lon, r) => `nwr["amenity"="library"]${around(lat, lon, r)};`,
    };
  }
  if (/\b(?:toalett|wc)\b/i.test(q)) {
    return {
      isPureWhereAmI: false,
      radiusMeters: 1000,
      selectorBody: (lat, lon, r) => `nwr["amenity"="toilets"]${around(lat, lon, r)};`,
    };
  }

  return {
    isPureWhereAmI: false,
    radiusMeters: 800,
    selectorBody: (lat, lon, r) => `
      nwr["amenity"~"^(cafe|restaurant|pharmacy|library|bank|post_office|hospital|clinic)$"]${around(lat, lon, r)};
      nwr["shop"~"^(supermarket|convenience|bakery|mall)$"]${around(lat, lon, r)};
      nwr["highway"="bus_stop"]${around(lat, lon, 450)};
    `,
  };
}

export async function findAddressAndNearbyPlaces(params: {
  query: string;
  location: LiveLocationSnapshot | null;
  locationStatus: LocationAuthStatus;
}): Promise<{
  payload: Record<string, unknown>;
  sources: GroundedSourceItem[];
}> {
  const { query, location, locationStatus } = params;

  if (!location) {
    if (locationStatus === "denied" || locationStatus === "restricted") {
      return {
        sources: [],
        payload: {
          status: "location_permission_denied",
          messageSv:
            "Platstjänster är avstängt för Ledsagare på telefonen. Be användaren öppna Inställningar på iPhone, välja Integritet och säkerhet, sedan Platstjänster, sedan Ledsagare och välja Medan appen används.",
        },
      };
    }
    return {
      sources: [],
      payload: {
        status: "gps_acquiring",
        messageSv:
          "Telefonen håller på att hämta GPS-signal men har inte fått en position än. Be användaren vänta ett par sekunder eller kontrollera att Platstjänster är påslaget för Ledsagare.",
      },
    };
  }

  const lat = location.latitude;
  const lon = location.longitude;
  const needNominatim = !location.street || !location.houseNumber || !location.city;
  const poiSpec = buildOverpassPoiSelector(query);

  const overpassQuery = `[out:json][timeout:4];(${poiSpec.selectorBody(
    lat,
    lon,
    poiSpec.radiusMeters
  )});out center tags 35;`;

  const [nomRes, overpassRes] = await Promise.allSettled([
    needNominatim ? reverseGeocodeNominatim(lat, lon, 2600) : Promise.resolve(null),
    fetch("https://overpass-api.de/api/interpreter", {
      method: "POST",
      headers: {
        ...HTTP_HEADERS_SV,
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
      },
      body: `data=${encodeURIComponent(overpassQuery)}`,
      signal: AbortSignal.timeout(3400),
    }).then((r) => (r.ok ? r.json() : null)),
  ]);

  const nom = nomRes.status === "fulfilled" ? nomRes.value : null;

  let street = (location.street || nom?.street || "").trim();
  let houseNumber = (location.houseNumber || nom?.houseNumber || "").trim();
  const subLocality = (location.subLocality || nom?.subLocality || "").trim();
  const postalCode = (location.postalCode || nom?.postalCode || "").trim();
  const city = (location.city || nom?.city || "").trim();

  interface NearbyItem {
    name: string;
    category: string;
    address: string;
    distanceMeters: number;
    lat: number;
    lon: number;
  }

  const nearbyPois: NearbyItem[] = [];
  const nearbyHighwayStreets: string[] = [];
  let closestAddressedBuilding: {
    street: string;
    houseNumber: string;
    distanceMeters: number;
  } | null = null;

  if (
    overpassRes.status === "fulfilled" &&
    overpassRes.value &&
    typeof overpassRes.value === "object"
  ) {
    const elements = (
      overpassRes.value as {
        elements?: Array<{
          type?: string;
          lat?: number;
          lon?: number;
          center?: { lat?: number; lon?: number };
          tags?: Record<string, string | undefined>;
        }>;
      }
    ).elements;

    if (Array.isArray(elements)) {
      const seenNames = new Set<string>();
      const seenStreets = new Set<string>();
      for (const el of elements) {
        const tags = el.tags ?? {};
        if (
          el.type === "way" &&
          tags.highway &&
          tags.highway !== "bus_stop" &&
          tags.name &&
          !tags.amenity &&
          !tags.shop
        ) {
          const hwName = tags.name.trim();
          const hwLower = hwName.toLowerCase();
          if (hwName && !seenStreets.has(hwLower)) {
            seenStreets.add(hwLower);
            nearbyHighwayStreets.push(hwName);
          }
          continue;
        }

        const eLat = typeof el.lat === "number" ? el.lat : el.center?.lat;
        const eLon = typeof el.lon === "number" ? el.lon : el.center?.lon;
        if (typeof eLat !== "number" || typeof eLon !== "number") continue;
        const dist = Math.round(haversineMeters(lat, lon, eLat, eLon));
        const addrStreet = (tags["addr:street"] || "").trim();
        const addrNum = (tags["addr:housenumber"] || "").trim();

        if (addrStreet && addrNum && dist <= 70) {
          const sameStreetOrMissing =
            !street || addrStreet.toLowerCase() === street.toLowerCase();
          if (
            sameStreetOrMissing &&
            (!closestAddressedBuilding || dist < closestAddressedBuilding.distanceMeters)
          ) {
            closestAddressedBuilding = {
              street: addrStreet,
              houseNumber: addrNum,
              distanceMeters: dist,
            };
          }
        }

        const name = (tags.name || tags.brand || "").trim();
        if (!name) continue;
        const cat =
          tags.amenity ||
          tags.shop ||
          tags.highway ||
          tags.railway ||
          tags.public_transport ||
          "plats";
        const dedupeKey = `${name.toLowerCase()}_${Math.round(dist / 25)}`;
        if (seenNames.has(dedupeKey)) continue;
        seenNames.add(dedupeKey);

        const itemAddr = [addrStreet, addrNum].filter(Boolean).join(" ");
        nearbyPois.push({
          name,
          category: cat,
          address: itemAddr,
          distanceMeters: dist,
          lat: eLat,
          lon: eLon,
        });
      }
    }
  }

  nearbyPois.sort((a, b) => a.distanceMeters - b.distanceMeters);

  // If user is standing on a sidewalk/footway where street/houseNumber wasn't directly attached to the pavement way,
  // fill from the closest addressed building right next to the sidewalk (<= 45m)!
  let houseNumberApproximate = false;
  if (!houseNumber && closestAddressedBuilding && closestAddressedBuilding.distanceMeters <= 45) {
    if (!street) {
      street = closestAddressedBuilding.street;
    }
    if (street.toLowerCase() === closestAddressedBuilding.street.toLowerCase()) {
      houseNumber = closestAddressedBuilding.houseNumber;
      houseNumberApproximate = closestAddressedBuilding.distanceMeters > 16;
    }
  }

  const streetWithNumber = [street, houseNumber].filter(Boolean).join(" ");
  const formattedAddressParts = [
    streetWithNumber || location.landmarkName || "",
    subLocality,
    city,
  ].filter(Boolean);
  const formattedAddressSv =
    formattedAddressParts.join(", ") || nom?.displayName || "Okänd gatuadress";

  const topPois = nearbyPois.slice(0, 6);
  const sources: GroundedSourceItem[] = [
    {
      title: formattedAddressSv,
      url: `https://www.openstreetmap.org/?mlat=${lat.toFixed(5)}&mlon=${lon.toFixed(
        5
      )}#map=18/${lat.toFixed(5)}/${lon.toFixed(5)}`,
      snippet: `GPS-noggrannhet ±${Math.round(location.accuracyMeters)} m`,
    },
    ...topPois.slice(0, 4).map((p) => ({
      title: `${p.name} (${p.distanceMeters} m)`,
      url: `https://www.openstreetmap.org/?mlat=${p.lat.toFixed(5)}&mlon=${p.lon.toFixed(
        5
      )}#map=18/${p.lat.toFixed(5)}/${p.lon.toFixed(5)}`,
      ...(p.address ? { snippet: p.address } : {}),
    })),
  ];

  const intersectingStreets = nearbyHighwayStreets
    .filter((s) => !street || s.toLowerCase() !== street.toLowerCase())
    .slice(0, 2);

  return {
    sources,
    payload: {
      status: "ok",
      currentAddress: {
        formattedAddressSv,
        street: street || null,
        houseNumber: houseNumber || null,
        intersectingStreets,
        houseNumberNote: !houseNumber
          ? "Inget husnummer finns registrerat precis på denna punkt"
          : houseNumberApproximate || location.accuracyMeters > 30
            ? "Ungefärligt närmaste husnummer utifrån GPS-noggrannheten"
            : "Exakt husnummer vid positionen",
        district: subLocality || null,
        postalCode: postalCode || null,
        city: city || null,
        gpsAccuracyMeters: Math.round(location.accuracyMeters),
      },
      nearbyPlaces: topPois.map((p) => ({
        name: p.name,
        category: p.category,
        address: p.address || null,
        distanceMeters: p.distanceMeters,
      })),
      instructionSv: poiSpec.isPureWhereAmI
        ? "Läs ALLTID tydligt upp exakt gatunamn och husnummer först (t.ex. 'Du är på Regnstigen 33 i Skellefteå'), nämn korsande gator om intersectingStreets inte är tom, och nämn kort närmaste hållplats eller riktmärke om det hjälper. Läs aldrig upp koordinater."
        : "Berätta var användaren befinner sig (exakt gatuadress och husnummer) och lista de närmaste matchande platserna med namn, gatuadress och avstånd i meter.",
    },
  };
}
