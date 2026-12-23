import "dotenv/config";
import express, { type Request, type Response } from "express";
import fs from "fs";
import path from "path";
import { GoogleGenAI } from "@google/genai";

const PORT = Number(process.env.PORT) || 3000;
const app = express();

// Allow standalone web apps (PWA) and Capacitor Android clients to call the optional AI server.
app.use((req: Request, res: Response, next) => {
  const allowedOrigin = process.env.ALLOWED_ORIGIN || "*";
  res.setHeader("Access-Control-Allow-Origin", allowedOrigin);
  res.setHeader("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") {
    res.status(204).end();
    return;
  }
  next();
});

app.use(express.json({ limit: "12mb" }));

app.get("/api/health", (_req: Request, res: Response) => {
  res.status(200).json({
    ok: true,
    service: "warttil-voice-api",
    aiConfigured: Boolean(process.env.GEMINI_API_KEY),
  });
});

// Shared Gemini client for text/JSON reasoning tasks
const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

// Dedicated v1beta Gemini client for audio transcription (gemini-3.5-transcribe)
// attempts: 1 prevents 30s+ silent SDK retry stalls on Free Tier 429 limits.
const audioAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    timeout: 12000,
    retryOptions: { attempts: 1 },
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

// Fast no-retry client for audio transcription fallback (gemini-3.5-flash-lite)
const fastAudioAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    timeout: 12000,
    retryOptions: { attempts: 1 },
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

// Explicit allowlist of authentic EveryAyah reciter directories
const RECITER_DIRS: Record<string, string> = {
  husary: "Husary_128kbps",
  husary_muallim: "Husary_Muallim_128kbps",
  minshawi: "Minshawy_Mujawwad_192kbps",
  minshawi_64: "Minshawy_Mujawwad_64kbps",
};

const ALLOWED_AUDIO_MIMES = new Set([
  "audio/webm",
  "audio/mp4",
  "audio/mpeg",
  "audio/mp3",
  "audio/ogg",
  "audio/wav",
  "audio/x-wav",
  "audio/aac",
  "audio/flac",
  "audio/m4a",
  "audio/x-m4a",
]);

const MAX_AUDIO_BASE64_LENGTH = 10 * 1024 * 1024; // ~7.5MB binary

function normalizeMimeType(raw: unknown): string {
  if (typeof raw !== "string") return "audio/webm";
  const base = raw.split(";")[0]?.trim().toLowerCase() || "audio/webm";
  if (base === "audio/mp3") return "audio/mp3";
  if (ALLOWED_AUDIO_MIMES.has(base)) return base;
  return "audio/webm";
}

function mapGeminiError(err: unknown): { status: number; message: string } {
  const rawMsg = err instanceof Error ? err.message : String(err || "");
  if (!process.env.GEMINI_API_KEY) {
    return {
      status: 503,
      message: "مفتاح Gemini API غير مهيأ على الخادم. يرجى ضبطه في إعدادات الأسرار (Settings > Secrets).",
    };
  }
  if (/API_KEY_INVALID|401|PERMISSION_DENIED|403/i.test(rawMsg)) {
    return {
      status: 403,
      message: "تعذر التحقق من مفتاح Gemini API. يرجى مراجعة الإعدادات في لوحة Secrets.",
    };
  }
  if (/RESOURCE_EXHAUSTED|429/i.test(rawMsg)) {
    return {
      status: 429,
      message: "تم تجاوز حد الطلبات المؤقت لخدمة الذكاء الاصطناعي. يرجى المحاولة بعد قليل.",
    };
  }
  if (/400|INVALID_ARGUMENT/i.test(rawMsg)) {
    return {
      status: 400,
      message: "تعذر معالجة الصوت أو البيانات المرسلة. تأكد من وضوح التسجيل ثم أعد المحاولة.",
    };
  }
  return {
    status: 502,
    message: "حدث خطأ أثناء الاتصال بالخادم الصوتي. يرجى المحاولة مرة أخرى.",
  };
}

/**
 * Proxies authentic Quran ayah MP3 audio from everyayah.com using a strict
 * allowlist of reciters and validated integer surah/ayah numbers.
 */
app.get("/api/quran-audio", async (req: Request, res: Response) => {
  try {
    const reciterKey = String(req.query.reciter || "husary");
    const folder = RECITER_DIRS[reciterKey];
    if (!folder) {
      res.status(400).json({ error: "القارئ المختار غير مدعوم." });
      return;
    }

    const surahNum = Number(req.query.surah);
    const ayahNum = Number(req.query.ayah);
    if (
      !Number.isInteger(surahNum) ||
      surahNum < 1 ||
      surahNum > 114 ||
      !Number.isInteger(ayahNum) ||
      ayahNum < 1 ||
      ayahNum > 286
    ) {
      res.status(400).json({ error: "رقم السورة أو الآية غير صالح." });
      return;
    }

    const sss = String(surahNum).padStart(3, "0");
    const aaa = String(ayahNum).padStart(3, "0");
    const upstreamUrl = `https://everyayah.com/data/${folder}/${sss}${aaa}.mp3`;

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 15000);
    let upstream: globalThis.Response;
    try {
      upstream = await fetch(upstreamUrl, { signal: controller.signal });
    } finally {
      clearTimeout(timeout);
    }

    if (!upstream.ok) {
      res.status(502).json({ error: "تعذر تحميل ملف التلاوة الصوتية حالياً. حاول مرة أخرى أو اختر قارئاً آخر." });
      return;
    }

    const contentType = upstream.headers.get("content-type") || "audio/mpeg";
    if (!contentType.toLowerCase().includes("audio") && !contentType.toLowerCase().includes("octet-stream")) {
      res.status(502).json({ error: "الاستجابة الواردة ليست ملفاً صوتياً صالحاً." });
      return;
    }

    const buffer = Buffer.from(await upstream.arrayBuffer());
    res.setHeader("Content-Type", "audio/mpeg");
    res.setHeader("Content-Length", String(buffer.length));
    res.setHeader("Cache-Control", "public, max-age=86400");
    res.status(200).send(buffer);
  } catch {
    res.status(502).json({ error: "تعذر جلب التلاوة الصوتية في الوقت الحالي. تحقق من الاتصال أو جرّب قارئاً آخر." });
  }
});

function isValidArabicTranscript(text: string): boolean {
  const cleaned = text.trim();
  if (!cleaned) return false;
  // Reject Devanagari (Hindi), Cyrillic, CJK, and Urdu/Persian-only letters
  if (/[\u0900-\u097F\u0400-\u04FF\u4E00-\u9FFF\u0679\u0688\u0691\u06BA\u06D2\u067E\u0686\u06AF\u0698\u06CC\u06A9]/.test(cleaned)) {
    return false;
  }
  const arabicMatches = cleaned.match(/[\u0621-\u064A]/g) || [];
  const allLetters = cleaned.match(/\p{L}/gu) || [];
  if (arabicMatches.length === 0 || allLetters.length === 0) return false;
  return arabicMatches.length / allLetters.length >= 0.85;
}

function cleanTranscriptText(raw: string, stripPunctuation = false): string {
  let cleaned = (raw || "")
    .replace(/[\u200B-\u200F\uFEFF]/g, "")
    .replace(/^["'«»`]+|["'«»`]+$/g, "")
    .replace(/^[*\-•]+\s*/gm, "");
  if (stripPunctuation) {
    cleaned = cleaned.replace(/[،؛.!؟:,;()\[\]"'«»…—–]/g, " ");
  }
  return cleaned.replace(/\s+/g, " ").trim();
}

/**
 * Transcribes recorded Arabic recitation or spoken comprehension answers.
 * Strictly blind to the expected verse text so real omissions/mistakes are
 * never hallucinated away. Enforces pure Arabic script and handles slow
 * Tajwid pacing, elongated madds, breaths, and Muqatta'at letters cleanly.
 */
app.post("/api/transcribe-arabic", async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error: "مفتاح Gemini API غير مهيأ على الخادم. يرجى إضافته في إعدادات الأسرار.",
      });
      return;
    }

    const { audioBase64, mimeType, mode, hintKind } = req.body ?? {};
    if (typeof audioBase64 !== "string" || audioBase64.trim().length < 20) {
      res.status(400).json({ error: "التسجيل الصوتي فارغ أو غير صالح." });
      return;
    }
    if (audioBase64.length > MAX_AUDIO_BASE64_LENGTH) {
      res.status(413).json({
        error: "حجم التسجيل كبير جداً. اجعل التسجيل أقصر ثم أعد المحاولة.",
      });
      return;
    }

    const safeMime = normalizeMimeType(mimeType);
    const isQuran = mode === "quran";
    const isMulti = hintKind === "multi";
    const audioBlock = {
      type: "audio" as const,
      data: audioBase64.trim(),
      mime_type: safeMime,
    };

    const transcribeWithDedicatedModel = async (): Promise<string> => {
      const interaction = await audioAi.interactions.create({
        model: "gemini-3.5-transcribe",
        input: isQuran
          ? [audioBlock, { type: "text", text: "Language: ar (Quranic Arabic)" }]
          : [audioBlock, { type: "text", text: "Language: ar" }],
        store: false,
      });
      return cleanTranscriptText(interaction.output_text || "", isQuran);
    };

    const transcribeWithFlashLite = async (): Promise<string> => {
      const sys = isQuran
        ? "Verbatim Classical Arabic (Quranic) speech-to-text. Output ONLY the spoken Arabic words with NO punctuation, quotes, commentary, or non-Arabic letters. If the clip is silent or has no clear Arabic speech, return an empty string. Do NOT repeat the instruction."
        : "Verbatim Arabic speech-to-text. Output ONLY spoken Arabic words. If silent, return an empty string.";

      const interaction = await fastAudioAi.interactions.create({
        model: "gemini-3.5-flash-lite",
        system_instruction: sys,
        input: [
          audioBlock,
          { type: "text", text: "Transcribe audio verbatim in Arabic script only." },
        ],
        generation_config: { thinking_level: "minimal" },
        store: false,
      });
      const text = cleanTranscriptText(interaction.output_text || "", isQuran);
      if (/transcribe audio verbatim|فرغ الصوت|empty string/i.test(text)) return "";
      return text;
    };

    let transcript = "";
    let primaryErr: unknown = null;

    // Primary: gemini-3.5-transcribe (~0.8s, exact Quranic Arabic with tashkeel)
    try {
      transcript = await transcribeWithDedicatedModel();
    } catch (err) {
      primaryErr = err;
    }

    // Fallback: gemini-3.5-flash-lite (only on error, rate-limit, or non-Arabic script)
    if (primaryErr || !isValidArabicTranscript(transcript)) {
      try {
        const fb = await transcribeWithFlashLite();
        if (fb && isValidArabicTranscript(fb)) {
          transcript = fb;
          primaryErr = null;
        }
      } catch (fbErr) {
        if (!primaryErr) primaryErr = fbErr;
      }
    }

    if (primaryErr && !transcript) {
      const mapped = mapGeminiError(primaryErr);
      res.status(mapped.status).json({ error: mapped.message, retryable: mapped.status >= 429 });
      return;
    }

    if (!transcript) {
      res.status(422).json({
        error: "لم يُلتقط كلام واضح في التسجيل. قرّب الميكروفون وتحدث بوضوح ثم أعد المحاولة.",
        retryable: true,
      });
      return;
    }

    if (!isValidArabicTranscript(transcript)) {
      res.status(422).json({
        error: "تعذر تمييز تلاوة عربية واضحة في التسجيل. تأكد من هدوء المكان ثم أعد المحاولة.",
        retryable: true,
      });
      return;
    }

    res.status(200).json({ transcript });
  } catch (err) {
    const mapped = mapGeminiError(err);
    res.status(mapped.status).json({ error: mapped.message, retryable: mapped.status >= 429 });
  }
});

/**
 * Generates tailored Arabic comprehension questions for the current verse group.
 */
app.post("/api/comprehension-questions", async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error: "مفتاح Gemini API غير مهيأ على الخادم.",
      });
      return;
    }

    const { surah, verses } = req.body ?? {};
    if (typeof surah !== "string" || !Array.isArray(verses) || verses.length === 0 || verses.length > 5) {
      res.status(400).json({ error: "بيانات الآيات غير صالحة." });
      return;
    }

    const safeVerses = verses
      .filter((v: unknown) => v && typeof v === "object")
      .map((v: Record<string, unknown>) => ({
        n: Number(v.n) || 0,
        text: String(v.text || "").slice(0, 500),
        meaning: String(v.meaning || "").slice(0, 600),
      }));

    const contextText = safeVerses
      .map((v) => `الآية ${v.n}: ${v.text}\nالمعنى المختصر: ${v.meaning}`)
      .join("\n\n");

    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      system_instruction:
        "أنت معلم قرآن كريم لطيف ودقيق. أنشئ سؤالين قصيرين وواضحين لفهم المعنى والتدبر بناءً على الآيات والمعاني المعطاة فقط، باللغة العربية الفصحى المبسطة، دون إطالة.",
      input: `سورة ${surah}:\n${contextText}`,
      generation_config: { thinking_level: "low" },
      store: false,
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: {
          type: "object",
          properties: {
            questions: {
              type: "array",
              items: {
                type: "object",
                properties: {
                  question: { type: "string" },
                  hint: { type: "string" },
                },
                required: ["question", "hint"],
              },
            },
          },
          required: ["questions"],
        },
      },
    });

    const parsed = JSON.parse(interaction.output_text?.trim() || '{"questions":[]}');
    const questions = Array.isArray(parsed.questions) ? parsed.questions.slice(0, 3) : [];
    res.status(200).json({ questions });
  } catch (err) {
    const mapped = mapGeminiError(err);
    res.status(mapped.status).json({ error: mapped.message });
  }
});

/**
 * Generates contextual vocabulary MCQ items tied specifically to any group of
 * verses (especially helpful across all 286 verses of Surah Al-Baqarah).
 */
app.post("/api/group-vocab", async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error: "مفتاح Gemini API غير مهيأ على الخادم.",
      });
      return;
    }

    const { surah, verses } = req.body ?? {};
    if (typeof surah !== "string" || !Array.isArray(verses) || verses.length === 0 || verses.length > 5) {
      res.status(400).json({ error: "بيانات الآيات غير صالحة." });
      return;
    }

    const safeVerses = verses
      .filter((v: unknown) => v && typeof v === "object")
      .map((v: Record<string, unknown>) => ({
        n: Number(v.n) || 1,
        text: String(v.text || "").slice(0, 600),
        meaning: String(v.meaning || "").slice(0, 700),
      }));

    const contextText = safeVerses
      .map((v) => `الآية ${v.n}: ${v.text}\nالتفسير: ${v.meaning}`)
      .join("\n\n");

    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      system_instruction:
        "أنت معلم قرآن كريم ولغة عربية. استخرج 3 مفردات قرآنية مهمة وردت فعلاً في الآيات المعطاة فقط، مع معناها الصحيح المبسط الموافق للتفسير، ومشتتين عربيين واقعيين غير صحيحين، ورقم الآية (ayah) الصحيح.",
      input: `سورة ${surah}:\n${contextText}`,
      generation_config: { thinking_level: "low" },
      store: false,
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: {
          type: "object",
          properties: {
            words: {
              type: "array",
              items: {
                type: "object",
                properties: {
                  word: { type: "string" },
                  meaning: { type: "string" },
                  distractor1: { type: "string" },
                  distractor2: { type: "string" },
                  ayah: { type: "integer" },
                },
                required: ["word", "meaning", "distractor1", "distractor2", "ayah"],
              },
            },
          },
          required: ["words"],
        },
      },
    });

    const parsed = JSON.parse(interaction.output_text?.trim() || '{"words":[]}');
    const rawWords = Array.isArray(parsed.words) ? parsed.words.slice(0, 3) : [];
    const words = rawWords.map((w: Record<string, unknown>) => ({
      word: String(w.word || "").trim(),
      meaning: String(w.meaning || "").trim(),
      distractors: [String(w.distractor1 || "").trim(), String(w.distractor2 || "").trim()] as [string, string],
      ayah: Number(w.ayah) || safeVerses[0].n,
    })).filter((w: { word: string; meaning: string; distractors: [string, string] }) =>
      Boolean(w.word && w.meaning && w.distractors[0] && w.distractors[1]),
    );

    res.status(200).json({ words });
  } catch (err) {
    const mapped = mapGeminiError(err);
    res.status(mapped.status).json({ error: mapped.message });
  }
});

/**
 * Evaluates a learner's written or voice-transcribed comprehension answer
 * against the verses and concise Tafsir meanings.
 */
app.post("/api/evaluate-understanding", async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error: "مفتاح Gemini API غير مهيأ على الخادم. يرجى إضافته في إعدادات الأسرار.",
      });
      return;
    }

    const { surah, verses, question, answer } = req.body ?? {};
    if (
      typeof surah !== "string" ||
      !Array.isArray(verses) ||
      verses.length === 0 ||
      typeof answer !== "string" ||
      answer.trim().length < 2
    ) {
      res.status(400).json({ error: "يرجى كتابة أو تسجيل إجابتك أولاً قبل التقييم." });
      return;
    }

    const safeAnswer = answer.trim().slice(0, 2000);
    const safeQuestion = typeof question === "string" && question.trim() ? question.trim().slice(0, 400) : "ما الفكرة العامة التي تجمع هذه الآيات؟";
    const safeContext = verses
      .slice(0, 5)
      .filter((v: unknown) => v && typeof v === "object")
      .map((v: Record<string, unknown>) => `الآية ${Number(v.n) || ""}: ${String(v.text || "").slice(0, 500)}\nالمعنى: ${String(v.meaning || "").slice(0, 600)}`)
      .join("\n\n");

    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      system_instruction:
        "أنت معلم قرآن كريم حكيم ومشجع. قيّم إجابة الطالب عن سؤال الفهم مقارنة بمعاني الآيات المعطاة. تقبّل الصياغة المبسطة والأسلوب الشخصي ما دام المعنى صحيحاً. أعط درجة من 0 إلى 100، واجعل passed=true إذا كانت الدرجة 60 أو أعلى، وقدّم ملاحظة عربية مختصرة وبنّاءة.",
      input: `السورة: ${surah}\n\nالآيات ومعانيها:\n${safeContext}\n\nالسؤال: ${safeQuestion}\n\nإجابة الطالب:\n${safeAnswer}`,
      generation_config: { thinking_level: "low" },
      store: false,
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: {
          type: "object",
          properties: {
            score: { type: "integer" },
            passed: { type: "boolean" },
            feedback: { type: "string" },
            coveredPoints: { type: "array", items: { type: "string" } },
            missingPoints: { type: "array", items: { type: "string" } },
          },
          required: ["score", "passed", "feedback", "coveredPoints", "missingPoints"],
        },
      },
    });

    const parsed = JSON.parse(interaction.output_text?.trim() || "{}");
    const score = Math.max(0, Math.min(100, Number(parsed.score) || 0));
    res.status(200).json({
      score,
      passed: typeof parsed.passed === "boolean" ? parsed.passed : score >= 60,
      feedback: String(parsed.feedback || ""),
      coveredPoints: Array.isArray(parsed.coveredPoints) ? parsed.coveredPoints.map(String) : [],
      missingPoints: Array.isArray(parsed.missingPoints) ? parsed.missingPoints.map(String) : [],
    });
  } catch (err) {
    const mapped = mapGeminiError(err);
    res.status(mapped.status).json({ error: mapped.message });
  }
});

// Exact verified list of 72 non-empty surahs available in spa5k/tafsir_api tafsir-ibn-uthaymeen
const IBN_UTHAYMEEN_SURAHS = new Set([
  1, 2, 3, 4, 5, 6, 18, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
  39, 40, 41, 42, 43, 49, 50, 51, 52, 53, 54, 55, 56, 57, 78, 79, 80, 81, 82, 83, 84,
  85, 86, 87, 88, 89, 90, 91, 92, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104,
  105, 106, 107, 108, 109, 110, 111, 112, 113, 114,
]);

const MAX_TAFSIR_CACHE_ENTRIES = 10;
const tafsirSurahCache = new Map<string, Map<number, string>>();
const tafsirSummaryCache = new Map<string, string>();

function stripHtmlToPlainText(raw: string): string {
  return String(raw || "")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}

function setBoundedCache<K, V>(map: Map<K, V>, key: K, value: V, maxSize: number): void {
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  if (map.size > maxSize) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
  }
}

async function fetchTafsirSurahMap(
  source: "saadi" | "uthaymeen",
  surahNum: number,
): Promise<Map<number, string>> {
  const cacheKey = `${source}:${surahNum}`;
  const cached = tafsirSurahCache.get(cacheKey);
  if (cached) {
    // refresh LRU position
    setBoundedCache(tafsirSurahCache, cacheKey, cached, MAX_TAFSIR_CACHE_ENTRIES);
    return cached;
  }

  const url =
    source === "saadi"
      ? `https://cdn.jsdelivr.net/gh/spa5k/tafsir_api@main/tafsir/ar-tafseer-al-saddi/${surahNum}.json`
      : `https://raw.githubusercontent.com/spa5k/tafsir_api/main/tafsir/tafsir-ibn-uthaymeen/${surahNum}.json`;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 25000);
  let upstream: globalThis.Response;
  try {
    upstream = await fetch(url, { signal: controller.signal });
  } finally {
    clearTimeout(timeout);
  }

  if (!upstream.ok) {
    throw new Error(`Upstream tafsir HTTP ${upstream.status}`);
  }

  const json = (await upstream.json()) as unknown;
  const map = new Map<number, string>();
  if (Array.isArray(json)) {
    for (const item of json) {
      if (!item || typeof item !== "object") continue;
      const obj = item as { ayah?: unknown; text?: unknown };
      const ayah = Number(obj.ayah);
      const text = stripHtmlToPlainText(String(obj.text || ""));
      if (Number.isInteger(ayah) && ayah >= 1 && text) {
        map.set(ayah, text);
      }
    }
  }

  setBoundedCache(tafsirSurahCache, cacheKey, map, MAX_TAFSIR_CACHE_ENTRIES);
  return map;
}

async function resolveTafsirAyahText(
  source: "saadi" | "uthaymeen",
  surahNum: number,
  ayahNum: number,
): Promise<{ available: boolean; text: string; reason?: string }> {
  if (source === "uthaymeen" && !IBN_UTHAYMEEN_SURAHS.has(surahNum)) {
    return {
      available: false,
      text: "",
      reason:
        "تفسير الشيخ ابن عثيمين رحمه الله غير متوفر لهذه السورة في النسخة الرقمية الحالية؛ يمكنك التبديل إلى تفسير السعدي.",
    };
  }

  const map = await fetchTafsirSurahMap(source, surahNum);
  let text = map.get(ayahNum) || "";

  // Fallback for grouped ayahs in As-Sa'di using Quran.com API v4 (resource 91)
  if (!text && source === "saadi") {
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 12000);
      let qRes: globalThis.Response;
      try {
        qRes = await fetch(`https://api.quran.com/api/v4/tafsirs/91/by_ayah/${surahNum}:${ayahNum}`, {
          signal: controller.signal,
        });
      } finally {
        clearTimeout(timeout);
      }
      if (qRes.ok) {
        const qJson = (await qRes.json()) as { tafsir?: { text?: string } };
        text = stripHtmlToPlainText(qJson.tafsir?.text || "");
      }
    } catch {
      // handled cleanly below
    }
  }

  if (!text) {
    return {
      available: false,
      text: "",
      reason:
        source === "uthaymeen"
          ? "لم يُعثر على نص مخصص لهذه الآية في تفسير الشيخ ابن عثيمين. يمكنك التبديل إلى تفسير السعدي."
          : "تعذر العثور على تفسير مستقل لهذه الآية (قد يكون مدمجاً مع الآية التي قبلها).",
    };
  }

  return { available: true, text };
}

/**
 * Fetches verified Arabic tafsir text for a specific ayah from As-Sa'di or Ibn Uthaymeen.
 */
app.get("/api/tafsir", async (req: Request, res: Response) => {
  try {
    const sourceRaw = String(req.query.source || "");
    if (sourceRaw !== "saadi" && sourceRaw !== "uthaymeen") {
      res.status(400).json({ error: "مصدر التفسير غير صالح." });
      return;
    }

    const surahNum = Number(req.query.surah);
    const ayahNum = Number(req.query.ayah);
    if (
      !Number.isInteger(surahNum) ||
      surahNum < 1 ||
      surahNum > 114 ||
      !Number.isInteger(ayahNum) ||
      ayahNum < 1 ||
      ayahNum > 286
    ) {
      res.status(400).json({ error: "رقم السورة أو الآية غير صالح." });
      return;
    }

    const resolved = await resolveTafsirAyahText(sourceRaw, surahNum, ayahNum);
    if (!resolved.available) {
      res.status(200).json({
        source: sourceRaw,
        surah: surahNum,
        ayah: ayahNum,
        available: false,
        reason: resolved.reason,
      });
      return;
    }

    const MAX_FULL_CHARS = 12000;
    const truncated = resolved.text.length > MAX_FULL_CHARS;
    const safeText = truncated ? `${resolved.text.slice(0, MAX_FULL_CHARS)}…` : resolved.text;

    res.setHeader("Cache-Control", "public, max-age=3600");
    res.status(200).json({
      source: sourceRaw,
      surah: surahNum,
      ayah: ayahNum,
      available: true,
      text: safeText,
      isLong: safeText.length > 550,
      truncated,
    });
  } catch {
    res.status(502).json({ error: "تعذر جلب نص التفسير في الوقت الحالي. تحقق من الاتصال ثم أعد المحاولة." });
  }
});

/**
 * Produces a concise grounded Arabic summary drawn STRICTLY from the verified
 * As-Sa'di or Ibn Uthaymeen tafsir text fetched on the server for that ayah.
 */
app.post("/api/tafsir-summary", async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      res.status(503).json({
        error: "مفتاح Gemini API غير مهيأ على الخادم.",
      });
      return;
    }

    const { source, surah, surahName, ayah, ayahText } = req.body ?? {};
    if (source !== "saadi" && source !== "uthaymeen") {
      res.status(400).json({ error: "مصدر التفسير غير صالح." });
      return;
    }
    const surahNum = Number(surah);
    const ayahNum = Number(ayah);
    if (
      !Number.isInteger(surahNum) ||
      surahNum < 1 ||
      surahNum > 114 ||
      !Number.isInteger(ayahNum) ||
      ayahNum < 1 ||
      ayahNum > 286
    ) {
      res.status(400).json({ error: "رقم السورة أو الآية غير صالح." });
      return;
    }

    const cacheKey = `${source}:${surahNum}:${ayahNum}`;
    const cachedSummary = tafsirSummaryCache.get(cacheKey);
    if (cachedSummary) {
      res.status(200).json({ summary: cachedSummary, source, surah: surahNum, ayah: ayahNum });
      return;
    }

    const resolved = await resolveTafsirAyahText(source, surahNum, ayahNum);
    if (!resolved.available) {
      res.status(404).json({ error: resolved.reason || "التفسير غير متوفر لهذه الآية." });
      return;
    }

    const excerpt = resolved.text.slice(0, 12000);
    const scholarName = source === "uthaymeen" ? "الشيخ محمد بن صالح العثيمين رحمه الله" : "الشيخ عبد الرحمن السعدي رحمه الله";
    const safeSurahName = typeof surahName === "string" ? surahName.slice(0, 60) : String(surahNum);
    const safeAyahText = typeof ayahText === "string" ? ayahText.slice(0, 800) : "";

    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      system_instruction: `أنت مُلخّص أمين لكتب التفسير الموثوقة. لخّص المعنى الخاص بالآية المطلوبة فقط من نص ${scholarName} المرفق في 2 إلى 4 جمل عربية واضحة وسهلة للحفظ والتدبر. التزم التزاماً تاماً بما ورد في النص المرفق ولا تُضف معلومات من خارج النص، وتجنّب المقدمات مثل "يقول الشيخ".`,
      input: `سورة ${safeSurahName} - الآية ${ayahNum}: ${safeAyahText}\n\nنص التفسير الأصلي:\n${excerpt}`,
      generation_config: { thinking_level: "minimal" },
      store: false,
    });

    const summary = (interaction.output_text || "").trim();
    if (!summary) {
      res.status(502).json({ error: "تعذر تلخيص نص التفسير حالياً." });
      return;
    }

    setBoundedCache(tafsirSummaryCache, cacheKey, summary, 200);
    res.status(200).json({ summary, source, surah: surahNum, ayah: ayahNum });
  } catch (err) {
    const mapped = mapGeminiError(err);
    res.status(mapped.status).json({ error: mapped.message });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.use((req, res, next) => {
        if (req.path.startsWith("/api/")) {
          next();
          return;
        }
        res.sendFile(path.join(distDir, "index.html"));
      });
    }
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Warttil server listening on http://localhost:${PORT}`);
  });
}

startServer();
