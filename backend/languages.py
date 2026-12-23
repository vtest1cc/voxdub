"""Language and open-source neural voice registry for VoxDub."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class VoiceOption:
    id: str
    name: str
    gender: str  # "male" or "female"
    locale: str
    base_pitch_hz: float  # Approximate baseline F0 used for acoustic matching
    description: str


@dataclass(frozen=True)
class LanguageConfig:
    code: str
    label: str
    native_label: str
    whisper_code: str
    translator_code: str
    xtts_supported: bool
    rtl: bool
    voices: List[VoiceOption]


LANGUAGES: List[LanguageConfig] = [
    LanguageConfig(
        code="km",
        label="Khmer",
        native_label="ភាសាខ្មែរ",
        whisper_code="km",
        translator_code="km",
        xtts_supported=False,
        rtl=False,
        voices=[
            VoiceOption("km-KH-PisethNeural", "Piseth", "male", "km-KH", 128.0, "Natural warm male Khmer voice"),
            VoiceOption("km-KH-SreymomNeural", "Sreymom", "female", "km-KH", 212.0, "Clear expressive female Khmer voice"),
        ],
    ),
    LanguageConfig(
        code="en",
        label="English",
        native_label="English",
        whisper_code="en",
        translator_code="en",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("en-US-GuyNeural", "Guy", "male", "en-US", 118.0, "Warm narrator male"),
            VoiceOption("en-US-JennyNeural", "Jenny", "female", "en-US", 218.0, "Crisp clear female"),
            VoiceOption("en-US-AriaNeural", "Aria", "female", "en-US", 212.0, "Expressive conversational female"),
            VoiceOption("en-US-AndrewMultilingualNeural", "Andrew", "male", "en-US", 122.0, "Multilingual conversational male"),
        ],
    ),
    LanguageConfig(
        code="es",
        label="Spanish",
        native_label="Español",
        whisper_code="es",
        translator_code="es",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("es-ES-AlvaroNeural", "Álvaro", "male", "es-ES", 124.0, "Clear Castilian male"),
            VoiceOption("es-ES-ElviraNeural", "Elvira", "female", "es-ES", 208.0, "Warm Castilian female"),
            VoiceOption("es-MX-JorgeNeural", "Jorge", "male", "es-MX", 120.0, "Neutral Latin American male"),
            VoiceOption("es-MX-DaliaNeural", "Dalia", "female", "es-MX", 214.0, "Natural Latin American female"),
        ],
    ),
    LanguageConfig(
        code="fr",
        label="French",
        native_label="Français",
        whisper_code="fr",
        translator_code="fr",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("fr-FR-HenriNeural", "Henri", "male", "fr-FR", 122.0, "Smooth Parisian male"),
            VoiceOption("fr-FR-DeniseNeural", "Denise", "female", "fr-FR", 210.0, "Natural clear female"),
        ],
    ),
    LanguageConfig(
        code="zh-CN",
        label="Chinese (Simplified)",
        native_label="中文",
        whisper_code="zh",
        translator_code="zh-CN",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("zh-CN-YunxiNeural", "Yunxi", "male", "zh-CN", 132.0, "Dynamic natural male"),
            VoiceOption("zh-CN-XiaoxiaoNeural", "Xiaoxiao", "female", "zh-CN", 220.0, "Expressive flagship female"),
        ],
    ),
    LanguageConfig(
        code="ja",
        label="Japanese",
        native_label="日本語",
        whisper_code="ja",
        translator_code="ja",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("ja-JP-KeitaNeural", "Keita", "male", "ja-JP", 126.0, "Calm clear male"),
            VoiceOption("ja-JP-NanamiNeural", "Nanami", "female", "ja-JP", 225.0, "Bright natural female"),
        ],
    ),
    LanguageConfig(
        code="ko",
        label="Korean",
        native_label="한국어",
        whisper_code="ko",
        translator_code="ko",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("ko-KR-InJoonNeural", "InJoon", "male", "ko-KR", 122.0, "Warm balanced male"),
            VoiceOption("ko-KR-SunHiNeural", "SunHi", "female", "ko-KR", 218.0, "Clear melodic female"),
        ],
    ),
    LanguageConfig(
        code="th",
        label="Thai",
        native_label="ไทย",
        whisper_code="th",
        translator_code="th",
        xtts_supported=False,
        rtl=False,
        voices=[
            VoiceOption("th-TH-NiwatNeural", "Niwat", "male", "th-TH", 126.0, "Natural Thai male"),
            VoiceOption("th-TH-PremwadeeNeural", "Premwadee", "female", "th-TH", 215.0, "Clear Thai female"),
        ],
    ),
    LanguageConfig(
        code="vi",
        label="Vietnamese",
        native_label="Tiếng Việt",
        whisper_code="vi",
        translator_code="vi",
        xtts_supported=False,
        rtl=False,
        voices=[
            VoiceOption("vi-VN-NamMinhNeural", "NamMinh", "male", "vi-VN", 128.0, "Natural Vietnamese male"),
            VoiceOption("vi-VN-HoaiMyNeural", "HoaiMy", "female", "vi-VN", 218.0, "Smooth Vietnamese female"),
        ],
    ),
    LanguageConfig(
        code="de",
        label="German",
        native_label="Deutsch",
        whisper_code="de",
        translator_code="de",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("de-DE-ConradNeural", "Conrad", "male", "de-DE", 118.0, "Crisp German male"),
            VoiceOption("de-DE-KatjaNeural", "Katja", "female", "de-DE", 208.0, "Warm German female"),
        ],
    ),
    LanguageConfig(
        code="pt",
        label="Portuguese",
        native_label="Português",
        whisper_code="pt",
        translator_code="pt",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("pt-BR-AntonioNeural", "Antonio", "male", "pt-BR", 122.0, "Natural Brazilian male"),
            VoiceOption("pt-BR-FranciscaNeural", "Francisca", "female", "pt-BR", 210.0, "Expressive Brazilian female"),
        ],
    ),
    LanguageConfig(
        code="it",
        label="Italian",
        native_label="Italiano",
        whisper_code="it",
        translator_code="it",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("it-IT-DiegoNeural", "Diego", "male", "it-IT", 124.0, "Expressive Italian male"),
            VoiceOption("it-IT-ElsaNeural", "Elsa", "female", "it-IT", 214.0, "Clear Italian female"),
        ],
    ),
    LanguageConfig(
        code="hi",
        label="Hindi",
        native_label="हिन्दी",
        whisper_code="hi",
        translator_code="hi",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("hi-IN-MadhurNeural", "Madhur", "male", "hi-IN", 124.0, "Warm Hindi male"),
            VoiceOption("hi-IN-SwaraNeural", "Swara", "female", "hi-IN", 212.0, "Natural Hindi female"),
        ],
    ),
    LanguageConfig(
        code="ru",
        label="Russian",
        native_label="Русский",
        whisper_code="ru",
        translator_code="ru",
        xtts_supported=True,
        rtl=False,
        voices=[
            VoiceOption("ru-RU-DmitryNeural", "Dmitry", "male", "ru-RU", 118.0, "Deep Russian male"),
            VoiceOption("ru-RU-SvetlanaNeural", "Svetlana", "female", "ru-RU", 210.0, "Clear Russian female"),
        ],
    ),
    LanguageConfig(
        code="ar",
        label="Arabic",
        native_label="العربية",
        whisper_code="ar",
        translator_code="ar",
        xtts_supported=True,
        rtl=True,
        voices=[
            VoiceOption("ar-SA-HamedNeural", "Hamed", "male", "ar-SA", 120.0, "Formal Arabic male"),
            VoiceOption("ar-SA-ZariyahNeural", "Zariyah", "female", "ar-SA", 210.0, "Clear Arabic female"),
        ],
    ),
]

LANGUAGE_MAP: Dict[str, LanguageConfig] = {lang.code: lang for lang in LANGUAGES}


def get_language(code: str) -> LanguageConfig:
    if code in LANGUAGE_MAP:
        return LANGUAGE_MAP[code]
    # Try matching whisper code (e.g. "zh" -> "zh-CN")
    for lang in LANGUAGES:
        if lang.whisper_code == code or lang.translator_code.lower() == code.lower():
            return lang
    return LANGUAGE_MAP["en"]


def get_voice(voice_id: str) -> Optional[VoiceOption]:
    for lang in LANGUAGES:
        for v in lang.voices:
            if v.id == voice_id:
                return v
    return None


def pick_best_voice_for_gender(lang_code: str, gender: str) -> VoiceOption:
    lang = get_language(lang_code)
    for v in lang.voices:
        if v.gender == gender:
            return v
    return lang.voices[0]


def serialize_languages() -> List[dict]:
    return [asdict(lang) for lang in LANGUAGES]
