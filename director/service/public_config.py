from __future__ import annotations

import os

from director.qwen_omni import DEFAULT_MODEL as DEFAULT_QWEN_MODEL
from director.recap.prompts.personas import persona_profile_catalog


VOICE_CATALOG = [
    ("Tina", "甜甜 Tina — warm Mandarin female"),
    ("Cindy", "林欣宜 Cindy — soft Taiwanese-accent female"),
    ("Liora Mira", "清欢 Liora Mira — gentle female"),
    ("Sunnybobi", "知芝 Sunnybobi — shy girl-next-door"),
    ("Raymond", "林川野 Raymond — bright young male"),
    ("Ethan", "晨煦 Ethan — sunny male"),
    ("Theo Calm", "予安 Theo Calm — calm male"),
    ("Serena", "苏瑶 Serena — gentle female"),
    ("Harvey", "厚 Harvey — low male"),
    ("Maia", "四月 Maia — warm female"),
    ("Evan", "江晨 Evan — young male"),
    ("Qiao", "小乔妹 Qiao — Taiwanese female"),
    ("Momo", "茉兔 Momo — playful female"),
    ("Wil", "伟伦 Wil — HK/TW male"),
    ("Angel", "安琪 Angel — Taiwanese female"),
    ("Li Cassian", "李公公 Li Cassian — observant male"),
    ("Mia", "舒然 Mia — gentle female"),
    ("Joyner", "阿逗 Joyner — comedy male"),
    ("Gold", "金爷 Gold — rapper"),
    ("Katerina", "卡捷琳娜 Katerina — dramatic female"),
    ("Ryan", "甜茶 Ryan — dramatic male"),
    ("Jennifer", "Jennifer — American female"),
    ("Aiden", "Aiden — American male"),
    ("Mione", "敏儿 Mione — British female"),
    ("Sohee", "素熙 Sohee — Korean female"),
    ("Lenn", "莱恩 Lenn — German male"),
    ("Ono Anna", "小野杏 Ono Anna — mischievous female"),
    ("Sonrisa", "Sonrisa — Latina female"),
    ("Bodega", "Bodega — Spanish male"),
    ("Emilien", "Emilien — French male"),
    ("Andre", "Andre — calm male"),
    ("Radio Gol", "Radio Gol — football announcer"),
    ("Alek", "Alek — Russian male"),
    ("Rizky", "Rizky — Indonesian male"),
    ("Roya", "Roya — sporty female"),
    ("Arda", "Arda — balanced male"),
    ("Hana", "Hana — Vietnamese female"),
    ("Dolce", "Dolce — Italian male"),
    ("Jakub", "Jakub — Polish male"),
    ("Griet", "Griet — Dutch female"),
    ("Marina", "Marina — multicultural female"),
    ("Siiri", "Siiri — calm female"),
    ("Ingrid", "Ingrid — Norwegian female"),
    ("Sigga", "Sigga — Icelandic female"),
    ("Bea", "Bea — Filipino female"),
    ("Chloe", "Chloe"),
    ("Sunny", "晴儿 Sunny — Sichuan female"),
    ("Dylan", "晓东 Dylan — Beijing male"),
    ("Eric", "程川 Eric — Sichuan male"),
    ("Peter", "李彼得 Peter — Tianjin male"),
    ("Joseph Chen", "阿樸伯 Joseph Chen — Hokkien elder"),
    ("Marcus", "秦川 Marcus — Shaanxi male"),
    ("Li", "老李 Li — Nanjing male"),
    ("Kiki", "阿清 Kiki — Cantonese female"),
    ("Rocky", "阿强 Rocky — Cantonese male"),
    ("Jada", "阿珍 Jada — Shanghainese female"),
]

LANGUAGES = [
    {"code": "auto", "label": "自动检测 (Auto)"},
    {"code": "zh", "label": "中文 (Chinese)"},
    {"code": "en", "label": "英语 (English)"},
    {"code": "ja", "label": "日语 (Japanese)"},
    {"code": "ko", "label": "韩语 (Korean)"},
    {"code": "yue", "label": "粤语 (Cantonese)"},
    {"code": "de", "label": "德语 (German)"},
    {"code": "fr", "label": "法语 (French)"},
    {"code": "ru", "label": "俄语 (Russian)"},
    {"code": "it", "label": "意大利语 (Italian)"},
    {"code": "es", "label": "西班牙语 (Spanish)"},
]


def public_config() -> dict[str, object]:
    qwen_available = bool(os.environ.get("DASHSCOPE_API_KEY", "").strip())
    omni_available = qwen_available
    profiles = persona_profile_catalog()
    return {
        "model": os.environ.get("DIRECTOR_QWEN_MODEL", DEFAULT_QWEN_MODEL),
        "region": os.environ.get("DIRECTOR_QWEN_REGION", "cn"),
        "omni_available": omni_available,
        "omni_unavailable_reason": (
            None
            if omni_available
            else (
                "DASHSCOPE_API_KEY is not configured on the server. "
                "Set it in the service configuration and restart the service."
            )
        ),
        "default_omni_provider": "qwen",
        "omni_providers": [
            {
                "id": "qwen",
                "label": "Qwen Omni Realtime",
                "model": os.environ.get("DIRECTOR_QWEN_MODEL", DEFAULT_QWEN_MODEL),
                "available": qwen_available,
                "reason": None if qwen_available else "DASHSCOPE_API_KEY is missing",
                "voices": [voice for voice, _ in VOICE_CATALOG],
                "voice_labels": dict(VOICE_CATALOG),
                "persona_voices": {profile.id: profile.default_voice for profile in profiles},
                "supports_image": True,
                "supports_text_input": True,
                "note": "",
            },
        ],
        "persona_profiles": [
            {
                "id": profile.id,
                "label": profile.label,
                "default_voice": profile.default_voice,
            }
            for profile in profiles
        ],
        "default_persona_profile": os.environ.get(
            "DIRECTOR_DEFAULT_PERSONA_PROFILE",
            "default",
        ),
        "voices": [voice for voice, _ in VOICE_CATALOG],
        "voice_labels": dict(VOICE_CATALOG),
        "languages": LANGUAGES,
        "default_language": os.environ.get("DIRECTOR_ASR_LANGUAGE", "auto"),
    }
