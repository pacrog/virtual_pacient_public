# Allowed topic groups for the student UI and scenario constructor.
# Each group maps a human-readable topic name to the ICD-10 code prefixes
# that belong to it. A code matches if it starts with any of the prefixes.
TOPIC_GROUPS = [
    {
        "id": "pain",
        "name": "Обезболивание",
        "icd_prefixes": ["R52", "M79.1", "M25.5", "M54.4", "M54.3", "M54.1"],
    },
    {
        "id": "stomach",
        "name": "Желудок (запор, понос, тяжесть)",
        "icd_prefixes": ["K59", "K30"],
    },
    {
        "id": "vitamins",
        "name": "Витамины",
        "icd_prefixes": ["E50", "E53", "E55", "E56"],
    },
    {
        "id": "cold",
        "name": "Простуда",
        "icd_prefixes": ["J06", "J00", "J02", "J03", "J04", "J31.2"],
    },
    {
        "id": "dental",
        "name": "Зубы и десны",
        "icd_prefixes": ["K05", "K12"],
    },
    {
        "id": "allergy",
        "name": "Аллергия",
        "icd_prefixes": ["J30", "L50", "L23"],
    },
    {
        "id": "fungus",
        "name": "Грибок",
        "icd_prefixes": ["B35", "B37"],
    },
    {
        "id": "eyes",
        "name": "Глаза",
        "icd_prefixes": ["H10", "H01", "H00"],
    },
    {
        "id": "skin",
        "name": "Кожа (раны, высыпания)",
        "icd_prefixes": ["L20", "L28", "L30", "T14"],
    },
]

# Flat set of all allowed ICD prefixes (for fast filtering)
ALLOWED_ICD_PREFIXES: list = [p for tg in TOPIC_GROUPS for p in tg["icd_prefixes"]]


def icd_in_allowed_topics(icd_code: str) -> bool:
    """Return True if the ICD code belongs to any allowed topic group."""
    return any(icd_code.startswith(p) for p in ALLOWED_ICD_PREFIXES)


DIFFICULTY_LABELS = {
    "beginner": "Начальный",
    "intermediate": "Средний",
    "advanced": "Сложный",
}

ICD_CHAPTERS = {
    "A": "Инфекционные болезни",
    "B": "Вирусные инфекции",
    "C": "Злокачественные новообразования",
    "D": "Болезни крови",
    "E": "Болезни эндокринной системы",
    "F": "Психические расстройства",
    "G": "Болезни нервной системы",
    "H": "Болезни глаз и ушей",
    "I": "Болезни системы кровообращения",
    "J": "Болезни органов дыхания",
    "K": "Болезни органов пищеварения",
    "L": "Болезни кожи",
    "M": "Болезни костно-мышечной системы",
    "N": "Болезни мочеполовой системы",
    "R": "Симптомы и синдромы",
    "T": "Травмы и отравления",
}
