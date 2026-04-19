"""
Pydantic модели для сценариев виртуального пациента.

Структура согласно спецификации из "ML решение генерация диалогов.pdf"
"""

from typing import List, Dict, Optional, Literal
from pydantic import BaseModel, Field, field_validator
from enum import Enum
from datetime import datetime, timezone


# =============================================================================
# ENUMS
# =============================================================================

class DifficultyLevel(str, Enum):
    """Уровень сложности сценария."""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class AnxietyLevel(str, Enum):
    """Уровень тревожности пациента."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class DisclosureStyle(str, Enum):
    """Стиль раскрытия информации."""
    IMMEDIATE = "immediately"  # Сразу всё рассказывает
    GRADUAL = "gradually"      # Постепенно, по вопросам


class CommunicationStyle(str, Enum):
    """Стиль коммуникации."""
    CALM = "calm"                    # Спокойный
    ANXIOUS = "anxious"              # Взволнованный
    DEMANDING = "demanding"          # Требовательный
    POLITE_CONCERNED = "polite_concerned"  # Вежливый, обеспокоенный


class Gender(str, Enum):
    """Пол пациента."""
    MALE = "male"
    FEMALE = "female"


class PersonalityType(str, Enum):
    """Тип личности пациента (PatientSIM, Table B3)."""
    NEUTRAL = "neutral"              # Нейтральный, краткий, по делу
    DISTRUSTFUL = "distrustful"      # Недоверчивый, ссылается на интернет/знакомых
    IMPATIENT = "impatient"          # Нетерпеливый, хочет быстрый ответ
    OVERANXIOUS = "overanxious"      # Чрезмерно тревожный, преувеличивает симптомы
    OVERLY_POSITIVE = "overly_positive"  # Оптимист, преуменьшает проблему
    VERBOSE = "verbose"              # Многословный, много лишних деталей


class LanguageProficiency(str, Enum):
    """Уровень языковой грамотности пациента (PatientSIM, Table B4, CEFR)."""
    BASIC = "basic"                  # A-уровень: короткие фразы, не понимает термины
    INTERMEDIATE = "intermediate"    # B-уровень: понятная речь, базовые мед. слова
    ADVANCED = "advanced"            # C-уровень: грамотная речь, точные формулировки


class RecallLevel(str, Enum):
    """Уровень памяти на медицинский анамнез (PatientSIM, Table B5)."""
    HIGH = "high"    # Точно помнит аллергии, препараты, дозировки
    LOW = "low"      # Часто не помнит — путается в названиях и деталях


class ConfusionLevel(str, Enum):
    """Уровень когнитивной растерянности (PatientSIM, Table B6)."""
    NORMAL = "normal"  # Понимает вопросы, отвечает последовательно
    HIGH = "high"      # Путается, повторяется; постепенно проясняется


# =============================================================================
# SUB-MODELS
# =============================================================================

class PatientDemographics(BaseModel):
    """Демографические данные пациента."""
    age: int = Field(..., ge=0, le=120, description="Возраст пациента")
    gender: Gender = Field(..., description="Пол пациента")
    pregnant: bool = Field(default=False, description="Беременность")
    breastfeeding: bool = Field(default=False, description="Грудное вскармливание")

    @field_validator('pregnant')
    @classmethod
    def validate_pregnancy(cls, v, info):
        """Беременность только для женщин."""
        if v and info.data.get('gender') == Gender.MALE:
            raise ValueError("Беременность возможна только для женщин")
        return v


class MedicalHistory(BaseModel):
    """Медицинский анамнез."""
    chronic_conditions: List[str] = Field(
        default_factory=list,
        description="Хронические заболевания"
    )
    allergies: List[str] = Field(
        default_factory=list,
        description="Аллергии"
    )
    current_medications: List[str] = Field(
        default_factory=list,
        description="Текущие препараты"
    )


class MedicalProfile(BaseModel):
    """Медицинский профиль пациента."""

    diagnosis: str = Field(
        ...,
        description="Диагноз (скрытый от обучающегося)"
    )

    main_symptoms: List[str] = Field(
        ...,
        min_length=1,
        description="Основные жалобы (с которыми пациент обращается)"
    )

    additional_symptoms: Dict[str, str] = Field(
        default_factory=dict,
        description="Дополнительные симптомы (раскрываются только при вопросах)"
    )

    medical_history: MedicalHistory = Field(
        default_factory=MedicalHistory,
        description="Медицинский анамнез"
    )

    contraindications: List[str] = Field(
        default_factory=list,
        description="Противопоказания (препараты/вещества)"
    )

    patient_demographics: PatientDemographics = Field(
        ...,
        description="Демографические данные"
    )


class CognitiveProfile(BaseModel):
    """Когнитивная модель пациента (убеждения, страхи, ожидания)."""

    core_beliefs: List[str] = Field(
        default_factory=list,
        description="Глубинные убеждения (например: 'дорогое = качественное')"
    )
    fears: List[str] = Field(
        default_factory=list,
        description="Страхи и опасения (например: 'боюсь побочных эффектов')"
    )
    expectations: List[str] = Field(
        default_factory=list,
        description="Ожидания от лечения (например: 'хочу быстро вылечиться')"
    )
    knowledge_gaps: List[str] = Field(
        default_factory=list,
        description="Пробелы в знаниях (например: 'не различает вирус и бактерию')"
    )


class PersonaAxes(BaseModel):
    """
    Оси вариативности персоны пациента (PatientSIM, NeurIPS 2025).

    Ограничение: confusion_level=HIGH допустим только при
    personality=NEUTRAL, language_proficiency=INTERMEDIATE, recall_level=HIGH.
    Итого: 6x3x2x1 + 1 = 37 уникальных комбинаций.
    """
    personality: PersonalityType = Field(
        default=PersonalityType.NEUTRAL,
        description="Тип личности (PatientSIM Table B3)"
    )
    language_proficiency: LanguageProficiency = Field(
        default=LanguageProficiency.INTERMEDIATE,
        description="Уровень языковой грамотности (CEFR, PatientSIM Table B4)"
    )
    recall_level: RecallLevel = Field(
        default=RecallLevel.HIGH,
        description="Точность памяти на анамнез (PatientSIM Table B5)"
    )
    confusion_level: ConfusionLevel = Field(
        default=ConfusionLevel.NORMAL,
        description="Когнитивная растерянность (PatientSIM Table B6)"
    )


class BehavioralProfile(BaseModel):
    """Поведенческий профиль пациента."""

    anxiety_level: AnxietyLevel = Field(
        default=AnxietyLevel.MEDIUM,
        description="Уровень тревожности"
    )

    disclosure_style: DisclosureStyle = Field(
        default=DisclosureStyle.GRADUAL,
        description="Стиль раскрытия информации"
    )

    communication_style: CommunicationStyle = Field(
        default=CommunicationStyle.POLITE_CONCERNED,
        description="Стиль коммуникации"
    )

    personality_traits: List[str] = Field(
        default_factory=list,
        description="Личностные черты (вежливая, обеспокоенная и т.д.)"
    )

    cognitive_profile: CognitiveProfile = Field(
        default_factory=CognitiveProfile,
        description="Когнитивная модель пациента"
    )

    persona_axes: PersonaAxes = Field(
        default_factory=PersonaAxes,
        description="Оси вариативности персоны (PatientSIM)"
    )


class EducationalMetadata(BaseModel):
    """Образовательные метаданные для оценки."""

    difficulty_level: DifficultyLevel = Field(
        ...,
        description="Уровень сложности сценария"
    )

    expected_recommendations: List[str] = Field(
        ...,
        min_length=1,
        description="Ожидаемые рекомендации (эталонный ответ)"
    )

    common_mistakes: List[str] = Field(
        default_factory=list,
        description="Типичные ошибки, которые система может провоцировать"
    )

    learning_objectives: List[str] = Field(
        default_factory=list,
        description="Обучающие цели сценария"
    )


# =============================================================================
# DRUG CONTEXT MODELS (for pre-generated scenarios)
# =============================================================================

class DrugReference(BaseModel):
    """Ссылка на препарат с обоснованием."""
    name: str = Field(..., description="Название препарата")
    slug: str = Field(..., description="Slug для поиска в БД")
    rationale: str = Field(..., description="Почему подходит данному пациенту")
    molecule: Optional[str] = Field(None, description="МНН (международное непатентованное название)")


class ScenarioDrugContext(BaseModel):
    """
    Контекст препаратов для сценария.

    Создаётся при генерации сценария и используется в диалоге:
    пациент знает об основном препарате и альтернативах.
    """
    topic: str = Field(..., description="ICD-10 код темы сценария (например J06.9)")
    icd_name: Optional[str] = Field(None, description="Полное название МКБ-10 (например 'Острая инфекция верхних отделов дыхательных путей')")
    primary_drug: DrugReference = Field(..., description="Основной препарат (цель урока)")
    alternatives: List[DrugReference] = Field(
        default_factory=list,
        description="3-5 альтернативных подходящих препаратов"
    )
    contraindicated: List[str] = Field(
        default_factory=list,
        description="Противопоказанные препараты/вещества (для оценки ошибок студента)"
    )


# =============================================================================
# MAIN SCENARIO MODEL
# =============================================================================

class Scenario(BaseModel):
    """
    Полная модель сценария виртуального пациента.

    Структура согласно PDF спецификации:
    - Медицинский профиль (diagnosis, symptoms, contraindications)
    - Поведенческий профиль (anxiety, disclosure, communication)
    - Образовательные метаданные (difficulty, expectations, mistakes)
    """

    scenario_id: str = Field(
        ...,
        pattern=r'^[a-z0-9_]+$',
        description="Уникальный идентификатор сценария (например, 'orvi_001')"
    )

    title: str = Field(
        ...,
        min_length=5,
        max_length=200,
        description="Название сценария"
    )

    description: Optional[str] = Field(
        None,
        description="Описание сценария (опционально)"
    )

    medical_profile: MedicalProfile = Field(
        ...,
        description="Медицинский профиль пациента"
    )

    behavioral_profile: BehavioralProfile = Field(
        ...,
        description="Поведенческий профиль пациента"
    )

    educational_metadata: EducationalMetadata = Field(
        ...,
        description="Образовательные метаданные"
    )

    drug_context: Optional[ScenarioDrugContext] = Field(
        None,
        description="Контекст препаратов (заполняется при генерации через фабрику)"
    )

    created_at: Optional[str] = Field(
        None,
        description="ISO timestamp создания сценария"
    )

    class Config:
        """Конфигурация Pydantic модели."""
        json_schema_extra = {
            "example": {
                "scenario_id": "orvi_001",
                "title": "ОРВИ с высокой температурой",
                "description": "Пациент с острой респираторной вирусной инфекцией",
                "medical_profile": {
                    "diagnosis": "ОРВИ (острая респираторная вирусная инфекция)",
                    "main_symptoms": [
                        "температура 38.5°C",
                        "насморк",
                        "головная боль"
                    ],
                    "additional_symptoms": {
                        "если_спросят_про_кашель": "сухой кашель, редко",
                        "если_спросят_про_горло": "слегка першит"
                    },
                    "medical_history": {
                        "chronic_conditions": [],
                        "allergies": ["пенициллин"],
                        "current_medications": []
                    },
                    "contraindications": ["пенициллин", "аспирин"],
                    "patient_demographics": {
                        "age": 25,
                        "gender": "female",
                        "pregnant": False,
                        "breastfeeding": False
                    }
                },
                "behavioral_profile": {
                    "anxiety_level": "medium",
                    "disclosure_style": "gradually",
                    "communication_style": "polite_concerned",
                    "personality_traits": [
                        "вежливая",
                        "немного обеспокоенная",
                        "задаёт уточняющие вопросы"
                    ]
                },
                "educational_metadata": {
                    "difficulty_level": "beginner",
                    "expected_recommendations": [
                        "жаропонижающее (парацетамол или ибупрофен)",
                        "сосудосуживающие капли в нос",
                        "обильное питьё",
                        "покой"
                    ],
                    "common_mistakes": [
                        "назначение антибиотиков при вирусной инфекции",
                        "аспирин при возрасте <18 лет",
                        "игнорирование аллергии на пенициллин"
                    ],
                    "learning_objectives": [
                        "различение вирусной и бактериальной инфекции",
                        "учёт противопоказаний",
                        "симптоматическое лечение ОРВИ"
                    ]
                }
            }
        }


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    # Создание сценария программно
    scenario = Scenario(
        scenario_id="test_001",
        title="Тестовый сценарий",
        medical_profile=MedicalProfile(
            diagnosis="Тестовый диагноз",
            main_symptoms=["симптом 1", "симптом 2"],
            patient_demographics=PatientDemographics(
                age=30,
                gender=Gender.MALE
            )
        ),
        behavioral_profile=BehavioralProfile(),
        educational_metadata=EducationalMetadata(
            difficulty_level=DifficultyLevel.BEGINNER,
            expected_recommendations=["рекомендация 1"]
        )
    )

    # Экспорт в JSON
    print("=== JSON Export ===")
    print(scenario.model_dump_json(indent=2, exclude_none=True))

    # Валидация
    print("\n=== Валидация ===")
    print(f"Scenario ID: {scenario.scenario_id}")
    print(f"Title: {scenario.title}")
    print(f"Difficulty: {scenario.educational_metadata.difficulty_level}")
    print(f"Patient age: {scenario.medical_profile.patient_demographics.age}")
