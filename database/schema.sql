-- Схема базы данных препаратов Vidal
-- Создано: 2025-12-12
-- Источник данных: vidal_full_dataset.json

-- Основная таблица препаратов
CREATE TABLE IF NOT EXISTS drugs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    category TEXT,
    url TEXT,
    title TEXT,
    description TEXT,
    release_form TEXT,
    composition TEXT,
    pharmacological_action TEXT,
    prescription_status TEXT,
    registration_number TEXT,
    registration_date TEXT,
    registration_status TEXT,
    previous_registration TEXT,
    therapeutic_class TEXT,
    atc_code TEXT,
    clinic_pharm_group TEXT,
    pharm_ther_group TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Индексы для быстрого поиска
CREATE INDEX IF NOT EXISTS idx_drugs_name ON drugs(name);
CREATE INDEX IF NOT EXISTS idx_drugs_slug ON drugs(slug);
CREATE INDEX IF NOT EXISTS idx_drugs_category ON drugs(category);
CREATE INDEX IF NOT EXISTS idx_drugs_therapeutic_class ON drugs(therapeutic_class);
CREATE INDEX IF NOT EXISTS idx_drugs_atc_code ON drugs(atc_code);
CREATE INDEX IF NOT EXISTS idx_drugs_clinic_pharm_group ON drugs(clinic_pharm_group);
CREATE INDEX IF NOT EXISTS idx_drugs_pharm_ther_group ON drugs(pharm_ther_group);

-- Таблица показаний к применению
CREATE TABLE IF NOT EXISTS indications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    indication_text TEXT UNIQUE NOT NULL
);

-- Связь препаратов и показаний (many-to-many)
CREATE TABLE IF NOT EXISTS drug_indications (
    drug_id INTEGER NOT NULL,
    indication_id INTEGER NOT NULL,
    PRIMARY KEY (drug_id, indication_id),
    FOREIGN KEY (drug_id) REFERENCES drugs(id) ON DELETE CASCADE,
    FOREIGN KEY (indication_id) REFERENCES indications(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_drug_indications_drug ON drug_indications(drug_id);
CREATE INDEX IF NOT EXISTS idx_drug_indications_indication ON drug_indications(indication_id);

-- Таблица активных веществ
CREATE TABLE IF NOT EXISTS active_substances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    substance_name TEXT UNIQUE NOT NULL
);

-- Связь препаратов и активных веществ (many-to-many)
CREATE TABLE IF NOT EXISTS drug_active_substances (
    drug_id INTEGER NOT NULL,
    substance_id INTEGER NOT NULL,
    PRIMARY KEY (drug_id, substance_id),
    FOREIGN KEY (drug_id) REFERENCES drugs(id) ON DELETE CASCADE,
    FOREIGN KEY (substance_id) REFERENCES active_substances(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_drug_substances_drug ON drug_active_substances(drug_id);
CREATE INDEX IF NOT EXISTS idx_drug_substances_substance ON drug_active_substances(substance_id);

-- Таблица форм дозировки
CREATE TABLE IF NOT EXISTS dosage_forms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    form_text TEXT UNIQUE NOT NULL
);

-- Связь препаратов и форм дозировки (many-to-many)
CREATE TABLE IF NOT EXISTS drug_dosage_forms (
    drug_id INTEGER NOT NULL,
    form_id INTEGER NOT NULL,
    PRIMARY KEY (drug_id, form_id),
    FOREIGN KEY (drug_id) REFERENCES drugs(id) ON DELETE CASCADE,
    FOREIGN KEY (form_id) REFERENCES dosage_forms(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_drug_forms_drug ON drug_dosage_forms(drug_id);
CREATE INDEX IF NOT EXISTS idx_drug_forms_form ON drug_dosage_forms(form_id);

-- Таблица аналогов препаратов
CREATE TABLE IF NOT EXISTS analogs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_id INTEGER NOT NULL,
    analog_name TEXT NOT NULL,
    FOREIGN KEY (drug_id) REFERENCES drugs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_analogs_drug ON analogs(drug_id);

-- Таблица флагов препаратов
CREATE TABLE IF NOT EXISTS drug_flags (
    drug_id INTEGER PRIMARY KEY,
    pregnancy TEXT,           -- Применение при беременности
    lactation TEXT,           -- Применение при лактации
    liver TEXT,               -- Применение при заболеваниях печени
    kidney TEXT,              -- Применение при заболеваниях почек
    children TEXT,            -- Применение у детей
    elderly TEXT,             -- Применение у пожилых
    alcohol TEXT,             -- Взаимодействие с алкоголем
    driving TEXT,             -- Влияние на управление транспортом
    storage TEXT,             -- Условия хранения
    FOREIGN KEY (drug_id) REFERENCES drugs(id) ON DELETE CASCADE
);

-- Full-text search для быстрого поиска по названиям и описаниям
CREATE VIRTUAL TABLE IF NOT EXISTS drugs_fts USING fts5(
    name,
    title,
    description,
    content=drugs,
    content_rowid=id
);

-- Триггеры для синхронизации FTS
CREATE TRIGGER IF NOT EXISTS drugs_fts_insert AFTER INSERT ON drugs BEGIN
    INSERT INTO drugs_fts(rowid, name, title, description)
    VALUES (new.id, new.name, new.title, new.description);
END;

CREATE TRIGGER IF NOT EXISTS drugs_fts_delete AFTER DELETE ON drugs BEGIN
    DELETE FROM drugs_fts WHERE rowid = old.id;
END;

CREATE TRIGGER IF NOT EXISTS drugs_fts_update AFTER UPDATE ON drugs BEGIN
    UPDATE drugs_fts SET
        name = new.name,
        title = new.title,
        description = new.description
    WHERE rowid = new.id;
END;

-- Представления для удобных запросов

-- Полная информация о препарате с флагами
CREATE VIEW IF NOT EXISTS v_drugs_full AS
SELECT
    d.*,
    df.pregnancy,
    df.lactation,
    df.liver,
    df.kidney,
    df.children,
    df.elderly,
    df.alcohol,
    df.driving,
    df.storage
FROM drugs d
LEFT JOIN drug_flags df ON d.id = df.drug_id;

-- Препараты с их активными веществами
CREATE VIEW IF NOT EXISTS v_drugs_with_substances AS
SELECT
    d.id,
    d.name,
    d.slug,
    GROUP_CONCAT(asub.substance_name, '; ') as active_substances
FROM drugs d
LEFT JOIN drug_active_substances das ON d.id = das.drug_id
LEFT JOIN active_substances asub ON das.substance_id = asub.id
GROUP BY d.id, d.name, d.slug;

-- Препараты с их показаниями
CREATE VIEW IF NOT EXISTS v_drugs_with_indications AS
SELECT
    d.id,
    d.name,
    d.slug,
    GROUP_CONCAT(ind.indication_text, ' | ') as indications
FROM drugs d
LEFT JOIN drug_indications di ON d.id = di.drug_id
LEFT JOIN indications ind ON di.indication_id = ind.id
GROUP BY d.id, d.name, d.slug;

-- Товары eapteka.ru (независимая таблица)
CREATE TABLE IF NOT EXISTS eapteka_products (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    eapteka_id INTEGER UNIQUE NOT NULL,
    name TEXT NOT NULL,
    price REAL,
    discount_price REAL,
    in_stock INTEGER DEFAULT 0,
    stock_quantity INTEGER,
    shelf_life TEXT,
    category TEXT,
    prescription_type TEXT,
    brand TEXT,
    manufacturer TEXT,
    country TEXT,
    eapteka_url TEXT,
    scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_eapteka_products_name ON eapteka_products(name);
CREATE INDEX IF NOT EXISTS idx_eapteka_products_eapteka_id ON eapteka_products(eapteka_id);
CREATE INDEX IF NOT EXISTS idx_eapteka_products_prescription ON eapteka_products(prescription_type);

-- Связь Vidal drugs <-> eapteka products
CREATE TABLE IF NOT EXISTS drug_prices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_id INTEGER NOT NULL,
    eapteka_product_id INTEGER NOT NULL,
    match_score REAL DEFAULT 0,
    FOREIGN KEY (drug_id) REFERENCES drugs(id) ON DELETE CASCADE,
    FOREIGN KEY (eapteka_product_id) REFERENCES eapteka_products(id) ON DELETE CASCADE,
    UNIQUE(drug_id, eapteka_product_id)
);

CREATE INDEX IF NOT EXISTS idx_drug_prices_drug_id ON drug_prices(drug_id);
CREATE INDEX IF NOT EXISTS idx_drug_prices_eapteka ON drug_prices(eapteka_product_id);

-- Статистика по базе данных
CREATE VIEW IF NOT EXISTS v_database_stats AS
SELECT
    'Всего препаратов' as metric,
    COUNT(*) as count
FROM drugs
UNION ALL
SELECT
    'Уникальных активных веществ' as metric,
    COUNT(*) as count
FROM active_substances
UNION ALL
SELECT
    'Уникальных показаний' as metric,
    COUNT(*) as count
FROM indications
UNION ALL
SELECT
    'Препаратов с рецептом' as metric,
    COUNT(*) as count
FROM drugs
WHERE prescription_status LIKE '%рецепт%'
UNION ALL
SELECT
    'Препаратов с аналогами' as metric,
    COUNT(DISTINCT drug_id) as count
FROM analogs;
