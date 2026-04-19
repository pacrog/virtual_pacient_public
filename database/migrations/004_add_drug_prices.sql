-- Migration 004: Add eapteka_products table + drug_prices linking table
-- Date: 2026-03-10

-- Nezavisimaya tablica tovarov eapteka.ru
CREATE TABLE IF NOT EXISTS eapteka_products (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    eapteka_id INTEGER UNIQUE NOT NULL,     -- product ID on eapteka.ru
    name TEXT NOT NULL,                      -- full product name
    price REAL,                              -- regular price in rubles
    discount_price REAL,                     -- discounted price
    in_stock INTEGER DEFAULT 0,              -- 1 = in stock, 0 = out of stock
    stock_quantity INTEGER,                  -- units available (NULL if unknown)
    shelf_life TEXT,                         -- shelf life string
    category TEXT,                           -- product category from eapteka
    prescription_type TEXT,                  -- "no_recipe" / "recipe" / NULL
    brand TEXT,                              -- brand name
    manufacturer TEXT,                       -- manufacturer
    country TEXT,                            -- country of origin
    eapteka_url TEXT,                        -- full URL
    scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_eapteka_products_name ON eapteka_products(name);
CREATE INDEX IF NOT EXISTS idx_eapteka_products_eapteka_id ON eapteka_products(eapteka_id);
CREATE INDEX IF NOT EXISTS idx_eapteka_products_prescription ON eapteka_products(prescription_type);

-- Svyaz mezhdu Vidal drugs i eapteka products (zapolnyaetsya otdelnym skriptom)
CREATE TABLE IF NOT EXISTS drug_prices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_id INTEGER NOT NULL,
    eapteka_product_id INTEGER NOT NULL,
    match_score REAL DEFAULT 0,              -- kachestvo sopostavleniya (0-1)
    FOREIGN KEY (drug_id) REFERENCES drugs(id) ON DELETE CASCADE,
    FOREIGN KEY (eapteka_product_id) REFERENCES eapteka_products(id) ON DELETE CASCADE,
    UNIQUE(drug_id, eapteka_product_id)
);

CREATE INDEX IF NOT EXISTS idx_drug_prices_drug_id ON drug_prices(drug_id);
CREATE INDEX IF NOT EXISTS idx_drug_prices_eapteka ON drug_prices(eapteka_product_id);
