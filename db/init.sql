CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS pgrouting;

-- Core segmented road/path network (15-30 m segments preserving original osm_way_id)
CREATE TABLE IF NOT EXISTS edges (
    id              BIGSERIAL PRIMARY KEY,
    osm_way_id      BIGINT,
    seq_idx         INTEGER NOT NULL DEFAULT 0,
    name            TEXT,
    highway         TEXT NOT NULL,
    source          BIGINT NOT NULL,
    target          BIGINT NOT NULL,
    length_m        DOUBLE PRECISION NOT NULL CHECK (length_m > 0),
    lanes           SMALLINT,
    width_m         DOUBLE PRECISION,
    maxspeed_kmh    DOUBLE PRECISION,
    sidewalk        TEXT,
    cycleway        TEXT,
    -- Mode traversal flags (1 = allowed forward, -1 = blocked)
    allow_ped       BOOLEAN NOT NULL DEFAULT TRUE,
    allow_bike_fwd  BOOLEAN NOT NULL DEFAULT TRUE,
    allow_bike_rev  BOOLEAN NOT NULL DEFAULT TRUE,
    allow_car_fwd   BOOLEAN NOT NULL DEFAULT FALSE,
    allow_car_rev   BOOLEAN NOT NULL DEFAULT FALSE,
    allow_2w_fwd    BOOLEAN NOT NULL DEFAULT FALSE,
    allow_2w_rev    BOOLEAN NOT NULL DEFAULT FALSE,
    -- Base travel speeds (m/s)
    speed_ped_mps   DOUBLE PRECISION NOT NULL DEFAULT 1.35,
    speed_bike_mps  DOUBLE PRECISION NOT NULL DEFAULT 4.2,
    speed_car_mps   DOUBLE PRECISION NOT NULL DEFAULT 8.3,
    speed_2w_mps    DOUBLE PRECISION NOT NULL DEFAULT 7.5,
    -- Normalized environmental/traffic scores in [0, 1]
    heat_score      REAL NOT NULL DEFAULT 0.5 CHECK (heat_score BETWEEN 0 AND 1),
    traffic_ped     REAL NOT NULL DEFAULT 0.3 CHECK (traffic_ped BETWEEN 0 AND 1),
    traffic_bike    REAL NOT NULL DEFAULT 0.4 CHECK (traffic_bike BETWEEN 0 AND 1),
    traffic_motor   REAL NOT NULL DEFAULT 0.4 CHECK (traffic_motor BETWEEN 0 AND 1),
    geom            geometry(LineString, 4326) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edges_geom ON edges USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_edges_source ON edges (source);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges (target);
CREATE INDEX IF NOT EXISTS idx_edges_osm_way ON edges (osm_way_id, seq_idx);

-- Precomputed sun exposure per edge and solstice-symmetric month group (1..7)
-- slot_idx = half-hour index since local midnight (0..47), sun_exposure in 0..100 (0 = full shade, 100 = full sun)
CREATE TABLE IF NOT EXISTS edge_shade (
    edge_id         BIGINT NOT NULL REFERENCES edges (id) ON DELETE CASCADE,
    month_group     SMALLINT NOT NULL CHECK (month_group BETWEEN 1 AND 7),
    slot_idx        SMALLINT NOT NULL CHECK (slot_idx BETWEEN 0 AND 47),
    sun_exposure    SMALLINT NOT NULL CHECK (sun_exposure BETWEEN 0 AND 100),
    sun_left        SMALLINT CHECK (sun_left BETWEEN 0 AND 100),
    sun_right       SMALLINT CHECK (sun_right BETWEEN 0 AND 100),
    PRIMARY KEY (edge_id, month_group, slot_idx)
);

CREATE INDEX IF NOT EXISTS idx_edge_shade_lookup ON edge_shade (month_group, slot_idx, edge_id);

-- Turn restrictions in pgRouting pgr_trsp (3.4+) format: ordered edge IDs + penalty cost
CREATE TABLE IF NOT EXISTS turn_restrictions (
    id              BIGSERIAL PRIMARY KEY,
    mode_scope      TEXT NOT NULL DEFAULT 'motor' CHECK (mode_scope IN ('motor', 'bike', 'all')),
    path            BIGINT[] NOT NULL,
    cost            DOUBLE PRECISION NOT NULL DEFAULT 1000000000,
    note            TEXT
);

-- Field traffic counts (and future user observations)
CREATE TABLE IF NOT EXISTS traffic_observations (
    id              BIGSERIAL PRIMARY KEY,
    edge_id         BIGINT REFERENCES edges (id) ON DELETE SET NULL,
    observed_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    hour_local      SMALLINT CHECK (hour_local BETWEEN 0 AND 23),
    vehicle_count   INTEGER CHECK (vehicle_count >= 0),
    ped_count       INTEGER CHECK (ped_count >= 0),
    notes           TEXT
);

-- Optional aggregated afternoon LST anomaly / heat overlay grid
CREATE TABLE IF NOT EXISTS heat_grid (
    id              BIGSERIAL PRIMARY KEY,
    season          TEXT NOT NULL,
    heat_score      REAL NOT NULL CHECK (heat_score BETWEEN 0 AND 1),
    source          TEXT NOT NULL DEFAULT 'ecostress',
    geom            geometry(Polygon, 4326) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_heat_grid_geom ON heat_grid USING GIST (geom);
