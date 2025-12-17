-- ============================================================================
-- simplest_custom Database Schema
-- PostgreSQL 14
-- UTF-8 safe for Korean text and emoji (full international support)
-- ============================================================================

-- ----------------------------------------------------------------------------
-- 1. Create Database (executed only when running outside docker-entrypoint)
-- ----------------------------------------------------------------------------
-- Note: If this file is placed in docker-entrypoint-initdb.d, Postgres will
--       automatically create the 'simplest_custom' database using POSTGRES_DB env var.
--       Otherwise, uncomment the following lines to create manually:
--
-- CREATE DATABASE simplest_custom
--   WITH ENCODING 'UTF8'
--        LC_COLLATE='ko_KR.utf8'
--        LC_CTYPE='ko_KR.utf8'
--        TEMPLATE=template0;
--
-- \connect simplest_custom;
-- ----------------------------------------------------------------------------

-- Safety: Drop old tables if reloaded manually
-- DROP TABLE IF EXISTS road_network CASCADE;

-- ----------------------------------------------------------------------------
-- 2. Enable Extensions
-- ----------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "postgis";
CREATE EXTENSION IF NOT EXISTS "hstore";
CREATE EXTENSION IF NOT EXISTS "pgrouting";

-- ----------------------------------------------------------------------------
-- 4. Helper Functions
-- ----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION update_timestamp()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ----------------------------------------------------------------------------
-- 5. Table: road_network (Routable Graph)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS road_network (
    id         SERIAL PRIMARY KEY,
    geom       GEOMETRY(LINESTRING, 4326), -- Keep LINESTRING for road segments
    length_m   DOUBLE PRECISION,
    highway    TEXT,
    lanes      INTEGER,
    width_m    DOUBLE PRECISION,
    source     INTEGER,
    target     INTEGER,
    is_oneway  BOOLEAN DEFAULT FALSE,
    cost       DOUBLE PRECISION,
    reverse_cost DOUBLE PRECISION DEFAULT -1,
    name       TEXT,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- ----------------------------------------------------------------------------
-- 6. Segment Angles Table (for road segment angle calculations)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS segment_angles (
    id                SERIAL PRIMARY KEY,
    node_id           INTEGER NOT NULL,
    segment_1_id      INTEGER NOT NULL REFERENCES road_network(id),
    segment_2_id      INTEGER NOT NULL REFERENCES road_network(id),
    angle_normalized  DOUBLE PRECISION NOT NULL CHECK (angle_normalized >= 0 AND angle_normalized <= 1),
    created_at        TIMESTAMP DEFAULT NOW(),
    updated_at        TIMESTAMP DEFAULT NOW(),
    UNIQUE(node_id, segment_1_id, segment_2_id)
);

-- ----------------------------------------------------------------------------
-- 7. Node Features Table (for precomputed intersection features)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS node_features (
    node_id           INTEGER PRIMARY KEY,
    geom              GEOMETRY(POINT, 4326),
    intersection_type TEXT,
    degree            INTEGER,
    avg_turn_angle    DOUBLE PRECISION,
    directional_affinity DOUBLE PRECISION,
    angular_confusion    DOUBLE PRECISION,
    landmark_visibility  DOUBLE PRECISION,
    created_at        TIMESTAMP DEFAULT NOW(),
    updated_at        TIMESTAMP DEFAULT NOW()
);

-- ----------------------------------------------------------------------------
-- 8. Triggers for segment_angles
-- ----------------------------------------------------------------------------
DROP TRIGGER IF EXISTS trg_segment_angles_update ON segment_angles;
CREATE TRIGGER trg_segment_angles_update
BEFORE UPDATE ON segment_angles
FOR EACH ROW EXECUTE FUNCTION update_timestamp();

-- ----------------------------------------------------------------------------
-- 9. Test Results Table (for routing algorithm performance tests)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS test_results (
    id                    SERIAL PRIMARY KEY,
    test_run_id           UUID DEFAULT gen_random_uuid(),
    start_node            INTEGER NOT NULL,
    end_node              INTEGER NOT NULL,
    algorithm             TEXT NOT NULL,
    success               BOOLEAN NOT NULL,
    path_nodes            JSONB,  -- Array of node IDs in the found path
    path_edges            JSONB,  -- Array of edge IDs in the found path
    geometric_cost        DOUBLE PRECISION,
    intersections_count   INTEGER,
    directional_affinity  DOUBLE PRECISION,
    angular_confusion     DOUBLE PRECISION,
    runtime_ms            DOUBLE PRECISION,
    test_parameters       JSONB,  -- Algorithm parameters used
    created_at            TIMESTAMP DEFAULT NOW()
);

-- ----------------------------------------------------------------------------
-- 10. Route Cache Table
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS route_cache (
    route_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    start_geom       GEOMETRY(POINT, 4326),
    end_geom         GEOMETRY(POINT, 4326),
    route_geom       GEOMETRY(LINESTRING, 4326), -- Keep LINESTRING for complete route
    edge_ids         INTEGER[],
    score           DOUBLE PRECISION,
    score_breakdown JSONB,
    landmarks       JSONB,
    instructions    JSONB,
    metrics         JSONB,
    created_at      TIMESTAMP DEFAULT NOW()
);

-- ----------------------------------------------------------------------------
-- 10. Triggers to update updated_at automatically
-- ----------------------------------------------------------------------------
DROP TRIGGER IF EXISTS trg_road_network_update ON road_network;
CREATE TRIGGER trg_road_network_update
BEFORE UPDATE ON road_network
FOR EACH ROW EXECUTE FUNCTION update_timestamp();

DROP TRIGGER IF EXISTS trg_node_features_update ON node_features;
CREATE TRIGGER trg_node_features_update
BEFORE UPDATE ON node_features
FOR EACH ROW EXECUTE FUNCTION update_timestamp();

-- ----------------------------------------------------------------------------
-- 11. Indexes (for performance)
-- ----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS test_results_run_id_idx ON test_results(test_run_id);
CREATE INDEX IF NOT EXISTS test_results_algorithm_idx ON test_results(algorithm);
CREATE INDEX IF NOT EXISTS test_results_nodes_idx ON test_results(start_node, end_node);
CREATE INDEX IF NOT EXISTS test_results_created_idx ON test_results(created_at);
CREATE INDEX IF NOT EXISTS road_network_geom_idx ON road_network USING GIST(geom);
CREATE INDEX IF NOT EXISTS road_network_source_idx ON road_network(source);
CREATE INDEX IF NOT EXISTS road_network_target_idx ON road_network(target);
CREATE INDEX IF NOT EXISTS road_network_osm_id_idx ON road_network(osm_id);
CREATE INDEX IF NOT EXISTS node_features_geom_idx ON node_features USING GIST(geom);
CREATE INDEX IF NOT EXISTS route_cache_start_geom_idx ON route_cache USING GIST(start_geom);
CREATE INDEX IF NOT EXISTS route_cache_end_geom_idx ON route_cache USING GIST(end_geom);
CREATE INDEX IF NOT EXISTS segment_angles_node_idx ON segment_angles(node_id);
CREATE INDEX IF NOT EXISTS segment_angles_segment1_idx ON segment_angles(segment_1_id);
CREATE INDEX IF NOT EXISTS segment_angles_segment2_idx ON segment_angles(segment_2_id);
