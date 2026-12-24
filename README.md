# ShadeRoute Pilot (Shaded, Low-Heat, Low-Traffic Routing)

Open-data pilot for **pedestrians, cyclists, enclosed cars, and motorized two-wheelers** using PostgreSQL/PostGIS + pgRouting, FastAPI, React + MapLibre GL JS (PWA), and precomputed solstice-symmetric shadows.

## Quick Start (Sample Neighborhood)

1. Copy `.env.example` to `.env` and adjust if needed.
2. Start Postgres/pgRouting, FastAPI, and the PWA:
   ```powershell
   docker compose up --build -d
   ```
3. Seed the synthetic sample grid (600 m × 600 m with buildings, tree avenue, exposed arterial, one-way, turn restriction, and full daylight shade slots):
   ```powershell
   pip install -r pipeline/requirements.txt
   python pipeline/seed_sample.py --database-url postgresql://postgres:postgres@localhost:5432/route_planner
   ```
   *(Or load without local Python installs by running inside a one-off Python container on the Compose network.)*
4. Open `http://localhost:5173`. Click two points on the map (or leave defaults) to compare **Fastest** vs **Most Comfortable**, toggle the shade overlay, switch modes, and scrub the departure time.

## Run Checks Locally (no Docker needed)

```powershell
python -m unittest discover -s api -v
python -m unittest discover -s pipeline -v
cd web; npm install; npm run build
```

## Real Pilot Data Pipeline (Phases 1–2)

1. **Phase 1 — Data audit** (run before committing to a pilot polygon):
   ```powershell
   python pipeline/audit_area.py --bbox min_lon,min_lat,max_lon,max_lat --out data/audit
   ```
   Reports OSM road classes, sidewalks, crossings, `oneway:bicycle`, turn restrictions, and whether the bbox sits inside Google Open Buildings 2.5D Global South coverage. Also verify CHMv2 tile capture dates from AWS S3 (`s3://dataforgood-fb-data/forests/v2/global/dinov3_global_chm_v2_ml3/`) and composite afternoon NASA ECOSTRESS LST passes.
2. **Segment OSM network**:
   ```powershell
   python pipeline/osm_to_edges.py --input data/audit/osm_raw.json --max-len 25 --out data/edges.geojson
   ```
3. **Score shade (DSM + building-masked CHMv2, or import precomputed `solweig` rasters)**:
   ```powershell
   python pipeline/score_shade.py --edges data/edges.geojson --dsm data/dsm.tif --chm data/chm_masked.tif --out data/edge_shade.csv
   ```
   Uses `pvlib` solar geometry with **7 solstice-symmetric month groups** (`Jan≈Nov`, `Feb≈Oct`, `Mar≈Sep`, `Apr≈Aug`, `May≈Jul`, `Jun`, `Dec`) for sun elevation ≥ 10° every 30 minutes. Pass `--shadow-raster` per slot if you generated shadows externally with `UMEP-dev/solweig`.

## Notes & Deferred Scope

- **Open-Meteo license:** free tier is non-commercial (CC BY 4.0). Set `WEATHER_ENABLED=false` or point `WEATHER_API_URL` at a paid/self-hosted endpoint for commercial use.
- **Google Maps Platform:** not used (Directions API terms prohibit rendering on non-Google maps and restrict caching to 30 days for lat/lng).
- **Deferred until after June 2027 Go decision:** GraphHopper migration, full UTCI/$T_{mrt}$ solver, turn-by-turn voice nav, user accounts/reports, water points, "best time to leave", and tree-planting dashboard.
