import logging
from pathlib import Path
import shutil
import sqlite3
import pandas as pd
import geopandas as gpd

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    source_path = Path("data/routing_detailed_analysis.gpkg")
    dest_path = Path("data/routing_detailed_analysis_with_nuts.gpkg")
    unlo_path = Path("data/unlo-geocoded-v0.1.gpkg")
    nuts_path = Path("data/NUTS_RG_20M_2024_4326.gpkg")
    
    # Fail fast/early: Validate required input files exist
    if not source_path.exists():
        raise FileNotFoundError(f"Source routing geopackage not found: {source_path}")
    if not unlo_path.exists():
        raise FileNotFoundError(f"UNLO geocoded geopackage not found: {unlo_path}")
    if not nuts_path.exists():
        raise FileNotFoundError(f"NUTS boundaries geopackage not found: {nuts_path}")
    
    # 1. Create a derived version of the routing geopackage (always copy/overwrite to ensure clean start)
    logger.info(f"Copying {source_path} to {dest_path}...")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, dest_path)
    logger.info("Copy complete.")
        
    logger.info("Loading UNLO geocoded points...")
    # Read the geocoded layer in the UNLO GPKG
    unlo_layer = "arcgis-results-f53dcea1-c179-4d9c-93b3-b0f3d1aaa3eb-merged-unlo"
    unlo_gdf = gpd.read_file(unlo_path, layer=unlo_layer)
    
    # Construct the unique unlo_id
    unlo_gdf['unlo_id'] = unlo_gdf['country_code'] + unlo_gdf['location_code']
    # Keep only necessary columns
    unlo_gdf = unlo_gdf[['unlo_id', 'geometry']].dropna(subset=['unlo_id'])
    
    logger.info("Loading NUTS regions...")
    nuts_gdf = gpd.read_file(nuts_path)
    # Filter for NUTS 3 level
    nuts3_gdf = nuts_gdf[nuts_gdf['LEVL_CODE'] == 3][['NUTS_ID', 'geometry']]
    
    logger.info("Performing spatial join (UNLO points to NUTS 3 polygons)...")
    # Spatial join points within polygons
    # Both are EPSG:4326, so no projection is needed
    joined = gpd.sjoin(unlo_gdf, nuts3_gdf, how='left', predicate='intersects')
    
    # Drop duplicates if any UNLO point maps to multiple regions due to boundary overlap
    mapping = joined[['unlo_id', 'NUTS_ID']].rename(columns={'NUTS_ID': 'nuts3_id'}).drop_duplicates(subset=['unlo_id'])
    # Drop rows where nuts3_id is null
    mapping = mapping.dropna(subset=['nuts3_id'])
    
    logger.info(f"Mapped {len(mapping)} UNLO codes to NUTS 3 regions.")
    
    # Database connection to the new derived GPKG
    logger.info(f"Connecting to database {dest_path}...")
    conn = sqlite3.connect(dest_path)
    cursor = conn.cursor()
    
    # Create temporary mapping table
    logger.info("Creating temporary mapping table...")
    cursor.execute("DROP TABLE IF EXISTS unlo_nuts_mapping")
    cursor.execute("""
        CREATE TABLE unlo_nuts_mapping (
            unlo_id TEXT PRIMARY KEY,
            nuts3_id TEXT
        )
    """)
    
    # Insert mapping data
    mapping.to_sql('unlo_nuts_mapping', conn, if_exists='append', index=False)
    
    # Create index to make update queries fast
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_unlo_nuts_mapping_unlo_id ON unlo_nuts_mapping(unlo_id)")
    
    # Check if the columns already exist in assigned_trips
    cursor.execute("PRAGMA table_info(assigned_trips)")
    columns = [row[1] for row in cursor.fetchall()]
    
    if 'nuts3_herkomst' not in columns:
        logger.info("Adding column nuts3_herkomst...")
        cursor.execute("ALTER TABLE assigned_trips ADD COLUMN nuts3_herkomst TEXT")
        
    if 'nuts3_bestemming' not in columns:
        logger.info("Adding column nuts3_bestemming...")
        cursor.execute("ALTER TABLE assigned_trips ADD COLUMN nuts3_bestemming TEXT")
        
    # Temporarily drop triggers that require SpatiaLite (ST_IsEmpty) on UPDATE
    logger.info("Temporarily dropping geometry validation update triggers...")
    cursor.execute("DROP TRIGGER IF EXISTS rtree_assigned_trips_geom_update4")
    cursor.execute("DROP TRIGGER IF EXISTS rtree_assigned_trips_geom_update5")

    # Update table
    logger.info("Updating assigned_trips table (mapping origin/herkomst NUTS 3)...")
    cursor.execute("""
        UPDATE assigned_trips
        SET nuts3_herkomst = (
            SELECT nuts3_id FROM unlo_nuts_mapping WHERE unlo_id = assigned_trips.unlo_herkomst
        )
    """)
    
    logger.info("Updating assigned_trips table (mapping destination/bestemming NUTS 3)...")
    cursor.execute("""
        UPDATE assigned_trips
        SET nuts3_bestemming = (
            SELECT nuts3_id FROM unlo_nuts_mapping WHERE unlo_id = assigned_trips.unlo_bestemming
        )
    """)
    
    # Recreate the dropped triggers
    logger.info("Recreating geometry validation update triggers...")
    cursor.execute("""
        CREATE TRIGGER "rtree_assigned_trips_geom_update4" AFTER UPDATE ON "assigned_trips"
        WHEN OLD."fid" != NEW."fid" AND (NEW."geom" ISNULL OR ST_IsEmpty(NEW."geom"))
        BEGIN
            DELETE FROM "rtree_assigned_trips_geom" WHERE id IN (OLD."fid", NEW."fid");
        END
    """)
    cursor.execute("""
        CREATE TRIGGER "rtree_assigned_trips_geom_update5" AFTER UPDATE ON "assigned_trips"
        WHEN OLD."fid" != NEW."fid" AND (NEW."geom" NOTNULL AND NOT ST_IsEmpty(NEW."geom"))
        BEGIN
            DELETE FROM "rtree_assigned_trips_geom" WHERE id = OLD."fid";
            INSERT OR REPLACE INTO "rtree_assigned_trips_geom" VALUES (
                NEW."fid", ST_MinX(NEW."geom"), ST_MaxX(NEW."geom"), ST_MinY(NEW."geom"), ST_MaxY(NEW."geom")
            );
        END
    """)
    
    logger.info("Dropping temporary mapping table...")
    cursor.execute("DROP TABLE IF EXISTS unlo_nuts_mapping")
    
    conn.commit()
    conn.close()
    logger.info("Successfully connected assigned trips with NUTS 3 regions!")

if __name__ == "__main__":
    main()
