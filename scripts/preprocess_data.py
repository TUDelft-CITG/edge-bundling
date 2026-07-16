import os
import time
import logging
import sqlite3
import pandas as pd
import pyogrio

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("Starting pre-processing...")
    
    # Paths
    gpkg_routing_path = "data/routing_detailed_analysis_with_nuts.gpkg"
    gpkg_nuts_path = "data/NUTS_RG_20M_2024_4326.gpkg"
    
    out_edges_path = "data/network_edges.gpkg"
    out_nuts_path = "data/nuts3_boundaries.gpkg"
    out_mapping_path = "data/od_edge_mapping.csv.gz"
    
    # 1. Extract NUTS3 boundaries (filter LEVL_CODE == 3)
    t_start = time.time()
    logger.info("1. Extracting NUTS3 boundaries...")
    gdf_nuts3 = pyogrio.read_dataframe(gpkg_nuts_path, where="LEVL_CODE = 3")
    logger.info(f"Read {len(gdf_nuts3)} NUTS3 polygons in {time.time() - t_start:.2f}s.")
    
    t_write = time.time()
    pyogrio.write_dataframe(gdf_nuts3, out_nuts_path, layer="nuts3")
    logger.info(f"Saved to {out_nuts_path} in {time.time() - t_write:.2f}s. Size: {os.path.getsize(out_nuts_path)/1024/1024:.2f} MB")
    
    # 2. Extract unique network edges
    t_start = time.time()
    logger.info("2. Extracting unique network edges...")
    gdf_edges = pyogrio.read_dataframe(gpkg_routing_path, layer="assigned_trips", columns=["edge_id"])
    logger.info(f"Read {len(gdf_edges)} rows in {time.time() - t_start:.2f}s.")
    
    t_drop = time.time()
    gdf_edges_unique = gdf_edges.drop_duplicates(subset=["edge_id"])
    logger.info(f"Dropped duplicate edges in {time.time() - t_drop:.2f}s. Unique count: {len(gdf_edges_unique)}")
    
    t_write = time.time()
    pyogrio.write_dataframe(gdf_edges_unique, out_edges_path, layer="edges")
    logger.info(f"Saved to {out_edges_path} in {time.time() - t_write:.2f}s. Size: {os.path.getsize(out_edges_path)/1024/1024:.2f} MB")
    
    # 3. Extract OD-to-edge mapping
    t_start = time.time()
    logger.info("3. Querying OD-to-edge mapping...")
    conn = sqlite3.connect(gpkg_routing_path)
    df_mapping = pd.read_sql_query(
        "SELECT DISTINCT nuts3_herkomst, nuts3_bestemming, edge_id FROM assigned_trips WHERE nuts3_herkomst IS NOT NULL AND nuts3_bestemming IS NOT NULL",
        conn
    )
    logger.info(f"Query finished in {time.time() - t_start:.2f}s. Row count: {len(df_mapping)}")
    
    t_write = time.time()
    df_mapping.to_csv(out_mapping_path, index=False, compression="gzip")
    logger.info(f"Saved to {out_mapping_path} in {time.time() - t_write:.2f}s. Size: {os.path.getsize(out_mapping_path)/1024/1024:.2f} MB")
    
    conn.close()
    logger.info("Pre-processing complete! All cached assets successfully generated.")

if __name__ == "__main__":
    main()
