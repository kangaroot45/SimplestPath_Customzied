#!/usr/bin/env python3
"""
Backfill missing directional_affinity and angular_confusion values 
for test results using stored path_nodes and path_edges
"""

import psycopg2
import json
import os
from router import Router
from tqdm import tqdm

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

def calculate_metrics_from_path(router, path_nodes):
    """Calculate directional affinity and angular confusion from a node path"""
    if len(path_nodes) < 2:
        return 0.0, 0.0
    
    directional_affinity = 0.0
    angular_confusion = 0.0
    
    # Store edges for transition analysis
    edges_in_path = []
    
    # Find edges between consecutive nodes
    for i in range(len(path_nodes) - 1):
        current_node = path_nodes[i]
        next_node = path_nodes[i + 1]
        
        # Find edge between nodes
        edge = None
        for neighbor_id, e in router.graph.get_neighbors(current_node):
            if neighbor_id == next_node:
                edge = e
                break
        
        if edge:
            edges_in_path.append(edge)
    
    # Calculate cumulative directional affinity and angular confusion
    for i in range(1, len(edges_in_path)):
        prev_edge = edges_in_path[i-1]
        curr_edge = edges_in_path[i]
        via_node = path_nodes[i]  # The connecting node
        
        # Get pre-calculated directional affinity
        dir_aff = router.graph.get_directional_affinity(via_node, prev_edge.id, curr_edge.id)
        if dir_aff is not None:
            directional_affinity += dir_aff
        
        # Get pre-calculated angular confusion
        ang_conf = router.graph.get_angular_confusion(via_node, prev_edge.id, curr_edge.id)
        if ang_conf is not None:
            angular_confusion += ang_conf
    
    return directional_affinity, angular_confusion

def backfill_test_run_metrics(test_run_id):
    """Backfill metrics for a specific test run"""
    print(f"🔧 Backfilling metrics for test run: {test_run_id}")
    
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        # Get all test results for this run 
        cur.execute("""
            SELECT id, algorithm, start_node, end_node, path_nodes, path_edges,
                   directional_affinity, angular_confusion, geometric_cost, intersections_count, runtime_ms
            FROM test_results 
            WHERE test_run_id = %s 
            AND path_nodes IS NOT NULL
            ORDER BY start_node, end_node, algorithm
        """, (test_run_id,))
        
        results = cur.fetchall()
        print(f"📊 Found {len(results)} records to process")
        
        if not results:
            print("✅ No records to process")
            return
        
        # Create router with the specific test parameters
        print("🚀 Loading router with test parameters (C=1.0, a=1.0, b=1.0, κ=0.8, α=1.6, β=1.6)...")
        router = Router(
            kappa=0.8,
            alpha=1.6, 
            beta=1.6,
            C=1.0,
            a=1.0,
            b=1.0,
            verbose=False
        )
        
        # Group results by route pair (start_node, end_node)
        route_groups = {}
        for row in results:
            result_id, algorithm, start_node, end_node, path_nodes_json, path_edges_json, dir_aff, ang_conf, geo_cost, intersections, runtime = row
            key = (start_node, end_node)
            if key not in route_groups:
                route_groups[key] = {}
            route_groups[key][algorithm] = {
                'id': result_id,
                'path_nodes': path_nodes_json,
                'dir_aff': dir_aff,
                'ang_conf': ang_conf,
                'geo_cost': geo_cost,
                'intersections': intersections,
                'runtime': runtime
            }
        
        print(f"📊 Processing {len(route_groups)} route pairs...")
        
        # Process each route group
        updates = []
        for (start_node, end_node), algorithms in tqdm(route_groups.items(), desc="Processing route pairs"):
            # Calculate metrics for each algorithm if missing
            dijkstra_data = algorithms.get('dijkstra', {})
            
            for algorithm, data in algorithms.items():
                result_id = data['id']
                path_nodes_json = data['path_nodes']
                current_dir_aff = data['dir_aff']
                current_ang_conf = data['ang_conf']
                
                # Calculate directional affinity and angular confusion if missing
                if (current_dir_aff == 0 or current_ang_conf == 0) and path_nodes_json:
                    try:
                        # Handle path nodes (could be JSON string or already parsed list)
                        if isinstance(path_nodes_json, str):
                            path_nodes = json.loads(path_nodes_json)
                        else:
                            path_nodes = path_nodes_json
                        
                        if isinstance(path_nodes, list) and len(path_nodes) > 1:
                            # Calculate metrics from the path
                            dir_aff, ang_conf = calculate_metrics_from_path(router, path_nodes)
                            data['dir_aff'] = dir_aff
                            data['ang_conf'] = ang_conf
                    except (json.JSONDecodeError, TypeError) as e:
                        print(f"⚠️  Error parsing path_nodes for result {result_id}: {e}")
                        continue
                
                # Calculate cognitive score: intersections_count - directional_affinity + angular_confusion
                cognitive_score = data['intersections'] - data['dir_aff'] + data['ang_conf']
                
                # Calculate relative values compared to Dijkstra (if Dijkstra data exists)
                if dijkstra_data and algorithm != 'dijkstra':
                    rel_geo_cost = data['geo_cost'] / dijkstra_data['geo_cost'] if dijkstra_data.get('geo_cost', 0) > 0 else 1.0
                    rel_intersections = data['intersections'] / dijkstra_data['intersections'] if dijkstra_data.get('intersections', 0) > 0 else 1.0
                    rel_dir_aff = data['dir_aff'] / dijkstra_data['dir_aff'] if dijkstra_data.get('dir_aff', 0) > 0 else 1.0
                    rel_ang_conf = data['ang_conf'] / dijkstra_data['ang_conf'] if dijkstra_data.get('ang_conf', 0) > 0 else 1.0
                    rel_runtime = data['runtime'] / dijkstra_data['runtime'] if dijkstra_data.get('runtime', 0) > 0 else 1.0
                    dijkstra_cognitive = dijkstra_data['intersections'] - dijkstra_data.get('dir_aff', 0) + dijkstra_data.get('ang_conf', 0)
                    rel_cognitive = cognitive_score / dijkstra_cognitive if dijkstra_cognitive > 0 else 1.0
                else:
                    # For Dijkstra or when no Dijkstra baseline, relative values are 1.0
                    rel_geo_cost = rel_intersections = rel_dir_aff = rel_ang_conf = rel_runtime = rel_cognitive = 1.0
                
                # Add to updates
                updates.append((
                    data['dir_aff'], data['ang_conf'], cognitive_score,
                    rel_geo_cost, rel_intersections, rel_dir_aff, rel_ang_conf, rel_runtime, rel_cognitive,
                    result_id
                ))
        
        print(f"📝 Updating {len(updates)} records with calculated metrics and relative values...")
        
        # Check if cognitive_score column exists, if not create it
        cur.execute("""
            SELECT column_name FROM information_schema.columns 
            WHERE table_name='test_results' AND column_name='cognitive_score'
        """)
        if not cur.fetchone():
            print("📝 Adding cognitive_score column...")
            cur.execute("ALTER TABLE test_results ADD COLUMN cognitive_score DOUBLE PRECISION DEFAULT 0")
        
        # Check for relative value columns and add them if missing
        relative_columns = [
            'relative_geometric_cost', 'relative_intersections_count', 'relative_directional_affinity',
            'relative_angular_confusion', 'relative_runtime_ms', 'relative_cognitive_score'
        ]
        
        for col in relative_columns:
            cur.execute("""
                SELECT column_name FROM information_schema.columns 
                WHERE table_name='test_results' AND column_name=%s
            """, (col,))
            if not cur.fetchone():
                print(f"📝 Adding {col} column...")
                cur.execute(f"ALTER TABLE test_results ADD COLUMN {col} DOUBLE PRECISION DEFAULT 1.0")
        
        # Batch update the records
        if updates:
            cur.executemany("""
                UPDATE test_results 
                SET directional_affinity = %s, angular_confusion = %s, cognitive_score = %s,
                    relative_geometric_cost = %s, relative_intersections_count = %s,
                    relative_directional_affinity = %s, relative_angular_confusion = %s,
                    relative_runtime_ms = %s, relative_cognitive_score = %s
                WHERE id = %s
            """, updates)
            
            conn.commit()
            print(f"✅ Successfully updated {len(updates)} records")
        else:
            print("⚠️  No valid metrics could be calculated")
            
    except Exception as e:
        print(f"❌ Error during backfill: {e}")
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()

def verify_backfill(test_run_id):
    """Verify the backfill results"""
    print(f"\n🔍 Verifying backfill for test run: {test_run_id}")
    
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        # Check updated metrics
        cur.execute("""
            SELECT algorithm, 
                   COUNT(*) as total,
                   COUNT(CASE WHEN directional_affinity > 0 THEN 1 END) as dir_aff_nonzero,
                   COUNT(CASE WHEN angular_confusion > 0 THEN 1 END) as ang_conf_nonzero,
                   ROUND(AVG(directional_affinity)::NUMERIC, 4) as avg_dir_aff,
                   ROUND(AVG(angular_confusion)::NUMERIC, 4) as avg_ang_conf,
                   ROUND(AVG(cognitive_score)::NUMERIC, 4) as avg_cognitive,
                   ROUND(AVG(relative_geometric_cost)::NUMERIC, 4) as avg_rel_geo_cost,
                   ROUND(AVG(relative_cognitive_score)::NUMERIC, 4) as avg_rel_cognitive
            FROM test_results 
            WHERE test_run_id = %s
            GROUP BY algorithm
            ORDER BY algorithm
        """, (test_run_id,))
        
        results = cur.fetchall()
        
        print("\n📊 Backfill Verification Results:")
        print(f"{'Algorithm':<18} {'Total':<8} {'Dir.Aff>0':<10} {'Ang.Conf>0':<11} {'Avg Dir.Aff':<12} {'Avg Ang.Conf':<12} {'Avg Cognitive':<13} {'Rel.GeoCost':<12} {'Rel.Cognitive':<13}")
        print("-" * 140)
        
        for row in results:
            algorithm, total, dir_nonzero, ang_nonzero, avg_dir, avg_ang, avg_cog, avg_rel_geo, avg_rel_cog = row
            print(f"{algorithm:<18} {total:<8} {dir_nonzero:<10} {ang_nonzero:<11} {avg_dir:<12} {avg_ang:<12} {avg_cog:<13} {avg_rel_geo:<12} {avg_rel_cog:<13}")
        
        # Show sample relative values for non-Dijkstra algorithms
        print("\n📊 Sample Relative Values (compared to Dijkstra):")
        cur.execute("""
            SELECT algorithm, start_node, end_node,
                   relative_geometric_cost, relative_intersections_count, 
                   relative_directional_affinity, relative_angular_confusion,
                   relative_runtime_ms, relative_cognitive_score
            FROM test_results 
            WHERE test_run_id = %s 
            AND algorithm != 'dijkstra'
            AND relative_geometric_cost IS NOT NULL
            ORDER BY algorithm, start_node, end_node
            LIMIT 5
        """, (test_run_id,))
        
        rel_results = cur.fetchall()
        
        if rel_results:
            print(f"{'Algorithm':<18} {'Route':<15} {'Rel.Geo':<8} {'Rel.Int':<8} {'Rel.Dir':<8} {'Rel.Ang':<8} {'Rel.Time':<9} {'Rel.Cog':<8}")
            print("-" * 95)
            
            for row in rel_results:
                algorithm, start, end, rel_geo, rel_int, rel_dir, rel_ang, rel_time, rel_cog = row
                route = f"{start}->{end}"
                print(f"{algorithm:<18} {route:<15} {rel_geo:<8.3f} {rel_int:<8.3f} {rel_dir:<8.3f} {rel_ang:<8.3f} {rel_time:<9.3f} {rel_cog:<8.3f}")
            
    except Exception as e:
        print(f"❌ Error during verification: {e}")
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    test_run_id = 'c20c0ace-597a-4442-9866-ecfc57f7f5db'
    
    print("🔧 Backfilling Directional Affinity and Angular Confusion")
    print("📝 Using test parameters: C=1.0, a=1.0, b=1.0, κ=0.8, α=1.6, β=1.6")
    print("=" * 60)
    
    # Backfill the metrics
    backfill_test_run_metrics(test_run_id)
    
    # Verify the results
    verify_backfill(test_run_id)
    
    print("\n🎉 Backfill process completed!")