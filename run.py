#!/usr/bin/env python3
"""
Comprehensive testing script for router.py

Tests all four routing algorithms with configurable node pairs
and provides detailed performance comparison with optional database storage.
"""

import psycopg2
import random
import time
import json
import uuid
import argparse
import math
import numpy as np
from router import Router, RouteMetrics
from typing import List, Tuple, Dict, Any
from tqdm import tqdm
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import threading
from queue import Queue

# GPU imports (optional)
try:
    import cupy as cp
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
    if GPU_AVAILABLE:
        print(f"🚀 GPU acceleration available: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️  CUDA not available, using CPU fallback")
except ImportError:
    GPU_AVAILABLE = False
    print("⚠️  GPU libraries not found. Install cupy and pytorch for GPU acceleration:")
    print("   pip install cupy-cuda12x torch torchvision torchaudio")

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

def gpu_calculate_directional_affinity(angle_normalized_array: np.ndarray, kappa: float, alpha: float):
    """
    GPU-accelerated calculation of directional affinity using CuPy
    
    Args:
        angle_normalized_array: Array of normalized angles (-1 to 1)
        kappa: Directional deviation exponent
        alpha: Directional affinity decay rate
    
    Returns:
        np.ndarray: directional_affinity values
    """
    if not GPU_AVAILABLE or len(angle_normalized_array) < 1000:  # Use CPU for small batches
        # CPU fallback: directional_affinity = e^(-alpha * (1 - |angle_normalized|)^kappa)
        directional_affinity = np.exp(-alpha * np.power(1 - np.abs(angle_normalized_array), kappa))
        return directional_affinity
    
    try:
        # Transfer to GPU
        angle_gpu = cp.asarray(angle_normalized_array)
        
        # GPU calculation: directional_affinity = e^(-alpha * (1 - |angle_normalized|)^kappa)
        # Ensure (1 - |angle_normalized|) is non-negative to avoid complex numbers
        deviation_gpu = cp.maximum(0.0, 1 - cp.abs(angle_gpu))
        directional_affinity_gpu = cp.exp(-alpha * cp.power(deviation_gpu, kappa))
        
        # Transfer back to CPU
        directional_affinity = cp.asnumpy(directional_affinity_gpu)
        
        return directional_affinity
        
    except Exception as e:
        print(f"GPU calculation failed, falling back to CPU: {e}")
        # CPU fallback
        # Ensure (1 - |angle_normalized|) is non-negative to avoid complex numbers
        deviation = np.maximum(0.0, 1 - np.abs(angle_normalized_array))
        directional_affinity = np.exp(-alpha * np.power(deviation, kappa))
        return directional_affinity

def calculate_and_store_default_costs():
    """
    Calculate and store default algorithm costs for all transitions.
    
    Default algorithm uses:
    - Cost = 1.0 for straight (angle < 30°)
    - Cost = 4.0 for non-intersection (degree == 2)
    - Cost = 6.0 for T-junction (degree == 3)
    - Cost = 5.0 + degree for other junctions
    """
    print(f"📐 Calculating default algorithm costs...")
    
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        # Get all transitions with node degrees
        cur.execute("""
            SELECT sa.id, sa.node_id, sa.entering_id, sa.exiting_id, sa.angle_normalized,
                   nf.degree
            FROM segment_angles sa
            LEFT JOIN node_features nf ON sa.node_id = nf.node_id
            ORDER BY sa.id
        """)
        
        transitions = cur.fetchall()
        print(f"📊 Processing {len(transitions):,} transitions...")
        
        # Calculate default costs
        update_data = []
        for record_id, node_id, entering_id, exiting_id, angle_normalized, degree in tqdm(transitions, desc="Calculating default costs"):
            if angle_normalized is None:
                default_cost = 5.0  # Default if angle unknown
            else:
                # Convert normalized angle to radians (angle_normalized is in range -1 to 1)
                # We need the absolute turning angle for cost calculation
                actual_angle = abs(angle_normalized) * math.pi
                
                if degree is None:
                    degree = 4  # Default degree
                
                # Determine cost based on angle and node degree
                if actual_angle < math.pi / 6:  # < 30°, going straight
                    default_cost = 1.0
                elif degree == 2:  # Not at intersection
                    default_cost = 4.0
                elif degree == 3:  # T-junction
                    default_cost = 6.0
                else:  # Other junction
                    default_cost = 5.0 + degree
            
            update_data.append((float(default_cost), record_id))
        
        # Batch update
        print(f"💾 Updating {len(update_data):,} records with default costs...")
        from psycopg2.extras import execute_batch
        
        execute_batch(
            cur,
            "UPDATE segment_angles SET default_cost = %s WHERE id = %s",
            update_data,
            page_size=10000
        )
        
        conn.commit()
        print(f"✅ Default costs calculated and stored!")
        
    except Exception as e:
        conn.rollback()
        print(f"❌ Error calculating default costs: {e}")
        raise
    finally:
        cur.close()
        conn.close()

def update_segment_angles_with_parameters_gpu(kappa: float, alpha: float, beta: float, C: float, a: float, b: float):
    """
    GPU-accelerated pre-calculation and update of segment_angles table with cognitive metrics
    
    Calculates and stores:
    - directional_affinity: e^(-alpha * (1 - |angle_normalized|)^kappa)  
    - angular_confusion: sum(e^(-beta * |angle_j_k|^kappa)) for alternatives
    - cognitive_score: C - a*directional_affinity + b*angular_confusion
    
    Args:
        kappa: Directional deviation exponent
        alpha: Directional affinity decay rate 
        beta: Angular confusion decay rate
        C: Base transition cost
        a: Directional affinity weight
        b: Angular confusion weight
    """
    print(f"🚀 GPU Pre-calculating segment_angles: κ={kappa}, α={alpha}, β={beta}, C={C}, a={a}, b={b}")
    
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        # Get all segment angle data and node connectivity for angular confusion calculation
        print("📊 Loading directional transition data from database...")
        cur.execute("""
            SELECT id, node_id, entering_id, exiting_id, angle_normalized 
            FROM segment_angles 
            ORDER BY id
        """)
        segment_data = cur.fetchall()
        total_count = len(segment_data)
        
        if total_count == 0:
            print("⚠️  No segment_angles data found")
            return
        
        print(f"📊 Processing {total_count:,} segment angle records with cognitive calculations...")
        
        # Build node connectivity data for angular confusion calculation
        print("🔗 Building node connectivity data...")
        node_edges = {}  # node_id -> set of edge_ids
        transition_map = {}  # (node_id, entering_id, exiting_id) -> record_index
        
        for i, (record_id, node_id, entering_id, exiting_id, angle_normalized) in enumerate(segment_data):
            if node_id not in node_edges:
                node_edges[node_id] = set()
            node_edges[node_id].add(entering_id)
            node_edges[node_id].add(exiting_id)
            transition_map[(node_id, entering_id, exiting_id)] = i
        
        # Extract data for batch calculation with progress bar
        with tqdm(total=4, desc="🔄 Cognitive calculations", ncols=100, 
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:
            
            # Step 1: Data preparation
            pbar.set_description("📋 Preparing data")
            ids = [row[0] for row in segment_data]
            angle_normalized_array = np.array([row[4] for row in segment_data])  # angle_normalized is 5th column
            pbar.update(1)
            
            # Step 2: GPU calculation of directional affinity
            pbar.set_description("🚀 Directional affinity")
            start_time = time.time()
            directional_affinity = gpu_calculate_directional_affinity(angle_normalized_array, kappa, alpha)
            pbar.update(1)
            
            # Step 3: Calculate angular confusion for each transition
            pbar.set_description("🧭 Angular confusion")
            angular_confusion = np.zeros(total_count)
            
            for i, (record_id, node_id, entering_id, exiting_id, angle_normalized) in enumerate(segment_data):
                if node_id in node_edges:
                    confusion_sum = 0.0
                    alternative_count = 0
                    # Get angle_i_j for main transition
                    angle_i_j = angle_normalized
                    
                    # Sum over alternative edges (exclude entering and exiting)
                    for alt_edge_id in node_edges[node_id]:
                        if alt_edge_id != entering_id and alt_edge_id != exiting_id:
                            # Find angle_i_k for alternative transition
                            alt_transition = (node_id, entering_id, alt_edge_id)
                            if alt_transition in transition_map:
                                alt_index = transition_map[alt_transition]
                                angle_i_k = segment_data[alt_index][4]  # angle_normalized
                                
                                # Calculate angle_j_k using the user's formula
                                angle_diff = abs(angle_i_j - angle_i_k)
                                if angle_diff <= 1.0:
                                    angle_j_k_normalized = angle_diff
                                else:
                                    angle_j_k_normalized = 2.0 - angle_diff
                                
                                # Ensure we have a positive value and use math.pow for safety
                                angle_magnitude = abs(angle_j_k_normalized)
                                
                                # Debug: Check for invalid values
                                if angle_magnitude < 0 or not math.isfinite(angle_magnitude):
                                    print(f"⚠️ Invalid angle_magnitude: {angle_magnitude}")
                                    continue
                                
                                # Calculate the exponent safely
                                try:
                                    exponent = math.pow(angle_magnitude, kappa)
                                    if not math.isfinite(exponent) or isinstance(exponent, complex):
                                        print(f"⚠️ Invalid exponent: angle_magnitude={angle_magnitude}, kappa={kappa}, exponent={exponent}")
                                        continue
                                    
                                    # Sum of exponentials: sum(e^(-beta * |angle_j_k|^kappa))
                                    term = math.exp(-beta * exponent)
                                    if not math.isfinite(term) or isinstance(term, complex):
                                        print(f"⚠️ Invalid exponential term: {term}")
                                        continue
                                        
                                    confusion_sum += term
                                except (ValueError, TypeError, OverflowError) as e:
                                    print(f"⚠️ Math error in angular confusion: {e}")
                                    print(f"   angle_magnitude={angle_magnitude}, kappa={kappa}, beta={beta}")
                                    continue
                                alternative_count += 1
                    
                    # Use the sum directly (sum of exponentials, not exponential of sum)
                    if alternative_count > 0:
                        angular_confusion[i] = confusion_sum
                    else:
                        angular_confusion[i] = 0.0  # No alternatives = no confusion
                else:
                    angular_confusion[i] = 0.0  # Default: no confusion if node not found
            
            calc_time = time.time() - start_time
            pbar.update(1)
            
            # Step 4: Calculate cognitive scores and prepare data
            pbar.set_description("🧠 Cognitive scores")
            cognitive_score = C - a * directional_affinity + b * angular_confusion
            
            # Debug: Check for complex numbers
            has_complex_dir_aff = np.any(np.iscomplex(directional_affinity))
            has_complex_ang_conf = np.any(np.iscomplex(angular_confusion))
            has_complex_cog_score = np.any(np.iscomplex(cognitive_score))
            
            if has_complex_dir_aff:
                print(f"⚠️ Warning: Complex numbers found in directional_affinity")
                complex_indices = np.where(np.iscomplex(directional_affinity))[0]
                print(f"   Indices with complex values: {complex_indices[:10]}...")
                for idx in complex_indices[:5]:
                    print(f"   Index {idx}: {directional_affinity[idx]}")
            
            if has_complex_ang_conf:
                print(f"⚠️ Warning: Complex numbers found in angular_confusion")
                complex_indices = np.where(np.iscomplex(angular_confusion))[0]
                print(f"   Indices with complex values: {complex_indices[:10]}...")
                for idx in complex_indices[:5]:
                    print(f"   Index {idx}: {angular_confusion[idx]}")
            
            if has_complex_cog_score:
                print(f"⚠️ Warning: Complex numbers found in cognitive_score")
            
            # Force real values by taking real part if complex numbers exist
            directional_affinity = np.real(directional_affinity)
            angular_confusion = np.real(angular_confusion)
            cognitive_score = np.real(cognitive_score)
            
            # Database update with detailed progress
            update_start_time = time.time()
            
            # Use batch update with execute_batch for efficiency
            from psycopg2.extras import execute_batch
            
            update_data = [
                (float(directional_affinity[i]), float(angular_confusion[i]), 
                 float(cognitive_score[i]), ids[i])
                for i in range(len(ids))
            ]
            pbar.update(1)
            
            # Database update with progress tracking
            batch_size = 100000
            num_batches = (len(update_data) + batch_size - 1) // batch_size
            
            with tqdm(total=len(update_data), desc="💾 Updating records", 
                      unit="records", ncols=100, leave=False) as db_pbar:
                
                for i in range(0, len(update_data), batch_size):
                    batch = update_data[i:i + batch_size]
                    execute_batch(
                        cur,
                        """
                        UPDATE segment_angles 
                        SET directional_affinity = %s,
                            angular_confusion = %s,
                            cognitive_score = %s,
                            updated_at = NOW()
                        WHERE id = %s
                        """,
                        batch,
                        page_size=batch_size
                    )
                    db_pbar.update(len(batch))
            
            update_time = time.time() - update_start_time
            conn.commit()
            pbar.update(1)
        
        # Summary
        total_time = calc_time + update_time
        records_per_sec = total_count / total_time if total_time > 0 else 0
        print(f"✅ GPU pre-calculation completed!")
        print(f"   📊 Records processed: {total_count:,}")
        print(f"   🚀 GPU calculation: {calc_time:.2f}s")
        print(f"   💾 Database update: {update_time:.2f}s") 
        print(f"   ⚡ Total time: {total_time:.2f}s ({records_per_sec:,.0f} records/sec)")
        
        cur.close()
        conn.close()
        
    except Exception as e:
        print(f"❌ Error updating segment_angles with GPU: {e}")
        if 'conn' in locals():
            conn.rollback()
            conn.close()
        raise

def update_segment_angles_with_parameters(kappa: float, alpha: float, beta: float):
    """
    Pre-calculate and update segment_angles table with cognitive metrics
    
    Args:
        kappa: Directional deviation exponent
        alpha: Directional affinity decay rate 
        beta: Angular confusion decay rate
    """
    print(f"🔄 Updating segment_angles with parameters: κ={kappa}, α={alpha}, β={beta}")
    
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        # Get count for progress tracking
        cur.execute("SELECT COUNT(*) FROM segment_angles")
        total_count = cur.fetchone()[0]
        print(f"📊 Processing {total_count} segment angle records...")
        
        # Update all records with calculated values
        cur.execute("""
            UPDATE segment_angles 
            SET 
                angle_perceived_1 = POWER(1 - angle_normalized, %s),
                angle_perceived_2 = POWER(angle_normalized, %s),
                directional_affinity = EXP(-%s * POWER(1 - angle_normalized, %s)),
                angular_confusion = EXP(-%s * POWER(angle_normalized, %s)),
                updated_at = NOW()
        """, (kappa, kappa, alpha, kappa, beta, kappa))
        
        updated_count = cur.rowcount
        conn.commit()
        
        print(f"✅ Updated {updated_count} segment angle records")
        
        cur.close()
        conn.close()
        
    except Exception as e:
        print(f"❌ Error updating segment_angles: {e}")
        if conn:
            conn.rollback()
            conn.close()
        raise

def get_test_node_pairs(num_pairs: int = 10) -> List[Tuple[int, int]]:
    """Get diverse node pairs for testing"""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        # Get ALL nodes with good connectivity (no LIMIT)
        cur.execute("""
            SELECT DISTINCT n.node_id 
            FROM node_features n
            JOIN road_network r1 ON (n.node_id = r1.source OR n.node_id = r1.target)
            JOIN road_network r2 ON (n.node_id = r2.source OR n.node_id = r2.target)
            WHERE r1.id != r2.id
        """)
        
        available_nodes = [row[0] for row in cur.fetchall()]
        random.shuffle(available_nodes)  # Randomize the order
        print(f"📊 Found {len(available_nodes)} well-connected nodes")
        
        # Generate completely random node pairs
        node_pairs = []
        used_pairs = set()
        
        # Keep generating random pairs until we have enough unique ones
        while len(node_pairs) < num_pairs and len(available_nodes) >= 2:
            start, end = random.sample(available_nodes, 2)
            pair_key = tuple(sorted([start, end]))  # Normalize to avoid duplicates like (A,B) and (B,A)
            
            if pair_key not in used_pairs:
                used_pairs.add(pair_key)
                node_pairs.append((start, end))
        
        print(f"🎯 Generated {len(node_pairs)} test node pairs")
        #for i, (start, end) in enumerate(node_pairs, 1):
        #    print(f"  {i:2d}. {start:6d} → {end:6d}")
        
        return node_pairs
        
    except Exception as e:
        print(f"❌ Error getting node pairs: {e}")
        # Fallback: use simple sequential pairs
        return [(i, i+1000) for i in range(1, num_pairs+1)]
    finally:
        cur.close()
        conn.close()

def format_metrics(metrics: RouteMetrics) -> str:
    """Format metrics for display with cognitive proxies"""
    return f"{metrics.geometric_cost:8.1f}m | {metrics.intersections_count:4d} | {metrics.cumulative_directional_affinity:6.2f} | {metrics.cumulative_angular_confusion:6.2f} | {metrics.runtime_ms:8.1f}ms"

def process_route_pair(args):
    """Worker function for multiprocessing route calculation"""
    import time
    import os
    
    worker_start_time = time.time()
    start_node, end_node, algorithms, router_params, verbose = args
    
    # Create router instance in worker process
    router_init_start = time.time()
    router = Router(**router_params, verbose=False)  # Always disable verbose in workers
    router_init_time = time.time() - router_init_start
    
    # Calculate routes for all algorithms
    route_calc_start = time.time()
    results = router.find_routes(start_node, end_node, algorithms, verbose=False)
    route_calc_time = time.time() - route_calc_start
    
    total_worker_time = time.time() - worker_start_time
    
    # Add timing info to results for analysis
    timing_info = {
        'worker_pid': os.getpid(),
        'router_init_time': router_init_time,
        'route_calc_time': route_calc_time,
        'total_worker_time': total_worker_time
    }
    
    # Return results with node pair info and timing
    return {
        'start_node': start_node,
        'end_node': end_node,
        'results': results,
        'timing': timing_info
    }

def store_test_result(conn, test_run_id: str, start_node: int, end_node: int, 
                     algorithm: str, node_path: List[int], edge_path: List[int], metrics: RouteMetrics,
                     test_parameters: Dict[str, Any]):
    """Store test result in database"""
    cur = conn.cursor()
    
    try:
        cur.execute("""
            INSERT INTO test_results (
                test_run_id, start_node, end_node, algorithm, success,
                path_nodes, path_edges, geometric_cost, intersections_count,
                directional_affinity, angular_confusion, runtime_ms,
                test_parameters
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            test_run_id, start_node, end_node, algorithm, bool(node_path),
            json.dumps(node_path) if node_path else None,
            json.dumps(edge_path) if edge_path else None,
            metrics.geometric_cost, metrics.intersections_count,
            metrics.cumulative_directional_affinity, 
            metrics.cumulative_angular_confusion,
            metrics.runtime_ms,
            json.dumps(test_parameters)
        ))
        conn.commit()
        
    except Exception as e:
        print(f"❌ Error storing test result: {e}")
        conn.rollback()
    finally:
        cur.close()

def store_batch_results(conn, test_run_id: str, batch_data: List[Dict], test_parameters: Dict[str, Any]):
    """Store multiple test results in database as a batch"""
    from psycopg2.extras import execute_values
    
    cur = conn.cursor()
    
    try:
        # Prepare batch data for insertion
        insert_data = []
        for item in batch_data:
            start_node = item['start_node']
            end_node = item['end_node']
            results = item['results']
            
            for algorithm, (node_path, edge_path, metrics) in results.items():
                insert_data.append((
                    test_run_id, start_node, end_node, algorithm, bool(node_path),
                    json.dumps(node_path) if node_path else None,
                    json.dumps(edge_path) if edge_path else None,
                    metrics.geometric_cost, metrics.intersections_count,
                    metrics.cumulative_directional_affinity, 
                    metrics.cumulative_angular_confusion,
                    metrics.runtime_ms,
                    json.dumps(test_parameters)
                ))
        
        # Batch insert
        execute_values(
            cur,
            """
            INSERT INTO test_results (
                test_run_id, start_node, end_node, algorithm, success,
                path_nodes, path_edges, geometric_cost, intersections_count,
                directional_affinity, angular_confusion, runtime_ms,
                test_parameters
            ) VALUES %s
            """,
            insert_data,
            page_size=100
        )
        
        conn.commit()
        return len(insert_data)
        
    except Exception as e:
        print(f"❌ Error storing batch results: {e}")
        conn.rollback()
        return 0
    finally:
        cur.close()

def run_comprehensive_test(num_tests: int = 10, store_db: bool = False, 
                          router_params: Dict[str, float] = None, 
                          num_workers: int = None, batch_size: int = 10, use_gpu: bool = True, force_cpu: bool = False):
    """Run comprehensive routing test"""
    print("🚀 Starting Comprehensive Routing Algorithm Test")
    print("=" * 70)
    
    # Set default router parameters if not provided
    if router_params:
        print(f"📝 Using custom router parameters: {router_params}")
    else:
        router_params = {'kappa': 1.0, 'alpha': 1.0, 'beta': 1.0, 'C': 1.0, 'a': 1.0, 'b': 1.0}
    
    # Add force_cpu parameter to router_params
    router_params['force_cpu'] = force_cpu
    
    # Choose calculation strategy based on GPU availability and user preference
    if use_gpu and GPU_AVAILABLE:
        # GPU approach: Pre-calculate all segment_angles values
        print("🚀 Using GPU pre-calculation strategy")
        print("   ⚡ Pre-calculating values for faster routing...")
        update_segment_angles_with_parameters_gpu(
            kappa=router_params['kappa'], 
            alpha=router_params['alpha'], 
            beta=router_params['beta'],
            C=router_params['C'],
            a=router_params['a'],
            b=router_params['b']
        )
        print("   ✅ Pre-calculation complete - routing will use cached values")
    else:
        # CPU approach: Calculate on-the-fly during routing
        if use_gpu and not GPU_AVAILABLE:
            print("⚠️  GPU requested but not available, using CPU on-the-fly calculation")
        else:
            print("💻 Using CPU on-the-fly calculation strategy")
        print("   📝 Routes will calculate cognitive values on-the-fly")
        # No pre-calculation needed - router will calculate on-the-fly
    
    # Get test node pairs
    node_pairs = get_test_node_pairs(num_tests)
    
    # Algorithm names
    algorithms = ['dijkstra', 'a_star', 'simplest_default', 'simplest_custom']
    
    # Results storage
    all_results = {algo: [] for algo in algorithms}
    total_times = {algo: 0.0 for algo in algorithms}
    successful_routes = {algo: 0 for algo in algorithms}
    
    # Database connection for storage
    db_conn = None
    test_run_id = str(uuid.uuid4())
    
    if store_db:
        try:
            db_conn = psycopg2.connect(**DB_CONFIG)
            print(f"📊 Results will be stored in database with run ID: {test_run_id}")
        except Exception as e:
            print(f"❌ Database connection failed: {e}")
            store_db = False
    
    # Determine number of workers
    if num_workers is None:
        num_workers = min(mp.cpu_count(), len(node_pairs))
    
    print(f"\n📋 Testing {len(algorithms)} algorithms on {len(node_pairs)} node pairs")
    print(f"⚡ Using {num_workers} parallel CPU workers for route calculation")
    if store_db:
        print(f"💾 Database storage: ENABLED (batch size: {batch_size})")
    else:
        print(f"📺 Output mode: CLI display only")
    print("=" * 70)
    
    start_time = time.time()
    
    # Prepare arguments for multiprocessing
    # Always disable verbose for workers to maximize performance
    worker_verbose = False  # Disable verbose output in parallel workers for speed
    process_args = [(start_node, end_node, algorithms, router_params, worker_verbose) 
                   for start_node, end_node in node_pairs]
    
    # Process routes in parallel using CPU multiprocessing
    if num_workers > 1:
        print(f"\n🔄 Processing {len(node_pairs)} route pairs with {num_workers} CPU workers...")
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            future_to_index = {
                executor.submit(process_route_pair, args): i 
                for i, args in enumerate(process_args)
            }
            
            # Collect results with progress bar and timing analysis
            processed_results = []
            completed_count = 0
            timing_data = []
            
            # Setup progress tracking
            progress_bar = tqdm(total=len(node_pairs), desc="Routes", unit="pair", ncols=100)
            
            # Collect results as they complete
            batch_buffer = []
            
            for future in as_completed(future_to_index):
                try:
                    result = future.result()
                    processed_results.append(result)
                    
                    # Collect timing data for analysis
                    if 'timing' in result:
                        timing_data.append(result['timing'])
                    
                    completed_count += 1
                    progress_bar.update(1)
                    
                    if store_db:
                        batch_buffer.append(result)
                        
                        # Save batch when buffer is full
                        if len(batch_buffer) >= batch_size:
                            records_saved = store_batch_results(db_conn, test_run_id, batch_buffer, router_params)
                            batch_buffer = []
                    
                except Exception as e:
                    print(f"❌ Error processing route pair: {e}")
            
            # Save any remaining results in batch
            if store_db and batch_buffer:
                records_saved = store_batch_results(db_conn, test_run_id, batch_buffer, router_params)
            
            progress_bar.close()
            
            # Analyze timing bottlenecks
            if timing_data:
                import numpy as np
                avg_router_init = np.mean([t['router_init_time'] for t in timing_data])
                avg_route_calc = np.mean([t['route_calc_time'] for t in timing_data])
                avg_total_worker = np.mean([t['total_worker_time'] for t in timing_data])
                unique_workers = len(set(t['worker_pid'] for t in timing_data))
                
                print(f"\n📊 PERFORMANCE ANALYSIS:")
                print(f"   Workers used: {unique_workers}")
                print(f"   Avg router init: {avg_router_init:.3f}s ({avg_router_init/avg_total_worker*100:.1f}%)")
                print(f"   Avg route calc:  {avg_route_calc:.3f}s ({avg_route_calc/avg_total_worker*100:.1f}%)")
                print(f"   Avg total time:  {avg_total_worker:.3f}s per worker")
                
                if avg_router_init > avg_route_calc:
                    print(f"   ⚠️  BOTTLENECK: Router initialization is slower than routing!")
                    print(f"      Each worker loads full database - this kills performance")
                    print(f"      Router init takes {avg_router_init/avg_route_calc:.1f}x longer than actual routing")
                    print(f"      💡 Solution: Implement shared memory for graph data")
                else:
                    print(f"   ✅ Performance looks good - routing is the main time cost")
                    total_data_loaded = len(timing_data) * 542482 * 2  # Rough estimate
                    print(f"   📊 Total data loaded across all workers: ~{total_data_loaded:,} values")
                    print(f"   💡 Could optimize with shared graph data across workers")
                
                # Additional diagnostics
                max_init_time = max(t['router_init_time'] for t in timing_data)
                min_init_time = min(t['router_init_time'] for t in timing_data)
                print(f"   Router init time range: {min_init_time:.3f}s - {max_init_time:.3f}s")
                
                if max_init_time > min_init_time * 2:
                    print(f"   ⚠️  High variance in init times - possible database contention")
            
    else:
        # Sequential processing for single worker
        print(f"\n🔄 Processing {len(node_pairs)} route pairs sequentially...")
        processed_results = []
        
        progress_bar = tqdm(total=len(node_pairs), desc="Routes", unit="pair", ncols=100)
        
        batch_buffer = []
        
        for i, args in enumerate(process_args):
            if not store_db:
                start_node, end_node = args[0], args[1]
                # Print outside the progress bar (will appear above it)
                tqdm.write(f"\n🗺️  Test {i+1:2d}: Route from {start_node:6d} to {end_node:6d}")
                tqdm.write("-" * 50)
            
            result = process_route_pair(args)
            processed_results.append(result)
            progress_bar.update(1)
            
            if store_db:
                batch_buffer.append(result)
                
                if len(batch_buffer) >= batch_size:
                    store_batch_results(db_conn, test_run_id, batch_buffer, router_params)
                    batch_buffer = []
            else:
                # Display results in CLI mode
                start_node, end_node = result['start_node'], result['end_node'] 
                results = result['results']
                tqdm.write(f"{'Algorithm':<15} {'Distance':<10} {'Inter.':<6} {'Dir.Aff':<8} {'Ang.Conf':<8} {'Runtime':<10}")
                tqdm.write("-" * 70)
                
                for algo in algorithms:
                    if algo in results:
                        node_path, edge_path, metrics = results[algo]
                        if node_path:
                            tqdm.write(f"{algo:<15} {format_metrics(metrics)}")
                        else:
                            tqdm.write(f"{algo:<15} {'No path found':<60}")
                    else:
                        tqdm.write(f"{algo:<15} {'Error':<30}")
        
        # Save any remaining batch
        if store_db and batch_buffer:
            store_batch_results(db_conn, test_run_id, batch_buffer, router_params)
        
        progress_bar.close()
    
    processing_time = time.time() - start_time
    
    # Aggregate results for summary
    for result in processed_results:
        start_node, end_node = result['start_node'], result['end_node']
        results = result['results']
        
        for algo in algorithms:
            if algo in results:
                node_path, edge_path, metrics = results[algo]
                all_results[algo].append((node_path, edge_path, metrics))
                total_times[algo] += metrics.runtime_ms
                
                if node_path:
                    successful_routes[algo] += 1
    
    # Overall summary
    print(f"\n📊 COMPREHENSIVE RESULTS SUMMARY")
    print("=" * 70)
    
    print(f"{'Algorithm':<15} {'Success':<8} {'Avg Dist':<10} {'Avg DirAff':<10} {'Avg AngConf':<11} {'Avg Time':<10} {'Total Time':<12}")
    print("-" * 90)
    
    for algo in algorithms:
        success_count = successful_routes[algo]
        success_rate = (success_count / len(node_pairs)) * 100
        
        # Calculate averages for successful routes
        successful_results = [(node_path, edge_path, metrics) for node_path, edge_path, metrics in all_results[algo] if node_path]
        
        if successful_results:
            avg_distance = sum(metrics.geometric_cost for _, _, metrics in successful_results) / len(successful_results)
            avg_dir_aff = sum(metrics.cumulative_directional_affinity for _, _, metrics in successful_results) / len(successful_results)
            avg_ang_conf = sum(metrics.cumulative_angular_confusion for _, _, metrics in successful_results) / len(successful_results)
            avg_runtime = sum(metrics.runtime_ms for _, _, metrics in successful_results) / len(successful_results)
        else:
            avg_distance = avg_dir_aff = avg_ang_conf = avg_runtime = 0
        
        print(f"{algo:<15} {success_count:2d}/{len(node_pairs):2d} ({success_rate:4.0f}%) "
              f"{avg_distance:8.1f}m {avg_dir_aff:8.2f} {avg_ang_conf:9.2f} {avg_runtime:8.1f}ms {total_times[algo]:10.1f}ms")
    
    # Performance comparison
    print(f"\n⚡ PERFORMANCE INSIGHTS")
    print("-" * 30)
    
    # Find fastest algorithm
    avg_times = {algo: total_times[algo] / len(node_pairs) for algo in algorithms}
    fastest_algo = min(avg_times, key=avg_times.get)
    print(f"🏃 Fastest Algorithm: {fastest_algo} ({avg_times[fastest_algo]:.1f}ms avg)")
    
    # Find most successful algorithm
    most_successful = max(successful_routes, key=successful_routes.get)
    print(f"🎯 Most Reliable: {most_successful} ({successful_routes[most_successful]}/{len(node_pairs)} success)")
    
    # Compare cognitive load metrics (for successful routes only)
    print(f"\n📏 COGNITIVE LOAD COMPARISON")
    print("-" * 45)
    
    for algo in algorithms:
        successful_results = [(node_path, edge_path, metrics) for node_path, edge_path, metrics in all_results[algo] if node_path]
        if successful_results:
            distances = [metrics.geometric_cost for _, _, metrics in successful_results]
            dir_affs = [metrics.cumulative_directional_affinity for _, _, metrics in successful_results]
            ang_confs = [metrics.cumulative_angular_confusion for _, _, metrics in successful_results]
            
            print(f"{algo:<15} Distance: {min(distances):6.0f}m-{max(distances):6.0f}m  "
                  f"DirAff: {min(dir_affs):5.1f}-{max(dir_affs):5.1f}  "
                  f"AngConf: {min(ang_confs):5.1f}-{max(ang_confs):5.1f}")
    
    # Close database connection
    if db_conn:
        db_conn.close()
        print(f"\n💾 Results stored in database with run ID: {test_run_id}")
    
    print(f"\n✅ Comprehensive test completed!")
    print(f"📈 Tested {len(node_pairs)} node pairs × {len(algorithms)} algorithms = {len(node_pairs) * len(algorithms)} total routes")
    print(f"⏱️  Total processing time: {processing_time:.1f}s (avg: {processing_time/len(node_pairs):.2f}s per pair)")

def run_detailed_single_test():
    """Run detailed test on a single node pair"""
    router = Router()
    
    print(f"\n🔍 DETAILED SINGLE ROUTE ANALYSIS")
    print("=" * 50)
    
    # Pick an interesting node pair
    start_node = 165849
    end_node = 165774
    
    print(f"📍 Analyzing route: {start_node} → {end_node}")
    
    # Test with different parameters for customized algorithm
    test_params = [
        {"kappa": 1.0, "alpha": 1.0, "beta": 1.0, "C": 1.0, "a": 1.0, "b": 1.0},
        {"kappa": 2.0, "alpha": 0.5, "beta": 1.5, "C": 1.0, "a": 2.0, "b": 0.5},
        {"kappa": 0.5, "alpha": 2.0, "beta": 0.5, "C": 2.0, "a": 0.5, "b": 2.0},
    ]
    
    for i, params in enumerate(test_params, 1):
        print(f"\n🧪 Test {i}: κ={params['kappa']}, α={params['alpha']}, β={params['beta']}")
        print(f"       C={params['C']}, a={params['a']}, b={params['b']}")
        
        path, metrics = router.simplest_path_customized(start_node, end_node, **params)
        
        if path:
            print(f"   Route: {len(path)} nodes, {metrics.geometric_cost:.1f}m, {metrics.runtime_ms:.1f}ms")
            print(f"   Path preview: {' → '.join(map(str, path[:5]))}{'...' if len(path) > 5 else ''}")
        else:
            print(f"   No path found")

def main():
    """Main function with CLI argument parsing"""
    parser = argparse.ArgumentParser(
        description="Comprehensive routing algorithm testing with optional database storage"
    )
    
    parser.add_argument(
        '--store-db', 
        action='store_true',
        help='Store test results in database instead of only CLI output'
    )
    
    parser.add_argument(
        '--num-tests', '-n',
        type=int,
        default=10,
        help='Number of test node pairs to generate (default: 10)'
    )
    
    parser.add_argument(
        '--kappa',
        type=float,
        default=1.0,
        help='Directional deviation exponent (default: 1.0)'
    )
    
    parser.add_argument(
        '--alpha',
        type=float, 
        default=1.0,
        help='Directional affinity decay rate (default: 1.0)'
    )
    
    parser.add_argument(
        '--beta',
        type=float,
        default=1.0,
        help='Angular confusion decay rate (default: 1.0)'
    )
    
    parser.add_argument(
        '--C',
        type=float,
        default=1.0,
        help='Base transition cost (default: 1.0)'
    )
    
    parser.add_argument(
        '--a',
        type=float,
        default=1.0,
        help='Directional affinity weight (default: 1.0)'
    )
    
    parser.add_argument(
        '--b',
        type=float,
        default=1.0,
        help='Angular confusion weight (default: 1.0)'
    )
    
    parser.add_argument(
        '--query-db',
        type=str,
        help='Query database for previous test results by run ID'
    )
    
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=None,
        help='Number of parallel workers (default: CPU count)'
    )
    
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=10,
        help='Batch size for database operations (default: 10)'
    )
    
    parser.add_argument(
        '--gpu',
        action='store_true',
        default=True,
        help='Use GPU acceleration when available (default: True)'
    )
    
    parser.add_argument(
        '--no-gpu',
        action='store_true',
        help='Force CPU processing (disable GPU acceleration)'
    )
    
    parser.add_argument(
        '--delete-results',
        type=str,
        help='Delete test results by run ID or "all" to delete all results'
    )
    
    parser.add_argument(
        '--list-results',
        action='store_true',
        help='List all test runs in the database'
    )
    
    args = parser.parse_args()
    
    if args.query_db:
        query_test_results(args.query_db)
        return
    
    if args.list_results:
        list_test_results()
        return
    
    if args.delete_results:
        delete_test_results(args.delete_results)
        return
    
    # Prepare router parameters
    router_params = {
        'kappa': args.kappa,
        'alpha': args.alpha,
        'beta': args.beta,
        'C': args.C,
        'a': args.a,
        'b': args.b
    }
    
    # Determine GPU usage
    use_gpu = args.gpu and not args.no_gpu
    
    # Always calculate default costs first (they don't depend on parameters)
    if use_gpu or args.store_db:
        calculate_and_store_default_costs()
    
    try:
        # Run comprehensive test with CLI options
        run_comprehensive_test(
            num_tests=args.num_tests,
            store_db=args.store_db,
            router_params=router_params,
            num_workers=args.workers,
            batch_size=args.batch_size,
            use_gpu=use_gpu,
            force_cpu=args.no_gpu
        )
        
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

def query_test_results(run_id: str):
    """Query and display test results from database"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        # Get test results for the run ID
        cur.execute("""
            SELECT algorithm, COUNT(*) as total, 
                   SUM(CASE WHEN success THEN 1 ELSE 0 END) as successful,
                   AVG(geometric_cost) as avg_distance,
                   AVG(directional_affinity) as avg_dir_aff,
                   AVG(angular_confusion) as avg_ang_conf,
                   AVG(runtime_ms) as avg_runtime
            FROM test_results 
            WHERE test_run_id = %s 
            GROUP BY algorithm
        """, (run_id,))
        
        results = cur.fetchall()
        
        if not results:
            print(f"❌ No test results found for run ID: {run_id}")
            return
        
        print(f"📊 Test Results for Run ID: {run_id}")
        print("=" * 80)
        print(f"{'Algorithm':<15} {'Success Rate':<12} {'Avg Distance':<12} {'Avg DirAff':<10} {'Avg AngConf':<10} {'Avg Runtime':<12}")
        print("-" * 80)
        
        for row in results:
            algo, total, successful, avg_dist, avg_dir_aff, avg_ang_conf, avg_runtime = row
            success_rate = (successful / total) * 100 if total > 0 else 0
            
            print(f"{algo:<15} {successful:2d}/{total:2d} ({success_rate:5.1f}%) {avg_dist or 0:10.1f}m "
                  f"{avg_dir_aff or 0:8.2f} {avg_ang_conf or 0:8.2f} {avg_runtime or 0:10.1f}ms")
        
        # Get sample paths
        cur.execute("""
            SELECT start_node, end_node, algorithm, path_nodes, path_edges, geometric_cost
            FROM test_results 
            WHERE test_run_id = %s AND success = true
            ORDER BY geometric_cost DESC
            LIMIT 3
        """, (run_id,))
        
        paths = cur.fetchall()
        if paths:
            print(f"\n📍 Sample Successful Routes:")
            for start, end, algo, path_nodes_json, path_edges_json, distance in paths:
                if isinstance(path_nodes_json, str):
                    path_nodes = json.loads(path_nodes_json)
                else:
                    path_nodes = path_nodes_json  # Already parsed by psycopg2
                
                if isinstance(path_edges_json, str):
                    path_edges = json.loads(path_edges_json)
                else:
                    path_edges = path_edges_json  # Already parsed by psycopg2
                
                print(f"   {algo}: {start} → {end} ({distance:.0f}m, {len(path_nodes)} nodes, {len(path_edges)} edges)")
        
        cur.close()
        conn.close()
        
    except Exception as e:
        print(f"❌ Error querying database: {e}")

def list_test_results():
    """List all test runs in the database"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        # Get all unique test runs with summary info
        cur.execute("""
            SELECT test_run_id, 
                   MIN(created_at) as created_at,
                   COUNT(DISTINCT CONCAT(start_node, '-', end_node)) as node_pairs,
                   COUNT(*) as total_tests,
                   COUNT(DISTINCT algorithm) as algorithms
            FROM test_results 
            GROUP BY test_run_id
            ORDER BY MIN(created_at) DESC
        """)
        
        results = cur.fetchall()
        
        if not results:
            print("📊 No test results found in database")
            return
        
        print("📊 Test Runs in Database:")
        print("=" * 100)
        print(f"{'Run ID':<36} {'Created At':<19} {'Pairs':<5} {'Tests':<6} {'Algorithms':<10}")
        print("-" * 100)
        
        for run_id, created_at, node_pairs, total_tests, algorithms in results:
            created_str = created_at.strftime("%Y-%m-%d %H:%M:%S") if created_at else "Unknown"
            print(f"{run_id:<36} {created_str:<19} {node_pairs:<5} {total_tests:<6} {algorithms:<10}")
        
        print(f"\n💾 Total: {len(results)} test runs")
        
        cur.close()
        conn.close()
        
    except Exception as e:
        print(f"❌ Error listing test results: {e}")

def delete_test_results(target: str):
    """Delete test results from database"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        if target.lower() == "all":
            # Confirm deletion of all results
            print("⚠️  This will delete ALL test results from the database!")
            response = input("Are you sure? Type 'yes' to confirm: ")
            if response.lower() != 'yes':
                print("❌ Deletion cancelled")
                return
            
            # Count total records before deletion
            cur.execute("SELECT COUNT(*) FROM test_results")
            total_count = cur.fetchone()[0]
            
            # Delete all results
            cur.execute("DELETE FROM test_results")
            deleted_count = cur.rowcount
            
            # Reset the auto-increment sequence
            cur.execute("ALTER SEQUENCE test_results_id_seq RESTART WITH 1")
            
            conn.commit()
            print(f"✅ Deleted {deleted_count} test results ({total_count} total records)")
            print(f"🔄 Reset ID sequence to start from 1")
            
        else:
            # Delete specific run ID
            # Validate UUID format
            try:
                uuid.UUID(target)
            except ValueError:
                print(f"❌ Invalid UUID format: {target}")
                return
            
            # First check if run ID exists
            cur.execute("SELECT COUNT(*) FROM test_results WHERE test_run_id = %s", (target,))
            existing_count = cur.fetchone()[0]
            
            if existing_count == 0:
                print(f"❌ No test results found for run ID: {target}")
                return
            
            print(f"⚠️  This will delete {existing_count} test results for run ID: {target}")
            response = input("Are you sure? Type 'yes' to confirm: ")
            if response.lower() != 'yes':
                print("❌ Deletion cancelled")
                return
            
            # Delete specific run
            cur.execute("DELETE FROM test_results WHERE test_run_id = %s", (target,))
            deleted_count = cur.rowcount
            
            conn.commit()
            print(f"✅ Deleted {deleted_count} test results for run ID: {target}")
        
        cur.close()
        conn.close()
        
    except Exception as e:
        print(f"❌ Error deleting test results: {e}")

if __name__ == "__main__":
    main()