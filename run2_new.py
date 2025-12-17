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
    router = Router(verbose=False)
    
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

def run_parameter_sweep(param_name: str, min_value: float, max_value: float, 
                       num_steps: int, base_params: Dict[str, float],
                       num_tests: int = 10, store_db: bool = False,
                       num_workers: int = None, batch_size: int = 10):
    """
    Run parameter sweep testing with threshold detection
    
    Args:
        param_name: Name of parameter to sweep ('C', 'a', 'b', 'kappa', 'alpha', 'beta')
        min_value: Minimum parameter value
        max_value: Maximum parameter value
        num_steps: Number of steps in the sweep
        base_params: Base router parameters
        num_tests: Number of test node pairs
        store_db: Whether to store results in database
        num_workers: Number of parallel workers
        batch_size: Database batch size
    """
    print(f"🔄 Starting Parameter Sweep with Threshold Detection for '{param_name}'")
    print(f"   Range: {min_value:.2f} to {max_value:.2f} in {num_steps} steps")
    print(f"   Testing {num_tests} origin-destination pairs")
    print("=" * 70)
    
    # Get test node pairs
    node_pairs = get_test_node_pairs(num_tests)
    print(f"📍 Found {len(node_pairs)} node pairs for testing")
    
    # Generate parameter values for sweep
    param_values = np.linspace(min_value, max_value, num_steps)
    print(f"📊 Testing {num_steps} parameter values: {param_values[0]:.2f} to {param_values[-1]:.2f}")
    print()
    
    # Find thresholds for each node pair
    threshold_matrix = find_parameter_thresholds_sweep(
        param_name=param_name,
        param_values=param_values,
        node_pairs=node_pairs,
        base_params=base_params,
        num_workers=num_workers
    )
    
    # Create heatmap visualization
    create_threshold_heatmap_sweep(param_name, threshold_matrix, node_pairs, param_values)

def run_sweep_test(node_pairs: List[Tuple[int, int]], router_params: Dict[str, float],
                  store_db: bool = False, num_workers: int = None, 
                  sweep_param: str = None, sweep_value: float = None) -> Dict:
    """
    Run a single sweep test with given parameters
    
    Returns:
        Dictionary with test results for simplest_custom algorithm
    """
    # Algorithm names - only simplest_custom for parameter sweeps
    algorithms = ['simplest_custom']
    
    # Results storage
    all_results = {algo: [] for algo in algorithms}
    total_times = {algo: 0.0 for algo in algorithms}
    successful_routes = {algo: 0 for algo in algorithms}
    
    # Generate test run ID if storing to database
    test_run_id = str(uuid.uuid4()) if store_db else None
    
    # Determine number of workers
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    # Create tasks for all node pairs with simplest_custom algorithm
    tasks = []
    for start_node, end_node in node_pairs:
        for algorithm in algorithms:  # Only simplest_custom
            tasks.append((
                start_node, end_node, algorithm, 
                router_params.get('kappa', 1.0),
                router_params.get('alpha', 1.0),
                router_params.get('beta', 1.0),
                router_params.get('C', 1.0),
                router_params.get('a', 1.0),
                router_params.get('b', 1.0),
                router_params.get('force_cpu', True)  # Always use CPU for sweeps
            ))
    
    # Process all algorithms in parallel
    batch_results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        futures = [executor.submit(test_single_route_with_params, *task) for task in tasks]
        
        # Process results
        with tqdm(total=len(tasks), desc="🔬 Testing routes", unit="route", leave=False) as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result:
                    batch_results.append(result)
                    all_results[result['algorithm']].append(result)
                    total_times[result['algorithm']] += result['runtime_ms']
                    if result['success']:
                        successful_routes[result['algorithm']] += 1
                pbar.update(1)
    
    # Store batch results if requested
    if store_db and batch_results:
        store_batch_results(batch_results, test_run_id, sweep_param, sweep_value)
    
    # Calculate averages
    avg_metrics = {}
    for algo in algorithms:
        if successful_routes[algo] > 0:
            results = all_results[algo]
            successful = [r for r in results if r['success']]
            
            avg_metrics[algo] = {
                'success_rate': successful_routes[algo] / len(results) if results else 0,
                'avg_runtime': total_times[algo] / len(results) if results else 0,
                'avg_distance': np.mean([r['geometric_cost'] for r in successful]) if successful else 0,
                'avg_intersections': np.mean([r['intersections_count'] for r in successful]) if successful else 0,
                'avg_dir_affinity': np.mean([r['directional_affinity'] for r in successful]) if successful else 0,
                'avg_ang_confusion': np.mean([r['angular_confusion'] for r in successful]) if successful else 0,
                'total_routes': len(results),
                'successful_routes': successful_routes[algo]
            }
        else:
            avg_metrics[algo] = {
                'success_rate': 0,
                'avg_runtime': 0,
                'avg_distance': 0,
                'avg_intersections': 0,
                'avg_dir_affinity': 0,
                'avg_ang_confusion': 0,
                'total_routes': len(all_results[algo]),
                'successful_routes': 0
            }
    
    return avg_metrics

def print_sweep_step_summary(param_name: str, param_value: float, results: Dict):
    """Print summary for a single sweep step"""
    # Skip individual step summaries for cleaner output during sweep
    pass

def print_sweep_summary(param_name: str, sweep_results: List[Dict]):
    """Print overall summary of parameter sweep"""
    print("\n" + "=" * 70)
    print(f"📊 PARAMETER SWEEP SUMMARY: {param_name} (Simplest Custom)")
    print("=" * 70)
    
    # Only simplest_custom for sweeps
    print(f"{'Value':<10} {'Success':<10} {'Runtime':<12} {'Distance':<12} {'Dir.Aff':<12} {'Ang.Conf':<12}")
    print("-" * 70)
    
    for result in sweep_results:
        value = result['param_value']
        metrics = result['results'].get('simplest_custom', {})
        
        if metrics and metrics['successful_routes'] > 0:
            print(f"{value:<10.3f} {metrics['success_rate']*100:<9.1f}% "
                  f"{metrics['avg_runtime']:<11.2f}ms {metrics['avg_distance']:<11.1f}m "
                  f"{metrics['avg_dir_affinity']:<11.3f} {metrics['avg_ang_confusion']:<11.3f}")
        else:
            print(f"{value:<10.3f} {'N/A':<10} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<12}")
    
    print("\n" + "=" * 70)
    print("✅ Parameter sweep completed!")

def analyze_parameter_thresholds(param_name: str, sweep_results: List[Dict], node_pairs: List[Tuple[int, int]]):
    """
    Analyze parameter thresholds where path switching occurs during sweep
    
    Args:
        param_name: Name of the parameter that was swept
        sweep_results: List of sweep results for each parameter value
        node_pairs: List of (start_node, end_node) pairs that were tested
    """
    print("\n" + "=" * 70)
    print(f"🌡️  PARAMETER THRESHOLD ANALYSIS: {param_name}")
    print("=" * 70)
    
    # Collect all successful routes by parameter value
    all_route_data = {}
    
    for sweep_result in sweep_results:
        param_value = sweep_result['param_value']
        
        # We need to reconstruct individual route data from the aggregated results
        # Since we don't store individual results, we'll need to run a quick test
        # to get the actual edge paths for threshold analysis
        route_data = get_route_paths_for_threshold_analysis(
            param_name, param_value, node_pairs
        )
        
        if route_data:
            all_route_data[param_value] = route_data
    
    if len(all_route_data) < 2:
        print("⚠️  Need at least 2 parameter values to analyze thresholds")
        return
    
    # Analyze path switching for each OD pair
    thresholds = []
    path_switches = 0
    total_od_pairs = len(node_pairs)
    
    print(f"Analyzing {total_od_pairs} origin-destination pairs...")
    print()
    
    for i, (start_node, end_node) in enumerate(node_pairs):
        od_paths = {}
        
        # Collect paths for this OD pair across all parameter values
        for param_value, routes in all_route_data.items():
            if i < len(routes):
                edge_path = tuple(routes[i]['path_edges']) if routes[i]['path_edges'] else None
                if edge_path:
                    od_paths[param_value] = edge_path
        
        # Look for path switches
        if len(od_paths) >= 2:
            sorted_params = sorted(od_paths.keys())
            prev_path = None
            
            for param_val in sorted_params:
                current_path = od_paths[param_val]
                
                if prev_path is not None and current_path != prev_path:
                    # Found a path switch at this parameter value
                    thresholds.append(param_val)
                    path_switches += 1
                    print(f"🔄 Path switch at {param_name}={param_val:.3f} for route {start_node}→{end_node}")
                
                prev_path = current_path
    
    # Summary statistics
    print("\n📊 THRESHOLD ANALYSIS RESULTS:")
    print("-" * 50)
    print(f"Total OD pairs analyzed: {total_od_pairs}")
    print(f"Path switches detected: {path_switches}")
    print(f"Pairs with path switching: {len(set(thresholds))} ({len(set(thresholds))/total_od_pairs*100:.1f}%)")
    
    if thresholds:
        print(f"\nThreshold statistics:")
        print(f"  Count: {len(thresholds)}")
        print(f"  Mean: {sum(thresholds)/len(thresholds):.3f}")
        print(f"  Min: {min(thresholds):.3f}")
        print(f"  Max: {max(thresholds):.3f}")
        print(f"  Range: {max(thresholds) - min(thresholds):.3f}")
        
        # Create simple threshold histogram
        print(f"\n📈 Threshold distribution:")
        from collections import Counter
        
        # Round thresholds to 2 decimal places for grouping
        rounded_thresholds = [round(t, 2) for t in thresholds]
        threshold_counts = Counter(rounded_thresholds)
        
        for threshold_val in sorted(threshold_counts.keys()):
            count = threshold_counts[threshold_val]
            bar = "█" * min(count, 20)  # Limit bar length to 20 chars
            print(f"  {threshold_val:.2f}: {bar} ({count})")
    else:
        print("⚠️  No parameter thresholds detected")
        print("   This parameter may not significantly affect path choice")
    
    print("\n" + "=" * 70)

def find_parameter_thresholds_sweep(param_name: str, param_values: np.ndarray,
                                   node_pairs: List[Tuple[int, int]], base_params: Dict[str, float],
                                   num_workers: int = None) -> List[List[float]]:
    """
    Find parameter thresholds where routes change by comparing consecutive parameter values
    Uses multiprocessing for speed
    
    Returns:
        List of lists where each inner list contains thresholds for one node pair
    """
    print("🔍 Finding parameter thresholds by comparing routes at each step...")
    
    # Determine number of workers
    if num_workers is None:
        num_workers = min(mp.cpu_count(), len(node_pairs))
    
    print(f"⚡ Using {num_workers} parallel workers for threshold detection")
    
    # Prepare arguments for multiprocessing
    process_args = [
        (start_node, end_node, param_name, param_values, base_params)
        for start_node, end_node in node_pairs
    ]
    
    # Process in parallel
    threshold_matrix = [[] for _ in range(len(node_pairs))]  # Pre-allocate with correct order
    
    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks with their index
            futures = {
                executor.submit(find_thresholds_for_pair_sweep_worker, *args): i
                for i, args in enumerate(process_args)
            }
            
            # Collect results with progress bar, maintaining order
            with tqdm(total=len(node_pairs), desc="Processing node pairs", unit="pair") as pbar:
                for future in as_completed(futures):
                    pair_index = futures[future]
                    try:
                        thresholds = future.result()
                        threshold_matrix[pair_index] = thresholds
                        pbar.update(1)
                    except Exception as e:
                        print(f"⚠️ Error processing pair {pair_index}: {e}")
                        threshold_matrix[pair_index] = []
                        pbar.update(1)
    else:
        # Sequential processing
        with tqdm(total=len(node_pairs), desc="Processing node pairs", unit="pair") as pbar:
            for i, args in enumerate(process_args):
                thresholds = find_thresholds_for_pair_sweep_worker(*args)
                threshold_matrix[i] = thresholds
                pbar.update(1)
    
    return threshold_matrix

def find_thresholds_for_pair_sweep_worker(start_node: int, end_node: int, param_name: str,
                                         param_values: np.ndarray, base_params: Dict[str, float]) -> List[float]:
    """
    Worker function for multiprocessing - finds thresholds for one OD pair
    """
    return find_thresholds_for_pair_sweep(start_node, end_node, param_name, param_values, base_params)

def find_thresholds_for_pair_sweep(start_node: int, end_node: int, param_name: str,
                                  param_values: np.ndarray, base_params: Dict[str, float]) -> List[float]:
    """
    Find all threshold values where the route changes for a specific OD pair
    by comparing routes at consecutive parameter values
    
    Returns:
        List of threshold values where route switches occur
    """
    thresholds = []
    prev_path = None
    
    # Test route at each parameter value
    for i, param_val in enumerate(param_values):
        params = base_params.copy()
        params[param_name] = param_val
        params['force_cpu'] = True
        params['verbose'] = False
        
        try:
            router = Router(**params)
            results = router.find_routes(start_node, end_node, ['simplest_custom'], verbose=False)
            
            # Extract edge path
            current_path = None
            if 'simplest_custom' in results:
                node_path, edge_path, metrics = results['simplest_custom']
                if edge_path:
                    current_path = tuple(edge_path)
            
            # Check if path changed
            if i > 0 and prev_path is not None and current_path is not None:
                if prev_path != current_path:
                    # Route changed between param_values[i-1] and param_values[i]
                    # Record the midpoint as the threshold
                    threshold = (param_values[i-1] + param_values[i]) / 2
                    thresholds.append(threshold)
            
            prev_path = current_path
            
        except Exception as e:
            # Skip this parameter value if there's an error
            continue
    
    return thresholds

def find_parameter_thresholds(param_name: str, min_value: float, max_value: float, 
                             node_pairs: List[Tuple[int, int]], base_params: Dict[str, float],
                             num_workers: int = None) -> np.ndarray:
    """
    Find parameter thresholds where routes change using binary search
    
    Returns:
        Array of threshold values for each node pair (None if no change)
    """
    print("🔍 Finding parameter thresholds using binary search...")
    
    # Initialize threshold array
    thresholds = []
    
    # Process each node pair
    with tqdm(total=len(node_pairs), desc="Finding thresholds", unit="pair") as pbar:
        for start_node, end_node in node_pairs:
            # Find threshold for this OD pair
            threshold = find_threshold_for_pair(
                start_node, end_node, param_name, 
                min_value, max_value, base_params
            )
            thresholds.append(threshold)
            pbar.update(1)
    
    return np.array(thresholds)

def find_threshold_for_pair(start_node: int, end_node: int, param_name: str,
                           min_value: float, max_value: float, base_params: Dict[str, float],
                           tolerance: float = 0.01) -> float:
    """
    Find the threshold value where the route changes for a specific OD pair
    using binary search
    
    Returns:
        Threshold value where route switches, or None if no switch occurs
    """
    # Get routes at min and max values
    params_min = base_params.copy()
    params_min[param_name] = min_value
    params_min['force_cpu'] = True
    params_min['verbose'] = False
    
    params_max = base_params.copy()
    params_max[param_name] = max_value
    params_max['force_cpu'] = True
    params_max['verbose'] = False
    
    # Get initial routes
    router_min = Router(**params_min)
    router_max = Router(**params_max)
    
    try:
        results_min = router_min.find_routes(start_node, end_node, ['simplest_custom'], verbose=False)
        results_max = router_max.find_routes(start_node, end_node, ['simplest_custom'], verbose=False)
        
        # Extract edge paths for comparison
        path_min = None
        path_max = None
        
        if 'simplest_custom' in results_min:
            node_path, edge_path, metrics = results_min['simplest_custom']
            if edge_path:
                path_min = tuple(edge_path)
        
        if 'simplest_custom' in results_max:
            node_path, edge_path, metrics = results_max['simplest_custom']
            if edge_path:
                path_max = tuple(edge_path)
        
        # If paths are the same or one is None, no threshold
        if path_min == path_max or path_min is None or path_max is None:
            return None
        
        # Binary search for the threshold
        left, right = min_value, max_value
        
        while right - left > tolerance:
            mid = (left + right) / 2
            
            params_mid = base_params.copy()
            params_mid[param_name] = mid
            params_mid['force_cpu'] = True
            params_mid['verbose'] = False
            
            router_mid = Router(**params_mid)
            results_mid = router_mid.find_routes(start_node, end_node, ['simplest_custom'], verbose=False)
            
            path_mid = None
            if 'simplest_custom' in results_mid:
                node_path, edge_path, metrics = results_mid['simplest_custom']
                if edge_path:
                    path_mid = tuple(edge_path)
            
            # Compare with min path to determine which side to search
            if path_mid == path_min:
                left = mid
            else:
                right = mid
        
        # Return the midpoint as the threshold
        return (left + right) / 2
        
    except Exception as e:
        return None

def create_threshold_heatmap_sweep(param_name: str, threshold_matrix: List[List[float]], 
                                  node_pairs: List[Tuple[int, int]], param_values: np.ndarray):
    """
    Create a heatmap visualization similar to run2.py showing parameter thresholds
    """
    try:
        import matplotlib.pyplot as plt
        
        print("\n📊 Creating threshold heatmap...")
        
        # Flatten and filter out empty lists to get all thresholds
        all_thresholds = []
        for thresholds in threshold_matrix:
            all_thresholds.extend(thresholds)
        
        if not all_thresholds:
            print("⚠️  No parameter thresholds detected - parameter may not affect path choice")
            return
        
        # Statistics
        num_pairs_with_switches = sum(1 for thresholds in threshold_matrix if len(thresholds) > 0)
        switch_rate = (num_pairs_with_switches / len(node_pairs)) * 100
        
        print(f"   Pairs with route changes: {num_pairs_with_switches}/{len(node_pairs)} ({switch_rate:.1f}%)")
        print(f"   Total threshold crossings: {len(all_thresholds)}")
        if all_thresholds:
            print(f"   Threshold range: {min(all_thresholds):.3f} - {max(all_thresholds):.3f}")
            print(f"   Mean threshold: {np.mean(all_thresholds):.3f}")
        
        # Create heatmap data matrix showing threshold counts at parameter intervals
        # Similar to run2.py approach: map thresholds to parameter value positions
        
        # Calculate the number of parameter intervals (between consecutive values)
        num_intervals = len(param_values) - 1
        
        # Create matrix with threshold counts per interval
        heatmap_data = np.zeros((1, num_intervals))  # Single row showing threshold frequency
        
        # Count thresholds in each interval
        for thresholds in threshold_matrix:
            for threshold in thresholds:
                # Find which interval this threshold falls in
                for j in range(num_intervals):
                    if param_values[j] <= threshold < param_values[j+1]:
                        heatmap_data[0, j] += 1
                        break
        
        # Calculate figure size to ensure readability
        min_width = max(8, num_intervals * 0.8)
        fig_height = 6
        
        # Create the plot
        fig, ax = plt.subplots(figsize=(min_width, fig_height))
        
        # Use pcolormesh for proper block positioning between parameter values
        x_coords = np.arange(num_intervals + 1)  # Boundaries between intervals
        y_coords = np.array([-0.5, 0.5])  # Single row
        
        # Plot heatmap
        im = ax.pcolormesh(x_coords, y_coords, heatmap_data, cmap='YlOrRd', shading='flat')
        
        # Configure axes
        ax.set_ylabel('Parameter\nSensitivity', fontsize=12)
        ax.set_xlabel(f'{param_name.upper()} Values', fontsize=12)
        
        # Set x-axis ticks at parameter values (interval boundaries)
        ax.set_xticks(range(len(param_values)))
        ax.set_xticklabels([f'{val:.2f}' for val in param_values], rotation=45, ha='right')
        
        # Set y-axis
        ax.set_yticks([0])
        ax.set_yticklabels(['Threshold Count'])
        
        # Set axis limits
        ax.set_xlim(0, num_intervals)
        ax.set_ylim(-0.5, 0.5)
        
        ax.set_title(f'Parameter Threshold Heatmap\\n(Route Switching Frequency for {param_name})', 
                     fontsize=14, pad=20)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Threshold Count', rotation=270, labelpad=20, fontsize=12)
        
        # Add text annotations for non-zero values
        for j in range(num_intervals):
            if heatmap_data[0, j] > 0:
                # Position text at the center of the interval
                ax.text(j + 0.5, 0, int(heatmap_data[0, j]), 
                       ha="center", va="center", 
                       color="white" if heatmap_data[0, j] > np.max(heatmap_data) * 0.5 else "black", 
                       fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        # Create filename based on parameter
        filename = f'parameter_threshold_heatmap_{param_name}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📈 Threshold heatmap saved as '{filename}'")
        
        # Print detailed statistics
        print("\n📊 THRESHOLD ANALYSIS SUMMARY:")
        print("-" * 50)
        print(f"Parameter: {param_name}")
        print(f"Range tested: {param_values[0]:.2f} to {param_values[-1]:.2f} ({len(param_values)} values)")
        print(f"OD pairs tested: {len(node_pairs)}")
        print(f"Pairs with route changes: {num_pairs_with_switches} ({switch_rate:.1f}%)")
        print(f"Total route switches detected: {len(all_thresholds)}")
        
        if all_thresholds:
            # Show intervals with most threshold activity
            interval_counts = heatmap_data[0]
            max_count_idx = np.argmax(interval_counts)
            if interval_counts[max_count_idx] > 0:
                print(f"Most active interval: {param_values[max_count_idx]:.2f} - {param_values[max_count_idx+1]:.2f} ({int(interval_counts[max_count_idx])} switches)")
        
        print("-" * 50)
        
    except ImportError:
        print("⚠️  Matplotlib not available - skipping heatmap visualization")
        print("   Install matplotlib to see threshold visualization: pip install matplotlib")
    except Exception as e:
        print(f"⚠️  Error creating heatmap: {e}")
        import traceback
        traceback.print_exc()

def create_threshold_heatmap_new(param_name: str, threshold_matrix: np.ndarray, 
                                node_pairs: List[Tuple[int, int]], 
                                min_value: float, max_value: float):
    """
    Create a heatmap visualization of parameter thresholds
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        
        print("\n📊 Creating threshold heatmap...")
        
        # Filter out None values and get statistics
        valid_thresholds = [t for t in threshold_matrix.flatten() if t is not None]
        
        if not valid_thresholds:
            print("⚠️  No parameter thresholds detected - parameter may not affect path choice")
            return
        
        # Statistics
        num_switches = len(valid_thresholds)
        switch_rate = (num_switches / len(node_pairs)) * 100
        
        print(f"   Path switches detected: {num_switches}/{len(node_pairs)} pairs ({switch_rate:.1f}%)")
        if valid_thresholds:
            print(f"   Threshold range: {min(valid_thresholds):.3f} - {max(valid_thresholds):.3f}")
            print(f"   Mean threshold: {np.mean(valid_thresholds):.3f}")
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Left plot: Heatmap showing where routes differ
        # Create a matrix showing threshold values
        display_matrix = np.zeros((len(node_pairs), 1))
        for i, threshold in enumerate(threshold_matrix):
            if threshold is not None:
                # Normalize threshold to 0-1 range for color mapping
                normalized_val = (threshold - min_value) / (max_value - min_value)
                display_matrix[i, 0] = normalized_val
            else:
                display_matrix[i, 0] = -1  # Use -1 for no change
        
        # Create custom colormap
        import matplotlib.colors as colors
        # Create colormap with special color for no change
        cmap = plt.cm.YlOrRd
        cmap.set_under('lightgray')  # Gray for no change
        
        # Plot heatmap
        im1 = ax1.imshow(display_matrix, aspect='auto', cmap=cmap, vmin=0, vmax=1,
                        interpolation='nearest')
        
        # Configure left plot
        ax1.set_title(f'Parameter Threshold Detection\n{param_name} sweep: {min_value:.2f} to {max_value:.2f}',
                     fontsize=14, pad=20)
        ax1.set_xlabel('Parameter Sweep', fontsize=12)
        ax1.set_ylabel('Origin-Destination Pairs', fontsize=12)
        
        # Set y-axis labels (sample of OD pairs)
        if len(node_pairs) <= 20:
            y_labels = [f"{s}→{e}" for s, e in node_pairs]
            ax1.set_yticks(range(len(node_pairs)))
            ax1.set_yticklabels(y_labels, fontsize=8)
        else:
            # Show only some labels if too many
            step = max(1, len(node_pairs) // 10)
            positions = list(range(0, len(node_pairs), step))
            labels = [f"{node_pairs[i][0]}→{node_pairs[i][1]}" for i in positions]
            ax1.set_yticks(positions)
            ax1.set_yticklabels(labels, fontsize=8)
        
        # Set x-axis to show parameter range
        ax1.set_xticks([0])
        ax1.set_xticklabels([f'{min_value:.2f} - {max_value:.2f}'])
        
        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
        cbar1.set_label('Threshold Position (normalized)', rotation=270, labelpad=20)
        
        # Add text annotations for threshold values
        for i in range(len(node_pairs)):
            if threshold_matrix[i] is not None:
                ax1.text(0, i, f'{threshold_matrix[i]:.2f}', 
                        ha='center', va='center', color='white' if display_matrix[i, 0] > 0.5 else 'black',
                        fontsize=8, fontweight='bold')
        
        # Right plot: Histogram of threshold values
        ax2.hist(valid_thresholds, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
        ax2.set_title(f'Distribution of Threshold Values\n({num_switches} switches detected)', fontsize=14)
        ax2.set_xlabel(f'{param_name} value', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.axvline(np.mean(valid_thresholds), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(valid_thresholds):.3f}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add legend for heatmap
        gray_patch = mpatches.Patch(color='lightgray', label='No route change')
        color_patch = mpatches.Patch(color='orange', label='Route switches')
        ax1.legend(handles=[gray_patch, color_patch], loc='upper right', fontsize=10)
        
        plt.tight_layout()
        
        # Save figure
        filename = f'parameter_threshold_heatmap_{param_name}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📈 Heatmap saved as '{filename}'")
        
    except ImportError:
        print("⚠️  Matplotlib not available - skipping heatmap visualization")
        print("   Install matplotlib to see threshold visualization: pip install matplotlib")
    except Exception as e:
        print(f"⚠️  Error creating heatmap: {e}")
        import traceback
        traceback.print_exc()

def get_route_paths_for_threshold_analysis(param_name: str, param_value: float, node_pairs: List[Tuple[int, int]]) -> List[Dict]:
    """
    Get actual route paths for threshold analysis
    
    This runs the routing quickly to get edge paths for comparison
    """
    try:
        # Create router with specific parameter value
        router_params = {
            'kappa': 1.0, 'alpha': 1.0, 'beta': 1.0,
            'C': 1.0, 'a': 1.0, 'b': 1.0,
            'force_cpu': True, 'verbose': False
        }
        router_params[param_name] = param_value
        
        router = Router(**router_params)
        
        route_data = []
        for start_node, end_node in node_pairs:
            try:
                results = router.find_routes(start_node, end_node, ['simplest_custom'], verbose=False)
                result_tuple = results.get('simplest_custom')
                
                if result_tuple:
                    node_path, edge_path, metrics = result_tuple
                    if node_path and len(node_path) > 1:
                        route_data.append({
                            'path_edges': edge_path,
                            'path_nodes': node_path,
                            'distance': metrics.geometric_cost
                        })
                    else:
                        route_data.append({'path_edges': None, 'path_nodes': None, 'distance': None})
                else:
                    route_data.append({'path_edges': None, 'path_nodes': None, 'distance': None})
            except Exception as e:
                route_data.append({'path_edges': None, 'path_nodes': None, 'distance': None})
        
        return route_data
        
    except Exception as e:
        print(f"❌ Error in threshold analysis: {e}")
        return []

def store_batch_results(batch_results: List[Dict], test_run_id: str, sweep_param: str = None, sweep_value: float = None):
    """Store batch results to database with optional sweep parameters"""
    if not batch_results:
        return
    
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        # Prepare batch data
        batch_data = []
        for result in batch_results:
            data = (
                test_run_id,
                result['start_node'],
                result['end_node'], 
                result['algorithm'],
                result['success'],
                result['geometric_cost'] if result['success'] else None,
                result['intersections_count'] if result['success'] else None,
                result['directional_affinity'] if result['success'] else None,
                result['angular_confusion'] if result['success'] else None,
                result['runtime_ms'],
                result.get('cognitive_score'),
                json.dumps(result.get('path_nodes', [])) if result['success'] else None,
                json.dumps(result.get('path_edges', [])) if result['success'] else None,
                result.get('relative_geometric_cost'),
                result.get('relative_intersections_count'),
                result.get('relative_directional_affinity'),
                result.get('relative_angular_confusion'),
                result.get('relative_runtime_ms'),
                result.get('relative_cognitive_score'),
                sweep_param,
                sweep_value
            )
            batch_data.append(data)
        
        # Insert batch
        from psycopg2.extras import execute_batch
        execute_batch(
            cur,
            """
            INSERT INTO test_results (
                test_run_id, start_node, end_node, algorithm, success,
                geometric_cost, intersections_count, directional_affinity, 
                angular_confusion, runtime_ms, cognitive_score, 
                path_nodes, path_edges,
                relative_geometric_cost, relative_intersections_count,
                relative_directional_affinity, relative_angular_confusion,
                relative_runtime_ms, relative_cognitive_score,
                sweep_parameter, sweep_value
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            batch_data
        )
        
        conn.commit()
        cur.close()
        conn.close()
        
    except Exception as e:
        print(f"❌ Error storing batch results: {e}")

def test_single_route_with_params(start_node: int, end_node: int, algorithm: str, 
                                 kappa: float, alpha: float, beta: float,
                                 C: float, a: float, b: float, force_cpu: bool = True) -> Dict:
    """Test a single route with specific parameters"""
    try:
        # Create router with parameters
        router = Router(
            kappa=kappa, alpha=alpha, beta=beta,
            C=C, a=a, b=b, 
            force_cpu=force_cpu,
            verbose=False
        )
        
        # Test the route
        start_time = time.time()
        results = router.find_routes(start_node, end_node, [algorithm], verbose=False)
        runtime_ms = (time.time() - start_time) * 1000
        
        # Get the result for our algorithm
        result_tuple = results.get(algorithm)
        
        if result_tuple:
            node_path, edge_path, metrics = result_tuple
            
            # If we have a node path with length > 1, the route was successful
            if node_path and len(node_path) > 1:
                return {
                    'start_node': start_node,
                    'end_node': end_node,
                    'algorithm': algorithm,
                    'success': True,
                    'geometric_cost': metrics.geometric_cost,
                    'intersections_count': metrics.intersections_count,
                    'directional_affinity': metrics.cumulative_directional_affinity,
                    'angular_confusion': metrics.cumulative_angular_confusion,
                    'runtime_ms': runtime_ms,
                    'cognitive_score': getattr(metrics, 'cognitive_score', 0),
                    'path_nodes': node_path,
                    'path_edges': edge_path
                }
            else:
                # Print failure reason for debugging
                print(f"❌ Route failed: {start_node} → {end_node}, algorithm={algorithm}, error={getattr(metrics, 'error', 'Unknown')}")
                return {
                    'start_node': start_node,
                    'end_node': end_node,
                    'algorithm': algorithm,
                    'success': False,
                    'geometric_cost': None,
                    'intersections_count': None,
                    'directional_affinity': None,
                    'angular_confusion': None,
                    'runtime_ms': runtime_ms,
                    'cognitive_score': None,
                    'path_nodes': None,
                    'path_edges': None
                }
        else:
            # No result returned
            print(f"❌ No result returned: {start_node} → {end_node}, algorithm={algorithm}")
            return {
                'start_node': start_node,
                'end_node': end_node,
                'algorithm': algorithm,
                'success': False,
                'geometric_cost': None,
                'intersections_count': None,
                'directional_affinity': None,
                'angular_confusion': None,
                'runtime_ms': runtime_ms,
                'cognitive_score': None,
                'path_nodes': None,
                'path_edges': None
            }
            
    except Exception as e:
        print(f"❌ Exception in route test: {start_node} → {end_node}, algorithm={algorithm}, error={e}")
        return {
            'start_node': start_node,
            'end_node': end_node,
            'algorithm': algorithm,
            'success': False,
            'geometric_cost': None,
            'intersections_count': None,
            'directional_affinity': None,
            'angular_confusion': None,
            'runtime_ms': 0,
            'cognitive_score': None,
            'path_nodes': None,
            'path_edges': None,
            'error': str(e)
        }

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
    
    # Parameter sweep arguments
    parser.add_argument(
        '--sweep',
        type=str,
        choices=['C', 'a', 'b', 'kappa', 'alpha', 'beta'],
        help='Parameter to sweep for testing'
    )
    
    parser.add_argument(
        '--sweep-min',
        type=float,
        default=0.1,
        help='Minimum value for parameter sweep (default: 0.1)'
    )
    
    parser.add_argument(
        '--sweep-max',
        type=float,
        default=2.0,
        help='Maximum value for parameter sweep (default: 2.0)'
    )
    
    parser.add_argument(
        '--sweep-steps',
        type=int,
        default=5,
        help='Number of steps in parameter sweep (default: 5)'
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
    
    # Determine GPU usage - disable for parameter sweeps
    use_gpu = args.gpu and not args.no_gpu and not args.sweep
    
    # Always calculate default costs first (they don't depend on parameters)
    if (use_gpu or args.store_db) and not args.sweep:
        calculate_and_store_default_costs()
    
    # Check if we're doing a parameter sweep
    if args.sweep:
        # Run parameter sweep
        run_parameter_sweep(
            param_name=args.sweep,
            min_value=args.sweep_min,
            max_value=args.sweep_max,
            num_steps=args.sweep_steps,
            base_params=router_params,
            num_tests=args.num_tests,
            store_db=args.store_db,
            num_workers=args.workers,
            batch_size=args.batch_size
        )
    else:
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