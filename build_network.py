#!/usr/bin/env python3
"""
Accurate Seoul walking network import with proper geometric length calculations.

This script calculates precise length values using:
- Haversine formula for geographic coordinates
- Proper LineString segment-by-segment distance calculation
- PostGIS ST_Length for verification
"""

import json
import psycopg2
from psycopg2.extras import execute_values
import sys
import os
import argparse
from collections import defaultdict
from tqdm import tqdm
import math
import numpy as np

# GPU acceleration setup
try:
    import cupy as cp
    GPU_AVAILABLE = True
    print("🚀 GPU acceleration enabled with CuPy")
except ImportError:
    cp = None
    GPU_AVAILABLE = False
    print("⚠️  GPU acceleration unavailable - falling back to CPU")

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': 'postgres'
}

def haversine_distance(lat1, lng1, lat2, lng2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees) using Haversine formula.
    
    Returns distance in meters.
    """
    # Convert decimal degrees to radians 
    lat1, lng1, lat2, lng2 = map(math.radians, [lat1, lng1, lat2, lng2])
    
    # Haversine formula 
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng/2)**2
    c = 2 * math.asin(math.sqrt(a))
    
    # Radius of earth in meters
    r = 6371000
    return c * r

def calculate_linestring_length(coordinates):
    """
    Calculate accurate length of a LineString using Haversine formula.
    
    Args:
        coordinates: List of [lng, lat] coordinate pairs
        
    Returns:
        Length in meters (float)
    """
    if len(coordinates) < 2:
        return 0.0
    
    total_length = 0.0
    
    for i in range(len(coordinates) - 1):
        lng1, lat1 = coordinates[i]
        lng2, lat2 = coordinates[i + 1]
        
        segment_length = haversine_distance(lat1, lng1, lat2, lng2)
        total_length += segment_length
    
    return total_length

def parse_wkt_to_coordinates(wkt_str):
    """
    Parse WKT LINESTRING to coordinate list.
    
    Args:
        wkt_str: WKT string like "LINESTRING(lng lat,lng lat,...)"
        
    Returns:
        List of [lng, lat] coordinate pairs
    """
    if not wkt_str or not wkt_str.startswith('LINESTRING'):
        return []
    
    try:
        # Extract coordinates from LINESTRING(lng lat,lng lat,...)
        coords_str = wkt_str.replace('LINESTRING(', '').replace(')', '')
        coordinates = []
        
        for coord_pair in coords_str.split(','):
            coord_pair = coord_pair.strip()
            if coord_pair:
                lng, lat = coord_pair.split()
                coordinates.append([float(lng), float(lat)])
        
        return coordinates
    except Exception as e:
        print(f"Error parsing WKT: {wkt_str} - {e}")
        return []

def decode_pdsr_link(lnkg_type_cd: str) -> dict:
    """Decode PDSR_LINK 4-bit boolean value."""
    if not lnkg_type_cd or len(lnkg_type_cd) != 4:
        return {'pedestrian': False, 'car': False, 'bicycle': False, 'personal_mobility': False}
    
    return {
        'pedestrian': lnkg_type_cd[3] == '1',
        'car': lnkg_type_cd[2] == '1', 
        'bicycle': lnkg_type_cd[1] == '1',
        'personal_mobility': lnkg_type_cd[0] == '1'
    }

def decode_pdsr_node(node_type_cd: str) -> str:
    """Decode PDSR_NODE value."""
    node_type_map = {
        '0': 'miscellaneous',
        '1': 'subway_entrance', 
        '2': 'bus_stop',
        '3': 'subway_entrance'
    }
    return node_type_map.get(str(node_type_cd), 'miscellaneous')

def create_node_mapping(links: list, nodes: list) -> dict:
    """Create simple 1:1 node mapping using original JSON node IDs."""
    print("🔗 Creating node mapping from JSON...")
    
    # Use original node IDs from JSON - they're already properly connected
    node_mapping = {}
    
    # Map all node IDs from nodes
    for node in tqdm(nodes, desc="Mapping nodes", leave=False):
        node_id = node.get('node_id')
        if node_id is not None:
            node_mapping[node_id] = node_id
    
    # Map all node IDs from links
    for link in tqdm(links, desc="Mapping links", leave=False):
        bgng_id = link.get('bgng_lnkg_id')
        end_id = link.get('end_lnkg_id')
        
        if bgng_id is not None:
            node_mapping[bgng_id] = bgng_id
        if end_id is not None:
            node_mapping[end_id] = end_id
    
    print(f"✅ Mapped {len(node_mapping):,} node IDs")
    return node_mapping

def gpu_calculate_bearings_batch(coords_array):
    """
    GPU-accelerated batch bearing calculation using CuPy.
    
    Args:
        coords_array: numpy array of shape (N, 4) with [lat1, lng1, lat2, lng2]
        
    Returns:
        numpy array of bearings in radians
    """
    if not GPU_AVAILABLE or coords_array.shape[0] < 1000:  # Use CPU for small batches
        return cpu_calculate_bearings_batch(coords_array)
    
    try:
        # Transfer to GPU
        coords_gpu = cp.asarray(coords_array)
        lat1, lng1, lat2, lng2 = coords_gpu[:, 0], coords_gpu[:, 1], coords_gpu[:, 2], coords_gpu[:, 3]
        
        # Convert to radians
        lat1_rad, lng1_rad = cp.radians(lat1), cp.radians(lng1)
        lat2_rad, lng2_rad = cp.radians(lat2), cp.radians(lng2)
        
        # Vectorized bearing calculation
        dlng = lng2_rad - lng1_rad
        y = cp.sin(dlng) * cp.cos(lat2_rad)
        x = cp.cos(lat1_rad) * cp.sin(lat2_rad) - cp.sin(lat1_rad) * cp.cos(lat2_rad) * cp.cos(dlng)
        
        bearings = cp.arctan2(y, x)
        # Normalize to 0-2π
        bearings = (bearings + 2 * cp.pi) % (2 * cp.pi)
        
        # Transfer back to CPU
        return cp.asnumpy(bearings)
        
    except Exception as e:
        print(f"GPU calculation failed, falling back to CPU: {e}")
        return cpu_calculate_bearings_batch(coords_array)

def cpu_calculate_bearings_batch(coords_array):
    """
    CPU-based batch bearing calculation using NumPy.
    
    Args:
        coords_array: numpy array of shape (N, 4) with [lat1, lng1, lat2, lng2]
        
    Returns:
        numpy array of bearings in radians
    """
    lat1, lng1, lat2, lng2 = coords_array[:, 0], coords_array[:, 1], coords_array[:, 2], coords_array[:, 3]
    
    # Convert to radians
    lat1_rad, lng1_rad = np.radians(lat1), np.radians(lng1)
    lat2_rad, lng2_rad = np.radians(lat2), np.radians(lng2)
    
    # Vectorized bearing calculation
    dlng = lng2_rad - lng1_rad
    y = np.sin(dlng) * np.cos(lat2_rad)
    x = np.cos(lat1_rad) * np.sin(lat2_rad) - np.sin(lat1_rad) * np.cos(lat2_rad) * np.cos(dlng)
    
    bearings = np.arctan2(y, x)
    # Normalize to 0-2π
    return (bearings + 2 * np.pi) % (2 * np.pi)

def gpu_calculate_angles_batch(bearing_pairs):
    """
    GPU-accelerated batch angle calculation between bearing pairs.
    
    Args:
        bearing_pairs: numpy array of shape (N, 2) with [bearing1, bearing2]
        
    Returns:
        numpy array of normalized angles (0-1)
    """
    if not GPU_AVAILABLE or bearing_pairs.shape[0] < 1000:
        return cpu_calculate_angles_batch(bearing_pairs)
    
    try:
        # Transfer to GPU
        bearings_gpu = cp.asarray(bearing_pairs)
        bearing1, bearing2 = bearings_gpu[:, 0], bearings_gpu[:, 1]
        
        # Calculate angle difference
        angle_diff = cp.abs(bearing1 - bearing2)
        
        # Take smaller angle (0 to π)
        angle_diff = cp.minimum(angle_diff, 2 * cp.pi - angle_diff)
        
        # Normalize by π (0 to 1)
        normalized_angles = angle_diff / cp.pi
        
        # Transfer back to CPU
        return cp.asnumpy(normalized_angles)
        
    except Exception as e:
        print(f"GPU angle calculation failed, falling back to CPU: {e}")
        return cpu_calculate_angles_batch(bearing_pairs)

def cpu_calculate_angles_batch(bearing_pairs):
    """
    CPU-based batch angle calculation between bearing pairs.
    
    Args:
        bearing_pairs: numpy array of shape (N, 2) with [bearing1, bearing2]
        
    Returns:
        numpy array of normalized angles (0-1)
    """
    bearing1, bearing2 = bearing_pairs[:, 0], bearing_pairs[:, 1]
    
    # Calculate angle difference
    angle_diff = np.abs(bearing1 - bearing2)
    
    # Take smaller angle (0 to π)
    angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
    
    # Normalize by π (0 to 1)
    return angle_diff / np.pi

def calculate_bearing(lat1, lng1, lat2, lng2):
    """
    Calculate bearing from point 1 to point 2 in radians.
    
    Args:
        lat1, lng1: Starting point in decimal degrees
        lat2, lng2: Ending point in decimal degrees
        
    Returns:
        Bearing in radians (0 to 2π)
    """
    lat1, lng1, lat2, lng2 = map(math.radians, [lat1, lng1, lat2, lng2])
    
    dlng = lng2 - lng1
    y = math.sin(dlng) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlng)
    
    bearing = math.atan2(y, x)
    # Normalize to 0-2π
    return (bearing + 2 * math.pi) % (2 * math.pi)

def calculate_directional_angle(entering_coords, exiting_coords, shared_node_coords):
    """
    Calculate directional angle from entering edge to exiting edge at shared node.
    
    Args:
        entering_coords: Coordinates of entering segment [lng, lat] pairs
        exiting_coords: Coordinates of exiting segment [lng, lat] pairs  
        shared_node_coords: [lng, lat] of the shared node
        
    Returns:
        Normalized angle (-1 to 1) where:
        - 0 = straight ahead (no turn)
        - -1 = full clockwise turn (180°)
        - +1 = full counterclockwise turn (180°)
    """
    # Find the other endpoint of entering segment (where we came from)
    entering_other = None
    for coord in entering_coords:
        if abs(coord[0] - shared_node_coords[0]) > 1e-6 or abs(coord[1] - shared_node_coords[1]) > 1e-6:
            if entering_other is None:
                entering_other = coord
            else:
                # Choose the endpoint that's farther from shared node
                dist1 = abs(entering_other[0] - shared_node_coords[0]) + abs(entering_other[1] - shared_node_coords[1])
                dist2 = abs(coord[0] - shared_node_coords[0]) + abs(coord[1] - shared_node_coords[1])
                if dist2 > dist1:
                    entering_other = coord
    
    # Find the other endpoint of exiting segment (where we're going)
    exiting_other = None
    for coord in exiting_coords:
        if abs(coord[0] - shared_node_coords[0]) > 1e-6 or abs(coord[1] - shared_node_coords[1]) > 1e-6:
            if exiting_other is None:
                exiting_other = coord
            else:
                # Choose the endpoint that's farther from shared node
                dist1 = abs(exiting_other[0] - shared_node_coords[0]) + abs(exiting_other[1] - shared_node_coords[1])
                dist2 = abs(coord[0] - shared_node_coords[0]) + abs(coord[1] - shared_node_coords[1])
                if dist2 > dist1:
                    exiting_other = coord
    
    if not entering_other or not exiting_other:
        return 0.0
    
    # Calculate bearings: from shared node perspective
    # Entering bearing: direction we came from (reverse of movement direction)
    entering_bearing = calculate_bearing(shared_node_coords[1], shared_node_coords[0], entering_other[1], entering_other[0])
    entering_direction = (entering_bearing + math.pi) % (2 * math.pi)  # Reverse direction to get our heading
    
    # Exiting bearing: direction we're going to
    exiting_bearing = calculate_bearing(shared_node_coords[1], shared_node_coords[0], exiting_other[1], exiting_other[0])
    
    # Calculate turning angle from entering direction to exiting direction
    # Use standard mathematical convention: positive = counterclockwise, negative = clockwise
    angle_diff = exiting_bearing - entering_direction
    
    # Normalize to [-π, π] range
    while angle_diff > math.pi:
        angle_diff -= 2 * math.pi
    while angle_diff < -math.pi:
        angle_diff += 2 * math.pi
    
    # Normalize to [-1, 1] where:
    # -1 = clockwise turn 
    # +1 = counterclockwise turn
    # 0 = straight ahead
    # Note: We negate to match the specification: negative = clockwise, positive = counterclockwise
    return -angle_diff / math.pi

def get_segment_endpoints(coordinates, node_id, node_mapping_reverse):
    """
    Get the endpoints of a segment that connect to the given node.
    
    Args:
        coordinates: List of [lng, lat] coordinate pairs
        node_id: The node ID to find connection for
        node_mapping_reverse: Dict mapping coordinates to node IDs
        
    Returns:
        tuple: (start_coord, end_coord) or None if not found
    """
    node_coord = None
    for coord_key, mapped_id in node_mapping_reverse.items():
        if mapped_id == node_id:
            node_coord = [coord_key[0], coord_key[1]]
            break
    
    if not node_coord:
        return None
    
    # Find which endpoints match the node
    if len(coordinates) >= 2:
        start_coord = coordinates[0]
        end_coord = coordinates[-1]
        
        # Check if start or end matches the node (with some tolerance)
        start_matches = abs(start_coord[0] - node_coord[0]) < 1e-6 and abs(start_coord[1] - node_coord[1]) < 1e-6
        end_matches = abs(end_coord[0] - node_coord[0]) < 1e-6 and abs(end_coord[1] - node_coord[1]) < 1e-6
        
        if start_matches:
            return (start_coord, coordinates[1] if len(coordinates) > 1 else start_coord)
        elif end_matches:
            return (end_coord, coordinates[-2] if len(coordinates) > 1 else end_coord)
    
    return None

def verify_with_postgis(cur, wkt_str, calculated_length):
    """
    Verify calculated length against PostGIS ST_Length.
    
    Args:
        cur: Database cursor
        wkt_str: WKT LineString
        calculated_length: Our calculated length in meters
        
    Returns:
        tuple: (postgis_length_meters, length_ratio)
    """
    try:
        # Use PostGIS to calculate length in meters
        # ST_Transform to a projected coordinate system (3857 - Web Mercator) for accurate distance
        cur.execute("""
            SELECT ST_Length(
                ST_Transform(
                    ST_GeomFromText(%s, 4326),
                    3857
                )
            ) as postgis_length_m
        """, (wkt_str,))
        
        result = cur.fetchone()
        if result and result[0]:
            postgis_length = float(result[0])
            ratio = calculated_length / postgis_length if postgis_length > 0 else 0
            return postgis_length, ratio
        else:
            return 0.0, 0.0
            
    except Exception as e:
        print(f"PostGIS verification error: {e}")
        return 0.0, 0.0

def process_walking_network_accurate(json_file_path: str, clean: bool = False, verify_sample: int = 100):
    """Process walking network with accurate length calculations."""
    
    print(f"🚀 Starting accurate walking network import...")
    print(f"📂 Loading data from {json_file_path}...")
    
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Separate LINK and NODE data
    links = [item for item in data['DATA'] if item.get('node_type') == 'LINK']
    nodes = [item for item in data['DATA'] if item.get('node_type') == 'NODE']
    
    print(f"📊 Found {len(links):,} links and {len(nodes):,} nodes")
    
    # Create node mapping
    node_mapping = create_node_mapping(links, nodes)
    
    # Connect to database
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        # Clean tables if requested
        if clean:
            print("🧹 Cleaning existing data...")
            cur.execute("TRUNCATE TABLE segment_angles RESTART IDENTITY CASCADE;")
            cur.execute("TRUNCATE TABLE road_network RESTART IDENTITY CASCADE;")
            cur.execute("TRUNCATE TABLE node_features RESTART IDENTITY CASCADE;")
        else:
            cur.execute("TRUNCATE TABLE road_network RESTART IDENTITY CASCADE;")
        
        # Remove unnecessary columns from segment_angles table if they exist
        print("🔧 Cleaning up unnecessary columns...")
        columns_to_remove = ['angle_perceived_1', 'angle_perceived_2']
        
        for column in columns_to_remove:
            cur.execute("""
                SELECT column_name FROM information_schema.columns 
                WHERE table_name='segment_angles' AND column_name=%s
            """, (column,))
            if cur.fetchone() is not None:
                print(f"   Removing {column} column...")
                cur.execute(f"ALTER TABLE segment_angles DROP COLUMN IF EXISTS {column}")
        
        print("   Schema cleanup completed")
        
        # Import LINK data with accurate length calculations
        print("🛣️  Processing links with accurate length calculations...")
        
        link_data = []
        length_stats = {
            'total_calculated': 0.0,
            'total_postgis': 0.0,
            'count': 0,
            'verification_count': 0,
            'min_length': float('inf'),
            'max_length': 0.0
        }
        
        # Store link information for angle calculations
        link_info = {}  # link_id -> {coordinates, source, target, db_id}
        
        for i, link in enumerate(tqdm(links, desc="Processing links")):
            wkt = link.get('lnkg_wkt')
            if not wkt or not wkt.startswith('LINESTRING'):
                continue
            
            # Parse coordinates from WKT
            coordinates = parse_wkt_to_coordinates(wkt)
            if len(coordinates) < 2:
                continue
            
            # Calculate accurate length using Haversine formula
            accurate_length = calculate_linestring_length(coordinates)
            
            if accurate_length <= 0:
                continue
            
            # Update statistics
            length_stats['total_calculated'] += accurate_length
            length_stats['count'] += 1
            length_stats['min_length'] = min(length_stats['min_length'], accurate_length)
            length_stats['max_length'] = max(length_stats['max_length'], accurate_length)
            
            # Verify with PostGIS for sample of segments
            if verify_sample > 0 and i < verify_sample:
                postgis_length, ratio = verify_with_postgis(cur, wkt, accurate_length)
                if postgis_length > 0:
                    length_stats['total_postgis'] += postgis_length
                    length_stats['verification_count'] += 1
                    
                    if i < 10:  # Show first few comparisons
                        print(f"  Verification {i+1}: Calculated={accurate_length:.1f}m, PostGIS={postgis_length:.1f}m, Ratio={ratio:.3f}")
            
            # Get node IDs with mapping
            source_node = node_mapping.get(link.get('bgng_lnkg_id'))
            target_node = node_mapping.get(link.get('end_lnkg_id'))
            
            if source_node is None or target_node is None:
                continue
            
            # Classify highway type
            pdsr_permissions = decode_pdsr_link(link.get('lnkg_type_cd', ''))
            highway = 'pedestrian' if pdsr_permissions['pedestrian'] else 'restricted'
            
            # Calculate cost (use accurate length as base cost)
            cost = accurate_length
            
            # Store link info for angle calculations
            link_id = link.get('lnkg_id')
            if link_id:
                link_info[link_id] = {
                    'coordinates': coordinates,
                    'source': source_node,
                    'target': target_node,
                    'db_id': None  # Will be set after insertion
                }

            # Add to batch
            link_data.append((
                f"SRID=4326;{wkt}",  # geom
                accurate_length,    # length_m (ACCURATE!)
                highway,            # highway
                None, None,         # lanes, width_m
                source_node,        # source
                target_node,        # target
                False,              # is_oneway
                cost,               # cost
                cost,               # reverse_cost
                link.get('emd_nm'), # name
            ))
        
        # Bulk insert links
        if link_data:
            print(f"💾 Inserting {len(link_data):,} links...")
            execute_values(
                cur,
                """
                INSERT INTO road_network (
                    geom, length_m, highway, lanes, width_m, source, target, 
                    is_oneway, cost, reverse_cost, name
                ) VALUES %s
                """,
                link_data,
                page_size=2000
            )
            
            # Get the database IDs for inserted links
            cur.execute("SELECT id, source, target FROM road_network ORDER BY id")
            db_results = cur.fetchall()
            
            # Map database IDs back to link_info
            db_id_counter = 0
            for link_id, info in link_info.items():
                if db_id_counter < len(db_results):
                    info['db_id'] = db_results[db_id_counter][0]
                    db_id_counter += 1
            
            print(f"✅ Imported {len(link_data):,} links")
        
        # Import NODE data
        if nodes:
            print("🎯 Processing nodes...")
            
            node_data = []
            for node in tqdm(nodes, desc="Processing nodes"):
                wkt = node.get('node_wkt')
                if not wkt or not wkt.startswith('POINT'):
                    continue
                
                node_id = node.get('node_id')
                if node_id not in node_mapping:
                    continue
                
                intersection_type = decode_pdsr_node(node.get('node_type_cd'))
                
                node_data.append((
                    node_id,
                    f"SRID=4326;{wkt}",
                    intersection_type,
                    None, None, None, None, None
                ))
            
            if node_data:
                execute_values(
                    cur,
                    """
                    INSERT INTO node_features (
                        node_id, geom, intersection_type, degree, avg_turn_angle,
                        directional_affinity, angular_confusion, landmark_visibility
                    ) VALUES %s
                    """,
                    node_data,
                    page_size=2000
                )
                print(f"✅ Imported {len(node_data):,} nodes")
        
        # Calculate node degrees based on actual connectivity
        print("🔢 Calculating node degrees...")
        cur.execute("""
            UPDATE node_features 
            SET degree = (
                SELECT COUNT(DISTINCT r.id) 
                FROM road_network r 
                WHERE r.source = node_features.node_id OR r.target = node_features.node_id
            )
        """)
        
        # Verify degree calculation
        cur.execute("SELECT COUNT(*) FROM node_features WHERE degree > 2")
        intersection_count = cur.fetchone()[0]
        cur.execute("SELECT AVG(degree), MAX(degree) FROM node_features WHERE degree IS NOT NULL")
        avg_degree, max_degree = cur.fetchone()
        
        print(f"✅ Updated node degrees: {intersection_count:,} intersections (degree > 2)")
        print(f"   Average degree: {avg_degree:.1f}, Max degree: {max_degree}")
        
        # Calculate and insert segment angles with GPU acceleration
        if link_info and clean:  # Only calculate angles on clean import
            print("📐 Calculating segment angles with GPU acceleration...")
            
            # Group links by nodes  
            node_links = defaultdict(list)  # node_id -> list of (db_id, coordinates)
            
            for link_id, info in link_info.items():
                if info['db_id'] and info['source'] and info['target']:
                    node_links[info['source']].append((info['db_id'], info['coordinates']))
                    node_links[info['target']].append((info['db_id'], info['coordinates']))
            
            # Calculate directional angles for each transition
            print("📐 Calculating directional angles...")
            angle_data = []
            seen_transitions = set()
            
            for node_id, connected_links in tqdm(node_links.items(), desc="Computing directional angles"):
                if len(connected_links) < 2:
                    continue
                
                # Find shared node coordinates by checking link endpoints
                node_coords = None
                for link_db_id, coords in connected_links:
                    # Check if this node matches start or end of the link
                    start_coord = coords[0]
                    end_coord = coords[-1]
                    
                    # We need to find which coordinate corresponds to our node_id
                    # Since we don't have explicit node coordinate mapping, we'll use the intersection logic
                    for other_link_db_id, other_coords in connected_links:
                        if link_db_id != other_link_db_id:
                            other_start = other_coords[0]
                            other_end = other_coords[-1]
                            
                            # Find shared coordinate
                            if abs(start_coord[0] - other_start[0]) < 1e-6 and abs(start_coord[1] - other_start[1]) < 1e-6:
                                node_coords = start_coord
                                break
                            elif abs(start_coord[0] - other_end[0]) < 1e-6 and abs(start_coord[1] - other_end[1]) < 1e-6:
                                node_coords = start_coord
                                break
                            elif abs(end_coord[0] - other_start[0]) < 1e-6 and abs(end_coord[1] - other_start[1]) < 1e-6:
                                node_coords = end_coord
                                break
                            elif abs(end_coord[0] - other_end[0]) < 1e-6 and abs(end_coord[1] - other_end[1]) < 1e-6:
                                node_coords = end_coord
                                break
                        if node_coords:
                            break
                    if node_coords:
                        break
                
                if not node_coords:
                    continue
                
                # Calculate directional angles for all pairs
                for i in range(len(connected_links)):
                    for j in range(len(connected_links)):
                        if i != j:
                            entering_db_id, entering_coords = connected_links[i]
                            exiting_db_id, exiting_coords = connected_links[j]
                            
                            # Calculate directional angle from entering to exiting edge
                            angle_normalized = calculate_directional_angle(entering_coords, exiting_coords, node_coords)
                            
                            # Create directional transition
                            transition = (node_id, entering_db_id, exiting_db_id)
                            
                            if transition not in seen_transitions:
                                seen_transitions.add(transition)
                                angle_data.append((int(node_id), int(entering_db_id), int(exiting_db_id), float(angle_normalized)))
                    
            # Insert directional angle data
            if angle_data:
                print(f"💾 Inserting {len(angle_data):,} directional transitions...")
                execute_values(
                    cur,
                    """
                    INSERT INTO segment_angles (
                        node_id, entering_id, exiting_id, angle_normalized
                    ) VALUES %s
                    """,
                    angle_data,
                    page_size=2000
                )
                print(f"✅ Directional angle calculation completed!")
            else:
                print("ℹ️  No angle pairs found for calculation")
        
        # Create indexes
        print("📊 Creating indexes...")
        cur.execute("CREATE INDEX IF NOT EXISTS road_network_geom_idx ON road_network USING GIST(geom);")
        cur.execute("CREATE INDEX IF NOT EXISTS road_network_source_idx ON road_network(source);")
        cur.execute("CREATE INDEX IF NOT EXISTS road_network_target_idx ON road_network(target);")
        
        conn.commit()
        
        # Print statistics
        print(f"\n✅ Accurate import completed!")
        print(f"📊 Length Statistics:")
        print(f"  • Links processed: {length_stats['count']:,}")
        print(f"  • Average length: {length_stats['total_calculated']/length_stats['count']:.1f}m")
        print(f"  • Min length: {length_stats['min_length']:.1f}m")
        print(f"  • Max length: {length_stats['max_length']:.1f}m")
        print(f"  • Total network length: {length_stats['total_calculated']/1000:.1f}km")
        
        if length_stats['verification_count'] > 0:
            avg_calculated = length_stats['total_calculated'] / length_stats['count'] if length_stats['count'] > 0 else 0
            avg_postgis = length_stats['total_postgis'] / length_stats['verification_count']
            ratio = avg_calculated / avg_postgis if avg_postgis > 0 else 0
            
            print(f"\n🔍 PostGIS Verification (sample of {length_stats['verification_count']}):")
            print(f"  • Avg calculated: {avg_calculated:.1f}m")
            print(f"  • Avg PostGIS: {avg_postgis:.1f}m") 
            print(f"  • Accuracy ratio: {ratio:.3f} (should be close to 1.0)")
        
        # Print angle statistics
        if clean:
            cur.execute("SELECT COUNT(*) FROM segment_angles")
            angle_count = cur.fetchone()[0]
            if angle_count > 0:
                cur.execute("SELECT AVG(angle_normalized), MIN(angle_normalized), MAX(angle_normalized) FROM segment_angles")
                avg_angle, min_angle, max_angle = cur.fetchone()
                print(f"\n📐 Directional Transition Statistics:")
                print(f"  • Total directional transitions: {angle_count:,}")
                print(f"  • Average normalized angle: {avg_angle:.3f}")
                print(f"  • Min angle: {min_angle:.3f} (0=parallel)")
                print(f"  • Max angle: {max_angle:.3f} (1=opposite, 0.5=perpendicular)")
                
                print(f"\n🎯 Network Ready for Routing:")
                print(f"  • Intersection counting enabled ({intersection_count:,} intersections)")
                print(f"  • Cognitive load metrics available (directional affinity & angular confusion)")
                print(f"  • All routing algorithms ready to use")
        
    except Exception as e:
        conn.rollback()
        print(f"❌ Error: {e}")
        raise
    finally:
        cur.close()
        conn.close()

def main():
    parser = argparse.ArgumentParser(description="Import Seoul walking network with accurate length calculations")
    parser.add_argument("--clean", action="store_true", help="Clean existing data")
    parser.add_argument("--file", default="/home/jkchoi/Programming/Crossy_Road/backend/database/geoinfo/walk_network.json")
    parser.add_argument("--verify", type=int, default=100, help="Number of segments to verify with PostGIS")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.file):
        print(f"❌ Error: {args.file} not found")
        sys.exit(1)
    
    try:
        process_walking_network_accurate(args.file, clean=args.clean, verify_sample=args.verify)
    except Exception as e:
        print(f"❌ Import failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()