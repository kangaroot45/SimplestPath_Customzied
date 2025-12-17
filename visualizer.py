#!/usr/bin/env python3
"""
Path Visualizer for Routing Algorithm Results

Visualizes routing paths on a map using stored test results.
Supports both single result visualization and multi-algorithm comparison.
"""

import argparse
import psycopg2
import json
import os
import folium
import webbrowser
import tempfile
from typing import List, Tuple, Dict, Optional
import colorsys
from router import Router

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

# Algorithm colors for visualization
ALGORITHM_COLORS = {
    'dijkstra': '#FF0000',        # Red (255,0,0)
    'a_star': '#FF00FF',          # Magenta  
    'simplest_default': '#00FF00', # Green (0,255,0)
    'simplest_custom': '#0000FF'   # Blue (0,0,255)
}

def get_test_result(result_id: int) -> Optional[Dict]:
    """Get test result by ID from database"""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        cur.execute("""
            SELECT id, test_run_id, start_node, end_node, algorithm, success,
                   path_nodes, path_edges, geometric_cost, intersections_count,
                   directional_affinity, angular_confusion, runtime_ms, 
                   test_parameters, created_at
            FROM test_results
            WHERE id = %s
        """, (result_id,))
        
        result = cur.fetchone()
        if not result:
            return None
            
        return {
            'id': result[0],
            'test_run_id': result[1],
            'start_node': result[2], 
            'end_node': result[3],
            'algorithm': result[4],
            'success': result[5],
            'path_nodes': result[6],
            'path_edges': result[7],
            'geometric_cost': result[8],
            'intersections_count': result[9],
            'directional_affinity': result[10],
            'angular_confusion': result[11],
            'runtime_ms': result[12],
            'test_parameters': result[13],
            'created_at': result[14]
        }
    finally:
        cur.close()
        conn.close()

def get_edge_geometry(cur, edge_ids: List[int]) -> List[List[Tuple[float, float]]]:
    """Get geometries for a list of edge IDs"""
    if not edge_ids:
        return []
    
    # Get edge geometries as coordinate arrays
    cur.execute("""
        SELECT id, ST_AsText(geom) as wkt_geom
        FROM road_network 
        WHERE id = ANY(%s)
        ORDER BY array_position(%s, id)
    """, (edge_ids, edge_ids))
    
    edge_coords = []
    for edge_id, wkt_geom in cur.fetchall():
        if wkt_geom and wkt_geom.startswith('LINESTRING'):
            # Parse LINESTRING(lng lat,lng lat,...) 
            coords_str = wkt_geom.replace('LINESTRING(', '').replace(')', '')
            coords = []
            for coord_pair in coords_str.split(','):
                coord_pair = coord_pair.strip()
                if coord_pair:
                    lng, lat = map(float, coord_pair.split())
                    coords.append((lat, lng))  # folium uses (lat, lng)
            edge_coords.append(coords)
    
    return edge_coords

def get_node_coordinates(cur, node_ids: List[int]) -> Dict[int, Tuple[float, float]]:
    """Get coordinates for node IDs"""
    if not node_ids:
        return {}
    
    cur.execute("""
        SELECT node_id, ST_Y(geom) as lat, ST_X(geom) as lng
        FROM node_features
        WHERE node_id = ANY(%s)
    """, (node_ids,))
    
    node_coords = {}
    for node_id, lat, lng in cur.fetchall():
        if lat and lng:
            node_coords[node_id] = (lat, lng)
    
    return node_coords

def find_closest_node(lat: float, lng: float) -> Optional[int]:
    """Find the closest node to given coordinates using PostGIS"""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        cur.execute("""
            SELECT node_id, ST_Distance(
                geom::geography, 
                ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography
            ) as distance
            FROM node_features
            ORDER BY geom <-> ST_SetSRID(ST_MakePoint(%s, %s), 4326)
            LIMIT 1
        """, (lng, lat, lng, lat))
        
        result = cur.fetchone()
        if result:
            node_id, distance = result
            print(f"  → Found closest node {node_id} at {distance:.1f}m from ({lat}, {lng})")
            return node_id
        else:
            print(f"  ✗ No node found near coordinates ({lat}, {lng})")
            return None
    finally:
        cur.close()
        conn.close()

def create_map_with_path(result: Dict, conn) -> folium.Map:
    """Create a folium map with the path visualization"""
    cur = conn.cursor()
    
    # Parse path data
    if isinstance(result['path_nodes'], str):
        path_nodes = json.loads(result['path_nodes'])
    else:
        path_nodes = result['path_nodes']
    
    if isinstance(result['path_edges'], str):
        path_edges = json.loads(result['path_edges'])
    else:
        path_edges = result['path_edges']
    
    if not path_nodes or not path_edges:
        print(f" L  No valid path data found for result ID {result['id']}")
        return None
    
    # Get node coordinates for centering
    node_coords = get_node_coordinates(cur, [path_nodes[0], path_nodes[-1]])
    
    if not node_coords:
        print(f" L  Could not find coordinates for start/end nodes")
        return None
    
    # Center map on start node
    start_coord = node_coords[path_nodes[0]]
    m = folium.Map(location=start_coord, zoom_start=13)
    
    # Get edge geometries
    edge_geometries = get_edge_geometry(cur, path_edges)
    
    # Color for this algorithm
    color = ALGORITHM_COLORS.get(result['algorithm'], '#666666')
    
    # Add path to map
    for edge_coords in edge_geometries:
        if len(edge_coords) >= 2:
            folium.PolyLine(
                edge_coords,
                color=color,
                weight=5,
                opacity=0.8
            ).add_to(m)
    
    # Add start marker
    if path_nodes[0] in node_coords:
        start_lat, start_lng = node_coords[path_nodes[0]]
        folium.Marker(
            [start_lat, start_lng],
            popup=f"Start: {path_nodes[0]}",
            icon=folium.Icon(color='green', icon='play')
        ).add_to(m)
    
    # Add end marker
    if path_nodes[-1] in node_coords:
        end_lat, end_lng = node_coords[path_nodes[-1]]
        folium.Marker(
            [end_lat, end_lng],
            popup=f"End: {path_nodes[-1]}",
            icon=folium.Icon(color='red', icon='stop')
        ).add_to(m)
    
    # Add legend
    legend_html = f"""
    <div style="position: fixed; 
                top: 10px; right: 10px; width: 300px; height: auto; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:14px; padding: 10px">
    <h4>Route Information</h4>
    <p><strong>Algorithm:</strong> {result['algorithm']}</p>
    <p><strong>Route:</strong> {path_nodes[0]} � {path_nodes[-1]}</p>
    <p><strong>Distance:</strong> {result['geometric_cost']:.1f}m</p>
    <p><strong>Nodes:</strong> {len(path_nodes)}</p>
    <p><strong>Edges:</strong> {len(path_edges)}</p>
    <p><strong>Intersections:</strong> {result['intersections_count']}</p>
    <p><strong>Runtime:</strong> {result['runtime_ms']:.1f}ms</p>
    <p style="color: {color};">  {result['algorithm']}</p>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    
    cur.close()
    return m

def create_comparison_map(results: List[Dict], conn) -> folium.Map:
    """Create a map comparing multiple algorithm results"""
    cur = conn.cursor()
    
    if not results:
        return None
    
    # Get coordinates from first result for centering
    first_result = results[0]
    if isinstance(first_result['path_nodes'], str):
        first_path_nodes = json.loads(first_result['path_nodes'])
    else:
        first_path_nodes = first_result['path_nodes']
    
    node_coords = get_node_coordinates(cur, [first_path_nodes[0], first_path_nodes[-1]])
    
    if not node_coords:
        print(" L Could not find coordinates for start/end nodes")
        return None
    
    # Center map on start node
    start_coord = node_coords[first_path_nodes[0]]
    m = folium.Map(location=start_coord, zoom_start=13)
    
    # Track route info for legend
    route_info = []
    
    # Add each algorithm's path
    for result in results:
        if isinstance(result['path_nodes'], str):
            path_nodes = json.loads(result['path_nodes'])
        else:
            path_nodes = result['path_nodes']
        
        if isinstance(result['path_edges'], str):
            path_edges = json.loads(result['path_edges'])
        else:
            path_edges = result['path_edges']
        
        if not path_nodes or not path_edges:
            continue
        
        # Get edge geometries
        edge_geometries = get_edge_geometry(cur, path_edges)
        
        # Color for this algorithm
        color = ALGORITHM_COLORS.get(result['algorithm'], '#666666')
        
        # Add path to map
        for edge_coords in edge_geometries:
            if len(edge_coords) >= 2:
                folium.PolyLine(
                    edge_coords,
                    color=color,
                    weight=4,
                    opacity=0.7,
                    popup=f"{result['algorithm']}: {result['geometric_cost']:.1f}m"
                ).add_to(m)
        
        # Store route info
        route_info.append({
            'algorithm': result['algorithm'],
            'color': color,
            'distance': result['geometric_cost'],
            'nodes': len(path_nodes),
            'edges': len(path_edges),
            'runtime': result['runtime_ms']
        })
    
    # Add start marker
    if first_path_nodes[0] in node_coords:
        start_lat, start_lng = node_coords[first_path_nodes[0]]
        folium.Marker(
            [start_lat, start_lng],
            popup=f"Start: {first_path_nodes[0]}",
            icon=folium.Icon(color='green', icon='play')
        ).add_to(m)
    
    # Add end marker
    if first_path_nodes[-1] in node_coords:
        end_lat, end_lng = node_coords[first_path_nodes[-1]]
        folium.Marker(
            [end_lat, end_lng],
            popup=f"End: {first_path_nodes[-1]}",
            icon=folium.Icon(color='red', icon='stop')
        ).add_to(m)
    
    # Create comparison legend
    legend_lines = ["<h4>Algorithm Comparison</h4>"]
    legend_lines.append(f"<p><strong>Route:</strong> {first_path_nodes[0]} � {first_path_nodes[-1]}</p>")
    
    for info in route_info:
        legend_lines.append(
            f'<p style="color: {info["color"]};">  {info["algorithm"]}: '
            f'{info["distance"]:.0f}m ({info["nodes"]} nodes, {info["runtime"]:.1f}ms)</p>'
        )
    
    legend_html = f"""
    <div style="position: fixed; 
                top: 10px; right: 10px; width: 350px; height: auto; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:14px; padding: 10px">
    {''.join(legend_lines)}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    
    cur.close()
    return m

def visualize_single_result(result_id: int):
    """Visualize a single test result"""
    print(f"=>  Visualizing test result ID: {result_id}")
    
    result = get_test_result(result_id)
    if not result:
        print(f"L No test result found with ID: {result_id}")
        return
    
    if not result['success']:
        print(f"L Test result ID {result_id} was not successful")
        return
    
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        m = create_map_with_path(result, conn)
        if m:
            # Save to temporary file and open
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
                m.save(f.name)
                print(f"=>  Opening visualization in browser...")
                webbrowser.open(f'file://{f.name}')
                print(f"=>  Map saved to: {f.name}")
        else:
            print("L Failed to create map")
    finally:
        conn.close()

def visualize_algorithm_comparison(dijkstra_id: int = None, a_star_id: int = None, 
                                 simplest_default_id: int = None, simplest_custom_id: int = None):
    """Visualize comparison of multiple algorithms"""
    print(f"=>  Visualizing algorithm comparison")
    
    # Collect results
    results = []
    ids = {
        'dijkstra': dijkstra_id,
        'a_star': a_star_id,
        'simplest_default': simplest_default_id,
        'simplest_custom': simplest_custom_id
    }
    
    for algorithm, result_id in ids.items():
        if result_id is not None:
            result = get_test_result(result_id)
            if result and result['success']:
                results.append(result)
                print(f"  L Loaded {algorithm}: ID {result_id}")
            else:
                print(f"  L Failed to load {algorithm}: ID {result_id}")
    
    if not results:
        print("L No valid results found for comparison")
        return
    
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        m = create_comparison_map(results, conn)
        if m:
            # Save to temporary file and open
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
                m.save(f.name)
                print(f"=>  Opening comparison visualization in browser...")
                webbrowser.open(f'file://{f.name}')
                print(f"=>  Map saved to: {f.name}")
        else:
            print("L Failed to create comparison map")
    finally:
        conn.close()

def calculate_cognitive_scores(router, path_nodes: List[int], path_edges: List[int], 
                              kappa: float, alpha: float, beta: float, C: float,
                              a: float, b: float) -> List[Dict]:
    """Calculate cognitive scores for each intersection in the path"""
    import math
    scores = []
    
    for i in range(1, len(path_nodes) - 1):
        node_id = path_nodes[i]
        from_edge = path_edges[i-1] if i > 0 else None
        to_edge = path_edges[i] if i < len(path_edges) else None
        
        if from_edge and to_edge:
            # Get angle for this transition
            angle_normalized = router.graph.get_segment_angle(node_id, from_edge, to_edge)
            
            if angle_normalized is not None:
                # Calculate directional affinity using CORRECTED formula
                # A_ij = e^(-α * |angle_normalized|^κ)
                # Straight paths (angle≈0) get HIGH affinity, sharp turns get LOW affinity
                turn_magnitude = abs(angle_normalized)
                D_ij = math.pow(turn_magnitude, kappa)
                directional_affinity = math.exp(-alpha * D_ij)
                
                # Old backwards formula for comparison: A_ij = e^(-α * (1 - |angle_normalized|)^κ)
                deviation = max(0.0, 1 - abs(angle_normalized))
                D_ij_old = math.pow(deviation, kappa)
                directional_affinity_old = math.exp(-alpha * D_ij_old)
                
                # Calculate angular confusion
                angular_confusion = 0.0
                if node_id in router.graph.adjacency:
                    for alt_edge_id in router.graph.adjacency[node_id]:
                        if alt_edge_id != from_edge and alt_edge_id != to_edge:
                            angle_i_k = router.graph.get_segment_angle(node_id, from_edge, alt_edge_id)
                            if angle_i_k is not None:
                                angle_diff = abs(angle_normalized - angle_i_k)
                                if angle_diff <= 1.0:
                                    angle_j_k_normalized = angle_diff
                                else:
                                    angle_j_k_normalized = 2.0 - angle_diff
                                
                                angle_magnitude = abs(angle_j_k_normalized)
                                angular_confusion += math.exp(-beta * math.pow(angle_magnitude, kappa))
                
                # Calculate cognitive score using corrected directional affinity
                # Higher affinity means easier to navigate, so subtract more from cost
                cognitive_score = C - a * directional_affinity + b * angular_confusion
                
                # Get node degree for intersection type
                node = router.graph.nodes.get(node_id)
                degree = node.degree if node else 2
                
                scores.append({
                    'node_id': node_id,
                    'index': i,
                    'angle_normalized': angle_normalized,
                    'angle_degrees': abs(angle_normalized) * 180,  # Convert to degrees
                    'directional_affinity': directional_affinity,
                    'directional_affinity_old': directional_affinity_old,
                    'angular_confusion': angular_confusion,
                    'cognitive_score': cognitive_score,
                    'degree': degree
                })
    
    return scores

def visualize_coordinate_route(start_lat: float, start_lng: float, 
                              end_lat: float, end_lng: float,
                              algorithms: List[str] = None,
                              kappa: float = 1.0, alpha: float = 1.0,
                              beta: float = 1.0, C: float = 1.0,
                              a: float = 1.0, b: float = 1.0):
    """Find route between coordinates and visualize"""
    print(f"=>  Finding route from ({start_lat}, {start_lng}) to ({end_lat}, {end_lng})")
    
    # Find closest nodes
    start_node = find_closest_node(start_lat, start_lng)
    end_node = find_closest_node(end_lat, end_lng)
    
    if not start_node or not end_node:
        print("✗ Failed to find nodes near the given coordinates")
        return
    
    # Create router with custom weights (force_cpu=True to use custom parameters)
    print(f"\n=>  Routing from node {start_node} to node {end_node}")
    print(f"    Using weights: kappa={kappa}, alpha={alpha}, beta={beta}, C={C}, a={a}, b={b}")
    router = Router(kappa=kappa, alpha=alpha, beta=beta, C=C, a=a, b=b, verbose=True, force_cpu=True)
    
    if algorithms is None:
        algorithms = ['dijkstra', 'simplest_default', 'simplest_custom']
    
    results = router.find_routes(start_node, end_node, algorithms=algorithms, verbose=True)
    
    # Create map
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        # Get node coordinates for centering
        node_coords = get_node_coordinates(cur, [start_node, end_node])
        
        if not node_coords:
            print("✗ Could not find coordinates for nodes")
            return
        
        # Create map centered on start
        m = folium.Map(location=node_coords[start_node], zoom_start=13)
        
        # Add routes for each algorithm (render in specific order for visibility)
        route_info = []
        # Render order: simplest algorithms first, then dijkstra on top
        render_order = ['simplest_custom', 'simplest_default', 'dijkstra']
        
        # Track cognitive scores for simplest_custom
        scores_to_show = []
        
        for algorithm in render_order:
            if algorithm not in results:
                continue
            node_path, edge_path, metrics = results[algorithm]
            if node_path and edge_path:
                # Get edge geometries
                edge_geometries = get_edge_geometry(cur, edge_path)
                
                # Color for this algorithm
                color = ALGORITHM_COLORS.get(algorithm, '#666666')
                
                # Adjust weight and opacity for better visibility
                weight = 5 if algorithm == 'dijkstra' else 4
                opacity = 0.8 if algorithm == 'dijkstra' else 0.6
                
                # Add path to map
                for edge_coords in edge_geometries:
                    if len(edge_coords) >= 2:
                        folium.PolyLine(
                            edge_coords,
                            color=color,
                            weight=weight,
                            opacity=opacity,
                            popup=f"{algorithm}: {metrics.geometric_cost:.1f}m"
                        ).add_to(m)
                
                # Store route info
                route_info.append({
                    'algorithm': algorithm,
                    'color': color,
                    'distance': metrics.geometric_cost,
                    'nodes': len(node_path),
                    'runtime': metrics.runtime_ms
                })
                
                # Calculate cognitive scores for simplest_custom
                if algorithm == 'simplest_custom':
                    scores_to_show = calculate_cognitive_scores(
                        router, node_path, edge_path,
                        kappa, alpha, beta, C, a, b
                    )
        
        # Add cognitive score markers for intersections
        if scores_to_show:
            # Get coordinates for score nodes
            score_node_ids = [score['node_id'] for score in scores_to_show]
            score_node_coords = get_node_coordinates(cur, score_node_ids)
            
            for score in scores_to_show:
                node_id = score['node_id']
                if node_id in score_node_coords:
                    lat, lng = score_node_coords[node_id]
                    
                    # Determine marker color based on cognitive score (using corrected affinity)
                    # Lower scores are better (easier to navigate)
                    # For straight paths: high affinity -> lower score -> easier
                    # For sharp turns: low affinity -> higher score -> harder
                    if score['cognitive_score'] < C * 0.3:
                        marker_color = '#00AA00'  # Green - easy
                    elif score['cognitive_score'] < C * 0.7:
                        marker_color = '#FFA500'  # Orange - moderate
                    else:
                        marker_color = '#FF0000'  # Red - difficult
                    
                    # Create detailed popup text
                    popup_html = f"""
                    <div style="font-family: monospace; font-size: 12px;">
                        <b>Node {node_id}</b><br>
                        <b>Turn Angle:</b> {score['angle_degrees']:.1f}°<br>
                        <hr style="margin: 5px 0;">
                        <b>Dir. Affinity (fixed):</b> {score['directional_affinity']:.3f}<br>
                        <b>Dir. Affinity (old):</b> {score['directional_affinity_old']:.3f}<br>
                        <b>Angular Confusion:</b> {score['angular_confusion']:.3f}<br>
                        <b>Cognitive Score:</b> {score['cognitive_score']:.2f}<br>
                        <hr style="margin: 5px 0;">
                        <b>Intersection Type:</b> {score['degree']}-way
                    </div>
                    """
                    
                    # Add circle marker with popup
                    folium.CircleMarker(
                        location=[lat, lng],
                        radius=6,
                        popup=folium.Popup(popup_html, max_width=250),
                        color='black',
                        fillColor=marker_color,
                        fillOpacity=0.7,
                        weight=1
                    ).add_to(m)
        
        # Add markers for original coordinates
        folium.Marker(
            [start_lat, start_lng],
            popup=f"Start coordinates\nNode: {start_node}",
            icon=folium.Icon(color='green', icon='play')
        ).add_to(m)
        
        folium.Marker(
            [end_lat, end_lng],
            popup=f"End coordinates\nNode: {end_node}",
            icon=folium.Icon(color='red', icon='stop')
        ).add_to(m)
        
        # Add markers for actual nodes if different from coordinates
        if start_node in node_coords:
            lat, lng = node_coords[start_node]
            if abs(lat - start_lat) > 0.0001 or abs(lng - start_lng) > 0.0001:
                folium.CircleMarker(
                    [lat, lng],
                    radius=5,
                    popup=f"Start node: {start_node}",
                    color='green',
                    fill=True
                ).add_to(m)
        
        if end_node in node_coords:
            lat, lng = node_coords[end_node]
            if abs(lat - end_lat) > 0.0001 or abs(lng - end_lng) > 0.0001:
                folium.CircleMarker(
                    [lat, lng],
                    radius=5,
                    popup=f"End node: {end_node}",
                    color='red',
                    fill=True
                ).add_to(m)
        
        # Create legend
        legend_lines = ["<h4>Coordinate-based Routing</h4>"]
        legend_lines.append(f"<p><strong>Start:</strong> ({start_lat:.6f}, {start_lng:.6f})</p>")
        legend_lines.append(f"<p><strong>End:</strong> ({end_lat:.6f}, {end_lng:.6f})</p>")
        legend_lines.append(f"<p><strong>Nodes:</strong> {start_node} → {end_node}</p>")
        
        # Show weights if non-default
        non_default = []
        if kappa != 1.0: non_default.append(f"κ={kappa}")
        if alpha != 1.0: non_default.append(f"α={alpha}")
        if beta != 1.0: non_default.append(f"β={beta}")
        if C != 1.0: non_default.append(f"C={C}")
        if a != 1.0: non_default.append(f"a={a}")
        if b != 1.0: non_default.append(f"b={b}")
        if non_default:
            legend_lines.append(f"<p><strong>Weights:</strong> {', '.join(non_default)}</p>")
        
        legend_lines.append("<hr>")
        
        for info in route_info:
            legend_lines.append(
                f'<p style="color: {info["color"]};">● {info["algorithm"]}: '
                f'{info["distance"]:.0f}m ({info["nodes"]} nodes, {info["runtime"]:.1f}ms)</p>'
            )
        
        # Add cognitive score legend if scores are shown
        if scores_to_show:
            legend_lines.append("<hr>")
            legend_lines.append("<p><strong>Cognitive Scores (corrected):</strong></p>")
            legend_lines.append('<p style="font-size: 12px;">● <span style="color: #00AA00;">Green</span>: Easy (straight paths)</p>')
            legend_lines.append('<p style="font-size: 12px;">● <span style="color: #FFA500;">Orange</span>: Moderate turns</p>')
            legend_lines.append('<p style="font-size: 12px;">● <span style="color: #FF0000;">Red</span>: Sharp turns/complex</p>')
            legend_lines.append('<p style="font-size: 11px;"><i>Click markers for details. Using corrected affinity formula.</i></p>')
        
        legend_html = f"""
        <div style="position: fixed; 
                    top: 10px; right: 10px; width: 350px; height: auto; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        {''.join(legend_lines)}
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))
        
        # Save and open map
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
            m.save(f.name)
            print(f"\n=>  Opening visualization in browser...")
            webbrowser.open(f'file://{f.name}')
            print(f"=>  Map saved to: {f.name}")
    
    finally:
        cur.close()
        conn.close()

def list_recent_results(limit: int = 10):
    """List recent test results for reference"""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    try:
        cur.execute("""
            SELECT id, algorithm, start_node, end_node, success, 
                   geometric_cost, runtime_ms, created_at
            FROM test_results
            ORDER BY created_at DESC
            LIMIT %s
        """, (limit,))
        
        results = cur.fetchall()
        
        if not results:
            print("=� No test results found in database")
            return
        
        print(f"=� Recent Test Results (last {limit}):")
        print("=" * 80)
        print(f"{'ID':<4} {'Algorithm':<15} {'Route':<15} {'Success':<8} {'Distance':<10} {'Runtime':<10} {'Created':<19}")
        print("-" * 80)
        
        for row in results:
            result_id, algorithm, start_node, end_node, success, distance, runtime, created = row
            success_str = "S" if success else "L"
            distance_str = f"{distance:.0f}m" if distance else "N/A"
            runtime_str = f"{runtime:.1f}ms" if runtime else "N/A"
            created_str = created.strftime("%Y-%m-%d %H:%M:%S") if created else "N/A"
            route_str = f"{start_node}→{end_node}"
            
            print(f"{result_id:<4} {algorithm:<15} {route_str:<15} {success_str:<8} {distance_str:<10} {runtime_str:<10} {created_str:<19}")
    
    finally:
        cur.close()
        conn.close()

def main():
    """Main function with CLI argument parsing"""
    parser = argparse.ArgumentParser(
        description="Visualize routing algorithm paths on a map using test results"
    )
    
    parser.add_argument(
        '--id',
        type=int,
        help='Visualize a single test result by ID'
    )
    
    parser.add_argument(
        '--dijkstra',
        type=int,
        help='Test result ID for Dijkstra algorithm (for comparison)'
    )
    
    parser.add_argument(
        '--a-star',
        type=int,
        help='Test result ID for A* algorithm (for comparison)'
    )
    
    parser.add_argument(
        '--simplest-default',
        type=int,
        help='Test result ID for Simplest Default algorithm (for comparison)'
    )
    
    parser.add_argument(
        '--simplest-custom',
        type=int,
        help='Test result ID for Simplest Custom algorithm (for comparison)'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List recent test results'
    )
    
    parser.add_argument(
        '--start-latitude',
        type=float,
        help='Starting point latitude for coordinate-based routing'
    )
    
    parser.add_argument(
        '--start-longitude',
        type=float,
        help='Starting point longitude for coordinate-based routing'
    )
    
    parser.add_argument(
        '--end-latitude',
        type=float,
        help='Ending point latitude for coordinate-based routing'
    )
    
    parser.add_argument(
        '--end-longitude',
        type=float,
        help='Ending point longitude for coordinate-based routing'
    )
    
    # Routing weight parameters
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
        dest='C',
        help='Weight for simplest path cost (default: 1.0)'
    )
    
    parser.add_argument(
        '--a',
        type=float,
        default=1.0,
        dest='a',
        help='Weight for directional affinity in customized algorithm (default: 1.0)'
    )
    
    parser.add_argument(
        '--b',
        type=float,
        default=1.0,
        dest='b',
        help='Weight for angular confusion in customized algorithm (default: 1.0)'
    )
    
    args = parser.parse_args()
    
    try:
        # Check if all coordinate arguments are provided
        coord_args = [args.start_latitude, args.start_longitude, 
                     args.end_latitude, args.end_longitude]
        
        if args.list:
            list_recent_results()
        elif all(arg is not None for arg in coord_args):
            # Coordinate-based routing with custom weights
            print(f"Debug - Weight parameters: kappa={args.kappa}, alpha={args.alpha}, beta={args.beta}, C={args.C}, a={args.a}, b={args.b}")
            visualize_coordinate_route(
                args.start_latitude, args.start_longitude,
                args.end_latitude, args.end_longitude,
                kappa=args.kappa, alpha=args.alpha, beta=args.beta,
                C=args.C, a=args.a, b=args.b
            )
        elif any(arg is not None for arg in coord_args):
            # Partial coordinates provided - error
            print("✗ Error: All coordinate arguments must be provided together")
            print("  Required: --start-latitude, --start-longitude, --end-latitude, --end-longitude")
        elif args.id:
            visualize_single_result(args.id)
        elif any([args.dijkstra, getattr(args, 'a_star', None), 
                 getattr(args, 'simplest_default', None), 
                 getattr(args, 'simplest_custom', None)]):
            visualize_algorithm_comparison(
                dijkstra_id=args.dijkstra,
                a_star_id=getattr(args, 'a_star', None),
                simplest_default_id=getattr(args, 'simplest_default', None),
                simplest_custom_id=getattr(args, 'simplest_custom', None)
            )
        else:
            print("=>  Path Visualizer")
            print("Usage examples:")
            print("  python visualizer.py --list                    # List recent results")
            print("  python visualizer.py --id 123                  # Visualize single result") 
            print("  python visualizer.py --dijkstra 1 --a-star 2   # Compare algorithms")
            print("  python visualizer.py --dijkstra 1 --a-star 2 --simplest-default 3 --simplest-custom 4")
            print("\nCoordinate-based routing:")
            print("  python visualizer.py --start-latitude 37.5665 --start-longitude 126.9780 \\")
            print("                       --end-latitude 37.5172 --end-longitude 127.0473")
    
    except KeyboardInterrupt:
        print("\nL Visualization interrupted by user")
    except Exception as e:
        print(f"\nL Visualization failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()