# Test if we actually need all those transitions
import psycopg2
import os

DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'simplest_custom'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': 'postgres'
}

conn = psycopg2.connect(**DB_CONFIG)
cur = conn.cursor()

# Check how many transitions are actually used in a typical route
cur.execute("""
    SELECT COUNT(DISTINCT node_id) as unique_nodes
    FROM segment_angles
""")
print(f"Unique nodes with transitions: {cur.fetchone()[0]:,}")

# Check average transitions per node
cur.execute("""
    SELECT node_id, COUNT(*) as num_transitions
    FROM segment_angles
    GROUP BY node_id
    ORDER BY num_transitions DESC
    LIMIT 10
""")
print("\nNodes with most transitions:")
for node_id, count in cur.fetchall():
    print(f"  Node {node_id}: {count} transitions")

cur.execute("""
    SELECT AVG(transition_count)::int as avg, 
           MAX(transition_count) as max,
           MIN(transition_count) as min
    FROM (
        SELECT node_id, COUNT(*) as transition_count
        FROM segment_angles
        GROUP BY node_id
    ) t
""")
avg, max_t, min_t = cur.fetchone()
print(f"\nTransitions per node: avg={avg}, max={max_t}, min={min_t}")

cur.close()
conn.close()
