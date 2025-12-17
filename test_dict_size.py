import time
import random
import sys

# Test dictionary lookup performance vs size
sizes = [1000, 10000, 100000, 1000000]

for size in sizes:
    # Create dictionary
    d = {(i, i+1, i+2): float(i) for i in range(size)}
    
    # Get memory size
    dict_size_bytes = sys.getsizeof(d)
    
    # Create test keys
    keys = list(d.keys())
    random.shuffle(keys)
    test_keys = keys[:min(10000, size)]
    
    # Test lookup speed
    start = time.time()
    for key in test_keys:
        val = d[key]
    elapsed = (time.time() - start) * 1000
    
    print(f"Dict size: {size:,} entries ({dict_size_bytes/1024/1024:.1f} MB)")
    print(f"  Lookup time for {len(test_keys)} items: {elapsed:.3f}ms")
    print(f"  Per lookup: {elapsed/len(test_keys)*1000:.3f}μs")
    print()
