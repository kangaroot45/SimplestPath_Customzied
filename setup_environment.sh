#!/bin/bash
set -e

echo "🚀 Setting up environment for build_network.py"

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is required but not installed. Please install Docker first."
    exit 1
fi

if ! command -v docker compose &> /dev/null; then
    echo "❌ Docker Compose is required but not installed. Please install Docker Compose first."
    exit 1
fi

# Check if NVIDIA Docker runtime is available (optional, for GPU support)
if docker run --rm --gpus all nvidia/cuda:12.6-runtime-ubuntu22.04 nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU support detected"
    GPU_AVAILABLE=true
else
    echo "⚠️  GPU support not available, will use CPU fallback"
    GPU_AVAILABLE=false
fi

# Install Python dependencies
echo "📦 Installing Python dependencies..."
pip3 install --upgrade pip
pip3 install numpy psycopg2-binary tqdm

# Install GPU dependencies if available
if [ "$GPU_AVAILABLE" = true ]; then
    echo "🎯 Installing GPU dependencies..."
    pip3 install cupy-cuda12x
else
    echo "ℹ️  Skipping GPU dependencies (not available)"
fi

# Start PostgreSQL database
echo "🗄️  Starting PostgreSQL database with PostGIS..."
docker compose up -d postgres

# Wait for database to be ready
echo "⏳ Waiting for database to initialize..."
sleep 15

# Test database connection
echo "🔍 Testing database connection..."
python3 -c "
import psycopg2
try:
    # Replace the placeholders with actual connection parameters
    conn = psycopg2.connect(
        host='.',
        port='.',
        database='.',
        user='.',
        password='.'
    )
    print('✅ Database connection successful')
    conn.close()
except Exception as e:
    print(f'❌ Database connection failed: {e}')
    exit(1)
"

echo "✅ Environment setup complete!"
echo ""
echo "📋 Next steps:"
echo "  1. Run the network import:"
echo "     python3 build_network.py --clean --file walk_network.json"
echo ""
echo "  2. For future scripts (e.g., simplest_path.py):"
echo "     - Database will be persistent and accessible at localhost:5432"
echo "     - Use same connection parameters in other scripts"
echo ""
echo "  3. To stop the database:"
echo "     docker-compose down"
echo ""
echo "  4. To view database logs:"
echo "     docker-compose logs postgres"