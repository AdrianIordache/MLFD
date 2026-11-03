#!/bin/bash

# TinyImageNet Data Map Visualization Script
# This script runs the TinyImageNet data map visualization

# Set default paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DEFAULT_JSON="$PROJECT_ROOT/weights/teachers/stage-1/TinyImageNet/exp-37-teacher-cartography_path2confidence.json"

echo "Running TinyImageNet Data Map Visualization..."
echo "Script directory: $SCRIPT_DIR"
echo "Project root: $PROJECT_ROOT"
echo "Looking for JSON file: $DEFAULT_JSON"

# Check if JSON file exists
if [ -f "$DEFAULT_JSON" ]; then
    echo "Found JSON file, running visualization..."
    python3 "$SCRIPT_DIR/visualize_tinyimagenet_datamap.py" \
        --json_file "$DEFAULT_JSON" \
        --sample_size 20000 \
        --output_name "TinyImageNet-DataMap.pdf"
else
    echo "JSON file not found at: $DEFAULT_JSON"
    echo ""
    echo "Usage examples:"
    echo "1. With default settings:"
    echo "   python3 visualize_tinyimagenet_datamap.py --json_file /path/to/your/cartography.json"
    echo ""
    echo "2. With custom sample size and output name:"
    echo "   python3 visualize_tinyimagenet_datamap.py \\"
    echo "       --json_file /path/to/your/cartography.json \\"
    echo "       --sample_size 5000 \\"
    echo "       --output_name custom-datamap.pdf"
    echo ""
    echo "3. Help:"
    echo "   python3 visualize_tinyimagenet_datamap.py --help"
fi
