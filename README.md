# Leaderboard Watch

Real-time leaderboard monitoring for iQuHACK 2026 quantum computing competition.

## Features

- Fetches live submissions from competition API
- Tracks team performance across 11 challenges
- Generates Pareto frontier visualizations
- Exports data to CSV

## Usage

```bash
# Install dependencies
pip install requests matplotlib pandas numpy

# Set API key
export IQUHACK_API_KEY=your_api_key

# Run the monitor
python watch.py

# Analyze results
python analyze_front.py
```

## Output

- `data/` - CSV files with submission data
- `plots/` - Generated visualizations
