import subprocess
from pathlib import Path

# Configuration
INPUT_PCAP = "Monday-WorkingHours.pcap"
OUTPUT_DIR = Path("partitions")
DURATION = 500  # seconds

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Split PCAP into consecutive time intervals
command = [
    "editcap",
    "-F", "pcap",
    "-i", str(DURATION),
    INPUT_PCAP,
    str(OUTPUT_DIR / "partition.pcap")
]

subprocess.run(command, check=True)

# Display results
files = sorted(OUTPUT_DIR.glob("*.pcap"))

print(f"\nCreated {len(files)} partitions.\n")

for i, file in enumerate(files):
    size_mb = file.stat().st_size / (1024 ** 2)
    print(f"Partition {i + 1}: {file.name} | {size_mb:.2f} MB")

print("\nSplitting completed.")
