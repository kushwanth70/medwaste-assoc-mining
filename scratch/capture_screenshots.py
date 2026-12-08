"""Script to capture headless Chrome screenshots for all 8 dashboard pages."""

import subprocess
import time
from pathlib import Path

chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
screenshot_dir = Path(r"C:\Users\Krishna\Documents\int396_project\medwaste-assoc-mining\screenshots")
screenshot_dir.mkdir(parents=True, exist_ok=True)

pages = [
    ("01_overview", "Overview"),
    ("02_rule_explorer", "Rule_Explorer"),
    ("03_cooccurrence_network", "Co-occurrence_Network"),
    ("04_department_clusters", "Department_Clusters"),
    ("05_segregation_redesign", "Segregation_Redesign"),
    ("06_contamination_simulator", "Contamination_Simulator"),
    ("07_data_upload", "Data_Upload"),
    ("08_methodology", "Methodology"),
]

for filename, view_param in pages:
    url = f"http://localhost:8501/?view={view_param}"
    output_png = screenshot_dir / f"{filename}.png"
    print(f"Capturing {view_param} -> {output_png.name}...")

    cmd = [
        chrome_path,
        "--headless=new",
        "--hide-scrollbars",
        "--window-size=1600,1050",
        "--virtual-time-budget=6000",
        f"--screenshot={output_png}",
        url,
    ]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if output_png.is_file() and output_png.stat().st_size > 0:
            print(f"  Success: {output_png.name} ({output_png.stat().st_size / 1024:.1f} KB)")
        else:
            print(f"  Warning: File not created or empty. stderr: {res.stderr}")
    except Exception as e:
        print(f"  Error: {e}")

print("Screenshot capture sequence completed.")
