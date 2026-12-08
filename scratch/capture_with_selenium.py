"""Captures high-resolution rendered screenshots of all 8 Streamlit pages via Selenium with warm-up."""

import time
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

screenshot_dir = Path(r"C:\Users\Krishna\Documents\int396_project\medwaste-assoc-mining\screenshots")
screenshot_dir.mkdir(parents=True, exist_ok=True)

options = Options()
options.add_argument("--headless=new")
options.add_argument("--window-size=1600,1280")
options.add_argument("--disable-gpu")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")
options.binary_location = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

driver = webdriver.Chrome(options=options)

pages = [
    ("01_overview", "Overview", 1200),
    ("02_rule_explorer", "Rule_Explorer", 1200),
    ("03_cooccurrence_network", "Co-occurrence_Network", 1200),
    ("04_department_clusters", "Department_Clusters", 1400),
    ("05_segregation_redesign", "Segregation_Redesign", 1450),
    ("06_contamination_simulator", "Contamination_Simulator", 1200),
    ("07_data_upload", "Data_Upload", 1200),
    ("08_methodology", "Methodology", 1200),
]

try:
    # Warm-up request to establish Streamlit session & websocket connection
    print("Warming up Streamlit session...")
    driver.get("http://localhost:8501/?view=Overview")
    time.sleep(6.0)

    for filename, view_param, height in pages:
        driver.set_window_size(1600, height)
        url = f"http://localhost:8501/?view={view_param}"
        print(f"Loading {view_param} (height={height})...")
        driver.get(url)

        # Allow full DOM, Plotly and font rendering
        time.sleep(4.5)

        out_path = screenshot_dir / f"{filename}.png"
        driver.save_screenshot(str(out_path))
        print(f"  Captured {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")

finally:
    driver.quit()

print("All screenshots successfully captured!")
