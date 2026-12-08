from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
import time

opts = Options()
opts.add_argument('--headless=new')
opts.binary_location = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
d = webdriver.Chrome(options=opts)
try:
    d.get('http://localhost:8501')
    time.sleep(3)
    labels = d.find_elements(By.CSS_SELECTOR, '[data-testid="stSidebar"] div[role="radiogroup"] label')
    print(f"Found {len(labels)} radio labels.")
    for idx, l in enumerate(labels):
        print(f"Label {idx}: text={repr(l.text)}, html={repr(l.get_attribute('innerHTML')[:150])}")
finally:
    d.quit()
