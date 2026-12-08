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
    p_tags = d.find_elements(By.CSS_SELECTOR, '[data-testid="stSidebar"] div[role="radiogroup"] p')
    print(f"Found {len(p_tags)} p tags in radiogroup:")
    for p in p_tags:
        print("  Text:", repr(p.text), "| is_displayed:", p.is_displayed(), "| color:", p.value_of_css_property("color"), "| font-size:", p.value_of_css_property("font-size"))
finally:
    d.quit()
