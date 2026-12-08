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
    el = d.find_element(By.CSS_SELECTOR, '[data-testid="stRadio"]')
    print("ST RADIO HTML:")
    print(el.get_attribute('innerHTML')[:1200])
finally:
    d.quit()
