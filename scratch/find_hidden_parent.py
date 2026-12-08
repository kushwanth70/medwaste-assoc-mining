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
    p = d.find_element(By.CSS_SELECTOR, '[data-testid="stSidebar"] div[role="radiogroup"] p')
    curr = p
    while curr and curr.tag_name != "body":
        print(f"Tag: {curr.tag_name}, class: {curr.get_attribute('class')[:30]}, display: {curr.value_of_css_property('display')}, vis: {curr.value_of_css_property('visibility')}")
        curr = curr.find_element(By.XPATH, "..")
finally:
    d.quit()
