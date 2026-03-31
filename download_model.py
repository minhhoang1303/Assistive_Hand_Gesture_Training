import urllib.request
import os

url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
filename = "hand_landmarker.task"

print(f"Downloading {url}...")
try:
    urllib.request.urlretrieve(url, filename)
    print(f"Successfully downloaded {filename}")
except Exception as e:
    print(f"Error downloading: {e}")
