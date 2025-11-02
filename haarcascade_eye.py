import urllib.request

url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml"
filename = "haarcascade_eye.xml"

urllib.request.urlretrieve(url, filename)
print("Dosya indirildi:", filename)
