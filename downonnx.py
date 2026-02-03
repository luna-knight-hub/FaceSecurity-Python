import urllib.request

url = "https://github.com"
filename = "models/mobilefacenet.onnx"

print("Đang tải model, vui lòng đợi...")
urllib.request.urlretrieve(url, filename)
print("Tải thành công! Hãy kiểm tra dung lượng file.")
