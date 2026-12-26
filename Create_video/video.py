import datetime
import json
import time
import urllib.request

# 1. ВПИШИТЕ СЮДА ВАШИ ДАННЫЕ ОДИН РАЗ:
API_URL = "https://routerai.ru/api/v1/videos"
API_KEY = "sk-K21_KlAvpQ5otw6C2bmnkh-SL2nEAUS-"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0"
}

# Скрипт сам спросит промпт и модель прямо в черном окне терминала:
prompt_text = input("Введите промпт для видео (на английском или русском): ")
model_name = input("Нажмите Enter для Kling 3.0 Pro (или впишите ID другой модели, например Seedance): ").strip()
if not model_name:
    model_name = "kwaivgi/kling-v3.0-pro"

data = {
    "model": model_name,
    "prompt": prompt_text,
    "aspect_ratio": "16:9",
    "duration": 5,
    "resolution": "720p"
}

req = urllib.request.Request(
    API_URL,
    data=json.dumps(data).encode("utf-8"),
    headers=headers,
    method="POST"
)

print("Отправляю задачу...")
with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read().decode("utf-8"))

video_id = result.get("id")
if not video_id:
    print("Ошибка:", result)
    exit()

polling_url = result.get("polling_url") or f"{API_URL.rstrip('/')}/{video_id}"

while True:
    time.sleep(10)
    poll_req = urllib.request.Request(polling_url, headers=headers)
    with urllib.request.urlopen(poll_req) as resp:
        status_resp = json.loads(resp.read().decode("utf-8"))
    
    status = status_resp.get("status")
    print("Статус:", status)

    if status in ("succeeded", "completed"):
        video_url = status_resp.get("url") or status_resp.get("video_url") or f"{API_URL.rstrip('/')}/{video_id}/content"
        # Имя файла создается автоматически по текущему времени, чтобы ничего не перезаписать
        filename = f"video_{datetime.datetime.now().strftime('%H-%M-%S')}.mp4"
        dl_req = urllib.request.Request(video_url, headers=headers)
        with urllib.request.urlopen(dl_req) as v_resp, open(filename, "wb") as f:
            f.write(v_resp.read())
        print(f"ГОТОВО! Сохранено на рабочий стол как {filename}")
        break
    elif status in ("failed", "cancelled", "error"):
        print("Ошибка генерации:", status_resp)
        break

