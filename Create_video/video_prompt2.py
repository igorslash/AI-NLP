import datetime
import json
import time
import urllib.request

# 1. ВПИШИТЕ СЮДА ВАШИ ДАННЫЕ ОДИН РАЗ:
API_URL = "https://ВАШ_ДОМЕН/api/v1/videos"
API_KEY = "ВАШ_КЛЮЧ"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0"
}

model_name = input("Нажмите Enter для Kling 3.0 Pro (или впишите ID другой модели, например Seedance): ").strip()
if not model_name:
    model_name = "kwaivgi/kling-v3.0-pro"

print("\nВставляйте промпты по одному и после каждого нажимайте Enter.")
print("Когда введете все нужные промпты, просто нажмите Enter на пустой строке, чтобы начать генерацию:\n")

prompts = []
while True:
    p = input(f"Промпт #{len(prompts) + 1}: ").strip()
    if not p:
        break
    prompts.append(p)

if not prompts:
    print("Вы не ввели ни одного промпта. Выход.")
    exit()

print(f"\nПринято задач: {len(prompts)}. Начинаю генерацию по очереди...\n")

for i, prompt_text in enumerate(prompts, start=1):
    print(f"=== Видео {i} из {len(prompts)} ===")
    data = {
        "model": model_name,
        "prompt": prompt_text,
        "aspect_ratio": "16:9",
        "duration": 5,
        "resolution": "720p"
    }

    try:
        req = urllib.request.Request(API_URL, data=json.dumps(data).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        video_id = result.get("id")
        if not video_id:
            print("Ошибка запуска:", result)
            continue

        polling_url = result.get("polling_url") or f"{API_URL.rstrip('/')}/{video_id}"

        while True:
            time.sleep(10)
            poll_req = urllib.request.Request(polling_url, headers=headers)
            with urllib.request.urlopen(poll_req) as resp:
                status_resp = json.loads(resp.read().decode("utf-8"))

            status = status_resp.get("status")
            print(f"Видео {i}/{len(prompts)} — статус: {status}")

            if status in ("succeeded", "completed"):
                video_url = status_resp.get("url") or status_resp.get("video_url") or f"{API_URL.rstrip('/')}/{video_id}/content"
                timestamp = datetime.datetime.now().strftime("%H-%M-%S")
                filename = f"video_{i:02d}_{timestamp}.mp4"
                dl_req = urllib.request.Request(video_url, headers=headers)
                with urllib.request.urlopen(dl_req) as v_resp, open(filename, "wb") as f:
                    f.write(v_resp.read())
                print(f"ГОТОВО! Сохранено как {filename}\n")
                break
            elif status in ("failed", "cancelled", "error"):
                print(f"Ошибка при создании видео {i}:", status_resp)
                break
    except Exception as e:
        print(f"Сбой при обработке видео {i}:", e)

print("Все видео готовы! Ищите их на рабочем столе.")
