import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import os
import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video

pipe = None


def load_model():
    global pipe
    if pipe is None:
        status_label.config(text="Загружаю нейросеть в память...", fg="blue")
        print(">>> ЗАГРУЗКА МОДЕЛИ...")

        device_type = "cuda" if torch.cuda.is_available() else "cpu"

        pipe = DiffusionPipeline.from_pretrained(
            "damo-vilab/text-to-video-ms-1.7b",
            torch_dtype=torch.float32,
            variant="fp16"
        )

        pipe.to(device_type)
        pipe.enable_vae_slicing()

        print(f">>> МОДЕЛЬ ЗАГРУЖЕНА! Устройство: {device_type}")


def generate_thread():
    try:
        btn_start.config(state=tk.DISABLED, text="Рисую видео (Жди!)...")
        load_model()

        prompt_text = text_area.get("1.0", tk.END).strip()
        if not prompt_text:
            messagebox.showwarning("Ошибка", "Введите текст на английском!")
            return

        status_label.config(text="Генерация ", fg="red")
        print(f">>> Start generation: {prompt_text}")

        video_frames = pipe(prompt_text, num_frames=16, num_inference_steps=10).frames[0]

        output_file = "my_video.mp4"
        export_to_video(video_frames, output_file, fps=8)

        status_label.config(text=f"Готово! Сохранено: {output_file}", fg="green")
        print(">>> DONE!")

        try:
            os.startfile(output_file)
        except:
            pass

    except Exception as e:
        status_label.config(text="Ошибка!", fg="red")
        messagebox.showerror("Crash", str(e))
        print(e)
    finally:
        btn_start.config(state=tk.NORMAL, text="Создать видео")


def on_click():
    threading.Thread(target=generate_thread).start()


root = tk.Tk()
root.title("Text-to-Video Generator")
root.geometry("500x400")

tk.Label(root, text="Генератор Видео AI", font=("Arial", 16, "bold")).pack(pady=10)

tk.Label(root, text="Опиши видео (на английском):").pack()
text_area = scrolledtext.ScrolledText(root, width=50, height=5, font=("Arial", 10))
text_area.pack(pady=5)
text_area.insert(tk.INSERT, "A panda eating bamboo")

btn_start = tk.Button(root, text="Создать видео ", bg="#4CAF50", fg="white",
                      font=("Arial", 12, "bold"), command=on_click)
btn_start.pack(pady=20, ipadx=20)

status_label = tk.Label(root, text="Модель готова", relief=tk.SUNKEN, anchor=tk.W)
status_label.pack(side=tk.BOTTOM, fill=tk.X)

root.mainloop()