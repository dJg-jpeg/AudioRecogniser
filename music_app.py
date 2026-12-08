import os
import shutil
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import librosa
import librosa.display
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from music_core import MusicRecognizerCore


class MusicRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎼 Music Recognizer Pro")
        self.root.geometry("1000x600")
        self.root.configure(bg="#f0f0f0")

        try:
            icon_path = os.path.join(os.path.dirname(__file__), "icon.ico")
            if os.path.exists(icon_path):
                self.root.iconbitmap(icon_path)
        except Exception:
            pass

        self.theme = "light"
        self.setup_theme()

        self.core = MusicRecognizerCore()

        self.style = ttk.Style()
        self.style.configure("TButton", font=("Segoe UI", 10))
        self.style.configure("TLabel", font=("Segoe UI", 10))

        control_frame = ttk.LabelFrame(root, text="Керування", padding=10)
        control_frame.pack(fill="x", padx=10, pady=10)

        self.button = ttk.Button(
            control_frame, text="🎵 Розпізнати пісню", command=self.load_file
        )
        self.button.pack(side="left", padx=5)

        self.add_button = ttk.Button(
            control_frame, text="➕ Додати трек у базу", command=self.add_track
        )
        self.add_button.pack(side="left", padx=5)

        self.delete_button = ttk.Button(
            control_frame, text="🗑 Видалити трек з бази", command=self.delete_track
        )
        self.delete_button.pack(side="left", padx=5)

        self.theme_button = ttk.Button(
            control_frame, text="🌗 Змінити тему", command=self.toggle_theme
        )
        self.theme_button.pack(side="right", padx=5)

        self.progress = ttk.Progressbar(root, mode="indeterminate")
        self.progress.pack(fill="x", padx=10, pady=(0, 10))

        info_result_frame = ttk.Frame(root)
        info_result_frame.pack(fill="x", padx=10, pady=5)

        info_frame = ttk.LabelFrame(
            info_result_frame, text="Інформація про трек", padding=10
        )
        info_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))
        self.info_label = ttk.Label(info_frame, text="", justify="left", wraplength=460)
        self.info_label.pack(anchor="w")

        result_frame = ttk.LabelFrame(info_result_frame, text="Результат", padding=10)
        result_frame.pack(side="right", fill="both", expand=True, padx=(5, 0))
        self.result = ttk.Label(result_frame, text="", justify="left", wraplength=460)
        self.result.pack(anchor="w")

        ttk.Separator(root, orient="horizontal").pack(fill="x", pady=5)

        tab_frame = ttk.Notebook(root)
        tab_frame.pack(fill="both", expand=True, padx=10, pady=10)

        tab_spec = ttk.Frame(tab_frame)
        tab_l2 = ttk.Frame(tab_frame)
        tab_wave = ttk.Frame(tab_frame)
        tab_comp = ttk.Frame(tab_frame)

        tab_frame.add(tab_spec, text="🎛 Спектрограма")
        tab_frame.add(tab_l2, text="📈 Графік L2")
        tab_frame.add(tab_wave, text="📉 Waveform")
        tab_frame.add(tab_comp, text="🔁 Порівняння")

        self.image_label = ttk.Label(tab_spec)
        self.image_label.pack(pady=5)

        self.graph_label = ttk.Label(tab_l2)
        self.graph_label.pack(pady=5)

        self.waveform_label = ttk.Label(tab_wave)
        self.waveform_label.pack(pady=5)

        self.compare_label = ttk.Label(tab_comp)
        self.compare_label.pack(pady=5)

    def setup_theme(self):
        if self.theme == "dark":
            self.root.tk.call("set", "tk::theme", "clam")
            self.root.configure(bg="#2e2e2e")
            self.style = ttk.Style()
            self.style.theme_use("clam")
            self.style.configure("TLabel", background="#2e2e2e", foreground="white")
            self.style.configure("TFrame", background="#2e2e2e")
            self.style.configure("TButton", background="#444", foreground="white")
        else:
            self.root.tk.call("set", "tk::theme", "default")
            self.root.configure(bg="#f0f0f0")
            self.style = ttk.Style()
            self.style.theme_use("default")

    def toggle_theme(self):
        self.theme = "dark" if self.theme == "light" else "light"
        self.setup_theme()

    def load_file(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Audio Files", "*.wav *.mp3 *.flac")]
        )
        if not file_path:
            return
        self.progress.start()
        threading.Thread(
            target=self.process_file, args=(file_path,), daemon=True
        ).start()

    def process_file(self, file_path):
        try:
            top, avg_d = self.core.recognize_file(file_path)
            if not top:
                self.result.config(text="Не знайдено відповідностей")
                return

            name = top[0][0]
            distance = avg_d[name]
            confidence = self.get_confidence_level(distance)

            y, sr = librosa.load(file_path, sr=22050)
            duration = len(y) / sr
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            ext = os.path.splitext(file_path)[1].lower()
            quality = self.get_quality_estimate(y)

            info_text = (
                f"📁 Формат: {ext.upper()[1:]}, Частота: {sr} Гц\n"
                f"🕒 Тривалість: {duration:.2f} сек, Розмір: {size_mb:.2f} МБ\n"
                f"📊 Якість сигналу: {quality}"
            )
            self.info_label.config(text=info_text)

            msg = f"🎵 Найкращий результат: {name}\n"
            msg += f"   - L2-відстань: {distance:.4f}\n"
            msg += f"   - Рівень довіри: {confidence}\n"
            self.result.config(text=msg)

            self.display_spectrogram(y, sr, self.image_label)
            self.display_waveform(y, sr)
            self.display_l2_plot(file_path)
            self.display_comparison_spectrogram(file_path, name)

        except Exception as e:
            messagebox.showerror("Помилка", str(e))
        finally:
            self.root.after(0, lambda: self.progress.stop())

    def add_track(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Audio Files", "*.wav *.mp3 *.flac")]
        )
        if not file_path:
            return

        self.progress.start()
        threading.Thread(
            target=self._process_add_track, args=(file_path,), daemon=True
        ).start()

    def _process_add_track(self, file_path):
        try:
            file_name = os.path.basename(file_path)
            dest_path = os.path.join("tracks", file_name)
            if not os.path.exists(dest_path):
                shutil.copy(file_path, dest_path)
            added = self.core.add_track_to_index(dest_path)
            if added:
                messagebox.showinfo(
                    "Успіх", f"Трек '{file_name}' додано до бази та проіндексовано."
                )
            else:
                messagebox.showinfo(
                    "Увага", f"Трек '{file_name}' вже є в базі або не має даних."
                )
        except Exception as e:
            messagebox.showerror("Помилка", str(e))
        finally:
            self.root.after(0, lambda: self.progress.stop())

    def delete_track(self):
        if not self.core.database:
            messagebox.showinfo("Інформація", "База треків порожня.")
            return

        # Створюємо нове вікно
        window = tk.Toplevel(self.root)
        window.title("Видалення треку")
        window.geometry("300x300")
        window.resizable(False, False)

        ttk.Label(window, text="Виберіть трек для видалення:").pack(pady=10)

        listbox = tk.Listbox(window, height=10)
        listbox.pack(fill="both", expand=True, padx=10)

        for name in sorted(self.core.database.keys()):
            listbox.insert(tk.END, name)

        def confirm_delete():
            selected = listbox.curselection()
            if not selected:
                messagebox.showinfo("Інформація", "Будь ласка, виберіть трек.")
                return
            track_name = listbox.get(selected[0])
            if messagebox.askyesno(
                "Підтвердження", f"Ви дійсно хочете видалити '{track_name}'?"
            ):
                success = self.core.remove_track_from_index(track_name)
                if success:
                    messagebox.showinfo("Успіх", f"Трек '{track_name}' видалено.")
                    window.destroy()
                else:
                    messagebox.showerror(
                        "Помилка", f"Не вдалося видалити '{track_name}'."
                    )

        delete_button = ttk.Button(window, text="🗑 Видалити", command=confirm_delete)
        delete_button.pack(pady=10)

    def get_confidence_level(self, distance):
        if distance < 0.05:
            return "🎯 Дуже точно"
        elif distance < 0.1:
            return "✅ Доволі точно"
        elif distance < 0.15:
            return "⚠️ Не зовсім точно"
        else:
            return "❌ Неточно"

    def get_quality_estimate(self, y):
        energy = librosa.feature.rms(y=y)[0]
        ratio = np.count_nonzero(energy > 0.01) / len(energy)
        if ratio > 0.8:
            return "Висока"
        elif ratio > 0.5:
            return "Середня"
        else:
            return "Низька"

    def display_spectrogram(self, y, sr, _):
        fig = Figure(figsize=(6, 3), dpi=100, facecolor=self.root["bg"])
        ax = fig.add_subplot(111)
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        img = librosa.display.specshow(
            D, sr=sr, x_axis="time", y_axis="log", cmap="magma", ax=ax
        )
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set_title("Спектрограма")
        fig.tight_layout()
        self.show_interactive_plot(fig, "image_label")

    def display_waveform(self, y, sr):
        fig = Figure(figsize=(6, 2), dpi=100, facecolor=self.root["bg"])
        ax = fig.add_subplot(111)
        librosa.display.waveshow(y, sr=sr, ax=ax)
        ax.set_title("Амплітудна форма (Waveform)")
        fig.tight_layout()
        self.show_interactive_plot(fig, "waveform_label")

    def display_l2_plot(self, file_path):
        y, sr = librosa.load(file_path, sr=22050, mono=True)
        duration_sec = len(y) / sr
        window_sec = min(15.0, max(3.0, duration_sec * 0.6))
        hop_sec = window_sec * 0.5
        n_samples_window = int(sr * window_sec)
        n_samples_hop = int(sr * hop_sec)
        distances = []
        for start in range(0, max(len(y) - n_samples_window + 1, 1), n_samples_hop):
            y_win = y[start : start + n_samples_window]
            feat = self.core.extract_features(y_win, sr)
            feat = feat.reshape(1, -1)
            feat = feat / (np.linalg.norm(feat) + 1e-8)
            D, _ = self.core.index.search(feat.astype("float32"), k=1)
            distances.append(D[0][0])

        fig = Figure(figsize=(6, 2.5), dpi=100, facecolor=self.root["bg"])
        ax = fig.add_subplot(111)
        ax.plot(distances, marker="o", color="teal")
        ax.set_title("L2-відстань по сегментах")
        ax.set_xlabel("Сегмент")
        ax.set_ylabel("L2")
        fig.tight_layout()
        self.show_interactive_plot(fig, "graph_label")

    def display_comparison_spectrogram(self, file_path, matched_name):
        ref_path = self.core.database.get(matched_name)
        if not ref_path:
            return

        y_ref, sr = librosa.load(ref_path, sr=22050)
        y_query, _ = librosa.load(file_path, sr=22050)

        fig = Figure(figsize=(6, 4), dpi=100, facecolor=self.root["bg"])
        ax1 = fig.add_subplot(211)
        img1 = librosa.display.specshow(
            librosa.amplitude_to_db(np.abs(librosa.stft(y_query)), ref=np.max),
            sr=sr,
            x_axis="time",
            y_axis="log",
            ax=ax1,
        )
        ax1.set_title("Спектрограма: Запит")

        ax2 = fig.add_subplot(212)
        img2 = librosa.display.specshow(
            librosa.amplitude_to_db(np.abs(librosa.stft(y_ref)), ref=np.max),
            sr=sr,
            x_axis="time",
            y_axis="log",
            ax=ax2,
        )
        ax2.set_title("Спектрограма: Зразок")

        fig.tight_layout()
        self.show_interactive_plot(fig, "compare_label")

    def show_interactive_plot(self, fig, target_frame_attr):
        # Знищити попередній Canvas/Toolbar (якщо є)
        old_canvas = getattr(self, f"{target_frame_attr}_canvas", None)
        if old_canvas:
            old_canvas.get_tk_widget().destroy()
        old_toolbar = getattr(self, f"{target_frame_attr}_toolbar", None)
        if old_toolbar:
            old_toolbar.destroy()

        # Колір фону з теми
        bg_color = self.root["bg"]
        fig.patch.set_facecolor(bg_color)

        # Створити Canvas
        canvas = FigureCanvasTkAgg(fig, master=getattr(self, target_frame_attr))
        canvas.draw()
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True, padx=5, pady=(5, 0))

        # Тулбар
        toolbar = NavigationToolbar2Tk(canvas, getattr(self, target_frame_attr))
        toolbar.update()
        toolbar.pack(side="bottom", fill="x", pady=(0, 5))

        # Зберегти
        setattr(self, f"{target_frame_attr}_canvas", canvas)
        setattr(self, f"{target_frame_attr}_toolbar", toolbar)


if __name__ == "__main__":
    root = tk.Tk()
    app = MusicRecognizerApp(root)
    root.mainloop()
