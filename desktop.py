"""Simple desktop interface for NeatDaemon.

The GUI previews every proposed move first. Files are moved only after the
user presses the explicit Apply button.
"""
from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .core import apply_plan, classify_file, is_ignorable, undo_last, wait_until_ready

APP_TITLE = "NeatDaemon"


class NeatDaemonWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("NeatDaemon — File Organizer")
        self.root.geometry("900x620")
        self.root.minsize(720, 480)

        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.plans = []
        self.busy = False

        self.source_var = tk.StringVar(value=str(Path.home() / "Downloads"))
        self.dest_var = tk.StringVar(value=str(Path.home() / "Documents"))
        self.model_var = tk.StringVar(value=os.getenv("NEATDAEMON_MODEL", "gemma3:4b"))
        self.url_var = tk.StringVar(value=os.getenv("NEATDAEMON_BASE_URL", "http://localhost:11434/v1"))
        self.key_var = tk.StringVar(value=os.getenv("NEATDAEMON_API_KEY", "ollama"))
        self.remote_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Готово. Сначала запусти предпросмотр.")

        self._build_ui()
        self.root.after(120, self._poll_events)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        title = ttk.Label(outer, text="NeatDaemon", font=("Segoe UI", 22, "bold"))
        title.pack(anchor="w")
        ttk.Label(
            outer,
            text="Локальный ИИ-органайзер файлов · сначала предпросмотр, потом подтверждение",
        ).pack(anchor="w", pady=(0, 12))

        folders = ttk.LabelFrame(outer, text="Папки", padding=10)
        folders.pack(fill="x")

        self._folder_row(folders, "Откуда:", self.source_var, 0)
        self._folder_row(folders, "Куда:", self.dest_var, 1)

        settings = ttk.LabelFrame(outer, text="Настройки ИИ", padding=10)
        settings.pack(fill="x", pady=10)
        self._setting_row(settings, "Модель:", self.model_var, 0)
        self._setting_row(settings, "API endpoint:", self.url_var, 1)
        self._setting_row(settings, "API key:", self.key_var, 2, show="•")
        ttk.Checkbutton(
            settings,
            text="Разрешить удалённый сервер (имена и выбранное содержимое файлов могут ему отправляться)",
            variable=self.remote_var,
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(0, 10))
        self.preview_button = ttk.Button(actions, text="1. Предпросмотр", command=self.preview)
        self.preview_button.pack(side="left")
        self.apply_button = ttk.Button(actions, text="2. Подтвердить перенос", command=self.apply, state="disabled")
        self.apply_button.pack(side="left", padx=8)
        self.undo_button = ttk.Button(actions, text="Отменить последний перенос", command=self.undo)
        self.undo_button.pack(side="left")

        result_frame = ttk.LabelFrame(outer, text="План сортировки", padding=8)
        result_frame.pack(fill="both", expand=True)
        columns = ("file", "destination", "reason")
        self.tree = ttk.Treeview(result_frame, columns=columns, show="headings", height=12)
        self.tree.heading("file", text="Файл")
        self.tree.heading("destination", text="Новая папка / имя")
        self.tree.heading("reason", text="Объяснение ИИ")
        self.tree.column("file", width=220)
        self.tree.column("destination", width=280)
        self.tree.column("reason", width=300)
        scroll = ttk.Scrollbar(result_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.progress = ttk.Progressbar(outer, mode="indeterminate")
        self.progress.pack(fill="x", pady=(10, 4))
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w")

    def _folder_row(self, parent, label, variable, row) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=8, pady=4)
        ttk.Button(parent, text="Обзор…", command=lambda: self._choose_folder(variable)).grid(row=row, column=2)
        parent.columnconfigure(1, weight=1)

    def _setting_row(self, parent, label, variable, row, show=None) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=variable, show=show).grid(
            row=row, column=1, columnspan=2, sticky="ew", padx=8, pady=3
        )
        parent.columnconfigure(1, weight=1)

    def _choose_folder(self, variable: tk.StringVar) -> None:
        chosen = filedialog.askdirectory(initialdir=variable.get() or str(Path.home()))
        if chosen:
            variable.set(chosen)
            self.plans.clear()
            self.apply_button.configure(state="disabled")

    def _set_busy(self, busy: bool, message: str) -> None:
        self.busy = busy
        self.status_var.set(message)
        state = "disabled" if busy else "normal"
        self.preview_button.configure(state=state)
        self.undo_button.configure(state=state)
        self.apply_button.configure(state="disabled" if busy or not self.plans else "normal")
        if busy:
            self.progress.start(10)
        else:
            self.progress.stop()

    def _validate(self) -> tuple[Path, Path]:
        source = Path(self.source_var.get()).expanduser()
        dest = Path(self.dest_var.get()).expanduser()
        if not source.is_dir():
            raise ValueError("Папка-источник не существует.")
        if source.resolve() == dest.resolve():
            raise ValueError("Папки «Откуда» и «Куда» должны различаться.")
        dest.mkdir(parents=True, exist_ok=True)
        if not self.model_var.get().strip() or not self.url_var.get().strip():
            raise ValueError("Укажи название модели и API endpoint.")
        return source, dest

    def preview(self) -> None:
        if self.busy:
            return
        try:
            source, dest = self._validate()
        except Exception as exc:
            messagebox.showerror(APP_TITLE, str(exc))
            return

        self.plans.clear()
        self.apply_button.configure(state="disabled")
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._set_busy(True, "Анализирую файлы… Ничего не перемещается.")
        threading.Thread(target=self._preview_worker, args=(source, dest), daemon=True).start()

    def _preview_worker(self, source: Path, dest: Path) -> None:
        try:
            files = [
                p for p in sorted(source.iterdir(), key=lambda x: x.name.casefold())
                if not is_ignorable(p)
            ]
            plans = []
            for index, path in enumerate(files, start=1):
                self.events.put(("status", f"Анализ файла {index} из {len(files)}: {path.name}"))
                if not wait_until_ready(path):
                    continue
                plan = classify_file(
                    path, dest,
                    model=self.model_var.get().strip(),
                    base_url=self.url_var.get().strip(),
                    api_key=self.key_var.get(),
                    allow_remote=self.remote_var.get(),
                )
                plans.append(plan)
            self.events.put(("preview_done", plans))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def apply(self) -> None:
        if self.busy or not self.plans:
            return
        if not messagebox.askyesno(
            APP_TITLE,
            f"Переместить {len(self.plans)} файлов согласно показанному плану?\n\n"
            "Убедись, что список выглядит правильно. Можно будет попробовать отменить перемещения.",
        ):
            return
        plans = list(self.plans)
        self._set_busy(True, "Перемещаю подтверждённые файлы…")
        threading.Thread(target=self._apply_worker, args=(plans,), daemon=True).start()

    def _apply_worker(self, plans) -> None:
        results = []
        errors = []
        for plan in plans:
            try:
                final_path = apply_plan(plan, dry_run=False)
                results.append((plan.source.name, str(final_path)))
            except Exception as exc:
                errors.append(f"{plan.source.name}: {exc}")
        self.events.put(("apply_done", (results, errors)))

    def undo(self) -> None:
        if self.busy:
            return
        if not messagebox.askyesno(APP_TITLE, "Попробовать отменить последнее перемещение NeatDaemon?"):
            return
        self._set_busy(True, "Отменяю последнее перемещение…")
        threading.Thread(target=self._undo_worker, daemon=True).start()

    def _undo_worker(self) -> None:
        try:
            result = undo_last(1)
            self.events.put(("undo_done", result))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "status":
                    self.status_var.set(str(payload))
                elif kind == "preview_done":
                    self.plans = payload
                    for plan in self.plans:
                        relative = plan.destination.relative_to(plan.destination_root)
                        self.tree.insert(
                            "", "end",
                            values=(plan.source.name, str(relative), plan.reason),
                        )
                    self._set_busy(False, f"Предпросмотр готов: найдено планов — {len(self.plans)}. Файлы не перемещены.")
                elif kind == "apply_done":
                    results, errors = payload
                    self.plans.clear()
                    self._set_busy(False, f"Готово. Перемещено файлов: {len(results)}.")
                    self.apply_button.configure(state="disabled")
                    if errors:
                        messagebox.showwarning(APP_TITLE, "Некоторые файлы не обработаны:\n\n" + "\n".join(errors[:12]))
                    else:
                        messagebox.showinfo(APP_TITLE, f"Успешно перемещено файлов: {len(results)}.")
                elif kind == "undo_done":
                    self._set_busy(False, f"Отменено перемещений: {len(payload)}.")
                    if payload:
                        messagebox.showinfo(APP_TITLE, f"Восстановлено файлов: {len(payload)}.")
                    else:
                        messagebox.showinfo(APP_TITLE, "Нет перемещений, которые можно отменить.")
                elif kind == "error":
                    self._set_busy(False, "Возникла ошибка. Проверь настройки и подключение к модели.")
                    messagebox.showerror(APP_TITLE, str(payload))
        except queue.Empty:
            pass
        self.root.after(120, self._poll_events)


def main() -> None:
    root = tk.Tk()
    NeatDaemonWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
