import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import time
from typing import Optional
from subtitle_stack import SubtitleStackManager, SubtitleLine, SubtitleState
from asr_recognizer import (
    create_recognizer, 
    BaseASRRecognizer, 
    ASRConfig, 
    HAS_FUNASR, 
    HAS_PYAUDIO,
    check_dependencies
)


class SubtitleDisplayCanvas(tk.Canvas):
    LINE_HEIGHT = 60
    PADDING = 30
    FONT_SIZE = 28
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.text_items: list = []
        
    def update_display(self, lines: list[SubtitleLine]):
        for item in self.text_items:
            self.delete(item)
        self.text_items.clear()
        
        canvas_width = self.winfo_width()
        canvas_height = self.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1 or len(lines) == 0:
            return
        
        num_lines = len(lines)
        
        for display_idx, line in enumerate(reversed(lines)):
            opacity = line.opacity
            if opacity <= 0.01:
                continue
            
            y = canvas_height - self.PADDING - (display_idx + 1) * self.LINE_HEIGHT
            
            r = int(255 * opacity)
            g = int(255 * opacity)
            b = int(255 * opacity)
            color = f'#{r:02x}{g:02x}{b:02x}'
            
            shadow_offset = 2
            shadow_opacity = opacity * 0.9
            shadow_r = int(0 * shadow_opacity)
            shadow_g = int(0 * shadow_opacity)
            shadow_b = int(0 * shadow_opacity)
            shadow_color = f'#{shadow_r:02x}{shadow_g:02x}{shadow_b:02x}'
            
            shadow_item = self.create_text(
                canvas_width // 2 + shadow_offset,
                y + shadow_offset,
                text=line.text,
                font=('Microsoft YaHei UI', self.FONT_SIZE, 'bold'),
                fill=shadow_color,
                justify='center',
                width=canvas_width - self.PADDING * 4
            )
            self.text_items.append(shadow_item)
            
            text_item = self.create_text(
                canvas_width // 2,
                y,
                text=line.text,
                font=('Microsoft YaHei UI', self.FONT_SIZE, 'bold'),
                fill=color,
                justify='center',
                width=canvas_width - self.PADDING * 4
            )
            self.text_items.append(text_item)


class IntegratedSubtitleApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("实时字幕系统 - 历史行堆叠效果")
        self.root.geometry("1000x500")
        self.root.minsize(800, 400)
        self.root.configure(bg='#0d0d1a')
        self.root.attributes('-topmost', True)
        
        self.subtitle_manager = SubtitleStackManager()
        self.recognizer: Optional[BaseASRRecognizer] = None
        self.partial_text: str = ""
        
        self._setup_ui()
        
        self.subtitle_manager.start_animation_loop()
        self.root.after(100, self._update_display)
        
    def _setup_ui(self):
        main_frame = tk.Frame(self.root, bg='#0d0d1a')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        title_label = tk.Label(
            main_frame,
            text="实时字幕显示 - 最多保留3行，新行从底部向上推动旧行",
            font=('Microsoft YaHei UI', 11, 'bold'),
            fg='#66aaff',
            bg='#0d0d1a'
        )
        title_label.pack(pady=(0, 10))
        
        canvas_frame = tk.Frame(main_frame, bg='#0a0a15', relief=tk.SUNKEN, bd=2)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = SubtitleDisplayCanvas(
            canvas_frame,
            bg='#050510',
            highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        control_frame = tk.Frame(main_frame, bg='#0d0d1a')
        control_frame.pack(fill=tk.X, pady=(15, 0))
        
        input_frame = tk.Frame(control_frame, bg='#0d0d1a')
        input_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(
            input_frame,
            text="手动输入测试:",
            font=('Microsoft YaHei UI', 10),
            fg='#88aacc',
            bg='#0d0d1a'
        ).pack(side=tk.LEFT, padx=(0, 5))
        
        self.input_entry = ttk.Entry(
            input_frame,
            font=('Microsoft YaHei UI', 11),
            width=60
        )
        self.input_entry.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)
        self.input_entry.bind('<Return>', lambda e: self._add_manual_subtitle())
        
        add_btn = ttk.Button(
            input_frame,
            text="添加",
            command=self._add_manual_subtitle,
            width=8
        )
        add_btn.pack(side=tk.LEFT, padx=2)
        
        button_frame = tk.Frame(control_frame, bg='#0d0d1a')
        button_frame.pack(fill=tk.X)
        
        left_buttons = tk.Frame(button_frame, bg='#0d0d1a')
        left_buttons.pack(side=tk.LEFT)
        
        self.simulate_btn = ttk.Button(
            left_buttons,
            text="开始模拟识别",
            command=self._toggle_simulation,
            width=15
        )
        self.simulate_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.asr_btn = ttk.Button(
            left_buttons,
            text="启动ASR识别",
            command=self._toggle_asr,
            width=15
        )
        self.asr_btn.pack(side=tk.LEFT, padx=5)
        
        self.file_btn = ttk.Button(
            left_buttons,
            text="识别音频文件",
            command=self._process_audio_file,
            width=15
        )
        self.file_btn.pack(side=tk.LEFT, padx=5)
        
        right_buttons = tk.Frame(button_frame, bg='#0d0d1a')
        right_buttons.pack(side=tk.RIGHT)
        
        dep_btn = ttk.Button(
            right_buttons,
            text="检查依赖",
            command=self._check_dependencies,
            width=10
        )
        dep_btn.pack(side=tk.RIGHT, padx=5)
        
        clear_btn = ttk.Button(
            right_buttons,
            text="清空字幕",
            command=self._clear_subtitles,
            width=10
        )
        clear_btn.pack(side=tk.RIGHT, padx=5)
        
        status_frame = tk.Frame(main_frame, bg='#0d0d1a')
        status_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.status_label = tk.Label(
            status_frame,
            text="就绪 - 点击「开始模拟识别」测试堆叠效果，或手动输入文本",
            font=('Microsoft YaHei UI', 9),
            fg='#778899',
            bg='#0d0d1a',
            anchor='w'
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        dep_status = []
        if HAS_FUNASR:
            dep_status.append("✓ FunASR")
        else:
            dep_status.append("✗ FunASR")
            
        if HAS_PYAUDIO:
            dep_status.append("✓ PyAudio")
        else:
            dep_status.append("✗ PyAudio")
            
        self.info_label = tk.Label(
            status_frame,
            text=f"依赖: {' | '.join(dep_status)}",
            font=('Microsoft YaHei UI', 9),
            fg='#55aa77',
            bg='#0d0d1a',
            anchor='e'
        )
        self.info_label.pack(side=tk.RIGHT)
        
    def _check_dependencies(self):
        check_dependencies()
        messagebox.showinfo(
            "依赖检查",
            f"FunASR:  {'已安装' if HAS_FUNASR else '未安装'} - 用于真实语音识别\n"
            f"PyAudio: {'已安装' if HAS_PYAUDIO else '未安装'} - 用于麦克风采集\n\n"
            f"安装命令:\n"
            f"  pip install funasr modelscope\n"
            f"  pip install pyaudio"
        )
        
    def _add_manual_subtitle(self):
        text = self.input_entry.get().strip()
        if text:
            self.subtitle_manager.add_line(text)
            self.input_entry.delete(0, tk.END)
            self.status_label.config(text=f"✓ 已添加: {text}")
            
    def _toggle_simulation(self):
        from asr_recognizer import DummyASRRecognizer
        
        if self.recognizer and self.recognizer.is_running():
            self.recognizer.stop()
            self.recognizer = None
            self.simulate_btn.config(text="开始模拟识别")
            self.asr_btn.config(state='normal')
            self.file_btn.config(state='normal')
            self.status_label.config(text="模拟识别已停止")
        else:
            self.recognizer = DummyASRRecognizer(
                result_callback=self._on_asr_result,
                partial_callback=self._on_asr_partial
            )
            if self.recognizer.start():
                self.simulate_btn.config(text="停止模拟识别")
                self.asr_btn.config(state='disabled')
                self.file_btn.config(state='disabled')
                self.status_label.config(text="▶ 正在模拟实时语音识别（测试堆叠效果）...")
                
    def _toggle_asr(self):
        if not HAS_FUNASR:
            messagebox.showerror(
                "错误",
                "FunASR 未安装！\n\n"
                "请运行以下命令安装:\n"
                "  pip install funasr modelscope\n\n"
                "当前可使用「开始模拟识别」测试效果。"
            )
            return
            
        if self.recognizer and self.recognizer.is_running():
            self.status_label.config(text="正在停止ASR识别...")
            self.root.update()
            
            self.recognizer.stop()
            self.recognizer = None
            self.asr_btn.config(text="启动ASR识别")
            self.simulate_btn.config(state='normal')
            self.file_btn.config(state='normal')
            self.status_label.config(text="ASR识别已停止")
        else:
            self.status_label.config(text="正在加载ASR模型，请稍候...")
            self.root.update()
            
            def start_asr():
                self.recognizer = create_recognizer(
                    result_callback=self._on_asr_result,
                    partial_callback=self._on_asr_partial,
                    prefer_funasr=True
                )
                
                if self.recognizer.start():
                    self.root.after(0, lambda: self._on_asr_started())
                else:
                    self.root.after(0, lambda: self._on_asr_failed())
                    
            threading.Thread(target=start_asr, daemon=True).start()
            
    def _on_asr_started(self):
        self.asr_btn.config(text="停止ASR识别")
        self.simulate_btn.config(state='disabled')
        self.file_btn.config(state='disabled')
        
        if HAS_PYAUDIO:
            self.status_label.config(text="🎤 ASR识别已启动，请开始说话...")
        else:
            self.status_label.config(text="ASR模型已加载（无麦克风）")
            
    def _on_asr_failed(self):
        self.status_label.config(text="ASR模型加载失败")
        messagebox.showerror(
            "错误",
            "ASR模型加载失败！\n"
            "请检查网络连接和 FunASR 安装。\n\n"
            "可使用「开始模拟识别」测试效果。"
        )
            
    def _process_audio_file(self):
        file_path = filedialog.askopenfilename(
            title="选择音频文件",
            filetypes=[
                ("音频文件", "*.wav *.mp3 *.flac *.ogg *.m4a"),
                ("WAV文件", "*.wav"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            self.status_label.config(text=f"正在处理: {file_path}")
            self.root.update()
            
            def process_file():
                recognizer = create_recognizer(
                    result_callback=self._on_asr_result,
                    partial_callback=self._on_asr_partial,
                    prefer_funasr=True
                )
                
                if hasattr(recognizer, 'process_audio_file'):
                    result = recognizer.process_audio_file(file_path)
                    if result:
                        display_text = result[:50] + "..." if len(result) > 50 else result
                        self.root.after(0, lambda: self.status_label.config(text=f"✓ 识别完成: {display_text}"))
                    else:
                        self.root.after(0, lambda: self.status_label.config(text="识别失败，请检查音频文件"))
                else:
                    self.root.after(0, lambda: self.status_label.config(text="ASR功能不可用"))
                    
            threading.Thread(target=process_file, daemon=True).start()
            
    def _on_asr_result(self, text: str):
        if text and text.strip():
            self.partial_text = ""
            self.subtitle_manager.add_line(text.strip())
            display_text = text[:40] + "..." if len(text) > 40 else text
            self.root.after(0, lambda t=display_text: self.status_label.config(text=f"✓ 识别结果: {t}"))
            
    def _on_asr_partial(self, text: str):
        self.partial_text = text
        
    def _clear_subtitles(self):
        self.subtitle_manager.clear()
        self.partial_text = ""
        self.status_label.config(text="字幕已清空")
        
    def _update_display(self):
        lines = self.subtitle_manager.get_visible_lines()
        
        if self.partial_text:
            partial_line = SubtitleLine(
                text=self.partial_text + " ...",
                timestamp=time.time()
            )
            partial_line.state = SubtitleState.DISPLAY
            partial_line.opacity = 0.5
            lines = list(lines) + [partial_line]
            
        self.canvas.update_display(lines)
        self.root.after(30, self._update_display)
        
    def run(self):
        self.root.mainloop()
        self.subtitle_manager.stop_animation_loop()
        if self.recognizer and self.recognizer.is_running():
            self.recognizer.stop()


def main():
    root = tk.Tk()
    
    style = ttk.Style()
    try:
        style.theme_use('clam')
    except:
        pass
    
    app = IntegratedSubtitleApp(root)
    app.run()


if __name__ == "__main__":
    main()
