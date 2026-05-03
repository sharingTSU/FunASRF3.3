import tkinter as tk
from tkinter import ttk, filedialog
import threading
import time
from typing import Optional
from subtitle_stack import SubtitleStackManager, SubtitleLine
from asr_recognizer import create_recognizer, BaseASRRecognizer, ASRConfig, HAS_FUNASR


class SubtitleDisplayCanvas(tk.Canvas):
    LINE_HEIGHT = 55
    PADDING = 20
    FONT_SIZE = 26
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.text_items: list = []
        
    def update_display(self, lines: list[SubtitleLine]):
        for item in self.text_items:
            self.delete(item)
        self.text_items.clear()
        
        canvas_width = self.winfo_width()
        canvas_height = self.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            return
            
        num_lines = len(lines)
        total_height = num_lines * self.LINE_HEIGHT
        
        start_y = (canvas_height - total_height) // 2 + self.PADDING
        
        for i, line in enumerate(reversed(lines)):
            y = start_y + i * self.LINE_HEIGHT
            
            opacity = line.opacity
            if opacity <= 0:
                continue
                
            r = int(255 * opacity)
            g = int(255 * opacity)
            b = int(255 * opacity)
            color = f'#{r:02x}{g:02x}{b:02x}'
            
            shadow_offset = 2
            shadow_opacity = opacity * 0.8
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
        self.root.geometry("900x400")
        self.root.minsize(800, 350)
        self.root.configure(bg='#1a1a2e')
        self.root.attributes('-topmost', True)
        
        self.subtitle_manager = SubtitleStackManager()
        self.recognizer: Optional[BaseASRRecognizer] = None
        self.partial_text: str = ""
        self.partial_line_id: Optional[int] = None
        
        self._setup_ui()
        
        self.subtitle_manager.start_animation_loop()
        self.root.after(100, self._update_display)
        
    def _setup_ui(self):
        main_frame = tk.Frame(self.root, bg='#1a1a2e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        canvas_frame = tk.Frame(main_frame, bg='#0f0f23', relief=tk.SUNKEN, bd=2)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = SubtitleDisplayCanvas(
            canvas_frame,
            bg='#0a0a1a',
            highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        control_frame = tk.Frame(main_frame, bg='#1a1a2e')
        control_frame.pack(fill=tk.X, pady=(15, 0))
        
        input_frame = tk.Frame(control_frame, bg='#1a1a2e')
        input_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(
            input_frame,
            text="手动输入:",
            font=('Microsoft YaHei UI', 10),
            fg='#aaccff',
            bg='#1a1a2e'
        ).pack(side=tk.LEFT, padx=(0, 5))
        
        self.input_entry = ttk.Entry(
            input_frame,
            font=('Microsoft YaHei UI', 11),
            width=55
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
        
        button_frame = tk.Frame(control_frame, bg='#1a1a2e')
        button_frame.pack(fill=tk.X)
        
        left_buttons = tk.Frame(button_frame, bg='#1a1a2e')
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
        
        if not HAS_FUNASR:
            self.asr_btn.config(state='disabled')
            
        self.file_btn = ttk.Button(
            left_buttons,
            text="识别音频文件",
            command=self._process_audio_file,
            width=15
        )
        self.file_btn.pack(side=tk.LEFT, padx=5)
        
        right_buttons = tk.Frame(button_frame, bg='#1a1a2e')
        right_buttons.pack(side=tk.RIGHT)
        
        clear_btn = ttk.Button(
            right_buttons,
            text="清空字幕",
            command=self._clear_subtitles,
            width=10
        )
        clear_btn.pack(side=tk.RIGHT, padx=5)
        
        status_frame = tk.Frame(main_frame, bg='#1a1a2e')
        status_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.status_label = tk.Label(
            status_frame,
            text="就绪 - 可以手动输入字幕或启动模拟/ASR识别",
            font=('Microsoft YaHei UI', 9),
            fg='#8899aa',
            bg='#1a1a2e',
            anchor='w'
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        info_text = "提示: "
        if HAS_FUNASR:
            info_text += "已检测到FunASR库，可使用真实ASR识别功能。"
        else:
            info_text += "未检测到FunASR库，仅可使用模拟识别功能。"
            
        self.info_label = tk.Label(
            status_frame,
            text=info_text,
            font=('Microsoft YaHei UI', 9),
            fg='#66aa88',
            bg='#1a1a2e',
            anchor='e'
        )
        self.info_label.pack(side=tk.RIGHT)
        
    def _add_manual_subtitle(self):
        text = self.input_entry.get().strip()
        if text:
            self.subtitle_manager.add_line(text)
            self.input_entry.delete(0, tk.END)
            self.status_label.config(text=f"已添加: {text}")
            
    def _toggle_simulation(self):
        from asr_recognizer import DummyASRRecognizer
        
        if self.recognizer and self.recognizer.is_running():
            self.recognizer.stop()
            self.recognizer = None
            self.simulate_btn.config(text="开始模拟识别")
            self.asr_btn.config(state='normal' if HAS_FUNASR else 'disabled')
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
                self.status_label.config(text="正在模拟实时语音识别...")
                
    def _toggle_asr(self):
        if not HAS_FUNASR:
            return
            
        if self.recognizer and self.recognizer.is_running():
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
                    self.root.after(0, lambda: self.asr_btn.config(text="停止ASR识别"))
                    self.root.after(0, lambda: self.simulate_btn.config(state='disabled'))
                    self.root.after(0, lambda: self.file_btn.config(state='disabled'))
                    self.root.after(0, lambda: self.status_label.config(text="ASR识别已启动，等待音频输入..."))
                else:
                    self.root.after(0, lambda: self.status_label.config(text="ASR模型加载失败"))
                    
            threading.Thread(target=start_asr, daemon=True).start()
            
    def _process_audio_file(self):
        file_path = filedialog.askopenfilename(
            title="选择音频文件",
            filetypes=[
                ("音频文件", "*.wav *.mp3 *.flac *.ogg"),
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
                        self.root.after(0, lambda: self.status_label.config(text=f"识别完成: {result[:30]}..."))
                    else:
                        self.root.after(0, lambda: self.status_label.config(text="识别失败"))
                else:
                    self.root.after(0, lambda: self.status_label.config(text="ASR功能不可用"))
                    
            threading.Thread(target=process_file, daemon=True).start()
            
    def _on_asr_result(self, text: str):
        if text:
            self.partial_text = ""
            self.subtitle_manager.add_line(text)
            self.root.after(0, lambda: self.status_label.config(text=f"识别结果: {text}"))
            
    def _on_asr_partial(self, text: str):
        self.partial_text = text
        
    def _clear_subtitles(self):
        self.subtitle_manager.clear()
        self.partial_text = ""
        self.status_label.config(text="字幕已清空")
        
    def _update_display(self):
        lines = self.subtitle_manager.get_visible_lines()
        
        if self.partial_text:
            from subtitle_stack import SubtitleLine, SubtitleState
            partial_line = SubtitleLine(
                text=self.partial_text + " ...",
                timestamp=time.time()
            )
            partial_line.state = SubtitleState.DISPLAY
            partial_line.opacity = 0.7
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
    style.theme_use('clam')
    
    app = IntegratedSubtitleApp(root)
    app.run()


if __name__ == "__main__":
    main()
