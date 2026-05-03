import tkinter as tk
from tkinter import ttk
import threading
import time
from typing import Optional
from subtitle_stack import SubtitleStackManager, SubtitleLine


class SubtitleDisplayCanvas(tk.Canvas):
    LINE_HEIGHT = 50
    PADDING = 20
    FONT_SIZE = 24
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.lines: list = []
        self.text_items: list = []
        self.bg_color = self.cget('bg')
        
    def update_display(self, lines: list[SubtitleLine]):
        for item in self.text_items:
            self.delete(item)
        self.text_items.clear()
        
        canvas_width = self.winfo_width()
        canvas_height = self.winfo_height()
        
        num_lines = len(lines)
        total_height = num_lines * self.LINE_HEIGHT
        
        start_y = (canvas_height - total_height) // 2 + self.PADDING
        
        for i, line in enumerate(reversed(lines)):
            y = start_y + i * self.LINE_HEIGHT
            
            opacity = line.opacity
            r = int(255 * opacity)
            g = int(255 * opacity)
            b = int(255 * opacity)
            color = f'#{r:02x}{g:02x}{b:02x}'
            
            shadow_offset = 2
            shadow_color = f'#{int(0):02x}{int(0):02x}{int(0):02x}'
            shadow_opacity = int(opacity * 0.7)
            shadow_r = int(0 * shadow_opacity)
            shadow_g = int(0 * shadow_opacity)
            shadow_b = int(0 * shadow_opacity)
            shadow_color = f'#{shadow_r:02x}{shadow_g:02x}{shadow_b:02x}'
            
            shadow_item = self.create_text(
                canvas_width // 2 + shadow_offset,
                y + shadow_offset,
                text=line.text,
                font=('Microsoft YaHei', self.FONT_SIZE, 'bold'),
                fill=shadow_color,
                justify='center',
                width=canvas_width - self.PADDING * 2
            )
            self.text_items.append(shadow_item)
            
            text_item = self.create_text(
                canvas_width // 2,
                y,
                text=line.text,
                font=('Microsoft YaHei', self.FONT_SIZE, 'bold'),
                fill=color,
                justify='center',
                width=canvas_width - self.PADDING * 2
            )
            self.text_items.append(text_item)


class SubtitleApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("实时字幕 - 历史行堆叠效果")
        self.root.geometry("800x300")
        self.root.configure(bg='#1a1a2e')
        self.root.attributes('-topmost', True)
        
        self.subtitle_manager = SubtitleStackManager(
            update_callback=self.on_subtitle_update
        )
        
        self._setup_ui()
        
        self.simulation_running = False
        self.simulation_thread: Optional[threading.Thread] = None
        
        self.subtitle_manager.start_animation_loop()
        self.root.after(100, self._update_display)
        
    def _setup_ui(self):
        main_frame = tk.Frame(self.root, bg='#1a1a2e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.canvas = SubtitleDisplayCanvas(
            main_frame,
            bg='#0f0f23',
            highlightthickness=2,
            highlightbackground='#16213e'
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        control_frame = tk.Frame(main_frame, bg='#1a1a2e')
        control_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.input_entry = ttk.Entry(
            control_frame,
            font=('Microsoft YaHei', 12),
            width=50
        )
        self.input_entry.pack(side=tk.LEFT, padx=(0, 10))
        self.input_entry.bind('<Return>', lambda e: self._add_manual_subtitle())
        
        add_btn = ttk.Button(
            control_frame,
            text="添加字幕",
            command=self._add_manual_subtitle
        )
        add_btn.pack(side=tk.LEFT, padx=5)
        
        self.simulate_btn = ttk.Button(
            control_frame,
            text="开始模拟",
            command=self._toggle_simulation
        )
        self.simulate_btn.pack(side=tk.LEFT, padx=5)
        
        clear_btn = ttk.Button(
            control_frame,
            text="清空",
            command=self._clear_subtitles
        )
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        status_frame = tk.Frame(main_frame, bg='#1a1a2e')
        status_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.status_label = tk.Label(
            status_frame,
            text="就绪 - 输入文本并按回车添加字幕",
            font=('Microsoft YaHei', 9),
            fg='#8899aa',
            bg='#1a1a2e'
        )
        self.status_label.pack(side=tk.LEFT)
        
    def _add_manual_subtitle(self):
        text = self.input_entry.get().strip()
        if text:
            self.subtitle_manager.add_line(text)
            self.input_entry.delete(0, tk.END)
            self.status_label.config(text=f"已添加: {text}")
            
    def _toggle_simulation(self):
        if self.simulation_running:
            self.simulation_running = False
            self.simulate_btn.config(text="开始模拟")
            self.status_label.config(text="模拟已停止")
        else:
            self.simulation_running = True
            self.simulate_btn.config(text="停止模拟")
            self.status_label.config(text="正在模拟实时字幕...")
            self.simulation_thread = threading.Thread(
                target=self._simulation_loop,
                daemon=True
            )
            self.simulation_thread.start()
            
    def _simulation_loop(self):
        sample_sentences = [
            "欢迎使用实时字幕系统",
            "这是一个测试句子",
            "语音识别正在进行中",
            "今天天气真不错",
            "人工智能改变生活",
            "学习新技术很有趣",
            "编程让世界更美好",
            "探索未知的领域",
            "创新驱动发展",
            "科技改变未来"
        ]
        
        import random
        index = 0
        
        while self.simulation_running:
            sentence = sample_sentences[index % len(sample_sentences)]
            if random.random() > 0.3:
                sentence = sentence + str(index)
            
            self.subtitle_manager.add_line(sentence)
            index += 1
            
            wait_time = random.uniform(1.5, 3.5)
            time.sleep(wait_time)
            
    def _clear_subtitles(self):
        self.subtitle_manager.clear()
        self.status_label.config(text="字幕已清空")
        
    def on_subtitle_update(self):
        pass
        
    def _update_display(self):
        lines = self.subtitle_manager.get_visible_lines()
        self.canvas.update_display(lines)
        self.root.after(30, self._update_display)
        
    def run(self):
        self.root.mainloop()
        self.subtitle_manager.stop_animation_loop()
        self.simulation_running = False


def main():
    root = tk.Tk()
    app = SubtitleApp(root)
    app.run()


if __name__ == "__main__":
    main()
