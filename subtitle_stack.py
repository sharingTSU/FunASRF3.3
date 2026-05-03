import time
import threading
from dataclasses import dataclass
from typing import List, Optional, Callable
from enum import Enum


class SubtitleState(Enum):
    FADE_IN = "fade_in"
    DISPLAY = "display"
    FADE_OUT = "fade_out"
    HIDDEN = "hidden"


@dataclass
class SubtitleLine:
    text: str
    timestamp: float
    state: SubtitleState = SubtitleState.FADE_IN
    opacity: float = 0.0
    display_start_time: float = 0.0
    
    FADE_IN_DURATION = 0.5
    DISPLAY_DURATION = 4.0
    FADE_OUT_DURATION = 0.8
    
    def update_opacity(self, current_time: float) -> bool:
        elapsed = current_time - self.timestamp
        
        if self.state == SubtitleState.FADE_IN:
            if elapsed < self.FADE_IN_DURATION:
                self.opacity = elapsed / self.FADE_IN_DURATION
                return True
            else:
                self.state = SubtitleState.DISPLAY
                self.opacity = 1.0
                self.display_start_time = current_time
                return True
        
        elif self.state == SubtitleState.DISPLAY:
            display_elapsed = current_time - self.display_start_time
            if display_elapsed < self.DISPLAY_DURATION:
                self.opacity = 1.0
                return True
            else:
                self.state = SubtitleState.FADE_OUT
                return True
        
        elif self.state == SubtitleState.FADE_OUT:
            fade_start = self.display_start_time + self.DISPLAY_DURATION
            fade_elapsed = current_time - fade_start
            if fade_elapsed < self.FADE_OUT_DURATION:
                self.opacity = 1.0 - (fade_elapsed / self.FADE_OUT_DURATION)
                return True
            else:
                self.state = SubtitleState.HIDDEN
                self.opacity = 0.0
                return False
        
        return False


class SubtitleStackManager:
    MAX_LINES = 3
    
    def __init__(self, update_callback: Optional[Callable] = None):
        self.lines: List[SubtitleLine] = []
        self.update_callback = update_callback
        self.lock = threading.RLock()
        self.running = False
        self.animation_thread: Optional[threading.Thread] = None
    
    def add_line(self, text: str) -> None:
        with self.lock:
            current_time = time.time()
            new_line = SubtitleLine(text=text, timestamp=current_time)
            
            if len(self.lines) >= self.MAX_LINES:
                oldest_visible = None
                for line in self.lines:
                    if line.state != SubtitleState.HIDDEN:
                        oldest_visible = line
                        break
                        
                if oldest_visible and oldest_visible.state == SubtitleState.DISPLAY:
                    oldest_visible.state = SubtitleState.FADE_OUT
                    oldest_visible.display_start_time = current_time - SubtitleLine.DISPLAY_DURATION
            
            self.lines.append(new_line)
            
            while len(self.lines) > self.MAX_LINES + 2:
                if self.lines[0].state == SubtitleState.HIDDEN:
                    self.lines.pop(0)
                else:
                    break
            
            self._notify_update()
    
    def get_visible_lines(self) -> List[SubtitleLine]:
        with self.lock:
            current_time = time.time()
            visible = []
            
            lines_to_remove = []
            for i, line in enumerate(self.lines):
                is_active = line.update_opacity(current_time)
                if line.state != SubtitleState.HIDDEN:
                    visible.append(line)
                if not is_active or line.state == SubtitleState.HIDDEN:
                    if i < len(self.lines) - self.MAX_LINES:
                        lines_to_remove.append(i)
            
            for i in reversed(lines_to_remove):
                self.lines.pop(i)
            
            return visible[-self.MAX_LINES:] if len(visible) > self.MAX_LINES else visible
    
    def _notify_update(self) -> None:
        if self.update_callback:
            self.update_callback()
    
    def start_animation_loop(self, interval: float = 0.03) -> None:
        if self.running:
            return
        
        self.running = True
        
        def animation_loop():
            while self.running:
                with self.lock:
                    current_time = time.time()
                    for line in self.lines:
                        line.update_opacity(current_time)
                self._notify_update()
                time.sleep(interval)
        
        self.animation_thread = threading.Thread(target=animation_loop, daemon=True)
        self.animation_thread.start()
    
    def stop_animation_loop(self) -> None:
        self.running = False
        if self.animation_thread:
            self.animation_thread.join(timeout=1.0)
    
    def clear(self) -> None:
        with self.lock:
            self.lines.clear()
            self._notify_update()
