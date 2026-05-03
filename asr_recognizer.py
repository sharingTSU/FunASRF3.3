import threading
import time
import queue
from typing import Optional, Callable
from dataclasses import dataclass
import numpy as np


@dataclass
class ASRConfig:
    sample_rate: int = 16000
    chunk_duration_ms: int = 600
    model_name: str = "iic/speech_paraformer_asr_nat-zh-cn-16k-common-vocab8404-online"
    use_vad: bool = True
    channels: int = 1
    dtype: str = "float32"


try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False

try:
    import soundfile as sf
    from funasr import AutoModel
    HAS_FUNASR = True
except ImportError:
    HAS_FUNASR = False


class BaseASRRecognizer:
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        result_callback: Optional[Callable[[str], None]] = None,
        partial_callback: Optional[Callable[[str], None]] = None
    ):
        self.config = config or ASRConfig()
        self.result_callback = result_callback
        self.partial_callback = partial_callback
        self.running = False
        self._lock = threading.RLock()
        
    def start(self) -> bool:
        raise NotImplementedError
        
    def stop(self) -> None:
        raise NotImplementedError
        
    def is_running(self) -> bool:
        return self.running


class DummyASRRecognizer(BaseASRRecognizer):
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        result_callback: Optional[Callable[[str], None]] = None,
        partial_callback: Optional[Callable[[str], None]] = None
    ):
        super().__init__(config, result_callback, partial_callback)
        self._thread: Optional[threading.Thread] = None
        
    def start(self) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            
        self._thread = threading.Thread(target=self._recognition_loop, daemon=True)
        self._thread.start()
        return True
        
    def stop(self) -> None:
        with self._lock:
            self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            
    def _recognition_loop(self):
        sample_sentences = [
            "欢迎使用实时语音识别系统",
            "这是一个测试语句",
            "今天的天气非常好",
            "人工智能正在改变我们的生活",
            "学习新技术是很有趣的事情",
            "编程可以让世界变得更美好",
            "探索未知的领域需要勇气",
            "创新是发展的第一动力",
            "科技改变未来",
            "持续学习才能不断进步"
        ]
        
        index = 0
        while self.running:
            sentence = sample_sentences[index % len(sample_sentences)]
            
            if self.partial_callback:
                for i in range(1, len(sentence) + 1):
                    if not self.running:
                        break
                    partial_text = sentence[:i]
                    self.partial_callback(partial_text)
                    time.sleep(0.1)
                    
            if self.running and self.result_callback:
                self.result_callback(sentence)
                
            index += 1
            wait_time = max(2.0, len(sentence) * 0.15 + 1.0)
            time.sleep(wait_time)


class AudioRecorder:
    def __init__(self, config: ASRConfig):
        self.config = config
        self.audio = None
        self.stream = None
        self.audio_queue: queue.Queue = queue.Queue()
        self.running = False
        self._thread: Optional[threading.Thread] = None
        
    def start(self) -> bool:
        if not HAS_PYAUDIO:
            print("错误: pyaudio 未安装，请运行: pip install pyaudio")
            return False
            
        try:
            self.audio = pyaudio.PyAudio()
            
            format_type = pyaudio.paFloat32 if self.config.dtype == "float32" else pyaudio.paInt16
            
            self.stream = self.audio.open(
                format=format_type,
                channels=self.config.channels,
                rate=self.config.sample_rate,
                input=True,
                frames_per_buffer=1024,
                stream_callback=self._audio_callback
            )
            
            self.running = True
            self.stream.start_stream()
            return True
            
        except Exception as e:
            print(f"音频录制启动失败: {e}")
            return False
            
    def _audio_callback(self, in_data, frame_count, time_info, status):
        if self.running:
            try:
                if self.config.dtype == "float32":
                    audio_data = np.frombuffer(in_data, dtype=np.float32)
                else:
                    audio_data = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
                    
                self.audio_queue.put(audio_data)
            except Exception as e:
                print(f"音频回调错误: {e}")
                
        return (in_data, pyaudio.paContinue)
        
    def get_audio_chunk(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        try:
            chunks = []
            while True:
                try:
                    chunk = self.audio_queue.get_nowait()
                    chunks.append(chunk)
                except queue.Empty:
                    break
                    
            if chunks:
                return np.concatenate(chunks)
            return None
        except Exception as e:
            print(f"获取音频块错误: {e}")
            return None
            
    def stop(self):
        self.running = False
        
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
            self.stream = None
            
        if self.audio:
            try:
                self.audio.terminate()
            except:
                pass
            self.audio = None
            
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except:
                break


class FunASRRecognizer(BaseASRRecognizer):
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        result_callback: Optional[Callable[[str], None]] = None,
        partial_callback: Optional[Callable[[str], None]] = None
    ):
        super().__init__(config, result_callback, partial_callback)
        self.model = None
        self.cache = {}
        self._thread: Optional[threading.Thread] = None
        self._audio_recorder: Optional[AudioRecorder] = None
        self._last_text = ""
        
    def _load_model(self) -> bool:
        if not HAS_FUNASR:
            print("错误: funasr 未安装，请运行: pip install funasr")
            return False
            
        try:
            print(f"正在加载 ASR 模型: {self.config.model_name}")
            print("这可能需要一些时间，请稍候...")
            
            self.model = AutoModel(
                model=self.config.model_name,
                model_revision="master"
            )
            self.cache = {}
            print("模型加载完成！")
            return True
        except Exception as e:
            print(f"FunASR 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            return False
            
    def start(self) -> bool:
        with self._lock:
            if self.running:
                return False
                
            if not self._load_model():
                return False
                
            if not HAS_PYAUDIO:
                print("警告: pyaudio 未安装，无法使用麦克风实时识别")
                print("请运行: pip install pyaudio")
                print("当前仅支持音频文件识别")
                self.running = True
                return True
                
            self._audio_recorder = AudioRecorder(self.config)
            if not self._audio_recorder.start():
                print("麦克风启动失败")
                self.model = None
                return False
                
            self.running = True
            self._last_text = ""
            self.cache = {}
            
        self._thread = threading.Thread(target=self._recognition_loop, daemon=True)
        self._thread.start()
        return True
        
    def stop(self) -> None:
        with self._lock:
            self.running = False
            
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
            
        if self._audio_recorder:
            self._audio_recorder.stop()
            self._audio_recorder = None
            
        self.model = None
        self.cache = {}
        
    def _recognition_loop(self):
        if not self._audio_recorder:
            return
            
        chunk_size = [0, 10, 5]
        chunk_stride = chunk_size[1] * 960
        
        audio_buffer = np.array([], dtype=np.float32)
        silence_counter = 0
        last_recognize_time = time.time()
        
        print("实时语音识别已启动，请开始说话...")
        
        while self.running:
            try:
                new_audio = self._audio_recorder.get_audio_chunk(timeout=0.05)
                
                if new_audio is not None and len(new_audio) > 0:
                    audio_buffer = np.concatenate([audio_buffer, new_audio])
                    
                    if np.max(np.abs(new_audio)) > 0.01:
                        silence_counter = 0
                    else:
                        silence_counter += 1
                        
                current_time = time.time()
                
                if len(audio_buffer) >= chunk_stride or (silence_counter > 50 and len(audio_buffer) > 0):
                    is_final = silence_counter > 30
                    
                    if len(audio_buffer) >= chunk_stride:
                        process_chunk = audio_buffer[:chunk_stride]
                        audio_buffer = audio_buffer[chunk_stride:]
                    else:
                        process_chunk = audio_buffer
                        audio_buffer = np.array([], dtype=np.float32)
                        is_final = True
                        
                    try:
                        res = self.model.generate(
                            input=process_chunk,
                            cache=self.cache,
                            is_final=is_final,
                            chunk_size=chunk_size,
                            encoder_chunk_look_back=4,
                            decoder_chunk_look_back=1
                        )
                        
                        if res and len(res) > 0:
                            text = res[0].get('text', '').strip()
                            
                            if text:
                                if text != self._last_text:
                                    if self.partial_callback:
                                        self.partial_callback(text)
                                    self._last_text = text
                                    
                                if is_final:
                                    if self.result_callback:
                                        self.result_callback(text)
                                    self._last_text = ""
                                    self.cache = {}
                                    
                    except Exception as e:
                        print(f"识别处理错误: {e}")
                        
                time.sleep(0.01)
                
            except Exception as e:
                print(f"识别循环错误: {e}")
                time.sleep(0.1)
                
    def process_audio_chunk(self, audio_data: np.ndarray, is_final: bool = False) -> Optional[str]:
        if not self.model:
            if not self._load_model():
                return None
                
        try:
            chunk_size = [0, 10, 5]
            res = self.model.generate(
                input=audio_data,
                cache=self.cache,
                is_final=is_final,
                chunk_size=chunk_size,
                encoder_chunk_look_back=4,
                decoder_chunk_look_back=1
            )
            
            if res and len(res) > 0:
                text = res[0].get('text', '')
                return text
        except Exception as e:
            print(f"ASR 处理错误: {e}")
            
        return None
        
    def process_audio_file(self, file_path: str) -> Optional[str]:
        if not self.model:
            if not self._load_model():
                return None
                
        try:
            print(f"正在处理音频文件: {file_path}")
            speech, sample_rate = sf.read(file_path)
            
            if len(speech.shape) > 1:
                speech = speech.mean(axis=1)
                
            if sample_rate != self.config.sample_rate:
                print(f"警告: 采样率 {sample_rate} != {self.config.sample_rate}")
                print("建议使用 16kHz 采样率的音频")
                
            chunk_size = [0, 10, 5]
            chunk_stride = chunk_size[1] * 960
            
            if len(speech) < chunk_stride:
                chunk_stride = len(speech)
                
            total_chunk_num = max(1, int((len(speech) - 1) / chunk_stride + 1))
            
            cache = {}
            final_result = ""
            last_partial = ""
            
            for i in range(total_chunk_num):
                start_idx = i * chunk_stride
                end_idx = min((i + 1) * chunk_stride, len(speech))
                speech_chunk = speech[start_idx:end_idx]
                is_final = i == total_chunk_num - 1
                
                if len(speech_chunk) == 0:
                    continue
                    
                res = self.model.generate(
                    input=speech_chunk,
                    cache=cache,
                    is_final=is_final,
                    chunk_size=chunk_size,
                    encoder_chunk_look_back=4,
                    decoder_chunk_look_back=1
                )
                
                if res and len(res) > 0:
                    text = res[0].get('text', '').strip()
                    if text:
                        if self.partial_callback and text != last_partial:
                            self.partial_callback(text)
                            last_partial = text
                        final_result = text
                        
            if self.result_callback and final_result:
                self.result_callback(final_result)
                
            print(f"识别结果: {final_result}")
            return final_result
            
        except Exception as e:
            print(f"音频文件处理错误: {e}")
            import traceback
            traceback.print_exc()
            return None


def create_recognizer(
    config: Optional[ASRConfig] = None,
    result_callback: Optional[Callable[[str], None]] = None,
    partial_callback: Optional[Callable[[str], None]] = None,
    prefer_funasr: bool = True
) -> BaseASRRecognizer:
    if prefer_funasr and HAS_FUNASR:
        try:
            recognizer = FunASRRecognizer(config, result_callback, partial_callback)
            return recognizer
        except Exception as e:
            print(f"创建 FunASR 识别器失败: {e}")
            
    print("使用模拟识别器")
    return DummyASRRecognizer(config, result_callback, partial_callback)


def check_dependencies():
    print("=" * 50)
    print("依赖检查:")
    print(f"  pyaudio: {'✓ 已安装' if HAS_PYAUDIO else '✗ 未安装 (pip install pyaudio)'}")
    print(f"  funasr:  {'✓ 已安装' if HAS_FUNASR else '✗ 未安装 (pip install funasr)'}")
    print(f"  numpy:   {'✓ 已安装' if True else '✗ 未安装'}")
    print("=" * 50)
    
    if not HAS_PYAUDIO:
        print("\n提示: 安装 pyaudio 以使用麦克风实时识别")
        print("  Windows: pip install pyaudio")
        print("  或从 https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio 下载whl文件安装")
        
    if not HAS_FUNASR:
        print("\n提示: 安装 funasr 以使用真实语音识别")
        print("  pip install funasr")
        print("  pip install modelscope")
        
    print()


if __name__ == "__main__":
    check_dependencies()
