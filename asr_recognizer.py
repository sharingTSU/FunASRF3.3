import threading
import time
from typing import Optional, Callable
from dataclasses import dataclass


@dataclass
class ASRConfig:
    sample_rate: int = 16000
    chunk_duration_ms: int = 600
    model_name: str = "iic/speech_paraformer_asr_nat-zh-cn-16k-common-vocab8404-online"
    use_vad: bool = True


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


try:
    import soundfile as sf
    import numpy as np
    from funasr import AutoModel
    HAS_FUNASR = True
except ImportError:
    HAS_FUNASR = False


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
        self._audio_buffer = []
        self._buffer_lock = threading.RLock()
        
    def _load_model(self) -> bool:
        if not HAS_FUNASR:
            return False
            
        try:
            chunk_size = [0, 10, 5]
            
            self.model = AutoModel(
                model=self.config.model_name,
                model_revision="master"
            )
            return True
        except Exception as e:
            print(f"Failed to load FunASR model: {e}")
            return False
            
    def start(self) -> bool:
        with self._lock:
            if self.running:
                return False
                
            if not self._load_model():
                print("FunASR not available, using dummy recognizer")
                return False
                
            self.running = True
            self.cache = {}
            
        return True
        
    def stop(self) -> None:
        with self._lock:
            self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            
    def process_audio_chunk(self, audio_data: np.ndarray, is_final: bool = False) -> Optional[str]:
        if not self.model or not self.running:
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
            print(f"ASR processing error: {e}")
            
        return None
        
    def process_audio_file(self, file_path: str) -> Optional[str]:
        if not self.model:
            if not self._load_model():
                return None
                
        try:
            speech, sample_rate = sf.read(file_path)
            
            if sample_rate != self.config.sample_rate:
                print(f"Warning: sample rate {sample_rate} != {self.config.sample_rate}")
                
            chunk_stride = 10 * 960
            total_chunk_num = int((len(speech) - 1) / chunk_stride + 1)
            
            cache = {}
            final_result = ""
            
            for i in range(total_chunk_num):
                speech_chunk = speech[i * chunk_stride: (i + 1) * chunk_stride]
                is_final = i == total_chunk_num - 1
                
                res = self.model.generate(
                    input=speech_chunk,
                    cache=cache,
                    is_final=is_final,
                    chunk_size=[0, 10, 5],
                    encoder_chunk_look_back=4,
                    decoder_chunk_look_back=1
                )
                
                if res and len(res) > 0:
                    text = res[0].get('text', '')
                    if text:
                        if self.partial_callback:
                            self.partial_callback(text)
                        final_result = text
                        
            if self.result_callback and final_result:
                self.result_callback(final_result)
                
            return final_result
            
        except Exception as e:
            print(f"Audio file processing error: {e}")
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
        except Exception:
            pass
            
    return DummyASRRecognizer(config, result_callback, partial_callback)
