# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "soundcard>=0.4.3",
#   "numpy",
#   "sherpa-onnx>=1.10",
#   "opencc-python-reimplemented",
#   "python-docx",
#   "transformers>=4.40,<5",
#   "sentencepiece",
#   "torch",
#   "av",
#   "reportlab",
#   "pypac",
#   "truststore",
# ]
# ///
"""
KaigiNote(お客様向け・Gemini 優先、ChatGPT にも貼り付け可)

start.bat をダブルクリックすると http://localhost:8765 が開きます。
- 「オンライン会議」または「対面」を選んで開始
- 日本語・中国語・英語を自動判別してリアルタイム字幕(中国語・英語は日本語訳つき)
- 終了後 Gemini(無料の API キー)が自動で議事録に。キーがなければ ChatGPT にコピー&貼り付け
- Word / PDF 出力
"""

import argparse
import atexit
import ctypes
import datetime as dt
import io
import base64
import json
import os
import queue
import re
import sys
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
REC_DIR = BASE / "recordings"
BUILD = "2026-12-13a"  # 用來確認電腦上跑的是哪一版(一鍵更新也用這個比對)
# 一鍵更新:新版放在這裡(Josh 合併 PR 才會發布)
UPDATE_BASE = "https://raw.githubusercontent.com/lee09930239-dotcom/kaigi-mobile/main/pc/"
WRITE_LOG = BASE / "meta_writes.log"
GH = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SV_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
SV_URL = f"{GH}/asr-models/{SV_NAME}.tar.bz2"
VAD_URL = f"{GH}/asr-models/silero_vad.onnx"
SPK_NAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
SPK_URL = f"{GH}/speaker-recongition-models/{SPK_NAME}"
JA_NAME = "sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8"
JA_URL = f"{GH}/asr-models/{JA_NAME}.tar.bz2"
MT_MODEL = "facebook/nllb-200-distilled-600M"
NLLB_LANG = {"en": "eng_Latn", "zh": "zho_Hant", "yue": "zho_Hant", "ja": "jpn_Jpan"}  # 中国語・英語 → 日本語(日本語→中国語は設定 translate_ja が on のときだけ)
LANG_LABEL = {"ja": "日", "zh": "中", "yue": "広", "en": "英", "ko": "韓"}

QWEN_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
QWEN_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
LLAMA_PORT = 8767  # 社内用ツール(8766)とぶつからないように
LLAMA_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
LLAMA_PINNED = ("b6500", "b6000", "b5500")
QWEN_IDLE_SLEEP = 1200  # 会議が終わって 20 分使わなければ止める(メモリと CPU を空ける)

CAPTURE_RATE = 48000
ASR_RATE = 16000
CHUNK = 4800  # 0.1 秒 @ 48kHz
SPK_THRESHOLD = 0.5  # 聲紋相似度高於此值視為同一人
SPK_NEW = 0.35  # 低於此值且夠長才當成新的說話者
MAX_SEG = 8  # 每段最長秒數,日文模型切短一點比較準


# ---------- 模型下載 ----------

def download(url, dest):
    print(f"ダウンロード中 {url.rsplit('/', 1)[-1]} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done * 100 // total}%", end="", flush=True)
    print()
    if total and done != total:  # 途中で切れた
        tmp.unlink(missing_ok=True)
        raise RuntimeError("ダウンロードが途中で切れました。もう一度 start_*.bat を起動してください")
    tmp.replace(dest)


def ensure_tar(name, url):
    d = MODEL_DIR / name
    if not (d / "model.int8.onnx").exists():
        if d.exists():  # 前回の展開が途中で止まった
            shutil.rmtree(d, ignore_errors=True)
        tar = MODEL_DIR / f"{name}.tar.bz2"
        if not tar.exists():
            download(url, tar)
        tmpdir = MODEL_DIR / f"_extract_{name}"
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"展開中 {name} ...(数分かかります。この間は表示が止まりますが、そのままお待ちください)", flush=True)
        try:
            with tarfile.open(tar) as t:
                try:
                    t.extractall(tmpdir, filter="data")
                except TypeError:
                    t.extractall(tmpdir)
        except Exception:
            tar.unlink(missing_ok=True)  # 壊れた圧縮ファイルは消して次回ダウンロードし直す
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise
        (tmpdir / name).replace(d)  # 展開が終わってから本来の場所へ移す
        shutil.rmtree(tmpdir, ignore_errors=True)
        (d / ".complete").write_text("ok")
        tar.unlink()
    return d


def repair_models():
    """モデルが壊れているとき:展開済みの音声認識モデルを消して取り直せるようにする"""
    for name in (SV_NAME, JA_NAME):
        d = MODEL_DIR / name
        if d.exists() and not (d / ".complete").exists():
            shutil.rmtree(d, ignore_errors=True)
    for f in ("silero_vad.onnx", SPK_NAME):
        p = MODEL_DIR / f
        if p.exists() and p.stat().st_size < 100_000:
            p.unlink()


def ensure_models():
    MODEL_DIR.mkdir(exist_ok=True)
    sv = ensure_tar(SV_NAME, SV_URL)
    ja = ensure_tar(JA_NAME, JA_URL)
    vad = MODEL_DIR / "silero_vad.onnx"
    if not vad.exists():
        download(VAD_URL, vad)
    spk = MODEL_DIR / SPK_NAME
    if not spk.exists():
        download(SPK_URL, spk)
    return sv, ja, vad, spk


# ---------- 收音 ----------

def com_init():
    # soundcard 在子執行緒使用 WASAPI 前需要初始化 COM
    if sys.platform == "win32":
        try:
            ctypes.windll.ole32.CoInitializeEx(None, 0)
        except Exception:
            pass


def list_devices(sc):
    return {
        "mics": [m.name for m in sc.all_microphones()],
        "speakers": [m.name for m in sc.all_microphones(include_loopback=True) if m.isloopback],
        "default_mic": sc.default_microphone().name,
        "default_speaker": sc.default_speaker().name,
    }


def get_device(sc, name, loopback):
    for m in sc.all_microphones(include_loopback=loopback):
        if m.name == name and (m.isloopback == loopback):
            return m
    if loopback:
        return sc.get_microphone(id=str(sc.default_speaker().name), include_loopback=True)
    return sc.default_microphone()


def screenshot_loop(folder, stop, t_start, every=2.0, paused=None):
    """開會時每 2 秒看一次畫面,畫面變了而且停下來(不是動畫中)才存一張 JPEG。
    shots/index.jsonl 記錄每張圖是會議開始後第幾秒,整理時可以跟字幕對起來"""
    import mss
    from PIL import Image

    folder.mkdir(exist_ok=True)
    index = folder / "index.jsonl"
    last_saved = prev = None
    n = 0
    with mss.mss() as sct:
        mon = sct.monitors[0]  # 全部螢幕(Teams 在副螢幕也拍得到)
        while not stop.wait(every):
            if paused is not None and paused.is_set():
                continue
            try:
                raw = sct.grab(mon)
                img = Image.frombytes("RGB", raw.size, raw.rgb)
                thumb = np.asarray(img.convert("L").resize((96, 54)), np.float32)
            except Exception:
                continue
            stable = prev is not None and np.abs(thumb - prev).mean() < 2
            changed = last_saved is None or np.abs(thumb - last_saved).mean() > 4
            prev = thumb
            if stable and changed:
                n += 1
                t = time.time() - t_start
                name = f"{n:04d}_{int(t // 60):02d}m{int(t % 60):02d}s.jpg"
                if img.width > 1920:
                    img = img.resize((1920, round(img.height * 1920 / img.width)))
                img.save(folder / name, quality=70)
                with index.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": round(t, 1), "file": name}) + "\n")
                last_saved = thumb


def find_playing(devices, skip_name):
    """其他輸出裝置各錄 0.4 秒,回傳正在出聲的那一個(Teams 用的是別的耳機/喇叭時)"""
    for d in devices:
        if d.name == skip_name:
            continue
        try:
            with d.recorder(samplerate=CAPTURE_RATE, channels=1, blocksize=CHUNK) as r:
                y = r.record(numframes=int(CAPTURE_RATE * 0.4))
            if len(y) and float(np.abs(y).max()) > 1e-3:
                return d
        except Exception:
            continue
    return None


def capture(resolve, track, out_q, wav_path, stop, alternatives=None, paused=None):
    """resolve(fallback) 回傳要錄的裝置。拔耳機等裝置變動時改抓 Windows 目前的預設裝置繼續錄。
    alternatives:對方聲音(loopback)用。一直完全無聲時,檢查其他耳機/喇叭,有在出聲的就自動換過去"""
    com_init()
    override = None
    wf = wave.open(str(wav_path), "wb")
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(ASR_RATE)
    t0 = time.time()
    written = 0
    failed = False
    try:
        while not stop.is_set():
            try:
                device = override or resolve(failed)
                with device.recorder(samplerate=CAPTURE_RATE, channels=1, blocksize=CHUNK) as rec:
                    if failed:
                        out_q.put((track, f"音訊裝置有變動,已改用「{device.name}」繼續錄音"))
                        failed = False
                    silent_since = time.time()
                    while not stop.is_set():
                        data = rec.record(numframes=CHUNK)
                        x = data[:, 0] if data.ndim > 1 else data
                        if alternatives:
                            if len(x) and float(np.abs(x).max()) > 1e-4:
                                silent_since = time.time()
                            elif time.time() - silent_since > 15:
                                silent_since = time.time()
                                found = find_playing(alternatives(), device.name)
                                if found:
                                    override = found
                                    out_q.put((track, f"「{device.name}」沒有聲音,對方聲音改從「{found.name}」收"))
                                    break
                        n = len(x) // 3 * 3
                        x = x[:n].reshape(-1, 3).mean(axis=1).astype(np.float32)  # 48k → 16k
                        # 沒有聲音在播放時 loopback 不會送資料(或裝置切換中),補上靜音讓音軌時間對齊
                        gap = int((time.time() - t0) * ASR_RATE) - written - len(x)
                        if gap > ASR_RATE // 2:
                            x = np.concatenate([np.zeros(gap, np.float32), x])
                        if paused is not None and paused.is_set():
                            x = np.zeros_like(x)  # 暫停中:錄成無聲(時間軸不斷),也不會辨識
                        written += len(x)
                        wf.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
                        out_q.put((track, x))
            except Exception as e:
                if not failed:
                    out_q.put((track, e))
                    failed = True
                time.sleep(1)
    finally:
        wf.close()


# ---------- 辨識、說話者、翻譯 ----------

class Engine:
    def __init__(self, sv_dir, ja_dir, vad_path, spk_path, threads):
        import opencc
        import sherpa_onnx

        self.so = sherpa_onnx
        self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(sv_dir / "model.int8.onnx"),
            tokens=str(sv_dir / "tokens.txt"),
            num_threads=threads,
            use_itn=True,
            language="auto",
        )
        # 日文用 ReazonSpeech 訓練的日文專用模型,口語和遠距收音都準很多
        self.ja = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(ja_dir / "model.int8.onnx"),
            tokens=str(ja_dir / "tokens.txt"),
            num_threads=threads,
        )
        self.spk = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(spk_path), num_threads=1)
        )
        self.vad_cfg = sherpa_onnx.VadModelConfig()
        self.vad_cfg.silero_vad.model = str(vad_path)
        self.vad_cfg.silero_vad.min_silence_duration = 0.5  # 太短會把一句話切碎
        self.vad_cfg.silero_vad.min_speech_duration = 0.25
        self.vad_cfg.silero_vad.max_speech_duration = MAX_SEG
        self.vad_cfg.silero_vad.threshold = 0.4
        self.vad_cfg.sample_rate = ASR_RATE
        self.window = self.vad_cfg.silero_vad.window_size
        self.s2t = opencc.OpenCC("s2twp")

    def new_vad(self):
        return self.so.VoiceActivityDetector(self.vad_cfg, buffer_size_in_seconds=60)

    def transcribe(self, samples):
        # SenseVoice 判斷語言;日文再交給日文專用模型
        st = self.rec.create_stream()
        st.accept_waveform(ASR_RATE, samples)
        self.rec.decode_stream(st)
        text = st.result.text.strip()
        lang = st.result.lang.strip("<|>") or "?"
        if lang == "ja":
            st = self.ja.create_stream()
            st.accept_waveform(ASR_RATE, samples)
            self.ja.decode_stream(st)
            text = st.result.text.strip() or text
        if lang in ("zh", "yue"):
            text = self.s2t.convert(text)
        if lang == "ja":
            # 日文模型把縮寫輸出成小寫(pou、rfi、nda),改回大寫
            text = re.sub(r"(?<![A-Za-z])[a-z]{1,3}(?![A-Za-z])", lambda m: m.group().upper(), text)
        return lang, apply_glossary(text)

    def embed(self, samples):
        st = self.spk.create_stream()
        st.accept_waveform(ASR_RATE, samples)
        st.input_finished()
        e = np.array(self.spk.compute(st), dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


class SpeakerTracker:
    """同一條音軌內依聲紋分出不同說話者"""

    def __init__(self, prefix, max_speakers=None):
        self.prefix = prefix
        self.max = max_speakers or 8
        self.centroids = []
        self.last = None

    def assign(self, emb, seconds):
        if self.centroids:
            sims = [float(c @ emb) for c in self.centroids]
            best = int(np.argmax(sims))
            # 短片段聲紋不可靠:只有夠長、又跟每個人都不像,才新增說話者
            new = seconds >= 2.0 and sims[best] < SPK_NEW and len(self.centroids) < self.max
            if not new:
                c = self.centroids[best] * 0.9 + emb * 0.1
                self.centroids[best] = c / np.linalg.norm(c)
                self.last = best
                return f"{self.prefix}{best + 1}"
        self.centroids.append(emb)
        self.last = len(self.centroids) - 1
        return f"{self.prefix}{self.last + 1}"


def recluster(embs, secs, n=None, merge_sim=0.7):
    """整場一起分說話者:先細分成很多小群,再把最像的群合併到 n 人
    (不知道人數時合到彼此不像為止),最後把每一段重新分給最像的人。回傳 0 起算的編號"""
    E = np.asarray(embs, np.float32)
    w = np.asarray(secs, np.float32)
    if len(E) < 2:
        return [0] * len(E)
    long_ = w >= 1.5  # 短片段聲紋不可靠,只用來分配、不用來決定中心
    if long_.sum() < max(2, n or 2):
        long_ = np.ones(len(E), bool)
    idx = np.flatnonzero(long_)
    cents, members = [], []
    for i in idx:
        if cents:
            sims = np.array([c @ E[i] for c in cents])
            b = int(sims.argmax())
            if sims[b] >= 0.6:
                members[b].append(i)
                c = (E[members[b]] * w[members[b], None]).sum(0)
                cents[b] = c / np.linalg.norm(c)
                continue
        cents.append(E[i].copy())
        members.append([i])
    total = float(w[idx].sum())
    while len(cents) > 1:
        C = np.array(cents)
        S = C @ C.T
        np.fill_diagonal(S, -9)
        wt = np.array([w[m].sum() for m in members])
        small = wt < total * 0.01  # 不到全場 1% 的小群(雜音、咳嗽)先併掉
        if n and len(cents) <= n and not small.any():
            break
        a, b = np.unravel_index(S.argmax(), S.shape)
        if small.any():
            k = int(np.flatnonzero(small)[np.argmin(wt[small])])
            if n and len(cents) <= n and S[k].max() < 0.3:
                break  # 人數已經夠少,這個小群跟誰都不像,當成講話很少的人
            a, b = k, int(S[k].argmax())
        elif not n and S[a, b] < merge_sim:
            break
        a, b = min(a, b), max(a, b)
        members[a] += members[b]
        c = (E[members[a]] * w[members[a], None]).sum(0)
        cents[a] = c / np.linalg.norm(c)
        del cents[b], members[b]
    C = np.array(cents)
    for _ in range(3):
        lab = (E @ C.T).argmax(1)
        for k in range(len(C)):
            sel = (lab == k) & long_
            if sel.any():
                c = (E[sel] * w[sel, None]).sum(0)
                C[k] = c / np.linalg.norm(c)
    lab = (E @ C.T).argmax(1)
    order = {}
    for x in lab:
        order.setdefault(int(x), len(order))
    return [order[int(x)] for x in lab]


class Translator:
    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        torch.set_num_threads(2)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MT_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL).eval()
        # 先翻成簡體再轉繁體:NLLB 的簡體中文品質比繁體好很多
        self.zh = self.tok.convert_tokens_to_ids("zho_Hans")
        self.ja = self.tok.convert_tokens_to_ids("jpn_Jpan")
        import opencc

        self.s2t = opencc.OpenCC("s2twp")

    def __call__(self, text, lang):
        to_ja = lang != "ja"
        core = re.sub(r"[\s,，。.!?！？]|對|是|好|嗯|喔|那個|就是", "", text)
        if len(core) < 4:
            return ""  # 附和、太短的句子不翻,避免亂翻
        self.tok.src_lang = NLLB_LANG[lang]
        inp = self.tok(text, return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model.generate(**inp, forced_bos_token_id=self.ja if to_ja else self.zh, max_new_tokens=160,
                                      num_beams=1, no_repeat_ngram_size=3)
        zh = self.tok.decode(out[0], skip_special_tokens=True)
        if not to_ja:
            zh = self.s2t.convert(zh)
        zh = re.sub(r"([,，、.。])[,，、.。\s]*", r"\1", zh).strip(" ,，")
        parts = re.split(r"(?<=[,，。])", zh)
        dedup = [x for i, x in enumerate(parts)
                 if x.strip(" ,，。") and (i == 0 or x.strip(" ,，。") != parts[i - 1].strip(" ,，。"))]
        return "".join(dedup)


# ---------- 會議 ----------

class Hub:
    def __init__(self):
        self.lock = threading.Lock()
        self.clients = []

    def publish(self, event):
        with self.lock:
            for q in self.clients:
                q.put(event)

    def subscribe(self):
        q = queue.Queue()
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            self.clients.remove(q)


def safe_name(s):
    s = re.sub(r'[\\/:*?"<>|\r\n]+', "_", s).strip(" .")
    return s[:60] or "會議"


class Meeting:
    def __init__(self, folder):
        self.dir = folder
        self.meta_path = folder / "meta.json"
        self.lines_path = folder / "transcript.jsonl"
        self.lock = threading.Lock()
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.exists() else {}
        self._mt = self._mtime()
        self._base = json.loads(json.dumps(self.meta))  # 上次讀取/儲存時的內容,用來判斷自己改了哪些欄位
        self.lines = {}
        if self.lines_path.exists():
            for raw in self.lines_path.read_text(encoding="utf-8").splitlines():
                if raw.strip():
                    r = json.loads(raw)
                    self.lines.setdefault(r["id"], {}).update(r)

    @property
    def id(self):
        return self.dir.name

    def _mtime(self):
        try:
            return self.meta_path.stat().st_mtime_ns
        except OSError:
            return None

    def refresh(self):
        """meta.json 被外部改過(例如 Claude 直接寫入議事錄)就重新讀取"""
        with self.lock:
            if self._mtime() != self._mt:
                try:
                    self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                    self._base = json.loads(json.dumps(self.meta))
                    self._mt = self._mtime()
                except (OSError, ValueError):
                    pass
        return self

    def save_meta(self):
        with self.lock:
            # meta.json 可能被 Claude 從外面改過:以檔案為準,只覆蓋這邊真的改過的欄位
            if self._mtime() not in (None, self._mt):
                try:
                    disk = json.loads(self.meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    disk = None
                if isinstance(disk, dict):
                    for k in set(self._base) | set(self.meta):
                        if k not in self.meta:
                            disk.pop(k, None)
                        elif self.meta[k] != self._base.get(k):
                            disk[k] = self.meta[k]
                    self.meta = disk
            changed = sorted(k for k in set(self._base) | set(self.meta) if self.meta.get(k) != self._base.get(k))
            tmp = self.meta_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.meta_path)
            self._mt = self._mtime()
            self._base = json.loads(json.dumps(self.meta))
            try:  # 診斷用:誰在什麼時候改了 meta.json
                with WRITE_LOG.open("a", encoding="utf-8") as f:
                    f.write(f"{dt.datetime.now().isoformat(timespec='seconds')} pid={os.getpid()} build={BUILD} {self.id} changed={','.join(changed)}\n")
            except OSError:
                pass

    def update_line(self, r):
        with self.lock:
            self.lines.setdefault(r["id"], {}).update(r)
            with open(self.lines_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def sorted_lines(self):
        return sorted(self.lines.values(), key=lambda r: (r.get("offset", 0), r["id"]))

    def speaker_name(self, sid):
        return self.meta.get("speakers", {}).get(sid) or default_speaker_name(sid)

    def summary(self):
        return {
            "id": self.id,
            "name": self.meta.get("name", ""),
            "date": self.meta.get("start", "")[:16].replace("T", " "),
            "minutes": round(self.meta.get("duration", 0) / 60),
            "lines": len(self.lines),
            "shots": len(list((self.dir / "shots").glob("*.jpg"))) if (self.dir / "shots").exists() else 0,
        }


def default_speaker_name(sid):
    if sid == "me":
        return "自分"
    m = re.match(r"(them|p)(\d+)$", sid)
    if m:
        return ("相手" if m[1] == "them" else "話者") + m[2]
    return sid


class QwenTranslator:
    """このパソコンだけで要点をまとめる AI(Qwen)。llama-server を低優先度で動かす"""

    def __init__(self, threads=4):
        import opencc

        self.s2t = opencc.OpenCC("s2twp")
        self.url = f"http://127.0.0.1:{LLAMA_PORT}"
        self.proc = None
        self.lat = 0.0  # 最近的翻譯秒數(平滑)
        if not self.healthy():
            exe = self.ensure_server()
            model = self.ensure_model()
            log = open(MODEL_DIR / "llama.log", "ab")
            # 低優先權:電腦忙的時候 Windows 會先讓字幕(辨識)跑,Qwen 只用剩下的 CPU
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
            self.proc = subprocess.Popen([str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
                                          "-t", str(threads), "-c", "8192"],
                                         stdout=log, stderr=log, creationflags=flags)
            atexit.register(self.close)
            for _ in range(240):
                if self.proc.poll() is not None:
                    raise RuntimeError("llama-server 啟動失敗,詳情見 models/llama.log")
                if self.healthy():
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("llama-server 2 分鐘內沒有啟動")

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def healthy(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    @staticmethod
    def ensure_server():
        d = MODEL_DIR / "llama"
        found = list(d.rglob("llama-server.exe")) if d.exists() else []
        if found:
            return found[0]
        # 找最近幾個版本裡「Windows、CPU、x64」的 zip(新舊版命名不同:cpu-x64 / avx2-x64)
        seen, cands = [], []
        try:
            req = urllib.request.Request(LLAMA_API.replace("/latest", "?per_page=15"),
                                         headers={"User-Agent": "kaigi-jimaku"})
            with urllib.request.urlopen(req, timeout=30) as r:
                rels = json.loads(r.read().decode("utf-8"))
            for rel in rels:
                names = [a.get("name", "") for a in rel.get("assets", [])]
                seen.append(f"{rel.get('tag_name')}: {', '.join(n for n in names if 'win' in n.lower())}")
                for pat in (r"bin-win-cpu-x64\.zip$", r"bin-win-avx2-x64\.zip$", r"win.*cpu.*x64.*\.zip$"):
                    hit = [a for a in rel.get("assets", []) if re.search(pat, a.get("name", ""), re.I)]
                    if hit:
                        cands.append((hit[0]["name"], hit[0]["browser_download_url"]))
                        break
                if cands:
                    break
        except Exception as e:
            seen.append(f"GitHub API 失敗:{e}")
            print(f"GitHub API 無法使用({e}),改用固定版本", flush=True)
        for tag in LLAMA_PINNED:  # 找不到時用確定存在過的版本
            n = f"llama-{tag}-bin-win-cpu-x64.zip"
            cands.append((n, f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{n}"))
        errs = []
        for name, url in cands:
            z = MODEL_DIR / name
            try:
                download(url, z)
                break
            except Exception as e:
                errs.append(f"{url} → {e}")
        else:
            raise RuntimeError("llama.cpp 下載失敗\n" + "\n".join(errs) + "\n看到的版本:\n" + "\n".join(seen[:15]))
        import zipfile

        d.mkdir(exist_ok=True)
        with zipfile.ZipFile(z) as f:
            f.extractall(d)
        z.unlink()
        found = list(d.rglob("llama-server.exe"))
        if not found:
            raise RuntimeError("llama.cpp 壓縮檔裡沒有 llama-server.exe")
        return found[0]

    @staticmethod
    def ensure_model():
        f = MODEL_DIR / QWEN_FILE
        if f.exists():
            return f
        print("下載 Qwen 翻譯模型(約 2GB,只有第一次)...", flush=True)
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(QWEN_REPO, QWEN_FILE, local_dir=str(MODEL_DIR)))

    def chat(self, sys_msg, user, max_tokens=400, schema=None, timeout=240):
        body = {"messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
                "temperature": 0.2, "max_tokens": max_tokens, "cache_prompt": True}
        if schema:
            body["json_schema"] = schema  # llama-server 會限制輸出一定符合這個格式
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()


def llama_schema(x):
    """Gemini 形式(型が大文字)の schema → llama-server 形式"""
    if isinstance(x, dict):
        return {k: (v.lower() if k == "type" else llama_schema(v)) for k, v in x.items()}
    if isinstance(x, list):
        return [llama_schema(v) for v in x]
    return x


class App:
    def __init__(self, threads, translate):
        self.hub = Hub()
        self.threads = threads
        self.want_translate = translate
        self.status = "loading"  # loading → idle → recording → idle
        self.message = "載入模型中…"
        self.engine = None
        self.translator = None
        self.translator_status = "off" if not translate else "loading"
        self.meeting = None
        self.started_at = None
        self.stop_evt = None
        self.pause_evt = threading.Event()
        self.workers = []
        self.summarizing = set()
        self.checking = set()
        self.clip = ClipWatch(self)
        self.qwen = None
        self.qwen_status = "loading"  # loading / ready / failed / sleep
        self.qwen_lock = threading.Lock()
        self.audio_q = None
        self.n_tracks = 1
        self.idle_since = 0.0
        self.lock = threading.Lock()
        self.notion_lock = threading.Lock()
        import soundcard as sc

        self.sc = sc

    # 背景載入模型,網頁可以先打開
    def load(self):
        try:
            try:
                sv, ja, vad, spk = ensure_models()
                self.engine = Engine(sv, ja, vad, spk, self.threads)
            except Exception as e:
                if "Protobuf" not in str(e) and "parsing" not in str(e) and "Load model" not in str(e):
                    raise
                print("モデルファイルが壊れています。ダウンロードし直します...", flush=True)
                self.set_status("loading", "モデルファイルが壊れていたため、ダウンロードし直しています(数分かかります)")
                repair_models()
                sv, ja, vad, spk = ensure_models()
                self.engine = Engine(sv, ja, vad, spk, self.threads)
            self.engine_ready()
        except Exception as e:
            self.engine_failed(f"音声認識モデルを読み込めませんでした:{e}\n→ 黒い画面を閉じて、models フォルダを削除してから start_*.bat をもう一度起動してください")
            return
        threading.Thread(target=self.load_qwen, daemon=True).start()
        if self.want_translate:
            try:
                print("翻訳モデルを読み込み中(1分ほど。初回のみ約 2.5GB ダウンロード)...", flush=True)
                self.translator = Translator()
                self.translator_status = "ready"
                self.translate_backlog()
            except Exception as e:
                print(f"翻訳モデルを読み込めませんでした。原文のみ表示します:{e}")
                self.translator_status = "failed"
            self.publish_state()

    def translate_backlog(self):
        """翻訳モデルより先に録音が始まっていたとき、それまでの発言(最大 40 行)をあとから訳す(2026-12-11)"""
        try:
            pipe = getattr(self, "pipe", None)
            if not pipe or not pipe.live or self.status != "recording":
                return
            rows = [r for r in pipe.m.sorted_lines() if r.get("text") and not r.get("zh") and r.get("lang") in NLLB_LANG
                    and r.get("lang") != "ja"]
            for r in rows[-40:]:
                pipe.tr_q.put(dict(r))
        except Exception as e:
            print(f"未翻訳の発言の再翻訳に失敗:{e}", flush=True)

    def load_qwen(self):
        if not self.qwen_lock.acquire(blocking=False):
            return
        try:
            if self.qwen:
                return
            self.qwen_status = "loading"
            print("ローカル AI(要点まとめ用)を起動中…(初回のみ約 2GB ダウンロード)", flush=True)
            self.qwen = QwenTranslator()
            self.qwen_status = "ready"
            print("ローカル AI を起動しました", flush=True)
        except Exception as e:
            self.qwen_status = "failed"
            print(f"ローカル AI を起動できませんでした(Gemini は使えます):{e}", flush=True)
        finally:
            self.qwen_lock.release()
            self.publish_state()

    def qwen_sleep_later(self, since):
        time.sleep(QWEN_IDLE_SLEEP)
        if self.status == "idle" and self.idle_since == since and self.qwen and not getattr(self, "local_busy", False):
            q, self.qwen = self.qwen, None
            self.qwen_status = "sleep"
            q.close()
            print("会議がないのでローカル AI を休ませます(録音開始で自動で起動)", flush=True)
            self.publish_state()

    def caption_lag(self):
        q = self.audio_q
        return q.qsize() * CHUNK / CAPTURE_RATE / self.n_tracks if q else 0.0

    def llm(self, d):
        """ブラウザからのローカル AI 呼び出し。字幕が遅れているときは断る(字幕が最優先)"""
        q = self.qwen
        if not q or not q.healthy():
            if self.qwen_status in ("sleep", "failed") or (q and not q.healthy()):
                self.qwen = None
                threading.Thread(target=self.load_qwen, daemon=True).start()
            raise RuntimeError("ローカル AI を準備中です")
        if self.caption_lag() > 3:
            raise RuntimeError("字幕の処理を優先しています。少しあとでまとめます")
        sch = d.get("schema")
        out = q.chat(str(d.get("system") or "JSON だけを出力してください。"), str(d.get("user", ""))[:9000],
                     max_tokens=int(d.get("max_tokens") or 450), schema=llama_schema(sch) if sch else None,
                     timeout=120 + int(d.get("max_tokens") or 450) // 4)
        return out

    def set_status(self, status, message):
        self.status = status
        self.message = message
        self.publish_state()

    def state(self):
        s = {
            "status": self.status,
            "can_start": self.can_start(),
            "message": self.message,
            "translator": self.translator_status,
            "local_ai": self.qwen_status,
        }
        if self.meeting:
            s["meeting"] = {
                "id": self.meeting.id,
                **self.meeting.meta,
                "lines": self.meeting.sorted_lines() if self.status == "recording" else [],
            }
            s["elapsed"] = time.time() - self.started_at if self.status == "recording" else 0
            s["paused"] = self.pause_evt.is_set()
        return s

    def publish_state(self):
        self.hub.publish({"type": "state", "status": self.status, "message": self.message, "can_start": self.can_start(),
                          "translator": self.translator_status})

    def devices(self):
        com_init()
        return list_devices(self.sc)

    def start(self, name, mode, mic_name, speaker_name, my_mic_name=None, people=None, screenshots=False):
        with self.lock:
            if not self.can_start():
                raise RuntimeError("今は開始できません")
            com_init()
            now = dt.datetime.now()
            name = name.strip() or f"{now:%m/%d} 會議"
            folder = REC_DIR / f"{now:%Y%m%d-%H%M%S}"
            folder.mkdir(parents=True)
            m = Meeting(folder)
            m.meta = {"name": name, "mode": mode, "start": now.isoformat(timespec="seconds"),
                      "notes": "", "speakers": {}, "duration": 0, "people": people}
            m.save_meta()
            self.meeting = m
            self.started_at = time.time()
            self.stop_evt = threading.Event()
            self.pause_evt.clear()
            audio_q = queue.Queue()
            tracks = []
            sc = self.sc

            def dev(name, loopback):
                return lambda fallback: get_device(sc, None if fallback else name, loopback)

            mic = dev(mic_name, False)
            if mode == "online":
                tracks = [(dev(speaker_name, True), "them"), (mic, "me")]
            else:
                tracks = [(mic, "room")]
                if my_mic_name:
                    # 自己戴領夾/耳機麥克風:這條音軌就是我方,現場麥克風收其他人
                    tracks.append((dev(my_mic_name, False), "me"))
            m.meta["tracks"] = [t for _, t in tracks]
            m.save_meta()
            self.workers = []
            for dev, track in tracks:
                alts = (lambda: [d for d in sc.all_microphones(include_loopback=True) if d.isloopback]) if track == "them" else None
                t = threading.Thread(target=capture, args=(dev, track, audio_q, folder / f"{track}.wav", self.stop_evt, alts, self.pause_evt), daemon=True)
                t.start()
                self.workers.append(t)
            if screenshots:
                m.meta["screenshots"] = True
                m.save_meta()
                threading.Thread(target=self.run_screenshots, args=(m.dir / "shots", self.stop_evt, self.started_at), daemon=True).start()
            self.audio_q, self.n_tracks = audio_q, max(1, len(tracks))
            if self.qwen is None and self.qwen_status in ("sleep", "failed"):
                threading.Thread(target=self.load_qwen, daemon=True).start()
            self.proc = threading.Thread(target=self.process, args=(m, audio_q, now), daemon=True)
            self.proc.start()
            self.set_status("recording", "")
            print(f"録音開始:{name}({'オンライン' if mode == 'online' else '対面'})")

    def pause(self, on):
        """暫停/繼續:同一場會議、同一個資料夾,暫停中的聲音不錄"""
        with self.lock:
            if self.status != "recording" or on == self.pause_evt.is_set():
                return
            t = round(time.time() - self.started_at, 1)
            pauses = self.meeting.meta.setdefault("pauses", [])
            if on:
                self.pause_evt.set()
                pauses.append([t, None])
            else:
                self.pause_evt.clear()
                if pauses and pauses[-1][1] is None:
                    pauses[-1][1] = t
            self.meeting.save_meta()
            self.hub.publish({"type": "paused", "paused": on})

    def run_screenshots(self, folder, stop, t_start):
        try:
            screenshot_loop(folder, stop, t_start, paused=self.pause_evt)
        except Exception as e:
            self.hub.publish({"type": "error", "message": f"畫面截圖停止了:{e}(錄音不受影響)"})

    def stop(self):
        with self.lock:
            if self.status != "recording":
                return
            self.set_status("stopping", "終了処理中…")
            if self.pause_evt.is_set():
                pauses = self.meeting.meta.get("pauses") or []
                if pauses and pauses[-1][1] is None:
                    pauses[-1][1] = round(time.time() - self.started_at, 1)
                self.pause_evt.clear()
            self.stop_evt.set()
            for t in self.workers:
                t.join(timeout=3)
            self.proc.join(timeout=30)
            self.meeting.meta["duration"] = round(time.time() - self.started_at)
            self.meeting.save_meta()
            print(f"停止しました。録音と文字起こしの場所:{self.meeting.dir}")
            self.audio_q = None
            self.idle_since = time.time()
            threading.Thread(target=self.qwen_sleep_later, args=(self.idle_since,), daemon=True).start()
            if self.engine is None and not getattr(self, "engine_error", None):
                self.set_status("loading", "")  # 模型還沒好:回到載入中,好了會自動變成可以開始
            elif self.engine is None:
                self.set_status("error", self.engine_error)
            else:
                self.set_status("idle", "")
        if claude_configured() and self.meeting.lines:
            threading.Thread(target=self.summarize, args=(self.meeting.id,), daemon=True).start()

    def engine_ready(self):
        """辨識模型載入完成:沒在錄音就變 idle;錄音中(模型還沒好就先開始錄)則維持錄音狀態"""
        self.engine_error = None
        if self.status == "loading":
            self.set_status("idle", "")
        else:
            self.publish_state()

    def engine_failed(self, msg):
        self.engine_error = msg
        if self.status == "loading":
            self.set_status("error", msg)
        else:
            self.hub.publish({"type": "error", "message": msg})

    def can_start(self):
        """模型還在載入也可以先開始錄音(2026-12-04)"""
        return self.status == "idle" or (self.status == "loading" and self.engine is None
                                         and not getattr(self, "engine_error", None))

    def process(self, m, audio_q, start):
        if self.engine is None:
            # 模型還沒好:錄音照常寫進 wav,辨識用的聲音先排在 audio_q,模型好了再從頭處理
            self.hub.publish({"type": "error", "message": "文字起こしの準備中です。録音はもう始まっています。準備ができたら最初から字幕を出します"})
            while self.engine is None:
                if self.stop_evt.is_set() or getattr(self, "engine_error", None):
                    self.hub.publish({"type": "error", "message": "字幕の準備ができる前に終了しました。録音は保存済みです。あとで「認識し直す」で文字起こしできます"})
                    return
                time.sleep(0.3)
            self.hub.publish({"type": "error", "message": "文字起こしの準備ができました。最初から字幕を出しています"})
        pipe = Pipeline(self, m, start)
        self.pipe = pipe
        while True:
            try:
                track, x = audio_q.get(timeout=0.3)
            except queue.Empty:
                if self.stop_evt.is_set() and all(not w.is_alive() for w in self.workers):
                    break
                continue
            if isinstance(x, Exception):
                self.hub.publish({"type": "error", "message": f"録音が途切れました({track})。デバイスに再接続中…:{x}"})
                continue
            if isinstance(x, str):
                self.hub.publish({"type": "error", "message": x})
                continue
            pipe.feed(track, x)
        pipe.finish(wait_translation=False)

    def import_audio(self, data, filename, name, notes, people, lastmod_ms):
        """手機等其他裝置錄的音檔:轉成 16kHz 單聲道 room.wav,建立會議後整段辨識"""
        import av  # PyAV:讀 m4a/mp3/wav 等(內含 ffmpeg,不用另外安裝)

        if self.status != "idle":
            raise RuntimeError("録音中、または別の会議を処理中です。しばらくしてからお試しください")
        now = dt.datetime.now()
        start = dt.datetime.fromtimestamp(lastmod_ms / 1000) if lastmod_ms else now
        folder = REC_DIR / f"{now:%Y%m%d-%H%M%S}"
        folder.mkdir(parents=True)
        ext = Path(filename or "audio").suffix.lower() or ".m4a"
        src = folder / f"source{ext}"
        src.write_bytes(data)
        try:
            chunks = []
            with av.open(str(src)) as c:
                rs = av.AudioResampler(format="s16", layout="mono", rate=ASR_RATE)
                for frame in c.decode(audio=0):
                    for f in rs.resample(frame):
                        chunks.append(f.to_ndarray().reshape(-1))
                for f in rs.resample(None):
                    chunks.append(f.to_ndarray().reshape(-1))
            pcm = np.concatenate(chunks).astype(np.int16) if chunks else np.zeros(0, np.int16)
        except Exception as e:
            raise RuntimeError(f"この音声ファイルを読み込めません({filename}):{e}")
        if len(pcm) < ASR_RATE:
            raise RuntimeError("音声が短すぎるか、音が入っていません")
        with wave.open(str(folder / "room.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(ASR_RATE)
            w.writeframes(pcm.tobytes())
        duration = round(len(pcm) / ASR_RATE)
        if lastmod_ms:  # 檔案時間通常是錄音結束的時間
            start = start - dt.timedelta(seconds=duration)
        name = (name or "").strip() or f"{start:%m/%d} 會議(手機錄音)"
        m = Meeting(folder)
        m.meta = {"name": name, "mode": "room", "start": start.isoformat(timespec="seconds"),
                  "notes": notes or "", "speakers": {}, "duration": duration, "people": people,
                  "tracks": ["room"], "imported": filename or ""}
        m.save_meta()
        threading.Thread(target=self.reprocess, args=(m.id,), daemon=True).start()
        return m.id

    def reprocess(self, mid):
        """用目前的模型把錄音檔整段重新辨識"""
        with self.lock:
            if self.status != "idle":
                raise RuntimeError("録音中、または別の会議を処理中です。しばらくしてからお試しください")
            self.set_status("processing", "重新辨識中…")
        try:
            m = Meeting(REC_DIR / mid)
            tracks = [t for t in ("them", "me", "room") if (m.dir / f"{t}.wav").exists()]
            m.meta["tracks"] = tracks
            audio = {}
            for t in tracks:
                with wave.open(str(m.dir / f"{t}.wav")) as w:
                    audio[t] = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            if m.lines_path.exists():
                m.lines_path.replace(m.dir / "transcript_prev.jsonl")
            m.lines = {}
            pipe = Pipeline(self, m, dt.datetime.fromisoformat(m.meta["start"]), live=False)
            step = ASR_RATE * 2
            total = max(len(a) for a in audio.values())
            for i in range(0, total, step):
                for t, a in audio.items():
                    if i < len(a):
                        pipe.feed(t, a[i:i + step])
                self.hub.publish({"type": "progress", "id": mid, "pct": round(i * 90 / total),
                                  "text": "認識中"})
            pipe.finish(wait_translation=True, progress_id=mid)
            m.save_meta()
            if not m.lines:
                self.hub.publish({"type": "progress", "id": mid, "pct": 0, "done": True, "empty": True,
                                  "text": "音声から発言を認識できませんでした。無音か音が小さすぎる録音の可能性があります(別の音声ファイルでお試しください)"})
                return
            self.hub.publish({"type": "progress", "id": mid, "pct": 100, "text": "完了", "done": True})
            if claude_configured():
                threading.Thread(target=self.summarize, args=(mid,), daemon=True).start()
        except Exception as e:
            self.hub.publish({"type": "progress", "id": mid, "pct": 0, "text": f"失敗:{e}", "done": True})
        finally:
            self.set_status("idle", "")

    def respeak(self, mid, people=None):
        """話者だけ分け直す:文字・翻訳はそのまま、会議全体の声の特徴でまとめて分ける"""
        with self.lock:
            if self.status != "idle":
                raise RuntimeError("録音中、または別の会議を処理中です。しばらくしてからお試しください")
            self.set_status("processing", "話者を分け直しています…")
        try:
            m = Meeting(REC_DIR / mid)
            if people:
                m.meta["people"] = people
            people = m.meta.get("people")
            eng = self.engine
            groups = {"them": [r for r in m.lines.values() if str(r.get("sid", "")).startswith("them")],
                      "room": [r for r in m.lines.values() if re.fullmatch(r"p\d+", str(r.get("sid", "")))]}
            has_me = any(r.get("sid") == "me" for r in m.lines.values()) or (m.dir / "me.wav").exists()
            done_tracks = [t for t in groups if groups[t] and (m.dir / f"{t}.wav").exists()]
            if not done_tracks:
                raise RuntimeError("録音ファイル、または分けられる話者が見つかりません")
            for ti, t in enumerate(done_tracks):
                with wave.open(str(m.dir / f"{t}.wav")) as w:
                    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
                vad = eng.new_vad()
                segs = []

                def drain():
                    while not vad.empty():
                        sg = vad.front
                        x = np.array(sg.samples)
                        vad.pop()
                        segs.append((sg.start / ASR_RATE, len(x) / ASR_RATE, eng.embed(x)))
                win = eng.window
                for i in range(0, len(a) - win, win):
                    vad.accept_waveform(a[i:i + win])
                    if i % (win * 500) == 0:
                        drain()
                        self.hub.publish({"type": "progress", "id": mid, "text": "声の特徴を分析中",
                                          "pct": round((ti + i / len(a)) * 90 / len(done_tracks))})
                vad.flush()
                drain()
                if not segs:
                    continue
                n = (max(1, int(people) - 1) if has_me else int(people)) if people else None
                lab = recluster([x[2] for x in segs], [x[1] for x in segs], n)
                starts = np.array([x[0] for x in segs])
                prefix = "them" if t == "them" else "p"
                for r in groups[t]:
                    j = int(np.argmin(np.abs(starts - r["offset"])))
                    if abs(starts[j] - r["offset"]) < 1.5:
                        m.update_line({"id": r["id"], "sid": f"{prefix}{lab[j] + 1}"})
            m.meta["speakers"] = {}  # 番号が変わるので、前に付けた名前はリセット
            m.save_meta()
            self.hub.publish({"type": "progress", "id": mid, "pct": 100, "text": "完了", "done": True, "respeak": True})
        except Exception as e:
            self.hub.publish({"type": "progress", "id": mid, "pct": 0, "text": f"失敗:{e}", "done": True})
        finally:
            self.set_status("idle", "")

    def revise(self, mid, instruction):
        """今の議事録を、指示どおりに Gemini で直す"""
        with self.lock:
            if mid in self.summarizing:
                return
            self.summarizing.add(mid)
        self.hub.publish({"type": "summary", "id": mid, "status": "running"})
        try:
            m = self.meeting if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
            text = gemini_revise(m, instruction)
            m = self.meeting if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
            m.meta["summary"] = text
            m.meta.setdefault("revisions", []).append(instruction)
            m.save_meta()
            self.hub.publish({"type": "summary", "id": mid, "status": "done", "summary": text})
        except Exception as e:
            self.hub.publish({"type": "summary", "id": mid, "status": "error", "message": str(e)})
        finally:
            self.summarizing.discard(mid)

    def local_summarize(self, mid):
        """機密モードの議事録作成(バックグラウンド)。進み具合は local_sum イベントで画面へ"""
        with self.lock:
            if mid in self.summarizing:
                return
            self.summarizing.add(mid)
        self.local_busy = True
        pub = lambda pct, text: self.hub.publish({"type": "local_sum", "id": mid, "status": "running", "pct": pct, "text": text})
        try:
            m = self.meeting if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
            out = local_minutes(self, m, pub)
            m = self.meeting if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
            m.meta["summary"] = out
            m.meta["out_lang"] = "ja"
            m.meta["summary_by"] = "local"
            m.meta.pop("zh", None)
            m.save_meta()
            self.hub.publish({"type": "local_sum", "id": mid, "status": "done", "summary": out})
        except Exception as e:
            self.hub.publish({"type": "local_sum", "id": mid, "status": "error", "message": str(e)})
        finally:
            self.local_busy = False
            self.summarizing.discard(mid)

    def summarize(self, mid, lang=None):
        """バックグラウンドで Gemini にまとめてもらい、meta に保存して画面に通知"""
        with self.lock:
            if mid in self.summarizing:
                return
            self.summarizing.add(mid)
        m = self.meeting if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
        lang = lang or m.meta.get("out_lang") or "ja"
        self.hub.publish({"type": "summary", "id": mid, "status": "running"})
        try:
            if not m.lines:
                raise RuntimeError("文字起こしがありません")
            text = claude_summarize(m, lang)
            # 整理期間名稱、筆記可能被改過,重新取最新的
            m = self.meeting if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
            m.meta["summary"] = text
            m.meta["out_lang"] = lang
            m.meta.pop("zh", None)
            m.save_meta()
            self.hub.publish({"type": "summary", "id": mid, "status": "done", "summary": text})
        except Exception as e:
            self.hub.publish({"type": "summary", "id": mid, "status": "error", "message": str(e)})
            self.summarizing.discard(mid)
            return
        self.summarizing.discard(mid)

    def translate_check(self, mid):
        """議事錄整理好之後,接著做中文確認版"""
        with self.lock:
            if mid in self.checking:
                return
            self.checking.add(mid)
        self.hub.publish({"type": "zh", "id": mid, "status": "running"})
        try:
            m = self.meeting if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
            zh = claude_translate_zh(m)
            m = self.meeting if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
            m.meta["zh"] = zh
            m.save_meta()
            self.hub.publish({"type": "zh", "id": mid, "status": "done"})
        except Exception as e:
            self.hub.publish({"type": "zh", "id": mid, "status": "error", "message": str(e)})
        finally:
            self.checking.discard(mid)

    def update_meta(self, mid, data):
        m = self.meeting.refresh() if self.meeting and self.meeting.id == mid else Meeting(REC_DIR / mid)
        for k in ("name", "notes", "notes_after", "speakers", "summary", "out_lang", "length", "style_note", "digests", "turns", "summary_zh", "summary_zh_src"):
            if k in data:
                if k == "summary" and data[k] != m.meta.get("summary"):
                    m.meta.pop("zh", None)  # 手動改了議事錄,中文確認版要重做
                m.meta[k] = data[k]
        m.save_meta()
        if "length" in data or "style_note" in data:  # 次の会議もこの設定から始める
            cfg = load_config()
            for k in ("length", "style_note"):
                if k in data:
                    cfg[k] = data[k]
            save_config(cfg)
        if "speakers" in data:
            self.hub.publish({"type": "speakers", "speakers": m.meta["speakers"]})


GLOSSARY_PATH = BASE / "用語.txt"
GLOSSARY_DEFAULT = """# よく聞き間違える言葉:1行に「間違った書き方=正しい書き方」。保存すると次の発言から反映
# 例:田中産業=タナカ産業
"""
_glossary = {"mtime": None, "pairs": []}
TERMS_PATH = BASE / "對照表.txt"  # 「台灣說法=日文說法」,翻譯後面標出對方的說法
_terms = {"mtime": None, "rows": []}


def read_text_any(path):
    """お客様がメモ帳などで編集した文字ファイルを読む。UTF-8 でなくても(Shift-JIS など)読めるようにする(2026-12-11)"""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp932", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def load_terms():
    """讀 對照表.txt(改過才重讀)。回傳 [(台灣說法list, 日文說法list)]"""
    try:
        mt = TERMS_PATH.stat().st_mtime
        if mt != _terms["mtime"]:
            rows = []
            for line in read_text_any(TERMS_PATH).splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    tw, ja = line.split("=", 1)
                    tw = [x.strip() for x in tw.split("、") if x.strip()]
                    ja = [x.strip() for x in ja.split("、") if x.strip()]
                    if tw and ja:
                        rows.append((tw, ja))
            _terms.update(mtime=mt, rows=rows)
    except Exception as e:  # 壊れたファイルでも字幕・翻訳は止めない
        if not isinstance(e, OSError):
            print(f"對照表.txt を読めませんでした(無視して続けます):{e}", flush=True)
        return []
    return _terms["rows"]


def terms_in(text, limit=80):
    """整理/翻譯用:對照表裡在這段文字出現過的詞,回傳「台灣說法=日文說法」清單"""
    out = []
    for tw, ja in load_terms():
        if any(len(w) >= 2 and w in text for w in tw + ja):
            line = f"{'、'.join(tw)}={'、'.join(ja)}"
            if line not in out:
                out.append(line)
    return out[:limit]


def term_hints(text, lang, limit=4):
    """日文句子 → 標出台灣說法;中文句子 → 標出日文說法。例:〔ビード=焊道〕"""
    if not load_terms():
        return ""
    src_i = 0 if lang in ("zh", "yue") else 1
    found = []
    for row in _terms["rows"]:
        src, dst = row[src_i], row[1 - src_i]
        for w in sorted(src, key=len, reverse=True):
            i = text.find(w)
            if i >= 0 and dst[0] not in text:
                found.append((i, i + len(w), w, dst[0]))
                break
    found.sort(key=lambda f: (-(f[1] - f[0]), f[0]))
    used, hints = [], []
    for a, b, w, d in found:  # 長的詞優先,重疊的不重複標
        if all(b <= x or a >= y for x, y in used) and d != w:
            used.append((a, b))
            hints.append((a, f"{w}={d}"))
    hints = [h for _, h in sorted(hints)[:limit]]
    return "〔" + "・".join(hints) + "〕" if hints else ""


def apply_glossary(text):
    try:
        if not GLOSSARY_PATH.exists():
            GLOSSARY_PATH.write_text(GLOSSARY_DEFAULT, encoding="utf-8")
        mt = GLOSSARY_PATH.stat().st_mtime
        if mt != _glossary["mtime"]:
            pairs = []
            for line in read_text_any(GLOSSARY_PATH).splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    a, b = line.split("=", 1)
                    if a.strip():
                        pairs.append((a.strip(), b.strip()))
            pairs.sort(key=lambda p: -len(p[0]))
            _glossary.update(mtime=mt, pairs=pairs)
    except Exception as e:  # 壊れたファイルでも字幕・翻訳は止めない
        if not isinstance(e, OSError):
            print(f"用語.txt を読めませんでした(無視して続けます):{e}", flush=True)
    for a, b in _glossary["pairs"]:
        text = text.replace(a, b)
    return text


FILLERS_EN = {"okay", "ok", "yeah", "yes", "no", "uh", "um", "hmm", "oh", "so", "different", "right", "i", "o"}


def is_noise(lang, text):
    """雜音、咳嗽、鍵盤聲常被辨識成單字或別的語言,這些不顯示"""
    core = re.sub(r"[\s、。,.!?！？…・「」()()\-]", "", text)
    if not core:
        return True
    if lang not in ("ja", "zh", "en", "yue"):
        return True
    if re.fullmatch(r"[嗯啊呃哦喔欸唔恩额噢]+", core):
        return True
    if lang == "en" and len(text.split()) <= 2 and core.lower().strip(".") in FILLERS_EN | {w + "." for w in FILLERS_EN}:
        return True
    if lang in ("zh", "yue") and len(core) <= 1:
        return True
    return False


class Pipeline:
    """音軌 → 斷句 → 辨識 → 說話者 → 翻譯。錄音中和重新辨識共用"""

    def __init__(self, app, m, start, live=True):
        self.app, self.m, self.start, self.live = app, m, start, live
        self.eng = app.engine
        self.tracks = m.meta.get("tracks") or ["room"]
        self.vads = {t: self.eng.new_vad() for t in self.tracks}
        self.bufs = {t: np.zeros(0, np.float32) for t in self.tracks}
        self.fed = {t: 0 for t in self.tracks}
        people = m.meta.get("people")
        others = max(1, int(people) - 1) if people and "me" in self.tracks else (int(people) if people else None)
        self.trackers = {"them": SpeakerTracker("them", others), "room": SpeakerTracker("p", others)}
        # 面對面+個人麥克風:現場麥克風也會收到我的聲音,要等我方音軌處理到同一時間點再判斷
        self.dedupe = "me" in self.tracks and "room" in self.tracks
        self.me_spans = []
        self.pending = []
        self.rid = max(m.lines) if m.lines else 0
        self.embs = []  # (行id, 音軌, 聲紋, 秒數):重新辨識結束後整場一起分群
        self.tr_q = queue.Queue()
        self.tw = threading.Thread(target=self.translate_worker, daemon=True)
        self.tw.start()

    def feed(self, track, x):
        eng = self.eng
        b = np.concatenate([self.bufs[track], x])
        v = self.vads[track]
        while len(b) >= eng.window:
            v.accept_waveform(b[: eng.window])
            b = b[eng.window:]
        self.bufs[track] = b
        self.fed[track] += len(x)
        self.drain(track)

    def drain(self, track, final=False):
        v = self.vads[track]
        while not v.empty():
            seg = v.front
            item = (track, seg.start, np.array(seg.samples))
            v.pop()
            if self.dedupe and track == "room":
                self.pending.append(item)
            else:
                if track == "me":
                    self.me_spans.append((seg.start, seg.start + len(item[2])))
                self.handle(*item)
        if self.dedupe:
            ready = self.fed.get("me", 0) - 3 * ASR_RATE
            keep = []
            for it in self.pending:
                if final or it[1] + len(it[2]) < ready:
                    self.handle(*it)
                else:
                    keep.append(it)
            self.pending = keep

    def overlap_me(self, a, n):
        b = a + n
        ov = sum(max(0, min(b, y) - max(a, x)) for x, y in self.me_spans if y > a and x < b)
        return ov / max(1, n)

    def handle(self, track, start, samples):
        eng, m = self.eng, self.m
        if self.dedupe and track == "room" and self.overlap_me(start, len(samples)) > 0.5:
            return  # 我在講話時現場麥克風收到的聲音,以個人麥克風為準
        lang, text = eng.transcribe(samples)
        if is_noise(lang, text):
            return
        secs = len(samples) / ASR_RATE
        if track == "me":
            sid = "me"
        else:
            emb = eng.embed(samples)
            sid = self.trackers[track].assign(emb, secs)
        self.rid += 1
        if track != "me" and not self.live:
            self.embs.append((self.rid, track, emb, secs))
        t = start / ASR_RATE
        r = {"id": self.rid, "sid": sid, "offset": round(t, 2),
             "time": (self.start + dt.timedelta(seconds=t)).strftime("%H:%M:%S"),
             "lang": lang, "text": text}
        m.update_line(r)
        if self.live:
            self.app.hub.publish({"type": "line", **r})
            print(f"[{r['time']}] {m.speaker_name(sid)} ({lang}) {text}")
        if self.app.translator and lang in NLLB_LANG:
            # 日本語→中国語は「おまけ」:翻訳が詰まっているときは飛ばして、中国語・英語→日本語を先に出す(2026-12-11)
            if lang != "ja" or (load_config().get("translate_ja") and self.tr_q.qsize() < 3):
                self.tr_q.put(r)

    def translate_worker(self):
        while True:
            r = self.tr_q.get()
            if r is None:
                return
            try:
                self.translate_one(r)
            except Exception as e:  # 1 文の失敗で翻訳全体が止まらないようにする(2026-12-11 お客様報告「中国語が日本語にならない」)
                print(f"翻訳でエラー(次の文から続けます):{e}", flush=True)

    def translate_one(self, r):
        if r.get("lang") == "ja" and self.tr_q.qsize() >= 3:
            return  # 日本語→中国語は詰まっているときは飛ばす
        # 翻譯跟不上時,把同一人連續的片段合成一句一起翻(較快,也較通順),翻譯放在最後一段下面
        while self.live and len(r["text"]) < 120:
            try:
                nxt = self.tr_q.get_nowait()
            except queue.Empty:
                break
            if nxt is None or nxt.get("sid") != r.get("sid") or nxt["lang"] != r["lang"]:
                self.tr_q.queue.appendleft(nxt)
                break
            r = dict(nxt, text=r["text"] + nxt["text"])
        try:
            zh = apply_glossary(self.app.translator(r["text"], r["lang"]))
        except Exception as e:
            zh = f"(翻訳できませんでした:{e})"
        try:
            hint = term_hints(r["text"], r["lang"])
        except Exception:
            hint = ""
        zh = f"{zh} {hint}".strip() if hint else zh
        if zh:
            self.m.update_line({"id": r["id"], "zh": zh})
            if self.live:
                self.app.hub.publish({"type": "line", "id": r["id"], "zh": zh})

    def finish(self, wait_translation=False, progress_id=None):
        for t in self.tracks:
            self.vads[t].flush()
            self.drain(t)
        if self.dedupe:
            self.drain("room", final=True)
        total = self.tr_q.qsize()
        self.tr_q.put(None)
        if wait_translation:
            while self.tw.is_alive():
                self.tw.join(timeout=1)
                if progress_id and total:
                    left = self.tr_q.qsize()
                    self.app.hub.publish({"type": "progress", "id": progress_id,
                                          "pct": 90 + round((total - left) * 10 / total), "text": "翻訳中"})
        else:
            self.tw.join(timeout=20)

        if not self.live and self.embs:
            self.relabel()

    def relabel(self):
        """重新辨識完:用整場的聲紋重新分說話者(比錄音中邊聽邊分準)"""
        people = self.m.meta.get("people")
        has_me = "me" in self.tracks
        n = (max(1, int(people) - 1) if has_me else int(people)) if people else None
        for t in ("them", "room"):
            rows = [x for x in self.embs if x[1] == t]
            if len(rows) < 2:
                continue
            lab = recluster([x[2] for x in rows], [x[3] for x in rows], n)
            prefix = "them" if t == "them" else "p"
            for (rid, _, _, _), k in zip(rows, lab):
                if rid in self.m.lines:
                    self.m.update_line({"id": rid, "sid": f"{prefix}{k + 1}"})
        self.m.meta["speakers"] = {}

def list_meetings():
    if not REC_DIR.exists():
        return []
    out = []
    for d in sorted(REC_DIR.iterdir(), reverse=True):
        if (d / "meta.json").exists():
            try:
                out.append(Meeting(d).summary())
            except Exception:
                pass
    return out


# ---------- 匯出 ----------

PROMPT_JA = """【議事録作成のお願い】
あなたは会議の議事録を作るアシスタントです。このメッセージには「作り方の指示」と、「----」の行より後に「会議の情報・メモ・文字起こし」がすべて入っています。ほかのファイルを探したり質問を返したりせず、このメッセージだけを読んで、すぐに議事録を作ってください。

以下は会議の文字起こし(音声自動認識のため誤字あり)と私のメモです。日本語で、下記の2つを、指定の区切り行も含めてそのまま出力してください。区切り行以外の前置きや説明は不要です。

=====摘要=====
- 会議全体の要点を短く要約(行数は下の「長さ」の指定に従う)
- 「長さ」が「標準」「詳細」のときだけ、続けて「**各者の主張**」として話者(当方/先方、または話者名)ごとに主張・論点を箇条書き

=====議事録=====
次の構成で書くこと:

**背景**
- 会議に至った経緯・前提を2〜3点

## 1. 結論
- 合意した事項、決まった次のアクション(誰が何をするか)

## 2. 情報共有
- 時系列ではなくテーマごとに「**案件概要**」「**スケジュール(見込み)**」「**仕様・技術**」「**進め方**」「**検討中**」などの太字小見出しで分けて箇条書き(該当しない見出しは省略、必要なら追加)

## 3. ToDo
- 内容(期限) の形式。担当が当方以外なら先頭に担当者名

書き方のルール:
- です・ます調にしない。体言止めや「〜する」で簡潔に
- 数値・規模・日付・型番は省略せず具体的に残す
- 見込みや未確定の情報は「見込み」「未確定」「要確認」と明記。先方の説明だけで裏付けがない情報は「先方説明に基づく」と付記
- 認識誤りと思われる箇所は文脈から補正し、判断できない部分は「要確認」と書く
- 中国語・英語の発言も日本語でまとめる。社名・人名・型番は原語のまま残してよい
- 話者ラベルは音声から自動推定したもので誤りが多い。誰の発言かは内容(自社/御社などの言い方、質問と回答の流れ)から判断すること
- メモは私が書いたもので正確。メモの内容は必ず議事録に反映し、文字起こしと食い違う場合はメモを優先する

重複を書かないルール(最重要):
- 同じ事実・同じ決定事項は議事録の中で1回だけ書く。背景・結論・情報共有・ToDo の間で言い換えて繰り返さない
- 結論に書いたことは情報共有に書かない。ToDo は「誰が・何を・いつまでに」だけにし、結論の言い換えにしない
- 会議中に何度も出た話は1つにまとめる。あいさつ・雑談・自己紹介・確認のための繰り返しは書かない
- 1項目は1行。前置き・感想・「〜について話し合った」のような中身のない文は書かない
"""

PROMPT_ZH = """以下是一場會議的逐字稿(語音自動辨識,可能有錯字)和我的筆記。
請輸出下面兩個部分,分隔行也要原樣保留。分隔行以外不需要任何開場白或說明。

=====摘要=====
- 用 3~5 行摘要整場會議
- 接著以「**各方主張**」為標題,依說話者(我方/對方,或說話者名稱)條列各自的主張與論點

=====議事録=====
依照以下結構撰寫:

**背景**
- 這場會議的來由與前提,2~3 點

## 1. 結論
- 達成共識的事項、決定的下一步(誰做什麼)

## 2. 情報共有
- 依主題用「**案件概要**」「**時程(預估)**」「**規格・技術**」「**進行方式**」「**檢討中**」等粗體小標分組條列(不適用的小標省略,需要時可增加)

## 3. ToDo
- 內容(期限)的格式。負責人不是我方時,開頭寫上負責人

寫法規則:
- 簡潔條列,不要寫成長句
- 數字、規模、日期、型號不要省略,具體保留
- 預估或未確定的資訊註明「預估」「未確定」「待確認」。只有對方口頭說明、沒有佐證的資訊註明「對方說明」
- 看起來是辨識錯誤的地方依上下文修正,無法判斷的加上(?)
- 說話者標籤是依聲音自動判斷,常有錯誤。是誰說的請依內容判斷(例如「我們公司/貴公司」的說法、提問與回答的順序)
- 筆記是我自己寫的,內容正確。筆記的內容一定要寫進議事錄,和逐字稿有出入時以筆記為準
"""

SEP_SUMMARY = "=====摘要====="
SEP_MINUTES = "=====議事録====="


def fmt_duration(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def speaker_names(m):
    names = []
    for r in m.sorted_lines():
        n = m.speaker_name(r["sid"])
        if n not in names:
            names.append(n)
    return names


LENGTHS = {
    "short": ("簡潔", "【長さ:簡潔】摘要は3行以内(「各者の主張」は書かない)。議事録は A4 で1枚以内。背景は1〜2点、各見出しは要点だけ3〜5項目まで"),
    "normal": ("標準", "【長さ:標準】摘要は3〜5行、「各者の主張」は話者ごとに2〜3点まで。議事録は A4 で1〜2枚"),
    "long": ("詳細", "【長さ:詳細】摘要は5行程度で「各者の主張」も書く。議事録は数値・経緯・理由を省略せず詳しく(ただし重複は書かない)"),
}


def style_lines(meta):
    """議事録の長さと、お客様が書いた「書き方の希望」"""
    cfg = load_config()
    length = meta.get("length") or cfg.get("length") or "short"
    note = meta.get("style_note")
    if note is None:
        note = cfg.get("style_note", "")
    out = ["■ 長さ", LENGTHS.get(length, LENGTHS["short"])[1]]
    if note.strip():
        out += ["", "■ 書き方の希望(上の構成やルールと違っても、こちらを最優先で守ること)", note.strip()]
    return out


def prompt_ja():
    """議事録の指示文。お客様が画面で編集したものがあればそれを使う(区切り行がない・空のときは標準に戻す)"""
    t = (load_config().get("prompt_ja") or "").strip()
    return t + "\n" if prompt_ok(t) else PROMPT_JA


def prompt_ok(t):
    return bool(t) and SEP_SUMMARY in t and SEP_MINUTES in t


def claude_prompt(m, lang="ja", audio=False):
    meta = m.meta
    ja = lang == "ja"
    out = [
        prompt_ja() if ja else PROMPT_ZH,
        *style_lines(meta),
        *(["", "■ 録音について", "会議の録音(音声)を添付している。下の文字起こしは自動認識で聞き間違いが多いので、内容・数字・固有名詞は音声を聞いて正しく直すこと。話者の区別も声で判断すること。"] if audio else []),
        "----",
        f"{'会議名' if ja else '會議名稱'}:{meta.get('name', '')}",
        f"{'日時' if ja else '日期'}:{meta.get('start', '')[:16].replace('T', ' ')}({fmt_duration(meta.get('duration', 0))})",
        f"{'形式' if ja else '形式'}:{('オンライン' if ja else '線上會議') if meta.get('mode') == 'online' else ('対面' if ja else '面對面')}",
        f"{'話者' if ja else '說話者'}:{'、'.join(speaker_names(m))}",
        "",
        "■ " + ("メモ(会議中)" if ja else "我的筆記(會議中)"),
        meta.get("notes", "").strip() or "(なし)",
        "",
        "■ " + ("メモ(会議後に追記)" if ja else "我的筆記(會後追加)"),
        meta.get("notes_after", "").strip() or "(なし)",
        "",
        "■ " + ("文字起こし" if ja else "逐字稿"),
    ]
    apply_glossary("")
    terms = sorted({b for _, b in _glossary["pairs"] if b})
    if terms:
        out[-1:-1] = ["■ " + ("用語(正しい表記)" if ja else "專有名詞(正確寫法)"), "、".join(terms), ""]
    hits = terms_in("\n".join([meta.get("notes", ""), meta.get("notes_after", "")] + [r.get("text", "") for r in m.sorted_lines()]))
    if hits:
        out[-1:-1] = ["■ " + ("用語集(台湾での言い方=日本語。この会議に出た語。日本語の議事録は右側、中国語の場合は左側の表記に統一すること)" if ja else "用語對照(台灣說法=日文說法。本場會議出現的詞。中文議事錄用左邊、日文用右邊的寫法統一)"), *hits, ""]
    # 機器翻譯品質不穩,只給原文,翻譯交給 Claude
    for r in m.sorted_lines():
        out.append(f"[{r.get('time', '')}] {m.speaker_name(r['sid'])}:{r.get('text', '')}")
    return "\n".join(out)


def split_summary(text):
    """把 Claude 的回覆分成 (摘要, 議事録)"""
    text = (text or "").strip()
    if SEP_MINUTES in text:
        a, b = text.split(SEP_MINUTES, 1)
        return a.replace(SEP_SUMMARY, "").strip(), b.strip()
    if SEP_SUMMARY in text:
        return text.replace(SEP_SUMMARY, "").strip(), ""
    return "", text


# ---------- ChatGPT の回答を自動で取り込む(クリップボード監視) ----------

def read_clipboard():
    """Windows のクリップボードの文字を読む(読めなければ None)"""
    if os.name != "nt":
        return None
    u, k = ctypes.windll.user32, ctypes.windll.kernel32
    u.OpenClipboard.argtypes = [ctypes.c_void_p]
    u.GetClipboardData.restype = ctypes.c_void_p
    u.GetClipboardData.argtypes = [ctypes.c_uint]
    k.GlobalLock.restype = ctypes.c_void_p
    k.GlobalLock.argtypes = [ctypes.c_void_p]
    k.GlobalUnlock.argtypes = [ctypes.c_void_p]
    for _ in range(5):  # ほかのアプリが使用中なら少し待つ
        if u.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        return None
    try:
        h = u.GetClipboardData(13)  # CF_UNICODETEXT
        if not h:
            return None
        ptr = k.GlobalLock(h)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            k.GlobalUnlock(h)
    finally:
        u.CloseClipboard()


def clipboard_seq():
    if os.name != "nt":
        return 0
    return ctypes.windll.user32.GetClipboardSequenceNumber()


def looks_like_minutes(text):
    """ChatGPT の回答(議事録)らしいか。こちらが作った依頼文は取り込まない"""
    t = (text or "").strip()
    if len(t) < 30 or "【議事録作成のお願い】" in t or "【議事録の修正のお願い】" in t or "■ 文字起こし" in t:
        return False
    return SEP_SUMMARY in t or SEP_MINUTES in t or ("## 1." in t and "## 3." in t)


class ClipWatch:
    """「ChatGPT 用にコピー」を押してから 30 分間、クリップボードに議事録が入ったら自動で取り込む"""

    def __init__(self, app):
        self.app = app
        self.mid = None
        self.gen = 0

    def start(self, mid):
        self.gen += 1
        self.mid = mid
        threading.Thread(target=self.run, args=(self.gen, mid), daemon=True).start()

    def stop(self):
        self.gen += 1
        self.mid = None

    def run(self, gen, mid):
        seq = clipboard_seq()
        end = time.time() + 1800
        while gen == self.gen and time.time() < end:
            time.sleep(0.7)
            n = clipboard_seq()
            if n == seq:
                continue
            seq = n
            try:
                text = read_clipboard()
            except Exception:
                continue
            if not looks_like_minutes(text):
                continue
            text = text.strip()
            m = Meeting(REC_DIR / mid)
            if text == (m.meta.get("summary") or "").strip():
                continue
            self.app.update_meta(mid, {"summary": text})
            self.app.hub.publish({"type": "summary", "id": mid, "status": "done", "summary": text, "via": "clip"})
            print("ChatGPT の回答を議事録に取り込みました", flush=True)


# ---------- Gemini に聞かせる録音(小さい音声ファイルに変換) ----------
AUDIO_MAX_MIN = 90  # これより長い会議は録音を付けない(Gemini に送れるサイズの上限)


def meeting_audio(m):
    """会議の音声トラックを1本に混ぜて ogg(opus 24kbps)にする。返り値 (bytes, mime)"""
    import av

    tracks = [t for t in ("them", "me", "room") if (m.dir / f"{t}.wav").exists()]
    if not tracks:
        raise FileNotFoundError("録音ファイルがありません")
    mix = None
    for t in tracks:
        with wave.open(str(m.dir / f"{t}.wav")) as w:
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if mix is None:
            mix = a
        else:
            if len(a) > len(mix):
                a, mix = mix, a
            mix = mix.copy()
            mix[:len(a)] += a
    if len(mix) / ASR_RATE > AUDIO_MAX_MIN * 60:
        raise ValueError("long")
    peak = float(np.abs(mix).max() or 1)
    mix = (np.clip(mix / max(peak, 0.05) * 0.9, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    for codec, fmt, mime, rate in (("libopus", "ogg", "audio/ogg", 16000), ("libmp3lame", "mp3", "audio/mp3", 16000),
                                   ("aac", "adts", "audio/aac", 16000)):
        try:
            buf = io.BytesIO()
            with av.open(buf, "w", format=fmt) as c:
                st = c.add_stream(codec, rate=rate)
                st.bit_rate = 16000
                try:
                    st.layout = "mono"
                except Exception:
                    pass
                for i in range(0, len(mix), ASR_RATE * 10):
                    fr = av.AudioFrame.from_ndarray(mix[i:i + ASR_RATE * 10][None, :], format="s16", layout="mono")
                    fr.sample_rate = ASR_RATE
                    for pk in st.encode(fr):
                        c.mux(pk)
                for pk in st.encode(None):
                    c.mux(pk)
            return buf.getvalue(), mime
        except Exception as e:
            print(f"音声の変換({codec})に失敗:{e}", flush=True)
    raise RuntimeError("録音を変換できませんでした")


# ---------- 一鍵更新 ----------

def install_update(code, want):
    """ブラウザが GitHub から取ってきた新しい meeting.py を検査して置き換える"""
    if f'BUILD = "{want}"' not in code or "def main():" not in code:
        raise ValueError("ダウンロードしたファイルが正しくありません。もう一度お試しください")
    compile(code, "meeting.py", "exec")  # 文法エラーのある版は入れない
    me = Path(__file__).resolve()
    bk = BASE / "backup"
    bk.mkdir(exist_ok=True)
    shutil.copy2(me, bk / f"meeting_{BUILD}.py")  # 前の版はここに残す(戻すときはこれを meeting.py に)
    tmp = me.with_suffix(".new")
    tmp.write_text(code, encoding="utf-8", newline="\n")
    os.replace(tmp, me)
    (BASE / "updated.flag").write_text(want, encoding="utf-8")
    print(f"新しい版({want})に更新しました。再起動します…", flush=True)


CONFIG_PATH = BASE / "config.json"  # Gemini の API キー(このパソコンだけに保存)
GEMINI_MODELS = ["gemini-flash-latest", "gemini-2.5-flash"]  # 上から順に試す
GEMINI_KEY_URL = "https://aistudio.google.com/apikey"


def load_config():
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_config(cfg):
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


# ===== 使用統計(2026-11-28):只送「機能名・回数・匿名ID」。会議の内容・文字・音声は送らない =====
STATS_URL = "https://script.google.com/macros/s/AKfycbzKk8YCyvvTMJu0lCRPtWY7fDAL96fP2xO8o27F_55DKs1xdhbU9jeqQEsOs-r2aEM/exec"  # 使用統計 GAS の /exec(空 = 送らない)
STATS_PRODUCT = "meeting_customer"
_stats_q = []
_stats_last = {}
_stats_lock = threading.Lock()


def stats_uid():
    cfg = load_config()
    u = cfg.get("stats_uid")
    if not u:
        u = os.urandom(8).hex()
        cfg["stats_uid"] = u
        try:
            save_config(cfg)
        except OSError:
            pass
    return u


def stats_customer_code():
    p = BASE / "customer.txt"
    try:
        if p.exists():
            line = p.read_text(encoding="utf-8").splitlines()
            if line:
                s = re.sub(r"[^A-Za-z0-9_-]", "", line[0].strip())[:20]
                if s:
                    return s
    except Exception:
        pass
    return ""


def stats_name(method, path):
    # 会議 ID(日時)を * に置き換えて、同じ機能を 1 つにまとめる(内容・名前は送らない)
    return (method + " " + re.sub(r"^/api/meetings/[^/]+", "/api/meetings/*", path))[:40]


def stats_add(name):
    if not STATS_URL or load_config().get("stats_off") or load_config().get("secret"):
        return
    name = re.sub(r"\d{8}-\d{6}", "*", name)[:40]
    now = time.time()
    with _stats_lock:
        if now - _stats_last.get(name, 0) < 30:  # 同じ機能の連打・ポーリングは 30 秒に 1 回だけ数える
            return
        _stats_last[name] = now
        _stats_q.append(name)


def _stats_loop():
    while True:
        time.sleep(60)
        with _stats_lock:
            items = list(_stats_q)
            _stats_q.clear()
        if not items or not STATS_URL:
            continue
        try:
            u = stats_uid()
            c = stats_customer_code()
            it_list = []
            for n in items:
                item = {"p": STATS_PRODUCT, "f": n, "u": u, "b": BUILD}
                if c:
                    item["c"] = c
                it_list.append(item)
            body = json.dumps({"items": it_list}).encode()
            urllib.request.urlopen(urllib.request.Request(STATS_URL, data=body, headers={"Content-Type": "text/plain"}), timeout=15).read()
        except Exception:
            pass


threading.Thread(target=_stats_loop, daemon=True).start()


def gemini_configured():
    return bool(load_config().get("gemini_key"))


def claude_configured():
    """サーバー側の自動まとめは使わない(会社のネットワークでも動くよう、Gemini はブラウザから呼ぶ)"""
    return False


_pac = {"session": None}


def http_post(url, body, headers, timeout):
    """ブラウザと同じネットワーク設定(会社のプロキシ・証明書)で POST する。(status, text) を返す"""
    try:
        import truststore  # Windows の証明書ストアを使う(会社の SSL 検査対策)

        truststore.inject_into_ssl()
    except Exception:
        pass
    try:
        from pypac import PACSession  # Windows のプロキシ自動設定(PAC)を読む
    except Exception:
        PACSession = None
    if PACSession:
        import requests

        if _pac["session"] is None:
            _pac["session"] = PACSession()
            try:
                pac = _pac["session"].get_pac()
                print("ネットワーク:" + ("会社のプロキシ自動設定(PAC)を使用" if pac else "PAC なし(Windows のプロキシ設定または直接接続)"), flush=True)
            except Exception as e:
                print(f"ネットワーク:PAC の読み込みに失敗({e})", flush=True)
        try:
            r = _pac["session"].post(url, data=body, headers=headers, timeout=timeout)
            return r.status_code, r.text
        except requests.exceptions.Timeout:
            raise TimeoutError()
        except requests.exceptions.SSLError as e:
            raise RuntimeError(f"安全な接続(SSL)を確立できません:{e}")
        except requests.exceptions.ProxyError as e:
            raise RuntimeError(f"会社のプロキシ経由で接続できません:{e}")
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(f"Google に接続できません:{e}")
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError) or "timed out" in str(e.reason):
            raise TimeoutError()
        raise RuntimeError(f"Google に接続できません:{e.reason}")


def gemini_call(key, text, timeout=300):
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": text}]}],
                       "generationConfig": {"temperature": 0.3}}).encode("utf-8")
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    last = None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            code, raw = http_post(url, body, headers, timeout)
        except TimeoutError:
            raise RuntimeError(f"Google から {timeout} 秒応答がありません。ネットワークの設定(プロキシ等)で Google AI への接続ができない可能性があります")
        if code != 200:
            msg = raw
            try:
                msg = json.loads(raw)["error"]["message"]
            except Exception:
                pass
            if code == 404:  # モデル名が古い → 次を試す
                last = msg
                continue
            if code in (400, 401, 403) and "key" in msg.lower():
                raise RuntimeError("API キーが正しくありません。設定し直してください")
            if code == 429:
                raise RuntimeError("今日の無料枠を使い切ったか、混み合っています。しばらくしてから、または ChatGPT にコピーしてください")
            raise RuntimeError(f"Gemini エラー({code}):{msg}")
        d = json.loads(raw)
        parts = ((d.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        out = "".join(p.get("text", "") for p in parts).strip()
        if not out:
            raise RuntimeError("Gemini から回答がありませんでした。ChatGPT にコピーしてお試しください")
        return out
    raise RuntimeError(f"使えるモデルが見つかりません:{last}")


def gemini_revise(m, instruction):
    key = load_config().get("gemini_key")
    if not key:
        raise RuntimeError("Gemini の API キーが設定されていません")
    return gemini_call(key, revise_text(m, instruction))


def revise_text(m, instruction, with_source=True):
    """with_source=False は ChatGPT 用:文字起こしを付けず短くする(同じチャットに貼れば前の内容も見てくれる)"""
    cur = (m.meta.get("summary") or "").strip()
    if not cur:
        raise RuntimeError("まだ議事録がありません。先に議事録を作ってください")
    rows = [
        "【議事録の修正のお願い】",
        "下の「今の議事録」を「修正の指示」どおりに直し、全文を出し直してください。",
        f"{SEP_SUMMARY} と {SEP_MINUTES} の区切り行は必ず残し、前置きや説明は書かないこと。指示されていない部分は変えないこと。",
        "同じ内容を2回書かないこと(背景・結論・情報共有・ToDo の間で繰り返さない)。",
    ]
    note = (m.meta.get("style_note") if m.meta.get("style_note") is not None else load_config().get("style_note", "")).strip()
    if note:
        rows += [f"いつもの書き方の希望も守ること:{note}"]
    if with_source:
        rows += ["事実の確認が必要なときは、最後の「会議の資料」(文字起こし)を参照すること。"]
    else:
        rows += ["事実の確認が必要なときは、このチャットの前のメッセージ(会議の文字起こし)を参照すること。"]
    rows += ["", "■ 修正の指示", instruction.strip(), "", "■ 今の議事録", cur]
    if with_source:
        rows += ["", "■ 会議の資料", claude_prompt(m, "ja")]
    return "\n".join(rows)


def claude_summarize(m, lang="ja"):
    """名前は元のまま。中身は Gemini で議事録を作る"""
    key = load_config().get("gemini_key")
    if not key:
        raise RuntimeError("Gemini の API キーが設定されていません")
    return gemini_call(key, claude_prompt(m, "ja"))

LOCAL_NOTE_SYS = ("あなたは会議メモ係です。渡された会議の文字起こし(一部分・自動認識で誤字あり)を読み、日本語で要点だけを箇条書きにしてください。"
                  "決まったこと・数字・日付・型番・担当者・宿題(ToDo)・未確定事項を優先し、雑談や相づちは書かない。"
                  "誰の発言か分かるときは先頭に話者名。1行1項目、最大12行。前置きは書かない。")
LOCAL_FINAL_SYS = "あなたは会議の議事録を作るアシスタントです。指示された形式だけを日本語で出力してください。前置きや説明は書かないこと。"
LOCAL_FINAL_FMT = """次の「会議の情報」「メモ」「部分ごとの要点」から議事録を作ってください。出力は次の形式そのまま:

=====摘要=====
- 会議全体の要点を3〜5行

=====議事録=====
**背景**
- 会議の前提を1〜3点

## 1. 結論
- 決まったこと・次のアクション

## 2. 情報共有
- テーマごとに太字の小見出しを付けて箇条書き

## 3. ToDo
- 内容(期限)。担当が分かれば先頭に名前

ルール:体言止めで簡潔に。数字・日付・型番は省略しない。不明確なことは「要確認」と書く。同じ内容を繰り返さない。メモに書かれた内容を最優先する。"""


def local_minutes(app, m, progress):
    """機密モード:このパソコンの Qwen だけで議事録を作る(文字起こし・メモは外部に送らない)。
    Qwen は一度に読める量が少ないので、文字起こしを区切って要点を出し → 最後にまとめる"""
    for _ in range(600):  # ローカル AI の起動待ち(最大 10 分。初回は約 2GB ダウンロード)
        q = app.qwen
        if q and q.healthy():
            break
        if app.qwen is None and app.qwen_status in ("sleep", "failed"):
            threading.Thread(target=app.load_qwen, daemon=True).start()
        progress(0, "このパソコンの AI を起動しています(初回のみ約 2GB ダウンロード)…")
        time.sleep(1)
    else:
        raise RuntimeError("このパソコンの AI を起動できませんでした")
    rows = [f"[{r.get('time', '')}] {m.speaker_name(r['sid'])}:{r.get('text', '')}" for r in m.sorted_lines()
            if (r.get("text") or "").strip()]
    if not rows:
        raise RuntimeError("文字起こしがありません")
    chunks, cur = [], ""
    for r in rows:
        if cur and len(cur) + len(r) > 2400:
            chunks.append(cur)
            cur = ""
        cur += r + "\n"
    chunks.append(cur)
    notes = []
    for i, c in enumerate(chunks):
        progress(int(80 * i / len(chunks)), f"文字起こしを読んでいます({i + 1}/{len(chunks)})…")
        notes.append(q.chat(LOCAL_NOTE_SYS, c, max_tokens=420, timeout=600))
    joined = "\n".join(notes)
    while len(joined) > 4000:  # 長い会議:要点をさらにまとめ直す
        progress(85, "要点を整理しています…")
        half = [joined[i:i + 3000] for i in range(0, len(joined), 3000)]
        joined = "\n".join(q.chat(LOCAL_NOTE_SYS, h, max_tokens=420, timeout=600) for h in half)
    meta = m.meta
    info = [f"会議名:{meta.get('name', '')}",
            f"日時:{meta.get('start', '')[:16].replace('T', ' ')}({fmt_duration(meta.get('duration', 0))})",
            f"話者:{'、'.join(speaker_names(m))}", *style_lines(meta), "",
            "■ メモ(会議中)", (meta.get("notes", "").strip() or "(なし)")[:1500],
            "■ メモ(会議後)", (meta.get("notes_after", "").strip() or "(なし)")[:1500], "",
            "■ 部分ごとの要点", joined]
    progress(90, "議事録を書いています…")
    out = q.chat(LOCAL_FINAL_SYS, LOCAL_FINAL_FMT + "\n\n----\n" + "\n".join(info), max_tokens=1400, timeout=900)
    out = re.sub(r"^```\w*\n?|```$", "", out.strip()).strip()
    if SEP_SUMMARY not in out:
        out = SEP_SUMMARY + "\n" + out
    return out


def parse_check(text):
    summary, minutes = split_summary(text)
    return {"summary": summary, "minutes": minutes}


def new_doc():
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document()
    for name in ("Normal", "Heading 1", "Heading 2", "Heading 3", "Title"):
        st = doc.styles[name]
        st.font.name = "Yu Gothic"
        rpr = st.element.get_or_add_rPr()
        rpr.get_or_add_rFonts().set(qn("w:eastAsia"), "Yu Gothic")
    doc.styles["Normal"].font.size = Pt(10.5)
    return doc


def add_inline(p, text):
    # **粗體** 轉成粗體字
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part:
            p.add_run(part).bold = i % 2 == 1


def add_markdown(doc, text):
    """把 Claude 回覆的簡易 Markdown 轉成 Word 段落"""
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip() in ("---", "***"):
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        s = line.strip()
        if m := re.match(r"^(#{1,4})\s+(.*)", s):
            level = min(len(m[1]), 3)
            doc.add_heading(m[2].replace("**", ""), 1 if level <= 2 else 2)
        elif m := re.match(r"^[-*・•]\s+(.*)", s):
            p = doc.add_paragraph(style="List Bullet 2" if indent >= 2 else "List Bullet")
            add_inline(p, m[1])
        elif s.strip("*::") in ("背景", "背景說明"):
            doc.add_heading(s.strip("*::"), 1)
        elif re.fullmatch(r"\*\*[^*]+\*\*[::]?", s):
            p = doc.add_paragraph()
            add_inline(p, s)
            p.paragraph_format.space_before = docx_pt(8)
            p.paragraph_format.space_after = docx_pt(2)
            p.paragraph_format.keep_with_next = True
        else:
            add_inline(doc.add_paragraph(), s)


def docx_pt(v):
    from docx.shared import Pt

    return Pt(v)


def add_info(doc, m, ja=True):
    meta = m.meta
    t = doc.add_table(rows=0, cols=2)
    t.style = "Light Grid Accent 1"
    rows = [
        ("日時" if ja else "日期", f"{meta.get('start', '')[:16].replace('T', ' ')}({fmt_duration(meta.get('duration', 0))})"),
        ("形式", ("オンライン" if ja else "線上會議") if meta.get("mode") == "online" else ("対面" if ja else "面對面")),
        ("出席者" if ja else "說話者", "、".join(speaker_names(m))),
    ]
    for k, v in rows:
        c = t.add_row().cells
        c[0].text, c[1].text = k, v
    set_widths(t, [3, 13])
    doc.add_paragraph()


def add_notes(doc, m, ja=True):
    notes = m.meta.get("notes", "").strip()
    after = m.meta.get("notes_after", "").strip()
    if notes:
        doc.add_heading("メモ" if ja else "筆記", 1)
        add_markdown(doc, notes)
    if after:
        doc.add_heading("メモ(会議後に追記)" if ja else "筆記(會後追加)", 1)
        add_markdown(doc, after)


def add_transcript(doc, m, ja=True):
    lines = m.sorted_lines()
    has_zh = any(r.get("zh") for r in lines)
    t = doc.add_table(rows=1, cols=4 if has_zh else 3)
    t.style = "Light List Accent 1"
    hdr = ["時刻", "話者", "原文"] + (["日本語訳"] if has_zh else [])
    for c, txt in zip(t.rows[0].cells, hdr):
        c.text = txt
    for r in lines:
        c = t.add_row().cells
        c[0].text = r.get("time", "")
        c[1].text = m.speaker_name(r["sid"])
        c[2].text = r.get("text", "")
        if has_zh:
            c[3].text = r.get("zh", "")
    set_widths(t, [2.3, 2.4, 5.65, 5.65] if has_zh else [2.3, 2.4, 11.3])


def set_widths(table, cms):
    from docx.shared import Cm

    table.autofit = False
    for col, w in zip(table._tbl.tblGrid.gridCol_lst, cms):
        col.w = Cm(w)
    for row in table.rows:
        for cell, w in zip(row.cells, cms):
            cell.width = Cm(w)


EXPORT_KINDS = {"transcript": "文字起こし", "summary": "要約", "minutes": "議事録"}


def export_docx(m, kind, lang="ja"):
    meta = m.meta
    ja = lang != "zh"
    summary, minutes = split_summary(meta.get("summary" if ja else "summary_zh", ""))
    if not ja and kind != "transcript" and not minutes:
        raise ValueError("中文版がまだできていません")
    yymmdd = meta.get("start", "")[2:10].replace("-", "")
    name = meta.get("name") or "会議"
    doc = new_doc()
    if kind == "minutes":
        if not minutes:
            raise ValueError("まだ ChatGPT の議事録が貼り付けられていません")
        doc.add_heading(f"{yymmdd} {name}" + ("" if ja else "(中文)"), 0)
        add_info(doc, m, ja)
        add_markdown(doc, minutes)
    elif kind == "summary":
        if not summary:
            raise ValueError("まだ ChatGPT の要約が貼り付けられていません")
        doc.add_heading(f"{yymmdd} {name}({'要約' if ja else '摘要'})", 0)
        add_info(doc, m, ja)
        add_markdown(doc, summary)
        add_notes(doc, m, ja)
    else:
        doc.add_heading(f"{yymmdd} {name}({'文字起こし' if ja else '逐字稿'})", 0)
        add_info(doc, m, ja)
        add_notes(doc, m, ja)
        doc.add_heading("文字起こし" if ja else "逐字稿", 1)
        add_transcript(doc, m, ja)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------- PDF ----------

PDF_FONTS = [  # Windows 標準の日本語フォント(最初に見つかったものを使う)
    (r"C:\Windows\Fonts\meiryo.ttc", r"C:\Windows\Fonts\meiryob.ttc"),
    (r"C:\Windows\Fonts\YuGothM.ttc", r"C:\Windows\Fonts\YuGothB.ttc"),
    (r"C:\Windows\Fonts\msgothic.ttc", None),
]


def pdf_fonts():
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "JP" in pdfmetrics.getRegisteredFontNames():
        return
    env = os.environ.get("MEETING_PDF_FONT")
    for reg, bold in ([(env, None)] if env else []) + PDF_FONTS:
        if reg and Path(reg).exists():
            pdfmetrics.registerFont(TTFont("JP", reg, subfontIndex=0))
            b = bold if bold and Path(bold).exists() else reg
            pdfmetrics.registerFont(TTFont("JP-B", b, subfontIndex=0))
            reg_jp, bold_jp = reg, b
            for it in (0, 1):
                addMapping("JP", 0, it, "JP")
                addMapping("JP", 1, it, "JP-B")
            break
    else:
        raise ValueError("日本語フォント(メイリオ等)が見つからないため PDF を作れません")
    # 中国語版用(繁体字):Microsoft JhengHei があれば使う。なければ日本語フォントで代用
    zh = [(r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msjhbd.ttc")]
    for reg, bold in zh:
        if Path(reg).exists():
            pdfmetrics.registerFont(TTFont("ZH", reg, subfontIndex=0))
            pdfmetrics.registerFont(TTFont("ZH-B", bold if Path(bold).exists() else reg, subfontIndex=0))
            break
    else:
        pdfmetrics.registerFont(TTFont("ZH", reg_jp, subfontIndex=0))
        pdfmetrics.registerFont(TTFont("ZH-B", bold_jp, subfontIndex=0))
    for it in (0, 1):
        addMapping("ZH", 0, it, "ZH")
        addMapping("ZH", 1, it, "ZH-B")


def export_pdf(m, lang="ja"):
    """要約+議事録の PDF(lang="zh" は中国語版)"""
    from html import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    zh = lang == "zh"
    summary, minutes = split_summary(m.meta.get("summary_zh" if zh else "summary", ""))
    if not minutes:
        raise ValueError("中文版がまだできていません" if zh else "まだ議事録がありません")
    pdf_fonts()
    F, FB = ("ZH", "ZH-B") if zh else ("JP", "JP-B")
    base = dict(fontName=F, wordWrap="CJK", leading=16, fontSize=10.5)
    st = {
        "title": ParagraphStyle("t", **{**base, "fontName": FB, "fontSize": 17, "leading": 24, "spaceAfter": 8}),
        "h1": ParagraphStyle("h1", **{**base, "fontName": FB, "fontSize": 13.5, "leading": 20, "spaceBefore": 12,
                                      "spaceAfter": 4, "textColor": colors.HexColor("#1f3864")}),
        "h2": ParagraphStyle("h2", **{**base, "fontName": FB, "fontSize": 11.5, "leading": 18, "spaceBefore": 8, "spaceAfter": 2}),
        "p": ParagraphStyle("p", **{**base, "spaceAfter": 3}),
        "li": ParagraphStyle("li", **{**base, "leftIndent": 14, "bulletIndent": 4, "spaceAfter": 2}),
        "li2": ParagraphStyle("li2", **{**base, "leftIndent": 28, "bulletIndent": 18, "spaceAfter": 2}),
    }

    def inline(t):
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(t))

    def markdown(text):
        out = []
        for raw in text.splitlines():
            line = raw.rstrip()
            if not line.strip() or line.strip() in ("---", "***"):
                continue
            indent = len(line) - len(line.lstrip(" \t"))
            s = line.strip()
            if mm := re.match(r"^(#{1,4})\s+(.*)", s):
                out.append(Paragraph(inline(mm[2].replace("**", "")), st["h1" if len(mm[1]) <= 2 else "h2"]))
            elif mm := re.match(r"^[-*・•]\s+(.*)", s):
                out.append(Paragraph(inline(mm[1]), st["li2" if indent >= 2 else "li"], bulletText="•"))
            elif s.strip("*:：") == "背景":
                out.append(Paragraph("背景", st["h1"]))
            elif re.fullmatch(r"\*\*[^*]+\*\*[:：]?", s):
                out.append(Paragraph(inline(s), st["h2"]))
            else:
                out.append(Paragraph(inline(s), st["p"]))
        return out

    meta = m.meta
    yymmdd = meta.get("start", "")[2:10].replace("-", "")
    info = Table([["日時", f"{meta.get('start', '')[:16].replace('T', ' ')}({fmt_duration(meta.get('duration', 0))})"],
                  ["形式", "オンライン" if meta.get("mode") == "online" else "対面"],
                  ["出席者", "、".join(speaker_names(m))]],
                 colWidths=[2.6 * cm, 14 * cm])
    info.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), F, 10), ("FONT", (0, 0), (0, -1), FB, 10),
                              ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#dbe5f1")),
                              ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#8eaadb")),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story = [Paragraph(escape(f"{yymmdd} {meta.get('name') or '会議'}"), st["title"]), info, Spacer(1, 10)]
    if summary.strip():
        story += [Paragraph("要約", st["h1"])] + markdown(summary)
    story += [Paragraph("議事録", st["h1"])] + markdown(minutes)
    kept, i = [], 0
    while i < len(story):  # 見出しをページ末尾に残さない
        a = story[i]
        if isinstance(a, Paragraph) and a.style.name in ("h1", "h2") and i + 1 < len(story):
            kept.append(KeepTogether([a, story[i + 1]]))
            i += 2
        else:
            kept.append(a)
            i += 1

    def footer(c, d):
        c.setFont(F, 8)
        c.setFillColor(colors.grey)
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{d.page}")

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title=f"{yymmdd} {meta.get('name') or '会議'}").build(kept, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ---------- 網頁 ----------

def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False)
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def meeting(self, mid):
            if not re.fullmatch(r"\d{8}-\d{6}", mid) or not (REC_DIR / mid / "meta.json").exists():
                raise FileNotFoundError(mid)
            if app.meeting and app.meeting.id == mid:
                return app.meeting.refresh()
            return Meeting(REC_DIR / mid)

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/api/") and path not in ("/api/state", "/api/devices", "/api/meetings", "/api/version", "/api/gemini", "/api/stats") \
                    and not re.fullmatch(r"/api/meetings/[^/]+", path):  # 会議を開いて見るだけ(ポーリング)は数えない
                stats_add(stats_name("GET", path))
            try:
                if path == "/api/stats":
                    return self.send(200, {"on": not load_config().get("stats_off")})
                if path == "/":
                    return self.send(200, PAGE, "text/html; charset=utf-8")
                if path == "/api/state":
                    return self.send(200, app.state())
                if path == "/api/devices":
                    return self.send(200, app.devices())
                if path == "/api/meetings":
                    return self.send(200, list_meetings())
                if m := re.fullmatch(r"/api/meetings/([\d-]+)", path):
                    mt = self.meeting(m[1])
                    return self.send(200, {"id": mt.id, **mt.meta, "lines": mt.sorted_lines(),
                                           "summarizing": mt.id in app.summarizing, "checking": mt.id in app.checking,
                                           "shots": mt.summary()["shots"]})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/prompt", path):
                    q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                    return self.send(200, claude_prompt(self.meeting(m[1]), q.get("lang", ["ja"])[0], q.get("audio") == ["1"]),
                                     "text/plain; charset=utf-8")
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/audio", path):
                    try:
                        data, mime = meeting_audio(self.meeting(m[1]))
                    except ValueError:
                        return self.send(413, {"error": f"{AUDIO_MAX_MIN} 分より長い会議は録音を付けずにまとめます"})
                    return self.send(200, data, mime)
                if path == "/api/version":
                    return self.send(200, {"build": BUILD, "url": UPDATE_BASE})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/docx/(\w+)", path):
                    mt = self.meeting(m[1])
                    kind = m[2] if m[2] in EXPORT_KINDS else "transcript"
                    lang = "zh" if "lang=zh" in self.path else "ja"
                    try:
                        data = export_docx(mt, kind, lang)
                    except ValueError as e:
                        return self.send(400, {"error": str(e)})
                    fname = f"{EXPORT_KINDS[kind]}{'_中文' if lang == 'zh' else ''}_{safe_name(mt.meta.get('name', ''))}_{mt.id[:8]}.docx"
                    (mt.dir / fname).write_bytes(data)
                    disp = "attachment; filename*=UTF-8''" + urllib.parse.quote(fname)
                    return self.send(200, data, "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                     {"Content-Disposition": disp})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/pdf", path):
                    mt = self.meeting(m[1])
                    lang = "zh" if "lang=zh" in self.path else "ja"
                    try:
                        data = export_pdf(mt, lang)
                    except ValueError as e:
                        return self.send(400, {"error": str(e)})
                    fname = f"議事録{'_中文' if lang == 'zh' else ''}_{safe_name(mt.meta.get('name', ''))}_{mt.id[:8]}.pdf"
                    (mt.dir / fname).write_bytes(data)
                    disp = "attachment; filename*=UTF-8''" + urllib.parse.quote(fname)
                    return self.send(200, data, "application/pdf", {"Content-Disposition": disp})
                if path == "/api/gemini":
                    key = load_config().get("gemini_key", "")
                    cfg = load_config()
                    if cfg.get("secret"):  # 機密モード:ブラウザにキーを渡さない(Gemini を使わない)
                        key = ""
                    return self.send(200, {"configured": bool(key), "url": GEMINI_KEY_URL, "key": key, "secret": bool(cfg.get("secret")),
                                           "style": {"length": cfg.get("length", "short"), "style_note": cfg.get("style_note", "")}})
                if path == "/events":
                    return self.events()
                self.send(404, {"error": "not found"})
            except FileNotFoundError:
                self.send(404, {"error": "会議が見つかりません"})
            except Exception as e:
                self.send(500, {"error": str(e)})

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/api/") and not path.startswith("/api/stats"):
                stats_add(stats_name("POST", path))
            try:
                if path == "/api/config":  # 日本語→中国語の翻訳 on/off(body が空なら今の設定を返すだけ)
                    cfg = load_config()
                    body = self.body()
                    if "translate_ja" in body:
                        cfg["translate_ja"] = bool(body["translate_ja"])
                    if body.get("minutes_ai") in ("gemini", "chatgpt"):  # 議事録を作る AI の選択(2026-12-11)
                        cfg["minutes_ai"] = body["minutes_ai"]
                    if "prompt_ja" in body:  # 議事録の指示文(空 = 標準に戻す)
                        t = str(body["prompt_ja"] or "").strip()
                        if t and not prompt_ok(t):
                            return self.send(400, {"error": f"「{SEP_SUMMARY}」と「{SEP_MINUTES}」の 2 行は消さないでください(AI の答えを分けるのに使います)。保存しませんでした"})
                        if t == PROMPT_JA.strip():
                            t = ""
                        cfg["prompt_ja"] = t
                    if body:
                        save_config(cfg)
                    return self.send(200, {"ok": True, "translate_ja": bool(cfg.get("translate_ja")),
                                           "minutes_ai": cfg.get("minutes_ai", "gemini"),
                                           "prompt_ja": cfg.get("prompt_ja") or PROMPT_JA.strip(),
                                           "prompt_custom": bool(cfg.get("prompt_ja")), "prompt_default": PROMPT_JA.strip()})
                if path == "/api/stats/ev":  # 画面のボタン名(id)だけ。文字・内容は送らない
                    f = str(self.body().get("f", ""))
                    if re.fullmatch(r"[A-Za-z0-9_-]{1,30}", f):
                        stats_add("ui:" + f)
                    return self.send(200, {"ok": True})
                if path == "/api/stats":
                    cfg = load_config()
                    cfg["stats_off"] = not self.body().get("on", True)
                    save_config(cfg)
                    return self.send(200, {"on": not cfg["stats_off"]})
                if path == "/api/start":
                    d = self.body()
                    people = d.get("people")
                    app.start(d.get("name", ""), d.get("mode", "online"), d.get("mic"), d.get("speaker"),
                              d.get("my_mic") or None, int(people) if str(people or "").isdigit() else None,
                              False)
                    return self.send(200, {"ok": True})
                if path == "/api/pause":
                    app.pause(bool(self.body().get("paused")))
                    return self.send(200, {"ok": True, "paused": app.pause_evt.is_set()})
                if path == "/api/stop":
                    app.stop()
                    return self.send(200, {"ok": True, "id": app.meeting.id if app.meeting else None})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)", path):
                    self.meeting(m[1])
                    app.update_meta(m[1], self.body())
                    return self.send(200, {"ok": True})
                if path == "/api/import":
                    meta = json.loads(urllib.parse.unquote(self.headers.get("X-Meta") or "%7B%7D"))
                    n = int(self.headers.get("Content-Length") or 0)
                    data = self.rfile.read(n)
                    people = meta.get("people")
                    mid = app.import_audio(data, meta.get("filename", ""), meta.get("name", ""), meta.get("notes", ""),
                                           int(people) if str(people or "").isdigit() else None,
                                           int(meta.get("lastmod") or 0))
                    return self.send(200, {"ok": True, "id": mid})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/summarize", path):
                    self.meeting(m[1])
                    if not gemini_configured():
                        return self.send(400, {"error": "先に Gemini の API キーを設定してください"})
                    threading.Thread(target=app.summarize, args=(m[1], "ja"), daemon=True).start()
                    return self.send(200, {"ok": True})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/revise", path):
                    self.meeting(m[1])
                    ins = str(self.body().get("instruction", "")).strip()
                    if not ins:
                        return self.send(400, {"error": "直してほしいことを書いてください"})
                    if not gemini_configured():
                        return self.send(400, {"error": "先に Gemini の API キーを設定してください"})
                    threading.Thread(target=app.revise, args=(m[1], ins), daemon=True).start()
                    return self.send(200, {"ok": True})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/clipwatch", path):
                    self.meeting(m[1])
                    if self.body().get("on"):
                        app.clip.start(m[1])
                    else:
                        app.clip.stop()
                    return self.send(200, {"ok": True, "supported": os.name == "nt"})
                if path == "/api/update":
                    d = self.body()
                    if app.status == "recording":
                        return self.send(400, {"error": "録音中は更新できません。会議が終わってから押してください"})
                    try:
                        install_update(str(d.get("code", "")), str(d.get("build", "")))
                    except (ValueError, SyntaxError) as e:
                        return self.send(400, {"error": str(e)})
                    threading.Thread(target=lambda: (time.sleep(1.0), os._exit(3)), daemon=True).start()
                    return self.send(200, {"ok": True})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/local_summary", path):
                    self.meeting(m[1])
                    threading.Thread(target=app.local_summarize, args=(m[1],), daemon=True).start()
                    return self.send(200, {"ok": True})
                if path == "/api/secret":  # 機密モード:AI は PC 内だけ、利用統計も送らない
                    cfg = load_config()
                    cfg["secret"] = bool(self.body().get("on"))
                    if cfg["secret"]:
                        cfg["stats_off"] = True
                    save_config(cfg)
                    return self.send(200, {"on": cfg["secret"]})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/revise_prompt", path):
                    mt = self.meeting(m[1])
                    d = self.body()
                    try:
                        return self.send(200, revise_text(mt, str(d.get("instruction", "")), not d.get("short")),
                                         "text/plain; charset=utf-8")
                    except RuntimeError as e:
                        return self.send(400, {"error": str(e)})
                if path == "/api/llm":
                    try:
                        return self.send(200, {"text": app.llm(self.body())})
                    except Exception as e:
                        return self.send(400, {"error": str(e)})
                if path == "/api/gemini":
                    d = self.body()
                    key = str(d.get("key", "")).strip()
                    cfg = load_config()
                    if not key:
                        cfg.pop("gemini_key", None)
                        save_config(cfg)
                        return self.send(200, {"ok": True})
                    if d.get("verified"):  # ブラウザで接続テスト済み
                        cfg["gemini_key"] = key
                        save_config(cfg)
                        print("Gemini の API キーを保存しました", flush=True)
                        return self.send(200, {"ok": True})
                    print("Gemini 接続テスト中…", flush=True)
                    try:
                        gemini_call(key, "「OK」とだけ返してください。", timeout=20)
                    except RuntimeError as e:
                        print(f"Gemini 接続テスト失敗:{e}", flush=True)
                        return self.send(400, {"error": str(e)})
                    print("Gemini 接続テスト成功", flush=True)
                    cfg["gemini_key"] = key
                    save_config(cfg)
                    return self.send(200, {"ok": True})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/respeak", path):
                    self.meeting(m[1])
                    if app.status != "idle":
                        return self.send(400, {"error": "録音中、または別の会議を処理中です。しばらくしてからお試しください"})
                    p = str(self.body().get("people") or "")
                    threading.Thread(target=app.respeak, args=(m[1], int(p) if p.isdigit() else None),
                                     daemon=True).start()
                    return self.send(200, {"ok": True})
                if m := re.fullmatch(r"/api/meetings/([\d-]+)/reprocess", path):
                    self.meeting(m[1])
                    if app.status != "idle":
                        return self.send(400, {"error": "録音中、または別の会議を処理中です。しばらくしてからお試しください"})
                    threading.Thread(target=app.reprocess, args=(m[1],), daemon=True).start()
                    return self.send(200, {"ok": True})
                self.send(404, {"error": "not found"})
            except FileNotFoundError:
                self.send(404, {"error": "会議が見つかりません"})
            except Exception as e:
                self.send(500, {"error": str(e)})

        def events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = app.hub.subscribe()
            try:
                while True:
                    try:
                        e = q.get(timeout=15)
                        self.wfile.write(f"data: {json.dumps(e, ensure_ascii=False)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                app.hub.unsubscribe(q)

    return H


PAGE = r"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KaigiNote</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0' stop-color='%2314b8a6'/%3E%3Cstop offset='1' stop-color='%230f766e'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='64' height='64' rx='14' fill='url(%23g)'/%3E%3Cpath d='M14 13h36a6 6 0 0 1 6 6v20a6 6 0 0 1-6 6H30l-11 9v-9h-5a6 6 0 0 1-6-6V19a6 6 0 0 1 6-6z' fill='%23fff'/%3E%3Crect x='15' y='21' width='28' height='5' rx='2.5' fill='%230f766e'/%3E%3Crect x='15' y='31' width='20' height='5' rx='2.5' fill='%235eead4'/%3E%3C/svg%3E">
<style>
:root{--bg:#f6f7f9;--card:#fff;--text:#1d2329;--muted:#6b7480;--line:#e3e6ea;--accent:#2563eb;--rec:#dc2626;--go:#16a34a;--tr:#9a6700}
*{box-sizing:border-box}
body{margin:0;font-family:"Yu Gothic UI","Meiryo UI","Segoe UI",sans-serif;background:var(--bg);color:var(--text);font-size:15px}
button{font:inherit;cursor:pointer;border:1px solid var(--line);background:var(--card);border-radius:8px;padding:8px 14px}
button:disabled{opacity:.5;cursor:default}
input,select,textarea{font:inherit;border:1px solid var(--line);border-radius:8px;padding:9px 11px;background:#fff;width:100%}
.hidden{display:none!important}
.wrap{max-width:760px;margin:0 auto;padding:32px 16px}
h1{font-size:22px;margin:0 0 20px}
h2{font-size:16px;margin:28px 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px}
.field{margin-bottom:16px}
.field label{display:block;font-size:13px;color:var(--muted);margin-bottom:6px}
.modes{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.mode{border:2px solid var(--line);border-radius:10px;padding:14px;cursor:pointer;background:#fff;text-align:left}
.mode b{display:block;font-size:16px;margin-bottom:4px}
.mode span{font-size:13px;color:var(--muted)}
.mode.on{border-color:var(--accent);background:#eff5ff}
details{margin-bottom:16px;font-size:14px}
summary{cursor:pointer;color:var(--muted)}
.big{width:100%;padding:16px;font-size:18px;font-weight:bold;border:none;border-radius:10px;color:#fff;background:var(--go)}
.big.stop{background:var(--rec)}
.note{font-size:13px;color:var(--muted);margin-top:8px}
.list .item{display:flex;align-items:center;gap:10px;padding:10px 0;border-bottom:1px solid var(--line)}
.list .item:last-child{border-bottom:none}
.list .info{flex:1;min-width:0}
.list .info b{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.list .info span{font-size:13px;color:var(--muted)}
.banner{padding:10px 14px;border-radius:8px;background:#fff7e6;border:1px solid #f5d38a;margin-bottom:16px;font-size:14px}
#rec{display:flex;flex-direction:column;height:100vh}
.bar{display:flex;align-items:center;gap:12px;padding:10px 16px;background:var(--card);border-bottom:1px solid var(--line)}
.dot{width:12px;height:12px;border-radius:50%;background:var(--rec);animation:blink 1.2s infinite}
.dot.off{background:#aaa;animation:none}
@keyframes blink{50%{opacity:.25}}
#timer{font-variant-numeric:tabular-nums;font-weight:bold;min-width:64px}
#recName{flex:1;border-color:transparent;font-weight:bold;font-size:16px}
#recName:hover,#recName:focus{border-color:var(--line)}
.bar .big{width:auto;padding:10px 22px;font-size:16px}
.main{flex:1;display:grid;grid-template-columns:1fr 340px;min-height:0}
#log{overflow-y:auto;padding:16px}
.row{margin:0 0 10px;padding:10px 14px;border-radius:10px;background:var(--card);border-left:5px solid #999}
.meta{font-size:12px;color:var(--muted);margin-bottom:2px}
.who{font-weight:bold;cursor:pointer;border-bottom:1px dashed currentColor}
.src{font-size:19px;line-height:1.5}
.zh{font-size:17px;line-height:1.5;color:var(--tr)}
.side{border-left:1px solid var(--line);background:var(--card);display:flex;flex-direction:column;padding:12px;gap:8px;min-height:0}
.side textarea{flex:1;resize:none;font-size:15px;line-height:1.6}
.side .small{font-size:12px;color:var(--muted)}
#spkList{display:flex;flex-wrap:wrap;gap:6px}
.chip{font-size:13px;padding:4px 10px;border-radius:999px;color:#fff;cursor:pointer;border:none}
.empty{color:var(--muted);text-align:center;margin-top:20vh}
dialog{border:none;border-radius:12px;padding:20px;width:min(600px,94vw)}
dialog::backdrop{background:rgba(0,0,0,.35)}
.step{margin:0 0 18px;font-size:14px;padding-left:38px;position:relative}
.step .num{position:absolute;left:0;top:-2px;width:26px;height:26px;border-radius:50%;background:var(--accent);color:#fff;font-weight:bold;display:flex;align-items:center;justify-content:center}
.step>b{font-size:15px}
.row2{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.preview{border:1px solid var(--line);border-radius:8px;padding:4px 14px;max-height:40vh;overflow:auto;font-size:14px;line-height:1.6;margin-top:8px}
.preview h4{margin:12px 0 4px;font-size:15px}.preview ul{margin:2px 0;padding-left:20px}.preview p{margin:6px 0}
.spin{display:inline-block;width:12px;height:12px;border:2px solid #ccc;border-top-color:#555;border-radius:50%;animation:sp 1s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes sp{to{transform:rotate(360deg)}}
.btns{display:flex;gap:8px;justify-content:flex-end;margin-top:14px;flex-wrap:wrap}
.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
.toast{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);background:#1d2329;color:#fff;padding:10px 18px;border-radius:8px;font-size:14px;z-index:9}
/* 現在の要点(大) + 字幕(小) */
.main{grid-template-columns:var(--c1,minmax(0,1.35fr)) 7px minmax(160px,1fr) 7px var(--c3,280px)}
.gut{cursor:col-resize;background:var(--line);opacity:.5;touch-action:none}.gut:hover,.gut.on{opacity:1;background:var(--accent)}
#digest{overflow-y:auto;padding:16px 18px;border-right:1px solid var(--line);background:#fbfcfe}
.dg-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px}
.dg-head h3{margin:0;font-size:18px;flex:1;white-space:nowrap}
.dg-head .small{font-size:12px;color:var(--muted)}
.dg-head select{width:auto;padding:5px 8px;font-size:13px}
.dg-head button{padding:5px 10px;font-size:13px}
.dg-box{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 16px;margin-bottom:12px}
.dg-box h4{margin:0 0 6px;font-size:15px;color:var(--muted)}
.dg-box ul{margin:0;padding-left:22px}
.dg-box li{font-size:19px;line-height:1.55;margin:2px 0}
.dg-box .none{font-size:14px;color:var(--muted)}
.dg-box.direction{border-left:6px solid var(--accent)}
.dg-box.agreed{border-left:6px solid var(--go)}
.dg-box.open{border-left:6px solid #d97706}
.dg-box.now li{font-size:16px}
.dg-hist summary{font-size:13px}
.dg-hist .item{font-size:13px;color:var(--muted);border-top:1px dashed var(--line);padding:6px 0}
#dgTurn{margin:0 0 12px;padding:10px 12px;border:2px solid #2563eb;border-radius:10px;background:#eff6ff}#dgTurn .tw{font-size:12px;color:#475569;margin-bottom:4px}#dgTurn .tc{font-size:19px;font-weight:bold;line-height:1.45}#dgTurn ul{margin:6px 0 0 18px;padding:0}#dgTurn li{margin:2px 0}
.outs{display:grid;grid-template-columns:repeat(2,minmax(0,200px));gap:6px 16px;margin:8px 0}.outs label{display:flex;gap:6px;align-items:center;font-size:15px;cursor:pointer}.outs input{width:auto}
.dg-wait{color:var(--muted);text-align:center;margin-top:12vh;line-height:1.8}
#log{padding:10px}
#log .row{padding:6px 10px;margin-bottom:6px;border-left-width:4px}
#log .src{font-size:14px;line-height:1.45}
#log .zh{font-size:13px;line-height:1.4}
#log .meta{font-size:11px}
#log .empty{margin-top:10vh;font-size:13px}

@media (max-width:800px){.main{grid-template-columns:1fr!important}.gut{display:none}.side{display:none}#digest{border-right:none;max-height:55vh}}
button:disabled{opacity:.4;cursor:not-allowed;filter:grayscale(1)}
button.copied{background:#1e8e3e!important;color:#fff!important;border-color:#1e8e3e!important}
.txnote{color:#b26a00;font-weight:600;margin:6px 0}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}
.chips button{font-size:13px;padding:4px 10px;border-radius:999px;background:#eef2ff;border-color:#c7d2fe;color:#1e3a8a}
.opt{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:8px}
.opt select{width:auto}
.opt label{font-size:13px;color:var(--muted)}
#upBanner{background:#e8f7ee;border-color:#9fd8b3}
</style></head><body>

<!-- スタート画面 -->
<div id="home" class="wrap">
  <h1>KaigiNote <span id="buildTag" style="font-size:12px;color:var(--muted);font-weight:normal"></span></h1>
  <div id="upBanner" class="banner hidden"><b>新しいバージョンがあります</b> <span id="upNotes"></span>
    <div class="row2"><button id="upBtn" class="primary">⟳ 今すぐ更新</button></div>
    <div class="note">録音・議事録・設定はそのまま残ります。更新は 30 秒ほどで終わり、画面は自動で読み直されます。</div></div>
  <div id="loading" class="banner">モデルを読み込み中です。少しお待ちください(初回のみダウンロードに時間がかかります)…</div>
  <div class="card">
    <div class="field"><label>会議名</label><input id="name" placeholder="例:〇〇社 定例会"></div>
    <div class="field"><label>会議の形式</label>
      <div class="modes">
        <button class="mode on" data-mode="online"><b>オンライン会議</b><span>Teams・Zoom など。イヤホン推奨。自分と相手の声を分けて録音</span></button>
        <button class="mode" data-mode="room"><b>対面</b><span>マイクでその場の声を録音。話者を自動で区別</span></button>
      </div>
    </div>
    <div class="field hidden" id="peopleField"><label>出席人数(自分を含む・任意)</label><input id="people" type="number" min="2" max="20" placeholder="例:4" style="width:120px"></div>
    <details><summary>マイク・スピーカーの設定(通常は変更不要)</summary>
      <div class="field" style="margin-top:10px"><label>マイク</label><select id="mic"></select></div>
      <div class="field" id="spkField"><label>相手の声(イヤホン/スピーカー)</label><select id="speaker"></select></div>
      <div class="field hidden" id="myMicField"><label>自分専用マイク(任意:ピンマイク等。あると自分と他の人をきれいに分けられます)</label><select id="myMic"></select></div>
    </details>
    <button id="startBtn" class="big" disabled>● 録音開始</button>
    <div class="note" id="trNote"></div>
    <button id="importOpen" style="margin-top:10px">⇪ 録音ファイルを取り込む(スマホで録音した会議)</button>
  </div>
  <h2 style="display:flex;justify-content:space-between;align-items:baseline">過去の会議 </h2>
  <div class="card list" id="meetings"><div class="note">まだ記録がありません</div></div>
  <p class="note" style="margin-top:14px"><label><input type="checkbox" id="secOn" style="width:auto"> 🔒 機密モード:AI(要点・議事録)はこのパソコンの中だけで動かし、文字起こし・メモ・録音・利用統計を外部に一切送らない(Gemini・ChatGPT は使いません。議事録は遅く、精度も少し下がります)</label></p>
  <p class="note" style="margin-top:14px"><label><input type="checkbox" id="trJa" style="width:auto"> 日本語も中国語に翻訳する(翻訳が混んでいるときは中国語→日本語を優先します)</label></p>
  <div class="card" id="aiPick" style="margin-top:14px">
    <b>議事録を作る AI</b> <span class="note">(会議の字幕・翻訳はどちらを選んでもこのパソコンの中で動きます)</span>
    <div style="margin-top:6px"><label style="margin-right:18px"><input type="radio" name="minAi" value="gemini" style="width:auto"> Gemini(自動でまとめる)</label>
      <label><input type="radio" name="minAi" value="chatgpt" style="width:auto"> ChatGPT(コピー&貼り付け)</label></div>
    <details id="promptBox" style="margin-top:10px"><summary>議事録の指示を編集する(上級者向け) <span id="promptTag" class="note"></span></summary>
      <div class="note" style="margin:6px 0">ここを書き換えると、AI への「作り方の指示」が変わります(Gemini・ChatGPT 共通)。<b>「=====摘要=====」「=====議事録=====」の 2 行は消さないでください。</b>おかしくなったら「標準に戻す」を押してください。ちょっとした希望だけなら、会議終了後の画面の「議事録の書き方の希望」に書くほうが簡単です。</div>
      <textarea id="promptJa" style="min-height:220px;font-size:13px"></textarea>
      <div class="row2"><button id="promptSave" class="primary">保存</button><button id="promptReset">標準に戻す</button></div></details>
  </div>
  <p class="note" style="margin-top:14px"><label><input type="checkbox" id="statsOn" checked style="width:auto"> 改善のため、使った機能の回数だけを開発者に送る(会議の内容・文字・音声は一切送りません)</label></p>
  <details class="card" id="gemBox" style="margin-top:18px">
    <summary style="cursor:pointer;font-weight:bold">☁ オプション:Gemini(Google の AI)で要点・議事録を自動作成 <span id="gemState" class="note" style="font-weight:normal"></span></summary>
    <div class="banner" style="margin:12px 0;background:#fff7ed;border-color:#fdba74">
      <b>⚠ 使う前にお読みください</b><br>
      ・会議の内容(文字・音声)が Google に送られます。<br>
      ・無料版では、送った内容が Google のサービス改善に使われることがあります。<br>
      ・社外秘の会議では使わないなど、会社のルールを確認してからお使いください。</div>
    <div class="note">使わない場合も、字幕・翻訳・会議中の要点まとめは、このパソコンの中だけで動きます(議事録は ChatGPT などにコピーして作成できます)。Gemini を設定すると、要点がより速く正確になり、うまくいかないときは自動でこのパソコンの AI に切り替わります。</div>
    <button class="openGem" style="margin-top:10px">内容を確認しました。Gemini を設定する</button>
  </details>
</div>

<!-- 録音画面 -->
<div id="rec" class="hidden">
  <div class="bar">
    <div class="dot"></div><div id="timer">0:00</div>
    <input id="recName" title="クリックして会議名を変更">
    <span id="pausedTag" class="hidden" style="font-weight:bold;color:#b45309">一時停止中(録音していません)</span>
    <button id="pauseBtn" class="big">⏸ 一時停止</button>
    <button id="stopBtn" class="big stop">■ 終了</button>
  </div>
  <div class="main">
    <div id="digest">
      <div class="dg-head"><h3 id="dgTitle">📌 現在の要点</h3>
        <span class="small" id="dgStatus"></span>
        <select id="dgLang" title="要点の言語"><option value="ja">日本語</option><option value="zh">中文</option><option value="en">English</option></select>
        <select id="dgInt" title="自動でまとめる間隔"><option value="120">2 分ごと</option><option value="180">3 分ごと</option><option value="300">5 分ごと</option><option value="600">10 分ごと</option><option value="0">自動なし</option></select>
        <button id="dgNow">今すぐまとめる</button></div>
      <div id="dgBody"></div>
    </div>
    <div class="gut" data-g="1" title="ドラッグで幅を変更(ダブルクリックで元に戻す)"></div>
    <div id="log"><div class="empty" id="emptyMsg">聞き取り中… 話し始めるとここに字幕が出ます</div></div>
    <div class="gut" data-g="2" title="ドラッグで幅を変更(ダブルクリックで元に戻す)"></div>
    <div class="side">
      <b>話者</b>
      <div id="spkList"></div>
      <div class="small">名前をクリックすると変更できます。同じ人が別人と判定されたら、同じ名前にすればまとまります。</div>
      <b style="margin-top:8px">メモ</b>
      <textarea id="notes" placeholder="会議中のメモはここへ(自動保存)"></textarea>
      <div class="small" id="saved"></div>
    </div>
  </div>
</div>

<!-- 終了後 -->
<dialog id="done">
  <h3 id="doneTitle" style="margin-top:0">会議が終了しました</h3>
  <div class="field"><label>会議名</label><input id="doneName"></div>
  <div id="aiStatus" class="note" style="margin:-6px 0 12px"></div>
  <div class="step"><span class="num">1</span><b>メモを確認</b> <span class="note">(任意・メモの内容が優先されます)</span>
    <textarea id="doneNotes" style="min-height:60px;margin-top:6px" placeholder="会議中のメモ"></textarea>
    <textarea id="doneAfter" style="min-height:50px;margin-top:6px" placeholder="会議後に思い出したこと・紙のメモなど"></textarea></div>
  <div class="step"><span class="num">2</span><b>AI にまとめてもらう</b>
    <div class="opt"><label>長さ</label><select id="lenSel"><option value="short">簡潔(おすすめ)</option><option value="normal">標準</option><option value="long">詳細</option></select>
      <label id="audWrap"><input type="checkbox" id="audChk" style="width:auto" checked> 録音も Gemini に聞かせる(字幕の聞き間違いを直す・少し時間がかかる)</label></div>
    <details id="styleBox" style="margin:8px 0 0"><summary>議事録の書き方の希望(任意・次の会議にも使われます)</summary>
      <textarea id="styleNote" style="min-height:56px;margin-top:6px" placeholder="例:ToDo は表にする / 先方の発言を中心に / 社外に出せる書き方で / 敬体(です・ます)で"></textarea></details>
    <div id="gemOn"><div class="row2"><button id="gemBtn" class="primary">✨ 自動でまとめる(Gemini)</button></div>
      <div class="note" id="gemNote">会議が終わると自動でまとめます。1〜2分で下に議事録が出ます。</div></div>
    <div id="locOn" class="hidden"><div class="row2"><button id="locBtn" class="primary">🔒 PC 内でまとめる</button></div>
      <div class="note" id="locNote">機密モード:このパソコンの AI だけでまとめます。外部には送りません(1 時間の会議で 15〜30 分ほど)。</div></div>
    <div id="gemOff" class="note">Gemini を設定すると、ボタン1つで自動でまとめられ、この画面の中で直せます(無料)。<a href="#" class="openGem">Gemini を設定する</a></div>
    <details id="gptBox" style="margin:8px 0 0"><summary>ChatGPT を使う(コピー&貼り付け)</summary>
      <div class="row2"><button id="copyBtn">📋 ChatGPT 用にコピー</button>
        <button id="openGpt">ChatGPT を開く</button></div>
      <div class="note">ChatGPT の入力欄で <b>Ctrl+V</b> → Enter。回答の下の「<b>コピー</b>」を押すと、<b>自動でこの画面に入ります</b>(入らないときは下の欄に Ctrl+V)。<br>
        「長すぎる」と言われたら <a href="#" id="saveTxt">テキストファイルで保存</a> して、ChatGPT に添付してください。</div></details></div>
  <div class="step"><span class="num">3</span><b>議事録</b>
    <div class="note">ここで直接直せます(自動保存)。</div>
    <textarea id="doneSummary" style="min-height:110px;margin-top:6px" placeholder="=====摘要===== から始まる回答がここに入ります"></textarea>
    <div id="aiPreview" class="preview hidden"></div>
    <div id="revBox" class="hidden" style="margin-top:10px"><label class="note" style="display:block;margin:0 0 4px">直したいところを書くか、ボタンを押してください(いくつでも組み合わせ可)</label>
      <div class="chips" id="revChips">
        <button data-t="もっと短く、要点だけに">もっと短く</button>
        <button data-t="同じ内容の繰り返しを削って、1回だけにする">重複を削る</button>
        <button data-t="ToDo を「担当者・内容・期限」がわかる形に直す">ToDo を明確に</button>
        <button data-t="社外の人に送っても問題ない書き方にする(社内向けの話・感想は削る)">社外向けに</button>
        <button data-t="です・ます調(敬体)にする">です・ます調</button>
        <button data-t="もう少し詳しく(数字・理由を補う)">もう少し詳しく</button>
      </div>
      <textarea id="revText" style="min-height:56px" placeholder="例:2. の「価格」の部分を削除 / 「王さん」は「汪さん」が正しい / 結論を一番上に"></textarea>
      <div class="row2"><button id="revBtn" class="primary">✏️ Gemini で直す</button>
        <button id="revGpt">📋 ChatGPT 用の修正依頼をコピー</button></div>
      <div class="note" id="revNote"></div></div></div>
  <div class="step"><span class="num">4</span><b>議事録を保存</b> <span class="note">(内容が OK になったら)</span>
    <div class="outs" id="outs">
      <label><input type="checkbox" data-o="pdf-ja"> PDF 日本語</label>
      <label><input type="checkbox" data-o="pdf-zh"> PDF 中文</label>
      <label><input type="checkbox" data-o="word-ja"> Word 日本語</label>
      <label><input type="checkbox" data-o="word-zh"> Word 中文</label></div>
    <div class="row2"><button id="outBtn" class="needs primary">⬇ 保存する</button> <span class="note" id="outNote"></span></div>
    <div class="note">中文は保存するときに AI が日本語の議事録を訳します。ファイルは会議フォルダ(recordings)にも保存されます。</div>
    <div class="note" style="margin-top:8px">文字起こし(全文・自動認識のまま) <button data-kind="transcript" style="font-size:12px;padding:3px 10px">Word で保存</button></div>
    <details style="margin-top:6px"><summary class="note">その他のファイル</summary><div class="row2">
      <button data-kind="summary" class="needs">Word 要約</button></div></details></div>
  <details><summary>話者の分け方・字幕がおかしいとき</summary>
    <div style="margin-top:8px" class="opt"><button id="spkBtn">話者だけ分け直す</button> <label>出席人数(自分を含む)</label><input id="spkN" type="number" min="1" max="20" style="width:80px" placeholder="自動">
      <span class="note" style="margin:0">字幕はそのまま、声の特徴で会議全体をまとめて分け直します(数分)</span></div>
    <div style="margin-top:8px"><button id="reBtn">録音をもう一度認識し直す</button> <span class="note" id="reNote">今の文字起こしは上書きされます(古いものは transcript_prev.jsonl に保存)</span></div>
  </details>
  <div class="btns"><button id="closeBtn">閉じる</button></div>
</dialog>

<dialog id="gemDlg">
  <h3 style="margin-top:0">Gemini の設定(無料・最初の1回だけ)</h3>
  <ol class="note" style="padding-left:18px;line-height:1.9">
    <li><a href="#" id="gemOpen">ここをクリック</a>して Google アカウント(Gmail)でログイン</li>
    <li>「API キーを作成」(Create API key)を押す</li>
    <li>表示されたキー(英数字の長い文字列)をコピーして、下に貼り付け</li>
  </ol>
  <div class="field"><label>API キー</label><input id="gemKey" type="password" placeholder="ここにキーを貼り付け"></div>
  <div class="note">キーはこのパソコンの config.json にだけ保存されます。他の人に教えないでください。<br>※ 無料版では、送った内容が Google のサービス改善に使われることがあります。社外秘の会議では使わないなど、社内ルールに合わせてお使いください。</div>
  <div id="gemMsg" class="hidden" style="margin-top:12px;padding:10px 12px;border-radius:8px;font-size:14px"></div>
  <div class="btns"><button id="gemDel" class="hidden">キーを削除</button><button id="gemClose">閉じる</button><button id="gemSave" class="primary">保存してテスト</button></div>
</dialog>

<dialog id="importDlg">
  <h3 style="margin-top:0">録音ファイルを取り込む</h3>
  <div class="note">スマホのボイスメモなど(m4a・mp3・wav)。取り込むと字幕に変換され、あとは通常の会議と同じ手順です。</div>
  <div class="field" style="margin-top:10px"><label>音声ファイル</label><input id="impFile" type="file" accept="audio/*,.m4a,.mp3,.wav,.aac,.mp4"></div>
  <div class="field"><label>会議名</label><input id="impName" placeholder="例:〇〇社 打ち合わせ"></div>
  <div class="field"><label>メモ(任意)</label><textarea id="impNotes" style="min-height:80px"></textarea></div>
  <div class="field"><label>出席人数(自分を含む・任意)</label><input id="impPeople" type="number" min="2" max="20" style="width:120px"></div>
  <div class="note" id="impNote"></div>
  <div class="btns"><button id="impClose">キャンセル</button><button id="impGo" class="primary">取り込む</button></div>
</dialog>

<script>
const $=s=>document.querySelector(s);
const COLORS=['#2563eb','#db2777','#7c3aed','#ea580c','#0891b2','#65a30d','#b45309','#475569'];
let mode='online', state={}, cur=null, lines={}, speakers={}, t0=0, timerId=null, colorMap={};
function toast(msg){const d=document.createElement('div');d.className='toast';d.textContent=msg;document.body.appendChild(d);setTimeout(()=>d.remove(),2800)}
async function api(path,body){const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const t=await r.text();let j;try{j=JSON.parse(t)}catch{j=t}if(!r.ok)throw new Error(j.error||t);return j}
function fmt(s){s=Math.floor(s);const h=Math.floor(s/3600),m=Math.floor(s/60)%60,x=String(s%60).padStart(2,'0');return h?`${h}:${String(m).padStart(2,'0')}:${x}`:`${m}:${x}`}
function defName(sid){if(sid==='me')return'自分';let m=sid.match(/^(them|p)(\d+)$/);return m?(m[1]==='them'?'相手':'話者')+m[2]:sid}
function spkName(sid){return speakers[sid]||defName(sid)}
function color(sid){if(sid==='me')return'#16a34a';if(!(sid in colorMap))colorMap[sid]=COLORS[Object.keys(colorMap).length%COLORS.length];return colorMap[sid]}
const LANG={ja:'日',zh:'中',yue:'広',en:'英',ko:'韓'};
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}

// ---- スタート画面 ----
document.querySelectorAll('.mode').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.mode').forEach(x=>x.classList.toggle('on',x===b));mode=b.dataset.mode;
  $('#spkField').classList.toggle('hidden',mode!=='online');
  $('#myMicField').classList.toggle('hidden',mode!=='room');$('#peopleField').classList.toggle('hidden',mode!=='room');
  if(mode==='room'){const o=[...$('#mic').options].find(o=>/配列|array|陣列/i.test(o.value));if(o)$('#mic').value=o.value}
  else if(devs)$('#mic').value='';
});
let devs=null;
async function loadDevices(){try{devs=await api('/api/devices');
  $('#mic').innerHTML=`<option value="">自動(現在:${esc(devs.default_mic)})</option>`+devs.mics.map(n=>`<option>${esc(n)}</option>`).join('');$('#mic').value='';
  $('#speaker').innerHTML=`<option value="">自動(現在:${esc(devs.default_speaker)})</option>`+devs.speakers.map(n=>`<option>${esc(n)}</option>`).join('');$('#speaker').value='';
  $('#myMic').innerHTML='<option value="">使わない</option>'+devs.mics.map(n=>`<option>${esc(n)}</option>`).join('');
}catch(e){toast('マイク・スピーカーを読み込めません:'+e.message)}}
async function loadMeetings(){const list=await api('/api/meetings');
  $('#meetings').innerHTML=list.length?list.map(m=>`<div class="item"><div class="info"><b>${esc(m.name||'(名前なし)')}</b><span>${esc(m.date)} ・ ${m.minutes} 分 ・ ${m.lines} 発言</span></div><button data-open="${m.id}">開く / 出力</button></div>`).join(''):'<div class="note">まだ記録がありません</div>';
  document.querySelectorAll('[data-open]').forEach(b=>b.onclick=()=>openDone(b.dataset.open));}
$('#importOpen').onclick=()=>{$('#impFile').value='';$('#impName').value='';$('#impNotes').value='';$('#impPeople').value='';$('#impNote').textContent='';$('#impGo').disabled=false;$('#importDlg').showModal()};
$('#impClose').onclick=()=>$('#importDlg').close();
$('#impFile').onchange=()=>{const f=$('#impFile').files[0];if(f&&!$('#impName').value)$('#impName').value=f.name.replace(/\.[^.]+$/,'')};
let importing=null;
$('#impGo').onclick=async()=>{const f=$('#impFile').files[0];if(!f){toast('音声ファイルを選んでください');return}
  $('#impGo').disabled=true;$('#impNote').innerHTML='<span class="spin"></span>アップロード・変換中…(1時間の録音で約1分)';
  const meta={filename:f.name,name:$('#impName').value,notes:$('#impNotes').value,people:$('#impPeople').value,lastmod:f.lastModified||0};
  try{const r=await fetch('/api/import',{method:'POST',headers:{'X-Meta':encodeURIComponent(JSON.stringify(meta))},body:f});
    const t=await r.text();let j;try{j=JSON.parse(t)}catch{j={error:t}}if(!r.ok)throw new Error(j.error||t);
    $('#importDlg').close();loadMeetings();importing=j.id;await openDone(j.id,true);setTx(true);$('#aiStatus').innerHTML='<span class="spin"></span>字幕に変換中…';toast('取り込み完了。字幕に変換しています')}
  catch(e){$('#impNote').textContent='取り込みに失敗しました:'+e.message;$('#impGo').disabled=false}};
$('#startBtn').onclick=async()=>{$('#startBtn').disabled=true;
  if(mode==='room'&&$('#myMic').value&&$('#myMic').value===$('#mic').value){toast('自分専用マイクと会場マイクは別のものを選んでください');$('#startBtn').disabled=false;return}
  try{await api('/api/start',{name:$('#name').value,mode,mic:$('#mic').value,speaker:$('#speaker').value,
    my_mic:mode==='room'?$('#myMic').value:'',people:mode==='room'?$('#people').value:''});await refresh()}
  catch(e){toast('開始できません:'+e.message);$('#startBtn').disabled=false}};

// ---- 録音画面 ----
// 字幕の自動スクロール:いちばん下を見ているあいだは、新しい発言・あとから付く訳でも常に最新へ(上にスクロールして読んでいるときは止める)
let logStick=true;$('#log').addEventListener('scroll',()=>{const L=$('#log');logStick=L.scrollTop+L.clientHeight>L.scrollHeight-80});
new MutationObserver(()=>{if(logStick)$('#log').scrollTop=$('#log').scrollHeight}).observe($('#log'),{childList:true,subtree:true,characterData:true});
function showRec(m){
  logStick=true;
  cur=m.id;speakers=m.speakers||{};lines={};colorMap={};$('#log').innerHTML='<div class="empty" id="emptyMsg">聞き取り中… 話し始めるとここに字幕が出ます</div>';
  $('#recName').value=m.name;$('#notes').value=m.notes||'';(m.lines||[]).forEach(addLine);
  t0=Date.now()-(state.elapsed||0)*1000;clearInterval(timerId);timerId=setInterval(()=>$('#timer').textContent=fmt((Date.now()-t0)/1000),500);
  $('#home').classList.add('hidden');$('#rec').classList.remove('hidden');renderSpk();setPaused(!!state.paused);
  digests=m.digests||[];turns=m.turns||[];turnSt=null;turnRun='';lastLineAt=0;dgLastId=digests.length?(digests[digests.length-1].upto||0):0;dgLast=Date.now();dgState='';
  api('/api/gemini').then(g=>{gem=g;renderDigest()}).catch(()=>{});renderDigest();
}
// ---- 現在の要点:数分ごとに Gemini で「会議の流れ・合意事項・未決事項・今の話題」をまとめる ----
const LS={get(k,d){try{const v=localStorage.getItem(k);return v===null?d:v}catch(e){return d}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
let digests=[],dgState='',dgMsg='',dgLastId=0,dgLast=Date.now(),dgPaused=false,dgLang=LS.get('dgLang','ja'),dgInt=+LS.get('dgInt','180');
const DG={zh:{title:'📌 目前重點',direction:'🧭 會議走向',agreed:'✅ 目前共識',open:'❓ 還沒結論・要確認',now:'💬 現在在談',none:'(還沒有)',hist:'之前的整理',
    wait:'開始說話後,每隔幾分鐘會在這裡整理「會議走向」和「目前共識」。',upd:'更新',next:'下次',run:'整理中…',tr:'翻譯中…',name:'台灣繁體中文'},
  ja:{title:'📌 現在の要点',direction:'🧭 会議の流れ',agreed:'✅ 合意事項',open:'❓ 未決・要確認',now:'💬 今の話題',none:'(まだなし)',hist:'過去の要点',
    wait:'話し始めると、数分ごとにここに「会議の流れ」と「合意事項」をまとめます。<br>すぐ見たいときは「今すぐまとめる」を押してください。',upd:'更新',next:'次回',run:'まとめ中…',tr:'翻訳中…',name:'日本語'},
  en:{title:'📌 Key points so far',direction:'🧭 Direction',agreed:'✅ Agreed',open:'❓ Open / to confirm',now:'💬 Now discussing',none:'(none yet)',hist:'Earlier summaries',
    wait:'Once people start talking, the direction and agreements will be summarized here every few minutes.',upd:'updated',next:'next',run:'Summarizing…',tr:'Translating…',name:'English'}};
const DG_KEYS=['direction','agreed','open','now'];
const DG_SCHEMA={type:'OBJECT',properties:Object.fromEntries(DG_KEYS.map(k=>[k,{type:'ARRAY',items:{type:'STRING'}}])),required:DG_KEYS};
function dgData(it,lang){return it.lang===lang?it.data:(it.tr&&it.tr[lang])||null}
function hm(d){return d.toTimeString().slice(0,5)}
// ---- 3 つの欄の幅:境目の線をドラッグ(幅はこのパソコンに保存) ----
(function(){const mn=document.querySelector('#rec .main');let c1=0,c3=0;
  try{c1=+localStorage.getItem('colW1')||0;c3=+localStorage.getItem('colW3')||0}catch(e){}
  const apply=()=>{mn.style.setProperty('--c1',c1?c1+'px':'');mn.style.setProperty('--c3',c3?c3+'px':'');if(!c1)mn.style.removeProperty('--c1');if(!c3)mn.style.removeProperty('--c3')};
  const save=()=>{try{localStorage.setItem('colW1',c1||'');localStorage.setItem('colW3',c3||'')}catch(e){}};apply();
  document.querySelectorAll('#rec .gut').forEach(g=>{
    g.onpointerdown=e=>{e.preventDefault();g.setPointerCapture(e.pointerId);g.classList.add('on');
      const r=mn.getBoundingClientRect(),w1=document.querySelector('#digest').getBoundingClientRect().width,w3=document.querySelector('#rec .side').getBoundingClientRect().width;
      g.onpointermove=ev=>{if(g.dataset.g==='1')c1=Math.round(Math.max(200,Math.min(r.width-w3-14-160,ev.clientX-r.left)));
        else{c3=Math.round(Math.max(140,Math.min(r.width-w1-14-160,r.right-ev.clientX)));if(!c1)c1=Math.round(w1)}apply()}};
    g.onpointerup=g.onpointercancel=e=>{g.onpointermove=null;g.classList.remove('on');save()};
    g.ondblclick=()=>{c1=0;c3=0;apply();save()}})})();
function renderDigest(){const L=DG[dgLang]||DG.ja;$('#dgLang').value=dgLang;$('#dgInt').value=String(dgInt);$('#dgTitle').textContent=L.title;
  const last=digests[digests.length-1];
  let st=dgState==='running'?'<span class="spin"></span>'+L.run:dgState==='translating'?'<span class="spin"></span>'+L.tr:dgState==='error'?esc(dgMsg):'';
  if(!st&&last)st=`${last.time} ${L.upd}${last.via==='cloud'?' ☁':last.via==='local'?' 💻':''}`+(dgInt?`・${L.next} ${hm(new Date(dgLast+dgInt*1000))}`:'');
  $('#dgStatus').innerHTML=st;$('#dgNow').disabled=dgState==='running'||(!gem.key&&!localReady());
  if(!gem.key&&!localReady()){$('#dgBody').innerHTML=turnHtml()+'<div class="dg-wait">'+(state.local_ai==='failed'?'ローカル AI を起動できませんでした。':'<span class="spin"></span>このパソコンの AI を準備中です(初回のみ約 2GB ダウンロード)。')+'<br>準備ができると、数分ごとにここへ「会議の流れ」と「合意事項」をまとめます。<br>Gemini(任意)を設定すると、より速く正確になります:<a href="#" class="openGem">Gemini を設定する</a></div>';
    $('#dgBody').querySelectorAll('.openGem').forEach(a=>a.onclick=e=>{e.preventDefault();document.querySelector('.openGem:not(#dgBody .openGem)')?.click()});return}
  if(!last){$('#dgBody').innerHTML=turnHtml()+`<div class="dg-wait">${L.wait}</div>`;return}
  const d=dgData(last,dgLang)||last.data;
  const box=k=>`<div class="dg-box ${k}"><h4>${L[k]}</h4>${(d[k]||[]).length?'<ul>'+d[k].map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':'<div class="none">'+L.none+'</div>'}</div>`;
  const hist=digests.slice(0,-1).reverse().map(it=>{const x=dgData(it,dgLang)||it.data;return `<div class="item"><b>${it.time}</b> ${esc((x.direction||[]).join(' / '))}${(x.agreed||[]).length?'<br>✅ '+esc(x.agreed.join(' / ')):''}</div>`}).join('');
  $('#dgBody').innerHTML=turnHtml()+DG_KEYS.map(box).join('')+(hist?`<details class="dg-hist"><summary>${L.hist}(${digests.length-1})</summary>${hist}</details>`:'');
}
// ---- AI の振り分け:Gemini が設定済みならまず Gemini、失敗・未設定ならこのパソコンのローカル AI ----
let gemDown=0,lastLineAt=0,turns=[],turnRun='',turnSt=null,turnBusy=false;
function localReady(){return state.local_ai==='ready'}
async function aiCall(prompt,schema,ms,localPrompt,maxTok){
  if(gem.key&&Date.now()>gemDown){try{return {text:await gemCall(gem.key,prompt,ms,null,schema),via:'cloud'}}
    catch(e){gemDown=Date.now()+(/無料枠|429/.test(e.message)?1800e3:120e3);console.log('Gemini 失敗 → ローカル',e.message);
      if(!localReady())throw new Error('Gemini がうまく動かず('+e.message+')、このパソコンの AI もまだ準備中です。少し待ってからもう一度お試しください')}}
  const r=await api('/api/llm',{user:localPrompt||prompt,schema,max_tokens:maxTok||450,system:schema?undefined:'指示どおりに出力してください。'});return {text:r.text,via:'local'}}
// ---- さっきの発言:誰かが長く話して 3 秒止まったら、その段落を「結論 → 背景」でまとめる(通訳用) ----
const TURN_MIN={zh:60,yue:60,ja:80,en:120};
const TURN_SCHEMA={type:'OBJECT',properties:{conclusion:{type:'STRING'},background:{type:'ARRAY',items:{type:'STRING'}}},required:['conclusion','background']};
function turnHtml(){const t=turns[turns.length-1];if(!t&&!turnRun)return'';
  const run=turnRun?`<div class="tw"><span class="spin"></span>${esc(turnRun)} さんの発言をまとめ中…</div>`:'';if(!t)return `<div id="dgTurn">${run}</div>`;
  const lab=(t.lang==='ja'?'→ 日本語の要点':'→ 中文重點')+(t.via==='cloud'?' ・☁':' ・💻');
  return `<div id="dgTurn">${run}<div class="tw">🗣 ${esc(t.time)} ${esc(t.who)} さっきの発言 ${lab}</div><div class="tc">${esc(t.data.conclusion||'')}</div>${(t.data.background||[]).length?'<ul>'+t.data.background.slice(0,3).map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':''}</div>`}
async function turnTick(){if(!cur||dgPaused||turnBusy||!lastLineAt||Date.now()-lastLineAt<3000)return;if(!gem.key&&!localReady())return;
  const all=Object.values(lines).filter(l=>l.text).sort((a,b)=>a.id-b.id);const run=[];
  for(let i=all.length-1;i>=0;i--){const l=all[i];if(run.length&&(l.sid!==run[0].sid||l.lang!==run[0].lang))break;run.unshift(l);if(run.length>60)break}
  if(!run.length)return;const lang=run[0].lang,n=run.reduce((a,l)=>a+l.text.length,0);if(!TURN_MIN[lang]||n<TURN_MIN[lang])return;
  const k0=run[0].id,k1=run[run.length-1].id;if(turnSt&&turnSt[0]===k0&&(turnSt[1]===k1||n<turnSt[2]+30))return;
  turnSt=[k0,k1,n];const id=cur,who=spkName(run[0].sid),tl=(lang==='zh'||lang==='yue')?'ja':'zh';
  const text=run.map(l=>l.text).join('').slice(-1500),tn=tl==='ja'?'日本語':'台灣繁體中文';
  const p=`あなたは会議通訳を手伝います。次は ${who} さんが今話し終えた発言です(音声認識の結果で誤字あり)。通訳がこれから相手側に伝えます。\n`+
    `${tn}で JSON を出してください。conclusion = この発言の結論・一番伝えたいこと(1 文)。background = 結論を支える理由・背景・数字・条件(最大 3 つ、各 1 文、大事な順)。`+
    `結論が先、背景はあと。通訳がそのまま話せる自然な文に。数字・日付・社名・型番は残す。発言にないことは書かない。\n\n発言:\n`+text;
  turnBusy=true;turnRun=who;renderDigest();
  try{const r=await aiCall(p,TURN_SCHEMA,15000,null,220);const d=dgJson(r.text);if(cur!==id)return;
    const it={time:(run[0].time||'').slice(0,5),who,src:lang,lang:tl,via:r.via,from:k0,upto:k1,
      data:{conclusion:String(d.conclusion||'').trim(),background:(d.background||[]).map(x=>String(x).trim()).filter(Boolean).slice(0,3)}};
    if(turns.length&&turns[turns.length-1].from===k0){it.n=turns[turns.length-1].n;turns[turns.length-1]=it}else{it.n=turns.length+1;turns.push(it)}
    api('/api/meetings/'+id,{turns}).catch(()=>{});ev('turnSummary')}
  catch(e){console.log('さっきの発言のまとめに失敗',e.message)}
  finally{turnBusy=false;turnRun='';renderDigest()}}
setInterval(turnTick,1000);
function dgClean(o){const r={};DG_KEYS.forEach(k=>{const v=o&&o[k];r[k]=(Array.isArray(v)?v:v?[v]:[]).map(x=>String(x).trim()).filter(Boolean)});return r}
function dgJson(t){return JSON.parse(t.replace(/^```(json)?|```$/g,'').trim())}
async function runDigest(force){if(!cur||(!gem.key&&!localReady())||dgState==='running')return;
  const id=cur,news=Object.values(lines).filter(l=>l.id>dgLastId&&l.text).sort((a,b)=>a.id-b.id);
  const prev=digests.length?digests[digests.length-1].data:null;dgLast=Date.now();
  if(!news.length&&!force)return;
  const tx0=news.map(l=>`[${(l.time||'').slice(0,5)}] ${spkName(l.sid)}:${l.text}`).join('\n');let tx=tx0.slice(-6000);
  const L=DG[dgLang]||DG.ja;dgState='running';renderDigest();
  const p='あなたは会議の記録係です。「前回の要点」と「最新の文字起こし」(音声認識の結果で誤字あり)から、更新した要点を JSON で出してください。\n'+
    '- direction: 会議の流れ。1〜2 文で、何の話から何の話に移り、今どこへ向かっているか\n'+
    '- agreed: ここまでに合意・決定したこと。前回の分は覆らない限り残し、新しいものを足す。数字・日付・担当を具体的に\n'+
    '- open: まだ結論が出ていない・確認や回答が必要なこと。解決したものは消す\n'+
    '- now: 今話している話題(1 つ)\n'+
    `各項目は短い 1 文。文字起こしにないことは書かない。なければ空の配列。すべて${L.name}で書く。\n\n`+
    `会議名:${$('#recName').value}\n`+($('#notes').value.trim()?`メモ:${$('#notes').value.trim().slice(-600)}\n`:'')+
    (prev?'前回の要点:'+JSON.stringify(prev)+'\n':'')+'最新の文字起こし:\n';
  try{const r=await aiCall(p+(tx||'(この間、新しい発言なし)'),DG_SCHEMA,60000,p+(tx0.slice(-2000)||'(この間、新しい発言なし)'));const data=dgClean(dgJson(r.text));if(cur!==id)return;
    if(news.length)dgLastId=news[news.length-1].id;
    const it={n:digests.length+1,time:hm(new Date()),t:Math.round((Date.now()-t0)/1000),lang:dgLang,upto:dgLastId,data,via:r.via};digests.push(it);dgState='';api('/api/meetings/'+id,{digests}).catch(()=>{});ev('digest')}
  catch(e){dgState='error';dgMsg='要点のまとめに失敗:'+e.message}
  dgLast=Date.now();renderDigest()}
async function dgTranslate(){const it=digests[digests.length-1];if(!it||(!gem.key&&!localReady())||dgData(it,dgLang)||dgState==='running')return renderDigest();
  const id=cur,lang=dgLang;dgState='translating';renderDigest();
  try{const out=dgClean(dgJson((await aiCall(`次の JSON の各文字列を自然な${DG[lang].name}に訳してください。構造と項目数はそのまま、JSON だけを出力。\n`+JSON.stringify(it.data),DG_SCHEMA,30000)).text));
    (it.tr=it.tr||{})[lang]=out;dgState='';if(cur===id)api('/api/meetings/'+id,{digests}).catch(()=>{});ev('digestTr')}
  catch(e){dgState='error';dgMsg='翻訳に失敗:'+e.message}renderDigest()}
$('#dgLang').onchange=()=>{dgLang=$('#dgLang').value;LS.set('dgLang',dgLang);dgTranslate()};
$('#dgInt').onchange=()=>{dgInt=+$('#dgInt').value;LS.set('dgInt',dgInt);dgLast=Date.now();renderDigest()};
$('#dgNow').onclick=()=>runDigest(true);
setInterval(()=>{if(cur&&!dgPaused&&dgInt>0&&Date.now()-dgLast>=dgInt*1000)runDigest(false)},5000);
function addLine(r){
  const old=lines[r.id]||{};const L=lines[r.id]={...old,...r};
  let el=document.getElementById('L'+r.id);
  if(!el){$('#emptyMsg')?.remove();el=document.createElement('div');el.className='row';el.id='L'+r.id;
    el.innerHTML='<div class="meta"><span class="who"></span> ・ <span class="tm"></span> ・ <span class="lg"></span></div><div class="src"></div><div class="zh"></div>';
    $('#log').appendChild(el);
    el.querySelector('.who').onclick=()=>rename(L.sid)}
  if(L.sid){el.style.borderLeftColor=color(L.sid);el.querySelector('.who').textContent=spkName(L.sid);el.querySelector('.who').style.color=color(L.sid)}
  el.querySelector('.tm').textContent=L.time||'';el.querySelector('.lg').textContent=LANG[L.lang]||L.lang||'';
  el.querySelector('.src').textContent=L.text||'';el.querySelector('.zh').textContent=L.zh||'';
  if(r.sid&&!old.sid)renderSpk();
}
function renderSpk(){const ids=[...new Set(Object.values(lines).map(l=>l.sid).filter(Boolean))];
  $('#spkList').innerHTML=ids.length?ids.map(s=>`<button class="chip" style="background:${color(s)}" data-sid="${s}">${esc(spkName(s))}</button>`).join(''):'<span class="small">まだ誰も話していません</span>';
  document.querySelectorAll('#spkList .chip').forEach(b=>b.onclick=()=>rename(b.dataset.sid));}
async function rename(sid){const n=prompt('「'+spkName(sid)+'」の新しい名前:',spkName(sid));if(n===null)return;
  speakers={...speakers,[sid]:n.trim()};await api('/api/meetings/'+cur,{speakers});refreshNames()}
function refreshNames(){Object.values(lines).forEach(l=>addLine({id:l.id}));renderSpk()}
let saveT=null;
function autosave(){clearTimeout(saveT);$('#saved').textContent='…';saveT=setTimeout(async()=>{
  try{await api('/api/meetings/'+cur,{name:$('#recName').value,notes:$('#notes').value});$('#saved').textContent='保存しました '+new Date().toLocaleTimeString()}
  catch(e){$('#saved').textContent='保存できません:'+e.message}},800)}
$('#notes').oninput=autosave;$('#recName').oninput=autosave;
function setPaused(p){dgPaused=p;$('#pauseBtn').textContent=p?'▶ 再開':'⏸ 一時停止';$('#pausedTag').classList.toggle('hidden',!p);document.querySelector('#rec .dot').classList.toggle('off',p)}
$('#pauseBtn').onclick=async()=>{const want=!$('#pauseBtn').textContent.includes('再開');$('#pauseBtn').disabled=true;
  try{const r=await api('/api/pause',{paused:want});setPaused(r.paused);toast(r.paused?'一時停止しました。「再開」で同じ会議の続きを録音します':'録音を再開しました')}
  catch(e){toast('失敗しました:'+e.message)}$('#pauseBtn').disabled=false};
$('#stopBtn').onclick=async()=>{if(!confirm('会議を終了しますか?'))return;
  $('#stopBtn').disabled=true;$('#stopBtn').textContent='終了処理中…';clearTimeout(saveT);
  try{await api('/api/meetings/'+cur,{name:$('#recName').value,notes:$('#notes').value});const r=await api('/api/stop',{});
    clearInterval(timerId);$('#rec').classList.add('hidden');$('#home').classList.remove('hidden');
    $('#stopBtn').disabled=false;$('#stopBtn').textContent='■ 終了';await refresh();openDone(r.id,true)}
  catch(e){toast('終了できません:'+e.message);$('#stopBtn').disabled=false;$('#stopBtn').textContent='■ 終了'}};

// ---- 終了後 ----
let doneId=null,sumDirty=false,notesT=null,sumT=null;
async function openDone(id,justEnded){doneId=id;const m=await api('/api/meetings/'+id);
  $('#doneTitle').textContent=m.imported&&justEnded?'録音を取り込みました':justEnded?'会議が終了しました':'会議の記録';
  $('#doneName').value=m.name||'';$('#doneSummary').value=m.summary||'';$('#doneNotes').value=m.notes||'';$('#doneAfter').value=m.notes_after||'';
  $('#aiStatus').textContent='';sumDirty=false;gem=await api('/api/gemini');const cfg=gem.style||{};
  $('#lenSel').value=m.length||cfg.length||'short';$('#styleNote').value=m.style_note!=null?m.style_note:(cfg.style_note||'');
  $('#styleBox').open=!!$('#styleNote').value.trim();$('#spkN').value=m.people||'';
  $('#audWrap').classList.toggle('hidden',!gem.configured);$('#revBtn').classList.toggle('hidden',!gem.configured);$('#revNote').textContent='';
  $('#gemOn').classList.toggle('hidden',!gem.configured);$('#gemOff').classList.toggle('hidden',gem.configured||gem.secret);$('#gptBox').open=(minutesAi==='chatgpt'||!gem.configured)&&!gem.secret;
  $('#gptBox').classList.toggle('hidden',!!gem.secret);$('#revGpt').classList.toggle('hidden',!!gem.secret);$('#locOn').classList.toggle('hidden',!gem.secret);setLoc(locBusy===id?'running':null);
  setGem(gemBusy?'running':null);syncNeeds();renderPreview();$('#done').showModal();
  setTx(importing===id||busyId===id||!(m.lines&&m.lines.length));if(!importing&&busyId!==id&&!(m.lines&&m.lines.length))$('#txNote').textContent='⚠ 文字起こしがありません(音声を認識できませんでした)';
  if(justEnded&&gem.configured&&minutesAi!=='chatgpt'&&!m.summary&&!m.imported)runGem('sum');
  if(justEnded&&gem.secret&&!m.summary&&!m.imported&&m.lines&&m.lines.length)runLocal()}
// ---- 機密モード:このパソコンの AI だけで議事録を作る ----
let locBusy=null;
function setLoc(st,msg){$('#locBtn').disabled=st==='running';
  $('#locBtn').textContent=$('#doneSummary').value.trim()?'🔒 もう一度 PC 内でまとめる':'🔒 PC 内でまとめる';
  if(st==='error')$('#locNote').innerHTML='<span style="color:#991b1b"><b>まとめられませんでした:</b>'+esc(msg||'')+'</span>';
  else if(st!=='running')$('#locNote').textContent='機密モード:このパソコンの AI だけでまとめます。外部には送りません(1 時間の会議で 15〜30 分ほど)。'}
async function runLocal(){if(locBusy)return;try{await saveDone()}catch(e){}locBusy=doneId;setLoc('running');
  $('#locNote').innerHTML='<span class="spin"></span>準備しています…';
  try{await api('/api/meetings/'+doneId+'/local_summary',{})}catch(e){locBusy=null;setLoc('error',e.message)}}
$('#locBtn').onclick=()=>{if($('#doneSummary').value.trim()&&!confirm('今の議事録を作り直しますか?(上書きされます)'))return;runLocal()};
let gem={configured:false,url:'',key:''},gemBusy=false;
let GEM_MODELS=['gemini-flash-latest','gemini-3.8-flash','gemini-flash-lite-latest'],gemThink=true,gemListed='';
const GEM_NET='このパソコンのネットワークから Google AI(generativelanguage.googleapis.com)に接続できません。会社のネットワーク(ファイアウォール・プロキシ)で止められている可能性が高いです。スマホのテザリングにつないで試すか、社内の IT 担当に上のアドレスへの接続許可を依頼してください';
// まず軽い問い合わせ(モデル一覧)で「ネットワークで止められている」か「キーが違う」かを見分ける。使えるモデルもここで最新に並べ直す
async function gemPing(key,ms=12000){const ac=new AbortController();const tm=setTimeout(()=>ac.abort(),ms);let r;
  try{r=await fetch('https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000',{headers:{'x-goog-api-key':key},signal:ac.signal})}
  catch(e){throw new Error(GEM_NET)}finally{clearTimeout(tm)}
  const j=await r.json().catch(()=>({}));const msg=(j.error&&j.error.message)||String(r.status);
  if(r.status===400||r.status===401||r.status===403)throw new Error(/key/i.test(msg)?'API キーが正しくありません。コピーし直して貼り付けてください':'Google に断られました('+r.status+'):'+msg);
  if(!r.ok)throw new Error('Google が混み合っているようです('+r.status+')。しばらくしてからもう一度お試しください');
  const ok=(j.models||[]).filter(x=>(x.supportedGenerationMethods||[]).includes('generateContent')).map(x=>String(x.name).replace(/^models\//,'')).filter(n=>/^gemini-[\d.]+-flash$/.test(n));
  const v=n=>parseFloat(n.split('-')[1])||0;ok.sort((a,b)=>v(b)-v(a));if(ok.length)GEM_MODELS=[...new Set([...ok.slice(0,2),...GEM_MODELS])];gemListed=key}
// Gemini はブラウザから直接呼ぶ(ブラウザと同じネットワーク設定で接続できる)
async function gemCall(key,text,ms,audio,schema){let q429='';if(gemListed!==key)try{await gemPing(key)}catch(e){if(e.message===GEM_NET||/キー/.test(e.message))throw e}let last='',timedOut=false;const parts0=[{text}];if(audio)parts0.unshift({inline_data:{mime_type:audio.mime,data:audio.data}});
  for(const mdl of GEM_MODELS){const ac=new AbortController();const tm=setTimeout(()=>ac.abort(),ms);let r;
    try{r=await fetch('https://generativelanguage.googleapis.com/v1beta/models/'+mdl+':generateContent',{method:'POST',signal:ac.signal,
      headers:{'Content-Type':'application/json','x-goog-api-key':key},body:JSON.stringify({contents:[{role:'user',parts:parts0}],generationConfig:Object.assign(schema?{temperature:0.2,responseMimeType:'application/json',responseSchema:schema}:{temperature:0.3},gemThink?{thinkingConfig:{thinkingLevel:'minimal'}}:{})})})}
    catch(e){if(e.name==='AbortError'){timedOut=true;last='Google から '+Math.round(ms/1000)+' 秒応答がありません。混み合っている可能性があります。もう一度お試しください';continue}throw new Error(GEM_NET)}
    finally{clearTimeout(tm)}
    const j=await r.json().catch(()=>({}));const msg=(j.error&&j.error.message)||String(r.status);
    if(r.status===400&&gemThink&&/think/i.test(msg)){gemThink=false;return gemCall(key,text,ms,audio,schema)}if(r.status===404||r.status===503||r.status===500){last=r.status===404?msg:'Google が混み合っています。しばらくしてからもう一度お試しください';continue}
    if(!r.ok){if((r.status===400||r.status===401||r.status===403)&&/key/i.test(msg))throw new Error('API キーが正しくありません。設定し直してください');
      if(r.status===429){q429=msg;continue}// 無料枠はモデルごとに別なので、次のモデルで試す
      throw new Error('Gemini エラー('+r.status+'):'+msg)}
    const parts=(((j.candidates||[{}])[0]||{}).content||{}).parts||[];const out=parts.map(p=>p.text||'').join('').trim();
    if(!out)throw new Error('Gemini から回答がありませんでした。もう一度お試しください');return out}
  if(q429)throw new Error((/per.?minute|PerMinute/i.test(q429)?'Gemini の「1 分あたりの無料枠」を超えました(長い会議の録音を送ると起きやすい)。':'Gemini の今日の無料枠を使い切ったようです。')+'しばらくしてから、または ChatGPT を使ってください(Google:'+q429.slice(0,120)+')');
  throw new Error(timedOut||!/model/i.test(last)?last:'使えるモデルが見つかりません:'+last)}
async function getAudio(id){const r=await fetch('/api/meetings/'+id+'/audio');if(!r.ok)return null;const b=await r.blob();
  const d=await new Promise((ok,ng)=>{const fr=new FileReader();fr.onload=()=>ok(fr.result);fr.onerror=ng;fr.readAsDataURL(b)});
  return {mime:(b.type||'audio/ogg').split(';')[0],data:String(d).split(',')[1]}}
async function runGem(kind,ins){if(gemBusy)return;gemBusy=true;const id=doneId;setGem('running');
  if(kind==='rev')$('#gemNote').innerHTML='<span class="spin"></span>指示どおりに直しています…',$('#revNote').innerHTML='<span class="spin"></span>指示どおりに直しています…';
  try{await saveDone();let out;
    if(kind==='rev')out=await gemCall(gem.key,await api('/api/meetings/'+id+'/revise_prompt',{instruction:ins}),300000);
    else{let audio=null;
      if($('#audChk').checked){$('#gemNote').innerHTML='<span class="spin"></span>録音を準備しています…';try{audio=await getAudio(id)}catch(e){audio=null}}
      $('#gemNote').innerHTML='<span class="spin"></span>Gemini がまとめています'+(audio?'(録音も聞いているので 2〜4 分)':'(1〜2分)')+'…';
      try{out=await gemCall(gem.key,await api('/api/meetings/'+id+'/prompt?lang=ja'+(audio?'&audio=1':'')),420000,audio)}
      catch(e){if(!audio||/キー/.test(e.message))throw e;  // 録音付きで失敗したら、文字起こしだけでもう一度
        $('#gemNote').innerHTML='<span class="spin"></span>録音付きではまとめられなかったので、文字起こしだけでまとめています…';
        out=await gemCall(gem.key,await api('/api/meetings/'+id+'/prompt?lang=ja'),300000)}}
    await api('/api/meetings/'+id,{summary:out});gemBusy=false;
    if(doneId===id&&$('#done').open){$('#doneSummary').value=out;$('#revText').value='';$('#revNote').textContent=kind==='rev'?'✓ 直しました':'';sumDirty=false;syncNeeds();renderPreview();setGem(null)}
    toast(kind==='rev'?'議事録を直しました':'議事録ができました')}
  catch(e){gemBusy=false;if(doneId===id){setGem('error',e.message);if(kind==='rev')$('#revNote').innerHTML='<span style="color:#991b1b">直せませんでした:'+esc(e.message)+'</span>'}}}
function setGem(st,msg){$('#gemBtn').disabled=st==='running';
  if(st==='error'){$('#gptBox').open=true;setTimeout(()=>$('#gptBox').scrollIntoView({behavior:'smooth',block:'center'}),100)}$('#revBtn').disabled=st==='running';
  $('#revBox').classList.toggle('hidden',!$('#doneSummary').value.trim());
  $('#gemBtn').textContent=$('#doneSummary').value.trim()?'✨ もう一度まとめる(Gemini)':'✨ 自動でまとめる(Gemini)';
  $('#gemNote').innerHTML=st==='running'?'<span class="spin"></span>Gemini がまとめています(1〜2分)…':st==='error'?'<span style="color:#991b1b"><b>Gemini でまとめられませんでした:</b>'+esc(msg||'')+'</span><br><b>↓ 下の「ChatGPT を使う」で作れます</b>(もう一度試すときは上のボタン)':minutesAi==='chatgpt'?'いまは「ChatGPT で作る」を選んでいます(スタート画面で変更できます)。Gemini で作るときは上のボタンを押してください。':'会議が終わると自動でまとめます。直したいときは下の欄を直接編集できます。'}
$('#revBtn').onclick=async()=>{const t=$('#revText').value.trim();if(!t){toast('直してほしいことを書くか、上のボタンを押してください');return}
  runGem('rev',t)};
document.querySelectorAll('#revChips button').forEach(b=>b.onclick=()=>{const v=$('#revText').value.trim();
  $('#revText').value=(v?v+'\n':'')+b.dataset.t;$('#revText').focus()});
async function clipWatch(on){try{await api('/api/meetings/'+doneId+'/clipwatch',{on})}catch(e){}}
$('#revGpt').onclick=async()=>{const t=$('#revText').value.trim();if(!t){toast('直してほしいことを書くか、上のボタンを押してください');return}
  const b=$('#revGpt');try{await saveDone();await navigator.clipboard.writeText(await api('/api/meetings/'+doneId+'/revise_prompt',{instruction:t,short:true}));clipWatch(true);
    b.textContent='✓ コピーしました';b.classList.add('copied');clearTimeout(b._t);b._t=setTimeout(()=>{b.textContent='📋 ChatGPT 用の修正依頼をコピー';b.classList.remove('copied')},3000);
    $('#revNote').innerHTML='ChatGPT の<b>同じチャット</b>に Ctrl+V → Enter。回答の「コピー」を押すと自動でここに入ります。';
    toast('✓ コピーしました。ChatGPT に Ctrl+V で貼り付けてください')}catch(e){toast(e.message)}};
let styleT=null;
$('#lenSel').onchange=()=>api('/api/meetings/'+doneId,{length:$('#lenSel').value}).catch(()=>{});
$('#styleNote').oninput=()=>{clearTimeout(styleT);styleT=setTimeout(()=>api('/api/meetings/'+doneId,{style_note:$('#styleNote').value}).catch(()=>{}),800)};
$('#gemBtn').onclick=async()=>{if($('#doneSummary').value.trim()&&!confirm('今の議事録を作り直しますか?(上書きされます)'))return;
  runGem('sum')};
document.querySelectorAll('.openGem').forEach(a=>a.onclick=async e=>{e.preventDefault();gem=await api('/api/gemini');$('#gemKey').value='';
  gemMsg(null);$('#gemSave').textContent='保存してテスト';$('#gemKey').placeholder=gem.configured?'設定済み(変更するときだけ貼り付け)':'ここにキーを貼り付け';$('#gemDel').classList.toggle('hidden',!gem.configured);$('#gemDlg').showModal()});
$('#gemOpen').onclick=e=>{e.preventDefault();window.open(gem.url||'https://aistudio.google.com/apikey','_blank')};
$('#gemClose').onclick=()=>$('#gemDlg').close();
function gemBoxRender(){api('/api/gemini').then(g=>{$('#gemState').textContent=g.configured?'(✅ 設定済み)':'(未設定)'}).catch(()=>{})}
$('#gemDlg').addEventListener('close',gemBoxRender);gemBoxRender();
$('#gemDel').onclick=async()=>{await api('/api/gemini',{key:''});toast('キーを削除しました');$('#gemDlg').close();if($('#done').open)openDone(doneId)};
function gemMsg(kind,html){const d=$('#gemMsg');d.classList.toggle('hidden',!kind);if(!kind)return;
  d.style.background={run:'#eef2ff',ok:'#e8f7ee',ng:'#fdecec'}[kind];d.style.color={run:'#1e3a8a',ok:'#166534',ng:'#991b1b'}[kind];d.innerHTML=html}
$('#gemSave').onclick=async()=>{const key=$('#gemKey').value.trim();if(!key){gemMsg('ng','キーを貼り付けてください');return}
  $('#gemSave').disabled=true;$('#gemSave').textContent='テスト中…';gemMsg('run','<span class="spin"></span>Google に接続してテストしています…');
  const t0=Date.now(),tick=setInterval(()=>gemMsg('run','<span class="spin"></span>Google に接続してテストしています…('+Math.round((Date.now()-t0)/1000)+' 秒。最大 1 分ほど)'),1000);
  try{await gemPing(key);await gemCall(key,'「OK」とだけ返してください。',15000);clearInterval(tick);await api('/api/gemini',{key,verified:true});gem.key=key;gemMsg('ok','<b>✓ 成功しました。</b>キーを保存しました。次の会議から自動で議事録をつくります。');gem.configured=true;$('#gemDel').classList.remove('hidden');
    $('#gemSave').textContent='保存しました';setTimeout(()=>{if($('#done').open)openDone(doneId)},300)}
  catch(e){clearInterval(tick);if(gemListed===key&&e.message!==GEM_NET&&!/キー/.test(e.message)){try{await api('/api/gemini',{key,verified:true});gem.key=key;gem.configured=true;$('#gemDel').classList.remove('hidden');
      gemMsg('ok','<b>✓ キーは正しいので保存しました。</b>今は Google が混み合っているだけなので、テストし直さなくて大丈夫です。');$('#gemSave').textContent='保存しました';return}catch(_){}}
    gemMsg('ng','<b>✗ 失敗しました:</b>'+esc(e.message))}
  finally{$('#gemSave').disabled=false;if($('#gemSave').textContent==='テスト中…')$('#gemSave').textContent='保存してテスト'}};
async function saveDone(){const b={name:$('#doneName').value,notes:$('#doneNotes').value,notes_after:$('#doneAfter').value,length:$('#lenSel').value,style_note:$('#styleNote').value};
  if(sumDirty)b.summary=$('#doneSummary').value;await api('/api/meetings/'+doneId,b);sumDirty=false}
$('#doneNotes').oninput=$('#doneAfter').oninput=$('#doneName').oninput=()=>{clearTimeout(notesT);notesT=setTimeout(saveDone,800)};
$('#doneSummary').oninput=()=>{sumDirty=true;syncNeeds();renderPreview();clearTimeout(sumT);sumT=setTimeout(saveDone,800)};
function syncNeeds(){const has=$('#doneSummary').value.trim().length>0;document.querySelectorAll('#done .needs').forEach(b=>{b.disabled=!has;b.title=has?'':'先に ChatGPT の回答を貼り付けてください'})}
function renderPreview(){const t=$('#doneSummary').value.trim();$('#aiPreview').classList.toggle('hidden',!t);if(!t)return;
  const inl=x=>esc(x).replace(/\*\*(.+?)\*\*/g,'<b>$1</b>');let h='',ul=false;
  for(const raw of t.split('\n')){const l=raw.trim();const li=raw.match(/^\s*[-・*•]\s+(.*)/);
    if(li){if(!ul){h+='<ul>';ul=true}h+='<li>'+inl(li[1])+'</li>';continue}
    if(ul){h+='</ul>';ul=false}
    if(!l)continue;
    if(/^=====(.+)=====$/.test(l))h+='<h4 style="font-size:17px">'+esc(l.replace(/=/g,'').replace('摘要','要約'))+'</h4>';
    else if(/^#+\s/.test(l))h+='<h4>'+inl(l.replace(/^#+\s*/,''))+'</h4>';
    else h+='<p>'+inl(l)+'</p>'}
  if(ul)h+='</ul>';$('#aiPreview').innerHTML=h}
async function promptText(){await saveDone();clearTimeout(styleT);await api('/api/meetings/'+doneId,{length:$('#lenSel').value,style_note:$('#styleNote').value});
  const t=await api('/api/meetings/'+doneId+'/prompt?lang=ja');clipWatch(true);return t}
let busyId=null;
function setTx(on){['#copyBtn','#openGpt','#gemBtn','#revBtn'].forEach(q=>{const b=$(q);if(b)b.disabled=on});
  const a=$('#saveTxt');if(a){a.style.pointerEvents=on?'none':'';a.style.opacity=on?'.4':''}
  let n=$('#txNote');if(!n){n=document.createElement('div');n.id='txNote';n.className='txnote';$('#copyBtn').closest('.row2').before(n)}
  n.textContent=on?'⏳ 字幕に変換中です。終わるまでコピー・まとめはできません(ボタンは灰色)':'';n.classList.toggle('hidden',!on)}
const GPT_MAX=15000;// これより長いと ChatGPT に「長すぎます」と言われるので、ファイルで渡す
function gptFile(t){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/plain'}));a.download=($('#doneName').value||'会議')+'_ChatGPT用.txt';document.body.appendChild(a);a.click();setTimeout(()=>a.remove(),1000)}
$('#copyBtn').onclick=async()=>{const b=$('#copyBtn');try{const t=await promptText();
  if(t.length>GPT_MAX){gptFile(t);await navigator.clipboard.writeText('添付ファイルの指示どおりに議事録を作ってください。');
    const n=$('#gptLong')||Object.assign(document.createElement('div'),{id:'gptLong',className:'note'});n.style.cssText='background:#fff7ed;border:1px solid #fdba74;border-radius:6px;padding:6px 10px;margin-top:6px;color:#9a3412';
    n.innerHTML='📎 会議が長いので、<b>ファイル('+esc(($('#doneName').value||'会議')+'_ChatGPT用.txt')+')にして保存しました</b>(ダウンロードフォルダ)。<br>ChatGPT の「<b>+</b>」からこのファイルを添付し、入力欄に <b>Ctrl+V</b>(短い依頼文がコピーされています)→ Enter。';
    b.closest('.row2').after(n);toast('長いのでファイルにしました。ChatGPT に添付してください');return}
  $('#gptLong')&&$('#gptLong').remove();await navigator.clipboard.writeText(t);
  b.textContent='✓ コピーしました';b.classList.add('copied');clearTimeout(b._t);b._t=setTimeout(()=>{b.textContent='📋 ChatGPT 用にコピー';b.classList.remove('copied')},3000);
  toast('✓ コピーしました。ChatGPT に Ctrl+V で貼り付けてください')}catch(e){toast('コピーできません:'+e.message)}};
$('#openGpt').onclick=()=>window.open('https://chatgpt.com/','_blank');
$('#saveTxt').onclick=async e=>{e.preventDefault();try{gptFile(await promptText());
  toast('保存しました。ChatGPT の「+」から添付し、「添付の指示どおりに議事録を作ってください」と送ってください')}catch(e){toast(e.message)}};
// ---- 保存:PDF/Word × 日本語/中文 を選んで 1 ボタン ----
(function(){const sel=(LS.get('outSel','pdf-ja')||'').split(',');document.querySelectorAll('#outs input').forEach(c=>{c.checked=sel.includes(c.dataset.o);
  c.onchange=()=>LS.set('outSel',[...document.querySelectorAll('#outs input:checked')].map(x=>x.dataset.o).join(','))})})();
function dlFile(url){const a=document.createElement('a');a.href=url;a.download='';document.body.appendChild(a);a.click();a.remove()}
async function ensureZh(){const ja=$('#doneSummary').value.trim();const m=await api('/api/meetings/'+doneId);
  if(m.summary_zh&&m.summary_zh_src===ja)return;
  if(!/[\u3040-\u30ff]/.test(ja)){await api('/api/meetings/'+doneId,{summary_zh:ja,summary_zh_src:ja});return}// もともと中国語で書かれた議事録は訳さずそのまま使う
  if(!gem.key&&!localReady())throw new Error('中文版を作るには Gemini かこのパソコンの AI が必要です(AI を準備中ならしばらくお待ちください)');
  $('#outNote').innerHTML='<span class="spin"></span>中文版を作成中…'+(gem.key?'(1分ほど)':'(このパソコンの AI で数分かかります)');
  const p='次の会議の議事録を、台湾の人が読む自然な繁体字中国語(台灣繁體中文)に訳してください。\n'+
    '・「=====摘要=====」「=====議事録=====」などの区切り行と、見出し・箇条書き・表などの書式はそのまま残す\n・内容は足したり削ったりせず、そのまま訳す。説明や前置きは書かず、訳文だけを出力\n・社名・人名・数字・型番はそのまま\n\n'+ja;
  const r=await aiCall(p,null,180000,null,3500);let zh=r.text.replace(/^```[a-z]*\n?|```$/g,'').trim();
  await api('/api/meetings/'+doneId,{summary_zh:zh,summary_zh_src:ja})}
$('#outBtn').onclick=async()=>{const outs=[...document.querySelectorAll('#outs input:checked')].map(x=>x.dataset.o);
  if(!outs.length){toast('保存するものを選んでください');return}
  $('#outBtn').disabled=true;try{await saveDone();
    if(outs.some(o=>o.endsWith('zh')))await ensureZh();
    for(const o of outs){const [f,l]=o.split('-');const url='/api/meetings/'+doneId+(f==='pdf'?'/pdf':'/docx/minutes')+'?lang='+l;
      const r=await fetch(url);if(!r.ok){throw new Error((await r.json()).error)}dlFile(url);await new Promise(z=>setTimeout(z,700))}
    $('#outNote').textContent='✅ 保存しました('+outs.length+' 件)'}
  catch(e){$('#outNote').innerHTML='<span style="color:#b91c1c">✗ 保存できませんでした:'+esc(e.message)+'</span>';toast(e.message)}finally{$('#outBtn').disabled=false;syncNeeds()}};
document.querySelectorAll('#done [data-kind]').forEach(b=>b.onclick=async()=>{await saveDone();
  const url='/api/meetings/'+doneId+'/docx/'+b.dataset.kind;
  const r=await fetch(url);if(!r.ok){toast((await r.json()).error);return}location.href=url});
$('#reBtn').onclick=async()=>{if(!confirm('録音全体を認識し直しますか?長い会議ほど時間がかかり、その間は新しい録音ができません。'))return;
  $('#reBtn').disabled=true;try{await saveDone();await api('/api/meetings/'+doneId+'/reprocess',{});$('#reNote').textContent='処理を開始しました…';busyId=doneId;setTx(true)}
  catch(e){toast(e.message);$('#reBtn').disabled=false}};
$('#closeBtn').onclick=async()=>{await saveDone();clipWatch(false);$('#done').close();loadMeetings()};
$('#spkBtn').onclick=async()=>{if(!confirm('話者を分け直しますか?(字幕の文字はそのまま。付けた話者名はリセットされます)'))return;
  $('#spkBtn').disabled=true;try{await saveDone();await api('/api/meetings/'+doneId+'/respeak',{people:$('#spkN').value});$('#reNote').textContent='声の特徴を分析しています…';busyId=doneId;setTx(true)}
  catch(e){toast(e.message);$('#spkBtn').disabled=false}};
// ---- 一鍵更新 ----
const UPD={};
api('/api/stats').then(g=>{$('#statsOn').checked=g.on}).catch(()=>{});
let minutesAi='gemini';
function showCfg(g){$('#trJa').checked=!!g.translate_ja;minutesAi=g.minutes_ai||'gemini';document.querySelectorAll('input[name=minAi]').forEach(x=>x.checked=x.value===minutesAi);
  $('#promptJa').value=g.prompt_ja||'';$('#promptTag').textContent=g.prompt_custom?'(編集済み)':''}
api('/api/config',{}).then(showCfg).catch(()=>{});
document.querySelectorAll('input[name=minAi]').forEach(x=>x.onchange=()=>api('/api/config',{minutes_ai:x.value}).then(g=>{showCfg(g);toast(x.value==='chatgpt'?'議事録は ChatGPT で作ります':'議事録は Gemini で自動で作ります')}).catch(e=>toast(e.message)));
$('#promptSave').onclick=()=>api('/api/config',{prompt_ja:$('#promptJa').value}).then(g=>{showCfg(g);toast('✓ 指示を保存しました。次に作る議事録から使われます')}).catch(e=>toast(e.message));
$('#promptReset').onclick=()=>{if(!confirm('指示を標準に戻しますか?'))return;api('/api/config',{prompt_ja:''}).then(g=>{showCfg(g);toast('標準の指示に戻しました')}).catch(e=>toast(e.message))};
$('#trJa').onchange=e=>api('/api/config',{translate_ja:e.target.checked}).catch(()=>{});
api('/api/gemini').then(g=>{$('#secOn').checked=!!g.secret;$('#statsOn').disabled=!!g.secret}).catch(()=>{});
$('#secOn').onchange=async e=>{const on=e.target.checked;try{await api('/api/secret',{on});gem=await api('/api/gemini');$('#statsOn').disabled=on;if(on)$('#statsOn').checked=false;
  toast(on?'🔒 機密モード:AI はこのパソコンの中だけで動きます':'機密モードを解除しました')}catch(err){toast(err.message);e.target.checked=!on}};
function ev(n){fetch('/api/stats/ev',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({f:n})}).catch(()=>{})}
document.addEventListener('click',e=>{const b=e.target.closest('button,a.openGem');if(!b)return;
  if(b.closest('#revChips'))return ev('revChip'+[...b.parentNode.children].indexOf(b));
  if(b.dataset.sid)return ev('spkRename');const id=b.id||(b.classList.contains('openGem')?'openGem':'');if(id)ev(id)},true);$('#statsOn').onchange=e=>api('/api/stats',{on:e.target.checked}).catch(()=>{});
async function checkUpdate(){try{const v=await api('/api/version');UPD.cur=v.build;UPD.url=v.url;$('#buildTag').textContent='ver '+v.build;
  const r=await fetch(v.url+'version.json?t='+Date.now(),{cache:'no-store'});if(!r.ok)return;const j=await r.json();
  if(j.build&&j.build>v.build){UPD.want=j.build;$('#upNotes').textContent='(ver '+j.build+')'+(j.notes?' '+j.notes:'');$('#upBanner').classList.remove('hidden')}}catch(e){}}
$('#upBtn').onclick=async()=>{if(state.status==='recording'){toast('録音中は更新できません');return}
  const b=$('#upBtn');b.disabled=true;b.textContent='ダウンロード中…';
  try{const r=await fetch(UPD.url+'meeting.py?t='+Date.now(),{cache:'no-store'});if(!r.ok)throw new Error('ダウンロードできません('+r.status+')');
    const code=await r.text();b.textContent='更新中…';await api('/api/update',{code,build:UPD.want});
    b.textContent='再起動中…(30 秒ほど)';const t0=Date.now();
    const wait=async()=>{try{const v=await (await fetch('/api/version',{cache:'no-store'})).json();if(v.build===UPD.want){location.reload();return}}catch(e){}
      if(Date.now()-t0>180000){b.textContent='黒い画面を閉じて、start.bat をもう一度ダブルクリックしてください';return}setTimeout(wait,2000)};setTimeout(wait,4000)}
  catch(e){toast('更新できませんでした:'+e.message);b.disabled=false;b.textContent='⟳ 今すぐ更新'}};
checkUpdate();

// ---- 状態 ----
async function refresh(){state=await api('/api/state');applyState()}
function applyState(){
  $('#loading').classList.toggle('hidden',state.status!=='loading'&&state.status!=='error');
  if(state.status==='error')$('#loading').textContent=state.message;
  $('#startBtn').disabled=!(state.status==='idle'||(state.status==='loading'&&state.can_start));$('#importOpen').disabled=state.status!=='idle';
  if(state.status==='processing')$('#loading').classList.remove('hidden'),$('#loading').textContent='認識し直し中です。終わるまで新しい録音はできません';
  $('#trNote').textContent={loading:'翻訳モデルを読み込み中(1分ほど)。読み込み前は原文だけ表示されます',failed:'翻訳モデルを読み込めませんでした。原文だけ表示します',off:'翻訳はオフです',ready:'中国語・英語の発言は自動で日本語訳がつきます'}[state.translator]||'';
  if(state.status==='recording'&&state.meeting&&cur!==state.meeting.id)showRec(state.meeting);
  if(state.status!=='recording')cur=null;
  loadMeetings();
}
const es=new EventSource('/events');
es.onmessage=ev=>{const e=JSON.parse(ev.data);
  if(e.type==='state'){Object.assign(state,e);if(e.status==='recording'||e.status==='idle'||e.status==='error')refresh();else applyState();if(cur)renderDigest()}
  else if(e.type==='line'&&cur){if(e.text)lastLineAt=Date.now();addLine(e)}
  else if(e.type==='speakers'){speakers=e.speakers;if(cur)refreshNames()}
  else if(e.type==='error')toast(e.message);
  else if(e.type==='paused')setPaused(e.paused);
  else if(e.type==='local_sum'){if(e.status!=='running')locBusy=null;
    if(e.id===doneId&&$('#done').open){if(e.status==='running')$('#locNote').innerHTML='<span class="spin"></span>'+esc(e.text)+(e.pct?' '+e.pct+'%':'');
      else if(e.status==='done'){$('#doneSummary').value=e.summary;sumDirty=false;syncNeeds();renderPreview();setLoc(null);setGem(null);toast('議事録ができました(PC 内で作成)')}
      else setLoc('error',e.message)}}
  else if(e.type==='summary'&&e.id===doneId&&$('#done').open){
    if(e.status==='done'){$('#doneSummary').value=e.summary;$('#revText').value='';sumDirty=false;syncNeeds();renderPreview();setGem(null);
      if(e.via==='clip')$('#revNote').textContent='✓ ChatGPT の回答を取り込みました';toast(e.via==='clip'?'✓ ChatGPT の回答を取り込みました':'議事録を更新しました')}
    else setGem(e.status,e.message)}
  else if(e.type==='progress'&&e.id===doneId){$('#reNote').textContent=`${e.text} ${e.pct}%`;
    if(e.id===importing){$('#aiStatus').innerHTML=e.done?(e.pct===100?(gem.configured?'字幕ができました。Gemini がまとめています…':'字幕ができました。下の手順 2 へ進んでください'):esc(e.text)):`<span class="spin"></span>字幕に変換中 ${e.pct}%`;if(e.done){importing=null;if(e.pct===100&&gem.configured)runGem('sum')}}
    if(e.done){$('#reBtn').disabled=false;$('#spkBtn').disabled=false;busyId=null;if(e.respeak){api('/api/meetings/'+doneId).then(m=>{speakers=m.speakers||{}}).catch(()=>{});toast('話者を分け直しました。議事録を作り直すときは「もう一度まとめる」を押してください')}setTx(!!e.empty);if(e.empty){$('#txNote').textContent='⚠ '+e.text;toast(e.text)}if(e.pct===100&&!e.respeak)toast('字幕ができました')}}};
es.onopen=refresh;
loadDevices();refresh();
</script></body></html>
"""


# ---------- 主程式 ----------

# 捷徑用圖示:啟動時在程式旁邊寫出 KaigiNote.ico(已存在且相同就不動)
ICON_B64 = """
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
RU5ErkJggg==
"""


def write_icon():
    try:
        data = base64.b64decode("".join(ICON_B64.split()))
        p = BASE / "KaigiNote.ico"
        if not p.exists() or p.read_bytes() != data:
            p.write_bytes(data)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="KaigiNote")
    ap.add_argument("--no-translate", action="store_true", help="翻訳をオフにする")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--threads", type=int, default=2, help="辨識用 CPU 執行緒數")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    write_icon()

    app = App(args.threads, not args.no_translate)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    except OSError:
        print(f"\nKaigiNote がすでに起動しています(port {args.port} 使用中)。")
        print("ほかの黒いウィンドウを閉じるか、再起動してから start.bat をダブルクリックしてください。")
        input("Enter キーで閉じます…")
        return
    try:
        (BASE / "running.json").write_text(json.dumps({"build": BUILD, "pid": os.getpid(), "started": dt.datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
    except OSError:
        pass
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://localhost:{args.port}"
    print(f"KaigiNote を起動しました:{url}\nこのウィンドウを閉じるか Ctrl+C で終了します\n", flush=True)
    flag = BASE / "updated.flag"
    if flag.exists() and time.time() - flag.stat().st_mtime < 120:  # 更新で再起動したときは、開いている画面がそのまま読み直すので新しいタブは開かない
        flag.unlink(missing_ok=True)
    elif not args.no_browser:
        webbrowser.open(url)
    threading.Thread(target=app.load, daemon=True).start()
    try:  # 正常に起動できた版を残す。meeting.py が壊れたら start.bat がこれで自動復旧する(2026-12-11)
        me = Path(__file__).resolve()
        good = BASE / "backup" / "meeting_good.py"
        good.parent.mkdir(exist_ok=True)
        if not good.exists() or good.read_bytes() != me.read_bytes():
            shutil.copy2(me, good)
    except Exception:
        pass
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if app.status == "recording":
            app.stop()


if __name__ == "__main__":
    main()
