"""ears · 让你的AI听懂你的语气

按住说话 → 转写(说了什么) + 声学特征(怎么说的) + 个人化基线(和她平时比怎么样)
→ LLM综合判断此刻的状态 → 展示/推给你自己的AI。

设计原则：
- 轻量：pip一分钟装完，不碰torch，普通电脑随便跑
- 相对：情绪是相对的。同一个音高对A是平静对B是低落，所以存"她自己的平时"做基准
- 克制：声学特征只是线索，不许AI过度解读编故事
- 诚实：音频会发给你配置的云端转写接口（默认Groq），本地默认不留音频

配置见 .env（Python自己读，不依赖shell）。Windows/Mac/Linux通用。
"""
from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor
import hmac
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse

import earsplus  # 声纹锁+环境声耳朵（2026-07-23升级，独立模块不动主逻辑）

BASE_DIR = Path(__file__).resolve().parent

# ── 配置：Python自己读.env（已存在的环境变量优先），彻底绕开shell解析的坑 ──
_envf = BASE_DIR / ".env"
if _envf.exists():
    for _line in _envf.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
LLM_KEY = os.environ.get("LLM_API_KEY", "") or GROQ_KEY
LLM_BASE = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")
GEMINI_STT = os.environ.get("GEMINI_STT", "1") != "0"
GEMINI_TIMEOUT_S = int(os.environ.get("GEMINI_TIMEOUT_S", "20") or 20)
ASR_BASE = os.environ.get("ASR_BASE_URL", "https://api.groq.com/openai/v1")
ASR_MODEL = os.environ.get("ASR_MODEL", "whisper-large-v3")
# 硅基流动必须使用单独配置的凭证，不能把 Groq 的凭证带过去。
SILICONFLOW = ASR_BASE.rstrip("/") == "https://api.siliconflow.cn/v1"
ASR_KEY = os.environ.get("ASR_API_KEY", "") or ("" if SILICONFLOW else GROQ_KEY)
ASR_LANG = os.environ.get("ASR_LANG", "zh")
ASR_PROMPT = os.environ.get("ASR_PROMPT", "")
ASR_TIMEOUT_S = int(os.environ.get("ASR_TIMEOUT_S", "12") or 12)
GROQ_ASR_BASE = "https://api.groq.com/openai/v1"
GROQ_ASR_MODEL = os.environ.get("GROQ_ASR_MODEL", "whisper-large-v3")
# 环境变量用直白名字；SFE_前缀的旧名继续兼容
def _env(name, default=""):
    return os.environ.get(name, "") or os.environ.get("SFE_" + name, "") or default

PROXY = _env("PROXY")  # 例: http://127.0.0.1:7890，云端接口国内直连不通时填
WEBHOOK = _env("WEBHOOK")  # 分析结果POST到这里，接你自己的AI
KEEP_AUDIO = os.environ.get("KEEP_AUDIO", "0") == "1"
EARS_TOKEN = _env("EARS_TOKEN")  # 公网部署必设：接口的锁，不设=裸奔
# 情绪标签：为"家里养了个AI"的场景设计，逗号分隔可自定义
EMOTIONS = [e.strip() for e in _env(
    "EMOTIONS", "开心,兴奋,撒娇,平静,累,低落,委屈,生气,嘴硬,紧张").split(",") if e.strip()]

DATA_DIR = Path(_env("DATA", str(BASE_DIR / "data")))
LOG_FILE = DATA_DIR / "moments.jsonl"
PROFILE_FILE = DATA_DIR / "profile.json"
CLIPS_DIR = DATA_DIR / "clips"

BASELINE_MIN = 8      # 攒够多少条才启用个人化基线
BASELINE_KEEP = 200   # 滚动窗口大小

_proxies = {"http": PROXY, "https": PROXY} if PROXY else None
_session = requests.Session()
_session.headers["User-Agent"] = "ears/0.1"  # 默认UA会被Cloudflare拦
_data_lock = threading.Lock()  # moments.jsonl / profile.json 的写操作互斥，防止forget重写时被listen的追加覆盖

app = FastAPI()

_OPEN_PATHS = {"/health"}


@app.middleware("http")
async def token_gate(request, call_next):
    # 没带正确暗号的请求，一律挡回去
    if EARS_TOKEN and request.url.path not in _OPEN_PATHS:
        got = request.headers.get("x-token") \
              or request.query_params.get("token") or ""
        if not hmac.compare_digest(got, EARS_TOKEN):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/health")
def health():
    return {
        "ok": True,
        "asr": bool(ASR_KEY or (GEMINI_KEY and GEMINI_STT) or (SILICONFLOW and GROQ_KEY)),
        "emotion_audio": bool(GEMINI_KEY),
        "auth": bool(EARS_TOKEN),
    }


# ── 声学特征：她"怎么说的" ──

ACOUSTIC_WORKER = BASE_DIR / "acoustic_worker.py"
ACOUSTIC_TIMEOUT_S = int(_env("ACOUSTIC_TIMEOUT_S", "90") or 90)


def _wav_duration(wav_path: str) -> float:
    """只读 wav 头拿时长——零依赖、零内存。子进程挂了时用它兜底,
    这样「太短就拦下」那道闸不会因为分析失败而误判成 0 秒把整条语音毙掉。"""
    try:
        with wave.open(wav_path, "rb") as w:
            return w.getnframes() / float(w.getframerate() or 16000)
    except Exception:
        return 0.0


def acoustic_features(wav_path: str) -> dict:
    """在一次性子进程里算声学特征,算完进程退出、内存当场还给系统。

    为什么不在本进程里算:librosa 的 yin 会拖进 numba+llvmlite 约 200MB,
    而 Python 不会卸载已导入的模块——常驻进程里跑一次,就永久多占 200MB。
    实测(2026-08-01 线上容器):ears 启动 34MB,发完第一条语音后 280MB 且再不回落。
    这台 VPS 只有 3.7GB 且平台没设任何容器内存上限,ears 当时是全机 OOM 第一顺位。

    **算法与参数在 acoustic_worker.py 里逐字保持原样,输出数字不变**,
    data/profile.json 的滚动基线继续有效。

    子进程失败时只退回时长(语音照常转写,单这条没有语气分析),不让整条消息丢掉。
    """
    try:
        out = subprocess.run(
            [sys.executable, str(ACOUSTIC_WORKER), wav_path],
            capture_output=True, text=True, timeout=ACOUSTIC_TIMEOUT_S,
        )
        if out.returncode == 0 and out.stdout.strip():
            feats = json.loads(out.stdout)
            if isinstance(feats, dict) and "duration_s" in feats:
                return feats
        print(f"[ears] 声学特征子进程异常 rc={out.returncode} err={out.stderr[-300:]}", flush=True)
    except subprocess.TimeoutExpired:
        print(f"[ears] 声学特征子进程超时({ACOUSTIC_TIMEOUT_S}s),本条只记时长", flush=True)
    except Exception as e:  # noqa: BLE001 — 分析失败绝不能让语音整条丢掉
        print(f"[ears] 声学特征子进程失败:{e}", flush=True)
    return {"duration_s": round(_wav_duration(wav_path), 1)}


# ── 个人化基线：她"平时什么样" ──

BASELINE_KEYS = ["pitch_hz", "pitch_range", "energy", "pause_ratio", "tempo", "tempo_sway", "brightness"]


def load_profile() -> dict:
    try:
        return json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def update_profile(feats: dict) -> None:
    prof = load_profile()
    for k in BASELINE_KEYS:
        if k in feats and feats[k]:
            prof.setdefault(k, []).append(feats[k])
            prof[k] = prof[k][-BASELINE_KEEP:]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_FILE.write_text(json.dumps(prof, ensure_ascii=False), encoding="utf-8")


KEY_ZH = {"pitch_hz": "音高", "pitch_range": "音高起伏", "energy": "音量",
          "pause_ratio": "停顿", "tempo": "语速", "tempo_sway": "语速起伏",
          "brightness": "音色亮度"}


def relative_view(feats: dict) -> dict:
    """和她自己的平时比。样本不够时返回空——冷启动期间只用绝对特征。

    用中位数±MAD而不是均值±标准差：偶尔几条在地铁/户外录的异常样本
    拉不动中位数，基线天生抗"场景污染"。
    """
    prof = load_profile()
    rel = {}
    for k in BASELINE_KEYS:
        hist = prof.get(k, [])
        if len(hist) < BASELINE_MIN or k not in feats or not feats[k]:
            continue
        med = statistics.median(hist)
        mad = statistics.median([abs(x - med) for x in hist]) * 1.4826  # 折算到σ尺度
        # 离散度设下限（中位数的5%），防止基线样本太相似时z值爆炸
        spread = max(mad, abs(med) * 0.05, 1e-6)
        z = (feats[k] - med) / spread
        if abs(z) < 0.8:
            continue
        direction = "偏高" if z > 0 else "偏低"
        degree = "明显" if abs(z) >= 3 else ("比较" if abs(z) >= 1.5 else "略")
        rel[KEY_ZH.get(k, k)] = degree + direction
    return rel


# ── 转写与判断 ──

_ASR_TAG_RE = re.compile(r"<\|[^|]+\|>")
_PUNCT_SPACE_RE = re.compile(r"[\s，。！？、,.!?~～…—\-_:：;；\"'“”‘’()（）\[\]【】]+")
# Whisper 在纯静音/环境杂音下常幻觉出视频片尾字幕广告
_WHISPER_AD_RE = re.compile(
    r"(请不吝点赞|明镜与点点|订阅.{0,6}转发.{0,6}打赏|打赏支持|字幕由.{0,20}(提供|制作|志愿者)|"
    r"amara\.org|优优独播剧场|yoyo\s*television|subtitles\s+by|captions\s+by|"
    r"thank\s+you\s+for\s+watching|thanks\s+for\s+watching|please\s+subscribe|like\s+and\s+subscribe|"
    r"中文字幕制作|cc字幕|请订阅我的频道)",
    re.IGNORECASE,
)
_WHISPER_OUTRO_ONLY = {
    "谢谢观看", "感谢观看", "感谢收看", "谢谢收看", "请订阅", "订阅频道",
    "字幕", "中文字幕", "mbc뉴스",
}
_WHISPER_SOFT_HALLUCINATION = {
    "谢谢大家", "you", "thankyou", "thanks", "bye", "mbc",
}
_DEFAULT_ZH_WHISPER_PROMPT = "以下是普通话简体中文日常对话。"


def _clean_transcript(text: str) -> str:
    text = _ASR_TAG_RE.sub("", text).strip()
    norm = _PUNCT_SPACE_RE.sub("", text).lower()
    if not norm or norm in _WHISPER_OUTRO_ONLY or _WHISPER_AD_RE.search(text):
        return ""
    # 只匹配片尾，保留正文里讨论“欢迎订阅我的频道”的正常对话。
    if re.search(r"(?:欢|歡)迎(?:大家)?[订訂][阅閱](?:我[们們]?的|本)[频頻]道$", norm):
        return ""
    return text


def _clean_whisper_payload(payload: dict) -> str:
    """只拦截整条纯静音或明确的片尾广告幻觉，绝不按分数砍掉正常说话的任何一段。"""
    segments = payload.get("segments")
    if isinstance(segments, list):
        if not segments:
            return ""
        valid_segs = [s for s in segments if isinstance(s, dict)]
        if not valid_segs:
            return ""
        nsps = [float(s.get("no_speech_prob") or 0.0) for s in valid_segs]
        # 只有整条录音的每一段都被 Whisper 判为极高概率纯静音，才整条判空
        if all(p >= 0.90 for p in nsps):
            return ""
        kept = []
        for seg in valid_segs:
            seg_text = _ASR_TAG_RE.sub("", str(seg.get("text") or "")).strip()
            if not seg_text or _WHISPER_AD_RE.search(seg_text):
                continue
            kept.append(seg_text)
        text = _clean_transcript("".join(kept))
        norm_all = _PUNCT_SPACE_RE.sub("", text).lower()
        if norm_all in _WHISPER_SOFT_HALLUCINATION and all(p >= 0.65 for p in nsps):
            return ""
        return text
    return _clean_transcript(payload.get("text") or "")


def _call_asr(wav_path: str, base: str, key: str, model: str, timeout_s: int) -> str:
    is_sensevoice = "sensevoice" in model.lower()
    is_whisper = "whisper" in model.lower()
    data = {"model": model}
    if not is_sensevoice:
        if ASR_LANG:
            data["language"] = ASR_LANG
        data["temperature"] = "0"
        prompt = ASR_PROMPT or (_DEFAULT_ZH_WHISPER_PROMPT if is_whisper and ASR_LANG.lower().startswith("zh") else "")
        if prompt:
            data["prompt"] = prompt
    if is_whisper:
        data["response_format"] = "verbose_json"
    with open(wav_path, "rb") as f:
        r = _session.post(
            f"{base.rstrip('/')}/audio/transcriptions",
            headers={"Authorization": f"Bearer {key}"},
            files={"file": ("a.wav", f, "audio/wav")},
            data=data,
            proxies=_proxies, timeout=timeout_s)
    r.raise_for_status()
    payload = r.json()
    if is_whisper:
        return _clean_whisper_payload(payload)
    if not isinstance(payload.get("text"), str):
        raise ValueError("转写接口未返回文字字段")
    return _clean_transcript(payload["text"])


def transcribe(wav_path: str) -> str:
    if not ASR_KEY:
        raise RuntimeError("ASR_API_KEY / GROQ_API_KEY 未配置")
    has_groq_fallback = bool(GROQ_KEY) and ("groq.com" not in ASR_BASE.lower())
    primary_timeout = ASR_TIMEOUT_S if has_groq_fallback else max(ASR_TIMEOUT_S, 30)
    try:
        return _call_asr(wav_path, ASR_BASE, ASR_KEY, ASR_MODEL, primary_timeout)
    except Exception as exc:
        if not has_groq_fallback:
            raise
        print(f"[ears] 主转写失败({ASR_MODEL}), 回退 Groq({GROQ_ASR_MODEL}): {exc}", flush=True)
        return _call_asr(wav_path, GROQ_ASR_BASE, GROQ_KEY, GROQ_ASR_MODEL, 25)


def _parse_judge_json(raw: str) -> dict:
    s, e = raw.find("{"), raw.rfind("}")
    if s < 0 or e < s:
        raise ValueError(f"无效JSON: {raw[:120]}")
    out = json.loads(raw[s:e + 1])
    if out.get("emotion") not in EMOTIONS:
        out["emotion"] = "平静"
    return out


def _gemini_models() -> list[str]:
    models = [GEMINI_MODEL] if GEMINI_MODEL else []
    if GEMINI_FALLBACK_MODEL and GEMINI_FALLBACK_MODEL not in models:
        models.append(GEMINI_FALLBACK_MODEL)
    return models


def _gemini_generate_audio_json(wav_bytes: bytes, prompt: str, max_tokens: int = 1024) -> dict:
    models = _gemini_models()
    last_exc: Exception | None = None
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    for idx, model in enumerate(models):
        gen_cfg = {"temperature": 0.2, "maxOutputTokens": max_tokens, "responseMimeType": "application/json"}
        if "2.5" in model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "contents": [{
                "parts": [
                    {"inline_data": {"mime_type": "audio/wav", "data": b64}},
                    {"text": prompt},
                ]
            }],
            "generationConfig": gen_cfg,
        }
        try:
            r = _session.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": GEMINI_KEY, "Content-Type": "application/json"},
                json=payload,
                proxies=_proxies, timeout=min(GEMINI_TIMEOUT_S, 8) if SILICONFLOW else GEMINI_TIMEOUT_S)
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            raw = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            out = _parse_judge_json(raw)
            out["gemini_model"] = model
            return out
        except Exception as exc:
            last_exc = exc
            if idx + 1 < len(models):
                print(f"[ears] Gemini({model}) 失败, 切换备用 Gemini({models[idx + 1]}): {exc}", flush=True)
    assert last_exc is not None
    raise last_exc


def _listen_gemini_audio(wav_bytes: bytes, rel: dict, env: list | None = None) -> dict:
    """Gemini 原生音频一步完成：简体中文转写 + 真实语气情绪判断。"""
    rel_line = f"\n和她平时相比: {json.dumps(rel, ensure_ascii=False)}" if rel else ""
    cues = [x["label"] for x in (env or []) if x.get("label")]
    env_line = f"\n环境声线索: {'、'.join(cues)}" if cues else ""
    prompt = (
        "你在帮一个AI伴侣仔细听主人发来的这段原声语音, 请一步完成两件事: "
        "① 逐字准确转写她说的话; ② 判断她此刻真实的情绪和语气。"
        f"{rel_line}{env_line}\n"
        f"情绪标签请从这些里选1个最贴切的: {'/'.join(EMOTIONS)}\n"
        "要求:\n"
        "1. text 请严格按你亲耳听到的原声逐字转写, 一律使用简体中文(保留自然口癖、语气词与中英文混说), "
        "绝不增删改写句子、不翻译、不用繁体字。\n"
        "2. 如果音频里是纯静音、只有环境杂音/风声/敲击声、听不清任何说话内容, text 必须返回空字符串 \"\", "
        "绝不编造任何文字或视频字幕广告。\n"
        "3. 情绪判断优先相信你亲耳听到的真实语气和语调, 日常闲聊没有明显起伏就选「平静」; "
        "带明显笑意轻快上扬选「开心/兴奋」; 声音软糯拖音黏人选「撒娇」; 嘴上说没事但语气发闷叹气委屈选「嘴硬/委屈」。\n"
        "4. hint 用一句简短自然的中文描述你听到的说话状态(如语气温柔轻快、带点笑意、听起来有点困), 不许编造没说的原因或事件。\n"
        '只输出JSON: {"text":"转写后的完整简体中文原话(无人声则空字符串)","emotion":"...","confidence":0.0到1.0,"hint":"..."}'
    )
    out = _gemini_generate_audio_json(wav_bytes, prompt, max_tokens=1024)
    if not isinstance(out.get("text"), str):
        raise ValueError("Gemini 未返回转写字段")
    raw = out["text"]
    out["text"] = _clean_transcript(raw)
    if SILICONFLOW and not out["text"] and _PUNCT_SPACE_RE.sub("", _ASR_TAG_RE.sub("", raw)):
        raise ValueError("疑似片尾广告")
    out["judge_by"] = "gemini"
    out["asr_by"] = "gemini"
    return out


def _judge_gemini_audio(wav_bytes: bytes, text: str, rel: dict, env: list | None = None) -> dict:
    rel_line = f"\n和她平时相比: {json.dumps(rel, ensure_ascii=False)}" if rel else ""
    cues = [x["label"] for x in (env or []) if x.get("label")]
    env_line = f"\n环境声线索: {'、'.join(cues)}" if cues else ""
    prompt = (
        "你在帮一个AI伴侣仔细听主人发来的这段原声语音, 只判断她此刻真实的情绪和语气, 不要输出转写。\n"
        f"语音转写参考:「{text}」{rel_line}{env_line}\n"
        f"请直接结合你听到的真实语调、笑意、停顿、气声、尾音起伏与说话内容, 从这些标签里选1个最贴切的: {'/'.join(EMOTIONS)}\n"
        "判断原则:\n"
        "1. 优先相信你亲耳听到的真实语气和语调, 不要把正常日常聊天硬猜成紧张/低落/委屈; 没有明显情绪起伏就选「平静」。\n"
        "2. 带着明显笑意、轻快上扬再选「开心/兴奋」; 声音软糯、拖音黏人选「撒娇」; 嘴上说没事但语气发闷/叹气/委屈才选「嘴硬/委屈」。\n"
        "3. hint 用一句简短自然的中文描述你听到的说话状态(比如语气温柔轻快、带点笑意、听起来有点困等), 不许编造没说的原因或事件。\n"
        '只输出JSON: {"emotion":"...","confidence":0.0到1.0,"hint":"..."}'
    )
    out = _gemini_generate_audio_json(wav_bytes, prompt, max_tokens=1024)
    out["judge_by"] = "gemini"
    out.pop("text", None)
    return out


def _judge_groq_text(text: str, feats: dict, rel: dict, env: list | None = None) -> dict:
    rel_line = f"\n和她平时相比: {json.dumps(rel, ensure_ascii=False)}" if rel else "\n(个人基线还在学习中)"
    cues = [x["label"] for x in (env or []) if x.get("label")]
    env_line = f"\n同时听到的声音线索: {'、'.join(cues)}" if cues else ""
    prompt = (
        "你在帮一个AI伴侣听懂主人说话的语气。\n"
        f"她说的话:「{text}」\n"
        f"声学特征: {json.dumps(feats, ensure_ascii=False)}{rel_line}{env_line}\n"
        f"从这些标签里选1个最贴切的: {'/'.join(EMOTIONS)}\n"
        "判断原则:\n"
        "1. 以说话内容和日常语境为主, 声学特征与声音线索(如笑声、叹气、哭声、哈欠)作辅助。\n"
        "2. 普通的日常分享、提问、报备或简短闲聊, 若没有明显情绪波动, 默认选「平静」, 不要硬猜成紧张/低落/委屈。\n"
        "3. 有明显笑意、轻快或开心表达再选「开心/兴奋」; 撒娇语气或软糯黏人表达选「撒娇」; 嘴上说没事但语气低沉/停顿多才考虑「嘴硬」。\n"
        "4. hint 用一句简短自然的中文描述她此刻的说话状态, 不许编造原因或事件。\n"
        '只输出JSON: {"emotion":"...","confidence":0.0到1.0,"hint":"..."}'
    )
    r = _session.post(
        f"{LLM_BASE}/chat/completions",
        headers={"Authorization": f"Bearer {LLM_KEY}", "Content-Type": "application/json"},
        json={"model": LLM_MODEL, "max_tokens": 200, "temperature": 0.2,
              "messages": [{"role": "user", "content": prompt}]},
        proxies=_proxies, timeout=5 if SILICONFLOW else 30)
    r.raise_for_status()
    raw = r.json()["choices"][0]["message"]["content"].strip()
    out = _parse_judge_json(raw)
    out["judge_by"] = "groq"
    return out


def judge(text: str, feats: dict, rel: dict, env: list | None = None, wav_bytes: bytes | None = None) -> dict:
    if GEMINI_KEY and wav_bytes:
        try:
            return _judge_gemini_audio(wav_bytes, text, rel, env=env)
        except Exception as exc:
            print(f"[ears] Gemini 原生音频情绪判断回退 Groq: {exc}", flush=True)
    return _judge_groq_text(text, feats, rel, env=env)


def _sense_first(primary: Future | None, wav_path: str, wav_bytes: bytes | None,
                 rel: dict, env: list) -> tuple[str, dict | None, str]:
    """每条从头选路。成功的原话只读，语气判断失败也不重新转写。"""
    failed = False
    if primary is not None:
        try:
            text = primary.result()
            if text:
                return text, None, "siliconflow"
        except Exception as exc:
            failed = True
            print(f"[ears] SiliconFlow 转写失败: {type(exc).__name__}", flush=True)
    if GEMINI_KEY and GEMINI_STT and wav_bytes:
        try:
            result = _listen_gemini_audio(wav_bytes, rel, env)
            if result["text"]:
                return result["text"], result, "gemini"
            # 两次均未听清时不要让 Whisper 从静音里猜词。
            if primary is not None and not failed:
                return "", None, ""
        except Exception as exc:
            failed = True
            print(f"[ears] Gemini 转写失败: {type(exc).__name__}", flush=True)
    if GROQ_KEY:
        text = _call_asr(wav_path, GROQ_ASR_BASE, GROQ_KEY, GROQ_ASR_MODEL, 12)
        return text, None, "groq"
    if failed or primary is None:
        raise RuntimeError("转写服务不可用")
    return "", None, ""


def fire_webhook(entry: dict) -> None:
    if not WEBHOOK:
        return

    def run():
        try:
            _session.post(WEBHOOK, json=entry, timeout=15)
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()


# ── 接口 ──

@app.post("/api/listen")
async def listen(file: UploadFile = File(...)):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = await file.read()
    clip_name = ""
    wav_bytes: bytes | None = None
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / ("in" + (Path(file.filename or "a.webm").suffix or ".webm"))
        src.write_bytes(raw)
        wav = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(wav)],
                       capture_output=True, timeout=60)
        if not wav.exists():
            return JSONResponse({"error": "音频转码失败，检查ffmpeg是否安装"}, status_code=400)
        # 先读 wav 头判时长：太短的录音（误触）毫秒级拦下，不等声学子进程
        dur = _wav_duration(str(wav))
        if dur < 0.5:
            return JSONResponse({"error": "太短啦，再说一次"}, status_code=400)
        # 声学特征、环境声与（通过声纹锁后的）云端转写并发跑，大幅缩短等待时间
        with ThreadPoolExecutor(max_workers=3) as pool:
            feats_fut = pool.submit(acoustic_features, str(wav))
            env_fut = pool.submit(earsplus.env_sounds, str(wav))
            # 声纹锁：转写之前判断是谁——非主人的声音不转写不上云，只记事件（认人不记话）
            speaker, similarity = earsplus.speaker_check(str(wav), dur)
            if speaker not in (earsplus.OWNER, "学习中"):
                feats = feats_fut.result()
                env = env_fut.result()
                if speaker.startswith("注册中·"):
                    hint = f"{speaker.split('·', 1)[1]} 的声纹注册中"
                elif speaker == "陌生声音":
                    hint = "有别的声音出现（未记录内容）"
                else:
                    hint = f"{speaker}说话了（内容未记录）"
                entry = {
                    "ts": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                    "text": "", "emotion": "", "confidence": 0, "hint": hint,
                    "features": {"duration_s": feats.get("duration_s", round(dur, 1))}, "relative": {},
                    "speaker": speaker, "similarity": similarity, "env_sounds": env, "audio": "",
                }
                with _data_lock:
                    with LOG_FILE.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                return {"ts": entry["ts"], "text": "", "emotion": "",
                        "hint": hint, "speaker": speaker,
                        "similarity": similarity, "env_sounds": env}
            if GEMINI_KEY:
                try:
                    if wav.stat().st_size <= 8 * 1024 * 1024:
                        wav_bytes = wav.read_bytes()
                except Exception:
                    wav_bytes = None
            use_gemini_direct = bool(GEMINI_KEY and GEMINI_STT and wav_bytes)
            if SILICONFLOW:
                text_fut = pool.submit(
                    _call_asr, str(wav), ASR_BASE, ASR_KEY, ASR_MODEL, min(ASR_TIMEOUT_S, 8)
                ) if ASR_KEY else None
            else:
                text_fut = None if use_gemini_direct else pool.submit(transcribe, str(wav))
            feats = feats_fut.result()
            env = env_fut.result()
            rel = relative_view(feats)
            emo = None
            text = ""
            gemini_failed = False
            asr_by = ""
            if SILICONFLOW:
                try:
                    text, emo, asr_by = _sense_first(text_fut, str(wav), wav_bytes, rel, env)
                    gemini_failed = asr_by == "groq" and use_gemini_direct
                except Exception as exc:
                    print(f"[ears] 备用转写失败: {type(exc).__name__}", flush=True)
                    return JSONResponse({"error": "转写服务不可用"}, status_code=502)
            elif use_gemini_direct:
                try:
                    emo = _listen_gemini_audio(wav_bytes, rel, env=env)
                    text = emo.get("text", "")
                except Exception as exc:
                    gemini_failed = True
                    print(f"[ears] Gemini 一步转写+情绪失败, 回退备用链路: {exc}", flush=True)
                    try:
                        text = transcribe(str(wav))
                    except Exception as asr_exc:
                        print(f"[ears] 备用转写失败: {asr_exc}", flush=True)
                        return JSONResponse({"error": f"转写失败: {asr_exc}"}, status_code=502)
            else:
                try:
                    text = text_fut.result()
                except Exception as exc:
                    print(f"[ears] 转写失败: {exc}", flush=True)
                    return JSONResponse({"error": f"转写失败: {exc}"}, status_code=502)
        if not text:
            return {
                "ts": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                "text": "", "emotion": "", "confidence": 0, "hint": "没听清",
                "relative": {}, "speaker": speaker, "similarity": similarity, "env_sounds": env,
            }
        if KEEP_AUDIO:
            try:
                CLIPS_DIR.mkdir(parents=True, exist_ok=True)
                clip_name = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + ".mp3"
                subprocess.run(["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-b:a", "64k",
                                str(CLIPS_DIR / clip_name)], capture_output=True, timeout=60)
                if not (CLIPS_DIR / clip_name).exists():
                    clip_name = ""
            except Exception:
                clip_name = ""
    if emo is None:
        try:
            if gemini_failed:
                emo = _judge_groq_text(text, feats, rel, env=env)
            else:
                emo = judge(text, feats, rel, env=env, wav_bytes=wav_bytes)
        except Exception as exc:
            print(f"[ears] 语气判断不可用: {type(exc).__name__}", flush=True)
            emo = {"emotion": "", "confidence": 0.0, "hint": ""}
    entry = {
        "ts": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "text": text, "emotion": emo.get("emotion", "平静"),
        "confidence": emo.get("confidence", 0), "hint": emo.get("hint", ""),
        "judge_by": emo.get("judge_by", ""),
        "asr_by": asr_by or emo.get("asr_by", ""),
        "features": feats, "relative": rel, "audio": clip_name,
        "speaker": speaker, "similarity": similarity, "env_sounds": env,
    }
    with _data_lock:
        update_profile(feats)  # 判断完再入库，避免这一条污染自己的基线
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    fire_webhook(entry)
    baseline_n = min(len(load_profile().get("pitch_hz", [])), BASELINE_MIN)
    return {"ts": entry["ts"], "text": text, "emotion": entry["emotion"],
            "confidence": entry["confidence"], "hint": entry["hint"], "relative": rel,
            "baseline_progress": f"{baseline_n}/{BASELINE_MIN}",
            "speaker": speaker, "similarity": similarity, "env_sounds": env}


@app.get("/api/earsplus/status")
def earsplus_status():
    """声纹注册进度（学习中要攒够样本才开锁）。"""
    return earsplus.voiceprint_status()


@app.post("/api/earsplus/enroll")
def earsplus_enroll(body: dict):
    """声纹家谱注册：{"name":"妈妈"} 开始（接下来6段录音归此人），{"name":""} 取消。"""
    return earsplus.start_enroll(body.get("name", ""))


@app.get("/api/recent")
async def recent(n: int = 20):
    if not LOG_FILE.exists():
        return []
    lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-n:]
    return [json.loads(l) for l in lines]


@app.get("/api/stats")
def stats():
    """今日与本月的转写/情绪判断用量统计，供前端语音额度卡展示。"""
    now = datetime.now(timezone(timedelta(hours=8)))
    today_str = now.strftime("%Y-%m-%d")
    month_str = now.strftime("%Y-%m")
    today = {"date": today_str, "count": 0, "seconds": 0.0, "gemini": 0, "groq": 0}
    month = {"month": month_str, "count": 0, "seconds": 0.0, "gemini": 0, "groq": 0}
    total = 0
    if LOG_FILE.exists():
        for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            if not e.get("text"):
                continue
            total += 1
            ts = str(e.get("ts") or "")
            dur = float((e.get("features") or {}).get("duration_s") or 0.0)
            by = e.get("judge_by") or ""
            if ts.startswith(month_str):
                month["count"] += 1
                month["seconds"] += dur
                if by == "gemini":
                    month["gemini"] += 1
                elif by == "groq":
                    month["groq"] += 1
            if ts.startswith(today_str):
                today["count"] += 1
                today["seconds"] += dur
                if by == "gemini":
                    today["gemini"] += 1
                elif by == "groq":
                    today["groq"] += 1
    today["seconds"] = round(today["seconds"], 1)
    month["seconds"] = round(month["seconds"], 1)
    if SILICONFLOW and not ASR_KEY and not (GEMINI_KEY and GEMINI_STT):
        asr_provider, asr_model, asr_free = ("groq", GROQ_ASR_MODEL, False) if GROQ_KEY else ("", "", False)
    elif GEMINI_KEY and GEMINI_STT and not (SILICONFLOW and ASR_KEY):
        asr_provider = "gemini"
        asr_model = GEMINI_MODEL
        asr_free = True
    else:
        asr_base_l = ASR_BASE.lower()
        asr_provider = "siliconflow" if "siliconflow" in asr_base_l else ("groq" if "groq" in asr_base_l else "custom")
        asr_model = ASR_MODEL
        asr_free = "sensevoice" in ASR_MODEL.lower() and asr_provider == "siliconflow"
    default_gem_limit = 20 * max(1, len(_gemini_models()))
    return {
        "ok": True,
        "today": today,
        "month": month,
        "total": total,
        "emotionAudio": bool(GEMINI_KEY),
        "asrProvider": asr_provider,
        "asrModel": asr_model,
        "asrFree": asr_free,
        "geminiModel": GEMINI_MODEL if GEMINI_KEY else "",
        "geminiDailyLimit": int(_env("GEMINI_DAILY_LIMIT", str(default_gem_limit)) or default_gem_limit),
    }


def rebuild_profile(entries: list) -> None:
    """按剩余记录重建基线——删掉的那条，连它教给基线的东西一起忘掉"""
    prof = {}
    for e in entries[-BASELINE_KEEP:]:
        f = e.get("features", {})
        for k in BASELINE_KEYS:
            if f.get(k):
                prof.setdefault(k, []).append(f[k])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_FILE.write_text(json.dumps(prof, ensure_ascii=False), encoding="utf-8")


@app.post("/api/forget")
def forget(body: dict):
    """删一条记录：{"ts":"..."} 指定删，{"last":true} 删最近一条。基线同步重建。"""
    if not LOG_FILE.exists():
        return {"ok": False, "error": "还没有任何记录"}
    with _data_lock:
        entries = [json.loads(l) for l in LOG_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        before = len(entries)
        if body.get("last"):
            if entries:
                entries.pop()
        elif body.get("ts"):
            entries = [e for e in entries if e.get("ts") != body["ts"]]
        else:
            return {"ok": False, "error": "要传 ts 或 last:true"}
        if len(entries) == before:
            return {"ok": False, "error": "没找到这条记录"}
        LOG_FILE.write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + ("\n" if entries else ""),
            encoding="utf-8")
        rebuild_profile(entries)
    return {"ok": True, "remaining": len(entries)}


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")
