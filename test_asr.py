"""离线单测：覆盖 Gemini 一步转写+判情绪、静音/广告过滤、超时/超额自动回退。"""
import asyncio
import io
import json
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock


def _ensure_stub_deps():
    # 本地 Mac 若未装容器内依赖，用最小 stub 让纯逻辑与 /api/listen 流程可离线验证
    if "numpy" not in sys.modules:
        np_mod = types.ModuleType("numpy")
        np_mod.ndarray = object
        sys.modules["numpy"] = np_mod
    if "requests" not in sys.modules:
        req_mod = types.ModuleType("requests")

        class _Session:
            def __init__(self):
                self.headers = {}

            def post(self, *a, **kw):
                raise AssertionError("unmocked HTTP post")

        req_mod.Session = _Session
        sys.modules["requests"] = req_mod
    if "fastapi" not in sys.modules:
        fa = types.ModuleType("fastapi")

        class _FastAPI:
            def middleware(self, *_a, **_kw):
                return lambda fn: fn

            def get(self, *_a, **_kw):
                return lambda fn: fn

            def post(self, *_a, **_kw):
                return lambda fn: fn

        fa.FastAPI = _FastAPI
        fa.File = lambda default=None: default
        fa.UploadFile = object
        sys.modules["fastapi"] = fa

        fa_resp = types.ModuleType("fastapi.responses")

        class _JSONResponse(dict):
            def __init__(self, content, status_code=200):
                super().__init__(content)
                self.body = content
                self.status_code = status_code

        fa_resp.FileResponse = lambda p: p
        fa_resp.JSONResponse = _JSONResponse
        sys.modules["fastapi.responses"] = fa_resp


    if "earsplus" not in sys.modules and sys.version_info < (3, 10):
        ep = types.ModuleType("earsplus")
        ep.OWNER = "主人"
        ep.env_sounds = lambda *_a, **_kw: []
        ep.speaker_check = lambda *_a, **_kw: ("主人", 1.0)
        ep.voiceprint_status = lambda: {}
        ep.start_enroll = lambda *_a, **_kw: {}
        sys.modules["earsplus"] = ep


_ensure_stub_deps()
import server  # noqa: E402


class _FakeResp:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeUpload:
    def __init__(self, data: bytes, filename: str = "voice.ogg"):
        self._data = data
        self.filename = filename

    async def read(self):
        return self._data


def _make_wav_bytes(seconds: float = 1.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00" * int(16000 * 2 * seconds))
    return buf.getvalue()


class TestWhisperFilterAndFallback(unittest.TestCase):
    def test_filters_whisper_youtube_ads_and_silence(self):
        self.assertEqual(server._clean_whisper_payload({"segments": []}), "")
        self.assertEqual(
            server._clean_whisper_payload({
                "text": "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
                "segments": [{"text": "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目", "no_speech_prob": 0.2, "avg_logprob": -0.3}],
            }),
            "",
        )
        self.assertEqual(
            server._clean_whisper_payload({
                "text": "字幕由 Amara.org 社区提供",
                "segments": [{"text": "字幕由 Amara.org 社区提供", "no_speech_prob": 0.1, "avg_logprob": -0.2}],
            }),
            "",
        )
        self.assertEqual(
            server._clean_whisper_payload({
                "text": "谢谢观看。",
                "segments": [{"text": "谢谢观看。", "no_speech_prob": 0.1, "avg_logprob": -0.2}],
            }),
            "",
        )
        self.assertEqual(
            server._clean_whisper_payload({
                "text": " you",
                "segments": [{"text": " you", "no_speech_prob": 0.72, "avg_logprob": -0.9}],
            }),
            "",
        )
        self.assertEqual(
            server._clean_whisper_payload({
                "text": "纯静音胡说",
                "segments": [{"text": "纯静音胡说", "no_speech_prob": 0.91, "avg_logprob": -0.4}],
            }),
            "",
        )

    def test_preserves_normal_speech_including_low_confidence_trailing_and_english(self):
        out = server._clean_whisper_payload({
            "text": "我今天有点困，想看个 Netflix",
            "segments": [
                {"text": "我今天有点困，", "no_speech_prob": 0.05, "avg_logprob": -0.2},
                # 以前后半段停顿/英文信心分一低就会被误吞，现在必须完整保留
                {"text": "想看个 Netflix", "no_speech_prob": 0.78, "avg_logprob": -1.1},
            ],
        })
        self.assertEqual(out, "我今天有点困，想看个 Netflix")

    def test_mood_cannot_rewrite_transcript(self):
        def fake_post(url, **kw):
            return _FakeResp({
                "candidates": [{"content": {"parts": [{
                    "text": json.dumps({
                        "emotion": "平静",
                        "confidence": 0.85,
                        "hint": "日常聊天",
                        "text": "刚才我想说 I really want some coffee today",
                    }, ensure_ascii=False)
                }]}}]
            })

        with mock.patch.object(server, "GEMINI_KEY", "gem-key"), \
             mock.patch.object(server, "GEMINI_MODEL", "gemini-3.5-flash-lite"), \
             mock.patch.object(server._session, "post", side_effect=fake_post):
            out = server._judge_gemini_audio(b"RIFF", "刚才我想说", {})
        self.assertNotIn("text", out)

    def test_siliconflow_timeout_falls_back_to_groq_with_zh_prompt(self):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(_make_wav_bytes(1.0))
            f.flush()
            calls = []

            def fake_post(url, **kw):
                calls.append((url, kw.get("data"), kw.get("timeout")))
                if "siliconflow" in url:
                    raise TimeoutError("siliconflow read timed out")
                return _FakeResp({
                    "text": "我刚下楼买咖啡",
                    "segments": [{"text": "我刚下楼买咖啡", "no_speech_prob": 0.03, "avg_logprob": -0.15}],
                })

            with mock.patch.object(server, "ASR_BASE", "https://api.siliconflow.cn/v1"), \
                 mock.patch.object(server, "ASR_KEY", "sf-key"), \
                 mock.patch.object(server, "ASR_MODEL", "FunAudioLLM/SenseVoiceSmall"), \
                 mock.patch.object(server, "GROQ_KEY", "groq-key"), \
                 mock.patch.object(server._session, "post", side_effect=fake_post):
                text = server.transcribe(f.name)
            self.assertEqual(text, "我刚下楼买咖啡")
            self.assertEqual(len(calls), 2)
            self.assertIn("siliconflow", calls[0][0])
            self.assertEqual(calls[0][2], server.ASR_TIMEOUT_S)
            self.assertIn("groq.com", calls[1][0])
            self.assertEqual(calls[1][1]["response_format"], "verbose_json")
            self.assertIn("简体中文", calls[1][1]["prompt"])


class TestListenPipeline(unittest.TestCase):
    def _run_listen(self, fake_post, *, gemini_key="gem-key", groq_key="groq-key", asr_base="https://api.groq.com/openai/v1", sf_key="sf-key"):
        sf = "siliconflow" in asr_base
        wav_bytes = _make_wav_bytes(1.2)
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            log_file = data_dir / "moments.jsonl"
            prof_file = data_dir / "profile.json"

            def fake_ffmpeg(cmd, **_kw):
                Path(cmd[-1]).write_bytes(wav_bytes)
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(server, "DATA_DIR", data_dir), \
                 mock.patch.object(server, "LOG_FILE", log_file), \
                 mock.patch.object(server, "PROFILE_FILE", prof_file), \
                 mock.patch.object(server, "GEMINI_KEY", gemini_key), \
                 mock.patch.object(server, "GEMINI_STT", True), \
                 mock.patch.object(server, "GROQ_KEY", groq_key), \
                 mock.patch.object(server, "SILICONFLOW", sf), \
                 mock.patch.object(server, "ASR_KEY", sf_key if sf else groq_key), \
                 mock.patch.object(server, "ASR_BASE", asr_base), \
                 mock.patch.object(server, "ASR_MODEL", "FunAudioLLM/SenseVoiceSmall" if sf else "whisper-large-v3"), \
                 mock.patch.object(server, "LLM_KEY", groq_key), \
                 mock.patch.object(server, "KEEP_AUDIO", False), \
                 mock.patch.object(server, "acoustic_features", return_value={"duration_s": 1.2, "pitch_hz": 210.0}), \
                 mock.patch.object(server.earsplus, "env_sounds", return_value=[]), \
                 mock.patch.object(server.earsplus, "speaker_check", return_value=(server.earsplus.OWNER, 0.99)), \
                 mock.patch.object(server.subprocess, "run", side_effect=fake_ffmpeg), \
                 mock.patch.object(server._session, "post", side_effect=fake_post):
                res = asyncio.run(server.listen(_FakeUpload(wav_bytes)))
                stats = server.stats()
                logged = [json.loads(l) for l in log_file.read_text(encoding="utf-8").splitlines()] if log_file.exists() else []
                return res, stats, logged

    def _sense(self, primary, gemini="欢迎订阅我的频道", whisper="兜底原话", **kw):
        calls = []
        def fake_post(url, **args):
            if "siliconflow" in url:
                calls.append("sense")
                if primary is None:
                    raise TimeoutError()
                return _FakeResp({"text": primary})
            if "googleapis" in url:
                prompt = args["json"]["contents"][0]["parts"][1]["text"]
                calls.append("mood" if "不要输出转写" in prompt else "gemini")
                if gemini is None:
                    return _FakeResp({}, 429)
                raw = json.dumps({"text": gemini, "emotion": "开心"})
                return _FakeResp({"candidates": [{"content": {"parts": [{"text": raw}]}}]})
            if "/audio/transcriptions" in url:
                calls.append("whisper")
                if whisper is None:
                    return _FakeResp({}, 503)
                return _FakeResp({"segments": [{"text": whisper}]})
            calls.append("text mood")
            return _FakeResp({"choices": [{"message": {"content": '{"emotion":"平静"}'}}]})

        result, stats, logged = self._run_listen(
            fake_post, asr_base="https://api.siliconflow.cn/v1", **kw)
        return calls, result, stats, logged

    def test_sense_recovers_on_next_message_and_mood_cannot_replace_words(self):
        for primary in ["今天喝 coffee", None, "我回来啦"]:
            calls, result, stats, logged = self._sense(primary, "备用原话")
            self.assertEqual(calls, ["sense", "mood" if primary else "gemini"])
            self.assertEqual(result["text"], primary or "备用原话")
            self.assertEqual(result["emotion"], "开心")
            self.assertEqual(stats["asrProvider"], "siliconflow")
            self.assertEqual(logged[0]["asr_by"], "siliconflow" if primary else "gemini")

    def test_sense_empty_or_ad_uses_audio_fallback(self):
        for bad in ["", "<|zh|>", "欢迎订阅我的频道。", "歡迎訂閱我的頻道", "晚安，欢迎订阅我的频道"]:
            calls, result, _, _ = self._sense(bad, "我刚回家")
            self.assertEqual(calls, ["sense", "gemini"])
            self.assertEqual(result["text"], "我刚回家")
        phrase = "我说的是欢迎订阅我的频道这几个字"
        self.assertEqual(self._sense(phrase)[1]["text"], phrase)

    def test_sense_and_gemini_fail_then_whisper(self):
        for bad in [None, "欢迎订阅我的频道"]:
            calls, result, _, logged = self._sense(None, bad)
            self.assertEqual(calls, ["sense"] + ["gemini"] * (2 if bad is None else 1) + ["whisper", "text mood"])
            self.assertEqual(result["text"], "兜底原话")
            self.assertEqual(logged[0]["asr_by"], "groq")

    def test_silence_or_all_ads_never_logged(self):
        for bad in ["", "欢迎订阅我的频道"]:
            calls, result, _, logged = self._sense(bad, bad, bad)
            self.assertEqual(result["text"], "")
            self.assertEqual(logged, [])
            if not bad:
                self.assertEqual(calls, ["sense", "gemini"])

    def test_total_outage_is_retryable_and_not_logged(self):
        calls, result, _, logged = self._sense(None, None, None)
        self.assertEqual(calls[-1], "whisper")
        self.assertEqual(result.status_code, 502)
        self.assertEqual(logged, [])

    def test_gemini_disabled_sense_then_whisper(self):
        calls, result, _, logged = self._sense(None, gemini_key="")
        self.assertEqual(calls, ["sense", "whisper", "text mood"])
        self.assertEqual(result["text"], "兜底原话")
        self.assertEqual(len(logged), 1)

    def test_missing_sense_key_skips_sense(self):
        calls, result, stats, _ = self._sense(None, "听清了", sf_key="")
        self.assertEqual(calls, ["gemini"])
        self.assertEqual(stats["asrProvider"], "gemini")
        self.assertEqual(result["text"], "听清了")

    def test_mood_outage_keeps_sense_text(self):
        calls, result, _, _ = self._sense("今晚好冷", None)
        self.assertEqual(calls, ["sense", "mood", "mood", "text mood"])
        self.assertEqual(result["text"], "今晚好冷")

    def test_gemini_one_shot_success_uses_single_call_and_updates_stats(self):
        calls = []

        def fake_post(url, **kw):
            calls.append(url)
            self.assertIn("generativelanguage.googleapis.com", url)
            return _FakeResp({
                "candidates": [{"content": {"parts": [{
                    "text": json.dumps({
                        "text": "今天终于把语音修好啦",
                        "emotion": "开心",
                        "confidence": 0.92,
                        "hint": "语气轻快带笑",
                    }, ensure_ascii=False)
                }]}}]
            })

        res, stats, logged = self._run_listen(fake_post)
        self.assertEqual(len(calls), 1)
        self.assertEqual(res["text"], "今天终于把语音修好啦")
        self.assertEqual(res["emotion"], "开心")
        self.assertEqual(len(logged), 1)
        self.assertEqual(stats["asrProvider"], "gemini")
        self.assertTrue(stats["asrFree"])
        self.assertEqual(stats["today"]["count"], 1)
        self.assertEqual(stats["today"]["gemini"], 1)
        self.assertEqual(stats["today"]["groq"], 0)

    def test_gemini_silence_returns_empty_without_polluting_log(self):
        def fake_post(url, **kw):
            return _FakeResp({
                "candidates": [{"content": {"parts": [{
                    "text": json.dumps({"text": "", "emotion": "平静", "confidence": 0.1, "hint": "静音"}, ensure_ascii=False)
                }]}}]
            })

        res, stats, logged = self._run_listen(fake_post)
        self.assertEqual(res["text"], "")
        self.assertEqual(len(logged), 0)
        self.assertEqual(stats["today"]["count"], 0)

    def test_gemini_429_falls_back_to_groq_asr_and_groq_emotion(self):
        calls = []

        def fake_post(url, **kw):
            calls.append(url)
            if "generativelanguage.googleapis.com" in url:
                return _FakeResp({"error": "rate limit"}, status_code=429)
            if "/audio/transcriptions" in url:
                return _FakeResp({
                    "text": "帮我点杯冰美式",
                    "segments": [{"text": "帮我点杯冰美式", "no_speech_prob": 0.02, "avg_logprob": -0.1}],
                })
            if "/chat/completions" in url:
                return _FakeResp({
                    "choices": [{"message": {"content": json.dumps({
                        "emotion": "平静", "confidence": 0.8, "hint": "日常语气"
                    }, ensure_ascii=False)}}]
                })
            raise AssertionError(url)

        res, stats, logged = self._run_listen(fake_post)
        self.assertEqual(len(calls), 4)  # Gemini Flash 429 -> Flash-Lite 429 -> Groq ASR -> Groq mood
        self.assertEqual(res["text"], "帮我点杯冰美式")
        self.assertEqual(len(logged), 1)
        self.assertEqual(stats["today"]["count"], 1)
        self.assertEqual(stats["today"]["gemini"], 0)
        self.assertEqual(stats["today"]["groq"], 1)
        self.assertEqual(stats["geminiDailyLimit"], 40)

    def test_gemini_flash_429_switches_to_flash_lite_before_groq(self):
        calls = []

        def fake_post(url, **kw):
            calls.append(url)
            if "gemini-2.5-flash:" in url:
                return _FakeResp({"error": "rate limit"}, status_code=429)
            if "gemini-2.5-flash-lite:" in url:
                return _FakeResp({
                    "candidates": [{"content": {"parts": [{
                        "text": json.dumps({
                            "text": "切到轻量版也照样听得清",
                            "emotion": "平静",
                            "confidence": 0.88,
                            "hint": "语气温和自然",
                        }, ensure_ascii=False)
                    }]}}]
                })
            raise AssertionError(f"unexpected fallback url: {url}")

        res, stats, logged = self._run_listen(fake_post)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res["text"], "切到轻量版也照样听得清")
        self.assertEqual(stats["today"]["gemini"], 1)
        self.assertEqual(stats["today"]["groq"], 0)
        self.assertEqual(stats["geminiDailyLimit"], 40)

    def test_gemini_429_and_groq_whisper_ad_filtered_to_empty(self):
        def fake_post(url, **kw):
            if "generativelanguage.googleapis.com" in url:
                return _FakeResp({"error": "rate limit"}, status_code=429)
            if "/audio/transcriptions" in url:
                return _FakeResp({
                    "text": "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
                    "segments": [{"text": "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目", "no_speech_prob": 0.4, "avg_logprob": -0.5}],
                })
            raise AssertionError("should not call mood judge on filtered empty speech")

        res, stats, logged = self._run_listen(fake_post)
        self.assertEqual(res["text"], "")
        self.assertEqual(len(logged), 0)
        self.assertEqual(stats["today"]["count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
