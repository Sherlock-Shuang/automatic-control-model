import json

import pytest

from backend.services.course_video import archived_review_segments, retrieve_video_sources, resolve_video_file, save_transcript


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path))
    return tmp_path


def test_private_review_index_preserves_legacy_segment_files(tmp_path, monkeypatch):
    index = tmp_path / "course-review" / "nyquist.json"
    index.parent.mkdir()
    monkeypatch.delenv("COURSE_REVIEW_INDEX", raising=False)
    monkeypatch.setenv("COURSE_DATA_DIR", str(tmp_path))
    record = {"filename": "示例录像.mp4", "segments": [["02:13", "02:20"], ["02:33", "02:49"]]}
    index.write_text(json.dumps(record), encoding="utf-8")
    assert archived_review_segments() == {**record, "recommendations": [["示例录像.mp4", "02:13–02:49"]]}


def test_srt_grouping_time_and_local_video(library):
    data = ("1\r\n00:01:14,540 --> 00:01:18,090\r\n劳斯表的第一列，\r\n\r\n"
            "2\r\n00:01:18,095 --> 00:01:20,000\r\n可以判断根的位置。\r\n\r\n"
            "3\r\n00:08:40,000 --> 00:08:45,000\r\n拉普拉斯变换。").encode("utf-8-sig")
    assert save_transcript("稳定性.srt", data) == 3
    assert save_transcript("稳定性.srt", data) == 3
    rows = retrieve_video_sources("劳斯表第一列")
    assert len(rows) == 1
    row = rows[0]
    assert row["start_ms"] == 74540 and row["end_ms"] == 80000
    assert row["time_range"] == "01:14.54–01:20"
    assert "第一列" in row["excerpt"]
    assert resolve_video_file(row) is None
    media = library / "稳定性.mp4"
    media.touch()
    assert resolve_video_file(row) == media
    (library / "稳定性.webm").touch()
    assert resolve_video_file(row) is None
    with pytest.raises(ValueError, match="同名"):
        save_transcript("稳定性.srt", data.replace(b"14,540", b"14,580"))
    assert (library / "稳定性.srt").read_bytes() == data


def test_vtt_and_whisper_sources(library):
    vtt = "WEBVTT\n\nNOTE test comment\n\nslide1\n00:14.999 --> 00:20.001 align:start\n<v Speaker><i>闭环特征方程</i>\n"
    save_transcript("特征根.vtt", vtt.encode())
    whisper = {"segments": [{"start": 11.125, "end": 15, "text": "Nyquist 判据。"}]}
    save_transcript("频域.json", json.dumps(whisper).encode())
    a = retrieve_video_sources("闭环特征方程")[0]
    b = retrieve_video_sources("Nyquist")[0]
    assert a["excerpt"] == "闭环特征方程" and a["time_range"] == "00:14.999–00:20.001"
    assert b["start_ms"] == 11125 and b["transcript"] == "频域.json"
    assert retrieve_video_sources("恐龙化石") == []


def test_archived_markdown_searches_simplified_and_keeps_original(library):
    content = ("# 课堂录音：video.m3u8\n\n## 讲解内容\n\n"
               "`[视频时间 00:03-00:06]` 我們討論自動控制系統的分類\n"
               "`[视频时间 01:19-01:19]` 結構圖等效變換的基本準則\n").encode()
    assert save_transcript("第八讲_mp4_script.md", content) == 2
    (library / "video.mp4").touch()
    (library / "第八讲_mp4_script.mp4").touch()
    first = retrieve_video_sources("自动控制系统的分类")[0]
    assert first["title"] == "第八讲" and first["excerpt"] == "我们讨论自动控制系统的分类"
    assert (library / "第八讲_mp4_script.md").read_bytes() == content
    assert first["start_ms"] == 3000 and first["end_ms"] == 6000
    assert resolve_video_file(first) is None
    media = library / "第八讲.mp4"
    media.touch()
    assert resolve_video_file(first) == media
    second = retrieve_video_sources("结构图等效变换的基本准则")[0]
    assert second["start_ms"] == second["end_ms"] == 79000
    assert second["excerpt"] == "结构图等效变换的基本准则"
    assert second["time_range"] == "01:19"
    (library / "第八讲_mp4_script.md").write_bytes(content.replace(b"00:03-", b"00:02-"))
    assert resolve_video_file(first) is None


def test_greeting_in_a_subtitle_is_not_evidence_for_an_unrelated_question(library):
    save_transcript("第二讲.vtt", "WEBVTT\n\n00:00.000 --> 00:05.000\n今天我们讲系统的阻尼比。".encode())
    assert retrieve_video_sources("今天天气怎么样？") == []
    assert retrieve_video_sources("食堂今天几点关门？") == []
    assert retrieve_video_sources("什么是阻尼比？")[0]["time_range"] == "00:00–00:05"


@pytest.mark.parametrize("name,data", [
    ("../one.vtt", b"not valid"), ("D:unsafe.srt", b"not valid"),
    ("CON.srt", b"not valid"), ("xx.srt", b"00:20.000 --> 00:19.999\nwrong"),
    ("bad.json", b'{"segments":[{"start":true,"end":2,"text":"a"}]}'),
    ("bad.json", b'{"segments":[{"start":1,"end":1,"text":"a"}]}'),
    ("bad.srt", b"00:01.000 --> 00:02.000\nA\n\nmalformed"),
    ("untimed.md", "# 课堂录音：第八讲.mp4\n只有全文".encode()),
    ("backwards.md", "`[视频时间 12:01-12:00]` 结束".encode()),
    ("partial.md", "`[视频时间 12:00-12:01]` 讲解\n缺少时间的另一行".encode()),
])
def test_invalid_has_no_partial_publish(library, name, data):
    with pytest.raises(ValueError):
        save_transcript(name, data)
    assert list(library.iterdir()) == []
