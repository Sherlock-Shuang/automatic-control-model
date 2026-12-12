"""Imported captions keep their timecodes and previous citation targets across teacher edits."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.services import course_video as video


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("filename, contents, t", [
    ("讲解_mp4_script.md", "[视频时间 00:12-00:12] 风执时间\n[视频时间 00:15-00:17] 例题", 12000),
    ("讲解.srt", "1\n00:00:12,103 --> 00:00:14,000\n风执时间\n\n2\n00:00:15,000 --> 00:00:17,000\n例题", 12103),
    ("讲解.vtt", "WEBVTT\n\n00:12.103 --> 00:14.000\n风执时间\n\n00:15.000 --> 00:17.000\n例题", 12103),
    ("讲解.json", '{"segments":[{"start":12.103,"end":14,"text":"风执时间"},{"start":15,"end":17,"text":"例题"}]}', 12103)
])
def test_edit_legacy_keeps_file_and_previous_neighbors(root, filename, contents, t):
    from backend.services.course_audio import correct_cue
    source = contents.encode("utf-8-sig")
    video.save_transcript(filename, source)
    (root/"讲解.mp4").touch()
    orig, = video.course_recordings()
    assert not video.retrieve_video_sources("超调量")
    correct_cue(filename,orig.digest,0,"峰值时间")
    first, = video.course_recordings()
    correct_cue(filename,first.digest,1,"比较超调量")
    second, = video.course_recordings()
    assert (root / filename).read_bytes()==source
    assert len({orig.digest,first.digest,second.digest})==3
    assert second.cues[0].start==t and second.cues[0].end==orig.cues[0].end
    assert second.cues[0].text=="峰值时间"
    assert video.original_recording(filename)==orig
    for row in (orig,first,second):
        cue=row.source(row.cues[1])
        assert video.resolve_video_file(cue)==root/"讲解.mp4"
        assert video.adjacent_video_sources(cue)[0]["excerpt"]==row.cues[0].text
    assert video.retrieve_video_sources("超调量")[0]["digest"]==second.digest
    with pytest.raises(ValueError, match="刚被更新"):
        correct_cue(filename,first.digest,1,"过期提交")
    correct_cue(filename,second.digest,1,"例题")
    assert not video.retrieve_video_sources("超调量")
    assert video.save_transcript(filename, source)==2
    assert video.course_recordings()[0].cues[0].text=="峰值时间"


def test_concurrent_edit_has_one_winner_and_replacement_invalidates_edits(root):
    name="系统.md"
    video.save_transcript(name, "[视频时间 00:00-00:12] 例题".encode())
    orig,=video.course_recordings()
    def change(i):
        try:
            video.correct_cue(name,orig.digest,0,"更新"+str(i))
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(change,range(4)))==1
    previous,=video.course_recordings()
    (root/name).write_text("[视频时间 00:02-00:05] 新课堂","utf-8")
    current,=video.course_recordings()
    assert current.cues[0].text=="新课堂"
    assert not video._cited_recording(previous.source(previous.cues[0]))
    with pytest.raises(ValueError):
        video.correct_cue("../"+name,current.digest,0,"其他内容")
