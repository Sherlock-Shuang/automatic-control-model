"""Teacher workflow for bringing a new classroom recording into the student library."""

import sqlite3
import streamlit as st

from backend.services.course_audio import DEMUXERS, correct_cue, import_audio
from backend.services.course_video import course_recordings, resolve_video_file


def render_audio_import():
    st.subheader("课堂录音转写")
    upload = st.file_uploader("上传录音或含讲课声音的视频", type=list(DEMUXERS),
                              key="teacher_audio_upload", help="单份最多 256 MB。转写使用本机 Whisper。")
    if st.button("转写并加入课程资料", key="teacher_audio_transcribe", disabled=upload is None):
        try:
            with st.spinner("正在本机读取录音并识别讲课内容…"):
                status = st.empty()

                def progress(seconds):
                    minutes, secs = divmod(int(seconds), 60)
                    status.caption(f"已处理到 {minutes:02d}:{secs:02d}")

                result = import_audio(upload.name, upload.getbuffer(), progress)
                status.empty()
            action = "已在资料库" if result.reused else "已加入课程资料"
            st.success(f"《{result.name}》{action}，共 {result.count} 条带时间的字幕。学生可以按原话搜索、回听。")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    if st.toggle("校对已转写的字幕", key="teacher_audio_edit"):
        recordings = {r.name: r for r in course_recordings() if "__asr_" in r.name and r.name.endswith(".json")}
        if not recordings:
            st.caption("上传录音并完成转写后，可以在这里逐句回听和改字。")
            return
        name = st.selectbox("选择录音", list(recordings), format_func=lambda value: recordings[value].title)
        record = recordings[name]
        index = st.selectbox("选择要校对的字幕", range(len(record.cues)), key="teacher_asr_cue_" + name,
                             format_func=lambda i: f"{record.source(record.cues[i])['time_range']}　{record.cues[i].text[:48]}")
        cue = record.cues[index]
        track = resolve_video_file(record.source(cue))
        if track:
            st.audio(str(track), format="audio/mpeg", start_time=cue.start // 1000, end_time=(cue.end + 999) // 1000)
        with st.form("teacher_cue_correction_" + record.digest + str(index)):
            replacement = st.text_area("字幕文字", value=cue.text, max_chars=3000)
            if st.form_submit_button("保存校订"):
                try:
                    correct_cue(name, record.digest, index, replacement)
                    st.toast("已更新课程字幕")
                    st.rerun()
                except (ValueError, OSError, sqlite3.Error) as exc:
                    st.error(str(exc))
