"""web.waveform 六修复的行为测试（不依赖契约冒烟，直接核对数值与引擎）。

运行：python -m pytest -q
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import web.waveform as wf

ROOT = Path(__file__).resolve().parent.parent
SR = wf.SAMPLE_RATE
N = wf.N_SAMPLES


# ---------------------------------------------------------------------------
# 0. 入口契约
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", wf.ENTRY_NAMES)
def test_entry_contract_fn1_ok_json(name):
    r = getattr(wf, name)(1)
    assert isinstance(r, dict)
    assert r.get("ok") is True, r.get("error")
    json.dumps(r, ensure_ascii=False, default=str)  # 必须可序列化


def test_entries_tolerate_junk():
    # 全量 14×15 垃圾矩阵由 waveform_selfcheck/behavior_check.py 与
    # wf.junk_sweep() 覆盖；这里保留代表性输入做快速回归。
    junk_values = [None, {}, {"sample_rate": -1}, object(), "garbage", [1, 2]]
    for name in wf.ENTRY_NAMES:
        fn = getattr(wf, name)
        for junk in junk_values:
            r = fn(junk)
            assert isinstance(r, dict) and "ok" in r, (name, junk)


def test_six_reports_have_checks_and_legacy():
    for name in wf.SIX_ENTRY_NAMES:
        r = getattr(wf, name)(1)
        assert r["all_requirements_met"] is True
        assert r["fix_verified"] is True
        assert r["checks_passed"] == r["checks_total"]
        assert r["checks_total"] >= 5
        assert all(c["ok"] for c in r["checks"])
        # 每个场景都带旧实现的 bug 复现证据
        assert isinstance(r["legacy"], dict) and r["legacy"]
        assert isinstance(r["fixed"], dict) and r["fixed"]


# ---------------------------------------------------------------------------
# 1. 选区按采样点
# ---------------------------------------------------------------------------

def test_sample_select_canonical_bounds_and_playback():
    r = wf.wav_sample_select(1)
    sel = r["fixed"]["canonical_selection"]
    assert (sel["start_sample"], sel["end_sample"]) == (16000, 48000)
    assert (sel["start_time"], sel["end_time"], sel["duration_seconds"]) == (2.0, 6.0, 4.0)
    play = r["fixed"]["playback"]
    assert play["samples_played"] == 32000 and play["output_matches_range"] is True

    view = wf.ViewWindow(0.0, 12.0, 1200)
    s = wf.selection_from_pixels(view, 200, 600, SR, N)
    assert (s.start_sample, s.end_sample) == (16000, 48000)
    assert abs(view.sample_to_px(s.start_sample, SR) - 200.0) < 1e-9
    assert abs(view.sample_to_px(s.end_sample, SR) - 600.0) < 1e-9


def test_sample_select_rounding_probe_matches_legacy_truncation():
    r = wf.wav_sample_select(1)
    rc = r["fixed"]["rounding_case"]
    assert (rc["start_sample"], rc["end_sample"], rc["length_samples"]) == (11531, 82219, 70688)
    naive = r["naive"]["rounding_probe"]
    assert (naive["start_trunc_sample"], naive["end_trunc_sample"]) == (11531, 82218)
    assert r["naive"]["missing_tail_samples"] == 1


# ---------------------------------------------------------------------------
# 2. 刻度按缩放视窗
# ---------------------------------------------------------------------------

def test_zoom_ruler_ticks_follow_viewport():
    r = wf.wav_zoom_ruler(1)
    z = r["fixed"]["ruler_zoom"]
    assert z["tick_times"] == [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    assert z["tick_labels"] == ["00:03.0", "00:03.5", "00:04.0", "00:04.5",
                                "00:05.0", "00:05.5", "00:06.0"]
    assert z["tick_px"] == [0.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0]
    full = r["fixed"]["ruler_full"]
    assert full["tick_times"] == [float(k) for k in range(13)]
    assert r["naive"]["tick_times"] == [float(k) for k in range(13)]
    assert r["naive"]["still_shows_full_duration"] is True


def test_ruler_nice_step_and_zoom_anchor():
    assert wf.nice_tick_step(3.0, 9) == 0.5
    assert wf.nice_tick_step(1.0, 8) == 0.1
    view = wf.ViewWindow(0.0, 12.0, 1200)
    z = view.zoom_at(4.0, anchor_time=4.5)
    assert abs(z.span - 3.0) < 1e-9
    assert abs(z.time_to_px(4.5) - view.time_to_px(4.5)) < 1e-9
    ruler = wf.build_ruler(wf.ViewWindow(2.3, 5.7, 1200))
    assert all(2.3 - 1e-7 <= t <= 5.7 + 1e-7 for t in ruler["tick_times"])
    assert all(0 <= px <= 1200 for px in ruler["tick_px"])


# ---------------------------------------------------------------------------
# 3. 剪切按时间轴拼接
# ---------------------------------------------------------------------------

def test_timeline_splice_shifts_tail_without_silence():
    r = wf.wav_timeline_splice(1)
    f = r["fixed"]
    assert f["after_n_samples"] == 72000
    assert f["after_duration_seconds"] == 9.0
    assert f["shift_seconds"] == 3.0
    samples = wf.canonical_samples()
    new, removed = wf.cut_samples(samples, 32000, 56000)
    assert len(new) == 72000 and len(removed) == 24000
    assert new[:32000] == samples[:32000]
    assert new[32000:] == samples[56000:]
    tl = wf.Timeline(samples, [[0, 32000], [56000, 96000]])
    assert tl.materialize() == new
    cut_tl = wf.Timeline(samples).remove_interval(32000, 56000)
    assert cut_tl.segments == [[0, 32000], [56000, 96000]]
    assert r["naive"]["silence_gap_samples"] == 24000
    assert r["naive"]["tail_shifted"] is False


# ---------------------------------------------------------------------------
# 4. 撤销按操作栈
# ---------------------------------------------------------------------------

def test_undo_stack_three_undos_stop_after_first_edit():
    r = wf.wav_undo_stack(1)
    f = r["fixed"]
    assert f["forward_length_chain"] == [96000, 88000, 80000, 72000, 64000]
    assert f["after_three_undo_length_chain"] == [72000, 80000, 88000]
    assert f["after_three_undos_equals"] == "state_after_op1"
    assert f["redo_length_chain"] == [88000, 80000, 72000, 64000]
    assert r["naive"]["after_three_undos_length"] == 96000
    assert r["naive"]["jumped_to_before_first_edit"] is True


def test_edit_stack_lifo_inverse_direct():
    samples = wf.canonical_samples()
    doc = wf.WaveformDocument(list(samples))
    stack = wf.EditStack(doc)
    h0 = doc.hash()
    stack.cut(16000, 24000, "op1")
    h1 = doc.hash()
    assert doc.n_samples == 88000 and h1 != h0
    stack.cut(40000, 48000, "op2")
    assert doc.n_samples == 80000
    assert stack.undo().label == "op2"
    assert doc.hash() == h1 and doc.n_samples == 88000
    assert stack.undo().label == "op1"
    assert doc.hash() == h0 and doc.n_samples == 96000
    assert stack.redo().label == "op1"
    assert doc.hash() == h1
    # 新编辑清空 redo
    stack.cut(0, 800, "new")
    assert not stack.can_redo


# ---------------------------------------------------------------------------
# 5. 导出按精确边界
# ---------------------------------------------------------------------------

def test_exact_export_wav_roundtrip():
    r = wf.wav_exact_export(1)
    exp = r["fixed"]["export"]
    assert exp["frame_count"] == 32000
    assert exp["duration_seconds"] == 4.0
    assert exp["extra_outside_samples"] == 0
    header = r["fixed"]["wav_header"]
    assert header == {"channels": 1, "sampwidth": 2, "framerate": 8000,
                       "nframes": 32000}
    samples = wf.canonical_samples()
    sel = wf.Selection(16000, 48000, SR)
    result = wf.export_selection(samples, sel)
    sr_back, decoded = wf.decode_wav(result.wav_bytes)
    assert sr_back == SR and decoded == samples[16000:48000]
    assert result.wav_bytes == wf.export_selection(samples, sel).wav_bytes
    naive = r["naive"]
    assert naive["extra_outside_samples"] == 4000
    assert naive["extra_outside_seconds"] == 0.5
    assert naive["frame_count"] == 36000


# ---------------------------------------------------------------------------
# 6. 播放按光标同步
# ---------------------------------------------------------------------------

def test_cursor_sync_single_clock_lockstep():
    r = wf.wav_cursor_sync(1)
    f = r["fixed"]
    assert f["full_view_cursor_chain"]["samples"] == [24000, 25600, 27200, 28800,
                                                     30400, 32000]
    assert f["full_view_cursor_chain"]["px"] == [300.0, 320.0, 340.0, 360.0,
                                                  380.0, 400.0]
    assert f["selection_playback"]["output_matches_range"] is True
    assert f["selection_playback"]["samples_played"] == 32000
    assert f["zoom_cursor_px"] == {"at_4_seconds": 400.0, "at_5_seconds": 800.0}
    assert r["naive"]["cursor_playhead_gap_samples"] == 16000
    assert r["naive"]["reproduces_desync"] is True


def test_playback_engine_pause_resume_contiguous():
    p = wf.PlaybackEngine(wf.canonical_samples(), SR)
    p.seek(24000)
    p.play()
    p.advance_seconds(0.5)
    p.pause()
    assert p.cursor_sample == 28000
    assert p.advance_seconds(1.0) == 0  # 暂停不消费
    p.play()  # 恢复
    p.advance_seconds(0.5)
    assert p.cursor_sample == 32000
    assert p.output == list(wf.canonical_samples()[24000:32000])


# ---------------------------------------------------------------------------
# 生命周期入口
# ---------------------------------------------------------------------------

def test_load_rejects_bad_rate_and_loads_canonical():
    assert wf.load_waveform(1)["ok"] is True
    bad = wf.load_waveform({"sample_rate": 0})
    assert bad["ok"] is False
    rules = {i["rule"] for i in bad["issues"]}
    assert "sample-rate-invalid" in rules
    loaded = wf.load_waveform({"signal": "silence", "duration": 1.0})
    assert loaded["ok"] is True and loaded["n_samples"] == 8000


def test_validate_canonical_clean_and_bad_flags():
    assert wf.validate_waveform(1)["issues"] == []
    bad = wf.validate_waveform({
        "sample_rate": 0,
        "selection": {"start_sample": 90000, "end_sample": 100000},
        "view": {"start_time": -1, "end_time": 20},
    })
    rules = set(bad["issue_rules"])
    assert {"sample-rate-invalid", "selection-out-of-bounds",
            "view-window-invalid"} <= rules


def test_render_plan_and_svg():
    r = wf.render_waveform(1)
    assert r["bar_count"] == 240 and len(r["bars"]) == 240
    overlay = r["plan"]["selection_overlay"]
    assert (overlay["x0"], overlay["x1"]) == (200.0, 600.0)
    assert r["plan"]["cursor"]["x"] == 300.0
    assert 'id="selection-overlay"' in r["svg"]
    assert 'id="cursor-line"' in r["svg"]
    assert r["svg"].startswith("<svg") and r["svg"].rstrip().endswith("</svg>")
    r2 = wf.render_waveform(1)
    assert r2["svg_sha256"] == r["svg_sha256"]


def test_build_metrics_audit_fallback_determinism():
    b = wf.build_waveform(1)
    assert b["ok"] is True and len(b["components"]) == 6
    assert b["project"]["zoom_ruler_tick_count"] == 7
    assert b["verification"]["all_checks_met"] is True

    m = wf.metrics_waveform(1)
    assert m["all_six_met"] is True
    assert all(m["six_fixes_met"].values())

    clean = wf.audit_waveform(1)
    assert clean["ok"] is True and clean["findings"] == []
    legacy = wf.audit_waveform(dict(wf.LEGACY_MODES))
    assert legacy["ok"] is False and legacy["finding_count"] == 6

    fb = wf.fallback_waveform(1)
    assert fb["degraded"] is True
    assert fb["selection"]["end_sample"] == N
    assert fb["all_probes_recovered"] is True

    d = wf.determinism_waveform(1)
    assert d["identical"] is True and d["runs"] == 3
    assert len(set(d["signatures"])) == 1


def test_replay_frame_chain_and_checks():
    r = wf.replay_waveform(1)
    assert r["all_requirements_met"] is True
    assert r["frame_count"] >= 14
    undo_frames = {f["event"]: f["state"]["after_length"]
                   for f in r["frames"]
                   if f["event"] in ("undo_1", "undo_2", "undo_3")}
    assert undo_frames == {"undo_1": 72000, "undo_2": 80000, "undo_3": 88000}
    assert all(f["ok"] for f in r["frames"])
    assert r["checks"]["undo_three_stepwise_chain"] is True
    assert r["checks"]["export_exact_boundaries"] is True


def test_internal_check_and_cli():
    report = wf.internal_check()
    assert report["ok"] is True
    assert report["check_count"] == 47 and report["passed_count"] == 47
    assert report["all_entries_ok"] is True and report["junk_tolerance_ok"] is True

    proc = subprocess.run(
        [sys.executable, str(ROOT / "web" / "waveform.py"), "check"],
        capture_output=True, text=True, cwd=str(ROOT), timeout=180)
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout)
    assert out["ok"] is True
    assert out["passed_count"] == 47
