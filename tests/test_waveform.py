import pytest
import web.waveform as mod

CASES = [
    ("wav_sample_select", (1,)),
    ("wav_zoom_ruler", (1,)),
    ("wav_timeline_splice", (1,)),
    ("wav_undo_stack", (1,)),
    ("wav_exact_export", (1,)),
    ("wav_cursor_sync", (1,)),
    ("load_waveform", (1,)),
    ("build_waveform", (1,)),
    ("render_waveform", (1,)),
    ("validate_waveform", (1,)),
    ("metrics_waveform", (1,)),
    ("audit_waveform", (1,)),
    ("fallback_waveform", (1,)),
    ("determinism_waveform", (1,)),
    ("replay_waveform", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
