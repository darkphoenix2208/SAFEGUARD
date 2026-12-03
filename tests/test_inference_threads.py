from types import SimpleNamespace

from modules import inference_threads


def test_yolo_callback_restores_requested_cpu_threads(monkeypatch):
    import sys

    requested = []
    fake = SimpleNamespace(set_num_threads=requested.append, get_num_threads=lambda: 8)
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(inference_threads, "_requested_threads", None)
    callbacks = {}
    model = SimpleNamespace(add_callback=callbacks.__setitem__)
    inference_threads.configure_cpu_threads(2)
    inference_threads.preserve_cpu_threads(model)
    callbacks["on_predict_start"](SimpleNamespace(device=SimpleNamespace(type="cpu")))
    assert requested == [2, 2]
