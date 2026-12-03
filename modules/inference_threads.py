"""Apply the requested CPU thread count after YOLO initializes each predictor."""
_requested_threads = None


def configure_cpu_threads(count):
    import torch

    global _requested_threads
    torch.set_num_threads(count)
    _requested_threads = count


def preserve_cpu_threads(model):
    if _requested_threads is None:
        return
    import torch

    def restore(predictor):
        if predictor.device.type == "cpu" and torch.get_num_threads() != _requested_threads:
            torch.set_num_threads(_requested_threads)

    model.add_callback("on_predict_start", restore)
