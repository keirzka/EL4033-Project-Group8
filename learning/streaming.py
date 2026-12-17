"""STUBS (owner: R4). Streaming inference wrappers for 1D-CNN and LSTM.
update() must keep a W=30 step buffer of [ax,ay,az,p,q,r,u1..u4], standardize with training statistics,
run the network, and return (pred_class, score, info). Confirmation (M-of-N) is done by eval/alarm_logic.py,
so return the RAW per-step class here."""


class CNN1DDetector:
    name = "cnn1d"

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("R4: implement learning/streaming.py (CNN1DDetector)")


class LSTMDetector:
    name = "lstm"

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("R4: implement learning/streaming.py (LSTMDetector)")
