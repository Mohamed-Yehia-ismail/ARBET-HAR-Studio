import sys
import os
import numpy as np
import cv2
import pandas as pd
import keras
from keras import layers
from keras.applications.densenet import DenseNet121
from keras.applications import InceptionV3
import keras.applications.inception_v3 as inception_v3_module

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QLabel, QTextEdit, QProgressBar,
    QComboBox, QFrame, QSplitter, QGroupBox, QGridLayout, QSlider
)
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtCore import QUrl, Qt, QThread, Signal, QTimer

# ====================== Constants ======================
MAX_SEQ_LENGTH     = 20
IMG_SIZE_TRANS     = 128
IMG_SIZE_RNN       = 224
NUM_FEATURES_TRANS = 1024
NUM_FEATURES_RNN   = 2048
TS_IMG_ROWS        = 80
TS_IMG_COLS        = 60
TS_DEPTH           = 30

UCF10_CLASSES = [
    "CricketShot", "PlayingCello", "Punch", "ShavingBeard", "TennisSwing",
    "Basketball",  "Biking",       "Diving", "HorseRiding", "WalkingWithDog"
]
KTH_CLASSES = ["boxing", "handclapping", "handwaving", "jogging", "running", "walking"]

# ====================== VALID COMBINATIONS ======================
# Only these 4 combinations are allowed. Everything else disables the button.
VALID_COMBOS = {
    # (dataset_key, feature_key, model_key)
    ("UCF101", "DenseNet121",          "Transformer (DenseNet121)" ): "transformer",
    ("UCF101", "InceptionV3",          "CNN-GRU  (InceptionV3)"   ): "gru",
    ("UCF101", "InceptionV3",          "CNN-LSTM (InceptionV3)"   ): "lstm",
    ("KTH",    "Optical Flow (3DCNN)", "Two-Stream 3D CNN (KTH)"  ): "twostream",
}

# ====================== Custom Layers ======================
class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.position_embeddings = layers.Embedding(
            input_dim=sequence_length, output_dim=output_dim
        )
    def call(self, inputs):
        length    = keras.ops.shape(inputs)[1]
        positions = keras.ops.arange(start=0, stop=length, step=1)
        return inputs + self.position_embeddings(positions)

class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.attention   = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim, dropout=0.3
        )
        self.dense_proj  = keras.Sequential([
            layers.Dense(dense_dim, activation=keras.activations.gelu),
            layers.Dense(embed_dim)
        ])
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()
    def call(self, inputs, mask=None):
        attn       = self.attention(inputs, inputs, attention_mask=mask)
        proj_input = self.layernorm_1(inputs + attn)
        return self.layernorm_2(proj_input + self.dense_proj(proj_input))

# ====================== Load Models ======================
print("Loading models...")

try:
    transformer_model = keras.models.load_model(
        "action_model.h5",
        custom_objects={
            "PositionalEmbedding": PositionalEmbedding,
            "TransformerEncoder":  TransformerEncoder
        }
    )
    print("  OK: action_model.h5")
except Exception:
    transformer_model = None
    print("  MISSING: action_model.h5")

try:
    gru_model = keras.models.load_model("action_model_gru.h5")
    print("  OK: action_model_gru.h5")
except Exception:
    gru_model = None
    print("  MISSING: action_model_gru.h5")

try:
    lstm_model = keras.models.load_model("action_model_lstm.h5")
    print("  OK: action_model_lstm.h5")
except Exception:
    lstm_model = None
    print("  MISSING: action_model_lstm.h5")

try:
    twostream_model = keras.models.load_model("action_model_twostream.h5")
    print("  OK: action_model_twostream.h5")
except Exception:
    twostream_model = None
    print("  MISSING: action_model_twostream.h5")

# ====================== Feature Extractors ======================
densenet_extractor = DenseNet121(
    weights="imagenet", include_top=False,
    pooling="avg", input_shape=(IMG_SIZE_TRANS, IMG_SIZE_TRANS, 3)
)

def build_inception_extractor():
    base   = InceptionV3(
        weights="imagenet", include_top=False,
        pooling="avg", input_shape=(IMG_SIZE_RNN, IMG_SIZE_RNN, 3)
    )
    inputs = keras.Input((IMG_SIZE_RNN, IMG_SIZE_RNN, 3))
    return keras.Model(
        inputs,
        base(inception_v3_module.preprocess_input(inputs)),
        name="inception_extractor"
    )

inception_extractor = build_inception_extractor()

# ====================== Label Processor (UCF101) ======================
try:
    train_df        = pd.read_csv("train.csv")
    label_processor = keras.layers.StringLookup(
        num_oov_indices=0,
        vocabulary=np.unique(train_df["tag"]),
        mask_token=None
    )
    ucf_vocab = label_processor.get_vocabulary()
except Exception:
    ucf_vocab = UCF10_CLASSES

# ====================== Analysis Thread ======================
class AnalysisThread(QThread):
    finished = Signal(str)

    def __init__(self, frames, run_mode):
        super().__init__()
        self.frames    = frames
        self.run_mode  = run_mode  # one of: transformer, gru, lstm, twostream

    def run(self):
        try:
            if self.run_mode == "transformer":
                result = self._run_transformer()
            elif self.run_mode == "gru":
                result = self._run_rnn(gru_model, "GRU")
            elif self.run_mode == "lstm":
                result = self._run_rnn(lstm_model, "LSTM")
            elif self.run_mode == "twostream":
                result = self._run_twostream()
            else:
                result = "Unknown model mode."
            self.finished.emit(result)
        except Exception as e:
            self.finished.emit(f"Error: {str(e)}")

    def _run_transformer(self):
        if transformer_model is None:
            return "Transformer model not found.\nRun: python train_model.py"
        frames = self.frames["transformer"]
        if len(frames) < MAX_SEQ_LENGTH:
            pad    = np.zeros((MAX_SEQ_LENGTH - len(frames), IMG_SIZE_TRANS, IMG_SIZE_TRANS, 3))
            frames = np.concatenate([frames, pad])
        frames = frames[:MAX_SEQ_LENGTH]
        feat   = np.zeros((1, MAX_SEQ_LENGTH, NUM_FEATURES_TRANS), dtype=np.float32)
        for j in range(MAX_SEQ_LENGTH):
            if np.mean(frames[j]) > 0:
                feat[0, j] = densenet_extractor.predict(frames[j][None, ...], verbose=0)
        probs = transformer_model.predict(feat, verbose=0)[0]
        return self._fmt("Transformer + DenseNet121 (UCF101 10-class)", probs, ucf_vocab)

    def _run_rnn(self, model, name):
        if model is None:
            return f"Model not found.\nRun the {name} training script."
        frames = self.frames["rnn"]
        if len(frames) < MAX_SEQ_LENGTH:
            pad    = np.zeros((MAX_SEQ_LENGTH - len(frames), IMG_SIZE_RNN, IMG_SIZE_RNN, 3))
            frames = np.concatenate([frames, pad])
        frames = frames[:MAX_SEQ_LENGTH]
        feat   = np.zeros((1, MAX_SEQ_LENGTH, NUM_FEATURES_RNN), dtype=np.float32)
        mask   = np.zeros((1, MAX_SEQ_LENGTH), dtype=bool)
        for j in range(MAX_SEQ_LENGTH):
            if np.mean(frames[j]) > 0:
                feat[0, j] = inception_extractor.predict(frames[j][None, ...], verbose=0)
                mask[0, j] = True
        probs = model.predict([feat, mask], verbose=0)[0]
        return self._fmt(f"CNN-{name} + InceptionV3 (UCF101 10-class)", probs, ucf_vocab)

    def _run_twostream(self):
        if twostream_model is None:
            return "Two-Stream model not found.\nRun: python Train\\ model\\ twostream.py"
        sp = self.frames["twostream_spatial"]
        fl = self.frames["twostream_flow"]

        def pad_arr(arr, d):
            z = np.zeros_like(arr[0])
            while len(arr) < d:
                arr = np.concatenate([arr, z[np.newaxis]])
            return arr[:d]

        sp = pad_arr(sp, TS_DEPTH)
        fl = pad_arr(fl, TS_DEPTH)
        s  = np.stack([sp[k] for k in range(TS_DEPTH)], axis=-1)[np.newaxis, ..., np.newaxis]
        f  = np.stack([fl[k] for k in range(TS_DEPTH)], axis=-1)[np.newaxis, ..., np.newaxis]
        probs = twostream_model.predict([s, f], verbose=0)[0]
        return self._fmt("Two-Stream 3D CNN (KTH 6-class)", probs, KTH_CLASSES)

    def _fmt(self, label, probs, vocab):
        idx  = np.argmax(probs)
        conf = probs[idx] * 100
        top3 = np.argsort(probs)[::-1][:3]
        det  = "\n".join([
            f"  {i+1}. {vocab[top3[i]]}: {probs[top3[i]]*100:.1f}%"
            for i in range(min(3, len(top3)))
        ])
        return (
            f"Model     : {label}\n{'─'*46}\n"
            f"Prediction: {vocab[idx]}\n"
            f"Confidence: {conf:.1f}%\n"
            f"{'─'*46}\nTop 3:\n{det}"
        )

# ====================== Main Window ======================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HAR Studio -- Human Action Recognition")
        self.resize(1300, 840)
        self.video_path = None
        self.frames     = None
        self.thread     = None
        self._apply_stylesheet()
        self._build_ui()
        self._timer = QTimer()
        self._timer.timeout.connect(self._update_live_info)
        self._timer.start(500)

    def _apply_stylesheet(self):
        self.setStyleSheet("""
            QMainWindow, QWidget  { background-color:#0b0f1a; color:#c8d8f0; }
            QGroupBox {
                border:1px solid #1e3050; border-radius:8px; margin-top:10px;
                font-size:11px; font-weight:bold; color:#4a7090; padding:6px;
            }
            QGroupBox::title { subcontrol-origin:margin; left:10px; }
            QLabel            { color:#c8d8f0; font-size:12px; }
            QLabel#title_lbl  { color:#00d4ff; font-size:18px; font-weight:bold; letter-spacing:3px; }
            QLabel#sub_lbl    { color:#4a7090; font-size:11px; letter-spacing:1px; }
            QLabel#info_val   { color:#00d4ff; font-size:12px; font-family:'Courier New'; }
            QLabel#hint_lbl   { color:#ffaa00; font-size:10px; }
            QLabel#ok_lbl     { color:#00cc66; font-size:11px; }
            QLabel#bad_lbl    { color:#cc4444; font-size:11px; }
            QComboBox {
                background:#0f1e30; color:#00d4ff; border:1px solid #00d4ff;
                border-radius:6px; padding:7px 12px; font-size:13px; font-weight:bold;
            }
            QComboBox::drop-down { border:none; width:24px; }
            QComboBox QAbstractItemView {
                background:#0f1e30; color:#00d4ff;
                selection-background-color:#003344; border:1px solid #00d4ff;
            }
            QPushButton {
                background:#0f1e30; color:#c8d8f0; border:1px solid #1e3050;
                border-radius:8px; padding:9px 16px; font-size:13px;
            }
            QPushButton:hover   { background:#162840; border-color:#00d4ff; color:#00d4ff; }
            QPushButton:disabled{ color:#304050; border-color:#1e2830; background:#080e18; }
            QPushButton#analyze_btn {
                background:#003d5c; color:#00d4ff; border:2px solid #00d4ff;
                font-weight:bold; font-size:14px; padding:12px 20px;
            }
            QPushButton#analyze_btn:hover    { background:#005580; }
            QPushButton#analyze_btn:disabled {
                background:#050d18; color:#253545; border-color:#152030;
            }
            QTextEdit {
                background:#050d18; color:#00ffaa; border:1px solid #0a2030;
                border-radius:8px; padding:10px; font-family:'Courier New'; font-size:13px;
            }
            QProgressBar {
                background:#0a1520; border-radius:5px; border:1px solid #152030;
                height:6px; color:transparent;
            }
            QProgressBar::chunk { background:#00d4ff; border-radius:5px; }
            QFrame#divider      { background:#0f2030; max-height:1px; }
            QSplitter::handle   { background:#0f2030; }
            QSlider::groove:horizontal { background:#0f2030; height:4px; border-radius:2px; }
            QSlider::handle:horizontal {
                background:#00d4ff; width:12px; height:12px;
                margin:-4px 0; border-radius:6px;
            }
            QSlider::sub-page:horizontal { background:#00d4ff; border-radius:2px; }
        """)

    def _build_ui(self):
        root  = QWidget()
        r_lay = QVBoxLayout(root)
        r_lay.setContentsMargins(0, 0, 0, 0); r_lay.setSpacing(0)
        self.setCentralWidget(root)

        r_lay.addWidget(self._make_topbar())
        div = QFrame(); div.setObjectName("divider"); div.setFrameShape(QFrame.HLine)
        r_lay.addWidget(div)

        spl = QSplitter(Qt.Horizontal); spl.setHandleWidth(2)
        spl.addWidget(self._make_sidebar())
        spl.addWidget(self._make_center())
        spl.addWidget(self._make_right_panel())
        spl.setSizes([240, 690, 370])
        r_lay.addWidget(spl, 1)
        r_lay.addWidget(self._make_statusbar())

    # ── Top Bar ──────────────────────────────────────────────
    def _make_topbar(self):
        w = QWidget(); w.setFixedHeight(54)
        w.setStyleSheet("background:#060d18;")
        lay = QHBoxLayout(w); lay.setContentsMargins(18, 0, 18, 0)
        lbl = QLabel("HAR STUDIO"); lbl.setObjectName("title_lbl")
        sub = QLabel("HUMAN ACTION RECOGNITION"); sub.setObjectName("sub_lbl")
        lay.addWidget(lbl); lay.addWidget(sub); lay.addStretch()
        ok = QLabel("● SYSTEM READY")
        ok.setStyleSheet("color:#00cc66; font-size:12px; font-weight:bold;")
        lay.addWidget(ok)
        return w

    # ── Sidebar ──────────────────────────────────────────────
    def _make_sidebar(self):
        w = QWidget(); w.setFixedWidth(240)
        w.setStyleSheet("background:#080e1a; border-right:1px solid #0f2030;")
        lay = QVBoxLayout(w); lay.setContentsMargins(10, 14, 10, 14); lay.setSpacing(8)

        # 01 Dataset
        g1 = QGroupBox("01  DATASET"); v1 = QVBoxLayout(g1)
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItems(["UCF101 (10 classes)", "KTH (6 classes)"])
        self.dataset_combo.currentTextChanged.connect(self._on_dataset_changed)
        v1.addWidget(self.dataset_combo)
        lay.addWidget(g1)

        # 02 Feature Extraction
        g2 = QGroupBox("02  FEATURE EXTRACTION"); v2 = QVBoxLayout(g2)
        self.feature_combo = QComboBox()
        self.feature_combo.addItems([
            "DenseNet121",
            "InceptionV3",
            "Optical Flow (3DCNN)",
            "I3D (Coming Soon)"
        ])
        self.feature_combo.currentTextChanged.connect(self._on_combo_changed)
        v2.addWidget(self.feature_combo)
        lay.addWidget(g2)

        # 03 AI Model
        g3 = QGroupBox("03  AI MODEL"); v3 = QVBoxLayout(g3)
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "Transformer (DenseNet121)",
            "CNN-GRU  (InceptionV3)",
            "CNN-LSTM (InceptionV3)",
            "Two-Stream 3D CNN (KTH)",
            "TimeSformer (Coming Soon)"
        ])
        self.model_combo.currentTextChanged.connect(self._on_combo_changed)
        v3.addWidget(self.model_combo)
        lay.addWidget(g3)

        # Status label
        self.combo_status = QLabel("")
        self.combo_status.setWordWrap(True)
        self.combo_status.setObjectName("hint_lbl")
        lay.addWidget(self.combo_status)

        # Model file status
        self.model_file_lbl = QLabel("")
        self.model_file_lbl.setWordWrap(True)
        lay.addWidget(self.model_file_lbl)

        # Valid combos hint
        hint_grp = QGroupBox("VALID COMBINATIONS")
        hint_lay = QVBoxLayout(hint_grp)
        hint_lay.setSpacing(2)
        combos = [
            "UCF101 + DenseNet121\n  → Transformer",
            "UCF101 + InceptionV3\n  → CNN-GRU",
            "UCF101 + InceptionV3\n  → CNN-LSTM",
            "KTH + Optical Flow\n  → Two-Stream 3D CNN",
        ]
        for c in combos:
            lbl = QLabel("✓  " + c)
            lbl.setStyleSheet("color:#4a8060; font-size:10px;")
            lbl.setWordWrap(True)
            hint_lay.addWidget(lbl)
        lay.addWidget(hint_grp)

        lay.addStretch()
        return w

    # ── Center ───────────────────────────────────────────────
    def _make_center(self):
        w = QWidget()
        lay = QVBoxLayout(w); lay.setContentsMargins(10, 10, 10, 10); lay.setSpacing(8)

        hdr = QLabel("VIDEO ANALYSIS DASHBOARD")
        hdr.setStyleSheet("color:#4a7090; font-size:11px; font-weight:bold; letter-spacing:2px;")
        lay.addWidget(hdr)

        vr = QHBoxLayout(); vr.setSpacing(8)
        ig = QGroupBox("INPUT STREAM"); il = QVBoxLayout(ig)
        self.video_widget = QVideoWidget()
        self.video_widget.setMinimumHeight(300)
        self.video_widget.setStyleSheet("background:#030810; border-radius:6px;")
        il.addWidget(self.video_widget); vr.addWidget(ig, 1)

        og = QGroupBox("OUTPUT / PREDICTION"); ol = QVBoxLayout(og)
        self.output_result = QTextEdit()
        self.output_result.setReadOnly(True); self.output_result.setMinimumHeight(300)
        self.output_result.setPlaceholderText("Prediction results will appear here after analysis...")
        ol.addWidget(self.output_result); vr.addWidget(og, 1)
        lay.addLayout(vr)

        self.player = QMediaPlayer()
        self.player.setVideoOutput(self.video_widget)
        self.player.positionChanged.connect(self._on_pos_changed)

        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self.load_btn    = QPushButton("Open Video")
        self.play_btn    = QPushButton("Play")
        self.pause_btn   = QPushButton("Pause")
        self.stop_btn    = QPushButton("Stop")
        self.bwd_btn     = QPushButton("<<")
        self.fwd_btn     = QPushButton(">>")
        self.analyze_btn = QPushButton("ANALYZE HUMAN ACTION")
        self.analyze_btn.setObjectName("analyze_btn")
        self.analyze_btn.setEnabled(False)

        for b in [self.load_btn, self.play_btn, self.pause_btn,
                  self.stop_btn, self.bwd_btn, self.fwd_btn]:
            ctrl.addWidget(b)
        ctrl.addStretch(); ctrl.addWidget(self.analyze_btn)
        lay.addLayout(ctrl)

        self.scrub = QSlider(Qt.Horizontal)
        self.scrub.setRange(0, 1000)
        self.scrub.sliderMoved.connect(self._on_scrub)
        lay.addWidget(self.scrub)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0); self.progress.setVisible(False)
        lay.addWidget(self.progress)

        self.load_btn.clicked.connect(self.load_video)
        self.play_btn.clicked.connect(self.player.play)
        self.pause_btn.clicked.connect(self.player.pause)
        self.stop_btn.clicked.connect(self.player.stop)
        self.fwd_btn.clicked.connect(
            lambda: self.player.setPosition(self.player.position() + 5000))
        self.bwd_btn.clicked.connect(
            lambda: self.player.setPosition(max(0, self.player.position() - 5000)))
        self.analyze_btn.clicked.connect(self.start_analysis)

        # Safe to call now — analyze_btn exists
        self._on_combo_changed()
        return w

    # ── Right Panel ──────────────────────────────────────────
    def _make_right_panel(self):
        w = QWidget(); w.setFixedWidth(370)
        w.setStyleSheet("background:#080e1a; border-left:1px solid #0f2030;")
        lay = QVBoxLayout(w); lay.setContentsMargins(10, 14, 10, 14); lay.setSpacing(10)

        mg = QGroupBox("VIDEO METADATA"); ml = QGridLayout(mg); ml.setSpacing(6)
        fields = ["Codec","Width","Height","Frame Rate","Frame Count",
                  "Duration","File Size","Current Frame","Current Time"]
        self._meta = {}
        for i, f in enumerate(fields):
            lk = QLabel(f + " :"); lk.setStyleSheet("color:#4a7090; font-size:11px;")
            lv = QLabel("--"); lv.setObjectName("info_val")
            ml.addWidget(lk, i, 0); ml.addWidget(lv, i, 1)
            self._meta[f] = lv
        lay.addWidget(mg)

        ig = QGroupBox("INFERENCE CONFIG"); il = QVBoxLayout(ig)
        il.addWidget(QLabel("Clip Length (Frames)"))
        self.clip_slider = QSlider(Qt.Horizontal)
        self.clip_slider.setRange(5, 50); self.clip_slider.setValue(20)
        self.clip_lbl = QLabel("20"); self.clip_lbl.setObjectName("info_val")
        self.clip_slider.valueChanged.connect(lambda v: self.clip_lbl.setText(str(v)))
        cr = QHBoxLayout(); cr.addWidget(self.clip_slider); cr.addWidget(self.clip_lbl)
        il.addLayout(cr); lay.addWidget(ig)

        mg2 = QGroupBox("MODEL METRICS"); ml2 = QGridLayout(mg2); ml2.setSpacing(6)
        self._metrics = {}
        for i, k in enumerate(["TOP-1 ACC", "TOP-3 ACC", "DATASET", "CLASSES"]):
            lk = QLabel(k); lk.setStyleSheet("color:#4a7090; font-size:11px;")
            lv = QLabel("--"); lv.setObjectName("info_val")
            ml2.addWidget(lk, i, 0); ml2.addWidget(lv, i, 1)
            self._metrics[k] = lv
        lay.addWidget(mg2)

        lg = QGroupBox("SYSTEM LOG"); ll = QVBoxLayout(lg)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True); self.log_text.setMaximumHeight(180)
        self.log_text.setStyleSheet(
            "background:#030810; color:#00cc66; font-size:11px; font-family:'Courier New';"
        )
        ll.addWidget(self.log_text); lay.addWidget(lg)
        lay.addStretch()

        self._log("HAR Studio initialized")
        self._log("Waiting for video input...")
        return w

    # ── Status Bar ───────────────────────────────────────────
    def _make_statusbar(self):
        w = QWidget(); w.setFixedHeight(32)
        w.setStyleSheet("background:#050b14; border-top:1px solid #0f2030;")
        lay = QHBoxLayout(w); lay.setContentsMargins(16, 0, 16, 0)
        self.status_lbl = QLabel("Ready")
        self.status_lbl.setStyleSheet(
            "background:#0a1828; border:1px solid #1e3050; border-radius:6px;"
            "padding:4px 10px; font-size:11px; color:#607090;"
        )
        lay.addWidget(self.status_lbl); lay.addStretch()
        n = sum(x is not None for x in
                [transformer_model, gru_model, lstm_model, twostream_model])
        lay.addWidget(QLabel(f"Models Ready: {n}/4  |  UCF101 (10-class) + KTH (6-class)"))
        return w

    # ── Helpers ──────────────────────────────────────────────
    def _log(self, msg):
        if hasattr(self, "log_text"):
            self.log_text.append(f"[--]  {msg}")

    def _get_combo_key(self):
        """Return the dataset short key for lookup."""
        ds = self.dataset_combo.currentText()
        if "UCF101" in ds:
            ds_key = "UCF101"
        else:
            ds_key = "KTH"
        feat_key  = self.feature_combo.currentText()
        model_key = self.model_combo.currentText()
        return ds_key, feat_key, model_key

    def _on_dataset_changed(self, text):
        self._log(f"Dataset: {text}")
        # Auto-suggest correct feature + model when dataset changes
        if "UCF101" in text:
            self.feature_combo.setCurrentText("DenseNet121")
            self.model_combo.setCurrentText("Transformer (DenseNet121)")
        else:
            self.feature_combo.setCurrentText("Optical Flow (3DCNN)")
            self.model_combo.setCurrentText("Two-Stream 3D CNN (KTH)")
        self._on_combo_changed()

    def _on_combo_changed(self, _=None):
        if not hasattr(self, "analyze_btn"):
            return

        ds_key, feat_key, model_key = self._get_combo_key()

        # Coming soon
        if "Coming Soon" in feat_key or "Coming Soon" in model_key:
            self.combo_status.setText("Coming soon — not yet implemented.")
            self.combo_status.setObjectName("hint_lbl")
            self.model_file_lbl.setText("")
            self.analyze_btn.setEnabled(False)
            return

        # Check if combination is valid
        run_mode = VALID_COMBOS.get((ds_key, feat_key, model_key), None)

        if run_mode is None:
            # Invalid combination
            self.combo_status.setText(
                "Invalid combination.\nSee VALID COMBINATIONS below."
            )
            self.combo_status.setStyleSheet("color:#cc4444; font-size:10px;")
            self.model_file_lbl.setText("")
            self.analyze_btn.setEnabled(False)
            self._log(f"Invalid combo: {ds_key} + {feat_key} + {model_key}")
            return

        # Valid combination — check if model file is loaded
        model_obj = {
            "transformer": transformer_model,
            "gru":         gru_model,
            "lstm":        lstm_model,
            "twostream":   twostream_model,
        }.get(run_mode)

        model_file = {
            "transformer": "action_model.h5",
            "gru":         "action_model_gru.h5",
            "lstm":        "action_model_lstm.h5",
            "twostream":   "action_model_twostream.h5",
        }.get(run_mode)

        self.combo_status.setText("Valid combination.")
        self.combo_status.setStyleSheet("color:#00cc66; font-size:10px;")

        if model_obj is not None:
            self.model_file_lbl.setText(f"● Model Ready: {model_file}")
            self.model_file_lbl.setStyleSheet("color:#00cc66; font-size:11px;")
            self.analyze_btn.setEnabled(self.frames is not None)
        else:
            self.model_file_lbl.setText(f"● Not Trained: {model_file}")
            self.model_file_lbl.setStyleSheet("color:#cc4444; font-size:11px;")
            self.analyze_btn.setEnabled(False)

        self._log(f"Combo: {ds_key} + {feat_key} + {model_key} [{run_mode}]")

    def _on_pos_changed(self, pos):
        dur = self.player.duration()
        if dur > 0:
            self.scrub.blockSignals(True)
            self.scrub.setValue(int(pos / dur * 1000))
            self.scrub.blockSignals(False)

    def _on_scrub(self, val):
        dur = self.player.duration()
        if dur > 0:
            self.player.setPosition(int(val / 1000 * dur))

    def _update_live_info(self):
        if not self.video_path or self.player.duration() <= 0:
            return
        pos = self.player.position()
        try:
            fps = float(self._meta["Frame Rate"].text().replace(" fps", "") or 0)
        except Exception:
            fps = 0
        if fps > 0:
            self._meta["Current Frame"].setText(str(int(pos / 1000 * fps)))
        s = pos // 1000
        self._meta["Current Time"].setText(
            f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"
        )

    # ── Load Video ───────────────────────────────────────────
    def load_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", "", "Video (*.mp4 *.avi *.mov *.mkv)"
        )
        if not path:
            return
        self.video_path = path
        self.player.setSource(QUrl.fromLocalFile(path))
        self.output_result.setText("Loading frames for all models...")
        QApplication.processEvents()
        self._fill_metadata(path)
        self.frames = self._load_all_frames(path)
        self.output_result.setText(
            "Video loaded.\n"
            "Select a valid Dataset + Feature + Model combination,\n"
            "then click ANALYZE HUMAN ACTION."
        )
        self.status_lbl.setText("Video ready")
        self._log(f"Loaded: {os.path.basename(path)}")
        self._on_combo_changed()

    def _fill_metadata(self, path):
        cap = cv2.VideoCapture(path)
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = cnt / fps if fps > 0 else 0
        sz  = os.path.getsize(path) / (1024 * 1024)
        cap.release()
        self._meta["Codec"].setText("H.264")
        self._meta["Width"].setText(f"{w} px")
        self._meta["Height"].setText(f"{h} px")
        self._meta["Frame Rate"].setText(f"{fps:.1f} fps")
        self._meta["Frame Count"].setText(str(cnt))
        self._meta["Duration"].setText(f"{dur:.1f} sec")
        self._meta["File Size"].setText(f"{sz:.1f} MB")
        self._meta["Current Frame"].setText("0")
        self._meta["Current Time"].setText("00:00:00")

    def _load_all_frames(self, path):
        trans, rnn, spatial, flow = [], [], [], []
        cap  = cv2.VideoCapture(path)
        prev = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Transformer
            ft = cv2.resize(frame, (IMG_SIZE_TRANS, IMG_SIZE_TRANS))
            ft = cv2.cvtColor(ft, cv2.COLOR_BGR2RGB) / 255.0
            trans.append(ft)
            # GRU / LSTM
            y, x = frame.shape[:2]; md = min(y, x)
            cr   = frame[(y-md)//2:(y-md)//2+md, (x-md)//2:(x-md)//2+md]
            fr   = cv2.resize(cr, (IMG_SIZE_RNN, IMG_SIZE_RNN))
            fr   = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32)
            rnn.append(fr)
            # Two-Stream spatial
            gray = cv2.resize(frame, (TS_IMG_COLS, TS_IMG_ROWS))
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY).astype(np.float32)
            spatial.append(gray)
            # Two-Stream optical flow
            if prev is not None:
                fl_raw   = cv2.calcOpticalFlowFarneback(
                    prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, _   = cv2.cartToPolar(fl_raw[..., 0], fl_raw[..., 1])
                flow.append(mag.astype(np.float32))
            else:
                flow.append(np.zeros((TS_IMG_ROWS, TS_IMG_COLS), dtype=np.float32))
            prev = gray
        cap.release()
        return {
            "transformer":       np.array(trans),
            "rnn":               np.array(rnn),
            "twostream_spatial": np.array(spatial),
            "twostream_flow":    np.array(flow),
        }

    # ── Analysis ─────────────────────────────────────────────
    def start_analysis(self):
        if self.frames is None:
            self.output_result.setText("Please load a video first.")
            return

        ds_key, feat_key, model_key = self._get_combo_key()
        run_mode = VALID_COMBOS.get((ds_key, feat_key, model_key))
        if run_mode is None:
            self.output_result.setText("Invalid combination selected.")
            return

        self.progress.setVisible(True)
        self.analyze_btn.setEnabled(False)
        self.output_result.setText(f"Analyzing with {model_key}...")
        self.status_lbl.setText("Analyzing...")
        self._log(f"Analysis: {model_key}")

        self.thread = AnalysisThread(self.frames, run_mode)
        self.thread.finished.connect(self.show_results)
        self.thread.start()

    def show_results(self, result):
        self.progress.setVisible(False)
        self.analyze_btn.setEnabled(True)
        self.output_result.setText(result)
        self.status_lbl.setText("Analysis complete")
        self._log("Analysis finished")

        for line in result.split("\n"):
            if "Confidence" in line:
                self._metrics["TOP-1 ACC"].setText(line.split(":")[-1].strip())

        ds_key = self._get_combo_key()[0]
        n_cls  = "10" if ds_key == "UCF101" else "6"
        self._metrics["DATASET"].setText(ds_key)
        self._metrics["CLASSES"].setText(n_cls)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())