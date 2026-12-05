import os

ALL_10_CLASSES = [
    "CricketShot", "PlayingCello", "Punch", "ShavingBeard", "TennisSwing",
    "Basketball",  "Biking",       "Diving", "HorseRiding", "WalkingWithDog"
]
KTH_CLASSES = ["boxing", "handclapping", "handwaving", "jogging", "running", "walking"]

print("=" * 60)
print("  HAR Studio -- Setup Check")
print("=" * 60)
print()

print("Checking UCF101 data files...\n")
ucf_files   = ["train.csv", "test.csv", "train_data.npy",
               "test_data.npy", "train_labels.npy", "test_labels.npy"]
ucf_missing = []
for f in ucf_files:
    ok = os.path.exists(f)
    print(f"  {'OK     ' if ok else 'MISSING'} {f}")
    if not ok:
        ucf_missing.append(f)
print()

print("Checking UCF101 class folders (10 classes)...\n")
missing_classes = []
for cls in ALL_10_CLASSES:
    ok = os.path.exists(os.path.join("train", cls)) and os.path.exists(os.path.join("test", cls))
    print(f"  {'OK     ' if ok else 'MISSING'} {cls}")
    if not ok:
        missing_classes.append(cls)
print()

print("Checking KTH dataset (6 classes)...\n")
kth_ok = os.path.exists("KTH") and all(os.path.exists(os.path.join("KTH", c)) for c in KTH_CLASSES)
print(f"  {'OK     ' if kth_ok else 'MISSING'} KTH/ folder with all 6 action subfolders")
print()

print("Checking trained models...\n")
models = {
    "action_model.h5":           "Model 1 -- Transformer + DenseNet121 (UCF101 10-class)",
    "action_model_gru.h5":       "Model 2 -- CNN-GRU    + InceptionV3  (UCF101 10-class)",
    "action_model_lstm.h5":      "Model 3 -- CNN-LSTM   + InceptionV3  (UCF101 10-class)",
    "action_model_twostream.h5": "Model 4 -- Two-Stream 3D CNN          (KTH)",
}
status = {}
for f, desc in models.items():
    ok = os.path.exists(f)
    status[f] = ok
    print(f"  {'OK     ' if ok else 'MISSING'} {f:35s} ({desc})")
print()

if missing_classes:
    print("-" * 60)
    print("  ACTION REQUIRED -- Missing UCF101 class folders:\n")
    for cls in missing_classes:
        print(f"    train/{cls}/   and   test/{cls}/")
    print()
    print("  Run: python download_ucf101_10class.py")
    print("  Then: python rebuild_csv_10class.py\n")
elif ucf_missing:
    print("-" * 60)
    print("  STEP 1 -- Build UCF101 features:\n")
    print("    python rebuild_csv_10class.py\n")
else:
    print("  UCF101 10-class data: all files ready!\n")
    if not status["action_model.h5"]:
        print("-" * 60)
        print("  STEP 2 -- Train Model 1 (Transformer):\n")
        print("    python train_model.py\n")
    if not status["action_model_gru.h5"]:
        print("-" * 60)
        print("  STEP 3 -- Train Model 2 (GRU):\n")
        print('    python "Train model gru .py"\n')
    if not status["action_model_lstm.h5"]:
        print("-" * 60)
        print("  STEP 4 -- Train Model 3 (LSTM):\n")
        print('    python "Train model lstm.py"\n')

if not kth_ok:
    print("-" * 60)
    print("  STEP 5 -- KTH dataset missing.\n")
    for cls in KTH_CLASSES:
        print(f"    KTH/{cls}/")
    print()
else:
    if not status["action_model_twostream.h5"]:
        print("-" * 60)
        print("  STEP 6 -- Train Model 4 (Two-Stream on KTH):\n")
        print('    python "Train model twostream.py"\n')

ready = sum(status.values())
if ready == 4 and not ucf_missing and not missing_classes and kth_ok:
    print("=" * 60)
    print("  All 4 models ready! Launch the app:\n")
    print("    python main.py\n")
elif ready >= 1:
    print("=" * 60)
    print(f"  {ready}/4 models ready. You can launch the app:\n")
    print("    python main.py\n")

print("=" * 60)