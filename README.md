# OpenWakeWord for Android (Java Port)

Welcome to the **OpenWakeWord Android App**! This project provides a complete, end-to-end Android application for custom wake word detection. Originally based on the open-source Python `openWakeWord` library, this project has been meticulously ported to Java to integrate seamlessly into the Android ecosystem.


## 🌟 Key Features

* **Broad Device Compatibility:** Capable of running efficiently on older Android devices (down to **Android 8.1, API 27**).
* **Hardware Acceleration:** Automatically leverages **NPU/GPU** hardware acceleration on newer devices (**API 29+**) through ONNX Runtime, ensuring extremely fast inference and low latency.
* **Optimized Background Processing:** Runs as a Foreground Service (`WakeWordService`) with a robust Producer-Consumer multi-threading architecture.
* **Smart Voice Activity Detection (VAD):** Implements dynamic RMS-based loudness filtering. It calculates the background noise floor and only triggers the ONNX neural network when the sound exceeds a dynamic threshold, drastically saving battery life and CPU cycles.
* **Real-time ONNX Inference:** Uses `ai.onnxruntime` to sequentially process raw Audio -> MelSpectrogram -> Embeddings -> Wake Word Prediction in real-time.
* **Continuous Logging & Feedback:** Logs detection timestamps to local storage (`wakeword_detections.txt`) and plays an audio cue when the wake word is detected.

## 🛠️ Architecture Overview (app/src/main/java)

* **`MainActivity.java`**: Handles backwards-compatible runtime permissions (`RECORD_AUDIO`, `WRITE_EXTERNAL_STORAGE` for older APIs, and `POST_NOTIFICATIONS` for Android 13+). It communicates with the background service via `LocalBroadcastManager` to update UI probabilities in real-time.
* **`WakeWordService.java`**: A highly optimized Foreground Service using `AudioRecord`. It holds a `PARTIAL_WAKE_LOCK` and manages two dedicated threads:
  * **Recording Thread (Producer)**: Captures audio, calculates RMS loudness, maintains a noise sample queue, and intelligently queues audio frames only when someone is speaking.
  * **Processing Thread (Consumer)**: Polls the queue, prepares the float buffer, and invokes the ONNX models without blocking the microphone.
* **`Model.java` & `ONNXModelRunner`**: Manages the inference pipeline. It maintains memory-efficient circular buffers for Mel Spectrogram and Embedding features, feeding them into the final model to predict the wake word probability.

## 📋 Prerequisites

* **Android Studio** (latest version recommended)
* **Android Device or Emulator** running **Android 8.1 (API 27)** or higher.

## 🚀 Getting Started

1. Clone the repository and open it in Android Studio.
2. Build and run the app on your Android device.
3. Grant the required permissions (Microphone, Storage, Notifications).
4. Tap the Start button to run the wake word engine in the background, and say *"Hey Nugget"*.

---
*Note: This repository is one of the first to provide a complete, battery-optimized Java solution for running `openWakeWord` models natively on Android devices. Enjoy!!! 🚀 Give it a thumbs up 👍*
