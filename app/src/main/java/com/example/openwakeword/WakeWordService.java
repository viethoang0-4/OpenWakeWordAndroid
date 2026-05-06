package com.example.openwakeword;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaPlayer;
import android.media.MediaRecorder;
import android.os.Build;
import android.os.IBinder;
import android.os.Process;
import android.util.Log;
import androidx.annotation.Nullable;
import androidx.core.app.ActivityCompat;
import androidx.core.app.NotificationCompat;
import androidx.localbroadcastmanager.content.LocalBroadcastManager;

import android.media.SoundPool;
import android.media.AudioAttributes;
import android.os.PowerManager;

import java.util.LinkedList;
import java.util.Queue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;

import android.Manifest;
import android.os.Environment;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

public class WakeWordService extends Service {
    private static final String TAG = "WakeWordService";
    private static final String LOUDNESS_TAG = "AudioLoudnessCheck";
    private static final int NOTIFICATION_ID = 1;
    private static final String CHANNEL_ID = "WakeWordServiceChannel";
    public static final String ACTION_PROBABILITY_UPDATE = "com.example.openwakeword.PROBABILITY_UPDATE";
    public static final String EXTRA_PROBABILITY_SCORE = "EXTRA_PROBABILITY_SCORE";

    //Các hằng số có thể tinh chỉnh
    private static final double RMS_THRESHOLD = 2500.0;

    private static final int ANALYSIS_WINDOW_IN_FRAMES = 20;
    private static final int SAMPLE_RATE = 16000;
    private static final int BUFFER_SIZE_IN_SHORTS = 1280; // 80ms audio at 16kHz
    private static final long DETECTION_COOLDOWN_MS = 2500;

    // --- Biến quản lý luồng và trạng thái ---
    private volatile boolean isRunning = false;
    private Thread recordingThread;  // Ghi âm và lọc RMS
    private Thread processingThread; // Luồng Consumer: Chạy model ONNX
    private final BlockingQueue<short[]> audioQueue = new LinkedBlockingQueue<>(15); // Hàng đợi giữa 2 luồng

    private LocalBroadcastManager broadcaster;
    private SoundPool soundPool;
    private int soundId;
    private boolean soundLoaded = false;
    private long lastDetectionTimestamp = 0;
    private PowerManager.WakeLock wakeLock;
    private FileWriter fileWriter = null;
    private BufferedWriter bufferedWriter = null;
    private static final String LOG_FILE_NAME = "wakeword_detections.txt";
    private SimpleDateFormat logTimestampFormat;

    private static final int NOISE_SAMPLE_QUEUE_SIZE = 25;
    private static final double MIN_THRESHOLD=1000;
    private static final double MAX_THRESHOLD=7000;
    private static final double SENSITIVITY_FACTOR=3;
    private static final double SENSITIVITY_OFFSET=500;

    private enum State {
        LISTENING,
        ANALYZING
    }

    @Nullable
    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onCreate() {
        super.onCreate();
        broadcaster = LocalBroadcastManager.getInstance(this);
        createNotificationChannel();
        Log.d(TAG, "Service onCreate");

        // Khởi tạo SoundPool
        AudioAttributes attributes = new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build();

        soundPool = new SoundPool.Builder()
                .setMaxStreams(1)
                .setAudioAttributes(attributes)
                .build();

        // Theo dõi khi nào âm thanh đã được tải xong
        soundPool.setOnLoadCompleteListener((pool, sampleId, status) -> {
            if (status == 0) {
                soundLoaded = true;
                Log.i(TAG, "SoundPool đã tải âm thanh thành công.");
            } else {
                Log.e(TAG, "SoundPool lỗi khi tải âm thanh, status: " + status);
            }
        });

        // Tải âm thanh
        soundId = soundPool.load(this, R.raw.detection_sound_ting2, 1);

        PowerManager powerManager = (PowerManager) getSystemService(POWER_SERVICE);
        // Tạo một Partial Wake Lock. Nó sẽ không bao giờ tự hết hạn.
        wakeLock = powerManager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,
                "OpenWakeWord::ProcessingWakeLock");
        //File log
        logTimestampFormat = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.getDefault());

        openLogFile();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        Log.d(TAG, "Service onStartCommand");
        if (!isRunning) {
            isRunning = true;
            startForeground(NOTIFICATION_ID, createNotification("Đang khởi động..."));

            // Khởi tạo và bắt đầu 2 luồng chuyên dụng
            processingThread = new Thread(this::runProcessingLoop);
            processingThread.start();

            recordingThread = new Thread(this::runRecordingLoop);
            recordingThread.start();
        }
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        super.onDestroy();
        Log.d(TAG, "Service onDestroy. Stopping threads.");
        isRunning = false;

        // Ngắt các luồng để chúng thoát khỏi vòng lặp và dọn dẹp
        if (recordingThread != null) {
            recordingThread.interrupt();
        }
        if (processingThread != null) {
            processingThread.interrupt();
        }

        if (soundPool != null) {
            soundPool.release();
            soundPool = null;
        }

        if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
            Log.d(TAG, "WakeLock đã được giải phóng trong onDestroy.");
        }

        closeLogFile();

        stopForeground(true);
    }

    // --- LUỒNG 1: PRODUCER (GHI ÂM & LỌC) ---

    private void runRecordingLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO);
        Log.d(TAG, "Recording thread started.");

        if (ActivityCompat.checkSelfPermission(this, android.Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            Log.e(TAG, "Audio permission not granted. Stopping service.");
            stopSelf();
            return;
        }

        final int bufferSizeInBytes = BUFFER_SIZE_IN_SHORTS * 2;
        AudioRecord audioRecord = new AudioRecord(MediaRecorder.AudioSource.MIC, SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, bufferSizeInBytes);

        if (audioRecord.getState() != AudioRecord.STATE_INITIALIZED) {
            Log.e(TAG, "AudioRecord initialization failed. Stopping service.");
            stopSelf();
            return;
        }

        audioRecord.startRecording();
        updateNotification("Đang lắng nghe...");
        Log.d(TAG, "AudioRecord started. Entering recording loop.");

        State currentState = State.LISTENING;
        int framesToAnalyze = 0;
        long lastInferenceTime = 0;

        Queue<Double> noiseSampleQueue = new LinkedList<>();
        // Khởi tạo sàn nhiễu ban đầu ở mức tối thiểu
        double averageBackgroundRms = MIN_THRESHOLD;

        // Đổ đầy hàng đợi với giá trị ban đầu để thuật toán ổn định ngay từ đầu
        for (int i = 0; i < NOISE_SAMPLE_QUEUE_SIZE; i++) {
            noiseSampleQueue.add(MIN_THRESHOLD);
        }

        try {
            // NẮM GIỮ WAKE LOCK khi luồng bắt đầu
            wakeLock.acquire();
            Log.i(TAG, "Recording thread đã nắm giữ WakeLock.");

            while (isRunning) {
                short[] audioBuffer = new short[BUFFER_SIZE_IN_SHORTS];
                int shortsRead = audioRecord.read(audioBuffer, 0, audioBuffer.length);

                long now = System.currentTimeMillis();

                if (shortsRead <= 0) {
                    continue;
                }

                double currentRms = calculateRms(audioBuffer, shortsRead);

                // --- Tính toán ngưỡng kích hoạt động cho vòng lặp hiện tại ---
                double dynamicThreshold = (averageBackgroundRms * SENSITIVITY_FACTOR) + SENSITIVITY_OFFSET;
                // Áp dụng giới hạn trên và dưới
                double finalTriggerThreshold = Math.max(MIN_THRESHOLD, Math.min(dynamicThreshold, MAX_THRESHOLD));

                // Log ra RMS hiện tại và ngưỡng động để dễ dàng gỡ lỗi và tinh chỉnh


                switch (currentState) {
                    case LISTENING:
                        Log.v(LOUDNESS_TAG, String.format("RMS: %.2f / Threshold: %.2f (AverageRMS: %.2f)", currentRms, finalTriggerThreshold, averageBackgroundRms));
                        // So sánh với ngưỡng động thay vì ngưỡng cố định
                        if (currentRms > finalTriggerThreshold) {
                            Log.i(TAG, String.format("LOUD SOUND DETECTED! RMS: %.2f > Threshold: %.2f. Switching to ANALYSIS state.", currentRms, finalTriggerThreshold));
                            currentState = State.ANALYZING;
                            framesToAnalyze = ANALYSIS_WINDOW_IN_FRAMES;

                            try {
                                audioQueue.put(audioBuffer);
                            } catch (InterruptedException e) {
                                Thread.currentThread().interrupt();
                                break;
                            }
                        } else {
                            // Nếu âm thanh không đủ lớn, coi nó là tiếng ồn nền và cập nhật lại mức trung bình.
                            noiseSampleQueue.add(currentRms);
                            // Xóa mẫu cũ nhất nếu hàng đợi quá đầy
                            if (noiseSampleQueue.size() > NOISE_SAMPLE_QUEUE_SIZE) {
                                noiseSampleQueue.poll();
                            }

                            // Tính lại giá trị trung bình của sàn nhiễu
                            double sum = 0;
                            for (double rmsValue : noiseSampleQueue) {
                                sum += rmsValue;
                            }
                            averageBackgroundRms = sum / noiseSampleQueue.size();
                        }
                        break;

                    case ANALYZING:
                        Log.d(TAG, "Analyzing... frames left: " + framesToAnalyze);
                        try {
                            audioQueue.put(audioBuffer); // Tiếp tục đưa các khung hình vào hàng đợi
                        } catch (InterruptedException e) {
                            Log.w(TAG, "Recording thread interrupted while queueing. Exiting.");
                            Thread.currentThread().interrupt();
                            break;
                        }
                        framesToAnalyze--;
                        if (framesToAnalyze <= 0) {
                            Log.i(TAG, "Analysis window finished. Returning to LISTENING state.");
                            currentState = State.LISTENING;

                        }
                        break;
                }
            }

        } finally {
            // GIẢI PHÓNG WAKE LOCK khi luồng kết thúc (dù là bình thường hay do lỗi)
            if (wakeLock.isHeld()) {
                wakeLock.release();
                Log.i(TAG, "Recording thread đã giải phóng WakeLock.");
            }
        }



        audioRecord.stop();
        audioRecord.release();
        audioQueue.clear(); // Xóa hàng đợi
        Log.d(TAG, "Recording thread finished and cleaned up.");
    }

    //luồng 2
    private void runProcessingLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO);
        Log.d(TAG, "Processing thread started.");
        Model model = null;

        // Khởi tạo model trên luồng này, không làm ảnh hưởng UI
        try {
            AssetManager assetManager = this.getAssets();
            ONNXModelRunner modelRunner = new ONNXModelRunner(assetManager);
            model = new Model(modelRunner);
            Log.d(TAG, "ONNX Model initialized successfully.");
        } catch (Exception e) {
            Log.e(TAG, "Failed to initialize model. Stopping service.", e);
            stopSelf();
            return;
        }

        Intent broadcastIntent = new Intent(ACTION_PROBABILITY_UPDATE);

        try {
            // NẮM GIỮ WAKE LOCK khi luồng bắt đầu
            wakeLock.acquire();
            Log.i(TAG, "Processing thread đã nắm giữ WakeLock.");

            while (isRunning) {
                try {
                    // Luồng sẽ ngủ ở đây cho đến khi có dữ liệu trong hàng đợi
                    short[] audioBuffer = audioQueue.take();

                    // Chuyển đổi dữ liệu và chạy model
                    float[] floatBuffer = new float[audioBuffer.length];
                    for (int i = 0; i < audioBuffer.length; i++) {
                        floatBuffer[i] = audioBuffer[i] / 32768.0f;
                    }

                    String probabilityScore = model.predict_WakeWord(floatBuffer);
                    String normalized = probabilityScore.replace(',', '.');

                    // Log nếu phát hiện
                    if (Double.parseDouble(normalized) > 0.35) { // Ngưỡng phát hiện
                        long currentTime = System.currentTimeMillis();
                        if (currentTime - lastDetectionTimestamp > DETECTION_COOLDOWN_MS) { //chờ 2.5 giây mới tiếp tục ghi log và phát âm thanh
                            //Log.i("WakeWordDetected", "PHÁT HIỆN TỪ KHÓA! Đang phát âm thanh. Xác suất: " + normalized);

                            // Phát âm thanh
                            if (soundPool != null && soundLoaded) {
                                soundPool.play(soundId, 1.0f, 1.0f, 1, 0, 1.0f);
                            }

                            logDetectionToFile(normalized); // ghi ra file log

                            lastDetectionTimestamp = currentTime;
                        }

                        Log.i("WakeWordDetected", "WAKE WORD PROBABILITY: " + normalized);

                        model.reset(); // xóa trí nhớ của model

                    }

                    // Gửi kết quả lên UI
                    broadcastIntent.putExtra(EXTRA_PROBABILITY_SCORE, normalized);
                    broadcaster.sendBroadcast(broadcastIntent);


                } catch (InterruptedException e) {
                    Log.w(TAG, "Processing thread interrupted while waiting. Exiting.");
                    Thread.currentThread().interrupt();
                    break;
                } catch (Exception e) {
                    Log.e(TAG, "Error during model prediction", e);
                }
            }

        } finally {
            if (wakeLock.isHeld()) {
                wakeLock.release();
                Log.i(TAG, "Processing thread đã giải phóng WakeLock.");
            }
        }


        Log.d(TAG, "Processing thread finished.");
    }

    private synchronized void logDetectionToFile(String probability) {
        // Nếu writer chưa được khởi tạo thành công, không làm gì cả.
        if (bufferedWriter == null) {
            return;
        }

        String timestamp = logTimestampFormat.format(new Date());
        String logMessage = timestamp + " - Keyword Detected, Probability: " + probability + "\n";

        try {
            bufferedWriter.write(logMessage);
            bufferedWriter.flush(); //bỏ dòng này để hiệu năng tối đa (dữ liệu sẽ được ghi khi buffer đầy).
        } catch (IOException e) {
            Log.e(TAG, "Lỗi khi ghi vào file log", e);
        }
    }

    private void openLogFile() {
        File documentsDir;

        if(Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) { // >= API 29
            documentsDir = getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS);
        } else {
            if (checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
                Log.w(TAG, "Quyền ghi file chưa được cấp. Không thể mở file log.");
                return;
            }
            documentsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
            //File documentsDir = Environment.getExternalStorageDirectory();
            //File documentsDir = getExternalFilesDir(null);
        }

        File logFile = new File(documentsDir, LOG_FILE_NAME);
        try {
            // Đảm bảo các thư mục cha tồn tại
            if (!documentsDir.exists()) {
                documentsDir.mkdirs();
            }

            // Mở file writer
            fileWriter = new FileWriter(logFile, true);
            bufferedWriter = new BufferedWriter(fileWriter);
            Log.i(TAG, "File log đã được mở thành công tại: " + logFile.getAbsolutePath());

        } catch (IOException e) {
            Log.e(TAG, "Không thể mở file log để ghi.", e);
        }

    }

    private void closeLogFile() {
        try {
            if (bufferedWriter != null) {
                bufferedWriter.close();
                Log.i(TAG, "File log đã được đóng.");
            }
            if (fileWriter != null) {
                fileWriter.close();
            }
        } catch (IOException e) {
            Log.e(TAG, "Lỗi khi đóng file log.", e);
        }
    }

    private double calculateRms(short[] buffer, int length) { //tính độ lớn âm thanh
        if (length == 0) return 0.0;
        double sumOfSquares = 0.0;
        for (int i = 0; i < length; i++) {
            sumOfSquares += buffer[i] * buffer[i];
        }
        return Math.sqrt(sumOfSquares / length);
    }

    private Notification createNotification(String contentText) {
        return new NotificationCompat.Builder(this, CHANNEL_ID)
                .setContentTitle("Wake Word Engine")
                .setContentText(contentText)
                .setSmallIcon(R.mipmap.ic_launcher)
                .setPriority(NotificationCompat.PRIORITY_LOW)
                .build();
    }

    private void updateNotification(String contentText) {
        NotificationManager manager = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        manager.notify(NOTIFICATION_ID, createNotification(contentText));
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel serviceChannel = new NotificationChannel(
                    CHANNEL_ID,
                    "Wake Word Service Channel",
                    NotificationManager.IMPORTANCE_DEFAULT
            );
            NotificationManager manager = getSystemService(NotificationManager.class);
            if (manager!=null) {
                manager.createNotificationChannel(serviceChannel);
            }

        }
    }
}