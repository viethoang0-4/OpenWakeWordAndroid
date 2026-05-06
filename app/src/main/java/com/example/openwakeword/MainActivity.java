package com.example.openwakeword;

import android.Manifest;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import androidx.localbroadcastmanager.content.LocalBroadcastManager;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class MainActivity extends AppCompatActivity {
    private static final int PERMISSIONS_REQUEST_CODE = 200;
    private TextView predicted_text,melspec_text;
    private Button startButton, stopButton;

    // BroadcastReceiver để nhận tín hiệu từ Service
    private final BroadcastReceiver wakeWordReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            if (WakeWordService.ACTION_PROBABILITY_UPDATE.equals(intent.getAction())) {
                String scoreStr = intent.getStringExtra(WakeWordService.EXTRA_PROBABILITY_SCORE);
                String normalized = scoreStr.replace(',', '.');
                if (normalized != null) {
                    // Cập nhật TextView hiển thị xác suất liên tục
                    melspec_text.setText(String.format("Score: %.6f", Double.parseDouble(normalized)));

                    // Kiểm tra ngưỡng và cập nhật TextView trạng thái
                    if (Double.parseDouble(normalized) > 0.1) { // Ngưỡng phát hiện
                        predicted_text.setText("Trạng thái: Wake Word Detected!");
                    } else {
                         predicted_text.setText("Trạng thái: Đang lắng nghe...");
                    }
                }
            }
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        melspec_text = findViewById(R.id.melspec);
        predicted_text = findViewById(R.id.predicted);
        startButton = findViewById(R.id.startButton);
        stopButton = findViewById(R.id.stopButton);

        startButton.setOnClickListener(v -> {
            if (checkAndRequestPermissions()) {
                startWakeWordService();
            }
        });

        stopButton.setOnClickListener(v -> stopWakeWordService());
    }

    @Override
    protected void onResume() {
        super.onResume();
        // Đăng ký receiver để nhận broadcast từ service
        IntentFilter filter = new IntentFilter(WakeWordService.ACTION_PROBABILITY_UPDATE);
        LocalBroadcastManager.getInstance(this).registerReceiver(wakeWordReceiver, filter);
    }

    @Override
    protected void onPause() {
        super.onPause();
        // Hủy đăng ký receiver khi Activity không còn hiển thị để tránh memory leak
        LocalBroadcastManager.getInstance(this).unregisterReceiver(wakeWordReceiver);
    }

    private void startWakeWordService() {
        Intent serviceIntent = new Intent(this, WakeWordService.class);
        ContextCompat.startForegroundService(this, serviceIntent);
        predicted_text.setText("Trạng thái: Đang lắng nghe trong nền...");
        melspec_text.setText("Score: --");
        startButton.setEnabled(false);
        stopButton.setEnabled(true);
    }

    private void stopWakeWordService() {
        Intent serviceIntent = new Intent(this, WakeWordService.class);
        stopService(serviceIntent);
        predicted_text.setText("Trạng thái: Đã dừng.");
        melspec_text.setText("Score: --");
        startButton.setEnabled(true);
        stopButton.setEnabled(false);
    }

    private boolean checkAndRequestPermissions() {
        // Sử dụng ContextCompat để tương thích ngược
        int recordAudioPermission = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO);
        int writeStoragePermission = ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE);

        // Tạo một danh sách để chứa các quyền còn thiếu
        List<String> listPermissionsNeeded = new ArrayList<>();

        if (recordAudioPermission != PackageManager.PERMISSION_GRANTED) {
            listPermissionsNeeded.add(Manifest.permission.RECORD_AUDIO);
        }
        if (Build.VERSION.SDK_INT <= Build.VERSION_CODES.P) { // <= API 28 (android 9)
            if (writeStoragePermission != PackageManager.PERMISSION_GRANTED) {
                listPermissionsNeeded.add(Manifest.permission.WRITE_EXTERNAL_STORAGE);
            }
        }

        // Kiểm tra quyền POST_NOTIFICATIONS cho Android 13+ (API 33)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            int postNotificationsPermission = ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS);
            if (postNotificationsPermission != PackageManager.PERMISSION_GRANTED) {
                listPermissionsNeeded.add(Manifest.permission.POST_NOTIFICATIONS);
            }
        }

        // Nếu danh sách không rỗng, có nghĩa là có ít nhất một quyền còn thiếu
        if (!listPermissionsNeeded.isEmpty()) {
            // Yêu cầu tất cả các quyền còn thiếu trong danh sách
            ActivityCompat.requestPermissions(this, listPermissionsNeeded.toArray(new String[0]), PERMISSIONS_REQUEST_CODE);
            Log.d("Permissions", "Đang yêu cầu các quyền: " + listPermissionsNeeded);
            return false; // Trả về false vì quyền chưa được cấp
        }

        // Nếu danh sách rỗng, tất cả các quyền đã có
        Log.d("Permissions", "Tất cả các quyền cần thiết đã được cấp.");
        return true;
    }

    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);

        if (requestCode == PERMISSIONS_REQUEST_CODE) {
            Map<String, Integer> perms = new HashMap<>();
            if (grantResults.length > 0) {
                for (int i = 0; i < permissions.length; i++) {
                    perms.put(permissions[i], grantResults[i]);
                }
            }

            // Kiểm tra xem các quyền quan trọng nhất (ghi âm và ghi file) đã được cấp chưa
            boolean audioGranted = perms.getOrDefault(Manifest.permission.RECORD_AUDIO, PackageManager.PERMISSION_DENIED) == PackageManager.PERMISSION_GRANTED;
            boolean storageGranted = true; // mặc định là true cho các phiên bản android mới

            if (Build.VERSION.SDK_INT <= Build.VERSION_CODES.P) {
                storageGranted = perms.getOrDefault(Manifest.permission.WRITE_EXTERNAL_STORAGE, PackageManager.PERMISSION_DENIED) == PackageManager.PERMISSION_GRANTED;
            }

            if (audioGranted && storageGranted) {
                // Tất cả các quyền cần thiết đã được cấp
                Log.d("Permissions", "Người dùng đã cấp tất cả các quyền cần thiết.");
                Toast.makeText(this, "Quyền đã được cấp. Sẵn sàng hoạt động!", Toast.LENGTH_SHORT).show();
            } else {
                // Ít nhất một quyền đã bị từ chối
                Log.w("Permissions", "Người dùng đã từ chối một hoặc nhiều quyền.");

                // Vô hiệu hóa các nút chức năng nếu cần
                // findViewById(R.id.startButton).setEnabled(false);
            }
        }
    }
}

