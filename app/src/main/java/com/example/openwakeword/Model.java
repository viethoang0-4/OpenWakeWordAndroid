package com.example.openwakeword;
import android.content.res.AssetManager;
import android.util.Log;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Random;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;


class ONNXModelRunner {
    private static final String TAG = "ONNXModelRunner";
    private static final int BATCH_SIZE = 1; // Replace with your batch size

    AssetManager assetManager;
    OrtSession hey_nugget_session;
    OrtSession embeddingSession;
    OrtSession melspectrogramSession;
    OrtEnvironment hey_nugget_env = OrtEnvironment.getEnvironment();
    public ONNXModelRunner(AssetManager assetManager) throws IOException, OrtException {
        this.assetManager=assetManager;

        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        try {
            //Map<String, String> xnnpackOptions = new HashMap<>();
            //xnnpackOptions.put("intra_op_num_threads","2");//chạy 2 luồng cpu
            //options.addXnnpack(xnnpackOptions);
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            //options.setIntraOpNumThreads(1);
            //options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.valueOf("ORT_ENABLE_ALL"));
        } catch (Exception e) {
            Log.e(TAG, "Lỗi khi kích hoạt XNNPACK. Sẽ sử dụng CPU provider mặc định.", e);
        }

        try {
            byte[] embeddingModelBytes = readModelFile(assetManager, "embedding_model_DIS.ort");
            embeddingSession = hey_nugget_env.createSession(embeddingModelBytes, options);
            melspectrogramSession = hey_nugget_env.createSession(readModelFile(assetManager, "melspectrogram_DIS.ort"), options);

            hey_nugget_session = hey_nugget_env.createSession(readModelFile(assetManager, "nachimo1_DIS.ort"),options);
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
        Log.d(TAG, "ONNX session đã được tạo.");
    }

    public float[][] get_mel_spectrogram(float[] inputArray, int offset, int length) throws OrtException {
        float[][] outputArray = null;
        OnnxTensor inputTensor = null;
        try {
            // --- THAY ĐỔI QUAN TRỌNG ---
            // FloatBuffer.wrap giờ đây chỉ "nhìn" vào một phần của mảng inputArray
            FloatBuffer floatBuffer = FloatBuffer.wrap(inputArray, offset, length);

            // Kích thước tensor giờ đây là `length`, không phải `inputArray.length`
            inputTensor = OnnxTensor.createTensor(hey_nugget_env, floatBuffer, new long[]{BATCH_SIZE, length});

            try (OrtSession.Result results = melspectrogramSession.run(Collections.singletonMap(melspectrogramSession.getInputNames().iterator().next(), inputTensor))) {
                float[][][][] outputTensor = (float[][][][]) results.get(0).getValue();
                float[][] squeezed = squeeze(outputTensor);
                outputArray = applyMelSpecTransform(squeezed);
            }
        } finally {
            if (inputTensor != null) inputTensor.close();
        }
        return outputArray;
    }

//    public float[][] get_mel_spectrogram(float[] inputArray) throws OrtException { // dùng cho bản kích hoạt 3 model
//        // --- SỬA ĐỔI: Không tạo session mới ở đây nữa ---
//        // Lý do: Tái sử dụng session đã được tạo trong constructor.
//        float[][] outputArray = null;
//        int SAMPLES=inputArray.length;
//        OnnxTensor inputTensor = null;
//        try {
//            FloatBuffer floatBuffer = FloatBuffer.wrap(inputArray);
//            inputTensor = OnnxTensor.createTensor(hey_nugget_env, floatBuffer, new long[]{BATCH_SIZE, SAMPLES});
//
//            try (OrtSession.Result results = melspectrogramSession.run(Collections.singletonMap(melspectrogramSession.getInputNames().iterator().next(), inputTensor))) {
//                float[][][][] outputTensor = (float[][][][]) results.get(0).getValue();
//                float[][] squeezed = squeeze(outputTensor);
//                outputArray = applyMelSpecTransform(squeezed);
//            }
//        } finally {
//            if (inputTensor != null) inputTensor.close();
//        }
//        return outputArray;
//    }

//    public float[][] get_mel_spectrogram(float[] inputArray) throws OrtException, IOException { // dùng cho bản kích hoạt 2 model
//        OrtSession session;
//        OrtSession.SessionOptions options= new OrtSession.SessionOptions();
//        try (InputStream modelInputStream = assetManager.open("melspectrogram_DIS.ort")) {
//            byte[] modelBytes = new byte[modelInputStream.available()];
//            modelInputStream.read(modelBytes);
//            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
//            session = OrtEnvironment.getEnvironment().createSession(modelBytes, options);
//        }
//        float[][] outputArray=null;
//        int SAMPLES=inputArray.length;
//        // Convert the input array to ONNX Tensor
//        FloatBuffer floatBuffer = FloatBuffer.wrap(inputArray);
//        OnnxTensor inputTensor = OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), floatBuffer, new long[]{BATCH_SIZE, SAMPLES});
//
//        // Run the model
//        // Adjust this based on the actual expected output shape
//        try (OrtSession.Result results = session.run(Collections.singletonMap(session.getInputNames().iterator().next(), inputTensor))) {
//
//            float[][][][] outputTensor = (float[][][][]) results.get(0).getValue();
//            // Here you need to cast the output appropriately
////            Object outputObject = outputTensor.getValue();
//
//            // Check the actual type of 'outputObject' and cast accordingly
//            // The following is an assumed cast based on your error message
//
//            float[][] squeezed=squeeze(outputTensor);
//            outputArray=applyMelSpecTransform(squeezed);
//
//
//        }
//        catch (Exception e)
//        {
//            e.printStackTrace();
//
//        }
//        finally {
//            if (inputTensor != null) inputTensor.close();
//            if (session!=null) session.close();
//        }
//        OrtEnvironment.getEnvironment().close();
//        return outputArray;
//    }
    public static float[][] squeeze(float[][][][] originalArray) {
        float[][] squeezedArray = new float[originalArray[0][0].length][originalArray[0][0][0].length];
        for (int i = 0; i < originalArray[0][0].length; i++) {
            for (int j = 0; j < originalArray[0][0][0].length; j++) {
                squeezedArray[i][j] = originalArray[0][0][i][j];
            }
        }

        return squeezedArray;
    }
    public static float[][] applyMelSpecTransform(float[][] array) {
        float[][] transformedArray = new float[array.length][array[0].length];

        for (int i = 0; i < array.length; i++) {
            for (int j = 0; j < array[i].length; j++) {
                transformedArray[i][j] = array[i][j] / 10.0f + 2.0f;
            }
        }

        return transformedArray;
    }

    public float[][] generateEmbeddings(float[][][][] input) throws OrtException, IOException {
//        OrtEnvironment env = OrtEnvironment.getEnvironment();
//
//        InputStream is = assetManager.open("embedding_model_DIS.ort");
//        byte[] model = new byte[is.available()];
//        is.read(model);
//        is.close();
//
//        OrtSession.SessionOptions options= new OrtSession.SessionOptions();
//        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
//
//        OrtSession sess = env.createSession(model, options);
        OnnxTensor inputTensor = OnnxTensor.createTensor(hey_nugget_env, input);
        try (OrtSession.Result results = embeddingSession.run(Collections.singletonMap("input_1", inputTensor))) {
            // Extract the output tensor
            float[][][][] rawOutput = (float[][][][]) results.get(0).getValue();

            // Assuming the output shape is (41, 1, 1, 96), and we want to reshape it to (41, 96)
            float[][] reshapedOutput = new float[rawOutput.length][rawOutput[0][0][0].length];
            for (int i = 0; i < rawOutput.length; i++) {
                System.arraycopy(rawOutput[i][0][0], 0, reshapedOutput[i], 0, rawOutput[i][0][0].length);
            }
            return reshapedOutput;
        } catch (Exception e) {
            Log.d("exception", "not_predicted " + e.getMessage());
        }
        finally {
            if (inputTensor != null) inputTensor.close(); // You're doing this, which is good.
           // if (sess != null) sess.close(); // This should be added to ensure the session is also closed.
        }
        //env.close();
        return null;
    }

    public String predictWakeWord(float[][][] inputArray) throws OrtException {
        float[][] result = new float[0][];
        String resultant="";


        OnnxTensor inputTensor = null;

        try {
            // Create a tensor from the input array
            inputTensor = OnnxTensor.createTensor(hey_nugget_env, inputArray);
            // Run the inference
            OrtSession.Result outputs = hey_nugget_session.run(Collections.singletonMap(hey_nugget_session.getInputNames().iterator().next(), inputTensor));
            // Extract the output tensor, convert it to the desired type
            result=(float[][]) outputs.get(0).getValue();
            resultant= String.format("%.5f", (double) result[0][0]);

        } catch (OrtException e) {
            e.printStackTrace();
        }
        finally {
            if (inputTensor != null) inputTensor.close();
            // Add this to ensure the session is properly closed.
        }
        return resultant;
    }
    private byte[] readModelFile(AssetManager assetManager, String filename) throws IOException {
        try (InputStream is = assetManager.open(filename)) {
            byte[] buffer = new byte[is.available()];
            is.read(buffer);
            return buffer;
        }
    }

}


public class Model {
    int n_prepared_samples=1280;
    int sampleRate=16000;
    int melspectrogramMaxLen= 10*97;
    int feature_buffer_max_len=120;
    ONNXModelRunner modelRunner;
    //float[][] featureBuffer;
    //ArrayDeque<Float> raw_data_buffer=new ArrayDeque<>(sampleRate * 10);;
    float[] raw_data_remainder = new float[0];
    //float[][] melspectrogramBuffer;
    int accumulated_samples=0;
    private static final int EMBEDDING_WIDTH = 96; // Kích thước của vector embedding
    private static final int MEL_BINS = 32; // Số lượng mel bins
    private static final int MEL_WINDOW_SIZE = 76; // Kích thước cửa sổ mel để tạo embedding

    private final float[][] featureBuffer;
    private int featureBufferWriteIndex = 0; // Con trỏ cho circular buffer
    private int featureBufferCount = 0; // Đếm số lượng feature hợp lệ

    private final float[][] melspectrogramBuffer;
    private int melspectrogramWriteIndex = 0; // Con trỏ cho circular buffer

    // Buffer tạm thời để tránh cấp phát động
    private final float[] audioProcessingBuffer;
    private final float[][][][] embeddingInputBuffer;
    Model(ONNXModelRunner modelRunner) {
        //melspectrogramBuffer = new float[76][32];
        this.featureBuffer = new float[feature_buffer_max_len][EMBEDDING_WIDTH];
        this.melspectrogramBuffer = new float[melspectrogramMaxLen][MEL_BINS];

        // Buffer này đủ lớn để chứa chunk hiện tại và phần còn lại từ trước
        this.audioProcessingBuffer = new float[n_prepared_samples * 2];
        this.embeddingInputBuffer = new float[1][MEL_WINDOW_SIZE][MEL_BINS][1];
        for (int i = 0; i < melspectrogramBuffer.length; i++) {
            for (int j = 0; j < melspectrogramBuffer[i].length; j++) {
                melspectrogramBuffer[i][j] = 1.0f; // Assign 1.0f to simulate numpy.ones
            }
        }
        this.modelRunner=modelRunner;
        try{

            //this.featureBuffer = this._getEmbeddings(this.generateRandomIntArray(16000 * 4), 76, 8);

        }
        catch (Exception e)
        {

            System.out.print(e.getMessage());
        }

    }

    public float[][][] getFeatures(int nFeatureFrames, int startNdx) {
        if (featureBufferCount < nFeatureFrames) {
            // Không đủ dữ liệu, trả về mảng rỗng hoặc xử lý lỗi
            return new float[1][0][EMBEDDING_WIDTH];
        }

        float[][][] result = new float[1][nFeatureFrames][EMBEDDING_WIDTH];

        // Tính toán vị trí bắt đầu đọc trong circular buffer
        int readEndIndex = (featureBufferWriteIndex - 1 + feature_buffer_max_len) % feature_buffer_max_len;
        int readStartIndex = (readEndIndex - nFeatureFrames + 1 + feature_buffer_max_len) % feature_buffer_max_len;

        if (readStartIndex <= readEndIndex) {
            // Trường hợp đơn giản: toàn bộ dữ liệu nằm trong một khối liền mạch
            int index = 0;
            for (int i = readStartIndex; i <= readEndIndex; i++) {
                System.arraycopy(featureBuffer[i], 0, result[0][index++], 0, EMBEDDING_WIDTH);
            }
        } else {
            // Trường hợp wrap-around: dữ liệu nằm ở cuối mảng và đầu mảng
            int index = 0;
            // Phần 1: từ readStartIndex đến cuối mảng
            for (int i = readStartIndex; i < feature_buffer_max_len; i++) {
                System.arraycopy(featureBuffer[i], 0, result[0][index++], 0, EMBEDDING_WIDTH);
            }
            // Phần 2: từ đầu mảng đến readEndIndex
            for (int i = 0; i <= readEndIndex; i++) {
                System.arraycopy(featureBuffer[i], 0, result[0][index++], 0, EMBEDDING_WIDTH);
            }
        }
        return result;
    }

    // Utility function to generate random int array, equivalent to np.random.randint
    private float[] generateRandomIntArray(int size) {
        float[] arr = new float[size];
        Random random = new Random();
        for (int i = 0; i < size; i++) {
            arr[i] = (float) random.nextInt(2000) - 1000; // range [-1000, 1000)
        }
        return arr;
    }

    //    public void bufferRawData(float[] x) { // Change double[] to match your actual data type
//        // Check if input x is not null
//        if (x != null) {
//            // Check if raw_data_buffer has enough space, if not, remove old data
//            while (raw_data_buffer.size() + x.length > sampleRate * 10) {
//                raw_data_buffer.poll(); // or pollFirst() - removes and returns the first element of this deque
//            }
//            for (float value : x) {
//                raw_data_buffer.offer(value); // or offerLast() - Inserts the specified element at the end of this deque
//            }
//        }
//    }
    private void addFeaturesToCircularBuffer(float[][] newFeatures) {
        for (float[] newFeature : newFeatures) {
            // Ghi đè lên vị trí hiện tại của con trỏ
            System.arraycopy(newFeature, 0, this.featureBuffer[this.featureBufferWriteIndex], 0, EMBEDDING_WIDTH);
            // Di chuyển con trỏ, tự động quay vòng về 0 khi đến cuối
            this.featureBufferWriteIndex = (this.featureBufferWriteIndex + 1) % feature_buffer_max_len;
            // Tăng số lượng feature, nhưng không vượt quá kích thước buffer
            if (featureBufferCount < feature_buffer_max_len) {
                featureBufferCount++;
            }
        }
    }

    public void streamingMelSpectrogram(float[] audioChunk, int offset, int length) throws OrtException, IOException {
        if (length < 400) return;

        float[][] new_mel_spectrogram = modelRunner.get_mel_spectrogram(audioChunk, offset, length);

        if (new_mel_spectrogram == null || new_mel_spectrogram.length == 0) return;

        for (float[] melFrame : new_mel_spectrogram) {
            System.arraycopy(melFrame, 0, this.melspectrogramBuffer[this.melspectrogramWriteIndex], 0, MEL_BINS);
            this.melspectrogramWriteIndex = (this.melspectrogramWriteIndex + 1) % melspectrogramMaxLen;
        }
    }

//    public void streamingMelSpectrogram(float[] audioChunk) throws OrtException, IOException {
//        if (audioChunk.length < 400) return; // Bỏ qua nếu chunk quá nhỏ
//
//        float[][] new_mel_spectrogram = modelRunner.get_mel_spectrogram(audioChunk);
//        if (new_mel_spectrogram == null || new_mel_spectrogram.length == 0) return;
//
//        // Ghi dữ liệu mới vào melspectrogramBuffer theo kiểu vòng
//        for (float[] melFrame : new_mel_spectrogram) {
//            System.arraycopy(melFrame, 0, this.melspectrogramBuffer[this.melspectrogramWriteIndex], 0, MEL_BINS);
//            this.melspectrogramWriteIndex = (this.melspectrogramWriteIndex + 1) % melspectrogramMaxLen;
//        }
//    }

    // viết lại streaming_features để tái sử dụng buffer, không tạo rác
    public int streaming_features(float[] audiobuffer) {
        // Nối audio mà không tạo mảng mới
        int remainderLen = raw_data_remainder.length;
        int currentAudioLen = audiobuffer.length;
        System.arraycopy(raw_data_remainder, 0, audioProcessingBuffer, 0, remainderLen);
        System.arraycopy(audiobuffer, 0, audioProcessingBuffer, remainderLen, currentAudioLen);
        int totalAudioLen = remainderLen + currentAudioLen;

        // Xử lý theo từng khối (chunk)
        int numChunks = totalAudioLen / n_prepared_samples;
        int processedSamples = 0;

        for (int i = 0; i < numChunks; i++) {
            int chunkStart = i * n_prepared_samples;
            //float[] chunk = Arrays.copyOfRange(audioProcessingBuffer, chunkStart, chunkStart + n_prepared_samples);
            try {
                //streamingMelSpectrogram(chunk);
                streamingMelSpectrogram(audioProcessingBuffer, chunkStart, n_prepared_samples);


                // Tạo embedding từ dữ liệu mel mới nhất
                // Lấy 76 frame cuối cùng từ melspectrogramBuffer
                for (int j = 0; j < MEL_WINDOW_SIZE; j++) {
                    int readIndex = (this.melspectrogramWriteIndex - MEL_WINDOW_SIZE + j + melspectrogramMaxLen) % melspectrogramMaxLen;
                    for (int k = 0; k < MEL_BINS; k++) {
                        embeddingInputBuffer[0][j][k][0] = melspectrogramBuffer[readIndex][k];
                    }
                }

                // Tạo embedding và thêm vào featureBuffer
                float[][] newFeatures = modelRunner.generateEmbeddings(embeddingInputBuffer);
                if (newFeatures != null) {
                    addFeaturesToCircularBuffer(newFeatures);
                }

            } catch (Exception e) {
                e.printStackTrace();
            }
            processedSamples += n_prepared_samples;
        }

        // Lưu lại phần audio còn thừa
        int remainingLen = totalAudioLen - processedSamples;
        if (remainingLen > 0) {
            this.raw_data_remainder = new float[remainingLen];
            System.arraycopy(audioProcessingBuffer, processedSamples, this.raw_data_remainder, 0, remainingLen);
        } else {
            this.raw_data_remainder = new float[0];
        }

        return processedSamples;
    }

    public String predict_WakeWord(float[] audiobuffer) {
        this.streaming_features(audiobuffer);

        // Luôn lấy 16 features cuối cùng để dự đoán
        float[][][] features = this.getFeatures(16, -1);
        if (features[0].length < 16) {
            return "0.0"; // Không đủ dữ liệu để dự đoán
        }

        String result = "";
        try {
            result = modelRunner.predictWakeWord(features);
        } catch (OrtException e) {
            e.printStackTrace();
            return "0.0";
        }
        return result;
    }

    public void reset() {
        // Đặt lại các con trỏ của circular buffer về vị trí bắt đầu.
        this.featureBufferWriteIndex = 0;
        this.melspectrogramWriteIndex = 0;

        // Đặt lại bộ đếm số lượng feature hợp lệ.
        this.featureBufferCount = 0;

        // Xóa sạch phần audio còn thừa từ lần xử lý trước.
        this.raw_data_remainder = new float[0];

        // Xóa sạch dữ liệu cũ trong buffer để đảm bảo an toàn.
        // Điều này ngăn chặn bất kỳ khả năng nào đọc nhầm dữ liệu cũ còn sót lại.
        for (float[] row : featureBuffer) {
            Arrays.fill(row, 0.0f);
        }
        for (float[] row : melspectrogramBuffer) {
            Arrays.fill(row, 0.0f);
        }

        Log.d("Model", "Model state has been reset.");
    }
}


