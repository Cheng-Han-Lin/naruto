package com.example.helloandroid;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.graphics.YuvImage;
import android.os.Bundle;
import android.util.Log;
import android.util.Size;
import android.view.View;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker;
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private Python py;
    private PreviewView previewView;
    private ImageView resultView;
    private ImageView overlayView; // 用於繪製綠色偵測點
    private TextView statusText;
    private TextView fingerText;

    // 遊戲狀態與介面元件 (Game State & UI Components)
    private TextView gameTargetText;
    private TextView gameScoreText;
    private ImageView[] targetIconViews = new ImageView[3];
    private String[] currentSequence = new String[3];
    private int currentSequenceIndex = 0; // 當前正挑戰到序列中的第幾個
    
    private int successScore = 0; // 成功通關序列的總次數
    private boolean isGameCoolingDown = false; 
    private int consecutiveMatchCount = 0; 
    private static final int MATCH_REQUIRED_FRAMES = 5; 
    
    // 十二生肖結印與基礎手勢
    private static final String[] GESTURES = {
        "Rock", "Scissors", "Paper",
        "Rat", "Ox", "Tiger", "Rabbit", "Dragon", "Snake", 
        "Horse", "Ram", "Monkey", "Bird", "Dog", "Pig"
    };

    private ExecutorService cameraExecutor = Executors.newSingleThreadExecutor();
    private boolean isProcessing = false;

    private HandLandmarker handLandmarker;

    private final ActivityResultLauncher<String> cameraPermLauncher =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), isGranted -> {
                if (isGranted) startCamera();
                else Toast.makeText(this, "需要相機權限", Toast.LENGTH_LONG).show();
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        resultView = findViewById(R.id.resultView);
        overlayView = findViewById(R.id.overlayView);
        statusText = findViewById(R.id.statusText);
        fingerText = findViewById(R.id.fingerText);

        gameTargetText = findViewById(R.id.gameTargetText);
        gameScoreText = findViewById(R.id.gameScoreText);
        targetIconViews[0] = findViewById(R.id.targetIcon1);
        targetIconViews[1] = findViewById(R.id.targetIcon2);
        targetIconViews[2] = findViewById(R.id.targetIcon3);

        if (!Python.isStarted()) {
            Python.start(new AndroidPlatform(this));
        }
        py = Python.getInstance();

        initMediaPipe();
        generateNewSequence();

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            cameraPermLauncher.launch(Manifest.permission.CAMERA);
        }
    }

    private void initMediaPipe() {
        try {
            BaseOptions baseOptions = BaseOptions.builder()
                    .setModelAssetPath("hand_landmarker.task")
                    .build();

            HandLandmarker.HandLandmarkerOptions options = HandLandmarker.HandLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setMinHandDetectionConfidence(0.3f)
                    .setMinTrackingConfidence(0.3f)
                    .setMinHandPresenceConfidence(0.3f)
                    .setNumHands(2) // 支援雙手辨識
                    .build();

            handLandmarker = HandLandmarker.createFromOptions(this, options);
            statusText.setText("AI 雙手模式已就緒");
        } catch (Exception e) {
            Log.e("MediaPipe", "初始化失敗", e);
            statusText.setText("AI 初始化失敗");
        }
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> future = ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = future.get();
                
                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());

                ImageAnalysis analysis = new ImageAnalysis.Builder()
                        .setTargetResolution(new Size(720, 1280)) 
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setTargetRotation(previewView.getDisplay().getRotation())
                        .build();

                analysis.setAnalyzer(cameraExecutor, image -> {
                    if (isProcessing || handLandmarker == null) {
                        image.close();
                        return;
                    }
                    isProcessing = true;

                    try {
                        int rotationDegrees = image.getImageInfo().getRotationDegrees();
                        Bitmap bitmap = imageProxyToBitmap(image);
                        
                        android.graphics.Matrix matrix = new android.graphics.Matrix();
                        matrix.postRotate(rotationDegrees);
                        Bitmap rotatedBitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);

                        int w = rotatedBitmap.getWidth();
                        int h = rotatedBitmap.getHeight();

                        MPImage mpImage = new BitmapImageBuilder(rotatedBitmap).build();
                        HandLandmarkerResult result = handLandmarker.detect(mpImage);

                        Bitmap overlayBitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
                        android.graphics.Canvas canvas = new android.graphics.Canvas(overlayBitmap);
                        android.graphics.Paint paint = new android.graphics.Paint();
                        paint.setAntiAlias(true);
                        
                        String label = "No Hand";
                        int count = 0;
                        Bitmap debugRoi = null;

                        if (result.landmarks() != null && !result.landmarks().isEmpty()) {
                            // 支援多手關鍵點傳遞給 Python
                            List<List<List<Float>>> multiHandLandmarks = new ArrayList<>();
                            
                            for (int h_idx = 0; h_idx < result.landmarks().size(); h_idx++) {
                                var landmarks = result.landmarks().get(h_idx);
                                
                                // A. 繪製骨架 (所有手)
                                drawHandSkeleton(canvas, landmarks, w, h);
                                paint.setColor(h_idx == 0 ? android.graphics.Color.CYAN : android.graphics.Color.YELLOW);
                                for (var lm : landmarks) {
                                    canvas.drawCircle(lm.x() * w, lm.y() * h, 8f, paint);
                                }

                                // B. 收集座標
                                List<List<Float>> handPts = new ArrayList<>();
                                for (var lm : landmarks) {
                                    List<Float> pt = new ArrayList<>();
                                    pt.add(lm.x()); pt.add(lm.y()); pt.add(lm.z());
                                    handPts.add(pt);
                                }
                                multiHandLandmarks.add(handPts);
                            }

                            // C. 擷取第一隻手的 ROI 作為預覽 (僅預覽用)
                            var mainHand = result.landmarks().get(0);
                            float minX = 1, maxX = 0, minY = 1, maxY = 0;
                            for (var lm : mainHand) {
                                minX = Math.min(minX, lm.x()); maxX = Math.max(maxX, lm.x());
                                minY = Math.min(minY, lm.y()); maxY = Math.max(maxY, lm.y());
                            }
                            float side = Math.max(maxX - minX, maxY - minY) * 1.6f;
                            int ix = (int) Math.max(0, ((minX + maxX)/2 - side/2) * w);
                            int iy = (int) Math.max(0, ((minY + maxY)/2 - side/2) * h);
                            int iSide = (int) (side * Math.max(w, h));
                            iSide = Math.min(iSide, Math.min(w - ix, h - iy));
                            if (iSide > 30) {
                                Bitmap cropped = Bitmap.createBitmap(rotatedBitmap, ix, iy, iSide, iSide);
                                debugRoi = Bitmap.createScaledBitmap(cropped, 64, 64, true);
                            }

                            // D. 呼叫 Python (傳遞雙手數據)
                            PyObject pyModule = py.getModule("opencv_process");
                            PyObject pyOutput = pyModule.callAttr("classify_hand_fast", 
                                    (debugRoi != null ? bitmapToGrayscaleBytes(debugRoi) : new byte[0]), 
                                    multiHandLandmarks);
                            
                            List<PyObject> resList = pyOutput.asList();
                            label = resList.get(0).toString();
                            count = resList.get(1).toInt();
                        }

                        final String finalLabel = label;
                        final int finalCount = count;
                        final Bitmap finalRoi = debugRoi;
                        final Bitmap finalOverlay = overlayBitmap;

                        runOnUiThread(() -> {
                            overlayView.setScaleType(ImageView.ScaleType.FIT_CENTER);
                            overlayView.setImageBitmap(finalOverlay);
                            if (finalRoi != null) resultView.setImageBitmap(finalRoi);
                            statusText.setText(finalLabel);
                            fingerText.setText("總手指: " + finalCount);
                            
                            // 挑戰邏輯
                            if (!isGameCoolingDown) {
                                String target = currentSequence[currentSequenceIndex];
                                if (isGestureMatch(finalLabel, target)) {
                                    consecutiveMatchCount++;
                                    if (consecutiveMatchCount >= MATCH_REQUIRED_FRAMES) {
                                        handleStepSuccess();
                                    }
                                } else if (consecutiveMatchCount > 0) {
                                    consecutiveMatchCount--;
                                }
                            }
                            isProcessing = false;
                        });

                    } catch (Exception e) {
                        Log.e("HandDetection", "處理出錯", e);
                        isProcessing = false;
                    } finally {
                        image.close();
                    }
                });

                cameraProvider.unbindAll();
                cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis);
            } catch (Exception e) {
                Log.e("Camera", "啟動失敗", e);
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void drawHandSkeleton(android.graphics.Canvas canvas, List<NormalizedLandmark> landmarks, int w, int h) {
        android.graphics.Paint linePaint = new android.graphics.Paint();
        linePaint.setColor(android.graphics.Color.GREEN);
        linePaint.setStrokeWidth(5f);
        linePaint.setAlpha(180);

        int[][] connections = {
            {0,1}, {1,2}, {2,3}, {3,4}, // Thumb
            {0,5}, {5,6}, {6,7}, {7,8}, // Index
            {9,10}, {10,11}, {11,12},    // Middle
            {13,14}, {14,15}, {15,16},   // Ring
            {0,17}, {17,18}, {18,19}, {19,20}, // Pinky
            {5,9}, {9,13}, {13,17}       // Palm
        };

        for (int[] conn : connections) {
            float x1 = landmarks.get(conn[0]).x() * w;
            float y1 = landmarks.get(conn[0]).y() * h;
            float x2 = landmarks.get(conn[1]).x() * w;
            float y2 = landmarks.get(conn[1]).y() * h;
            canvas.drawLine(x1, y1, x2, y2, linePaint);
        }
    }

    private Bitmap imageProxyToBitmap(ImageProxy image) {
        ByteBuffer yBuffer = image.getPlanes()[0].getBuffer();
        ByteBuffer uBuffer = image.getPlanes()[1].getBuffer();
        ByteBuffer vBuffer = image.getPlanes()[2].getBuffer();

        int ySize = yBuffer.remaining();
        int uSize = uBuffer.remaining();
        int vSize = vBuffer.remaining();

        byte[] nv21 = new byte[ySize + uSize + vSize];
        yBuffer.get(nv21, 0, ySize);
        vBuffer.get(nv21, ySize, vSize);
        uBuffer.get(nv21, ySize + vSize, uSize);

        YuvImage yuvImage = new YuvImage(nv21, ImageFormat.NV21, image.getWidth(), image.getHeight(), null);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        yuvImage.compressToJpeg(new Rect(0, 0, yuvImage.getWidth(), yuvImage.getHeight()), 100, out);
        byte[] jpegBytes = out.toByteArray();
        return BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.length);
    }

    private byte[] bitmapToGrayscaleBytes(Bitmap bmp) {
        int width = bmp.getWidth();
        int height = bmp.getHeight();
        byte[] gray = new byte[width * height];
        int[] pixels = new int[width * height];
        bmp.getPixels(pixels, 0, width, 0, 0, width, height);
        for (int i = 0; i < pixels.length; i++) {
            int p = pixels[i];
            int r = (p >> 16) & 0xff;
            int g = (p >> 8) & 0xff;
            int b = p & 0xff;
            gray[i] = (byte) ((r + g + b) / 3);
        }
        return gray;
    }

    // --- 遊戲邏輯 ---

    private void generateNewSequence() {
        java.util.Random rand = new java.util.Random();
        for (int i = 0; i < 3; i++) {
            currentSequence[i] = GESTURES[rand.nextInt(GESTURES.length)];
        }
        currentSequenceIndex = 0;
        consecutiveMatchCount = 0;
        updateSequenceUI();
    }

    private void updateSequenceUI() {
        runOnUiThread(() -> {
            for (int i = 0; i < 3; i++) {
                String gesture = currentSequence[i];
                int resId = getGestureResourceId(gesture);
                targetIconViews[i].setImageResource(resId);
                
                if (i < currentSequenceIndex) {
                    targetIconViews[i].setAlpha(0.2f);
                    targetIconViews[i].setBackgroundColor(android.graphics.Color.TRANSPARENT);
                } else if (i == currentSequenceIndex) {
                    targetIconViews[i].setAlpha(1.0f);
                    targetIconViews[i].setBackgroundColor(android.graphics.Color.parseColor("#88FFCC00"));
                } else {
                    targetIconViews[i].setAlpha(0.6f);
                    targetIconViews[i].setBackgroundColor(android.graphics.Color.TRANSPARENT);
                }
            }
            
            String currentTarget = currentSequence[currentSequenceIndex];
            gameTargetText.setText("目前目標 (" + (currentSequenceIndex + 1) + "/3)：" + getGestureName(currentTarget));
            gameScoreText.setText("成功次數：" + successScore);
        });
    }

    private int getGestureResourceId(String gesture) {
        switch (gesture) {
            case "Rock": return R.drawable.rock;
            case "Scissors": return R.drawable.scissors;
            case "Paper": return R.drawable.paper;
            case "Rat": return R.drawable.rat;
            case "Ox": return R.drawable.ox;
            case "Tiger": return R.drawable.tiger;
            case "Rabbit": return R.drawable.rabbit;
            case "Dragon": return R.drawable.dragon;
            case "Snake": return R.drawable.snake;
            case "Horse": return R.drawable.horse;
            case "Ram": return R.drawable.ram;
            case "Monkey": return R.drawable.monkey;
            case "Bird": return R.drawable.bird;
            case "Dog": return R.drawable.dog;
            case "Pig": return R.drawable.pig;
            default: return android.R.drawable.ic_menu_help;
        }
    }

    private String getGestureName(String gesture) {
        switch (gesture) {
            case "Rock": return "石頭";
            case "Scissors": return "剪刀";
            case "Paper": return "布";
            case "Rat": return "子 (Rat)";
            case "Ox": return "丑 (Ox)";
            case "Tiger": return "寅 (Tiger)";
            case "Rabbit": return "卯 (Rabbit)";
            case "Dragon": return "辰 (Dragon)";
            case "Snake": return "巳 (Snake)";
            case "Horse": return "午 (Horse)";
            case "Ram": return "未 (Ram)";
            case "Monkey": return "申 (Monkey)";
            case "Bird": return "酉 (Bird)";
            case "Dog": return "戌 (Dog)";
            case "Pig": return "亥 (Pig)";
            default: return gesture;
        }
    }

    private void handleStepSuccess() {
        consecutiveMatchCount = 0;
        vibrate(50);
        if (currentSequenceIndex < 2) {
            currentSequenceIndex++;
            updateSequenceUI();
            Toast.makeText(this, "正確！下一個...", Toast.LENGTH_SHORT).show();
        } else {
            handleFullSequenceSuccess();
        }
    }

    private void handleFullSequenceSuccess() {
        isGameCoolingDown = true;
        successScore++;
        updateSequenceUI();
        vibrate(300);
        Toast.makeText(this, "🌟 完美通關！所有結印都正確！", Toast.LENGTH_LONG).show();
        new android.os.Handler(android.os.Looper.getMainLooper()).postDelayed(() -> {
            isGameCoolingDown = false;
            generateNewSequence();
        }, 2500);
    }

    private void vibrate(int duration) {
        android.os.Vibrator vibrator = (android.os.Vibrator) getSystemService(android.content.Context.VIBRATOR_SERVICE);
        if (vibrator != null && vibrator.hasVibrator()) {
            if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O) {
                vibrator.vibrate(android.os.VibrationEffect.createOneShot(duration, android.os.VibrationEffect.DEFAULT_AMPLITUDE));
            } else {
                vibrator.vibrate(duration);
            }
        }
    }

    private boolean isGestureMatch(String detectedLabel, String targetGesture) {
        if (detectedLabel == null || targetGesture == null) return false;
        return detectedLabel.toLowerCase().contains(targetGesture.toLowerCase());
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        cameraExecutor.shutdown();
        if (handLandmarker != null) handLandmarker.close();
    }
}
