package com.faceid.nativeapp;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.SurfaceTexture;
import android.graphics.Typeface;
import android.hardware.Camera;
import android.os.Bundle;
import android.text.InputFilter;
import android.text.InputType;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.CompoundButton;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.List;

public class MainActivity extends Activity implements FaceEngine.Listener {

    private static final String TAG = "FaceIDNative";

    // name, download address, minimum size (bytes) - same models as FaceID.py
    private static final String[][] MODELS = {
            {"face_detection_yunet_2023mar.onnx",
                    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", "100000"},
            {"face_recognition_sface_2021dec.onnx",
                    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx", "10000000"}
    };

    // ---- screen ----
    private CameraView view;
    private LinearLayout root;
    private TextView tvDetId, tvDetName, tvStatus, tvSavedTitle, tvSaved;
    private Button btnSave, btnRemove, btnCancel, btnSwitch, btnRotate;
    private CheckBox cbMirror, cbDebug;
    private String statusText = "Starting...";
    private int statusKind = 0;
    private int detState = 0;
    private String detId = "", detName = "";

    // ---- logic ----
    private SharedPreferences sp;
    private Db db;
    private volatile FaceEngine engine;
    private volatile boolean engineReady = false;

    // ---- camera ----
    private Camera cam;
    private SurfaceTexture tex;
    private int camIdx = 0, camW = 640, camH = 480;
    private Thread worker;
    private volatile boolean workerRun = false;
    private final Object frameLock = new Object();
    private byte[] latest;
    private boolean hasNew = false;
    private volatile boolean mirror = true, debug = false;
    private volatile int rot = 0;

    // ================================================================= life cycle
    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        sp = getSharedPreferences("faceid", MODE_PRIVATE);
        rot = sp.getInt("rot", 0);
        mirror = sp.getBoolean("mirror", true);
        camIdx = sp.getInt("cam", 0);
        db = new Db(new File(getFilesDir(), "faces"));
        view = new CameraView(this);
        buildUi();
        refreshPanel();

        boolean cv = false;
        try { cv = OpenCVLoader.initLocal(); } catch (Throwable t) { Log.e(TAG, "OpenCV init", t); }
        if (!cv) {
            try { System.loadLibrary("opencv_java4"); cv = true; } catch (Throwable t) { Log.e(TAG, "OpenCV load", t); }
        }
        if (!cv) {
            view.setMessage("OpenCV could not be loaded on this device.");
            setStatus("OpenCV could not be loaded", 2);
            return;
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[]{Manifest.permission.CAMERA}, 1);
        prepareModels();
    }

    @Override
    protected void onResume() {
        super.onResume();
        startCamera();
    }

    @Override
    protected void onPause() {
        stopCamera();
        FaceEngine e = engine;
        if (e != null) e.cancelEnroll("Enrollment cancelled");
        super.onPause();
    }

    @Override
    public void onConfigurationChanged(Configuration c) {
        super.onConfigurationChanged(c);
        buildUi();
        refreshPanel();
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] perms, int[] res) {
        super.onRequestPermissionsResult(code, perms, res);
        if (res.length > 0 && res[0] == PackageManager.PERMISSION_GRANTED) startCamera();
        else { view.setMessage("Camera permission was denied.\nAllow the camera in the app settings."); setStatus("No camera permission", 2); }
    }

    // ================================================================= models (same files as the Python version)
    private void prepareModels() {
        view.setMessage("Preparing face models...\n(first start only, about 10 seconds)");
        new Thread(new Runnable() {
            public void run() {
                try {
                    String[] paths = new String[2];
                    for (int i = 0; i < 2; i++) paths[i] = findModel(MODELS[i][0], MODELS[i][1], Long.parseLong(MODELS[i][2]));
                    engine = new FaceEngine(paths[0], paths[1], db, MainActivity.this);
                    engineReady = true;
                    runOnUiThread(new Runnable() {
                        public void run() {
                            setStatus("Ready", 0);
                            startCamera();
                        }
                    });
                } catch (final Throwable t) {
                    Log.e(TAG, "models", t);
                    final File ext = getExternalFilesDir(null);
                    runOnUiThread(new Runnable() {
                        public void run() {
                            view.setMessage("Could not load the face models:\n" + t.getMessage()
                                    + "\n\nCopy the two .onnx files from the Python 'models' folder to\n"
                                    + (ext != null ? ext.getAbsolutePath() + "/models" : "the app folder") + "\nand restart the app.");
                            setStatus("Models missing", 2);
                        }
                    });
                }
            }
        }).start();
    }

    private boolean goodFile(File f, long minSize) { return f.exists() && f.length() >= minSize; }

    private String findModel(String name, String url, long minSize) throws Exception {
        File dir = new File(getFilesDir(), "models");
        dir.mkdirs();
        File target = new File(dir, name);
        if (goodFile(target, minSize)) return target.getAbsolutePath();

        File ext = getExternalFilesDir(null);                               // pushed by hand (adb) or copied
        if (ext != null) {
            File e = new File(new File(ext, "models"), name);
            if (goodFile(e, minSize)) { copy(new java.io.FileInputStream(e), target); return target.getAbsolutePath(); }
        }
        try {                                                               // bundled inside the app (whole file)
            InputStream in = getAssets().open("models/" + name);
            copy(in, target);
            if (goodFile(target, minSize)) return target.getAbsolutePath();
        } catch (Exception ignore) { /* not bundled as one file */ }
        try {                                                               // bundled inside the app (in parts: name.part1, name.part2, ...)
            OutputStream out = new FileOutputStream(target);
            int parts = 0;
            try {
                for (int i = 1; i < 20; i++) {
                    InputStream in;
                    try { in = getAssets().open("models/" + name + ".part" + i); }
                    catch (java.io.IOException noMore) { break; }
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                    in.close();
                    parts++;
                }
            } finally { out.close(); }
            if (parts > 0 && goodFile(target, minSize)) return target.getAbsolutePath();
            target.delete();
        } catch (Exception ignore) { target.delete(); }

        // download once (like the Python version)
        File tmp = new File(dir, name + ".part");
        HttpURLConnection con = (HttpURLConnection) new URL(url).openConnection();
        con.setConnectTimeout(15000);
        con.setReadTimeout(30000);
        con.setInstanceFollowRedirects(true);
        InputStream in = con.getInputStream();
        long total = con.getContentLength();
        OutputStream out = new FileOutputStream(tmp);
        try {
            byte[] buf = new byte[16384];
            long got = 0;
            int n, lastPct = -1;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                got += n;
                int pct = total > 0 ? (int) (got * 100 / total) : (int) (got / 100000);
                if (pct != lastPct) {
                    lastPct = pct;
                    final String m = "Downloading " + name + "\n(first run only, please wait...)\n" + (total > 0 ? pct + " %" : (got / 1024) + " KB");
                    runOnUiThread(new Runnable() { public void run() { view.setMessage(m); } });
                }
            }
        } finally { out.close(); in.close(); }
        if (tmp.length() < minSize) { tmp.delete(); throw new Exception("downloaded file is too small: " + name); }
        if (!tmp.renameTo(target)) throw new Exception("cannot save " + name);
        return target.getAbsolutePath();
    }

    private static void copy(InputStream in, File target) throws Exception {
        OutputStream out = new FileOutputStream(target);
        try {
            byte[] buf = new byte[16384];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        } finally { out.close(); in.close(); }
    }

    // ================================================================= camera (old Camera API: works on the RK3568)
    private void startCamera() {
        if (cam != null || !engineReady) return;
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return;
        try {
            int n = Camera.getNumberOfCameras();
            if (n == 0) { view.setMessage("No camera found"); setStatus("No camera", 2); return; }
            List<Integer> order = new ArrayList<Integer>();                  // front cameras first
            Camera.CameraInfo info = new Camera.CameraInfo();
            for (int i = 0; i < n; i++) { Camera.getCameraInfo(i, info); if (info.facing == Camera.CameraInfo.CAMERA_FACING_FRONT) order.add(i); }
            for (int i = 0; i < n; i++) { Camera.getCameraInfo(i, info); if (info.facing != Camera.CameraInfo.CAMERA_FACING_FRONT) order.add(i); }
            int real = order.get(((camIdx % n) + n) % n);
            cam = Camera.open(real);
            Camera.Parameters p = cam.getParameters();
            Camera.Size best = null;
            for (Camera.Size sz : p.getSupportedPreviewSizes()) {
                if (best == null || Math.abs(sz.width - 640) + Math.abs(sz.height - 480) < Math.abs(best.width - 640) + Math.abs(best.height - 480)) best = sz;
            }
            try {
                if (best != null) p.setPreviewSize(best.width, best.height);
                p.setPreviewFormat(ImageFormat.NV21);
                cam.setParameters(p);
            } catch (Throwable t) { Log.w(TAG, "setParameters", t); }
            Camera.Size s = cam.getParameters().getPreviewSize();
            camW = s.width;
            camH = s.height;
            tex = new SurfaceTexture(10);
            cam.setPreviewTexture(tex);
            cam.setPreviewCallback(new Camera.PreviewCallback() {
                public void onPreviewFrame(byte[] data, Camera c) {
                    synchronized (frameLock) {
                        if (latest == null || latest.length != data.length) latest = new byte[data.length];
                        System.arraycopy(data, 0, latest, 0, data.length);
                        hasNew = true;
                        frameLock.notifyAll();
                    }
                }
            });
            cam.startPreview();
            startWorker();
            btnSwitch.setVisibility(n > 1 ? View.VISIBLE : View.GONE);
            setStatus("Camera " + camW + "x" + camH, 0);
        } catch (Throwable t) {
            Log.e(TAG, "camera", t);
            stopCamera();
            view.setMessage("Could not open the camera:\n" + t);
            setStatus("Camera error", 2);
        }
    }

    private void stopCamera() {
        workerRun = false;
        synchronized (frameLock) { frameLock.notifyAll(); }
        Thread w = worker;
        if (w != null) { try { w.join(1500); } catch (InterruptedException ignore) { } worker = null; }
        if (cam != null) {
            try { cam.setPreviewCallback(null); cam.stopPreview(); } catch (Throwable ignore) { }
            try { cam.release(); } catch (Throwable ignore) { }
            cam = null;
        }
        if (tex != null) { try { tex.release(); } catch (Throwable ignore) { } tex = null; }
    }

    private void startWorker() {
        workerRun = true;
        worker = new Thread(new Runnable() { public void run() { workerLoop(); } }, "faceid-worker");
        worker.start();
    }

    /** Camera picture -> mirror/rotate -> detect + recognize -> picture for the screen. */
    private void workerLoop() {
        Mat yuv = null, bgr = new Mat(), tmp = new Mat(), rgba = new Mat();
        Bitmap[] bmps = new Bitmap[3];
        int bi = 0, yw = 0, yh = 0;
        byte[] work = null;
        long t0 = System.currentTimeMillis();
        int frames = 0;
        float fps = 0;
        boolean errShown = false;
        while (workerRun) {
            int w, h;
            synchronized (frameLock) {
                while (!hasNew && workerRun) {
                    try { frameLock.wait(200); } catch (InterruptedException e) { workerRun = false; }
                }
                if (!workerRun) break;
                if (work == null || work.length != latest.length) work = new byte[latest.length];
                System.arraycopy(latest, 0, work, 0, latest.length);
                hasNew = false;
                w = camW;
                h = camH;
            }
            try {
                if (yuv == null || yw != w || yh != h) {
                    if (yuv != null) yuv.release();
                    yuv = new Mat(h + h / 2, w, CvType.CV_8UC1);
                    yw = w;
                    yh = h;
                }
                yuv.put(0, 0, work);
                Imgproc.cvtColor(yuv, bgr, Imgproc.COLOR_YUV2BGR_NV21);
                int r = rot;
                if (r != 0) {
                    Core.rotate(bgr, tmp, r == 1 ? Core.ROTATE_90_CLOCKWISE : (r == 2 ? Core.ROTATE_180 : Core.ROTATE_90_COUNTERCLOCKWISE));
                    Mat sw = bgr; bgr = tmp; tmp = sw;
                }
                if (mirror) Core.flip(bgr, bgr, 1);                      // mirror view, like a phone selfie

                FaceEngine e = engine;
                e.setDebug(debug);
                CameraView.Vis v = e.process(bgr);

                Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA);
                bi = (bi + 1) % 3;
                if (bmps[bi] == null || bmps[bi].getWidth() != bgr.cols() || bmps[bi].getHeight() != bgr.rows())
                    bmps[bi] = Bitmap.createBitmap(bgr.cols(), bgr.rows(), Bitmap.Config.ARGB_8888);
                Utils.matToBitmap(rgba, bmps[bi]);
                v.bmp = bmps[bi];
                v.fps = fps;
                view.setVis(v);

                frames++;
                long now = System.currentTimeMillis();
                if (now - t0 >= 1000) { fps = frames * 1000f / (now - t0); frames = 0; t0 = now; }
            } catch (Throwable t) {
                Log.e(TAG, "frame", t);
                if (!errShown) { errShown = true; setStatus("Error: " + t, 2); }
            }
        }
        if (yuv != null) yuv.release();
        bgr.release();
        tmp.release();
        rgba.release();
    }

    // ================================================================= FaceEngine.Listener (called from the worker thread)
    @Override
    public void onStatus(String text, int kind) { setStatus(text, kind); }

    @Override
    public void onDetected(final int state, final String id, final String name) {
        runOnUiThread(new Runnable() {
            public void run() {
                detState = state;
                detId = id != null ? id : "";
                detName = name != null ? name : "";
                refreshPanel();
            }
        });
    }

    @Override
    public void onDbChanged() {
        runOnUiThread(new Runnable() { public void run() { refreshPanel(); } });
    }

    private void setStatus(final String text, final int kind) {
        runOnUiThread(new Runnable() {
            public void run() {
                statusText = text;
                statusKind = kind;
                refreshPanel();
            }
        });
    }

    // ================================================================= panel
    private int dp(float v) { return (int) (v * getResources().getDisplayMetrics().density + 0.5f); }

    private TextView label(String s, float size, int color, boolean bold) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(size);
        t.setTextColor(color);
        if (bold) t.setTypeface(Typeface.DEFAULT_BOLD);
        return t;
    }

    private Button button(String s, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(s);
        b.setAllCaps(false);
        b.setTextSize(14);
        b.setOnClickListener(l);
        return b;
    }

    private LinearLayout group(String title) {
        LinearLayout g = new LinearLayout(this);
        g.setOrientation(LinearLayout.VERTICAL);
        g.setPadding(dp(10), dp(6), dp(10), dp(10));
        g.setBackgroundColor(Color.rgb(250, 250, 250));
        g.addView(label(title, 13, Color.rgb(110, 110, 110), false));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(10);
        g.setLayoutParams(lp);
        return g;
    }

    private void buildUi() {
        android.util.DisplayMetrics dm = getResources().getDisplayMetrics();
        boolean land = dm.widthPixels >= dm.heightPixels;
        if (view.getParent() instanceof ViewGroup) ((ViewGroup) view.getParent()).removeView(view);

        root = new LinearLayout(this);
        root.setOrientation(land ? LinearLayout.HORIZONTAL : LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.rgb(30, 30, 30));
        root.addView(view, land ? new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
                : new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setBackgroundColor(Color.rgb(243, 243, 243));
        panel.setPadding(dp(12), dp(10), dp(12), dp(10));

        panel.addView(label("Face Database", 20, Color.rgb(30, 30, 30), true));

        LinearLayout row1 = new LinearLayout(this);
        btnSave = button("Save New Face", new View.OnClickListener() { public void onClick(View x) { showSaveDialog(); } });
        btnRemove = button("Remove ID", new View.OnClickListener() { public void onClick(View x) { showRemoveDialog(); } });
        row1.addView(btnSave, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        row1.addView(btnRemove, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        panel.addView(row1);

        btnCancel = button("Cancel saving", new View.OnClickListener() {
            public void onClick(View x) { FaceEngine e = engine; if (e != null) e.cancelEnroll("Enrollment cancelled"); refreshPanel(); }
        });
        panel.addView(btnCancel);

        LinearLayout row2 = new LinearLayout(this);
        btnSwitch = button("Switch Camera", new View.OnClickListener() {
            public void onClick(View x) { camIdx++; sp.edit().putInt("cam", camIdx).apply(); stopCamera(); startCamera(); }
        });
        btnRotate = button("Rotate picture", new View.OnClickListener() {
            public void onClick(View x) { rot = (rot + 1) % 4; sp.edit().putInt("rot", rot).apply(); }
        });
        row2.addView(btnSwitch, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        row2.addView(btnRotate, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        panel.addView(row2);

        LinearLayout gDet = group("Detected face");
        tvDetId = label("No face", 26, Color.rgb(110, 110, 110), true);
        tvDetName = label("", 17, Color.rgb(0, 140, 0), true);
        gDet.addView(tvDetId);
        gDet.addView(tvDetName);
        panel.addView(gDet);

        LinearLayout gSt = group("Status");
        tvStatus = label("", 14, Color.rgb(100, 100, 100), false);
        gSt.addView(tvStatus);
        panel.addView(gSt);

        LinearLayout gSaved = group("Saved faces");
        tvSavedTitle = (TextView) gSaved.getChildAt(0);
        tvSaved = label("", 14, Color.rgb(30, 30, 30), false);
        gSaved.addView(tvSaved);
        panel.addView(gSaved);

        LinearLayout opts = new LinearLayout(this);
        opts.setPadding(0, dp(10), 0, 0);
        cbMirror = new CheckBox(this);
        cbMirror.setText("Mirror");
        cbMirror.setChecked(mirror);
        cbMirror.setOnCheckedChangeListener(new CompoundButton.OnCheckedChangeListener() {
            public void onCheckedChanged(CompoundButton b, boolean on) { mirror = on; sp.edit().putBoolean("mirror", on).apply(); }
        });
        cbDebug = new CheckBox(this);
        cbDebug.setText("Show scores");
        cbDebug.setChecked(debug);
        cbDebug.setOnCheckedChangeListener(new CompoundButton.OnCheckedChangeListener() {
            public void onCheckedChanged(CompoundButton b, boolean on) { debug = on; }
        });
        opts.addView(cbMirror);
        opts.addView(cbDebug);
        panel.addView(opts);

        ScrollView sv = new ScrollView(this);
        sv.addView(panel);
        root.addView(sv, land ? new LinearLayout.LayoutParams(dp(310), ViewGroup.LayoutParams.MATCH_PARENT)
                : new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(250)));
        setContentView(root);
    }

    private void refreshPanel() {
        if (tvStatus == null) return;
        FaceEngine e = engine;
        boolean enrolling = e != null && e.isEnrolling();
        btnCancel.setVisibility(enrolling ? View.VISIBLE : View.GONE);
        btnSave.setEnabled(!enrolling);

        if (detState == 1) {
            tvDetId.setText("ID: " + detId);
            tvDetId.setTextColor(Color.rgb(0, 140, 0));
            tvDetName.setText("Name: " + detName);
            tvDetName.setTextColor(Color.rgb(0, 140, 0));
        } else if (detState == 2) {
            tvDetId.setText("NOT SAVED");
            tvDetId.setTextColor(Color.rgb(200, 0, 0));
            tvDetName.setText("Face detected");
            tvDetName.setTextColor(Color.rgb(200, 0, 0));
        } else {
            tvDetId.setText("No face");
            tvDetId.setTextColor(Color.rgb(110, 110, 110));
            tvDetName.setText("");
        }

        int[] colors = {Color.rgb(100, 100, 100), Color.rgb(0, 140, 0), Color.rgb(200, 0, 0), Color.rgb(224, 120, 0)};
        tvStatus.setText(statusText);
        tvStatus.setTextColor(colors[Math.max(0, Math.min(3, statusKind))]);

        ArrayList<String> ids = db.sortedIds();
        tvSavedTitle.setText("Saved faces (" + ids.size() + ")");
        StringBuilder sb = new StringBuilder();
        for (String id : ids) sb.append(id).append(":  ").append(db.nameOf(id)).append("\n");
        tvSaved.setText(sb.toString().trim());
    }

    // ================================================================= dialogs
    private EditText field(String hint, int type, int maxLen) {
        EditText e = new EditText(this);
        e.setHint(hint);
        e.setInputType(type);
        e.setSingleLine(true);
        e.setFilters(new InputFilter[]{new InputFilter.LengthFilter(maxLen)});
        return e;
    }

    private void showSaveDialog() {
        final FaceEngine e = engine;
        if (e == null || cam == null) { setStatus("No camera", 2); return; }
        if (e.isEnrolling()) { setStatus("Already saving a face. Press Cancel saving first.", 3); return; }
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(10), dp(20), 0);
        final EditText etId = field("ID (numbers only)", InputType.TYPE_CLASS_NUMBER, 6);
        final EditText etName = field("Name", InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_WORDS, 24);
        box.addView(etId);
        box.addView(etName);
        final AlertDialog d = new AlertDialog.Builder(this).setTitle("Save New Face").setView(box)
                .setPositiveButton("OK", null).setNegativeButton("Cancel", null).create();
        d.show();
        d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) {
                String s = etId.getText().toString().trim(), name = etName.getText().toString().trim();
                if (s.length() == 0) { etId.setError("Please enter the ID."); return; }
                if (name.length() == 0) { etName.setError("Please enter the Name."); return; }
                String id = String.valueOf(Integer.parseInt(s));
                if (db.has(id)) { etId.setError("ID " + id + " already exists. Remove it first."); return; }
                e.startEnroll(id, name);
                d.dismiss();
                refreshPanel();
            }
        });
    }

    private void showRemoveDialog() {
        final FaceEngine e = engine;
        if (e == null) return;
        if (e.isEnrolling()) { setStatus("Finish or cancel the face save first", 3); return; }
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(10), dp(20), 0);
        final EditText etId = field("ID (numbers only)", InputType.TYPE_CLASS_NUMBER, 6);
        String pre = e.detectedId();
        if (pre != null) etId.setText(pre);
        box.addView(etId);
        final AlertDialog d = new AlertDialog.Builder(this).setTitle("Remove ID").setView(box)
                .setPositiveButton("Remove", null).setNegativeButton("Cancel", null).create();
        d.show();
        d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(new View.OnClickListener() {
            public void onClick(View v) {
                String s = etId.getText().toString().trim();
                if (s.length() == 0) { etId.setError("Please enter the ID."); return; }
                String id = String.valueOf(Integer.parseInt(s));
                if (!db.has(id)) { etId.setError("ID " + id + " not found."); return; }
                e.removeId(id);
                d.dismiss();
            }
        });
    }
}
