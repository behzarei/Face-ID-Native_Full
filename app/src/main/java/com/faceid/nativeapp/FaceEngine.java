package com.faceid.nativeapp;

import android.graphics.Color;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDouble;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.FaceDetectorYN;
import org.opencv.objdetect.FaceRecognizerSF;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedList;
import java.util.Locale;
import java.util.Map;

/** Port of the face logic of FaceID.py: detection (YuNet), recognition (SFace), tracking, guided enrollment. */
final class FaceEngine {

    interface Listener {
        void onStatus(String text, int kind);                     // kind: 0 info, 1 ok, 2 error, 3 warning
        void onDetected(int state, String id, String name);       // state: 0 none, 1 known, 2 not saved
        void onDbChanged();
    }

    // ---- settings copied from FaceID.py ----
    static final float DET_SCORE = 0.8f;
    static final int RECOG_EVERY = 3;                 // recognize each face every N frames
    static final double MIN_SHARP = 20, BRIGHT_MIN = 50, BRIGHT_MAX = 210, QUALITY_TIMEOUT = 6;
    static final int PER_STEP = 8;
    static final String[] STEP_TEXT = {
            "Look straight at the camera", "Slowly turn your head LEFT", "Slowly turn your head RIGHT",
            "Slowly tilt your head UP", "Slowly tilt your head DOWN"};
    static final String[] STEP_KEY = {"center", "left", "right", "up", "down"};
    static final int TOTAL = PER_STEP * 5;
    static final double YAW_T = 0.14, PITCH_T = 0.07, STEP_TIMEOUT = 12;
    // oval guide, as a fraction of the picture height (same shape as the Python version: 340/720, 155/720, 200/720)
    static final double OV_CY = 0.472, OV_RX = 0.215, OV_RY = 0.278, FW_MIN = 0.194, FW_MAX = 0.472;

    static final int GREEN = Color.rgb(0, 200, 0), RED = Color.rgb(255, 59, 59), YELLOW = Color.rgb(255, 220, 0),
            WHITE = Color.WHITE, GRAY = Color.rgb(170, 170, 170);

    private final FaceDetectorYN det;
    private final FaceRecognizerSF rec;
    private final Db db;
    private final Listener ui;

    private ArrayList<Track> tracks = new ArrayList<Track>();
    private Collect collect;
    private boolean debug;
    private int lastState = -1;
    private String lastId;

    FaceEngine(String detModel, String recModel, Db db, Listener ui) {
        det = FaceDetectorYN.create(detModel, "", new Size(640, 480), DET_SCORE, 0.3f, 5000);
        rec = FaceRecognizerSF.create(recModel, "");
        this.db = db;
        this.ui = ui;
    }

    // ---------------------------------------------------------------- data classes
    private static final class Track {
        double cx, cy;
        int age;
        final LinkedList<String> hist = new LinkedList<String>();
        final LinkedList<Double> scores = new LinkedList<Double>();
        boolean known;
        String id, name;
        double score;
    }

    private static final class Collect {
        String id, name;
        int step, n, total;
        final ArrayList<float[]> feats = new ArrayList<float[]>();
        final ArrayList<Mat> crops = new ArrayList<Mat>();
        final ArrayList<double[]> ratios0 = new ArrayList<double[]>();
        double[] base, pose, quality;
        double lastT, waitUntil;
    }

    // ---------------------------------------------------------------- calls from the screen (UI thread)
    synchronized void setDebug(boolean d) { debug = d; }

    synchronized boolean isEnrolling() { return collect != null; }

    synchronized void startEnroll(String id, String name) {
        double now = System.currentTimeMillis() / 1000.0;
        Collect c = new Collect();
        c.id = id;
        c.name = name;
        c.lastT = now;
        c.waitUntil = now + 1.0;
        collect = c;
        ui.onStatus("Follow the instructions on the video", 3);
    }

    synchronized void cancelEnroll(String message) {
        if (collect != null) {
            for (Mat m : collect.crops) m.release();
            collect = null;
            if (message != null) ui.onStatus(message, 0);
        }
    }

    synchronized void removeId(String id) {
        String old = db.remove(id);
        tracks.clear();
        ui.onStatus("Removed ID " + id + " - " + old, 3);
        ui.onDbChanged();
    }

    synchronized String detectedId() { return lastState == 1 ? lastId : null; }

    // ---------------------------------------------------------------- main entry: one camera picture (BGR, already mirrored/rotated)
    synchronized CameraView.Vis process(Mat bgr) {
        double now = System.currentTimeMillis() / 1000.0;
        CameraView.Vis v = new CameraView.Vis();
        v.w = bgr.cols();
        v.h = bgr.rows();
        v.debug = debug;

        Mat facesMat = new Mat();
        det.setInputSize(new Size(bgr.cols(), bgr.rows()));
        det.detect(bgr, facesMat);
        int n = facesMat.empty() ? 0 : facesMat.rows();
        float[][] rows = new float[n][15];
        for (int i = 0; i < n; i++) facesMat.get(i, 0, rows[i]);

        if (collect != null) enrollFrame(v, bgr, facesMat, rows, now);
        else recognitionFrame(v, bgr, facesMat, rows);

        facesMat.release();
        return v;
    }

    // ---------------------------------------------------------------- helpers
    private static int largest(float[][] rows) {
        int bi = 0;
        for (int i = 1; i < rows.length; i++) if (rows[i][2] * rows[i][3] > rows[bi][2] * rows[bi][3]) bi = i;
        return bi;
    }

    private Mat align(Mat bgr, Mat facesMat, int i) {
        Mat aligned = new Mat();
        rec.alignCrop(bgr, facesMat.row(i), aligned);
        return aligned;
    }

    private float[] featureOf(Mat aligned) {
        Mat f = new Mat();
        rec.feature(aligned, f);
        float[] a = new float[128];
        f.get(0, 0, a);
        f.release();
        return a;
    }

    private float[] feature(Mat bgr, Mat facesMat, int i) {
        Mat aligned = align(bgr, facesMat, i);
        float[] a = featureOf(aligned);
        aligned.release();
        return a;
    }

    private void notifyDetected(int state, String id, String name) {
        if (state != lastState || (id != null && !id.equals(lastId)) || (id == null && lastId != null)) {
            lastState = state;
            lastId = id;
            ui.onDetected(state, id, name);
        }
    }

    // ---------------------------------------------------------------- recognition (update_tracks + process_frame)
    private void recognitionFrame(CameraView.Vis v, Mat bgr, Mat facesMat, float[][] rows) {
        v.banner = "No face detected";
        v.bannerColor = GRAY;
        ArrayList<Track> old = tracks, neu = new ArrayList<Track>();
        HashSet<Track> used = new HashSet<Track>();
        int big = rows.length > 0 ? largest(rows) : -1;
        int state = 0;
        String bigId = null, bigName = null;

        for (int i = 0; i < rows.length; i++) {
            float[] r = rows[i];
            double cx = r[0] + r[2] / 2.0, cy = r[1] + r[3] / 2.0;
            Track best = null;
            double bd = 1e9;
            for (Track t : old) {
                if (used.contains(t)) continue;
                double d = Math.hypot(cx - t.cx, cy - t.cy);
                if (d < bd) { best = t; bd = d; }
            }
            Track t = (best != null && bd < 0.8 * r[2]) ? best : new Track();
            used.add(t);
            t.cx = cx;
            t.cy = cy;
            if (t.age % RECOG_EVERY == 0) {
                Db.Match m = db.match(feature(bgr, facesMat, i));
                t.hist.add(m.ok ? m.id : null);
                while (t.hist.size() > 5) t.hist.removeFirst();
                t.scores.add(m.best);
                while (t.scores.size() > 5) t.scores.removeFirst();
            }
            t.age++;
            // accept only if the same ID won at least 2 times and most of the last checks
            HashMap<String, Integer> hits = new HashMap<String, Integer>();
            for (String h : t.hist) if (h != null) hits.put(h, hits.containsKey(h) ? hits.get(h) + 1 : 1);
            String vote = null;
            int bestN = 0;
            for (Map.Entry<String, Integer> e : hits.entrySet()) if (e.getValue() > bestN) { bestN = e.getValue(); vote = e.getKey(); }
            if (!(bestN >= 2 && bestN > t.hist.size() / 2.0)) vote = null;
            t.known = vote != null && db.has(vote);
            t.id = t.known ? vote : null;
            t.name = t.known ? db.nameOf(vote) : null;
            double s = 0;
            for (double x : t.scores) s += x;
            t.score = t.scores.isEmpty() ? 0 : s / t.scores.size();
            neu.add(t);

            CameraView.FaceVis fv = new CameraView.FaceVis();
            fv.x = r[0]; fv.y = r[1]; fv.w = r[2]; fv.h = r[3];
            String text;
            if (t.known) { fv.color = GREEN; text = "ID " + t.id + " - " + t.name; }
            else { fv.color = RED; text = "Face detected - NOT saved"; }
            fv.label = debug ? String.format(Locale.US, "%s  [%.2f]", text, t.score) : text;
            v.faces.add(fv);
            if (i == big) {
                v.banner = text;
                v.bannerColor = fv.color;
                state = t.known ? 1 : 2;
                bigId = t.id;
                bigName = t.name;
            }
        }
        tracks = neu;
        notifyDetected(state, bigId, bigName);
    }

    // ---------------------------------------------------------------- guided enrollment (enroll_frame)
    private static double[] pose(float[] r) {
        double rex = r[4], rey = r[5], lex = r[6], ley = r[7], nx = r[8], ny = r[9], rmx = r[10], rmy = r[11], lmx = r[12], lmy = r[13];
        double eyeMidX = (rex + lex) / 2, eyeMidY = (rey + ley) / 2, mouthMidY = (rmy + lmy) / 2;
        double eyeDist = Math.hypot(lex - rex, ley - rey) + 1e-6;
        double yaw = (nx - eyeMidX) / eyeDist;
        double pitch = (ny - eyeMidY) / (mouthMidY - eyeMidY + 1e-6);
        return new double[]{yaw, pitch};
    }

    private static boolean poseOk(String key, double yaw, double pitch, double[] base) {
        if (key.equals("center") || base == null) return Math.abs(yaw) < 0.12;
        double dy = yaw - base[0], dp = pitch - base[1];
        if (key.equals("left")) return dy < -YAW_T;
        if (key.equals("right")) return dy > YAW_T;
        if (key.equals("up")) return dp < -PITCH_T;
        if (key.equals("down")) return dp > PITCH_T;
        return true;
    }

    private static double sq(double x) { return x * x; }

    private void enrollFrame(CameraView.Vis v, Mat bgr, Mat facesMat, float[][] rows, double now) {
        Collect c = collect;
        int W = v.w, H = v.h;
        String key = STEP_KEY[c.step];
        String hint = null;
        boolean okPose = false, goodQ = false;
        Mat aligned = null;
        float[] face = null;
        boolean waiting = now < c.waitUntil;
        double elapsed = now - c.waitUntil;

        v.debug = debug;
        if (rows.length == 0) {
            hint = "Place your face inside the oval";
        } else {
            int bi = largest(rows);
            float[] r = rows[bi];
            double cx = r[0] + r[2] / 2.0, cy = r[1] + r[3] / 2.0, fw = r[2];
            double ocx = W / 2.0, ocy = OV_CY * H, rx = OV_RX * H, ry = OV_RY * H;
            if (sq((cx - ocx) / rx) + sq((cy - ocy) / ry) > 0.5) hint = "Center your face in the oval";
            else if (fw < FW_MIN * H) hint = "Move closer";
            else if (fw > FW_MAX * H) hint = "Move back a little";
            else {
                face = r;
                double[] p = pose(r);
                c.pose = p;
                okPose = poseOk(key, p[0], p[1], c.base) || elapsed > STEP_TIMEOUT;

                // photo quality: sharp enough and well lit
                aligned = align(bgr, facesMat, bi);
                Mat g = new Mat(), lap = new Mat();
                Imgproc.cvtColor(aligned, g, Imgproc.COLOR_BGR2GRAY);
                Imgproc.Laplacian(g, lap, CvType.CV_64F);
                MatOfDouble mean = new MatOfDouble(), std = new MatOfDouble();
                Core.meanStdDev(lap, mean, std);
                double sd = std.toArray()[0];
                double sharp = sd * sd, bright = Core.mean(g).val[0];
                g.release(); lap.release(); mean.release(); std.release();
                c.quality = new double[]{sharp, bright};
                String qMsg = null;
                if (bright < BRIGHT_MIN) qMsg = "Too dark - add more light";
                else if (bright > BRIGHT_MAX) qMsg = "Too bright - avoid strong light";
                else if (sharp < MIN_SHARP) qMsg = "Hold still - image is blurry";
                goodQ = qMsg == null || elapsed > QUALITY_TIMEOUT;

                if (!waiting) {
                    if (!okPose && elapsed > 4) hint = key.equals("center") ? "Look straight" : "Turn a little more";
                    else if (okPose && !goodQ) hint = qMsg;
                }
            }
        }

        boolean capturing = face != null && okPose && goodQ && !waiting;
        if (capturing && now - c.lastT >= 0.2) {
            c.feats.add(featureOf(aligned));
            c.crops.add(aligned.clone());
            if (c.step == 0) c.ratios0.add(c.pose);
            c.n++;
            c.total++;
            c.lastT = now;
            if (c.n >= PER_STEP && c.total < TOTAL) {
                if (c.step == 0) {                           // remember the "straight" pose
                    double a = 0, b = 0;
                    for (double[] p : c.ratios0) { a += p[0]; b += p[1]; }
                    c.base = new double[]{a / c.ratios0.size(), b / c.ratios0.size()};
                }
                c.step++;
                c.n = 0;
                c.waitUntil = now + 1.2;                     // time to move the head
            }
        }
        if (aligned != null) aligned.release();

        // picture for the screen
        v.enroll = true;
        v.stepKey = key;
        v.capturing = capturing;
        v.waiting = waiting;
        v.total = c.total;
        v.topText = hint != null ? hint : STEP_TEXT[c.step];
        v.topColor = hint != null ? YELLOW : WHITE;
        v.bottomText = String.format(Locale.US, "Saving %s (ID %s)   Step %d/%d   %d/%d photos",
                c.name, c.id, Math.min(c.step + 1, 5), 5, c.total, TOTAL);
        if (debug && c.pose != null) {
            double[] b = c.base != null ? c.base : new double[]{0, 0};
            v.debug1 = String.format(Locale.US, "yaw %+.2f  pitch %.2f  base %+.2f/%.2f", c.pose[0], c.pose[1], b[0], b[1]);
            if (c.quality != null)
                v.debug2 = String.format(Locale.US, "sharp %.0f (min %.0f)  bright %.0f", c.quality[0], MIN_SHARP, c.quality[1]);
        }
        notifyDetected(0, null, null);

        if (c.total >= TOTAL) finishEnroll(c);
    }

    private void finishEnroll(Collect c) {
        try {
            db.add(c.id, c.name, c.feats, c.crops);
            ui.onStatus("Saved ID " + c.id + " - " + c.name, 1);
        } catch (Exception e) {
            ui.onStatus("Could not save: " + e, 2);
        }
        for (Mat m : c.crops) m.release();
        collect = null;
        tracks.clear();
        ui.onDbChanged();
    }
}
